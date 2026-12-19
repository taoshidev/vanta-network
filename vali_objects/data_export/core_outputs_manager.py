# developer: jbonilla
# Copyright (c) 2024 Taoshi Inc
"""
CoreOutputsManager - builds the validator checkpoint and the tiered miner-positions files.

Two outputs come from one pass over the validator's state:
- The checkpoint (validator_checkpoint.json.gz): full validator state for autosync and restores,
  served at /validator-checkpoint and uploaded to Google Cloud Storage.
- The tier files (tiered_positions/{100,50,30,0}/output.json.gz): positions only, served at
  GET /miner-positions by API key tier. Lower tiers hide part of the last AUTO_SYNC_ORDER_LAG_MS
  of trading (see build_tier_files).

CoreOutputsServer wraps this manager: its daemon calls refresh_outputs(), and RPC callers get
get_checkpoint_dict().
"""

import hashlib
import json
import os
import time
from typing import Callable, Dict, Iterator, List, Tuple, TypeVar

from google.cloud import storage

from time_util.time_util import TimeUtil
from vali_objects.data_sync.validator_sync_base import AUTO_SYNC_ORDER_LAG_MS
from vali_objects.position_management.position_manager_client import PositionManagerClient
from vali_objects.utils.vali_bkp_utils import ValiBkpUtils
from vali_objects.vali_config import ValiConfig, RPCConnectionMode
from vali_objects.vali_dataclasses.position import Position
from shared_objects.log import logger


# Percent of recently active positions each tier shows in full, highest first: each tier is
# filtered from the one before it.
PERCENT_NEW_POSITIONS_TIERS = [100, 50, 30, 0]
assert sorted(PERCENT_NEW_POSITIONS_TIERS, reverse=True) == PERCENT_NEW_POSITIONS_TIERS

GCLOUD_KEY_PATH = ValiConfig.BASE_DIR + '/gcloud_new.json'
GCLOUD_BUCKET = 'validator_checkpoint'
GCLOUD_BLOB = 'validator_checkpoint.json.gz'
GCLOUD_UPLOAD_TIMEOUT_S = 120

T = TypeVar("T")


class CoreOutputsManager:
    def __init__(
        self,
        running_unit_tests: bool = False,
        connection_mode: RPCConnectionMode = RPCConnectionMode.RPC
    ):
        self.running_unit_tests = running_unit_tests

        from vali_objects.challenge_period.challengeperiod_client import ChallengePeriodClient
        from vali_objects.utils.elimination.elimination_client import EliminationClient
        from vali_objects.utils.limit_order.limit_order_client import LimitOrderClient
        from vali_objects.miner_account.miner_account_client import MinerAccountClient
        from vali_objects.vali_dataclasses.ledger.perf.perf_ledger_client import PerfLedgerClient
        from vali_objects.vali_dataclasses.ledger.debt.debt_ledger_client import DebtLedgerClient
        from entity_management.entity_client import EntityClient

        self._position_client = PositionManagerClient(connection_mode=connection_mode)
        self._challengeperiod_client = ChallengePeriodClient(connection_mode=connection_mode)
        self._elimination_client = EliminationClient(connection_mode=connection_mode)
        self._perf_ledger_client = PerfLedgerClient(connection_mode=connection_mode)
        self._limit_order_client = LimitOrderClient(connection_mode=connection_mode)
        self._miner_account_client = MinerAccountClient(connection_mode=connection_mode)
        self._entity_client = EntityClient(connection_mode=connection_mode, running_unit_tests=running_unit_tests)
        self._debt_ledger_client = DebtLedgerClient(connection_mode=connection_mode, running_unit_tests=running_unit_tests)

        self._gcloud_bucket = None

    # ==================== Public API ====================

    def refresh_outputs(self, upload: bool) -> None:
        """
        Rewrite the checkpoint and the tier files, and upload the checkpoint if asked.

        Everything is fetched before anything is written, and any failed fetch raises: the
        previous files stay in place rather than being replaced by a checkpoint with a section
        missing. Each step is logged as it starts, prefixed [CORE_OUTPUTS].
        """
        start = time.monotonic()
        now_ms = TimeUtil.now_in_millis()
        checkpoint = self._build_checkpoint(now_ms)

        checkpoint_path = ValiBkpUtils.get_vcp_output_path(running_unit_tests=self.running_unit_tests)
        self._step("write checkpoint", lambda: ValiBkpUtils.write_compressed_json(checkpoint_path, checkpoint))
        self._step("write tier files", lambda: self._write_tier_files(checkpoint['positions'], now_ms))
        if upload:
            self._step("upload checkpoint", lambda: self._upload_checkpoint(checkpoint_path))

        logger.info(f"[CORE_OUTPUTS] refreshed{' and uploaded' if upload else ''} in "
                    f"{(time.monotonic() - start) * 1000:.0f}ms")

    def get_checkpoint_dict(self) -> dict:
        """The positions, challenge period and miner accounts, without writing anything."""
        now_ms = TimeUtil.now_in_millis()
        live, archived = self._get_positions()
        return {
            'challengeperiod': self._challengeperiod_client.to_checkpoint_dict(),
            'miner_account_sizes': self._miner_account_client.accounts_dict(),
            'positions': to_dashboard_dicts(live, now_ms),
            'archived_positions': to_dashboard_dicts(archived, now_ms),
        }

    # ==================== Building ====================

    def _get_positions(self) -> Tuple[Dict[str, List[Position]], Dict[str, List[Position]]]:
        """Live and archived positions for every miner, each list sorted by close_ms (open last)."""
        live = self._position_client.get_positions_for_all_miners(sort_positions=True)
        archived = self._position_client.get_archived_positions_for_all_miners()
        return live, archived

    def _build_checkpoint(self, now_ms: int) -> dict:
        step = self._step
        eliminations = step("eliminations", self._elimination_client.get_eliminations_from_memory)
        live, archived = step("positions", self._get_positions)
        youngest_order_ms, oldest_order_ms = order_time_bounds(live)
        accounts = step("miner_account_sizes", self._miner_account_client.accounts_dict)

        return {
            'version': ValiConfig.VERSION,
            'created_timestamp_ms': now_ms,
            'created_date': TimeUtil.millis_to_formatted_date_str(now_ms),
            'challengeperiod': step("challengeperiod", self._challengeperiod_client.to_checkpoint_dict),
            'miner_account_sizes': accounts,
            'eliminations': eliminations,
            'entities': step("entities", self._entity_client.to_checkpoint_dict),
            'youngest_order_processed_ms': youngest_order_ms,
            'oldest_order_processed_ms': oldest_order_ms,
            'positions': step("positions dashboard", lambda: to_dashboard_dicts(live, now_ms)),
            'perf_ledgers': step("perf_ledgers", self._perf_ledger_client.get_perf_ledgers),
            'frozen_perf_ledgers': step("frozen_perf_ledgers", self._perf_ledger_client.get_frozen_ledgers),
            'debt_ledgers': step("debt_ledgers", self._debt_ledger_client.get_all_debt_ledgers),
            'emissions_ledgers': step("emissions_ledgers", self._debt_ledger_client.get_all_emissions_ledgers),
            'penalty_ledgers': step("penalty_ledgers", self._debt_ledger_client.get_all_penalty_ledgers),
            # Copied from the accounts (the fields of one are on its last record) for validators on older versions,
            # which sync it from here
            'asset_selections': {hotkey: records[-1]['asset_class'] for hotkey, records in accounts.items()
                                 if records[-1].get('asset_class')},
            'limit_orders': step("limit_orders", self._limit_order_client.get_all_limit_orders),
            # Settled payout weeks, so every validator agrees on what was sealed
            'weekly_seals': step("weekly_seals", self._debt_ledger_client.get_weekly_seals_checkpoint_dict),
            'archived_positions': step("archived positions dashboard", lambda: to_dashboard_dicts(archived, now_ms)),
        }

    def _step(self, name: str, fn: Callable[[], T]) -> T:
        """Run one step of refresh_outputs, logging it as it starts and if it fails."""
        logger.info(f"[CORE_OUTPUTS] {name}")
        start = time.monotonic()
        try:
            return fn()
        except Exception as e:
            logger.error(f"[CORE_OUTPUTS] {name} failed after {(time.monotonic() - start) * 1000:.0f}ms: "
                         f"{type(e).__name__}: {e}")
            raise

    def _write_tier_files(self, positions: dict, now_ms: int) -> None:
        for tier, tier_positions in build_tier_files(positions, now_ms):
            ValiBkpUtils.write_compressed_json(
                ValiBkpUtils.get_miner_positions_output_path(suffix_dir=str(tier)),
                tier_positions
            )

    # ==================== Upload ====================

    def _upload_checkpoint(self, checkpoint_path: str) -> None:
        """
        Upload the checkpoint to Google Cloud Storage, for restores on other validators and for
        transparency with the community. Only validators with the key file upload.
        """
        if not os.path.exists(GCLOUD_KEY_PATH):
            return

        if self._gcloud_bucket is None:
            with open(GCLOUD_KEY_PATH) as f:
                client = storage.Client.from_service_account_info(json.load(f))
            self._gcloud_bucket = client.bucket(GCLOUD_BUCKET)

        blob = self._gcloud_bucket.blob(GCLOUD_BLOB)
        blob.content_type = "application/gzip"
        blob.upload_from_filename(filename=checkpoint_path, timeout=GCLOUD_UPLOAD_TIMEOUT_S)


# ==================== Pure helpers ====================

def to_dashboard_dicts(hotkey_to_positions: Dict[str, List[Position]], now_ms: int) -> dict:
    """hotkey -> dashboard dict (positions plus return stats), ordered by thirty_day_returns, best first."""
    dashboards = {
        hotkey: PositionManagerClient.positions_to_dashboard_dict(positions, now_ms)
        for hotkey, positions in hotkey_to_positions.items()
    }
    return dict(sorted(dashboards.items(), key=lambda item: item[1]["thirty_day_returns"], reverse=True))


def order_time_bounds(hotkey_to_positions: Dict[str, List[Position]]) -> Tuple[float, int]:
    """(earliest, latest) order processed_ms across all positions; (inf, 0) when there are none."""
    times = [o.processed_ms for positions in hotkey_to_positions.values() for p in positions for o in p.orders]
    if not times:
        return float("inf"), 0
    return min(times), max(times)


def build_tier_files(positions: dict, now_ms: int) -> Iterator[Tuple[int, dict]]:
    """
    Yield (tier, positions) for each tier. Tier T shows T% of the positions traded in the last
    24h in full; the rest lose their orders from those 24h.
    """
    stale_before_ms = now_ms - AUTO_SYNC_ORDER_LAG_MS
    tier_positions = positions
    for tier in PERCENT_NEW_POSITIONS_TIERS:
        tier_positions = {
            hotkey: {**data, 'positions': _filter_positions(data['positions'], tier, stale_before_ms), 'tier': tier}
            for hotkey, data in tier_positions.items()
        }
        yield tier, tier_positions


def _filter_positions(positions: List[dict], percent_keep: int, stale_before_ms: int) -> List[dict]:
    filtered = []
    for p in positions:
        if _shown_in_full(p, percent_keep, stale_before_ms):
            filtered.append(p)
        else:
            truncated = _without_recent_orders(p, stale_before_ms)
            if truncated:
                filtered.append(truncated)
    return filtered


def _shown_in_full(p: dict, percent_keep: int, stale_before_ms: int) -> bool:
    last_activity_ms = p["close_ms"] if p["is_closed_position"] else p["orders"][-1]["processed_ms"]
    if last_activity_ms < stale_before_ms:
        return True
    return _uuid_hash(p["position_uuid"]) % 100 < percent_keep


def _without_recent_orders(p: dict, stale_before_ms: int) -> dict | None:
    old_orders = [o for o in p["orders"] if o["processed_ms"] < stale_before_ms]
    if len(old_orders) == len(p["orders"]):
        return p
    if not old_orders:
        return None
    position = Position(**{**p, "orders": old_orders})
    position.rebuild_position_with_updated_orders()
    return position.to_dict()


def _uuid_hash(s: str) -> int:
    return int(hashlib.sha256(s.encode('utf-8')).hexdigest(), 16)
