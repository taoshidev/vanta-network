import gzip
import json
import os
import shutil
import time
from datetime import datetime, timezone
from typing import Dict, List, Optional


from time_util.time_util import TimeUtil
from vali_objects.utils.vali_bkp_utils import CustomEncoder, ValiBkpUtils
from vali_objects.vali_config import RPCConnectionMode
from vali_objects.vali_dataclasses.ledger.debt.debt_ledger import (
    DebtLedger,
    DebtCheckpoint,
    WeekTrack,
    WeeklyPayoutContext,
    apply_deferral,
)
from vali_objects.vali_dataclasses.ledger.perf.perf_ledger import PerfLedger
from vali_objects.enums.miner_bucket_enum import MinerBucket
from vali_objects.miner_account.standard_miner import PipelineAccountInfo, StandardMinerAccount
from entity_management import entity_utils
from shared_objects.log import logger


class DebtLedgerManager():
    """
    Business logic for debt ledger management.

    NO RPC infrastructure here - pure business logic only.
    Manages debt ledgers in a normal Python dict, builds/updates ledgers,
    and handles persistence.

    The server (DebtLedgerServer) wraps this with RPC infrastructure.
    """

    DEFAULT_CHECK_INTERVAL_SECONDS = 3600 * 12  # 12 hours

    def __init__(self, slack_webhook_url=None, running_unit_tests=False,
                 validator_hotkey=None, is_mainnet=True, connection_mode: RPCConnectionMode = RPCConnectionMode.RPC):
        """
        Initialize the manager with a normal Python dict for debt ledgers.

        Note: Creates its own PerfLedgerClient and ContractClient internally (forward compatibility).
        PenaltyLedgerManager creates its own AssetSelectionClient internally.

        Args:
            slack_webhook_url: Slack webhook URL for notifications
            running_unit_tests: Whether running in unit test mode
            validator_hotkey: Validator hotkey for notifications
            connection_mode: RPC connection mode (for creating clients)
        """
        from shared_objects.slack_notifier import SlackNotifier
        from vali_objects.vali_dataclasses.ledger.emission.emissions_ledger import EmissionsLedgerManager
        from vali_objects.vali_dataclasses.ledger.penalty.penalty_ledger import PenaltyLedgerManager

        self.running_unit_tests = running_unit_tests

        # SOURCE OF TRUTH: Normal Python dict (NOT IPC dict!)
        # Structure: hotkey -> DebtLedger
        self.debt_ledgers: Dict[str, DebtLedger] = {}

        # Create PerfLedgerClient internally for accessing perf ledger data
        # In test mode, don't connect via RPC
        from vali_objects.vali_dataclasses.ledger.perf.perf_ledger_client import PerfLedgerClient
        self._perf_ledger_client = PerfLedgerClient(
            connection_mode=connection_mode,
            connect_immediately=False
        )

        # Create own ContractClient (forward compatibility - no parameter passing)
        from vali_objects.contract.contract_client import ContractClient
        self._contract_client = ContractClient(running_unit_tests=running_unit_tests)

        # Create EntityClient for entity miner aggregation
        from entity_management.entity_client import EntityClient
        self._entity_client = EntityClient(
            connection_mode=connection_mode,
            running_unit_tests=running_unit_tests,
            connect_immediately=False
        )

        # Create MinerAccountClient to tell a standard miner's account from a regular miner's
        from vali_objects.miner_account.miner_account_client import MinerAccountClient
        self._miner_account_client = MinerAccountClient(
            connection_mode=connection_mode,
            running_unit_tests=running_unit_tests,
            connect_immediately=False
        )

        # Create ChallengePeriodClient for getting entity bucket status
        from vali_objects.challenge_period.challengeperiod_client import ChallengePeriodClient
        self._challengeperiod_client = ChallengePeriodClient(
            running_unit_tests=running_unit_tests,
            connection_mode=connection_mode
        )

        # Create EntityCollateralClient for computing entity collateral penalties
        from vali_objects.utils.entity_collateral.entity_collateral_client import EntityCollateralClient
        self._entity_collateral_client = EntityCollateralClient(
            running_unit_tests=running_unit_tests,
            connection_mode=connection_mode,
            connect_immediately=False,
        )

        # IMPORTANT: PenaltyLedgerManager runs WITHOUT its own daemon process (run_daemon=False)
        # because DebtLedgerServer itself is already a daemon process, and daemon processes
        # cannot spawn child processes. The DebtLedgerServer daemon thread calls
        # penalty_ledger_manager methods directly when needed.
        # PenaltyLedgerManager creates its own PositionManagerClient, ChallengePeriodClient, PerfLedgerClient, and AssetSelectionClient internally.
        self.penalty_ledger_manager = PenaltyLedgerManager(
            slack_webhook_url=slack_webhook_url,
            run_daemon=False,  # No daemon - already inside DebtLedgerServer daemon process
            running_unit_tests=running_unit_tests,
            validator_hotkey=validator_hotkey
        )

        self.emissions_ledger_manager = EmissionsLedgerManager(
            slack_webhook_url=slack_webhook_url,
            start_daemon=False,
            running_unit_tests=running_unit_tests,
            validator_hotkey=validator_hotkey
        )

        # Survives every ledger rebuild and every ledger deletion; it is what makes a closed payout
        # week reproduce the same paid/withheld decision no matter what else is recomputed.
        # Built lazily by the property below so a partially constructed manager still works.
        self._weekly_seal_ledger = None

        self.slack_notifier = SlackNotifier(webhook_url=slack_webhook_url, hotkey=validator_hotkey)
        self.running_unit_tests = running_unit_tests
        self.is_mainnet = is_mainnet

        # Cache for pre-compressed debt ledgers (updated on each build)
        # Stores gzip-compressed JSON bytes for instant RPC access
        self._compressed_ledgers_cache: bytes = b''

        # Load from disk on startup
        self.load_data_from_disk()

    @property
    def contract_manager(self):
        """Get contract client (forward compatibility - created internally)."""
        return self._contract_client

    # ========================================================================
    # PUBLIC DATA ACCESS METHODS (called by server via self._manager)
    # ========================================================================

    def get_ledger(self, hotkey: str) -> Optional[DebtLedger]:
        """
        Get debt ledger for a specific hotkey.

        Args:
            hotkey: The miner's hotkey

        Returns:
            DebtLedger instance, or None if not found
        """
        return self.debt_ledgers.get(hotkey)

    def get_all_ledgers(self) -> Dict[str, DebtLedger]:
        """
        Get all debt ledgers.

        Returns:
            Dict mapping hotkey to DebtLedger instance
        """
        return self.debt_ledgers

    def delete_ledger(self, hotkey: str) -> bool:
        """
        Delete the debt and penalty ledgers for a specific hotkey.

        Called on a promotion that switches the account, so the new account starts with clean ledgers.

        Args:
            hotkey: The miner's hotkey

        Returns:
            True if the debt ledger was deleted, False if it did not exist
        """
        if not entity_utils.is_synthetic_hotkey(hotkey) and not self._is_standard_miner(hotkey):
            logger.error(f"[DEBT_LEDGER] Cannot delete ledger for {hotkey}: only an account on the standard account "
                         f"pipeline (a subaccount or a standard miner) can have its ledgers deleted")
            return False
        # NOTE: weekly_seal_ledger is deliberately untouched.
        self.penalty_ledger_manager.delete_penalty_ledger(hotkey)
        if hotkey in self.debt_ledgers:
            del self.debt_ledgers[hotkey]
            logger.info(f"[DEBT_LEDGER] Deleted debt and penalty ledgers for {hotkey}")
            self.save_to_disk(create_backup=False)
            return True
        return False

    def _is_standard_miner(self, hotkey: str) -> bool:
        """Whether a real hotkey trades a standard miner's account."""
        try:
            return isinstance(self._miner_account_client.get_standard_account(hotkey), StandardMinerAccount)
        except Exception as e:
            logger.warning(f"[DEBT_LEDGER] Could not read the account of {hotkey}: {e}")
            return False

    @property
    def weekly_seal_ledger(self):
        """The settled-week record, built on first use.

        Lazy so a manager assembled without __init__ (unit tests, one-off tooling) still reaches a
        working seal ledger rather than an AttributeError in the middle of aggregation.
        """
        existing = getattr(self, '_weekly_seal_ledger', None)
        if existing is None:
            from vali_objects.vali_dataclasses.ledger.debt.weekly_seal_ledger import WeeklySealLedger
            existing = WeeklySealLedger(running_unit_tests=getattr(self, 'running_unit_tests', False))
            self._weekly_seal_ledger = existing
        return existing

    def _seal_closed_weeks(self, subaccount_ledgers: list, subaccount_payout_scale: dict) -> None:
        """Pin the classification of every payout week that has closed.

        The context is computed fresh here on purpose: `seal` refuses to overwrite a week that is
        already settled and logs when the fresh values disagree, which is how a rebuild that would
        have rewritten history announces itself instead of doing it silently.
        """
        current_week_start_ms = TimeUtil.ms_at_start_of_week(TimeUtil.now_in_millis())
        newly_sealed = 0
        for synthetic_hotkey, ledger in subaccount_ledgers:
            context = ledger.weekly_payout_context(subaccount_payout_scale.get(synthetic_hotkey, 1.0))
            for week_start_ms, week in context.items():
                if week_start_ms >= current_week_start_ms:
                    continue
                if self.weekly_seal_ledger.seal(
                    synthetic_hotkey,
                    week_start_ms,
                    weekly_penalty=week.weekly_penalty,
                    payout_scale=week.payout_scale,
                    track=week.track.name,
                    first_earning_ms=week.first_earning_ms,
                ):
                    newly_sealed += 1

        if newly_sealed:
            self.weekly_seal_ledger.save_to_disk()
            logger.info(f"[DEBT_LEDGER] Sealed {newly_sealed} newly closed payout weeks")

    def get_sealed_weeks(self, hotkey: str) -> dict:
        """Sealed payout weeks for one hotkey, keyed by Monday 00:00 UTC."""
        return self.weekly_seal_ledger.get_sealed(hotkey)

    def unseal_week(self, hotkey: str, week_start_ms: int) -> bool:
        """Drop one sealed week so the next build reseals it. Deliberate corrections only."""
        return self.weekly_seal_ledger.unseal(hotkey, week_start_ms)

    def record_settled_segment(
        self,
        hotkey: str,
        week_start_ms: int,
        segment_start_ms: int,
        segment_end_ms: int,
        bucket: str,
        payout_usd: float,
        gross_payout_usd: float,
        weekly_penalty: float,
        payout_scale: float,
    ) -> bool:
        """Pin a payout settled early by an account switch.

        Write-once on (hotkey, week_start_ms, bucket) so a retried switch cannot settle the same
        week twice.
        """
        return self.weekly_seal_ledger.record_settled(
            hotkey,
            week_start_ms=week_start_ms,
            segment_start_ms=segment_start_ms,
            segment_end_ms=segment_end_ms,
            bucket=bucket,
            payout_usd=payout_usd,
            gross_payout_usd=gross_payout_usd,
            weekly_penalty=weekly_penalty,
            payout_scale=payout_scale,
        )

    def get_settled_segments(self, hotkey: str) -> list:
        """Segments settled early for one hotkey, oldest first."""
        return self.weekly_seal_ledger.get_settled(hotkey)

    def get_all_settled_segments(self) -> Dict[str, list]:
        """Every hotkey's settled segments, oldest first."""
        return self.weekly_seal_ledger.get_all_settled()

    def get_sealed_weeks_for(self, hotkeys: List[str]) -> Dict[str, dict]:
        """The sealed weeks of each of hotkeys that has any, keyed by Monday 00:00 UTC."""
        return self.weekly_seal_ledger.get_sealed_for(hotkeys)

    def _seal_standard_miner_weeks(self) -> None:
        """Seal the closed weeks of every standard miner's ledger as the aggregation seals a subaccount's, so a
        rebuild or a changed multiplier cannot reprice or reclassify a week already paid. Never fails the build."""
        try:
            records = self._miner_account_client.get_standard_accounts()
            ledgers, scales = [], {}
            for hotkey, record in records.items():
                ledger = self.debt_ledgers.get(hotkey)
                if ledger is None or not ledger.checkpoints:
                    continue
                info = PipelineAccountInfo.from_standard_miner(record)
                scales[hotkey] = entity_utils.pro_payout_scale(info.standard_account_size, info.pro_account_size, info.payout_scale)
                ledgers.append((hotkey, ledger))
            if ledgers:
                self._seal_closed_weeks(ledgers, scales)
        except Exception as e:
            logger.error(f"[DEBT_LEDGER] Could not seal the standard miners' closed weeks: {e}", exc_info=True)

    def amend_settled_segment(self, hotkey: str, segment_end_ms: int, payout_usd: float) -> bool:
        """Correct a settled segment's amount. Deliberate corrections only."""
        return self.weekly_seal_ledger.amend_settled(hotkey, segment_end_ms, payout_usd)

    def remove_settled_segment(self, hotkey: str, segment_end_ms: int) -> bool:
        """Drop a settled segment entirely. Deliberate corrections only."""
        return self.weekly_seal_ledger.remove_settled(hotkey, segment_end_ms)

    def get_weekly_seals_checkpoint_dict(self) -> dict:
        """Every sealed week and settled segment, JSON-ready, for the validator checkpoint."""
        return self.weekly_seal_ledger.to_checkpoint_dict()

    def sync_weekly_seals(self, weekly_seals_dict: dict) -> dict:
        """Merge the checkpoint's seal records so validators agree on what was sealed."""
        return self.weekly_seal_ledger.sync_from_checkpoint(weekly_seals_dict)

    def clear_weekly_seals_for_test(self) -> bool:
        """Drop every seal record, in memory and on disk. Unit tests only."""
        self.weekly_seal_ledger.clear_for_test()
        return True

    def get_dashboard(self, hotkey: str, checkpoints_time_ms: int) -> dict | None:
        dashboard: dict | None = None
        snapshot_time_ms = checkpoints_time_ms

        ledger = self.get_ledger(hotkey)
        if ledger:
            dashboard_checkpoints = {}
            for checkpoint in reversed(ledger.checkpoints):
                if checkpoint.timestamp_ms <= checkpoints_time_ms:
                    break
                snapshot_time_ms = max(snapshot_time_ms, checkpoint.timestamp_ms)
                timestamp = str(checkpoint.timestamp_ms)
                dashboard_checkpoint = checkpoint.to_dashboard()
                dashboard_checkpoints[timestamp] = dashboard_checkpoint

            dashboard = {
                "portfolio_return": ledger.get_current_portfolio_return(),
            }

            if dashboard_checkpoints:
                dashboard_checkpoints = dict(reversed(dashboard_checkpoints.items()))
                dashboard["checkpoints"] = dashboard_checkpoints
                dashboard["checkpoints_time_ms"] = snapshot_time_ms

        return dashboard

    def get_ledger_summary(self, hotkey: str) -> Optional[dict]:
        """
        Get summary stats for a specific ledger (avoids sending full checkpoint history).

        Args:
            hotkey: The miner's hotkey

        Returns:
            Summary dict with cumulative stats and latest checkpoint
        """
        ledger = self.debt_ledgers.get(hotkey)
        if not ledger:
            return None

        latest = ledger.get_latest_checkpoint()
        if not latest:
            return None

        return {
            'hotkey': hotkey,
            'total_checkpoints': len(ledger.checkpoints),
            'cumulative_emissions_alpha': ledger.get_cumulative_emissions_alpha(),
            'cumulative_emissions_tao': ledger.get_cumulative_emissions_tao(),
            'cumulative_emissions_usd': ledger.get_cumulative_emissions_usd(),
            'portfolio_return': ledger.get_current_portfolio_return(),
            'weighted_score': ledger.get_current_weighted_score(),
            'latest_checkpoint_ms': latest.timestamp_ms,
            'realized_pnl': latest.realized_pnl,
            'unrealized_pnl': latest.unrealized_pnl,
        }

    def get_all_summaries(self) -> Dict[str, dict]:
        """
        Get summary stats for all ledgers (efficient for UI/status checks).

        Returns:
            Dict mapping hotkey to summary dict
        """
        summaries = {}
        for hotkey in self.debt_ledgers:
            summary = self.get_ledger_summary(hotkey)
            if summary:
                summaries[hotkey] = summary
        return summaries

    def get_compressed_summaries(self) -> bytes:
        """
        Get pre-compressed debt ledger summaries as gzip bytes from cache.

        This method returns pre-compressed data that was cached during the last
        ledger build, providing instant RPC access without compression overhead.

        Returns:
            Cached compressed gzip bytes of debt ledger summaries JSON (empty bytes if cache not built yet)
        """
        return self._compressed_ledgers_cache

    # ========================================================================
    # SUB-LEDGER ACCESS METHODS (delegate to sub-managers)
    # ========================================================================

    def get_emissions_ledger(self, hotkey: str):
        """
        Get emissions ledger for a specific hotkey.

        Args:
            hotkey: The miner's hotkey

        Returns:
            EmissionsLedger instance, or None if not found
        """
        return self.emissions_ledger_manager.get_ledger(hotkey)

    def get_all_emissions_ledgers(self):
        """
        Get all emissions ledgers.

        Returns:
            Dict mapping hotkey to EmissionsLedger instance
        """
        return self.emissions_ledger_manager.get_all_ledgers()

    def get_penalty_ledger(self, hotkey: str):
        """
        Get penalty ledger for a specific hotkey.

        Args:
            hotkey: The miner's hotkey

        Returns:
            PenaltyLedger instance, or None if not found
        """
        return self.penalty_ledger_manager.get_penalty_ledger(hotkey)

    def get_all_penalty_ledgers(self):
        """
        Get all penalty ledgers.

        Returns:
            Dict mapping hotkey to PenaltyLedger instance
        """
        return self.penalty_ledger_manager.get_all_penalty_ledgers()

    # ========================================================================
    # CHECKPOINT SYNC METHODS (replace from the mothership checkpoint)
    # ========================================================================

    def sync_debt_ledgers(self, debt_ledgers_data: dict) -> int:
        """Replace all debt ledgers with the checkpoint's and persist. Returns ledger count."""
        synced = {hk: DebtLedger.from_dict(d) for hk, d in debt_ledgers_data.items()}
        self.debt_ledgers = synced
        self.save_to_disk(create_backup=False)
        self._update_compressed_ledgers_cache()
        logger.info(f"Synced {len(synced)} debt ledgers from checkpoint")
        return len(synced)

    def sync_emissions_ledgers(self, emissions_ledgers_data: dict) -> int:
        return self.emissions_ledger_manager.sync_from_checkpoint(emissions_ledgers_data)

    def sync_penalty_ledgers(self, penalty_ledgers_data: dict) -> int:
        return self.penalty_ledger_manager.sync_from_checkpoint(penalty_ledgers_data)

    # ========================================================================
    # PERSISTENCE METHODS
    # ========================================================================

    def _update_compressed_ledgers_cache(self):
        """
        Update the pre-compressed debt ledgers cache for instant RPC access.

        This method is called after build_debt_ledgers() completes.
        Caches compressed gzip bytes for zero-latency RPC responses.
        Pattern matches MinerStatisticsManager.generate_request_minerstatistics().
        """

        try:
            # Get all summaries
            summaries = self.get_all_summaries()

            # Serialize to JSON using CustomEncoder (handles datetime, BaseModel, etc.)
            json_str = json.dumps(summaries, cls=CustomEncoder)

            # Compress with gzip and cache
            self._compressed_ledgers_cache = gzip.compress(json_str.encode('utf-8'))

            logger.info(
                f"Updated compressed ledgers cache: {len(summaries)} ledgers, "
                f"{len(self._compressed_ledgers_cache)} bytes"
            )

        except Exception as e:
            logger.error(f"Error updating compressed ledgers cache: {e}", exc_info=True)
            # Keep old cache on error (don't clear it)

    def _get_ledger_path(self) -> str:
        """Get path for debt ledger file."""
        from vali_objects.vali_config import ValiConfig
        suffix = ValiBkpUtils.get_test_dir_suffix(self.running_unit_tests)
        base_path = ValiConfig.BASE_DIR + f"{suffix}/validation/debt_ledger.json"
        return base_path + ".gz"

    def save_to_disk(self, create_backup: bool = True):
        """
        Save debt ledgers to disk with atomic write (JSON format).

        Args:
            create_backup: Whether to create timestamped backup before overwrite
        """
        if not self.debt_ledgers:
            logger.warning("No debt ledgers to save")
            return

        ledger_path = self._get_ledger_path()

        # Build data structure with JSON serialization
        data = {
            "format_version": "1.0",
            "last_update_ms": int(time.time() * 1000),
            "ledgers": {hotkey: ledger.to_dict() for hotkey, ledger in self.debt_ledgers.items()}
        }

        # Atomic write: temp file -> move
        self._write_compressed(ledger_path, data)

        logger.info(f"Saved {len(self.debt_ledgers)} debt ledgers to {ledger_path}")

    def load_data_from_disk(self) -> int:
        """
        Load existing ledgers from disk (JSON format).

        Returns:
            Number of ledgers loaded
        """

        ledger_path = self._get_ledger_path()

        if not os.path.exists(ledger_path):
            logger.info("No existing debt ledger file found")
            return 0

        # Load data
        data = self._read_compressed(ledger_path)

        # Extract metadata
        metadata = {
            "last_update_ms": data.get("last_update_ms"),
            "format_version": data.get("format_version", "1.0")
        }

        # Reconstruct ledgers from JSON
        for hotkey, ledger_dict in data.get("ledgers", {}).items():
            ledger = DebtLedger.from_dict(ledger_dict)
            self.debt_ledgers[hotkey] = ledger

        logger.info(
            f"Loaded {len(self.debt_ledgers)} debt ledgers, "
            f"metadata: {metadata}, "
            f"last update: {TimeUtil.millis_to_formatted_date_str(metadata.get('last_update_ms', 0))}"
        )

        return len(self.debt_ledgers)

    def _write_compressed(self, path: str, data: dict):
        """Write JSON data compressed with gzip (atomic write via temp file)."""
        temp_path = path + ".tmp"
        with gzip.open(temp_path, 'wt', encoding='utf-8') as f:
            json.dump(data, f)
        shutil.move(temp_path, path)

    def _read_compressed(self, path: str) -> dict:
        """Read compressed JSON data."""

        with gzip.open(path, 'rt', encoding='utf-8') as f:
            return json.load(f)

    # ========================================================================
    # BUSINESS LOGIC - BUILD DEBT LEDGERS
    # ========================================================================

    def build_debt_ledgers(self, verbose: bool = False, delta_update: bool = True):
        """
        Build or update debt ledgers for all hotkeys using timestamp-based iteration.

        IMPORTANT: This method writes directly to self.debt_ledgers (normal Python dict).
        No IPC overhead! All mutations are in-place and fast.

        Iterates over TIMESTAMPS (perf ledger checkpoints), processing ALL hotkeys at each timestamp.
        Saves to disk after completion. Matches emissions ledger pattern.

        In order to create a debt checkpoint, we must have:
        - Corresponding emissions checkpoint for that timestamp
        - Corresponding penalty checkpoint for that timestamp
        - Corresponding perf checkpoint for that timestamp

        IMPORTANT: Builds candidate ledgers first, then atomically swaps them in to prevent race conditions
        where ledgers momentarily disappear during the build process.

        Args:
            verbose: Enable detailed logging
            delta_update: If True, only process new checkpoints since last update. If False, rebuild from scratch.
        """
        # Build into candidate dict to prevent race conditions (don't clear existing ledgers yet)
        if delta_update:
            # Delta update: start with copies of existing ledgers
            candidate_ledgers = {}
            for hotkey, existing_ledger in self.debt_ledgers.items():
                # Create a new DebtLedger with copies of existing checkpoints
                candidate_ledgers[hotkey] = DebtLedger(hotkey, checkpoints=list(existing_ledger.checkpoints))
        else:
            # Full rebuild: start from scratch
            candidate_ledgers = {}
            logger.info("Full rebuild mode: building new debt ledgers from scratch")

        # Read all perf ledgers from perf ledger client
        all_perf_ledgers: Dict[str, PerfLedger] = self._perf_ledger_client.get_perf_ledgers()

        if not all_perf_ledgers:
            logger.warning("No performance ledgers found")
            return

        # Pick a reference portfolio ledger (use the one with the most checkpoints for maximum coverage)
        reference_portfolio_ledger = None
        reference_hotkey = None
        max_checkpoints = 0

        for hotkey, portfolio_ledger in all_perf_ledgers.items():
            if portfolio_ledger and portfolio_ledger.cps:
                if len(portfolio_ledger.cps) > max_checkpoints:
                    max_checkpoints = len(portfolio_ledger.cps)
                    reference_portfolio_ledger = portfolio_ledger
                    reference_hotkey = hotkey

        if not reference_portfolio_ledger:
            logger.warning("No valid portfolio ledgers found with checkpoints")
            return

        logger.info(
            f"Using portfolio ledger from {reference_hotkey[:16]}...{reference_hotkey[-8:]} "
            f"as reference ({len(reference_portfolio_ledger.cps)} checkpoints, "
            f"target_cp_duration_ms: {reference_portfolio_ledger.target_cp_duration_ms}ms)"
        )

        target_cp_duration_ms = reference_portfolio_ledger.target_cp_duration_ms

        # Determine which checkpoints to process based on delta update mode
        # Find the ledger with the MOST checkpoints (longest history) to use as reference
        # This prevents truncating history when new miners register with few checkpoints
        last_processed_ms = 0
        if delta_update and candidate_ledgers:
            reference_ledger = None
            max_checkpoint_count = 0
            max_last_processed_ms = 0

            # Find ledger with most checkpoints
            for ledger in candidate_ledgers.values():
                if ledger.checkpoints:
                    checkpoint_count = len(ledger.checkpoints)
                    ledger_last_ms = ledger.checkpoints[-1].timestamp_ms

                    if checkpoint_count > max_checkpoint_count:
                        max_checkpoint_count = checkpoint_count
                        reference_ledger = ledger
                        last_processed_ms = ledger_last_ms

                    # Track maximum timestamp for sanity check
                    if ledger_last_ms > max_last_processed_ms:
                        max_last_processed_ms = ledger_last_ms

            if last_processed_ms > 0:
                # Sanity check: reference ledger (most checkpoints) should have the maximum timestamp
                # This validates that the longest-running miner is up-to-date
                assert last_processed_ms == max_last_processed_ms, (
                    f"Reference ledger (most checkpoints: {max_checkpoint_count}) has timestamp "
                    f"{TimeUtil.millis_to_formatted_date_str(last_processed_ms)}, but max timestamp across "
                    f"all ledgers is {TimeUtil.millis_to_formatted_date_str(max_last_processed_ms)}. "
                    f"This indicates the reference ledger is behind, which would cause history truncation."
                )

                logger.info(
                    f"Delta update mode: resuming from {TimeUtil.millis_to_formatted_date_str(last_processed_ms)} "
                    f"(reference ledger with {max_checkpoint_count} checkpoints)"
                )

        # Filter checkpoints to process
        perf_checkpoints_to_process = []
        for checkpoint in reference_portfolio_ledger.cps:
            # Skip active checkpoints (incomplete)
            if checkpoint.accum_ms != target_cp_duration_ms:
                continue

            checkpoint_ms = checkpoint.last_update_ms

            # Skip checkpoints we've already processed in delta update mode
            if delta_update and checkpoint_ms <= last_processed_ms:
                continue

            perf_checkpoints_to_process.append(checkpoint)

        if not perf_checkpoints_to_process:
            logger.info("No new checkpoints to process")
            return

        logger.info(
            f"Processing {len(perf_checkpoints_to_process)} checkpoints "
            f"(from {TimeUtil.millis_to_formatted_date_str(perf_checkpoints_to_process[0].last_update_ms)} "
            f"to {TimeUtil.millis_to_formatted_date_str(perf_checkpoints_to_process[-1].last_update_ms)})"
        )

        # Track all hotkeys we need to process (from perf ledgers)
        all_hotkeys_to_track = set(all_perf_ledgers.keys())

        # Optimization: Find earliest emissions timestamp across all hotkeys to skip early checkpoints
        earliest_emissions_ms = self.emissions_ledger_manager.get_earliest_emissions_timestamp()

        if earliest_emissions_ms:
            logger.info(
                f"Earliest emissions data starts at {TimeUtil.millis_to_formatted_date_str(earliest_emissions_ms)}"
            )

        # Iterate over TIMESTAMPS processing ALL hotkeys at each timestamp
        checkpoint_count = 0
        for perf_checkpoint in perf_checkpoints_to_process:
            checkpoint_count += 1
            checkpoint_start_time = time.time()

            # Skip this entire timestamp if it's before the earliest emissions data
            if earliest_emissions_ms and perf_checkpoint.last_update_ms < earliest_emissions_ms:
                if verbose:
                    logger.info(
                        f"Skipping checkpoint {checkpoint_count} at {TimeUtil.millis_to_formatted_date_str(perf_checkpoint.last_update_ms)} "
                        f"(before earliest emissions data)"
                    )
                continue

            hotkeys_processed_at_checkpoint = 0
            hotkeys_missing_data = []

            # Process ALL hotkeys at this timestamp
            for hotkey in all_hotkeys_to_track:
                # Get ledger for this hotkey
                portfolio_ledger = all_perf_ledgers.get(hotkey)
                if not portfolio_ledger or not portfolio_ledger.cps:
                    continue

                # CRITICAL FIX: Get THIS MINER'S checkpoint at the current timestamp,
                # not the reference checkpoint (which would use the same PnL for all miners)
                try:
                    miner_perf_checkpoint = portfolio_ledger.get_checkpoint_at_time(
                        perf_checkpoint.last_update_ms,
                        target_cp_duration_ms
                    )
                except ValueError as e:
                    raise ValueError(f"[hotkey={hotkey}] {e}") from e

                if not miner_perf_checkpoint:
                    continue  # This hotkey doesn't have a perf checkpoint at this timestamp

                # Get corresponding penalty checkpoint (efficient O(1) lookup)
                penalty_ledger = self.penalty_ledger_manager.get_penalty_ledger(hotkey)
                penalty_checkpoint = None
                if penalty_ledger:
                    penalty_checkpoint = penalty_ledger.get_checkpoint_at_time(miner_perf_checkpoint.last_update_ms, target_cp_duration_ms)

                # Get corresponding emissions checkpoint (efficient O(1) lookup)
                emissions_ledger = self.emissions_ledger_manager.get_ledger(hotkey)
                emissions_checkpoint = None
                if emissions_ledger:
                    emissions_checkpoint = emissions_ledger.get_checkpoint_at_time(miner_perf_checkpoint.last_update_ms, target_cp_duration_ms)

                # Check if this is a synthetic hotkey (subaccount)
                is_subaccount = entity_utils.is_synthetic_hotkey(hotkey)

                # Skip if we don't have penalty data
                if not penalty_checkpoint:
                    hotkeys_missing_data.append(hotkey)
                    continue

                # For non-synthetic hotkeys (regular miners, entity hotkeys), mainnet emissions are required
                # For synthetic hotkeys (subaccounts), emissions are optional (they don't receive on-chain emissions)
                if self.is_mainnet and not emissions_checkpoint and not is_subaccount:
                    hotkeys_missing_data.append(hotkey)
                    continue

                # Validate timestamps match
                if miner_perf_checkpoint.last_update_ms != perf_checkpoint.last_update_ms:
                    if verbose:
                        logger.warning(
                            f"Perf checkpoint timestamp mismatch for {hotkey}: "
                            f"expected {perf_checkpoint.last_update_ms}, got {miner_perf_checkpoint.last_update_ms}"
                        )
                    continue

                if penalty_checkpoint.last_processed_ms != miner_perf_checkpoint.last_update_ms:
                    if verbose:
                        logger.warning(
                            f"Penalty checkpoint timestamp mismatch for {hotkey}: "
                            f"expected {miner_perf_checkpoint.last_update_ms}, got {penalty_checkpoint.last_processed_ms}"
                        )
                    continue

                # Only validate emissions timestamp if we have an emissions checkpoint
                if emissions_checkpoint and emissions_checkpoint.chunk_end_ms != miner_perf_checkpoint.last_update_ms:
                    if verbose:
                        logger.warning(
                            f"Emissions checkpoint end time mismatch for {hotkey}: "
                            f"expected {miner_perf_checkpoint.last_update_ms}, got {emissions_checkpoint.chunk_end_ms}"
                        )
                    continue

                # Get or create debt ledger for this hotkey (from candidate ledgers)
                if hotkey in candidate_ledgers:
                    debt_ledger = candidate_ledgers[hotkey]
                else:
                    debt_ledger = DebtLedger(hotkey)

                # Skip if this hotkey already has a checkpoint at this timestamp (delta update safety check)
                if delta_update and debt_ledger.checkpoints:
                    last_checkpoint_ms = debt_ledger.checkpoints[-1].timestamp_ms
                    if miner_perf_checkpoint.last_update_ms <= last_checkpoint_ms:
                        if verbose:
                            logger.info(
                                f"Skipping checkpoint for {hotkey} at {miner_perf_checkpoint.last_update_ms} "
                                f"(already processed, last checkpoint: {last_checkpoint_ms})"
                            )
                        continue

                # Create unified debt checkpoint combining all three sources
                # CRITICAL: Use miner_perf_checkpoint (this miner's data), not perf_checkpoint (reference miner's data)

                # Handle emissions data - use zero values for synthetic hotkeys (subaccounts)
                if emissions_checkpoint and self.is_mainnet:
                    chunk_emissions_alpha = emissions_checkpoint.chunk_emissions
                    chunk_emissions_tao = emissions_checkpoint.chunk_emissions_tao
                    chunk_emissions_usd = emissions_checkpoint.chunk_emissions_usd
                    avg_alpha_to_tao_rate = emissions_checkpoint.avg_alpha_to_tao_rate
                    avg_tao_to_usd_rate = emissions_checkpoint.avg_tao_to_usd_rate
                    tao_balance_snapshot = emissions_checkpoint.tao_balance_snapshot
                    alpha_balance_snapshot = emissions_checkpoint.alpha_balance_snapshot
                else:
                    # Synthetic hotkeys (subaccounts) and testnet have zero emissions and zero rates
                    # Entity's real emissions will replace these during aggregation
                    chunk_emissions_alpha = 0.0
                    chunk_emissions_tao = 0.0
                    chunk_emissions_usd = 0.0
                    avg_alpha_to_tao_rate = 0.0
                    avg_tao_to_usd_rate = 0.0
                    tao_balance_snapshot = 0.0
                    alpha_balance_snapshot = 0.0

                debt_checkpoint = DebtCheckpoint(
                    timestamp_ms=miner_perf_checkpoint.last_update_ms,
                    # Emissions data (chunk only - cumulative calculated by summing)
                    chunk_emissions_alpha=chunk_emissions_alpha,
                    chunk_emissions_tao=chunk_emissions_tao,
                    chunk_emissions_usd=chunk_emissions_usd,
                    avg_alpha_to_tao_rate=avg_alpha_to_tao_rate,
                    avg_tao_to_usd_rate=avg_tao_to_usd_rate,
                    tao_balance_snapshot=tao_balance_snapshot,
                    alpha_balance_snapshot=alpha_balance_snapshot,
                    # Performance data - access attributes directly from THIS MINER'S PerfCheckpoint
                    portfolio_return=miner_perf_checkpoint.gain,  # Current portfolio multiplier
                    realized_pnl=miner_perf_checkpoint.realized_pnl,  # Realized PnL during this checkpoint period
                    unrealized_pnl=miner_perf_checkpoint.unrealized_pnl,  # Unrealized PnL during this checkpoint period
                    cumulative_fees_usd=miner_perf_checkpoint.cumulative_fees_usd,  # Unrealized PnL during this checkpoint period
                    max_drawdown=miner_perf_checkpoint.mdd,  # Max drawdown
                    max_portfolio_value=miner_perf_checkpoint.mpv,  # Max portfolio value achieved
                    open_ms=miner_perf_checkpoint.open_ms,
                    accum_ms=miner_perf_checkpoint.accum_ms,
                    n_updates=miner_perf_checkpoint.n_updates,
                    # Penalty data
                    drawdown_penalty=penalty_checkpoint.drawdown_penalty,
                    risk_profile_penalty=penalty_checkpoint.risk_profile_penalty,
                    min_collateral_penalty=penalty_checkpoint.min_collateral_penalty,
                    risk_adjusted_performance_penalty=penalty_checkpoint.risk_adjusted_performance_penalty,
                    all_time_calmar_penalty=penalty_checkpoint.all_time_calmar_penalty,
                    daily_consistency_penalty=penalty_checkpoint.daily_consistency_penalty,
                    total_penalty=penalty_checkpoint.total_penalty,
                    weekly_penalty=penalty_checkpoint.weekly_penalty,
                    challenge_period_status=penalty_checkpoint.challenge_period_status,
                )

                # Add checkpoint to candidate ledger (validates strict contiguity)
                debt_ledger.add_checkpoint(debt_checkpoint, target_cp_duration_ms)
                candidate_ledgers[hotkey] = debt_ledger  # Update candidate ledgers
                hotkeys_processed_at_checkpoint += 1

            # Log progress for this checkpoint
            checkpoint_elapsed = time.time() - checkpoint_start_time
            checkpoint_dt = datetime.fromtimestamp(perf_checkpoint.last_update_ms / 1000, tz=timezone.utc)
            logger.info(
                f"Checkpoint {checkpoint_count}/{len(perf_checkpoints_to_process)} "
                f"({checkpoint_dt.strftime('%Y-%m-%d %H:%M UTC')}): "
                f"{hotkeys_processed_at_checkpoint} hotkeys processed, "
                f"{len(hotkeys_missing_data)} missing data, "
                f"{checkpoint_elapsed:.2f}s"
            )

        # Build completed successfully - atomically swap candidate ledgers into production
        # This prevents race conditions where ledgers momentarily disappear during build
        logger.info(
            f"Build completed successfully: {checkpoint_count} checkpoints for {len(candidate_ledgers)} hotkeys. "
            f"Atomically updating debt ledgers..."
        )

        # Direct assignment to normal dict (no IPC overhead!)
        self.debt_ledgers = candidate_ledgers
        self._seal_standard_miner_weeks()

        # Aggregate entity debt ledgers before saving so entity ledgers are persisted and cached
        logger.info("Aggregating entity debt ledgers...")
        self.aggregate_entity_debt_ledgers(target_cp_duration_ms, verbose=verbose)

        # Save to disk after atomic swap and aggregation
        logger.info(f"Saving {len(self.debt_ledgers)} debt ledgers to disk...")
        self.save_to_disk(create_backup=False)

        # Update compressed ledgers cache for instant RPC access (matches MinerStatisticsManager pattern)
        logger.info("Updating compressed ledgers cache...")
        self._update_compressed_ledgers_cache()

        # Final summary
        logger.info(
            f"Debt ledgers updated: {checkpoint_count} checkpoints processed, "
            f"{len(self.debt_ledgers)} hotkeys tracked "
            f"(target_cp_duration_ms: {target_cp_duration_ms}ms)"
        )

    def aggregate_entity_debt_ledgers(self, target_cp_duration_ms: int, verbose: bool = False):
        """
        Aggregate debt ledgers from all active subaccounts under their entity hotkeys.

        This method should be called after build_debt_ledgers() completes to ensure
        all subaccount ledgers are up-to-date before aggregation.

        For each entity:
        - Get all active subaccounts
        - Aggregate their debt ledgers timestamp by timestamp
        - Store aggregated ledger under entity_hotkey

        Aggregation rules:
        - Sum: emissions, realized PnL, fees, open_ms, n_updates, balances
        - Weighted average: portfolio_return (weighted by max_portfolio_value)
        - Worst case: max_drawdown (take minimum)
        - Max: max_portfolio_value (sum across subaccounts)
        - Ignore: penalties, unrealized pnl

        Args:
            target_cp_duration_ms: Target checkpoint duration in milliseconds
            verbose: Enable detailed logging
        """
        try:
            # Get all registered entities
            all_entities = self._entity_client.get_all_entities()

            if not all_entities:
                logger.info("No entities registered - skipping entity aggregation")
                return

            logger.info(f"Aggregating debt ledgers for {len(all_entities)} entities")

            _earning_statuses = {status for b in MinerBucket if b.is_subaccount_earning for status in b.statuses}

            # Get frozen perf ledgers and convert to debt ledgers grouped by entity
            # Manually conver them to debt ledger checkpoints to reuse realized hwm gated emissions
            frozen_perf_ledgers = self._perf_ledger_client.get_frozen_ledgers()
            entity_to_frozen_debt_ledgers: Dict[str, list] = {}
            for synthetic_hotkey, perf_ledger in frozen_perf_ledgers.items():
                entity_hk, _ = entity_utils.parse_synthetic_hotkey(synthetic_hotkey)
                if entity_hk is None or not perf_ledger.cps:
                    continue

                # The penalty ledger outlives elimination (only an account switch deletes it), so
                # a pro subaccount's withheld weeks stay withheld instead of being paid in full
                # the moment its perf ledger is frozen.
                penalty_ledger = self.penalty_ledger_manager.get_penalty_ledger(synthetic_hotkey)

                debt_checkpoints = []
                # Ledgers are only frozen for earning buckets, so a checkpoint the penalty ledger
                # did not stamp with an earning status inherits the last earning one this hotkey
                # actually held. Hard-coding SUBACCOUNT_FUNDED here would silently move a frozen
                # PRO_FUNDED subaccount off the soft-breach track and forfeit its escrow.
                last_earning_status = MinerBucket.SUBACCOUNT_FUNDED.value
                if penalty_ledger:
                    for penalty_cp in penalty_ledger.checkpoints:
                        if penalty_cp.challenge_period_status in _earning_statuses:
                            last_earning_status = penalty_cp.challenge_period_status

                for cp in perf_ledger.cps:
                    if cp.accum_ms != target_cp_duration_ms:
                        continue
                    penalty_cp = (
                        penalty_ledger.get_checkpoint_at_time(cp.last_update_ms, target_cp_duration_ms)
                        if penalty_ledger else None
                    )
                    frozen_status = last_earning_status
                    if penalty_cp and penalty_cp.challenge_period_status in _earning_statuses:
                        frozen_status = penalty_cp.challenge_period_status

                    debt_cp = DebtCheckpoint(
                        timestamp_ms=cp.last_update_ms,
                        realized_pnl=cp.realized_pnl,
                        cumulative_fees_usd=cp.cumulative_fees_usd,
                        weekly_penalty=penalty_cp.weekly_penalty if penalty_cp else 1.0,
                        challenge_period_status=frozen_status,
                        max_portfolio_value=cp.mpv,
                        max_drawdown=cp.mdd,
                        portfolio_return=cp.gain,
                        open_ms=cp.open_ms,
                        accum_ms=cp.accum_ms,
                        n_updates=cp.n_updates,
                    )
                    debt_checkpoints.append(debt_cp)

                if debt_checkpoints:
                    frozen_debt_ledger = DebtLedger(hotkey=synthetic_hotkey, checkpoints=debt_checkpoints)
                    if entity_hk not in entity_to_frozen_debt_ledgers:
                        entity_to_frozen_debt_ledgers[entity_hk] = []
                    entity_to_frozen_debt_ledgers[entity_hk].append((synthetic_hotkey, frozen_debt_ledger))

            if entity_to_frozen_debt_ledgers:
                logger.info(f"Converted frozen perf ledgers to debt ledgers for {len(entity_to_frozen_debt_ledgers)} entities")

            entity_count = 0
            for entity_hotkey, entity_data in all_entities.items():
                # Get active subaccounts for this entity
                active_subaccounts = [sa for sa in entity_data.get('subaccounts', {}).values()
                                     if sa.get('status') == 'active' and sa.get('reg_fee_theta', 0) > 0]

                has_frozen_ledgers = entity_hotkey in entity_to_frozen_debt_ledgers
                if not active_subaccounts and not has_frozen_ledgers:
                    if verbose:
                        logger.info(f"Entity {entity_hotkey} has no active subaccounts or frozen ledgers - skipping")
                    continue

                # Built over every subaccount rather than only the active ones. An eliminated
                # subaccount still reaches this aggregation through its frozen ledger, and its
                # closed weeks get sealed below;
                subaccount_payout_scale = {}
                for subaccount in entity_data.get('subaccounts', {}).values():
                    synthetic_hotkey = subaccount.get('synthetic_hotkey')
                    if not synthetic_hotkey:
                        continue

                    scale = entity_utils.pro_payout_scale(
                        subaccount.get('standard_account_size'), subaccount.get('pro_account_size'),
                        subaccount.get('payout_scale')
                    )
                    if scale != 1.0:
                        subaccount_payout_scale[synthetic_hotkey] = scale

                # Get debt ledgers for all active subaccounts
                subaccount_ledgers = []
                for subaccount in active_subaccounts:
                    synthetic_hotkey = subaccount.get('synthetic_hotkey')
                    if not synthetic_hotkey:
                        continue

                    ledger = self.debt_ledgers.get(synthetic_hotkey)
                    if ledger and ledger.checkpoints:
                        subaccount_ledgers.append((synthetic_hotkey, ledger))

                # Add frozen debt ledgers for this entity
                frozen_ledgers_for_entity = entity_to_frozen_debt_ledgers.get(entity_hotkey, [])
                subaccount_ledgers.extend(frozen_ledgers_for_entity)

                if not subaccount_ledgers:
                    if verbose:
                        logger.info(
                            f"Entity {entity_hotkey} has {len(active_subaccounts)} active subaccounts "
                            f"but no debt ledgers found - skipping"
                        )
                    continue

                # Collect all unique timestamps across all subaccount ledgers
                all_timestamps = set()
                for _, ledger in subaccount_ledgers:
                    for checkpoint in ledger.checkpoints:
                        all_timestamps.add(checkpoint.timestamp_ms)

                if not all_timestamps:
                    continue

                # Sort timestamps chronologically
                sorted_timestamps = sorted(all_timestamps)

                entity_emissions_ledger = self.emissions_ledger_manager.get_ledger(entity_hotkey)

                # Compute entity collateral penalty: current_collateral / required_collateral (capped at 1.0).
                # If nothing is required, no penalty. If current is unavailable, treat as 0.
                try:
                    required_collateral = self._entity_collateral_client.compute_entity_required_collateral(entity_hotkey)
                    current_collateral = self._entity_collateral_client.get_cached_collateral(entity_hotkey)
                except Exception as e:
                    logger.warning(f"Failed to fetch entity collateral for {entity_hotkey}: {e}")
                    required_collateral = 0.0
                    current_collateral = None

                entity_collateral_penalty = 1.0 if required_collateral <= 0 else min(1.0, (current_collateral or 0.0) / required_collateral)
                if entity_collateral_penalty < 1.0:
                    current_str = "unavailable" if current_collateral is None else f"{current_collateral:.4f} theta"
                    logger.info(
                        f"[ENTITY_COLLATERAL_PENALTY] Entity {entity_hotkey}: penalty {entity_collateral_penalty:.4f} "
                        f"(collateral {current_str} / required {required_collateral:.4f} theta, "
                        f"shortfall {required_collateral - (current_collateral or 0.0):.4f} theta)"
                    )

                # Track per-subaccount HWM state for realized PnL across checkpoints, plus the
                # escrow holding payouts withheld by a soft breach until a clean week releases them
                subaccount_cum_realized = {hk: 0.0 for hk, _ in subaccount_ledgers}
                subaccount_hwm = {hk: 0.0 for hk, _ in subaccount_ledgers}
                subaccount_escrow = {hk: 0.0 for hk, _ in subaccount_ledgers}
                # cumulative_fees_usd runs from ledger inception, but cum_realized only starts
                # accumulating at the first earning checkpoint. Without a baseline, a subaccount
                # that ran a pro challenge on this account would have the challenge's fees
                # subtracted from its funded earnings.
                subaccount_fee_baseline = {
                    hk: ledger.fee_baseline_at_first_earning() for hk, ledger in subaccount_ledgers
                }

                # Payouts settled early because an account switch was about to wipe the account
                # they were traded on.
                pending_settled = {}
                for subaccount in entity_data.get('subaccounts', {}).values():
                    synthetic_hotkey = subaccount.get('synthetic_hotkey')
                    if not synthetic_hotkey:
                        continue
                    segments = self.weekly_seal_ledger.get_settled(synthetic_hotkey)
                    if segments:
                        pending_settled[synthetic_hotkey] = segments

                # Pin every week that has already closed before reading the context back, so the
                # decision this build would make becomes the settled one exactly once.
                self._seal_closed_weeks(subaccount_ledgers, subaccount_payout_scale)

                # Widen each subaccount's weekly penalty across its whole payout week: a breach is
                # only stamped on the breaching checkpoint, so the worst value in a week governs it.
                # Sealed weeks come back verbatim rather than recomputed.
                subaccount_week_context = {
                    synthetic_hotkey: ledger.weekly_payout_context(
                        subaccount_payout_scale.get(synthetic_hotkey, 1.0),
                        sealed=self.weekly_seal_ledger.get_sealed(synthetic_hotkey),
                    )
                    for synthetic_hotkey, ledger in subaccount_ledgers
                }
                # A week with no checkpoints of its own has no sealed ratio to honor, so it falls
                # back to the account's current one rather than to an unscaled 1.0.
                subaccount_default_week = {
                    synthetic_hotkey: WeeklyPayoutContext(
                        payout_scale=subaccount_payout_scale.get(synthetic_hotkey, 1.0)
                    )
                    for synthetic_hotkey, _ledger in subaccount_ledgers
                }

                # Create aggregated checkpoints for each timestamp
                aggregated_checkpoints = []
                settled_pending_usd = 0.0
                for timestamp_ms in sorted_timestamps:
                    # Collect earning checkpoints from all subaccounts at this timestamp
                    checkpoints_at_time = []
                    agg_realized_pnl = 0.0
                    week_start_ms = TimeUtil.ms_at_start_of_week(timestamp_ms - 1)
                    for synthetic_hotkey, ledger in subaccount_ledgers:
                        try:
                            checkpoint = ledger.get_checkpoint_at_time(timestamp_ms, target_cp_duration_ms)
                        except ValueError as e:
                            raise ValueError(f"[hotkey={synthetic_hotkey}] {e}") from e
                        if checkpoint and checkpoint.challenge_period_status in _earning_statuses:
                            checkpoints_at_time.append(checkpoint)
                            week = subaccount_week_context[synthetic_hotkey].get(
                                week_start_ms, subaccount_default_week[synthetic_hotkey]
                            )

                            # Settle the escrow on the week's first earning checkpoint. Releasing
                            # at the start of the week rather than the end keeps the whole balance
                            # inside the week the weight calculator reads it in, and the decision
                            # itself comes from the full-week penalty resolved above.
                            if timestamp_ms == week.first_earning_ms:
                                # Forfeiture is deliberately dropped here: nothing is withheld at this
                                # call (withheld=0.0), and a forfeited balance only has to leave the
                                # escrow, which the carried-forward value already does. Only releases
                                # add to realized PnL. The payout path reports forfeiture instead.
                                released, subaccount_escrow[synthetic_hotkey], _forfeited = apply_deferral(
                                    subaccount_escrow[synthetic_hotkey],
                                    0.0,
                                    track=week.track,
                                    week_penalty=week.weekly_penalty,
                                )
                                agg_realized_pnl += released

                            subaccount_cum_realized[synthetic_hotkey] += checkpoint.realized_pnl

                            fees_since_earning = (
                                checkpoint.cumulative_fees_usd - subaccount_fee_baseline[synthetic_hotkey]
                            )

                            net_realized = subaccount_cum_realized[synthetic_hotkey] - fees_since_earning
                            if net_realized > subaccount_hwm[synthetic_hotkey]:
                                delta = net_realized - subaccount_hwm[synthetic_hotkey]
                                subaccount_hwm[synthetic_hotkey] = net_realized

                                # Price the delta at the scale in force at *this* checkpoint, not
                                # the week's: a subaccount promoting mid-week trades part of it on
                                # the standard payout basis and the rest on the pro one. The ratio
                                # comes from the week rather than the live map so that a sealed
                                # week keeps paying at the ratio it settled at even after the
                                # account is resized; the per-checkpoint bucket gate still decides
                                # whether it applies at all.
                                scale = DebtLedger.checkpoint_payout_scale(
                                    checkpoint, week.payout_scale
                                )
                                # Withholds only in the buckets it governs, so
                                # a subaccount promoted mid-week is paid in
                                # full for the stretch it traded before the pro rules applied to
                                # it.
                                penalty = DebtLedger.checkpoint_weekly_penalty(
                                    checkpoint, week.weekly_penalty
                                )
                                # The HWM advances on gross terms; the blocked portion is held in
                                # escrow instead, so netting the HWM down would pay it twice.
                                owed = delta * scale
                                earned = owed * penalty
                                agg_realized_pnl += earned
                                if week.track is WeekTrack.ON_TRACK:
                                    subaccount_escrow[synthetic_hotkey] += owed - earned

                    # Drain every segment settled at or before this checkpoint. These are already
                    # settled dollars - scaled, penalized and past their high water mark - so they
                    # are added to the aggregate as-is rather than run back through the HWM above.
                    for segments in pending_settled.values():
                        while segments and segments[0].segment_end_ms <= timestamp_ms:
                            settled_pending_usd += segments.pop(0).payout_usd

                    # An aggregated checkpoint is built out of the subaccount checkpoints at this
                    # timestamp and cannot be synthesized without them. A settled segment drained
                    # into a skipped slot therefore stays pending and lands on the next checkpoint
                    # that is emitted, which keeps it inside the payout week it was earned in.
                    if not checkpoints_at_time:
                        continue

                    agg_realized_pnl += settled_pending_usd
                    settled_pending_usd = 0.0

                    # Get entity emissions checkpoint for this timestamp
                    entity_emissions_cp = entity_emissions_ledger.get_checkpoint_at_time(timestamp_ms, target_cp_duration_ms) if entity_emissions_ledger else None

                    # Aggregate fields across all subaccounts at this timestamp
                    # Sum additive fields
                    # Use entity emissions if available, otherwise zero (for newly registered entities)
                    chunk_emissions_alpha = getattr(entity_emissions_cp, "chunk_emissions", 0.0)
                    chunk_emissions_tao = getattr(entity_emissions_cp, "chunk_emissions_tao", 0.0)
                    chunk_emissions_usd = getattr(entity_emissions_cp, "chunk_emissions_usd", 0.0)
                    alpha_to_tao_rate = getattr(entity_emissions_cp, "avg_alpha_to_tao_rate", 0.0)
                    tao_to_usd_rate = getattr(entity_emissions_cp, "avg_tao_to_usd_rate", 0.0)
                    tao_balance = getattr(entity_emissions_cp, "tao_balance_snapshot", 0.0)
                    alpha_balance = getattr(entity_emissions_cp, "alpha_balance_snapshot", 0.0)
                    agg_unrealized_pnl = 0.0    # ignore unrealized pnl
                    agg_cumulative_fees_usd = 0.0    # ignore fees - included in agg realized pnl
                    agg_max_portfolio_value = sum(cp.max_portfolio_value for cp in checkpoints_at_time)
                    agg_open_ms = sum(cp.open_ms for cp in checkpoints_at_time)
                    agg_n_updates = sum(cp.n_updates for cp in checkpoints_at_time)

                    # Weighted average for portfolio_return (weighted by max_portfolio_value)
                    total_weight = sum(cp.max_portfolio_value for cp in checkpoints_at_time)
                    if total_weight > 0:
                        agg_portfolio_return = sum(
                            cp.portfolio_return * cp.max_portfolio_value
                            for cp in checkpoints_at_time
                        ) / total_weight
                    else:
                        # If no weight, use simple average
                        agg_portfolio_return = sum(cp.portfolio_return for cp in checkpoints_at_time) / len(checkpoints_at_time)

                    # Worst case for max_drawdown (minimum = worst drawdown)
                    agg_max_drawdown = min(cp.max_drawdown for cp in checkpoints_at_time)

                    # Use entity's actual challenge period bucket status, not aggregate of subaccounts
                    bucket = self._challengeperiod_client.get_miner_bucket(entity_hotkey)
                    entity_bucket = str(bucket.value) if bucket else "unknown"

                    # Use accum_ms from first checkpoint (should be same for all at this timestamp)
                    agg_accum_ms = checkpoints_at_time[0].accum_ms

                    # Create aggregated checkpoint
                    aggregated_checkpoint = DebtCheckpoint(
                        timestamp_ms=timestamp_ms,
                        # Emissions
                        chunk_emissions_alpha=chunk_emissions_alpha,
                        chunk_emissions_tao=chunk_emissions_tao,
                        chunk_emissions_usd=chunk_emissions_usd,
                        avg_alpha_to_tao_rate=alpha_to_tao_rate,
                        avg_tao_to_usd_rate=tao_to_usd_rate,
                        tao_balance_snapshot=tao_balance,
                        alpha_balance_snapshot=alpha_balance,
                        # Performance
                        portfolio_return=agg_portfolio_return,
                        realized_pnl=agg_realized_pnl,
                        unrealized_pnl=agg_unrealized_pnl,
                        cumulative_fees_usd=agg_cumulative_fees_usd,
                        max_drawdown=agg_max_drawdown,
                        max_portfolio_value=agg_max_portfolio_value,
                        open_ms=agg_open_ms,
                        accum_ms=agg_accum_ms,
                        n_updates=agg_n_updates,
                        # Penalties: only entity collateral penalty applies at the entity level
                        drawdown_penalty=1.0,
                        risk_profile_penalty=1.0,
                        min_collateral_penalty=entity_collateral_penalty,
                        risk_adjusted_performance_penalty=1.0,
                        total_penalty=entity_collateral_penalty,
                        challenge_period_status=entity_bucket,
                    )

                    aggregated_checkpoints.append(aggregated_checkpoint)

                # A segment settled after the last checkpoint has nowhere to land yet. It is not
                # lost: this aggregation is rebuilt from the seal ledger on every build, so the
                # next one places it once a checkpoint exists past the switch.
                leftover = settled_pending_usd + sum(
                    segment.payout_usd for segments in pending_settled.values() for segment in segments
                )
                if leftover:
                    logger.info(
                        f"Entity {entity_hotkey} has ${leftover:.2f} of settled segments past its "
                        f"last checkpoint; they will be aggregated once checkpoints catch up"
                    )

                if not aggregated_checkpoints:
                    continue

                # Create aggregated debt ledger for entity
                entity_ledger = DebtLedger(entity_hotkey, checkpoints=aggregated_checkpoints)

                # Store in debt_ledgers dict
                self.debt_ledgers[entity_hotkey] = entity_ledger
                entity_count += 1

                if verbose:
                    logger.info(
                        f"Aggregated {len(aggregated_checkpoints)} checkpoints for entity {entity_hotkey} "
                        f"from {len(subaccount_ledgers)} active subaccounts"
                    )

            logger.info(
                f"Entity aggregation completed: {entity_count} entities aggregated "
                f"({len(all_entities) - entity_count} skipped with no data)"
            )

        except Exception as e:
            logger.error(f"Error aggregating entity debt ledgers: {e}", exc_info=True)
