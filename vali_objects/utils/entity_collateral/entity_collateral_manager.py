# developer: Taoshi Inc
# Copyright (c) 2024 Taoshi Inc
"""
EntityCollateralManager - Core business logic for entity cross-margin collateral.

Manages:
- Background refresh of entity collateral balances from on-chain contracts
- On-disk caching of collateral balances for low-latency order gating
- Cross-margin exposure calculation across entity subaccounts
- Collateral slashing on subaccount realized losses
- Order rejection when entity cross-margin is fully utilized

This manager is wrapped by EntityCollateralServer which exposes methods via RPC.
"""

import itertools
import threading
import uuid
from bisect import bisect_right
from typing import Dict, Optional, Tuple

from time_util.time_util import TimeUtil

from shared_objects.cache_controller import CacheController
from entity_management.entity_utils import is_synthetic_hotkey, parse_synthetic_hotkey
from vali_objects.enums.miner_bucket_enum import MinerBucket
from vali_objects.utils.vali_bkp_utils import ValiBkpUtils
from vali_objects.utils.vali_utils import ValiUtils
from vali_objects.vali_config import ValiConfig, RPCConnectionMode
from shared_objects.log import logger


class EntityCollateralManager(CacheController):
    """
    Core business logic for entity cross-margin collateral.

    Maintains an on-disk cache of entity collateral balances, refreshed
    periodically from on-chain contracts. Provides fast lookups for
    order gating and cross-margin calculations.

    Pattern follows other managers (EntityManager, MDDChecker):
    - Manager holds all business logic
    - Server wraps this and exposes via RPC
    - Local dicts for performance
    - Disk persistence via JSON
    """

    # Longer than a withdrawal takes: one whose end never arrived (a restart) stops counting after it
    WITHDRAWAL_MAX_MS = 60 * 60 * 1000
    # Longer than a creation or promotion takes: a hold whose release never arrived stops counting after it
    HOLD_MAX_MS = 10 * 60 * 1000
    # Two refreshes: an order recomputes every subaccount's margin when the last full computation is older
    MARGINS_MAX_AGE_MS = 2 * ValiConfig.ENTITY_COLLATERAL_CACHE_REFRESH_S * 1000

    def __init__(
        self,
        *,
        running_unit_tests: bool = False,
        connection_mode: RPCConnectionMode = RPCConnectionMode.RPC,
    ):
        """
        Initialize EntityCollateralManager.

        Args:
            running_unit_tests: Whether running in test mode
            connection_mode: RPCConnectionMode.LOCAL for tests, RPCConnectionMode.RPC for production
        """
        super().__init__(running_unit_tests, connection_mode)
        self.running_unit_tests = running_unit_tests
        self.connection_mode = connection_mode

        # RPC clients (created internally, forward compatibility pattern)
        from entity_management.entity_client import EntityClient
        from vali_objects.contract.contract_client import ContractClient
        from vali_objects.position_management.position_manager_client import PositionManagerClient
        from vali_objects.miner_account.miner_account_client import MinerAccountClient
        from vali_objects.challenge_period.challengeperiod_client import ChallengePeriodClient

        self._entity_client = EntityClient(connection_mode=connection_mode, connect_immediately=False)
        self._contract_client = ContractClient(connection_mode=connection_mode, connect_immediately=False,
                                               running_unit_tests=running_unit_tests)
        self._position_client = PositionManagerClient(connection_mode=connection_mode, connect_immediately=False,
                                                      running_unit_tests=running_unit_tests)
        self._miner_account_client = MinerAccountClient(connection_mode=connection_mode)
        self._challenge_period_client = ChallengePeriodClient(connection_mode=connection_mode,
                                                              running_unit_tests=running_unit_tests)

        # In-memory cache: entity_hotkey -> deposited collateral in theta
        self._collateral_cache: Dict[str, float] = {}
        self._cache_lock = threading.RLock()

        # Slash tracking: synthetic_hotkey -> {cumulative_realized_loss, cumulative_slashed, written_off_loss}
        self._slash_tracking: Dict[str, Dict[str, float]] = {}
        self._slash_lock = threading.RLock()
        # Slash under way: entity_hotkey -> theta marked as slashed that may not have left the on-chain balance yet
        self._slashing_theta: Dict[str, float] = {}
        # Withdrawal under way: entity_hotkey -> (theta, when it began)
        self._withdrawing: Dict[str, Tuple[float, int]] = {}
        # Fee checked but not recorded yet: token -> (entity_hotkey, theta, when held)
        self._held: Dict[str, Tuple[str, float, int]] = {}
        # Slash marked but not known to have landed or not: entity_hotkey -> the slash and the marks it made, kept on
        # disk until the contract's outcome for it settles it (see _settle_unconfirmed_slash)
        self._unconfirmed_slashes: Dict[str, dict] = {}
        # Margin each subaccount holds, from the last full computation and the orders checked since:
        # entity_hotkey -> {synthetic_hotkey: (theta, seq)}, with when the full computation ran
        self._margins: Dict[str, Dict[str, Tuple[float, int]]] = {}
        self._margins_ms: Dict[str, int] = {}
        self._margin_lock = threading.Lock()
        self._margin_seq = itertools.count(1)

        # File locations
        self._cache_file = ValiBkpUtils.get_entity_collateral_cache_file_location(running_unit_tests)
        self._slash_file = ValiBkpUtils.get_entity_slash_tracking_file_location(running_unit_tests)
        self._unconfirmed_file = ValiBkpUtils.get_entity_unconfirmed_slashes_file_location(running_unit_tests)

        # Fallback intraday drawdown threshold, used when a subaccount's bucket is unknown.
        # A bucket's own threshold is the elimination threshold actually applied to it, so it is
        # also the maximum loss that can ever be slashed from that subaccount.
        self.mdd_percent = ValiConfig.FUNDED_INTRADAY_DRAWDOWN_THRESHOLD

        # Load persisted state from disk
        self._collateral_cache = self._load_cache_from_disk()
        self._slash_tracking = self._load_slash_tracking_from_disk()
        self._unconfirmed_slashes = self._load_unconfirmed_slashes()
        # Owed until settled: the marks have taken it out of the pending slashes
        for entity_hotkey, record in self._unconfirmed_slashes.items():
            self._slashing_theta[entity_hotkey] = record["theta"]

        logger.info(
            f"[ENTITY_COLLATERAL] Initialized with {len(self._collateral_cache)} cached entities, "
            f"{len(self._slash_tracking)} slash records"
        )

    # ==================== Cache Management ====================

    def refresh_collateral_cache(self) -> str | None:
        """
        Refresh cached collateral balances for all known entities from on-chain contracts.

        Called periodically by the daemon. Reads each entity's collateral balance
        from the ContractClient and writes results to the on-disk cache.

        Returns:
            Number of entities refreshed.
        """
        all_entities = self._entity_client.get_all_entities()
        if not all_entities:
            return None

        refreshed = 0
        for entity_hotkey in all_entities:
            try:
                balance_theta = self._contract_client.get_miner_collateral_balance(entity_hotkey)
                if balance_theta is not None:
                    # Fees and realized losses still to be slashed are taken off the cached balance
                    balance_theta = max(0.0, balance_theta - sum(self._pending_theta(entity_hotkey)))
                    with self._cache_lock:
                        self._collateral_cache[entity_hotkey] = balance_theta
                    refreshed += 1
            except Exception as e:
                logger.warning(f"[ENTITY_COLLATERAL] Failed to refresh collateral for {entity_hotkey}: {e}")

        self._save_cache_to_disk()
        logger.info(f"[ENTITY_COLLATERAL] Refreshed collateral cache for {refreshed}/{len(all_entities)} entities")
        return self._to_slack_message(self._collateral_cache)

    def get_cached_collateral(self, entity_hotkey: str) -> Optional[float]:
        """
        Get the cached collateral balance for an entity (fast local lookup), less a withdrawal under way.

        Args:
            entity_hotkey: The entity's hotkey.

        Returns:
            Deposited collateral in theta, or None if entity not found in cache.
        """
        with self._cache_lock:
            cached = self._collateral_cache.get(entity_hotkey)
            theta, began_ms = self._withdrawing.get(entity_hotkey, (0.0, 0))
        if cached is None or TimeUtil.now_in_millis() - began_ms > self.WITHDRAWAL_MAX_MS:
            return cached
        return max(0.0, cached - theta)

    def set_withdrawing_theta(self, entity_hotkey: str, theta: float) -> None:
        """
        Take theta off the cached balance while its withdrawal is checked and sent, 0 once that is over. Set before the
        withdrawal reads what the entity owes.
        """
        with self._cache_lock:
            self._withdrawing.pop(entity_hotkey, None)
            if theta > 0:
                self._withdrawing[entity_hotkey] = (theta, TimeUtil.now_in_millis())

    def hold_collateral(self, entity_hotkey: str, theta: float) -> Optional[str]:
        """
        Count a fee as owed, for a withdrawal, from before the entity's balance is checked for it until
        release_collateral once it is recorded or refused. Taken under the lock set_withdrawing_theta takes.
        """
        if theta <= 0:
            return None
        token = uuid.uuid4().hex
        with self._cache_lock:
            self._held[token] = (entity_hotkey, theta, TimeUtil.now_in_millis())
        return token

    def release_collateral(self, token: Optional[str]) -> None:
        """End a hold taken by hold_collateral."""
        if token is None:
            return
        with self._cache_lock:
            self._held.pop(token, None)

    def _held_theta(self, entity_hotkey: str) -> float:
        now_ms = TimeUtil.now_in_millis()
        with self._cache_lock:
            for token, (_, _, held_ms) in list(self._held.items()):
                if now_ms - held_ms > self.HOLD_MAX_MS:
                    del self._held[token]
            return sum(theta for hotkey, theta, _ in self._held.values() if hotkey == entity_hotkey)

    def get_entity_collateral_headroom(self, entity_hotkey: str) -> Optional[float]:
        """
        Collateral an entity has spare, in theta: deposited minus what its subaccounts require.

        This is the ceiling on further risk the entity can take on across all its subaccounts,
        so it bounds order sizing just as the per-subaccount caps do.

        Returns None when the entity's balance is unknown (not in the cache), which callers must
        treat as "cannot tell", not as zero headroom.
        """
        deposited = self.get_cached_collateral(entity_hotkey)
        if deposited is None:
            return None
        return max(0.0, deposited - self.compute_entity_required_collateral(entity_hotkey))

    def offset_collateral_cache(self, entity_hotkey: str, theta: float, balance_if_missing: Optional[float] = None) -> None:
        """
        Adjust the cached collateral balance for an entity by a signed amount.

        Positive theta increments (e.g. refunding a previously reserved amount).
        Negative theta decrements (e.g. reserving a registration fee at subaccount
        creation, which the daemon later settles on-chain).
        The resulting balance is clamped at 0.

        Args:
            entity_hotkey: The entity's hotkey.
            theta: Signed amount in theta. Positive increments; negative decrements.
            balance_if_missing: For an entity not in the cache yet (one registered since the last refresh), the
                balance to offset from, e.g. the on-chain balance just read. Without it a missing entity is left out.
        """
        with self._cache_lock:
            if entity_hotkey in self._collateral_cache:
                self._collateral_cache[entity_hotkey] = max(0.0, self._collateral_cache[entity_hotkey] + theta)
            elif balance_if_missing is not None:
                self._collateral_cache[entity_hotkey] = max(0.0, balance_if_missing + theta)

    def _load_cache_from_disk(self) -> Dict[str, float]:
        """
        Load the entity collateral cache from disk.

        Returns:
            Dict mapping entity_hotkey -> deposited_collateral_theta.
        """
        try:
            data = ValiUtils.get_vali_json_file_dict(self._cache_file)
            if isinstance(data, dict):
                return {k: float(v) for k, v in data.items()}
        except Exception as e:
            logger.warning(f"[ENTITY_COLLATERAL] Failed to load cache from disk: {e}")
        return {}

    def _save_cache_to_disk(self) -> None:
        """
        Persist the current in-memory collateral cache to disk.
        """
        with self._cache_lock:
            data = dict(self._collateral_cache)
        try:
            ValiBkpUtils.write_file(self._cache_file, data)
        except Exception as e:
            logger.error(f"[ENTITY_COLLATERAL] Failed to save cache to disk: {e}")

    def _load_slash_tracking_from_disk(self) -> Dict[str, Dict[str, float]]:
        """
        Load the slash tracking data from disk.

        Returns:
            Dict mapping synthetic_hotkey -> {cumulative_realized_loss, cumulative_slashed}, with eliminated_bucket and
            eliminated_max_slash for a subaccount eliminated owing its slash (see try_slash_on_elimination), and
            written_off_loss once its losses have been summed with those of its earlier accounts (see _pending_slashes).
        """
        try:
            data = ValiUtils.get_vali_json_file_dict(self._slash_file)
            if isinstance(data, dict):
                result = {}
                for k, v in data.items():
                    if isinstance(v, dict):
                        # New format: {cumulative_realized_loss, cumulative_slashed}
                        result[k] = {
                            "cumulative_realized_loss": float(v.get("cumulative_realized_loss", 0.0)),
                            "cumulative_slashed": float(v.get("cumulative_slashed", 0.0)),
                        }
                        if v.get("written_off_loss") is not None:
                            result[k]["written_off_loss"] = float(v["written_off_loss"])
                        if v.get("eliminated_bucket"):
                            result[k]["eliminated_bucket"] = str(v["eliminated_bucket"])
                            result[k]["eliminated_max_slash"] = float(v.get("eliminated_max_slash", 0.0))
                    else:
                        # Legacy format: synthetic_hotkey -> cumulative_slashed_usd
                        result[k] = {
                            "cumulative_realized_loss": float(v),
                            "cumulative_slashed": float(v),
                        }
                return result
        except Exception as e:
            logger.warning(f"[ENTITY_COLLATERAL] Failed to load slash tracking from disk: {e}")
        return {}

    def _save_slash_tracking_to_disk(self) -> None:
        """
        Persist the slash tracking data to disk.
        """
        with self._slash_lock:
            data = dict(self._slash_tracking)
        try:
            ValiBkpUtils.write_file(self._slash_file, data)
        except Exception as e:
            logger.error(f"[ENTITY_COLLATERAL] Failed to save slash tracking to disk: {e}")

    def _load_unconfirmed_slashes(self) -> Dict[str, dict]:
        try:
            data = ValiUtils.get_vali_json_file_dict(self._unconfirmed_file)
            if isinstance(data, dict):
                return {k: v for k, v in data.items() if isinstance(v, dict) and v.get("op_id")}
        except Exception as e:
            logger.warning(f"[ENTITY_COLLATERAL] Failed to load unconfirmed slashes from disk: {e}")
        return {}

    def _save_unconfirmed_slashes(self) -> None:
        """Raises when the file is not written: a slash is not sent unless its marks can be put back after a restart."""
        ValiBkpUtils.write_file(self._unconfirmed_file, dict(self._unconfirmed_slashes))

    # ==================== Cross-Margin Calculation ====================

    def compute_entity_required_collateral(self, entity_hotkey: str, include_pending: bool = False) -> float:
        """
        Compute the total required collateral for an entity in theta.

        Only funded (non-challenge) subaccounts with open positions contribute.

        Formula per qualifying subaccount:
            margin_usd     = min(open_position_value, max_slash_usd - cumulative_slashed_usd)
            required_theta += margin_usd * multiplier / CPT

        where max_slash_usd = exposed account size * the bucket's intraday drawdown threshold (5% in
        every earning bucket). The exposed size is the traded account except in
        PRO_CHALLENGE_FROM_STANDARD, which stays at the standard account size until it reaches
        PRO_FUNDED. CPT is ValiConfig.PRO_MARGIN_CPT in PRO_FUNDED and ValiConfig.MARGIN_CPT
        otherwise. multiplier is the payout multiplier the margin backs: in PRO_CHALLENGE_FROM_STANDARD
        the subaccount's payout_scale (2 growing from standard funded unless one was fixed with the pro size,
        1 Instant Funded), else 1.

        Args:
            entity_hotkey: The entity's hotkey.
            include_pending: Add what the entity owes and process_pending_slashes has not taken yet (fees and
                realized losses, and fees held while they are checked): what a withdrawal must leave in the on-chain
                balance. The cached balance already has the fees and losses taken off.

        Returns:
            Total required collateral in theta.
        """
        with self._margin_lock:
            started_seq = next(self._margin_seq)
        entity_data = self._entity_client.get_entity_data(entity_hotkey)
        if not entity_data:
            return 0.0

        subaccounts = entity_data.get("subaccounts", {})
        total_required_theta = 0.0
        margins: Dict[str, float] = {}
        # In one call: an entity can have thousands of subaccounts
        buckets = self._challenge_period_client.get_miner_buckets(
            [sa["synthetic_hotkey"] for sa in subaccounts.values() if sa.get("synthetic_hotkey")])

        for sa_id, sa_info in subaccounts.items():
            # An entity can mark its own subaccount eliminated, which closes none of its positions: the bucket and the
            # open positions decide the margin, and an elimination that went through leaves the bucket ELIMINATED
            if sa_info.get("status") not in ("active", "eliminated") or sa_info.get("reg_fee_theta", 0) == 0:
                continue

            synthetic_hotkey = sa_info.get("synthetic_hotkey")
            if not synthetic_hotkey:
                continue

            # Only funded subaccounts require margin; skip challenge, unknown, or other buckets
            bucket = buckets.get(synthetic_hotkey)
            if bucket is None or not bucket.is_subaccount_earning:
                continue

            margin_usd = self.compute_subaccount_margin_requirement(synthetic_hotkey, bucket, sa_info)
            multiplier = 1.0
            if bucket == MinerBucket.PRO_CHALLENGE_FROM_STANDARD:
                payout_scale = sa_info.get("payout_scale")
                multiplier = ValiConfig.PRO_TRANSITION_PAYOUT_MULTIPLIER if payout_scale is None else payout_scale
            margins[synthetic_hotkey] = ValiConfig.margin_theta(margin_usd, bucket == MinerBucket.PRO_FUNDED, multiplier)
            total_required_theta += margins[synthetic_hotkey]

        self._store_margins(entity_hotkey, margins, started_seq)

        if include_pending:
            # Fees held, read before the pending ones
            total_required_theta += self._held_theta(entity_hotkey)
            # The slash under way, read before and after the pending ones
            slashing_theta = self._slashing_theta.get(entity_hotkey, 0.0)
            total_required_theta += sum(self._pending_theta(entity_hotkey))
            total_required_theta += max(slashing_theta, self._slashing_theta.get(entity_hotkey, 0.0))

        return total_required_theta

    def _store_margins(self, entity_hotkey: str, margins: Dict[str, float], started_seq: int) -> None:
        """Replace the entity's margins with a full computation, keeping those an order set after it started."""
        with self._margin_lock:
            kept = {hk: v for hk, v in self._margins.get(entity_hotkey, {}).items() if v[1] > started_seq}
            for hk, theta in margins.items():
                kept.setdefault(hk, (theta, started_seq))
            self._margins[entity_hotkey] = kept
            self._margins_ms[entity_hotkey] = TimeUtil.now_in_millis()

    def compute_subaccount_margin_requirement(
        self,
        synthetic_hotkey: str,
        bucket: MinerBucket | None = None,
        subaccount_info: dict | None = None,
    ) -> float:
        """
        Compute the margin requirement in USD for a single funded subaccount.

        margin_usd = min(total_open_position_value, max_slash_usd - cumulative_slashed_usd)

        The position value caps the requirement from below: small positions require
        proportionally less collateral. The remaining slash headroom caps it from above:
        once a subaccount has been substantially slashed, less collateral is needed
        because the worst-case future loss is smaller.

        Returns 0 if the subaccount has no open positions or has been fully slashed.

        Args:
            synthetic_hotkey: The subaccount's synthetic hotkey.
            bucket: The subaccount's bucket; pass it when already known so the pro account's
                drawdown threshold and account size are used without an extra lookup.
            subaccount_info: The subaccount's record, when the caller already has it (see get_max_slash).

        Returns:
            Margin requirement in USD.
        """
        open_positions = self._position_client.get_positions_for_one_hotkey(
            synthetic_hotkey, only_open_positions=True
        )
        if not open_positions:
            return 0.0

        total_position_value = sum(abs(p.net_value) for p in open_positions)

        max_slash = self.get_max_slash(synthetic_hotkey, bucket, subaccount_info)
        cumulative_slashed = self.get_cumulative_slashed(synthetic_hotkey)
        remaining_headroom = max(0.0, max_slash - cumulative_slashed)

        return min(total_position_value, remaining_headroom)

    # ==================== Order Gating ====================

    def can_open_position(
        self,
        entity_hotkey: str,
        synthetic_hotkey: str,
        additional_position_value: float,
    ) -> Tuple[bool, str]:
        """
        Check if a subaccount can open a new position given the entity's
        cross-margin availability.

        Skips the check if the subaccount is in challenge period or collateral-exempt.

        Computes the projected required collateral in theta if this order goes through:
            For all other funded subaccounts: their margin from the last full computation (at most
                MARGINS_MAX_AGE_MS old) or from an order checked since
            For the ordering subaccount:      margin = min(position_value + additional, max_slash - slashed)
            projected_required_theta = sum(margin_usd * multiplier / CPT)   (see compute_entity_required_collateral)
        An order that adds no margin is allowed.

        Args:
            entity_hotkey: The entity's hotkey.
            synthetic_hotkey: The subaccount's synthetic hotkey.
            additional_position_value: The USD value of the proposed new position.

        Returns:
            (allowed: bool, reason: str) - reason is empty if allowed,
            otherwise describes why the order was rejected.
        """
        # Only funded subaccounts are subject to margin requirements
        bucket = self._challenge_period_client.get_miner_bucket(synthetic_hotkey)
        if bucket is None or not bucket.is_subaccount_earning:
            return True, ""

        # Unreadable, the record is {}: a collateral-exempt subaccount is only skipped when known to be one, and in
        # PRO_CHALLENGE_FROM_STANDARD the exposure is withheld (see _exposed_account_size)
        try:
            subaccount_info = self._entity_client.get_subaccount_info_for_synthetic(synthetic_hotkey) or {}
        except Exception as e:
            logger.warning(f"[ENTITY_COLLATERAL] Failed to read the subaccount record for {synthetic_hotkey}: {e}")
            subaccount_info = {}
        if subaccount_info and not subaccount_info.get("reg_fee_theta"):
            return True, ""

        open_positions = self._position_client.get_positions_for_one_hotkey(
            synthetic_hotkey, only_open_positions=True
        )
        current_position_value = sum(abs(p.net_value) for p in open_positions)
        projected_position_value = current_position_value + abs(additional_position_value)

        max_slash = self.get_max_slash(synthetic_hotkey, bucket, subaccount_info)
        cumulative_slashed = self.get_cumulative_slashed(synthetic_hotkey)
        remaining_headroom = max(0.0, max_slash - cumulative_slashed)

        multiplier = 1.0
        if bucket == MinerBucket.PRO_CHALLENGE_FROM_STANDARD:
            payout_scale = subaccount_info.get("payout_scale")
            multiplier = ValiConfig.PRO_TRANSITION_PAYOUT_MULTIPLIER if payout_scale is None else payout_scale
        pro_funded = bucket == MinerBucket.PRO_FUNDED
        current_theta = ValiConfig.margin_theta(min(current_position_value, remaining_headroom), pro_funded, multiplier)
        projected_theta = ValiConfig.margin_theta(min(projected_position_value, remaining_headroom), pro_funded, multiplier)

        # Look up deposited collateral from cache (theta)
        deposited_theta = self.get_cached_collateral(entity_hotkey)
        if deposited_theta is None:
            return False, (
                f"Entity {entity_hotkey} has no cached collateral. "
                f"Collateral cache may not have refreshed yet."
            )

        # The other subaccounts' margins come from the last full computation and the orders checked since
        with self._margin_lock:
            stale = TimeUtil.now_in_millis() - self._margins_ms.get(entity_hotkey, 0) > self.MARGINS_MAX_AGE_MS
        if stale:
            self.compute_entity_required_collateral(entity_hotkey)

        with self._margin_lock:
            margins = self._margins.setdefault(entity_hotkey, {})
            others_theta = sum(theta for hk, (theta, _) in margins.items() if hk != synthetic_hotkey)
            projected_required_theta = others_theta + projected_theta
            margin_delta_theta = projected_theta - current_theta
            # An order that adds no margin (the subaccount already holds its whole slash ceiling) adds no risk
            if margin_delta_theta > 0 and projected_required_theta > deposited_theta:
                return False, (
                    f"Insufficient entity collateral. "
                    f"Required: {projected_required_theta:.2f} theta, Deposited: {deposited_theta:.2f} theta. "
                    f"Order would add {margin_delta_theta:.2f} theta to requirement."
                )
            margins[synthetic_hotkey] = (projected_theta, next(self._margin_seq))

        return True, ""

    # ==================== Slashing ====================

    def slash_on_realized_loss(
        self,
        entity_hotkey: str,
        synthetic_hotkey: str,
        realized_loss: float,
    ) -> float:
        """
        Slash entity collateral when a subaccount closes a position with a
        realized loss.

        Cumulative MDD slashing model:
        - Track cumulative_realized_loss per subaccount (total losses over lifetime)
        - max_slash = exposed account size * MDD% (dynamic, tracks current size; a
          PRO_CHALLENGE_FROM_STANDARD subaccount is exposed at its standard size)
        - target_slash = min(cumulative_realized_loss, max_slash)
        - slash_delta = target_slash - cumulative_slashed (only slash the new delta)
        - If account size increases, max_slash grows, opening new slash headroom
          (this is what promotion to PRO_FUNDED does: the pro size finally applies)

        Args:
            entity_hotkey: The entity's hotkey.
            synthetic_hotkey: The subaccount's synthetic hotkey.
            realized_loss: The realized loss in USD (positive number representing loss amount).

        Returns:
            The actual amount slashed in USD (0.0 if no slash executed).
        """
        if realized_loss <= 0:
            return 0.0

        # Only funded subaccounts are subject to slashing
        bucket = self._challenge_period_client.get_miner_bucket(synthetic_hotkey)
        if bucket is None or not bucket.is_subaccount_earning:
            return 0.0

        # Collateral-exempt subaccounts (reg_fee_theta == 0) are never slashed on losses
        subaccount_info = None
        entity_data = self._entity_client.get_entity_data(entity_hotkey)
        if entity_data:
            subaccounts = entity_data.get("subaccounts", {})
            for sa in subaccounts.values():
                if isinstance(sa, dict) and sa.get("synthetic_hotkey") == synthetic_hotkey:
                    if sa.get("reg_fee_theta", 0) == 0:
                        return 0.0
                    subaccount_info = sa
                    break
        payout_scale = (subaccount_info or {}).get("payout_scale")
        # Losses are slashed at the rate the subaccount's margin is held at (see compute_entity_required_collateral)
        multiplier = 1.0
        if bucket == MinerBucket.PRO_CHALLENGE_FROM_STANDARD:
            multiplier = ValiConfig.PRO_TRANSITION_PAYOUT_MULTIPLIER if payout_scale is None else payout_scale
        pro_funded = bucket == MinerBucket.PRO_FUNDED

        max_slash = self.get_max_slash(synthetic_hotkey, bucket, subaccount_info)
        if max_slash <= 0:
            logger.warning(
                f"[ENTITY_COLLATERAL] Cannot compute max slash for {synthetic_hotkey}, skipping"
            )
            return 0.0

        with self._slash_lock:
            tracking = self._slash_tracking.get(synthetic_hotkey, {
                "cumulative_realized_loss": 0.0,
                "cumulative_slashed": 0.0,
            })

            cumulative_realized_loss = tracking["cumulative_realized_loss"] + realized_loss
            cumulative_slashed = tracking["cumulative_slashed"]
            tracking["cumulative_realized_loss"] = cumulative_realized_loss
            self._slash_tracking[synthetic_hotkey] = tracking

            # Compute the pending slash amount for cache reservation, but do NOT mark
            # cumulative_slashed yet — process_pending_slashes will mark-then-slash atomically.
            slash_usd = self._get_loss_slash_usd(cumulative_realized_loss, cumulative_slashed, max_slash)

            logger.info(
                f"[ENTITY_COLLATERAL] Queued ({ValiConfig.margin_theta(slash_usd, pro_funded, multiplier):.4f} theta) "
                f"loss slash for entity {entity_hotkey} subaccount {synthetic_hotkey}. "
                f"cumulative_loss=${cumulative_realized_loss:.2f}, cumulative_slashed=${cumulative_slashed:.2f}"
            )

        # Decrement cache outside slash lock as an optimistic reservation until
        # refresh_collateral_cache resets it from the on-chain value.
        self.offset_collateral_cache(entity_hotkey, -ValiConfig.margin_theta(realized_loss, pro_funded, multiplier))

        self._save_slash_tracking_to_disk()
        return slash_usd

    def try_slash_on_elimination(self, hotkey: str) -> float:
        """
        Slash all remaining collateral for a funded subaccount being eliminated.

        Determines the remaining max_slash (max_slash - cumulative_slashed) for the
        subaccount and passes it to slash_on_realized_loss to collect all outstanding
        collateral in one shot. Challenge subaccounts are exempt.

        Args:
            hotkey: The miner hotkey (may or may not be a synthetic subaccount).

        Returns:
            Actual amount slashed in USD, or 0.0 if not applicable or nothing remaining.
        """
        if not is_synthetic_hotkey(hotkey):
            return 0.0

        entity_hotkey, _ = parse_synthetic_hotkey(hotkey)
        if not entity_hotkey:
            return 0.0

        # Only slash funded subaccounts
        bucket = self._challenge_period_client.get_miner_bucket(hotkey)
        if bucket is not None and not bucket.is_subaccount_earning:
            return 0.0

        max_slash = self.get_max_slash(hotkey, bucket)
        cumulative_slashed = self.get_cumulative_slashed(hotkey)
        remaining = max(0.0, max_slash - cumulative_slashed)

        # The subaccount leaves its bucket right after this, before the daemon takes the slash: what it is owed on is
        # kept with the debt. Without it (eliminated before this was recorded) an eliminated subaccount owes nothing.
        with self._slash_lock:
            if remaining <= 0:
                tracking = self._slash_tracking.get(hotkey, {})
                tracking.pop("eliminated_bucket", None)
                tracking.pop("eliminated_max_slash", None)
                return 0.0
            if bucket is not None:
                tracking = self._slash_tracking.setdefault(hotkey, {
                    "cumulative_realized_loss": 0.0,
                    "cumulative_slashed": 0.0,
                })
                tracking["eliminated_bucket"] = bucket.value
                tracking["eliminated_max_slash"] = max_slash

        return self.slash_on_realized_loss(entity_hotkey, hotkey, remaining)

    def _elimination_debt(self, synthetic_hotkey: str) -> Tuple[MinerBucket | None, float]:
        """The bucket a subaccount was eliminated in and the most it can be slashed for, as try_slash_on_elimination
        recorded them; (None, 0.0) when it recorded none."""
        with self._slash_lock:
            tracking = self._slash_tracking.get(synthetic_hotkey) or {}
            bucket, max_slash = tracking.get("eliminated_bucket"), tracking.get("eliminated_max_slash", 0.0)
        return (MinerBucket(bucket), max_slash) if bucket else (None, 0.0)

    def _compute_realized_loss_from_positions(self, synthetic_hotkey: str) -> Tuple[float, float] | None:
        """
        Sum realized losses across every position (open + closed) for a subaccount: those of its current account, and
        those of the accounts it held before in an earning bucket, whose positions a promotion archived.

        Realized loss is defined as max(0, -position.realized_pnl); wins do not
        offset losses. Returns None if the positions could not be read.
        """
        try:
            positions = self._position_client.get_positions_for_one_hotkey(synthetic_hotkey) or []
            archived = self._archived_earning_positions(synthetic_hotkey, positions)
        except Exception as e:
            logger.warning(f"[ENTITY_COLLATERAL] Failed to fetch positions for {synthetic_hotkey}: {e}")
            return None
        return (sum(max(0.0, -p.realized_pnl) for p in positions),
                sum(max(0.0, -p.realized_pnl) for p in archived))

    def _archived_earning_positions(self, synthetic_hotkey: str, positions: list) -> list:
        """The archived positions a subaccount opened in an earning bucket on an account before its current one, whose
        positions the caller has read. The archive is only read for a subaccount that held such an account."""
        history = [(entry["start_time_ms"], MinerBucket(entry["bucket"]))
                   for entry in self._challenge_period_client.get_bucket_history(synthetic_hotkey) or []
                   if not entry.get("reverted_ms")]
        current_account = max((i for i, (_, bucket) in enumerate(history) if bucket.switches_account), default=0)
        if not any(bucket.is_subaccount_earning for _, bucket in history[:current_account]):
            return []
        current = {p.position_uuid for p in positions}
        starts = [start_ms for start_ms, _ in history]

        def opened_earning(position) -> bool:
            entry = bisect_right(starts, position.open_ms) - 1
            return entry >= 0 and history[entry][1].is_subaccount_earning

        return [p for p in self._position_client.get_positions_for_one_hotkey(synthetic_hotkey, archived_positions=True)
                if p.position_uuid not in current and opened_earning(p)]

    def get_cumulative_slashed(self, synthetic_hotkey: str) -> float:
        """
        Get the cumulative amount slashed for a subaccount.

        Args:
            synthetic_hotkey: The subaccount's synthetic hotkey.

        Returns:
            Cumulative slashed amount in USD.
        """
        with self._slash_lock:
            tracking = self._slash_tracking.get(synthetic_hotkey)
            if tracking is None:
                return 0.0
            return tracking.get("cumulative_slashed", 0.0)

    def _pending_slashes(self, entity_data: dict
                         ) -> Tuple[Dict[int, float], Dict[int, float], Dict[str, float], Dict[str, float]]:
        """
        What an entity owes and has not been slashed for: registration fees and pro promotion fees (subaccount id ->
        theta), and realized losses (synthetic hotkey -> USD, then the same in theta).
        """
        subaccounts = entity_data.get("subaccounts", {}) if isinstance(entity_data, dict) else {}
        synthetic_hotkeys = {s.get("synthetic_hotkey") for s in subaccounts.values() if isinstance(s, dict)}

        # Recompute realized loss per subaccount from position state (source of truth).
        # Tracked cumulative_realized_loss (from try_slash_on_elimination or test
        # injection) is used as a floor so those paths still work without positions.
        exempt_hotkeys = {
            s.get("synthetic_hotkey")
            for s in subaccounts.values()
            if isinstance(s, dict) and s.get("reg_fee_theta", 0) == 0
        }
        pending_loss_usd: Dict[str, float] = {}  # synthetic hotkey -> USD
        # Losses are slashed at the rate the subaccount's margin is held at (see
        # compute_entity_required_collateral): PRO_MARGIN_CPT in PRO_FUNDED, MARGIN_CPT otherwise,
        # times the payout multiplier in PRO_CHALLENGE_FROM_STANDARD.
        pending_loss_theta: Dict[str, float] = {}  # synthetic hotkey -> theta
        records = {s.get("synthetic_hotkey"): s for s in subaccounts.values() if isinstance(s, dict)}
        write_off_set = False
        eligible_hotkeys = {hk for hk in synthetic_hotkeys if hk and hk not in exempt_hotkeys}
        buckets = self._challenge_period_client.get_miner_buckets(list(eligible_hotkeys))
        for synthetic_hotkey in eligible_hotkeys:
            bucket = buckets.get(synthetic_hotkey)
            if bucket == MinerBucket.ELIMINATED:
                # Owed until it is taken, on the bucket it was eliminated in; the queued loss is already all of it
                bucket, max_slash = self._elimination_debt(synthetic_hotkey)
                losses = None
            elif bucket and bucket.is_subaccount_earning:
                max_slash = self.get_max_slash(synthetic_hotkey, bucket, records.get(synthetic_hotkey))
                losses = self._compute_realized_loss_from_positions(synthetic_hotkey) if max_slash > 0 else None
            else:
                continue
            if bucket is None or max_slash <= 0:
                continue
            earlier_loss = 0.0  # of the accounts before this one
            # Held for the record alone: the lookups above are RPC calls, and every margin calculation takes this lock
            with self._slash_lock:
                tracking = self._slash_tracking.setdefault(synthetic_hotkey, {
                    "cumulative_realized_loss": 0.0,
                    "cumulative_slashed": 0.0,
                    "written_off_loss": 0.0,
                })
                cumulative_realized_loss = tracking["cumulative_realized_loss"]
                if losses is not None:
                    current_loss, archived_loss = losses
                    if "written_off_loss" not in tracking:
                        # A record from before archived losses were counted: the ones it had missed are not charged
                        tracking["written_off_loss"] = max(
                            0.0, archived_loss - max(0.0, cumulative_realized_loss - current_loss))
                        write_off_set = True
                    earlier_loss = max(0.0, archived_loss - tracking["written_off_loss"])
                    cumulative_realized_loss = max(cumulative_realized_loss, earlier_loss + current_loss)
                    tracking["cumulative_realized_loss"] = cumulative_realized_loss
                cumulative_slashed = tracking["cumulative_slashed"]

            slash_usd = self._get_loss_slash_usd(cumulative_realized_loss, cumulative_slashed, max_slash)
            if slash_usd > 0:
                pending_loss_usd[synthetic_hotkey] = slash_usd
                multiplier = 1.0
                standard_usd = 0.0
                if bucket == MinerBucket.PRO_CHALLENGE_FROM_STANDARD:
                    payout_scale = records.get(synthetic_hotkey, {}).get("payout_scale")
                    multiplier = (ValiConfig.PRO_TRANSITION_PAYOUT_MULTIPLIER
                                  if payout_scale is None else payout_scale)
                    # Losses of the account before the promotion are taken at the rate its margin was held at
                    standard_usd = self._get_loss_slash_usd(earlier_loss, cumulative_slashed, max_slash)
                pending_loss_theta[synthetic_hotkey] = ValiConfig.margin_theta(standard_usd) + ValiConfig.margin_theta(
                    slash_usd - standard_usd, bucket == MinerBucket.PRO_FUNDED, multiplier)

        if write_off_set:
            # Before any new loss: worked out again after a restart, it would take that loss in
            self._save_slash_tracking_to_disk()

        pending_reg_theta: Dict[int, float] = {} # subaccount id -> theta
        pending_pro_theta: Dict[int, float] = {} # subaccount id -> theta
        for subaccount_id, subaccount_info in subaccounts.items():
            if not isinstance(subaccount_info, dict):
                continue
            reg_fee_theta = subaccount_info.get("reg_fee_theta") or 0.0
            reg_fee_slashed_ms = subaccount_info.get("reg_fee_slashed_ms")
            if reg_fee_theta > 0 and reg_fee_slashed_ms is None:
                pending_reg_theta[int(subaccount_id)] = reg_fee_theta
            # Floored at zero so a bad record can never slash a negative promotion fee,
            # which would hand the entity collateral back.
            pro_fee_theta = max(0.0, subaccount_info.get("pro_fee_theta_pending") or 0.0)
            if pro_fee_theta > 0:
                pending_pro_theta[int(subaccount_id)] = pro_fee_theta
        return pending_reg_theta, pending_pro_theta, pending_loss_usd, pending_loss_theta

    def _pending_theta(self, entity_hotkey: str) -> Tuple[float, float]:
        """Theta an entity owes in fees and in realized losses (see _pending_slashes)."""
        pending_reg_theta, pending_pro_theta, _, pending_loss_theta = self._pending_slashes(
            self._entity_client.get_entity_data(entity_hotkey))
        return sum(pending_reg_theta.values()) + sum(pending_pro_theta.values()), sum(pending_loss_theta.values())

    def process_pending_slashes(self) -> str | None:
        all_entities = self._entity_client.get_all_entities()
        if not all_entities:
            return None

        refreshed = 0
        total_theta_slashed = 0.0
        slashed_per_entity: Dict[str, float] = {}

        for entity_hotkey, entity_data in all_entities.items():
            try:
                if entity_hotkey in self._unconfirmed_slashes:
                    if not self._settle_unconfirmed_slash(entity_hotkey):
                        continue  # nothing more is sent for it until its last slash is known to have landed or not
                    # Its marks may have been put back
                    entity_data = self._entity_client.get_entity_data(entity_hotkey)
                self._slashing_theta.pop(entity_hotkey, None)
                pending_reg_theta, pending_pro_theta, pending_loss_usd, pending_loss_theta = (
                    self._pending_slashes(entity_data))
                total_pending_loss_theta = sum(pending_loss_theta.values())
                total_pending_reg_theta = sum(pending_reg_theta.values())
                total_pending_pro_theta = sum(pending_pro_theta.values())

                theta_slash = total_pending_reg_theta + total_pending_pro_theta + total_pending_loss_theta
                if theta_slash <= 0:
                    continue

                # Mark before slash so that if the process crashes after the on-chain
                # call succeeds but before tracking is written, we don't double-slash.
                # On failure we revert both marks so the slash is retried next iteration.
                # A withdrawal leaves it in until it lands or its marks are reverted.
                # The slash and its marks are recorded first: if marking or the slash call raises,
                # or the process stops, the next pass asks the contract whether it landed and
                # puts the marks back if it did not.
                with self._slash_lock:
                    slashed_before = {hk: self._slash_tracking[hk]["cumulative_slashed"] for hk in pending_loss_usd}
                record = {
                    "op_id": uuid.uuid4().hex,
                    "theta": theta_slash,
                    "reg_fees": sorted(pending_reg_theta),
                    "pro_fees": [[subaccount_id, theta] for subaccount_id, theta in pending_pro_theta.items()],
                    "slashed_before": slashed_before,
                }
                self._slashing_theta[entity_hotkey] = theta_slash
                self._unconfirmed_slashes[entity_hotkey] = record
                try:
                    self._save_unconfirmed_slashes()
                except Exception:
                    self._unconfirmed_slashes.pop(entity_hotkey, None)
                    self._slashing_theta.pop(entity_hotkey, None)
                    raise
                sent = False
                try:
                    now_ms = TimeUtil.now_in_millis()
                    for subaccount_id in pending_reg_theta:
                        self._entity_client.set_reg_fee_time(entity_hotkey, subaccount_id, now_ms)
                    for subaccount_id in pending_pro_theta:
                        self._entity_client.set_pro_fee_pending(entity_hotkey, subaccount_id, 0.0)
                    with self._slash_lock:
                        for synthetic_hotkey, usd in pending_loss_usd.items():
                            self._slash_tracking[synthetic_hotkey]["cumulative_slashed"] += usd
                    self._save_slash_tracking_to_disk()

                    # In full: a balance that does not cover it leaves all of it owed
                    sent = True
                    success = self._contract_client.slash_miner_collateral(entity_hotkey, theta_slash, in_full=True,
                                                                           op_id=record["op_id"])
                except Exception as e:
                    if not sent:
                        logger.error(f"[ENTITY_COLLATERAL] slash_pending_fees: marking the slash of entity "
                                     f"{entity_hotkey} failed ({e}); nothing was sent, marks reverted")
                        self._revert_slash_marks(entity_hotkey, record)
                        self._drop_unconfirmed_slash(entity_hotkey)
                        continue
                    logger.error(f"[ENTITY_COLLATERAL] slash_pending_fees: the slash of {theta_slash:.4f} theta from "
                                 f"entity {entity_hotkey} did not report back ({e}); settled once its outcome is known")
                    self._settle_unconfirmed_slash(entity_hotkey)
                    continue
                if success:
                    refreshed += 1
                    total_theta_slashed += theta_slash
                    slashed_per_entity[entity_hotkey] = theta_slash
                    msg = (
                        f"[ENTITY_COLLATERAL] slash_pending_fees: slashed {theta_slash:.4f} theta "
                        f"({total_pending_reg_theta:.4f} reg fees + {total_pending_pro_theta:.4f} pro promotion fees "
                        f"+ {total_pending_loss_theta:.4f} loss theta) from entity {entity_hotkey} for subaccounts "
                        f"{sorted(set(pending_reg_theta) | set(pending_pro_theta))}"
                    )
                    logger.info(msg)
                else:
                    # Revert every mark so the slash is retried on the next iteration.
                    self._revert_slash_marks(entity_hotkey, record)
                    msg = (
                        f"[ENTITY_COLLATERAL] slash_pending_fees: on-chain slash failed for entity {entity_hotkey} "
                        f"({theta_slash:.4f} theta, subaccounts: "
                        f"{sorted(set(pending_reg_theta) | set(pending_pro_theta))}); marks reverted"
                    )
                    logger.error(msg)
                self._drop_unconfirmed_slash(entity_hotkey)

                # Refresh collateral cache is called before slash pending
                # need to offset cache until on-chain value is read in next daemon cycle
                # Doesn't matter if slashing succeeded or failed
                if theta_slash > 0:
                    self.offset_collateral_cache(entity_hotkey, -theta_slash)

            except Exception as e:
                logger.warning(f"[ENTITY_COLLATERAL] slash_pending_fees: failed to process entity {entity_hotkey}: {e}")

        logger.info(
            f"[ENTITY_COLLATERAL] slash_pending_fees: {refreshed}/{len(all_entities)} entities slashed, "
            f"{total_theta_slashed:.4f} theta total"
        )
        return self._to_slack_message(slashed_per_entity=slashed_per_entity)

    def _settle_unconfirmed_slash(self, entity_hotkey: str) -> bool:
        """
        Settle a slash whose call raised or whose pass was cut short, from the outcome the contract recorded for it:
        landed keeps its marks, not landed puts them back so the next slash takes it again. Unknown (sent, then the
        contract process stopped before it was confirmed, which its startup report alerts on) keeps the marks, so it
        is never taken twice. False while it is still in progress, or the outcome cannot be read: the record stays.
        """
        record = self._unconfirmed_slashes[entity_hotkey]
        try:
            outcome = self._contract_client.get_slash_outcome(record["op_id"])
        except Exception as e:
            logger.warning(f"[ENTITY_COLLATERAL] Could not read the outcome of the slash of entity {entity_hotkey} "
                           f"(op {record['op_id']}): {e}")
            return False
        if outcome == "in_progress":
            return False
        if outcome == "not_landed":
            self._revert_slash_marks(entity_hotkey, record)
            logger.warning(f"[ENTITY_COLLATERAL] The slash of {record['theta']:.4f} theta from entity {entity_hotkey} "
                           f"(op {record['op_id']}) did not land; it is owed again")
        elif outcome == "landed":
            logger.info(f"[ENTITY_COLLATERAL] The slash of {record['theta']:.4f} theta from entity {entity_hotkey} "
                        f"(op {record['op_id']}) landed")
        else:
            logger.error(f"[ENTITY_COLLATERAL] The slash of {record['theta']:.4f} theta from entity {entity_hotkey} "
                         f"(op {record['op_id']}) has an unknown outcome ({outcome}); it is treated as landed. "
                         f"Compare it with the chain and the collateral journal")
        self._drop_unconfirmed_slash(entity_hotkey)
        return True

    def _revert_slash_marks(self, entity_hotkey: str, record: dict) -> None:
        """Put back the marks of a slash that did not land. Each is set to what it was, so putting them back twice, or
        ones never made (the pass stopped first), changes nothing."""
        for subaccount_id in record["reg_fees"]:
            self._entity_client.set_reg_fee_time(entity_hotkey, int(subaccount_id), None)
        for subaccount_id, theta in record["pro_fees"]:
            self._entity_client.set_pro_fee_pending(entity_hotkey, int(subaccount_id), theta)
        with self._slash_lock:
            for synthetic_hotkey, cumulative_slashed in record["slashed_before"].items():
                if synthetic_hotkey in self._slash_tracking:
                    self._slash_tracking[synthetic_hotkey]["cumulative_slashed"] = cumulative_slashed
        self._save_slash_tracking_to_disk()

    def _drop_unconfirmed_slash(self, entity_hotkey: str) -> None:
        if self._unconfirmed_slashes.pop(entity_hotkey, None) is not None:
            try:
                self._save_unconfirmed_slashes()
            except Exception as e:  # on a restart it is settled again, from the same outcome
                logger.error(f"[ENTITY_COLLATERAL] Failed to save unconfirmed slashes: {e}")
        self._slashing_theta.pop(entity_hotkey, None)

    def _get_loss_slash_usd(self, cumulative_realized_loss, cumulative_slashed, max_slash):
        target_slash = min(cumulative_realized_loss, max_slash)
        slash_delta = target_slash - cumulative_slashed
        return slash_delta if slash_delta > 1e-6 else 0.0  # less is what summing the same losses again rounds to


    def _to_slack_message(
        self,
        collateral_cache: dict[str, float] | None = None,
        slashed_per_entity: dict[str, float] | None = None,
    ) -> str | None:
        if collateral_cache:
            msg = ":bank: *Entity Collateral Overview*\n"
            msg += "\n".join(f"`{hotkey}`: {collateral:.4f} theta, required: {self.compute_entity_required_collateral(hotkey)}" for hotkey, collateral in collateral_cache.items())
            return msg

        if slashed_per_entity:
            msg = ":money_with_wings: *Entity Collateral Slashed*\n"
            msg += "\n".join(f"`{hotkey}`: {slashed:.4f} theta slashed" for hotkey, slashed in slashed_per_entity.items())
            return msg

        return None


    # ==================== Test Helpers ====================

    def set_test_collateral_cache(self, entity_hotkey: str, collateral_theta: float) -> None:
        """Test-only: Inject a collateral cache value for an entity (in theta)."""
        if not self.running_unit_tests:
            raise RuntimeError("set_test_collateral_cache can only be used in unit test mode")
        with self._cache_lock:
            self._collateral_cache[entity_hotkey] = collateral_theta

    def set_test_slash_tracking(self, synthetic_hotkey: str, cumulative_realized_loss: float, cumulative_slashed: float) -> None:
        """Test-only: Inject slash tracking data for a subaccount."""
        if not self.running_unit_tests:
            raise RuntimeError("set_test_slash_tracking can only be used in unit test mode")
        with self._slash_lock:
            self._slash_tracking[synthetic_hotkey] = {
                "cumulative_realized_loss": cumulative_realized_loss,
                "cumulative_slashed": cumulative_slashed,
            }

    def get_test_slash_tracking(self, synthetic_hotkey: str) -> Optional[Dict[str, float]]:
        """Test-only: Get raw slash tracking data for a subaccount."""
        if not self.running_unit_tests:
            raise RuntimeError("get_test_slash_tracking can only be used in unit test mode")
        with self._slash_lock:
            tracking = self._slash_tracking.get(synthetic_hotkey)
            return dict(tracking) if tracking else None

    def clear_test_state(self) -> None:
        """Test-only: Clear all in-memory state for test isolation."""
        if not self.running_unit_tests:
            raise RuntimeError("clear_test_state can only be used in unit test mode")
        with self._cache_lock:
            self._collateral_cache.clear()
        with self._slash_lock:
            self._slash_tracking.clear()
        self._unconfirmed_slashes.clear()
        self._slashing_theta.clear()
        self._save_unconfirmed_slashes()

    def get_test_slash_file_path(self) -> str:
        """Test-only: Get the slash tracking file path for direct disk testing."""
        if not self.running_unit_tests:
            raise RuntimeError("get_test_slash_file_path can only be used in unit test mode")
        return self._slash_file

    def get_max_slash(self, synthetic_hotkey: str, bucket: MinerBucket | None = None,
                      subaccount_info: dict | None = None) -> float:
        """
        Get the maximum slashable amount for a subaccount (exposed account size * MDD%).

        Args:
            synthetic_hotkey: The subaccount's synthetic hotkey.
            bucket: The subaccount's bucket; pass it when already known to skip the lookup.
                When omitted it is resolved here, so every caller gets the threshold and the
                account size that actually apply (a pro account's are not the standard one's).
            subaccount_info: The subaccount's record, when the caller already has it; None looks it
                up when needed (only PRO_CHALLENGE_FROM_STANDARD reads it).

        Returns:
            Maximum slash amount in USD.
        """
        if bucket is None:
            bucket = self._challenge_period_client.get_miner_bucket(synthetic_hotkey)
        account_size = self._exposed_account_size(synthetic_hotkey, bucket, subaccount_info)
        if account_size <= 0:
            return 0.0
        return account_size * self._mdd_percent(bucket)

    def _exposed_account_size(self, synthetic_hotkey: str, bucket: MinerBucket | None,
                              subaccount_info: dict | None = None) -> float:
        """
        Account size the entity's collateral is exposed to, normally the account the
        subaccount trades.

        PRO_CHALLENGE_FROM_STANDARD is the exception: it trades the pro account but is paid
        as though it were still on the standard one (`payout_scale_applies`), so the entity
        stays exposed to the standard account it already collateralized. The pro account's
        larger margin requirement is charged at PRO_FUNDED, where the larger payouts begin.
        """
        account_size = self._miner_account_client.get_miner_account_size(synthetic_hotkey) or 0.0
        if account_size <= 0 or bucket != MinerBucket.PRO_CHALLENGE_FROM_STANDARD:
            return account_size

        if subaccount_info is None:
            try:
                subaccount_info = self._entity_client.get_subaccount_info_for_synthetic(synthetic_hotkey) or {}
            except Exception as e:
                logger.warning(
                    f"[ENTITY_COLLATERAL] Failed to read the standard account size for {synthetic_hotkey}, "
                    f"witholding charge: {e}"
                )
                return 0

        standard_size = subaccount_info.get("standard_account_size") or 0.0
        if standard_size <= 0:
            return 0
        # A pro account is never smaller than the standard one it was promoted from; the min
        # keeps a stale record from charging more than the account actually being traded.
        return min(standard_size, account_size)

    def _mdd_percent(self, bucket: MinerBucket | None) -> float:
        """
        Share of account size that can ever be slashed from a subaccount.

        This is the bucket's own intraday drawdown threshold, since that is the most the
        subaccount can lose before it is eliminated. Falls back to the standard funded
        threshold for a bucket that defines none (an unknown or non-trading bucket).

        Applied to the exposed account size, not always the traded one: see
        `_exposed_account_size`.
        """
        if bucket is None:
            return self.mdd_percent
        try:
            return bucket.intraday_drawdown_threshold()
        except ValueError:
            return self.mdd_percent
