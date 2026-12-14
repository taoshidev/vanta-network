# developer: jbonilla
# Copyright (c) 2024 Taoshi Inc
"""
WeightCalculatorManager - Core business logic for weight calculation and setting.

This manager handles all heavy logic for weight calculation operations.
WeightCalculatorServer wraps this and exposes methods via RPC.

This follows the same pattern as ChallengePeriodManager.
"""
from datetime import datetime, timedelta, timezone
import traceback
import threading
from typing import List, Tuple


from shared_objects.cache_controller import CacheController
from shared_objects.error_utils import ErrorUtils
from shared_objects.slack_notifier import SlackNotifier
from time_util.time_util import MS_IN_24_HOURS, MS_IN_WEEK, TimeUtil
from vali_objects.vali_config import ValiConfig, RPCConnectionMode
from vali_objects.scoring.debt_based_scoring import DebtBasedScoring
from vali_objects.enums.miner_bucket_enum import MinerBucket
from vali_objects.miner_account.standard_miner import PipelineAccountInfo
from entity_management.entity_utils import is_synthetic_hotkey, pro_payout_scale
from vali_objects.vali_dataclasses.ledger.perf.perf_ledger_client import PerfLedgerClient
from shared_objects.log import logger


class WeightCalculatorManager(CacheController):
    """
    Weight Calculator Manager - Contains all business logic for weight calculation.

    This manager is wrapped by WeightCalculatorServer which exposes methods via RPC.
    All heavy logic resides here - server delegates to this manager.

    Pattern:
    - Server holds a `self._manager` instance
    - Server delegates all RPC methods to manager methods
    - Manager creates its own clients internally (forward compatibility)
    """

    def __init__(
        self,
        *,
        is_backtesting=False,
        running_unit_tests: bool = False,
        connection_mode: RPCConnectionMode = RPCConnectionMode.RPC,
        config=None,
        hotkey=None,
        is_mainnet=True,
        slack_notifier=None
    ):
        """
        Initialize WeightCalculatorManager.

        Args:
            is_backtesting: Whether running in backtesting mode
            running_unit_tests: Whether running in test mode
            connection_mode: RPCConnectionMode.LOCAL for tests, RPCConnectionMode.RPC for production
            config: Validator config (for slack webhook URLs)
            hotkey: Validator hotkey
            is_mainnet: Whether running on mainnet
            slack_notifier: Optional external slack notifier
        """
        super().__init__(
            running_unit_tests=running_unit_tests,
            is_backtesting=is_backtesting,
            connection_mode=connection_mode
        )

        self.running_unit_tests = running_unit_tests
        self.connection_mode = connection_mode
        self.config = config
        self.hotkey = hotkey
        self.is_mainnet = is_mainnet
        self.subnet_version = 200

        # Create clients internally (forward compatibility - no parameter passing)
        from shared_objects.rpc.common_data_client import CommonDataClient
        self._common_data_client = CommonDataClient(
            running_unit_tests=running_unit_tests,
            connect_immediately=False,
            connection_mode=connection_mode
        )

        from shared_objects.rpc.metagraph_client import MetagraphClient
        self._metagraph_client = MetagraphClient(
            running_unit_tests=running_unit_tests,
            connect_immediately=False,
            connection_mode=connection_mode
        )

        from vali_objects.position_management.position_manager_client import PositionManagerClient
        self._position_client = PositionManagerClient(
            port=ValiConfig.RPC_POSITIONMANAGER_PORT,
            running_unit_tests=running_unit_tests,
            connect_immediately=False,
            connection_mode=connection_mode
        )

        from vali_objects.challenge_period.challengeperiod_client import ChallengePeriodClient
        self._challengeperiod_client = ChallengePeriodClient(
            running_unit_tests=running_unit_tests,
            connection_mode=connection_mode
        )

        from vali_objects.miner_account.miner_account_client import MinerAccountClient
        self._miner_account_client = MinerAccountClient()
        from entity_management.entity_client import EntityClient
        self._entity_client = EntityClient(connection_mode=connection_mode, running_unit_tests=running_unit_tests)
        from vali_objects.vali_dataclasses.ledger.debt.debt_ledger_client import DebtLedgerClient

        self._perf_ledger_client = PerfLedgerClient(
            running_unit_tests=running_unit_tests,
            connect_immediately=False,
            connection_mode=connection_mode
        )

        self._debt_ledger_client = DebtLedgerClient(
            running_unit_tests=running_unit_tests,
            connect_immediately=False,
            connection_mode=connection_mode
        )

        from shared_objects.subtensor_ops.subtensor_ops_client import SubtensorOpsClient
        self._subtensor_ops_client = SubtensorOpsClient(
            running_unit_tests=running_unit_tests,
            connect_immediately=False
        )

        # Slack notifier (lazy initialization)
        self._external_slack_notifier = slack_notifier
        self._slack_notifier = None

        # Verbose logging cooldown
        self._last_verbose_ms: int = 0

        # Store results for external access
        self.checkpoint_results: List[Tuple[str, float]] = []
        self.transformed_list: List[Tuple[int, float]] = []
        # The PEM shares of the latest weight setting, by source: {pem: {week_start_ms: {trader: {...}}}}
        self.pem_splits: dict = {}
        self.pem_splits_computed_ms: int | None = None
        # What each PEM received each day against its shares, and whose: {pem: {day_start_ms: {...}}}
        self.pem_daily_paid: dict = {}
        self._results_lock = threading.Lock()

        logger.info("[WC_MANAGER] WeightCalculatorManager initialized")

    # ==================== Properties ====================

    @property
    def slack_notifier(self):
        """Get slack notifier (lazy initialization)."""
        if self._external_slack_notifier:
            return self._external_slack_notifier

        if self._slack_notifier is None and self.config and self.hotkey:
            self._slack_notifier = SlackNotifier(
                hotkey=self.hotkey,
                webhook_url=getattr(self.config, 'slack_webhook_url', None),
                error_webhook_url=getattr(self.config, 'slack_error_webhook_url', None),
                is_miner=False
            )
        return self._slack_notifier

    # ==================== Core Business Logic ====================

    def compute_weights(self, current_time: int = None) -> Tuple[List[Tuple[str, float]], List[Tuple[int, float]]]:
        """
        Compute weights for all miners using debt-based scoring.

        This is the main entry point for weight calculation.

        Args:
            current_time: Current time in milliseconds. If None, uses TimeUtil.now_in_millis().

        Returns:
            Tuple of (checkpoint_results, transformed_list)
            - checkpoint_results: List of (hotkey, score) tuples
            - transformed_list: List of (uid, weight) tuples
        """
        if current_time is None:
            current_time = TimeUtil.now_in_millis()

        logger.info("Computing weights for all miners")

        try:
            # Compute weights
            checkpoint_results, transformed_list = self.compute_weights_default(current_time)

            # Store results (thread-safe)
            with self._results_lock:
                self.checkpoint_results = checkpoint_results
                self.transformed_list = transformed_list

            if transformed_list:
                # Send weight setting request via RPC
                self._send_weight_request(transformed_list)
            else:
                logger.warning(
                    "No weights computed (debt ledgers may still be initializing). "
                    "Will retry later..."
                )

            return checkpoint_results, transformed_list

        except Exception as e:
            logger.error(f"Error computing weights: {e}")
            logger.error(traceback.format_exc())

            if self.slack_notifier:
                compact_trace = ErrorUtils.get_compact_stacktrace(e)
                self.slack_notifier.send_message(
                    f"Weight computation error!\n"
                    f"Error: {str(e)}\n"
                    f"Trace: {compact_trace}",
                    level="error"
                )
            raise

    def compute_weights_default(self, current_time: int) -> Tuple[List[Tuple[str, float]], List[Tuple[int, float]]]:
        """
        Compute weights for all miners using debt-based scoring.

        Args:
            current_time: Current time in milliseconds

        Returns:
            Tuple of (checkpoint_results, transformed_list)
            - checkpoint_results: List of (hotkey, score) tuples
            - transformed_list: List of (uid, weight) tuples
        """
        if current_time is None:
            current_time = TimeUtil.now_in_millis()

        # Collect metagraph hotkeys to ensure we are only setting weights for miners in the metagraph
        metagraph_hotkeys = list(self._metagraph_client.get_hotkeys())
        metagraph_hotkeys_set = set(metagraph_hotkeys)
        hotkey_to_idx = {hotkey: idx for idx, hotkey in enumerate(metagraph_hotkeys)}

        # Get all miners from all buckets
        # TODO discuss whether to include plagiarism miners in dust emissions
        all_hotkeys = self._challengeperiod_client.get_hotkeys_by_bucket(self.WEIGHTED_BUCKETS)

        # Filter out zombie miners (miners in buckets but not in metagraph); subaccounts are never there, so not counted
        zombies_filtered = sum(1 for hk in all_hotkeys if hk not in metagraph_hotkeys_set and not is_synthetic_hotkey(hk))
        all_hotkeys = [hk for hk in all_hotkeys if hk in metagraph_hotkeys_set]

        if zombies_filtered > 0:
            logger.info(f"Filtered out {zombies_filtered} zombie miners (not in metagraph)")

        logger.info(
            f"Computing weights for {len(all_hotkeys)} miners: "
            f"({zombies_filtered} zombies filtered)"
        )

        # Compute weights for all miners using debt-based scoring
        checkpoint_netuid_weights, checkpoint_results = self._compute_miner_weights(
            all_hotkeys, hotkey_to_idx, current_time
        )

        if checkpoint_netuid_weights is None or len(checkpoint_netuid_weights) == 0:
            logger.info("No weights computed. Do nothing for now.")
            return [], []

        transformed_list = checkpoint_netuid_weights
        logger.info(f"transformed list: {transformed_list}")

        return checkpoint_results, transformed_list

    # The buckets whose miners get a weight. A real hotkey in a pipeline bucket is a standard miner; the standard
    # challenge earns nothing and gets no dust, so it is not listed
    PIPELINE_PAID_BUCKETS = [b for b in MinerBucket if b.is_subaccount_earning]
    WEIGHTED_BUCKETS = [MinerBucket.CHALLENGE, MinerBucket.PROBATION, MinerBucket.MAINCOMP, MinerBucket.ENTITY,
                        *PIPELINE_PAID_BUCKETS]
    PAID_BUCKETS = [MinerBucket.PROBATION, MinerBucket.MAINCOMP, *PIPELINE_PAID_BUCKETS]

    # The key a PEM's referral and terminal shares are weighed under until they join its hotkey's weight
    PEM_SHARE_KEY_SUFFIX = "#pem_shares"

    # A refund is done once this little is left of it (the emissions ledger prices each chunk on its own)
    REFUND_DONE_TOLERANCE_USD = 0.01

    @staticmethod
    def emissions_received_since_usd(emissions_checkpoints, since_ms: int) -> float:
        """The dollars of emission a hotkey received from since_ms on, a chunk that straddles it counted in proportion."""
        total = 0.0
        for cp in emissions_checkpoints or []:
            if cp.chunk_end_ms <= since_ms:
                continue
            if cp.chunk_start_ms >= since_ms or cp.chunk_end_ms <= cp.chunk_start_ms:
                total += cp.chunk_emissions_usd
            else:
                total += cp.chunk_emissions_usd * (cp.chunk_end_ms - since_ms) / (cp.chunk_end_ms - cp.chunk_start_ms)
        return total

    def _standard_refunds_usd(self, registered_hotkeys: set, all_emissions_ledgers: dict, now_ms: int) -> dict:
        """hotkey -> (today's refund, what is still owed), in dollars, for each closed account that burned its collateral
        and earned a refund: the refund less the emission received from its refund_from_ms on, and less what the
        emissions ledger has not recorded yet (it runs half a day or more behind; taken as paid at the day's rate, so
        an overestimate only pauses the refund until the ledger catches up). A day pays at most a
        STANDARD_MINER_REFUND_PAYOUT_DAYS share. Nothing is paid while the ledger is stale, or does not reach back to
        the start of the refund (what was paid is then unknown); a refund the mothership marked done is never paid
        again. Only registered hotkeys can be paid."""
        refunds = {}
        for hotkey, record in self._miner_account_client.get_standard_accounts().items():
            if (hotkey not in registered_hotkeys or not record.burns_collateral or not record.is_closed
                    or not record.refund_usd or record.refund_done_ms is not None):
                continue
            from_ms = record.refund_from_ms if record.refund_from_ms is not None else record.closed_at_ms
            if now_ms < from_ms:
                continue  # counted from the ledger chunk after the decision, which this one is not yet
            ledger = all_emissions_ledgers.get(hotkey)
            checkpoints = ledger.checkpoints if ledger else []
            if not checkpoints or checkpoints[0].chunk_start_ms > from_ms:
                logger.warning(f"[REFUND] [{hotkey}] the emissions ledger does not reach back to {from_ms}: refund held")
                continue
            newest_end_ms = max(cp.chunk_end_ms for cp in checkpoints)
            if now_ms - newest_end_ms > ValiConfig.STANDARD_MINER_REFUND_LEDGER_MAX_AGE_MS:
                logger.warning(f"[REFUND] [{hotkey}] the emissions ledger is stale (newest chunk ended "
                               f"{newest_end_ms}): refund held")
                continue
            received = self.emissions_received_since_usd(checkpoints, from_ms)
            if received >= record.refund_usd - self.REFUND_DONE_TOLERANCE_USD:
                self._miner_account_client.set_standard_refund_done(hotkey, now_ms)
                continue
            daily_cap = record.refund_usd / ValiConfig.STANDARD_MINER_REFUND_PAYOUT_DAYS
            in_flight = daily_cap * max(0, now_ms - max(newest_end_ms, from_ms)) / ValiConfig.DAILY_MS
            owed = record.refund_usd - received - in_flight
            if owed <= self.REFUND_DONE_TOLERANCE_USD:
                continue
            daily = min(owed, daily_cap)
            refunds[hotkey] = (daily, owed)
            logger.info(f"[REFUND] [{hotkey}] ${owed:.2f} of ${record.refund_usd:.2f} still owed "
                        f"(${in_flight:.2f} taken as paid but not yet recorded); ${daily:.2f} today")
        return refunds

    def _paid_hotkeys(self) -> Tuple[List[str], set]:
        """The hotkeys paid through the per-hotkey settlements (legacy funded miners, and the real hotkeys of the
        pipeline's paying buckets), and the latter on their own: the standard miners among them."""
        legacy = self._challengeperiod_client.get_hotkeys_by_bucket([MinerBucket.PROBATION, MinerBucket.MAINCOMP])
        standard = [hotkey for hotkey in self._challengeperiod_client.get_hotkeys_by_bucket(self.PIPELINE_PAID_BUCKETS)
                    if not is_synthetic_hotkey(hotkey)]
        return legacy + standard, set(standard)

    def _standard_miner_payout_inputs(self, hotkeys: List[str]) -> Tuple[dict, dict, dict, dict, dict]:
        """For the standard miners among hotkeys: the Grow multiplier each is paid at, what its earlier accounts
        settled at a switch, its sealed weeks, the share of every payout it is paid, and the referral PEM it named at
        opening (those that named one)."""
        payout_scales, settled_segments, sealed_weeks, miner_shares, referrals = {}, {}, {}, {}, {}
        paid = set(hotkeys)
        records = {hotkey: record for hotkey, record in self._miner_account_client.get_standard_accounts().items()
                   if hotkey in paid}
        all_settled = self._debt_ledger_client.get_all_settled_segments() if records else {}
        all_sealed = self._debt_ledger_client.get_sealed_weeks_for(list(records)) if records else {}
        for hotkey, record in records.items():
            info = PipelineAccountInfo.from_standard_miner(record)
            payout_scales[hotkey] = pro_payout_scale(info.standard_account_size, info.pro_account_size, info.payout_scale)
            settled_segments[hotkey] = all_settled.get(hotkey, [])
            sealed_weeks[hotkey] = all_sealed.get(hotkey, {})
            miner_shares[hotkey] = record.miner_share
            if record.referral_hotkey:
                referrals[hotkey] = record.referral_hotkey
        return payout_scales, settled_segments, sealed_weeks, miner_shares, referrals

    @staticmethod
    def _first_full_week_start_ms(first_timestamp_ms: int) -> int:
        """Start of the first week fully covered by data beginning at first_timestamp_ms."""
        week_start_ms = TimeUtil.ms_at_start_of_week(first_timestamp_ms)
        if first_timestamp_ms > week_start_ms:
            return week_start_ms + MS_IN_WEEK
        return week_start_ms

    def _compute_miner_weights(
        self,
        hotkeys_to_compute_weights_for: List[str],
        hotkey_to_idx: dict,
        current_time: int
    ) -> Tuple[List[Tuple[int, float]], List[Tuple[str, float]]]:
        """
        Compute weights for specified miners using debt-based scoring.

        Args:
            hotkeys_to_compute_weights_for: List of miner hotkeys
            hotkey_to_idx: Mapping of hotkey to metagraph index
            current_time: Current time in milliseconds

        Returns:
            Tuple of (netuid_weights, checkpoint_results)
        """
        if len(hotkeys_to_compute_weights_for) == 0:
            return [], []

        logger.info("Calculating new subtensor weights using debt-based scoring...")

        # Get debt ledgers for the specified miners via RPC
        all_debt_ledgers = self._debt_ledger_client.get_all_debt_ledgers()
        filtered_debt_ledgers = {
            hotkey: ledger
            for hotkey, ledger in all_debt_ledgers.items()
            if hotkey in hotkeys_to_compute_weights_for
        }
        all_emissions_ledgers = self._debt_ledger_client.get_all_emissions_ledgers()
        if len(filtered_debt_ledgers) == 0:
            total_ledgers = len(all_debt_ledgers)
            if total_ledgers == 0:
                logger.info(
                    f"No debt ledgers loaded yet. "
                    f"Requested {len(hotkeys_to_compute_weights_for)} hotkeys. "
                    f"Debt ledger daemon likely still building initial data (120s delay + build time). "
                    f"Will retry in 5 minutes."
                )
            else:
                logger.warning(
                    f"No debt ledgers found. "
                    f"Requested {len(hotkeys_to_compute_weights_for)} hotkeys, "
                    f"debt_ledger_client has {total_ledgers} ledgers loaded."
                )
            return [], []

        # Use debt-based scoring with shared metagraph
        verbose = current_time - self._last_verbose_ms >= 30 * 60 * 1000
        if verbose:
            self._last_verbose_ms = current_time

        current_time_ms = TimeUtil.now_in_millis()
        # Get current datetime
        current_dt = TimeUtil.millis_to_datetime(current_time_ms)

        if verbose:
            logger.info(
                f"Computing debt-based weights for {current_dt.strftime('%B %Y')} "
                f"({len(filtered_debt_ledgers)} miners)"
            )

        # Calculate boundaries
        # Needed payout calculation: Sum from activation through end of previous week
        # Payout activation start Nov 3, 2025 Monday 00:00 UTC
        # This allows negative PnL to carry across weeks and offset future gains
        payout_activation_start_dt = datetime(
            DebtBasedScoring.ACTIVATION_YEAR,
            DebtBasedScoring.ACTIVATION_MONTH,
            3, 0, 0, 0,
            tzinfo=timezone.utc
        ) - timedelta(days=7)
        payout_activation_start_ms = int(payout_activation_start_dt.timestamp() * 1000)
        prev_target_end_ms = TimeUtil.ms_at_start_of_week(current_time_ms)

        all_positions = self._position_client.get_positions_for_all_miners()
        all_perf_ledgers = self._perf_ledger_client.get_perf_ledgers()

        # Calculate regular hotkey payouts
        funded_hotkeys, on_pipeline = self._paid_hotkeys()
        payout_scales, settled_segments, sealed_weeks, miner_shares, referrals = self._standard_miner_payout_inputs(
            funded_hotkeys)
        standard_miners = set(payout_scales) | on_pipeline

        # Payout settlements are generated starting the first full week of each miner's debt ledger
        miner_required_payout_settlements = DebtBasedScoring.generate_payout_settlements(
            hotkeys=funded_hotkeys,
            miner_positions=all_positions,
            perf_ledgers=all_perf_ledgers,
            debt_ledgers=filtered_debt_ledgers,
            start_time_ms=payout_activation_start_ms,
            end_time_ms=prev_target_end_ms,
            payout_scales=payout_scales,
            settled_segments=settled_segments,
            sealed_weeks=sealed_weeks,
            miner_shares=miner_shares,
        )
        # A standard miner's weekly payout is split with the permissionless entity miners it owes (its referral, and
        # the terminals that relayed its orders); each PEM is paid its shares as owed emission, capped as a standard
        # miner is, under a key of its own (pem_share_keys) folded into its hotkey's weight once the raw weights are set
        entity_hotkeys = self._challengeperiod_client.get_hotkeys_by_bucket(MinerBucket.ENTITY)
        standard_settlements = {hotkey: payouts for hotkey, payouts in miner_required_payout_settlements.items()
                                if hotkey in standard_miners}
        pem_shares, pem_splits = {}, {}
        if referrals or any(order.relay_hotkey for payouts in standard_settlements.values()
                            for payout in payouts for order in payout.orders):
            split_settlements, pem_shares = DebtBasedScoring.split_pem_shares(
                standard_settlements, referrals, self._entity_client.get_active_pem_takes(), miner_shares=miner_shares,
                breakdown=pem_splits)
            miner_required_payout_settlements = {**miner_required_payout_settlements, **split_settlements}
        with self._results_lock:
            self.pem_splits, self.pem_splits_computed_ms = pem_splits, current_time_ms
        last_closed_week_ms = prev_target_end_ms - MS_IN_WEEK
        pem_share_keys = {}
        for pem, shares in pem_shares.items():
            if pem in hotkey_to_idx:
                pem_share_keys[pem] = pem + self.PEM_SHARE_KEY_SUFFIX
            else:  # not registered: nothing can be paid to it this time, and what it is owed stays owed
                logger.warning(f"[PEM_SPLIT] [{pem}] owed ${sum(shares.values()):.2f} in shares but not in the metagraph")
        # A hotkey with payouts of its own as well (its entity's subaccounts) counts what it received against both, in
        # proportion to what each is owed from the week its emissions ledger starts in: own_emission_share is the part
        # counted against its own payouts, the rest against its shares
        own_emission_share = {}
        for pem, shares in pem_shares.items():
            emissions_checkpoints = all_emissions_ledgers[pem].checkpoints if pem in all_emissions_ledgers else []
            if not emissions_checkpoints:
                continue
            since_ms = TimeUtil.ms_at_start_of_week(emissions_checkpoints[0].chunk_start_ms)
            pem_owed = sum(usd for week_start_ms, usd in shares.items() if week_start_ms >= since_ms)
            own_owed = sum(p.payout_penalized for p in miner_required_payout_settlements.get(pem, [])
                           if p.start_ms >= since_ms)
            if pem in entity_hotkeys and pem in all_debt_ledgers:
                own_owed += max(0.0, DebtBasedScoring.calculate_payout_from_checkpoints(
                    [cp for cp in all_debt_ledgers[pem].checkpoints if since_ms <= cp.timestamp_ms <= prev_target_end_ms]))
            own_emission_share[pem] = own_owed / (own_owed + pem_owed) if own_owed + pem_owed > 0 else 1.0
            logger.info(f"[PEM_SPLIT] [{pem}] shares owed ${pem_owed:.2f}, own payouts ${own_owed:.2f}: "
                        f"{1.0 - own_emission_share[pem]:.2%} of its emissions counted against its shares")

        # What each PEM received each day against its shares, as the weights count it (its part of every chunk from the
        # week after the first week owed), paying the oldest week still owed once that week has closed, and within a
        # week the traders in proportion to what each owes it that week. A day is final once the emissions ledger has
        # recorded past its end
        pem_daily_paid = {}
        for pem, shares in pem_shares.items():
            emissions_checkpoints = sorted(all_emissions_ledgers[pem].checkpoints if pem in all_emissions_ledgers else [],
                                           key=lambda cp: cp.chunk_start_ms)
            if not emissions_checkpoints:
                continue
            owed_since_ms = max(min(shares), TimeUtil.ms_at_start_of_week(emissions_checkpoints[0].chunk_start_ms))
            remaining = {week_start_ms: usd for week_start_ms, usd in sorted(shares.items())
                         if week_start_ms >= owed_since_ms and usd > 0}
            share_of_receipts = 1.0 - own_emission_share.get(pem, 1.0)
            recorded_through_ms = max(cp.chunk_end_ms for cp in emissions_checkpoints)
            days = {}
            for cp in emissions_checkpoints:
                if cp.chunk_start_ms < owed_since_ms + MS_IN_WEEK:
                    continue
                day_start_ms = cp.chunk_start_ms - cp.chunk_start_ms % MS_IN_24_HOURS
                day = days.setdefault(day_start_ms, {"day_start_ms": day_start_ms,
                                                     "day_end_ms": day_start_ms + MS_IN_24_HOURS,
                                                     "final": day_start_ms + MS_IN_24_HOURS <= recorded_through_ms,
                                                     "received_usd": 0.0, "paid_to_shares_usd": 0.0, "traders": {}})
                day["received_usd"] += cp.chunk_emissions_usd
                to_allocate = share_of_receipts * cp.chunk_emissions_usd
                for week_start_ms, owed_usd in remaining.items():
                    if to_allocate <= 0 or week_start_ms + MS_IN_WEEK > cp.chunk_start_ms:
                        break
                    paid_usd = min(to_allocate, owed_usd)
                    if paid_usd <= 0:
                        continue
                    remaining[week_start_ms] -= paid_usd
                    to_allocate -= paid_usd
                    day["paid_to_shares_usd"] += paid_usd
                    week_traders = pem_splits.get(pem, {}).get(week_start_ms, {})
                    week_total = sum(f["referral_usd"] + f["terminal_usd"] for f in week_traders.values())
                    if week_total <= 0:
                        continue
                    for trader, figures in week_traders.items():
                        entry = day["traders"].setdefault((trader, week_start_ms), {
                            "hotkey": trader, "week_start_ms": week_start_ms,
                            "referral_usd": 0.0, "terminal_usd": 0.0, "total_usd": 0.0})
                        entry["referral_usd"] += paid_usd * figures["referral_usd"] / week_total
                        entry["terminal_usd"] += paid_usd * figures["terminal_usd"] / week_total
                        entry["total_usd"] += paid_usd * (figures["referral_usd"] + figures["terminal_usd"]) / week_total
            for day in days.values():
                day["traders"] = sorted(day["traders"].values(), key=lambda t: (t["week_start_ms"], t["hotkey"]))
            pem_daily_paid[pem] = days
        with self._results_lock:
            self.pem_daily_paid = pem_daily_paid

        # Lifetime emissions, kept for logging below.
        all_time_emissions = {
            hotkey: sum(cp.chunk_emissions_usd for cp in ledger.checkpoints)
            for hotkey, ledger in all_emissions_ledgers.items()
        }

        # Underpayment carry: prior weeks' payouts owed minus emissions paid against them.
        miner_required_payouts = {}
        miner_overflow_by_hotkey = {}
        for hotkey, payouts in miner_required_payout_settlements.items():
            current_week_required = payouts[-1].payout_penalized if payouts else 0.0
            prior_payouts = payouts[:-1]

            emissions_checkpoints = all_emissions_ledgers[hotkey].checkpoints if hotkey in all_emissions_ledgers else []
            if prior_payouts and emissions_checkpoints:
                first_full_payout_week_ms = prior_payouts[0].start_ms
                # The week the ledger starts in counts: what pays it is received the week after, all on record
                first_emissions_week_ms = TimeUtil.ms_at_start_of_week(emissions_checkpoints[0].chunk_start_ms)
                overflow_start_ms = max(first_full_payout_week_ms, first_emissions_week_ms)

                payouts_owed = sum(
                    p.payout_penalized for p in prior_payouts if p.start_ms >= overflow_start_ms
                )
                emissions_paid = own_emission_share.get(hotkey, 1.0) * sum(
                    cp.chunk_emissions_usd for cp in emissions_checkpoints
                    if overflow_start_ms + MS_IN_WEEK <= cp.chunk_start_ms
                )
                overflow = max(0.0, payouts_owed - emissions_paid)
            else:
                overflow = 0.0
            miner_overflow_by_hotkey[hotkey] = overflow
            miner_required_payouts[hotkey] = current_week_required + overflow

        miner_required_payouts_raw = {
            hotkey: payouts[-1].payout_raw if payouts else 0.0
            for hotkey, payouts in miner_required_payout_settlements.items()
        }

        # Entity miners have no per-week PayoutSettlement (calculate_payout_from_checkpoints
        # only produces an all-time cumulative HWM total from aggregated subaccount checkpoints).
        # Reproduce a week-scoped target the same way: take the cumulative total through this
        # week and through the prior week, and use the difference.
        entity_miner_required_payouts = {}
        for hotkey in entity_hotkeys:
            entity_checkpoints = all_debt_ledgers[hotkey].checkpoints if hotkey in all_debt_ledgers else []
            checkpoints_through_this_week = [
                cp for cp in entity_checkpoints if cp.timestamp_ms <= prev_target_end_ms
            ]
            checkpoints_through_prior_week = [
                cp for cp in entity_checkpoints if cp.timestamp_ms <= prev_target_end_ms - MS_IN_WEEK
            ]
            cumulative_through_this_week = DebtBasedScoring.calculate_payout_from_checkpoints(
                checkpoints_through_this_week
            )
            cumulative_through_prior_week = DebtBasedScoring.calculate_payout_from_checkpoints(
                checkpoints_through_prior_week
            )
            current_week_required = max(
                0.0, cumulative_through_this_week - cumulative_through_prior_week
            )

            # Same underpayment-carry logic as regular hotkeys, applied to entities' checkpoint series.
            entity_emissions_checkpoints = all_emissions_ledgers[hotkey].checkpoints if hotkey in all_emissions_ledgers else []
            if entity_checkpoints and entity_emissions_checkpoints:
                first_full_payout_week_ms = self._first_full_week_start_ms(entity_checkpoints[0].timestamp_ms)
                first_full_emissions_week_ms = self._first_full_week_start_ms(entity_emissions_checkpoints[0].chunk_start_ms)
                overflow_start_ms = max(first_full_payout_week_ms, first_full_emissions_week_ms)

                payouts_owed_checkpoints = [
                    cp for cp in entity_checkpoints
                    if overflow_start_ms <= cp.timestamp_ms <= prev_target_end_ms - MS_IN_WEEK
                ]
                payouts_owed = max(0.0, DebtBasedScoring.calculate_payout_from_checkpoints(payouts_owed_checkpoints))
                emissions_paid = own_emission_share.get(hotkey, 1.0) * sum(
                    cp.chunk_emissions_usd for cp in entity_emissions_checkpoints
                    if overflow_start_ms + MS_IN_WEEK <= cp.chunk_start_ms
                )
                overflow = max(0.0, payouts_owed - emissions_paid)
            else:
                overflow = 0.0
            entity_miner_required_payouts[hotkey] = current_week_required + overflow
            # Small hotkey count (few entities); log unconditionally, not gated on `verbose`,
            # so this is visible on every run while diagnosing the this-week-vs-prior-week diff.
            latest_ts = entity_checkpoints[-1].timestamp_ms if entity_checkpoints else None
            latest_str = TimeUtil.millis_to_short_date_str(latest_ts) if latest_ts else "n/a"
            logger.info(
                f"[PAYOUT_ENTITY_DEBUG] [{hotkey}] total_checkpoints={len(entity_checkpoints)}, "
                f"latest_checkpoint={latest_str}, "
                f"checkpoints_through_this_week={len(checkpoints_through_this_week)} "
                f"(cumulative=${cumulative_through_this_week:.2f}), "
                f"checkpoints_through_prior_week={len(checkpoints_through_prior_week)} "
                f"(cumulative=${cumulative_through_prior_week:.2f}), "
                f"all_time_emissions=${all_time_emissions.get(hotkey, 0.0):.2f}, "
                f"overflow=${overflow:.2f}, "
                f"weekly_target=${entity_miner_required_payouts[hotkey]:.2f}"
            )

        # Combine miner and entity weekly targets into a unified dict
        all_required_payouts = {**miner_required_payouts, **entity_miner_required_payouts}

        # Weekly payout targets are already HWM-gated and floored at zero per-settlement;
        # no further "already paid" subtraction is needed or wanted here (see #862/#865:
        # emissions are distributed pro-rata with no burn, so nothing needs to be trued up
        # against actual on-chain payments).
        miner_remaining_payouts_usd = {
            hotkey: max(0.0, payout_penalized)
            for hotkey, payout_penalized in all_required_payouts.items()
        }

        # Closed accounts that burned their collateral are refunded what their close earned, as owed emission: capped like
        # a standard miner's (no dust, no share of a surplus), a day's share at a time (STANDARD_MINER_REFUND_PAYOUT_DAYS)
        # whatever day of the week it is
        standard_refunds = self._standard_refunds_usd(set(hotkey_to_idx), all_emissions_ledgers, current_time_ms)
        capped_hotkeys = standard_miners | set(standard_refunds) | set(pem_share_keys.values())

        # A PEM's shares as a standard miner's payouts: the week that closed, plus what earlier weeks owed less the
        # part of the emissions received since counted against them (a week's payment lands the week after)
        days_until_target = 7 - current_dt.weekday()
        capped_targets = {}
        for pem, key in pem_share_keys.items():
            shares = pem_shares[pem]
            current_week_required = shares.get(last_closed_week_ms, 0.0)
            emissions_checkpoints = all_emissions_ledgers[pem].checkpoints if pem in all_emissions_ledgers else []
            overflow = 0.0
            if emissions_checkpoints:
                owed_since_ms = max(min(shares), TimeUtil.ms_at_start_of_week(emissions_checkpoints[0].chunk_start_ms))
                owed_usd = sum(usd for week_start_ms, usd in shares.items() if week_start_ms >= owed_since_ms)
                paid_usd = (1.0 - own_emission_share.get(pem, 1.0)) * sum(
                    cp.chunk_emissions_usd for cp in emissions_checkpoints
                    if cp.chunk_start_ms >= owed_since_ms + MS_IN_WEEK)
                prior_owed_usd = owed_usd - (current_week_required if last_closed_week_ms >= owed_since_ms else 0.0)
                overflow = max(0.0, prior_owed_usd - paid_usd)
                capped_targets[key] = max(0.0, owed_usd - paid_usd) / days_until_target
            miner_overflow_by_hotkey[key] = overflow
            miner_remaining_payouts_usd[key] = current_week_required + overflow
            logger.info(f"[PEM_SPLIT] [{pem}] week's shares ${current_week_required:.2f}, overflow ${overflow:.2f}")

        total_remaining_payout_usd = sum(miner_remaining_payouts_usd.values())
        logger.info(
            f"[PAYOUT] SUMMARY ({len(miner_remaining_payouts_usd)} miners): "
            f"weekly_payouts=${total_remaining_payout_usd:.2f} "
            f"(week ending {TimeUtil.millis_to_short_date_str(prev_target_end_ms)})"
        )

        if verbose:
            _payouts_sorted = sorted(all_required_payouts.keys(), key=lambda hk: miner_remaining_payouts_usd.get(hk, 0.0), reverse=True)
            for hotkey in _payouts_sorted:
                weekly_target = miner_remaining_payouts_usd.get(hotkey, 0.0)
                payout_raw = miner_required_payouts_raw.get(hotkey, 0.0)
                all_time = all_time_emissions.get(hotkey, 0.0)
                settlements = miner_required_payout_settlements.get(hotkey, [])
                if settlements:
                    week_start = TimeUtil.millis_to_datetime(settlements[-1].start_ms).strftime('%Y-%m-%d')
                    week_end = TimeUtil.millis_to_datetime(settlements[-1].end_ms).strftime('%Y-%m-%d')
                    week_range = f" ({week_start} - {week_end})"
                else:
                    week_range = ""
                overflow = miner_overflow_by_hotkey.get(hotkey, 0.0)
                logger.info(
                    f"[PAYOUT] [{hotkey}] weekly_target=${weekly_target:.2f} "
                    f"(raw=${payout_raw:.2f}, overflow=${overflow:.2f}){week_range}, "
                    f"all_time_emissions=${all_time:.2f}"
                )

        # What the refunds still owe counts in the week's total, as a week's payout does, so that when the week's
        # emissions do not cover everything owed they are paid pro rata with everyone else
        total_remaining_payout_usd += sum(owed for _daily, owed in standard_refunds.values())
        # Estimate projected emissions in USD for weight normalization
        projected_alpha_available = DebtBasedScoring._estimate_alpha_emissions_until_target(
            metagraph_client=self._metagraph_client,
            days_until_target=days_until_target,
            verbose=verbose,
        )
        projected_usd_available = DebtBasedScoring._convert_alpha_to_usd(
            alpha_amount=projected_alpha_available,
            metagraph_client=self._metagraph_client,
            verbose=verbose
        )

        if verbose:
            logger.info(
                f"[PAYOUT_DEBUG] PROJECTED EMISSIONS: {projected_alpha_available:.2f} ALPHA = "
                f"${projected_usd_available:.2f} USD over {days_until_target} days "
                f"(${projected_usd_available / days_until_target:.2f}/day)"
            )

        if total_remaining_payout_usd > 0:
            DebtBasedScoring.log_projections(self._metagraph_client, days_until_target, verbose, total_remaining_payout_usd)

        # Spread remaining payouts over days until target
        miner_daily_target_payouts_usd = {
            hotkey: remaining / days_until_target
            for hotkey, remaining in miner_remaining_payouts_usd.items()
        }
        for hotkey, (daily, _owed) in standard_refunds.items():
            miner_daily_target_payouts_usd[hotkey] = miner_daily_target_payouts_usd.get(hotkey, 0.0) + daily
        projected_daily_usd = projected_usd_available / days_until_target

        # A standard miner's weight is a share of the day's emissions: its target is what it is still owed (closed weeks
        # owed less emissions received since) over the days left, so a day's error is made up on the next days
        for hotkey in standard_miners:
            payouts = miner_required_payout_settlements.get(hotkey) or []
            emissions_checkpoints = all_emissions_ledgers[hotkey].checkpoints if hotkey in all_emissions_ledgers else []
            if not payouts or not emissions_checkpoints:
                continue  # nothing received on record yet: the day's figure stands
            # From the week the emissions ledger starts in (a hotkey registered mid-week is owed that week too), never
            # a week before it, whose payment the ledger has not recorded
            owed_since_ms = max(payouts[0].start_ms, TimeUtil.ms_at_start_of_week(emissions_checkpoints[0].chunk_start_ms))
            owed_usd = sum(p.payout_penalized for p in payouts if p.start_ms >= owed_since_ms)
            paid_usd = own_emission_share.get(hotkey, 1.0) * sum(cp.chunk_emissions_usd for cp in emissions_checkpoints
                                                                 if cp.chunk_start_ms >= owed_since_ms + MS_IN_WEEK)
            capped_targets[hotkey] = max(0.0, owed_usd - paid_usd) / days_until_target
        for hotkey, (daily, _owed) in standard_refunds.items():
            # Counted from the emissions received since the close, so it is already what is still owed
            capped_targets[hotkey] = capped_targets.get(hotkey, 0.0) + daily
        # Whether the week's emissions cover everything owed decides the cap for the whole week
        emissions_cover_owed = projected_daily_usd > 0 and projected_daily_usd * 7 >= total_remaining_payout_usd
        cap_applied = emissions_cover_owed and any(hotkey in miner_daily_target_payouts_usd for hotkey in capped_hotkeys)

        # Normalize daily payouts against projected daily emissions to get raw weights
        raw_debt_weights = DebtBasedScoring._compute_raw_weights_from_payouts(
            miner_daily_target_payouts_usd=miner_daily_target_payouts_usd,
            projected_daily_emissions_usd=projected_daily_usd,
            verbose=verbose,
            capped_hotkeys=capped_hotkeys,
            capped_targets=capped_targets,
            emissions_cover_owed=emissions_cover_owed,
        )
        # Each PEM's shares join its hotkey's weight; one with no payouts of its own (no subaccount earning) is held
        # with the capped miners, and never shaved for the others' dust
        held_hotkeys = capped_hotkeys - set(pem_share_keys.values())
        for pem, key in pem_share_keys.items():
            raw_debt_weights[pem] = raw_debt_weights.get(pem, 0.0) + raw_debt_weights.pop(key, 0.0)
            miner_daily_target_payouts_usd[pem] = (miner_daily_target_payouts_usd.get(pem, 0.0)
                                                   + miner_daily_target_payouts_usd.pop(key, 0.0))
            if not all_required_payouts.get(pem):
                held_hotkeys.add(pem)

        # Enforce minimum dust weights per bucket for all eligible hotkeys
        miner_weights_with_minimums = DebtBasedScoring._apply_minimum_weights(
            eligible_hotkeys=hotkeys_to_compute_weights_for + [hotkey for hotkey in [*standard_refunds, *pem_share_keys]
                                                               if hotkey not in hotkeys_to_compute_weights_for],
            raw_debt_weights=raw_debt_weights,
            ledger_dict=filtered_debt_ledgers,
            challengeperiod_client=self._challengeperiod_client,
            miner_account_client=self._miner_account_client,
            current_time_ms=current_time_ms,
            verbose=verbose,
            no_dust_hotkeys=capped_hotkeys - set(pem_share_keys.values()),
        )
        if cap_applied:
            miner_weights_with_minimums = DebtBasedScoring._hold_capped_weights(
                miner_weights_with_minimums, held_hotkeys, raw_debt_weights)

        if verbose:
            logger.info(
                f"[PAYOUT_DEBUG] WEIGHT SUMMARY: {len(miner_weights_with_minimums)} miners, "
                f"total_remaining=${total_remaining_payout_usd:.2f}, "
                f"projected_daily_emissions=${projected_daily_usd:.2f}, "
                f"days_until_target={days_until_target}"
            )
            for hk, w in sorted(miner_weights_with_minimums.items(), key=lambda x: -x[1]):
                daily_target = miner_daily_target_payouts_usd.get(hk, 0.0)
                if daily_target > 0:
                    logger.info(
                        f"[PAYOUT_DEBUG] TOP WEIGHT [{hk}]: weight={w:.8f}, "
                        f"daily_target=${daily_target:.2f}"
                    )

        # Normalize weights; excess emissions assigned to burn address
        checkpoint_results = DebtBasedScoring._normalize_with_burn_address(
            weights=miner_weights_with_minimums,
            metagraph_client=self._metagraph_client,
            is_testnet=not self.is_mainnet,
            verbose=verbose
        )

        logger.info(f"Debt-based scoring results: [{checkpoint_results}]")

        checkpoint_netuid_weights = []
        for miner, score in checkpoint_results:
            if miner in hotkey_to_idx:
                checkpoint_netuid_weights.append((
                    hotkey_to_idx[miner],
                    score
                ))
            else:
                logger.error(f"Miner {miner} not found in the metagraph.")

        return checkpoint_netuid_weights, checkpoint_results

    def get_pem_splits(self, pem_hotkey: str, from_week_ms: int | None = None, to_week_ms: int | None = None,
                       by_day: bool = False) -> dict:
        """A PEM's referral and terminal shares as the latest weight setting computed them (recomputed every run, so
        a week's figures change while its payouts do, and are absent while the PEM is closed or blacklisted), for the
        weeks starting from from_week_ms through to_week_ms, newest first, each with its traders. by_day: what it
        received each day against its shares instead, for the days starting from from_week_ms through to_week_ms
        (day starts), newest first, each with the traders and weeks it paid."""
        if by_day:
            with self._results_lock:
                by_day_start = self.pem_daily_paid.get(pem_hotkey, {})
                computed_ms = self.pem_splits_computed_ms
            days = [{**day, "traders": [dict(trader) for trader in day["traders"]]}
                    for day_start_ms, day in sorted(by_day_start.items(), reverse=True)
                    if (from_week_ms is None or day_start_ms >= from_week_ms)
                    and (to_week_ms is None or day_start_ms <= to_week_ms)]
            return {"computed_ms": computed_ms, "days": days}
        with self._results_lock:
            by_week = self.pem_splits.get(pem_hotkey, {})
            computed_ms = self.pem_splits_computed_ms
        weeks = []
        for week_start_ms in sorted(by_week, reverse=True):
            if (from_week_ms is not None and week_start_ms < from_week_ms) or (
                    to_week_ms is not None and week_start_ms > to_week_ms):
                continue
            traders = [{"hotkey": trader, **figures} for trader, figures in sorted(by_week[week_start_ms].items())]
            referral_usd = sum(trader["referral_usd"] for trader in traders)
            terminal_usd = sum(trader["terminal_usd"] for trader in traders)
            weeks.append({"week_start_ms": week_start_ms, "week_end_ms": week_start_ms + MS_IN_WEEK,
                          "referral_usd": referral_usd, "terminal_usd": terminal_usd,
                          "total_usd": referral_usd + terminal_usd, "traders": traders})
        return {"computed_ms": computed_ms, "weeks": weeks}

    def _send_weight_request(self, transformed_list: List[Tuple[int, float]]):
        """
        Send weight setting request to SubtensorOpsManager via RPC.

        Args:
            transformed_list: List of (uid, weight) tuples
        """
        try:
            uids = [x[0] for x in transformed_list]
            weights = [x[1] for x in transformed_list]

            # Send request via RPC (synchronous - get success/failure feedback)
            result = self._subtensor_ops_client.set_weights_rpc(
                uids=uids,
                weights=weights,
                version_key=self.subnet_version
            )

            if result.get('success'):
                logger.info(f"Weight request succeeded: {len(uids)} UIDs via RPC")
            else:
                error = result.get('error', 'Unknown error')
                logger.error(f"Weight request failed: {error}")

                # NOTE: Don't send Slack alert here - SubtensorOpsManager handles alerting
                # with proper benign error filtering (e.g., "too soon to commit weights").

        except Exception as e:
            logger.error(f"Error sending weight request via RPC: {e}")
            logger.error(traceback.format_exc())

            if self.slack_notifier:
                compact_trace = ErrorUtils.get_compact_stacktrace(e)
                self.slack_notifier.send_message(
                    f"Weight request RPC error!\n"
                    f"Error: {str(e)}\n"
                    f"Trace: {compact_trace}",
                    level="error"
                )

    # ==================== Getter Methods ====================

    def get_checkpoint_results(self) -> List[Tuple[str, float]]:
        """Get latest checkpoint results (thread-safe)."""
        with self._results_lock:
            return list(self.checkpoint_results)

    def get_transformed_list(self) -> List[Tuple[int, float]]:
        """Get latest transformed weight list (thread-safe)."""
        with self._results_lock:
            return list(self.transformed_list)
