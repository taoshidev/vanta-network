# developer: jbonilla
# Copyright (c) 2024 Taoshi Inc
"""
ChallengePeriodServer - RPC server for challenge period management.

This server runs in its own process and exposes challenge period management via RPC.
Clients connect using ChallengePeriodClient.

"""
import threading
from typing import Tuple
from vali_objects.enums.miner_bucket_enum import MinerBucket
from vali_objects.challenge_period.challengeperiod_manager import ChallengePeriodManager
from vali_objects.enums.drawdown_criteria_enum import DrawdownCriteria
from vali_objects.vali_config import ValiConfig, RPCConnectionMode
from shared_objects.rpc.common_data_client import CommonDataClient
from shared_objects.rpc.rpc_server_base import RPCServerBase
from shared_objects.log import logger


class ChallengePeriodServer(RPCServerBase):
    service_name = ValiConfig.RPC_CHALLENGEPERIOD_SERVICE_NAME
    service_port = ValiConfig.RPC_CHALLENGEPERIOD_PORT

    def __init__(
        self,
        *,
        is_backtesting=False,
        slack_notifier=None,
        start_server=True,
        start_daemon=False,
        running_unit_tests: bool = False,
        connection_mode: RPCConnectionMode = RPCConnectionMode.RPC
    ):
        """
        Initialize ChallengePeriodServer IN-PROCESS (never spawns).

        Args:
            is_backtesting: Whether running in backtesting mode
            slack_notifier: Slack notifier for alerts
            start_server: Whether to start RPC server immediately
            start_daemon: Whether to start daemon immediately
            running_unit_tests: Whether running in test mode
            connection_mode: RPCConnectionMode.LOCAL for tests, RPCConnectionMode.RPC for production
        """
        self.running_unit_tests = running_unit_tests

        # Always create in-process - constructor NEVER spawns
        logger.info("[CP_SERVER] Creating ChallengePeriodServer in-process")

        # Create own CommonDataClient (forward compatibility - no parameter passing)
        self._common_data_client = CommonDataClient(
            connect_immediately=(connection_mode == RPCConnectionMode.RPC),
            connection_mode=connection_mode
        )

        # Create the actual ChallengePeriodManager FIRST, before RPCServerBase.__init__
        # This ensures _manager exists before RPC server starts accepting calls (if start_server=True)
        # CRITICAL: Prevents race condition where RPC calls fail with AttributeError during initialization
        self._manager = ChallengePeriodManager(
            is_backtesting=is_backtesting,
            running_unit_tests=running_unit_tests,
            connection_mode=connection_mode
        )

        logger.info("[CP_SERVER] ChallengePeriodManager initialized")

        # Set by the MDD checker after each pass (request_refresh_rpc). The daemon waits on it so the
        # refresh always runs on the equity MDD just updated. Created before the RPC server starts.
        self._refresh_requested = threading.Event()
        self._fallback_refresh_s = ValiConfig.CHALLENGE_PERIOD_FALLBACK_REFRESH_TIME_MS / 1000

        # Initialize RPCServerBase (may start RPC server immediately if start_server=True)
        # At this point, self._manager exists, so RPC calls won't fail
        RPCServerBase.__init__(
            self,
            service_name=ValiConfig.RPC_CHALLENGEPERIOD_SERVICE_NAME,
            port=ValiConfig.RPC_CHALLENGEPERIOD_PORT,
            slack_notifier=slack_notifier,
            start_server=start_server,
            start_daemon=False,  # We'll start daemon after full initialization
            daemon_interval_s=1,  # pacing comes from waiting on the MDD trigger in run_daemon_iteration
            hang_timeout_s=self._fallback_refresh_s * 2,
            connection_mode=connection_mode,
        )

        # Start daemon if requested (deferred until all initialization complete)
        if start_daemon:
            self.start_daemon()

    # ==================== RPCServerBase Abstract Methods ====================

    def run_daemon_iteration(self) -> str | None:
        """
        Single iteration of daemon work. Called by RPCServerBase daemon loop.

        Waits for the MDD checker's trigger (or the fallback interval), checks for sync in progress,
        then refreshes challenge period.
        """
        # Clear before refreshing so a trigger that arrives mid-refresh queues the next one. Any number
        # of triggers during a refresh collapse into a single follow-up refresh.
        if not self._refresh_requested.wait(timeout=self._fallback_refresh_s):
            logger.warning(f"[CP_SERVER] No MDD trigger in {self._fallback_refresh_s:.0f}s, refreshing on fallback")
        self._refresh_requested.clear()

        # Shutdown may have been signaled during the wait; don't start a refresh against stopping servers
        if self._is_shutdown():
            return

        if self.sync_in_progress:
            logger.warning("ChallengePeriodManager: Sync in progress, skipping refresh until MDD's next pass")
            return

        # Capture epoch at START of iteration
        iteration_epoch = self.sync_epoch

        # Run the challenge period refresh with captured epoch
        return self._manager.refresh(iteration_epoch=iteration_epoch)

    @property
    def sync_in_progress(self):
        """Get sync_in_progress flag via CommonDataClient."""
        return self._common_data_client.get_sync_in_progress()

    @property
    def sync_epoch(self):
        """Get sync_epoch value via CommonDataClient."""
        return self._common_data_client.get_sync_epoch()

    # ==================== RPC Methods (exposed to client) ====================

    def request_refresh_rpc(self) -> None:
        """Ask the daemon to refresh now. Called by the MDD checker after each pass; returns immediately."""
        self._refresh_requested.set()

    def get_health_check_details(self) -> dict:
        return {"active_miners_count": len(self._manager.miner_states)}

    def set_miner_bucket_rpc(
        self,
        hotkey: str,
        bucket: MinerBucket,
        start_time_ms: int,
        drawdown_criteria: DrawdownCriteria = DrawdownCriteria.TRAILING,
        intraday_drawdown_threshold: float | None = None,
        eod_hwm_threshold: float | None = None,
    ) -> bool:
        return self._manager.set_miner_bucket(hotkey, bucket, start_time_ms, drawdown_criteria=drawdown_criteria,
                                              intraday_drawdown_threshold=intraday_drawdown_threshold,
                                              eod_hwm_threshold=eod_hwm_threshold)

    def can_admin_set_bucket_rpc(self, hotkey: str, bucket: MinerBucket) -> Tuple[bool, str]:
        return self._manager.can_admin_set_bucket(hotkey, bucket)

    def admin_set_bucket_rpc(self, hotkey: str, bucket: MinerBucket, current_time_ms: int) -> Tuple[bool, str]:
        return self._manager.admin_set_bucket(hotkey, bucket, current_time_ms)

    def promote_subaccount_rpc(
        self, hotkey: str, current_time_ms: int, pro_account_size: float | None = None
    ) -> Tuple[bool, str]:
        """Promote a subaccount into its bucket's promotion_target at the entity's request."""
        return self._manager.promote_subaccount(hotkey, current_time_ms, pro_account_size)

    def update_drawdown_criteria_rpc(self, hotkey: str, criteria: DrawdownCriteria) -> Tuple[bool, str]:
        return self._manager.update_drawdown_criteria(hotkey, criteria)

    def remove_miners_rpc(self, hotkeys: str | list[str]) -> bool:
        return self._manager.remove_miners(hotkeys)

    def has_miner_rpc(self, hotkey: str) -> bool:
        return self._manager.has_miner(hotkey)

    def get_miner_bucket_rpc(self, hotkey: str, timestamp_ms: int | None = None) -> MinerBucket | None:
        return self._manager.get_miner_bucket(hotkey, timestamp_ms)

    def get_miner_buckets_rpc(self, hotkeys: list[str], timestamp_ms: int | None = None) -> dict[str, MinerBucket | None]:
        return self._manager.get_miner_buckets(hotkeys, timestamp_ms)

    def get_miner_start_time_rpc(self, hotkey: str) -> int | None:
        return self._manager.get_miner_start_time(hotkey)

    def get_hotkeys_by_bucket_rpc(self, buckets: MinerBucket | list[MinerBucket]) -> list[str]:
        return self._manager.get_hotkeys_by_bucket(buckets)

    def get_all_miner_hotkeys_rpc(self) -> list:
        return self._manager.get_all_miner_hotkeys()

    def get_miners_rpc(self, buckets: MinerBucket | list[MinerBucket]) -> dict[str, int]:
        return self._manager.get_miners(buckets)

    def get_miner_scores_rpc(self) -> tuple:
        return self._manager.get_miner_scores()

    def get_dashboard_rpc(self, hotkey: str) -> dict | None:
        return self._manager.get_dashboard(hotkey)

    def get_bucket_history_rpc(self, hotkey: str) -> list[dict] | None:
        return self._manager.get_bucket_history(hotkey)

    def get_bucket_statistics_rpc(self, hotkey: str, bucket: str | None = None, start_ms: int | None = None,
                                  include: list[str] | None = None, limit: int | None = None) -> dict | None:
        return self._manager.get_bucket_statistics(hotkey, bucket, start_ms, include, limit)

    def get_bucket_history_checkpoint_dict_rpc(self) -> dict:
        return self._manager.get_bucket_history_checkpoint_dict()

    def sync_bucket_history_rpc(self, checkpoint_dict: dict) -> dict:
        return self._manager.sync_bucket_history(checkpoint_dict)

    def get_bucket_segments_rpc(self, hotkey: str) -> list[dict]:
        return self._manager.get_bucket_segments(hotkey)

    def get_payout_records_rpc(self, hotkey: str) -> list[dict]:
        return self._manager.get_payout_records(hotkey)

    def admin_update_payout_record_rpc(self, hotkey: str, segment_start_ms: int, remove: bool = False,
                                       recompute: bool = False, dry_run: bool = False) -> Tuple[bool, str, dict | None]:
        return self._manager.admin_update_payout_record(hotkey, segment_start_ms, remove, recompute, dry_run)

    def get_unrecorded_segment_payouts_rpc(self, payee: str) -> list[dict]:
        return self._manager.get_unrecorded_segment_payouts(payee)

    def on_positions_changed_rpc(self, hotkey: str, position_uuids: list[str], from_ms: int) -> list[dict]:
        return self._manager.on_positions_changed(hotkey, position_uuids, from_ms)

    def admin_drop_closed_weeks_rpc(self, hotkey: str) -> list[int]:
        return self._manager.admin_drop_closed_weeks(hotkey)

    def admin_set_payout_override_rpc(self, hotkey: str, segment_start_ms: int, week_start_ms: int,
                                      payout_usd: float | None = None, clear: bool = False,
                                      note: str | None = None, emissions_only: bool = False) -> Tuple[bool, str, dict | None]:
        return self._manager.admin_set_payout_override(hotkey, segment_start_ms, week_start_ms, payout_usd, clear, note,
                                                       emissions_only=emissions_only)

    def get_payout_overrides_rpc(self, hotkey: str) -> list[dict]:
        return self._manager.get_payout_overrides(hotkey)

    def get_soft_breach_weeks_rpc(self, hotkey: str) -> dict | None:
        return self._manager.get_soft_breach_weeks(hotkey)

    def admin_set_soft_breach_week_rpc(self, hotkey: str, week_start_ms: int,
                                       days: list[int] | None) -> Tuple[bool, str]:
        return self._manager.admin_set_soft_breach_week(hotkey, week_start_ms, days)

    def get_drawdown_snapshot_fields_rpc(self, hotkeys: list[str] | None = None) -> dict[str, dict]:
        return self._manager.get_drawdown_snapshot_fields(hotkeys)

    def get_drawdown_stats_rpc(self, hotkey: str) -> dict | None:
        return self._manager.get_drawdown_stats(hotkey)

    def get_pro_stats_rpc(self, hotkey: str) -> dict | None:
        return self._manager.get_pro_stats(hotkey)

    def get_auto_promotion_rpc(self, hotkey: str) -> dict | None:
        return self._manager.get_auto_promotion(hotkey)

    def to_checkpoint_dict_rpc(self) -> dict:
        return self._manager.to_checkpoint_dict()

    def sync_challenge_period_data_rpc(self, miner_states_data: dict) -> None:
        return self._manager.sync_challenge_period_data(miner_states_data)

    def revert_elimination_rpc(self, hotkey: str, resume_segment: bool = True) -> bool:
        return self._manager.revert_elimination(hotkey, resume_segment)

    def set_miner_drawdown_stats_rpc(self, hotkey: str, updates: dict, force: bool = False) -> Tuple[bool, str, dict | None]:
        return self._manager.set_miner_drawdown_stats(hotkey, updates, force)

    def clear_test_state_rpc(self) -> None:
        """Clear all miner states for test isolation."""
        assert self.running_unit_tests, "clear_test_state_rpc should only be called in unit tests"
        with self._manager._buckets_lock:
            self._manager.miner_states.clear()
        if self._manager._bucket_history.enabled:
            self._manager._bucket_history.clear_for_test()
