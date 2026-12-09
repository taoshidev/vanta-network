# developer: jbonilla
# Copyright (c) 2024 Taoshi Inc
"""
ChallengePeriodClient - Lightweight RPC client for challenge period management.

This client connects to the ChallengePeriodServer via RPC.
Can be created in ANY process - just needs the server to be running.

Usage:
    from vali_objects.challenge_period.challengeperiod_client import ChallengePeriodClient

    # Connect to server (uses ValiConfig.RPC_CHALLENGEPERIOD_PORT by default)
    client = ChallengePeriodClient()

    if client.has_miner(hotkey):
        bucket = client.get_miner_bucket(hotkey)

    # In child processes - same pattern, port from ValiConfig
    def child_func():
        client = ChallengePeriodClient()
        client.get_testing_miners()
"""
from typing import Tuple
from shared_objects.rpc.rpc_client_base import RPCClientBase
from vali_objects.enums.miner_bucket_enum import MinerBucket
from vali_objects.enums.drawdown_criteria_enum import DrawdownCriteria
from vali_objects.vali_config import ValiConfig, RPCConnectionMode


class ChallengePeriodClient(RPCClientBase):
    """
    Lightweight RPC client for ChallengePeriodServer.

    Can be created in ANY process. No server ownership.
    Port is obtained from ValiConfig.RPC_CHALLENGEPERIOD_PORT.

    In LOCAL mode (connection_mode=RPCConnectionMode.LOCAL), the client won't connect via RPC.
    Instead, use set_direct_server() to provide a direct ChallengePeriodServer instance.
    """

    def __init__(
        self,
        port: int = None,
        connection_mode: RPCConnectionMode = RPCConnectionMode.RPC,
        running_unit_tests: bool = False
    ):
        """
        Initialize challenge period client.

        Args:
            port: Port number of the challenge period server (default: ValiConfig.RPC_CHALLENGEPERIOD_PORT)
            connection_mode: RPCConnectionMode.LOCAL for tests (use set_direct_server()), RPCConnectionMode.RPC for production
        """
        self._direct_server = None
        self.running_unit_tests = running_unit_tests

        # In LOCAL mode, don't connect via RPC - tests will set direct server
        super().__init__(
            service_name=ValiConfig.RPC_CHALLENGEPERIOD_SERVICE_NAME,
            port=port or ValiConfig.RPC_CHALLENGEPERIOD_PORT,
            max_retries=5,
            retry_delay_s=1.0,
            connect_immediately=False,
            connection_mode=connection_mode
        )

    # ==================== Active Miners Methods ====================

    def has_miner(self, hotkey: str) -> bool:
        """Fast check if a miner is in active_miners (O(1))."""
        return self._server.has_miner_rpc(hotkey)

    def get_miner_bucket(self, hotkey: str, timestamp_ms: int | None = None) -> MinerBucket | None:
        """Get the bucket of a miner, optionally at a specific timestamp."""
        return self._server.get_miner_bucket_rpc(hotkey, timestamp_ms)

    def get_miner_buckets(self, hotkeys: list[str], timestamp_ms: int | None = None) -> dict[str, MinerBucket | None]:
        """Get buckets for multiple miners in one call."""
        return self._server.get_miner_buckets_rpc(hotkeys, timestamp_ms)

    def get_miner_start_time(self, hotkey: str) -> int | None:
        """Get the start time of a miner's current bucket."""
        return self._server.get_miner_start_time_rpc(hotkey)

    def get_hotkeys_by_bucket(self, buckets: MinerBucket | list[MinerBucket]) -> list[str]:
        """Get all hotkeys in a specific bucket."""
        return self._server.get_hotkeys_by_bucket_rpc(buckets)

    def get_all_miner_hotkeys(self) -> list[str]:
        """Get list of all active miner hotkeys."""
        return self._server.get_all_miner_hotkeys_rpc()

    def get_dashboard(self, hotkey) -> dict | None:
        return self._server.get_dashboard_rpc(hotkey)

    def get_bucket_history(self, hotkey) -> list[dict] | None:
        return self._server.get_bucket_history_rpc(hotkey)

    def get_bucket_statistics(self, hotkey: str, bucket: str | None = None, start_ms: int | None = None,
                              include: list[str] | None = None, limit: int | None = None) -> dict | None:
        """A miner's bucket segments with the sections asked for (summary, positions, snapshots, stats)."""
        return self._server.get_bucket_statistics_rpc(hotkey, bucket, start_ms, include, limit)

    def get_bucket_history_checkpoint_dict(self) -> dict:
        """Bucket segment summaries for the validator checkpoint."""
        return self._server.get_bucket_history_checkpoint_dict_rpc()

    def sync_bucket_history(self, checkpoint_dict: dict) -> dict:
        """Merge bucket segment summaries from a validator checkpoint."""
        return self._server.sync_bucket_history_rpc(checkpoint_dict)

    def get_bucket_segments(self, hotkey: str) -> list[dict]:
        """A miner's bucket segment summaries, oldest first, without reverted ones."""
        return self._server.get_bucket_segments_rpc(hotkey)

    def get_payout_records(self, hotkey: str) -> list[dict]:
        """The payout records pinned on a miner's bucket segments."""
        return self._server.get_payout_records_rpc(hotkey)

    def admin_update_payout_record(self, hotkey: str, segment_start_ms: int, remove: bool = False,
                                   recompute: bool = False, dry_run: bool = False) -> Tuple[bool, str, dict | None]:
        """Remove or recompute a segment's payout record (dry_run: compute without saving).
        Returns (success, message, record)."""
        return self._server.admin_update_payout_record_rpc(hotkey, segment_start_ms, remove, recompute, dry_run)

    def get_unrecorded_segment_payouts(self, payee: str) -> list[dict]:
        """The payee's closed earning segments without a payout record, with what a recompute would pin."""
        return self._server.get_unrecorded_segment_payouts_rpc(payee)

    def on_positions_changed(self, hotkey: str, position_uuids: list[str], from_ms: int) -> list[dict]:
        """Recompute the segment payouts after positions were edited or removed, from the payout week
        of from_ms. Returns one row per segment recomputed."""
        return self._server.on_positions_changed_rpc(hotkey, position_uuids, from_ms)

    def admin_drop_closed_weeks(self, hotkey: str) -> list[int]:
        """Drop the frozen payout weeks of the bucket a reset starts over. Returns the week starts dropped."""
        return self._server.admin_drop_closed_weeks_rpc(hotkey)

    def admin_set_payout_override(self, hotkey: str, segment_start_ms: int, week_start_ms: int,
                                  payout_usd: float | None = None, clear: bool = False,
                                  note: str | None = None, emissions_only: bool = False) -> Tuple[bool, str, dict | None]:
        """Set or clear one segment-week's payout. Returns (success, message, the segment's overrides)."""
        return self._server.admin_set_payout_override_rpc(hotkey, segment_start_ms, week_start_ms, payout_usd,
                                                          clear, note, emissions_only)

    def get_payout_overrides(self, hotkey: str) -> list[dict]:
        """The payout overrides of a miner's segments."""
        return self._server.get_payout_overrides_rpc(hotkey)

    def get_soft_breach_weeks(self, hotkey: str) -> dict | None:
        """Week start -> latched calmar breach days."""
        return self._server.get_soft_breach_weeks_rpc(hotkey)

    def admin_set_soft_breach_week(self, hotkey: str, week_start_ms: int,
                                   days: list[int] | None) -> Tuple[bool, str]:
        """Set one week's breached days (None drops the week). Returns (success, message)."""
        return self._server.admin_set_soft_breach_week_rpc(hotkey, week_start_ms, days)

    def get_drawdown_snapshot_fields(self, hotkeys: list[str] | None = None) -> dict[str, dict]:
        """Per-hotkey drawdown fields stamped onto account snapshots."""
        return self._server.get_drawdown_snapshot_fields_rpc(hotkeys)

    def set_miner_bucket(
        self,
        hotkey: str,
        bucket: MinerBucket,
        start_time_ms: int,
        drawdown_criteria: DrawdownCriteria = DrawdownCriteria.TRAILING,
        intraday_drawdown_threshold: float | None = None,
        eod_hwm_threshold: float | None = None,
    ) -> bool:
        """Set or update a miner's bucket information."""
        return self._server.set_miner_bucket_rpc(hotkey, bucket, start_time_ms, drawdown_criteria, intraday_drawdown_threshold,
                                                 eod_hwm_threshold)

    def can_admin_set_bucket(self, hotkey: str, bucket: MinerBucket) -> Tuple[bool, str]:
        """Report whether admin_set_bucket would reject this move, without changing anything."""
        return self._server.can_admin_set_bucket_rpc(hotkey, bucket)

    def admin_set_bucket(self, hotkey: str, bucket: MinerBucket, current_time_ms: int) -> Tuple[bool, str]:
        """Move a miner into an arbitrary bucket, running the account switch when required."""
        return self._server.admin_set_bucket_rpc(hotkey, bucket, current_time_ms)

    def promote_subaccount(
        self, hotkey: str, current_time_ms: int, pro_account_size: float | None = None
    ) -> Tuple[bool, str]:
        """Promote a subaccount into its bucket's promotion_target at the entity's request, running
        the account switch the target requires. Returns (success, message)."""
        # fail-fast (retry=False): promotion advances the bucket and triggers a pro-fee / account
        # switch — irreversible and NOT idempotent (a re-execution over-promotes to a further stage).
        # Its only caller is a top-level entity request, so surfacing the failure is safe.
        return self._invoke_rpc("promote_subaccount_rpc",
                                args=(hotkey, current_time_ms, pro_account_size), retry=False)

    def update_drawdown_criteria(self, hotkey: str, criteria: DrawdownCriteria) -> Tuple[bool, str]:
        """Update drawdown_criteria for an existing miner state."""
        return self._server.update_drawdown_criteria_rpc(hotkey, criteria)

    def remove_miners(self, hotkeys: str) -> bool:
        """Remove a miner from active_miners."""
        return self._server.remove_miners_rpc(hotkeys)

    def revert_elimination(self, hotkey: str, resume_segment: bool = True) -> bool:
        """Remove the ELIMINATED bucket entry, clear the elimination record, and persist to disk."""
        return self._server.revert_elimination_rpc(hotkey, resume_segment)

    def set_miner_drawdown_stats(self, hotkey: str, updates: dict, force: bool = False) -> Tuple[bool, str, dict | None]:
        """Overwrite fields on a miner's drawdown stats. Returns (success, message, resulting stats)."""
        return self._server.set_miner_drawdown_stats_rpc(hotkey, updates, force)

    def get_testing_miners(self) -> dict[str, int]:
        """Get all CHALLENGE bucket miners as dict {hotkey: start_time}."""
        return self._server.get_miners_rpc([b for b in MinerBucket
                                            if b == MinerBucket.CHALLENGE or b.is_subaccount_challenge])

    def get_success_miners(self) -> dict[str, int]:
        """Get all MAINCOMP bucket miners as dict {hotkey: start_time}."""
        return self._server.get_miners_rpc([b for b in MinerBucket
                                            if b == MinerBucket.MAINCOMP or b.is_subaccount_funded])

    def get_probation_miners(self) -> dict[str, int]:
        """Get all PROBATION bucket miners as dict {hotkey: start_time}."""
        return self._server.get_miners_rpc(MinerBucket.PROBATION)

    def get_plagiarism_miners(self) -> dict[str, int]:
        """Get all PLAGIARISM bucket miners as dict {hotkey: start_time}."""
        return self._server.get_miners_rpc(MinerBucket.PLAGIARISM)

    # ==================== Daemon Methods ====================

    def request_refresh(self) -> None:
        """Ask the challenge period daemon to refresh now. Returns immediately"""
        self._server.request_refresh_rpc()

    def get_daemon_info(self) -> dict:
        """
        Get daemon information for testing/debugging.

        Returns:
            dict: {
                "daemon_started": bool,
                "daemon_alive": bool,
                "daemon_ident": int (thread ID),
                "server_pid": int (process ID),
                "daemon_is_thread": bool
            }
        """
        return self._server.get_daemon_info_rpc()

    # ==================== Management Methods ====================

    def sync_challenge_period_data(self, active_miners_sync):
        """Sync challenge period data from another validator."""
        self._server.sync_challenge_period_data_rpc(active_miners_sync)

    def clear_test_state(self) -> None:
        """Clear all miner states for test isolation."""
        self._server.clear_test_state_rpc()

    def to_checkpoint_dict(self) -> dict:
        """Get challenge period data as a checkpoint dict for serialization."""
        return self._server.to_checkpoint_dict_rpc()

    def get_drawdown_stats(self, synthetic_hotkey: str) -> dict | None:
        """Get drawdown statistics for a synthetic hotkey for dashboard display."""
        return self._server.get_drawdown_stats_rpc(synthetic_hotkey)

    def get_pro_stats(self, synthetic_hotkey: str) -> dict | None:
        """Get pro promotion criteria for a synthetic hotkey for dashboard display."""
        return self._server.get_pro_stats_rpc(synthetic_hotkey)

    def get_auto_promotion(self, hotkey: str) -> dict | None:
        """Get where an auto-promotion candidate stands for dashboard display; None for any other account."""
        return self._server.get_auto_promotion_rpc(hotkey)

    def get_miner_scores(self) -> tuple:
        """ Get cached miner scores for MinerStatisticsManager. """
        return self._server.get_miner_scores_rpc()

