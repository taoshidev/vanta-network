# developer: Taoshi
# Copyright (c) 2024 Taoshi Inc
"""
MinerAccountServer - RPC server for miner account management.

This server runs in its own process and exposes miner account management via RPC.
Clients connect using MinerAccountClient.

Usage:
    # Validator spawns the server via ServerOrchestrator
    from shared_objects.rpc.server_orchestrator import ServerOrchestrator
    orchestrator = ServerOrchestrator.get_instance()
    orchestrator.start_all_servers(mode=ServerMode.VALIDATOR, context=context)

    # Other processes connect via MinerAccountClient
    from vali_objects.miner_account.miner_account_client import MinerAccountClient
    client = MinerAccountClient()
"""
from datetime import datetime, timezone, timedelta

from typing import Optional, Dict, List, Any

import template.protocol
from vali_objects.vali_config import TradePairCategory, ValiConfig, RPCConnectionMode
from vali_objects.enums.miner_asset_class_enum import MinerAssetClass
from vali_objects.enums.miner_bucket_enum import MinerBucket
from shared_objects.rpc.rpc_server_base import RPCServerBase
from vali_objects.miner_account.miner_account_manager import MinerAccountManager, MinerAccount
from vali_objects.miner_account.standard_miner import StandardMinerAccount
from shared_objects.log import logger


class MinerAccountServer(RPCServerBase):
    """
    RPC Server for miner account management.

    Inherits from RPCServerBase for RPC server lifecycle management.
    """
    service_name = ValiConfig.RPC_MINERACCOUNT_SERVICE_NAME
    service_port = ValiConfig.RPC_MINERACCOUNT_PORT

    def __init__(
        self,
        config=None,
        running_unit_tests=False,
        is_backtesting=False,
        slack_notifier=None,
        start_server=True,
        connection_mode: RPCConnectionMode = RPCConnectionMode.RPC,
        collateral_balance_getter=None,
        validator_hotkey: str = None
    ):
        """
        Initialize MinerAccountServer.

        Args:
            config: Bittensor config (for ValidatorBroadcastBase)
            running_unit_tests: Whether running in test mode
            is_backtesting: Whether backtesting
            slack_notifier: Slack notifier for health check alerts
            start_server: Whether to start RPC server immediately
            connection_mode: RPC or LOCAL mode
            collateral_balance_getter: Callable to get collateral balance for a hotkey
            validator_hotkey: Optional hotkey ss58 string for the wallet-less path (vanta-state);
                forwarded to the manager's ValidatorBroadcastBase so no wallet is loaded.
        """
        # Create mock config if running tests and config not provided
        if running_unit_tests:
            from shared_objects.rpc.test_mock_factory import TestMockFactory
            config = TestMockFactory.create_mock_config_if_needed(config, netuid=116, network="test")

        # Derive is_testnet from netuid (116/171 = testnet), matching entity_manager.
        # netuid is always present (in-core, and in the wallet-less
        # vanta-state app which forwards --netuid). The old `subtensor.network == "test"` check
        # silently mis-derived is_testnet in vanta-state — run.sh forwards --netuid but not
        # --subtensor.* — which flipped is_mothership to the wrong network's mothership hotkey.
        # netuid-based is consistent across the broadcast managers and equivalent for real configs.
        is_testnet = (config.netuid in (116, 171)) if (config and hasattr(config, 'netuid')) else False

        # Create the manager FIRST, before RPCServerBase.__init__
        self._manager = MinerAccountManager(
            running_unit_tests=running_unit_tests,
            connection_mode=connection_mode,
            config=config,
            is_testnet=is_testnet,
            validator_hotkey=validator_hotkey
        )

        # Store is_mothership status (set by contract manager later)
        self._is_mothership = False
        self._first_snapshot_iteration = True

        daemon_interval_s = 3600   # 1 hour
        hang_timeout_s = daemon_interval_s * 2  # 2 hours

        # Initialize RPCServerBase (may start RPC server immediately if start_server=True)
        # At this point, self._manager exists, so RPC calls won't fail
        RPCServerBase.__init__(
            self,
            service_name=ValiConfig.RPC_MINERACCOUNT_SERVICE_NAME,
            port=ValiConfig.RPC_MINERACCOUNT_PORT,
            connection_mode=connection_mode,
            slack_notifier=slack_notifier,
            start_server=start_server,
            start_daemon=False,  # Daemon started later via orchestrator
            daemon_interval_s=daemon_interval_s,
            hang_timeout_s=hang_timeout_s,
        )

    # ==================== RPCServerBase Abstract Methods ====================

    @staticmethod
    def _seconds_until_next_utc_hour() -> float:
        now = datetime.now(tz=timezone.utc)
        next_hour = (now + timedelta(hours=1)).replace(minute=0, second=0, microsecond=0)
        return (next_hour - now).total_seconds()

    def run_daemon_iteration(self) -> str | None:
        if self._first_snapshot_iteration:
            self._first_snapshot_iteration = False
            self.daemon_interval_s = MinerAccountServer._seconds_until_next_utc_hour()
            logger.info(f"Next MinerAccount daemon in {self.daemon_interval_s:.0f}s")
            return None
        now = datetime.now(tz=timezone.utc)
        update_daily_open = (now.hour == 0)
        count = self._manager.take_account_snapshot(update_daily_open=update_daily_open)
        self.daemon_interval_s = MinerAccountServer._seconds_until_next_utc_hour()
        return f"MinerAccount daemon iteration complete. Snapshots taken: {count}."

    def start_daemon(self):
        super().start_daemon()
        # The mothership scores fills for latency arbitrage (markouts) from here on
        self._manager.start_markouts(slack_notifier=self.slack_notifier)

    def stop_daemon(self):
        self._manager.stop_markouts()
        super().stop_daemon()

    # ==================== Setup Methods ====================

    def set_is_mothership(self, is_mothership: bool):
        """Set whether this validator is the mothership."""
        self._is_mothership = is_mothership

    # ==================== RPC Methods (exposed to client) ====================

    def get_health_check_details(self) -> dict:
        """Add service-specific health check details."""
        return {
            "account_count": len(self._manager.accounts),
        }

    # ==================== Account Size Methods ====================

    def set_miner_account_size(
        self,
        hotkey: str,
        collateral_balance_theta: float,
        timestamp_ms: Optional[int] = None,
        account_size: float = None,
        bucket: Optional[MinerBucket] = None,
    ) -> Optional[dict]:
        """Set the account size for a miner. Returns CollateralRecord as dict if successful."""
        collateral_record = self._manager.set_miner_account_size(hotkey, collateral_balance_theta, timestamp_ms, account_size)
        if collateral_record is None:
            return None
        return vars(collateral_record)

    def delete_miner_account_size(self, hotkey: str) -> bool:
        """Delete the account size for a miner. Returns True if successful."""
        return self._manager.delete_miner_account_size(hotkey)

    def reset_account(self, hotkey: str, miner_bucket: MinerBucket | None = None) -> bool:
        """Reset account fields (PnL, capital used, borrowed amount, interest) for a miner."""
        return self._manager.reset_account(hotkey, miner_bucket)

    def get_miner_account_size(
        self,
        hotkey: str,
        timestamp_ms: Optional[int] = None,
        most_recent: bool = False,
        use_account_floor: bool = False
    ) -> Optional[float]:
        """Get the account size for a miner at a given timestamp."""
        return self._manager.get_miner_account_size(
            hotkey, timestamp_ms, most_recent, use_account_floor=use_account_floor
        )

    def get_all_miner_account_sizes(self, timestamp_ms: Optional[int] = None) -> Dict[str, float]:
        """Return a dict of all miner account sizes at a timestamp_ms."""
        return self._manager.get_all_miner_account_sizes(timestamp_ms=timestamp_ms)

    def accounts_dict(self, most_recent_only: bool = False) -> Dict[str, List[Dict[str, Any]]]:
        """Convert miner account sizes to checkpoint format for backup/sync."""
        return self._manager.accounts_dict(most_recent_only)

    def sync_miner_account_sizes_data(self, account_sizes_data: Dict[str, List[Dict[str, Any]]]) -> None:
        """Sync miner account sizes data from external source (backup/sync)."""
        self._manager.sync_miner_account_sizes_data(account_sizes_data)

    def re_init_account_sizes(self) -> None:
        """Reload account sizes from disk."""
        self._manager.re_init_account_sizes()

    def receive_collateral_record_rpc(self, synapse: template.protocol.CollateralRecord) -> template.protocol.CollateralRecord:
        """
        Receive collateral record update synapse (for axon attachment).

        This method is called when a CollateralRecord broadcast is received from another validator.

        Args:
            synapse: CollateralRecord synapse from the sending validator

        Returns:
            Updated synapse with successfully_processed and error_message fields
        """
        try:
            sender_hotkey = synapse.dendrite.hotkey
            logger.info(f"Received collateral record update from validator hotkey [{sender_hotkey}].")

            # Extract collateral record data from synapse
            collateral_record_data = synapse.collateral_record

            # Process the update through the manager
            success = self._manager.receive_collateral_record_update(collateral_record_data, sender_hotkey)

            if success:
                synapse.successfully_processed = True
                synapse.error_message = ""
                logger.info(f"Successfully processed CollateralRecord synapse from {sender_hotkey}")
            else:
                synapse.successfully_processed = False
                synapse.error_message = "Failed to process collateral record update"
                logger.warning(f"Failed to process CollateralRecord synapse from {sender_hotkey}")

        except Exception as e:
            synapse.successfully_processed = False
            synapse.error_message = f"Error processing collateral record: {str(e)}"
            logger.error(f"Exception in receive_collateral_record: {e}")

        return synapse

    # ==================== MinerAccount Cache Methods ====================

    def get_or_create(self, hotkey: str) -> MinerAccount:
        """Get existing account or create from CollateralRecord."""
        return self._manager.get_or_create(hotkey)

    def get_account(self, hotkey: str) -> Optional[MinerAccount]:
        """Get account if it exists, without creating. Returns None if not found."""
        return self._manager.get_account(hotkey)

    def get_accounts(self, hotkeys: list) -> Dict[str, MinerAccount]:
        """Get accounts for multiple hotkeys. Returns dict of hotkey -> MinerAccount."""
        return self._manager.get_accounts(hotkeys)

    def get_daily_open_snapshot(self, hotkey: str) -> Optional[dict]:
        """Return the most recent daily open snapshot for a miner, or None if not yet recorded."""
        account = self._manager.get_account(hotkey)
        if account is None or account.daily_open_snapshot is None:
            return None
        return account.daily_open_snapshot.to_dict()

    def take_account_snapshot(
        self,
        hotkey: Optional[str] = None,
        timestamp_ms: Optional[int] = None,
        reset_snapshot: bool = False,
        update_daily_open: bool = False,
    ) -> int:
        """Snapshot account state at the current (or given) UTC day open. Returns count snapshotted."""
        return self._manager.take_account_snapshot(
            hotkey=hotkey,
            timestamp_ms=timestamp_ms,
            reset_snapshot=reset_snapshot,
            update_daily_open=update_daily_open,
        )

    def get_dashboard_rpc(self, hotkey: str) -> dict | None:
        return self._manager.get_dashboard(hotkey)

    def update_unrealized_pnl(self, hotkey_to_unrealized_pnl: dict) -> None:
        """Batch update unrealized PNL for multiple hotkeys."""
        self._manager.update_unrealized_pnl(hotkey_to_unrealized_pnl)

    def set_miner_bucket(self, hotkey: str, bucket_value: Optional[str]) -> None:
        """Set the miner bucket on an account. Converts string to MinerBucket enum."""
        bucket = MinerBucket(bucket_value) if bucket_value else None
        self._manager.set_miner_bucket(hotkey, bucket)

    def set_miner_buckets(self, hotkey_to_bucket: Dict[str, MinerBucket]) -> None:
        """Bulk set miner buckets across multiple accounts."""
        self._manager.set_miner_buckets(hotkey_to_bucket)

    def set_registered_after_cutoff(self, cutoff_block: Optional[int], registered_after: Dict[str, Optional[bool]]) -> None:
        """Replace the copy of who registered after the standard miner cutoff block that core pushes after each sync."""
        self._manager.set_registered_after_cutoff(cutoff_block, registered_after)

    def get_registered_after_cutoff(self) -> tuple:
        """The pushed copy, as (cutoff block, hotkey -> registered after it)."""
        return self._manager.get_registered_after_cutoff()

    def is_registered_after_cutoff(self, hotkey: str) -> Optional[bool]:
        """Whether a real hotkey registered after the cutoff block (see MinerAccountManager.is_registered_after_cutoff)."""
        return self._manager.is_registered_after_cutoff(hotkey)

    def open_standard_account(self, hotkey: str, record: StandardMinerAccount) -> StandardMinerAccount:
        """Open a standard miner's account in one step; an account already opened comes back as it is."""
        return self._manager.open_standard_account(hotkey, record)

    def set_standard_account(self, hotkey: str, record: StandardMinerAccount) -> None:
        """Attach or replace the record of the account a standard miner opened."""
        self._manager.set_standard_account(hotkey, record)

    def close_standard_account(self, hotkey: str, closed_at_ms: int, reason: Optional[str] = None) -> bool:
        """Close a standard miner's account; returns whether the record held is closed."""
        return self._manager.close_standard_account(hotkey, closed_at_ms, reason)

    def set_standard_refund(self, hotkey: str, refund_usd: float) -> bool:
        """Record what a closed account that burned its collateral is refunded; returns whether it is decided."""
        return self._manager.set_standard_refund(hotkey, refund_usd)

    def set_standard_refund_done(self, hotkey: str, done_ms: int) -> bool:
        """Mark a refund fully paid; returns whether the record held has it marked."""
        return self._manager.set_standard_refund_done(hotkey, done_ms)

    def is_mothership(self) -> bool:
        """Whether this validator is the mothership, the one that records standard account closes and refunds."""
        return bool(self._manager.is_mothership)

    def reopen_standard_account(self, hotkey: str, reopened_at_ms: int) -> bool:
        """Undo the close of a standard miner's account; returns whether the record held is open."""
        return self._manager.reopen_standard_account(hotkey, reopened_at_ms)

    def receive_standard_miner_record_rpc(
        self, synapse: template.protocol.StandardMinerRecord
    ) -> template.protocol.StandardMinerRecord:
        """Receive a StandardMinerRecord synapse (RPC method for the axon handler)."""
        try:
            sender_hotkey = synapse.dendrite.hotkey
            logger.info(f"Received standard miner record from validator hotkey [{sender_hotkey}]")
            success = self._manager.receive_standard_miner_record_update(synapse.record, sender_hotkey)
            synapse.successfully_processed = success
            synapse.error_message = "" if success else "Failed to process the standard miner record"
        except Exception as e:
            synapse.successfully_processed = False
            synapse.error_message = f"Error processing the standard miner record: {e}"
            logger.error(f"Exception in receive_standard_miner_record: {e}")
        return synapse

    def get_standard_account(self, hotkey: str) -> Optional[StandardMinerAccount]:
        """The record of the account a standard miner opened; None for every other hotkey."""
        return self._manager.get_standard_account(hotkey)

    def get_standard_accounts(self) -> Dict[str, StandardMinerAccount]:
        """The records of every standard miner, by hotkey."""
        return self._manager.get_standard_accounts()

    def lock_account_sizes(self, hotkeys: List[str]) -> dict:
        """Fix each given miner's size at the size in force, from the lock start on; returns the locks written."""
        return self._manager.lock_account_sizes(hotkeys)

    def close_locked_account(self, hotkey: str, closed_at_ms: int) -> bool:
        """Mark a locked account closed by its miner's withdrawal."""
        return self._manager.close_locked_account(hotkey, closed_at_ms)

    def receive_size_locks_rpc(self, synapse: template.protocol.AccountSizeLocks) -> template.protocol.AccountSizeLocks:
        """Receive an AccountSizeLocks synapse (RPC method for the axon handler)."""
        try:
            sender_hotkey = synapse.dendrite.hotkey
            logger.info(f"Received account size locks from validator hotkey [{sender_hotkey}]")
            success = self._manager.receive_size_locks_update(synapse.size_locks, sender_hotkey)
            synapse.successfully_processed = success
            synapse.error_message = "" if success else "Failed to process the account size locks"
        except Exception as e:
            synapse.successfully_processed = False
            synapse.error_message = f"Error processing the account size locks: {e}"
            logger.error(f"Exception in receive_size_locks: {e}")
        return synapse

    def set_speed_bump(self, hotkey: str, on: bool, source: str) -> tuple:
        """Turn a miner's or subaccount's speed bump on or off, on the mothership; returns (done, message, record)."""
        return self._manager.set_speed_bump(hotkey, on, source)

    def set_display_name(self, hotkey: str, display_name) -> tuple:
        """Set or clear an account's display name, on the mothership; returns (done, message)."""
        return self._manager.set_display_name(hotkey, display_name)

    def get_speed_bumped_hotkeys(self) -> list:
        """The accounts whose speed bump is on."""
        return self._manager.get_speed_bumped_hotkeys()

    def receive_speed_bumps_rpc(self, synapse: template.protocol.SpeedBumps) -> template.protocol.SpeedBumps:
        """Receive a SpeedBumps synapse (RPC method for the axon handler)."""
        try:
            sender_hotkey = synapse.dendrite.hotkey
            logger.info(f"Received speed bumps from validator hotkey [{sender_hotkey}]")
            success = self._manager.receive_speed_bumps_update(synapse.speed_bumps, sender_hotkey)
            synapse.successfully_processed = success
            synapse.error_message = "" if success else "Failed to process the speed bumps"
        except Exception as e:
            synapse.successfully_processed = False
            synapse.error_message = f"Error processing the speed bumps: {e}"
            logger.error(f"Exception in receive_speed_bumps: {e}")
        return synapse

    def record_markout_fill(self, hotkey: str, trade_pair, fill_ms: int, side: int, ref_mid: float,
                            notional: float) -> None:
        """Take a trader's fill for the markout score, which the mothership alone keeps."""
        self._manager.record_markout_fill(hotkey, trade_pair, fill_ms, side, ref_mid, notional)

    def note_request_ip(self, hotkey: str, ip: str, now_ms: Optional[int] = None) -> None:
        """Note the IP a request of the account came from, for the markout alerts the mothership alone sends."""
        self._manager.note_request_ip(hotkey, ip, now_ms)

    def get_collateral_account_size(self, hotkey: str, timestamp_ms: Optional[int] = None) -> Optional[float]:
        """The size the collateral alone gives, lock or not; None for a hotkey without an account."""
        return self._manager.get_collateral_account_size(hotkey, timestamp_ms)

    def get_all_collateral_account_sizes(self, timestamp_ms: Optional[int] = None) -> dict:
        """Every account's collateral-only size."""
        return self._manager.get_all_collateral_account_sizes(timestamp_ms)

    def get_hl_address(self, hotkey: str) -> Optional[str]:
        """Return the HL address for an account, or None if not an HS subaccount."""
        return self._manager.get_hl_address(hotkey)

    def set_hl_address(self, hotkey: str, hl_address: Optional[str]) -> None:
        """Set the HL address on an account."""
        self._manager.set_hl_address(hotkey, hl_address)

    def set_leverage_tier(self, hotkey: str, leverage_tier: Optional[int]) -> None:
        """Set the standard leverage tier on an account."""
        self._manager.set_leverage_tier(hotkey, leverage_tier)

    def get_all_hotkeys(self) -> list:
        """Get all hotkeys with accounts."""
        return self._manager.get_all_hotkeys()

    def get_buying_power(self, hotkey: str) -> Optional[float]:
        """Get buying power for a miner."""
        account = self._manager.get_account(hotkey)
        if account is None:
            return None
        return account.buying_power

    def get_balance(self, hotkey: str) -> Optional[float]:
        """Get balance for a miner."""
        account = self._manager.get_account(hotkey)
        if account is None:
            return None
        return account.balance

    def health_check(self) -> dict:
        """Health check for monitoring."""
        return self._manager.health_check()

    # ==================== Margin/Cash Processing Methods ====================

    def process_order_buy(self, hotkey: str, order_value_usd: float, borrowed_amount: float, fee_usd: float, trade_pair_category: Optional[TradePairCategory] = None, trade_pair=None, position_type=None) -> None:
        """Process buy order cash/margin."""
        self._manager.process_order_buy(hotkey, order_value_usd, borrowed_amount, fee_usd, trade_pair_category, trade_pair, position_type)

    def process_order_sell(self, hotkey: str, entry_value_usd: float, realized_pnl: float, loan_repaid: float, fee_usd: float, trade_pair_category: Optional[TradePairCategory] = None, unrealized_pnl_released: float = 0.0, trade_pair=None, position_type=None) -> None:
        """Process sell/close order."""
        self._manager.process_order_sell(hotkey, entry_value_usd, realized_pnl, loan_repaid, fee_usd, trade_pair_category, unrealized_pnl_released, trade_pair, position_type)

    def get_total_borrowed_amount(self, hotkey: str) -> float:
        """Get total borrowed amount for a miner."""
        return self._manager.get_total_borrowed_amount(hotkey)

    def rebuild_account_state_from_positions(self, hotkey: str, positions: list) -> None:
        """Rebuild a miner's account state from a list of Position dicts."""
        from vali_objects.vali_dataclasses.position import Position
        position_objects = [Position(**p) if isinstance(p, dict) else p for p in positions]
        self._manager.rebuild_account_state_from_positions(hotkey, position_objects)

    def process_fees(self, hotkey_to_fee: dict) -> None:
        """Batch update total_fees_paid for multiple hotkeys. Saves to disk once."""
        self._manager.process_fees(hotkey_to_fee)

    def process_dividend_income(self, hotkey_to_credit: dict) -> None:
        """Batch update total_dividend_income for multiple hotkeys. Saves to disk once."""
        self._manager.process_dividend_income(hotkey_to_credit)

    # ==================== Asset Selection Methods ====================

    def get_asset_selection(self, hotkey: str) -> Optional[MinerAssetClass]:
        """The asset class a miner selected, or None."""
        return self._manager.get_asset_selection(hotkey)

    def get_asset_selections(self) -> Dict[str, MinerAssetClass]:
        """The asset class of every miner that selected one, by hotkey."""
        return self._manager.get_asset_selections()

    def process_asset_selection_request(self, asset_selection: str, miner: str, overwrite: bool = False) -> Dict[str, Any]:
        """Select a miner's asset class."""
        return self._manager.process_asset_selection_request(asset_selection, miner, overwrite=overwrite)

    def delete_asset_selection(self, hotkey: str) -> Dict[str, Any]:
        """Clear a miner's asset class so it can select again."""
        return self._manager.delete_asset_selection(hotkey)
