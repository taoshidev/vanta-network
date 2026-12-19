# developer: Taoshi
# Copyright (c) 2024 Taoshi Inc
"""
MinerAccountClient - RPC client for MinerAccountServer.

Lightweight client that connects to MinerAccountServer via RPC.
Can be created in ANY process. No server ownership.

Usage:
    from vali_objects.miner_account.miner_account_client import MinerAccountClient

    # In RPC mode (normal usage)
    client = MinerAccountClient()
    account_size = client.get_miner_account_size(hotkey)

    # In LOCAL mode (for testing)
    client = MinerAccountClient(connection_mode=RPCConnectionMode.LOCAL)
    client.set_direct_server(server_instance)
"""
from typing import Optional, Dict, List, Any

import template.protocol
from shared_objects.rpc.rpc_client_base import RPCClientBase
from vali_objects.enums.miner_bucket_enum import MinerBucket
from vali_objects.miner_account.miner_account_manager import MinerAccount
from vali_objects.miner_account.standard_miner import StandardMinerAccount
from vali_objects.miner_account.miner_account_server import MinerAccountServer
from vali_objects.vali_config import RPCConnectionMode, ValiConfig, TradePairCategory
from vali_objects.enums.miner_asset_class_enum import MinerAssetClass


class MinerAccountClient(RPCClientBase):
    """
    Lightweight RPC client for MinerAccountServer.

    Can be created in ANY process. No server ownership.
    Port is obtained from ValiConfig.RPC_MINERACCOUNT_PORT.

    In test mode (LOCAL connection_mode), use set_direct_server() to provide
    a direct MinerAccountServer instance instead of RPC connection.
    """

    @property
    def _server(self) -> MinerAccountServer:
        """Typed override of base class _server property."""
        return super()._server

    def __init__(
        self,
        port: Optional[int] = None,
        connect_immediately: bool = False,
        connection_mode: RPCConnectionMode = RPCConnectionMode.RPC,
        running_unit_tests: bool = False,
        local_cache_refresh_period_ms: Optional[int] = None,
    ):
        """
        Initialize MinerAccountClient.

        Args:
            port: Port number of the server (default: ValiConfig.RPC_MINERACCOUNT_PORT)
            connect_immediately: If True, connect in __init__. If False, connect lazily.
            connection_mode: RPC or LOCAL mode
            running_unit_tests: If True, running in test mode
            local_cache_refresh_period_ms: If not None, keep the accounts whose speed bump is on in a local cache
                refreshed at this period (has_speed_bump_local_cache)
        """
        self.running_unit_tests = running_unit_tests

        super().__init__(
            service_name=ValiConfig.RPC_MINERACCOUNT_SERVICE_NAME,
            port=port or ValiConfig.RPC_MINERACCOUNT_PORT,
            max_retries=5,
            retry_delay_s=1.0,
            connection_mode=connection_mode,
            connect_immediately=connect_immediately,
            local_cache_refresh_period_ms=local_cache_refresh_period_ms,
        )

    # ==================== Account Size Methods ====================

    def set_miner_account_size(
        self,
        hotkey: str,
        collateral_balance_theta: float,
        timestamp_ms: Optional[int] = None,
        account_size: float = None,
        bucket: Optional[MinerBucket] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Set the account size for a miner.

        Args:
            hotkey: Miner's hotkey (SS58 address)
            collateral_balance_theta: Collateral balance in theta tokens
            timestamp_ms: Timestamp for the record (defaults to now)
            account_size: Optional USD account size. If not provided, calculated from collateral balance

        Returns:
            CollateralRecord as dict if successful, None otherwise.
            Dict contains: account_size, account_size_theta, update_time_ms, valid_date_timestamp
        """
        if bucket:
            self._server.set_miner_bucket(hotkey, bucket.value)
        return self._server.set_miner_account_size(hotkey, collateral_balance_theta, timestamp_ms, account_size)

    def delete_miner_account_size(self, hotkey: str) -> bool:
        """
        Delete the account size for a miner.

        This allows rollback when subaccount creation fails.

        Args:
            hotkey: Miner's hotkey (SS58 address)

        Returns:
            bool: True if successful, False otherwise
        """
        return self._server.delete_miner_account_size(hotkey)

    def reset_account(self, hotkey: str, miner_bucket: MinerBucket | None = None) -> bool:
        """Reset all position-derived computed state for a miner."""
        return self._server.reset_account(hotkey, miner_bucket)

    def get_miner_account_size(
        self,
        hotkey: str,
        timestamp_ms: Optional[int] = None,
        most_recent: bool = False,
        use_account_floor: bool = False
    ) -> Optional[float]:
        """
        Get the account size for a miner at a given timestamp.

        Args:
            hotkey: Miner's hotkey (SS58 address)
            timestamp_ms: Timestamp to query for (defaults to now)
            most_recent: If True, return most recent record regardless of timestamp
            use_account_floor: If True, return MIN_CAPITAL instead of None when no records exist

        Returns:
            Account size in USD, or None if no applicable records
        """
        return self._server.get_miner_account_size(
            hotkey, timestamp_ms, most_recent, use_account_floor
        )

    def get_all_miner_account_sizes(self, timestamp_ms: Optional[int] = None) -> Dict[str, float]:
        """Return a dict of all miner account sizes at a timestamp_ms."""
        return self._server.get_all_miner_account_sizes(timestamp_ms)

    def accounts_dict(self, most_recent_only: bool = False) -> Dict[str, List[Dict[str, Any]]]:
        """Convert miner account sizes to checkpoint format for backup/sync."""
        return self._server.accounts_dict(most_recent_only)

    def sync_miner_account_sizes_data(self, account_sizes_data: Dict[str, List[Dict[str, Any]]]) -> None:
        """Sync miner account sizes data from external source (backup/sync)."""
        self._server.sync_miner_account_sizes_data(account_sizes_data)

    def re_init_account_sizes(self) -> None:
        """Reload account sizes from disk."""
        self._server.re_init_account_sizes()

    def receive_collateral_record(self, synapse: template.protocol.CollateralRecord) -> template.protocol.CollateralRecord:
        """
        Receive collateral record update synapse (for axon attachment).

        This method is called directly by the validator's axon when a CollateralRecord
        broadcast is received from another validator.

        Args:
            synapse: CollateralRecord synapse from the sending validator

        Returns:
            Updated synapse with successfully_processed and error_message fields
        """
        return self._server.receive_collateral_record_rpc(synapse)

    # ==================== MinerAccount Cache Methods ====================

    def get_or_create(self, hotkey: str) -> MinerAccount:
        """Get existing account or create from CollateralRecord."""
        return self._server.get_or_create(hotkey)

    def get_account(self, hotkey: str) -> Optional[MinerAccount]:
        """Get account if it exists, without creating. Returns None if not found."""
        return self._server.get_account(hotkey)

    def get_accounts(self, hotkeys: list) -> Dict[str, MinerAccount]:
        """
        Get accounts for multiple hotkeys in a single RPC call.

        Args:
            hotkeys: List of miner hotkeys to look up

        Returns:
            Dict of hotkey -> MinerAccount for existing accounts.
            Hotkeys without accounts are omitted from the result.
        """
        return self._server.get_accounts(hotkeys)

    def get_dashboard(self, hotkey: str) -> dict | None:
        return self._server.get_dashboard_rpc(hotkey)

    def get_daily_open_snapshot(self, hotkey: str) -> Optional[dict]:
        """Return the most recent daily open snapshot for a miner, or None if not yet recorded."""
        return self._server.get_daily_open_snapshot(hotkey)

    def take_account_snapshot(
        self,
        hotkey: Optional[str] = None,
        timestamp_ms: Optional[int] = None,
        reset_snapshot: bool = False,
        update_daily_open: bool = False,
    ) -> int:
        """Snapshot account state at the current (or given) UTC day open. Returns count snapshotted."""
        return self._server.take_account_snapshot(
            hotkey=hotkey,
            timestamp_ms=timestamp_ms,
            reset_snapshot=reset_snapshot,
            update_daily_open=update_daily_open,
        )

    def update_unrealized_pnl(self, hotkey_to_unrealized_pnl: Dict[str, float]) -> None:
        """Batch update unrealized PNL for multiple hotkeys."""
        self._server.update_unrealized_pnl(hotkey_to_unrealized_pnl)

    def set_miner_bucket(self, hotkey: str, bucket: Optional[MinerBucket]) -> None:
        """Set the miner bucket on an account. Converts MinerBucket to string for RPC."""
        bucket_value = bucket.value if bucket else None
        self._server.set_miner_bucket(hotkey, bucket_value)

    def set_miner_buckets(self, hotkey_to_bucket: Dict[str, MinerBucket]) -> None:
        """Bulk set miner buckets across multiple accounts."""
        self._server.set_miner_buckets(hotkey_to_bucket)

    def set_registered_after_cutoff(self, cutoff_block: Optional[int], registered_after: Dict[str, Optional[bool]]) -> None:
        """Replace the copy of who registered after the standard miner cutoff block that core pushes after each
        sync. Best effort: no reconnect-and-retry and a 10 s bound, so an absent account server costs the sync little."""
        self._invoke_rpc("set_registered_after_cutoff", args=(cutoff_block, registered_after), retry=False, timeout_s=10.0)

    def get_registered_after_cutoff(self) -> tuple:
        """The pushed copy, as (cutoff block, hotkey -> registered after it)."""
        return self._server.get_registered_after_cutoff()

    def is_registered_after_cutoff(self, hotkey: str) -> Optional[bool]:
        """Whether a real hotkey registered after this network's cutoff block (MinerAccountManager.is_registered_after_cutoff):
        False while the cutoff is unset, None when the pushed copy cannot answer."""
        return self._server.is_registered_after_cutoff(hotkey)

    def open_standard_account(self, hotkey: str, record: StandardMinerAccount) -> StandardMinerAccount:
        """Open a standard miner's account in one step (record, opening tier, SUBACCOUNT_CHALLENGE on the account);
        an account already opened comes back as it is."""
        return self._server.open_standard_account(hotkey, record)

    def set_standard_account(self, hotkey: str, record: StandardMinerAccount) -> None:
        """Attach or replace the record of the account a standard miner opened."""
        self._server.set_standard_account(hotkey, record)

    def close_standard_account(self, hotkey: str, closed_at_ms: int, reason: Optional[str] = None) -> bool:
        """Close a standard miner's account, for the reason given (an EliminationReason value), as the mothership; a peer
        waits for its broadcast. Returns whether the record held is closed."""
        return self._server.close_standard_account(hotkey, closed_at_ms, reason)

    def set_standard_refund(self, hotkey: str, refund_usd: float) -> bool:
        """Record what a closed account that burned its collateral is refunded (the mothership, once). Returns whether
        the record held has its refund decided."""
        return self._server.set_standard_refund(hotkey, refund_usd)

    def set_standard_refund_done(self, hotkey: str, done_ms: int) -> bool:
        """Mark a refund fully paid (the mothership). Returns whether the record held has it marked."""
        return self._server.set_standard_refund_done(hotkey, done_ms)

    def is_mothership(self) -> bool:
        """Whether this validator is the mothership, the one that records standard account closes and refunds."""
        return self._server.is_mothership()

    def reopen_standard_account(self, hotkey: str, reopened_at_ms: int) -> bool:
        """Undo the close of a standard miner's account (the mothership; a peer waits for its broadcast). Returns
        whether the record held is open."""
        return self._server.reopen_standard_account(hotkey, reopened_at_ms)

    def receive_standard_miner_record(
        self, synapse: template.protocol.StandardMinerRecord
    ) -> template.protocol.StandardMinerRecord:
        """Receive a StandardMinerRecord synapse (for axon attachment)."""
        return self._server.receive_standard_miner_record_rpc(synapse)

    def get_standard_account(self, hotkey: str) -> Optional[StandardMinerAccount]:
        """The record of the account a standard miner opened; None for every other hotkey."""
        return self._server.get_standard_account(hotkey)

    def get_standard_accounts(self) -> Dict[str, StandardMinerAccount]:
        """The records of every standard miner, by hotkey."""
        return self._server.get_standard_accounts()

    def lock_account_sizes(self, hotkeys: List[str]) -> dict:
        """From the lock start on, fix each given miner's size at the size in force; returns hotkey -> AccountSizeLock
        for the locks written. Raises on error."""
        return self._server.lock_account_sizes(list(hotkeys))

    def close_locked_account(self, hotkey: str, closed_at_ms: int) -> bool:
        """Mark a locked account closed by its miner's withdrawal; returns whether the lock held is closed."""
        return self._server.close_locked_account(hotkey, closed_at_ms)

    def receive_size_locks(self, synapse: template.protocol.AccountSizeLocks) -> template.protocol.AccountSizeLocks:
        """Receive an AccountSizeLocks synapse (for axon attachment)."""
        return self._server.receive_size_locks_rpc(synapse)

    def set_speed_bump(self, hotkey: str, on: bool, source: str) -> tuple:
        """Turn a miner's or subaccount's speed bump on or off, on the mothership; returns (done, message, record
        held), the record a SpeedBump or None."""
        return self._server.set_speed_bump(hotkey, on, source)

    def set_display_name(self, hotkey: str, display_name: Optional[str]) -> tuple:
        """Set (or, with None, clear) an account's display name, on the mothership; returns (done, message)."""
        return self._server.set_display_name(hotkey, display_name)

    def receive_speed_bumps(self, synapse: template.protocol.SpeedBumps) -> template.protocol.SpeedBumps:
        """Receive a SpeedBumps synapse (for axon attachment)."""
        return self._server.receive_speed_bumps_rpc(synapse)

    def get_speed_bumped_hotkeys(self) -> List[str]:
        """The accounts whose speed bump is on."""
        return self._server.get_speed_bumped_hotkeys()

    def populate_cache(self) -> Dict[str, bool]:
        """The local cache: True for each account whose speed bump is on."""
        return {hotkey: True for hotkey in self.get_speed_bumped_hotkeys()}

    def refresh_local_cache(self) -> None:
        """Refresh the local cache now rather than at the next period."""
        new_cache = self.populate_cache()
        with self._local_cache_lock:
            self._local_cache = new_cache

    def has_speed_bump_local_cache(self, hotkey: str) -> bool:
        """Whether the account's speed bump is on, from the local cache, without an RPC: False until it is filled."""
        return bool(self.get_from_local_cache(hotkey, False))

    def record_markout_fill(self, hotkey: str, trade_pair, fill_ms: int, side: int, ref_mid: float,
                            notional: float) -> None:
        """Hand a trader's fill to the markout score, which the mothership alone keeps: side 1 bought, -1 sold;
        ref_mid the mid of the quote it was priced on; notional in USD."""
        self._server.record_markout_fill(hotkey, trade_pair, fill_ms, side, ref_mid, notional)

    def note_request_ip(self, hotkey: str, ip: str, now_ms: Optional[int] = None) -> None:
        """Hand the IP a request of the account came from to the markout alerts, which the mothership alone sends."""
        self._server.note_request_ip(hotkey, ip, now_ms)

    def get_collateral_account_size(self, hotkey: str, timestamp_ms: Optional[int] = None) -> Optional[float]:
        """The size the collateral alone gives, lock or not; None for a hotkey without an account."""
        return self._server.get_collateral_account_size(hotkey, timestamp_ms)

    def get_all_collateral_account_sizes(self, timestamp_ms: Optional[int] = None) -> dict:
        """Every account's collateral-only size."""
        return self._server.get_all_collateral_account_sizes(timestamp_ms)

    def get_hl_address(self, hotkey: str) -> Optional[str]:
        """Return the HL address for an account, or None if not an HS subaccount."""
        return self._server.get_hl_address(hotkey)

    def set_hl_address(self, hotkey: str, hl_address: Optional[str]) -> None:
        """Set the HL address on an account."""
        self._server.set_hl_address(hotkey, hl_address)

    def set_leverage_tier(self, hotkey: str, leverage_tier: Optional[int]) -> None:
        """Set the standard leverage tier on an account."""
        self._server.set_leverage_tier(hotkey, leverage_tier)

    def get_all_hotkeys(self) -> list:
        """Get all hotkeys with accounts."""
        return self._server.get_all_hotkeys()

    # ==================== Buying Power / balance Methods ====================

    def get_buying_power(self, hotkey: str) -> Optional[float]:
        return self._server.get_buying_power(hotkey)

    def get_balance(self, hotkey: str) -> Optional[float]:
        return self._server.get_balance(hotkey)

    def health_check(self) -> dict:
        return self._server.health_check()

    # ==================== Margin/Cash Processing Methods ====================

    def process_order_buy(self, hotkey: str, order_value_usd: float, borrowed_amount: float, fee_usd: float = 0, trade_pair_category: Optional[TradePairCategory] = None, trade_pair=None, position_type=None) -> None:
        """
        Process buy order cash/margin.

        Args:
            hotkey: Miner's hotkey
            order_value_usd: Order value in USD
            borrowed_amount: Amount borrowed (calculated by caller, equities only)
            fee_usd: Transaction fee in USD
            trade_pair_category: Asset class of the order's trade pair, for capital_used_by_class
                tracking. Optional for backward compat with callers that haven't been updated.
            trade_pair / position_type: The order's pair and direction, for correlated exposure
                tracking. Optional; if either is None correlated exposure is left untouched.

        Raises: SignalException if insufficient funds for margin
        """
        self._server.process_order_buy(hotkey, order_value_usd, borrowed_amount, fee_usd, trade_pair_category, trade_pair, position_type)

    def process_order_sell(self, hotkey: str, entry_value_usd: float, realized_pnl: float, loan_repaid: float, fee_usd: float = 0, trade_pair_category: Optional[TradePairCategory] = None, unrealized_pnl_released: float = 0.0, trade_pair=None, position_type=None) -> None:
        """
        Process sell/close order. Free capital_used, compound realized PNL to balance.

        Args:
            hotkey: Miner's hotkey
            entry_value_usd: Original entry value of the position being closed
            realized_pnl: Realized PNL from this sale
            loan_repaid: Amount of loan repaid (calculated by caller, equities only)
            fee_usd: Transaction fee in USD
            trade_pair_category: Asset class of the position being closed, for capital_used_by_class
                tracking. Optional for backward compat with callers that haven't been updated.
            trade_pair / position_type: The closed position's pair and direction, for correlated
                exposure tracking. Optional; if either is None it is left untouched.
            unrealized_pnl_released: The portion of account.unrealized_pnl attributable to the
                closed quantity (prev position unrealized_pnl minus remaining after close).
        """
        self._server.process_order_sell(hotkey, entry_value_usd, realized_pnl, loan_repaid, fee_usd, trade_pair_category, unrealized_pnl_released, trade_pair, position_type)

    def get_total_borrowed_amount(self, hotkey: str) -> float:
        """Get total borrowed amount for a miner."""
        return self._server.get_total_borrowed_amount(hotkey)

    def rebuild_account_state_from_positions(self, hotkey: str, positions: list) -> None:
        """Sync a miner's account state from their current positions."""
        self._server.rebuild_account_state_from_positions(hotkey, positions)

    def process_fees(self, hotkey_to_fee: Dict[str, float]) -> None:
        """Batch update total_fees_paid for multiple hotkeys. Saves to disk once."""
        self._server.process_fees(hotkey_to_fee)

    def process_dividend_income(self, hotkey_to_credit: Dict[str, float]) -> None:
        """Batch update total_dividend_income for multiple hotkeys. Saves to disk once."""
        self._server.process_dividend_income(hotkey_to_credit)

    # ==================== Asset Selection Methods ====================

    def get_asset_selection(self, hotkey: str) -> Optional[MinerAssetClass]:
        """The asset class a miner selected, or None."""
        return self._server.get_asset_selection(hotkey)

    def get_asset_selections(self) -> Dict[str, MinerAssetClass]:
        """The asset class of every miner that selected one, by hotkey."""
        return self._server.get_asset_selections()

    def process_asset_selection_request(self, asset_selection: str, miner: str, overwrite: bool = False) -> Dict[str, Any]:
        """Select a miner's asset class. A selection is immutable unless overwrite.
        Returns successfully_processed and a success_message or error_message."""
        return self._server.process_asset_selection_request(asset_selection, miner, overwrite=overwrite)

    def delete_asset_selection(self, hotkey: str) -> Dict[str, Any]:
        """Clear a miner's asset class so it can select again, as when a subaccount creation is rolled back."""
        return self._server.delete_asset_selection(hotkey)
