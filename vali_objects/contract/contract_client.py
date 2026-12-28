from typing import Optional, Dict, Any

import template.protocol
from shared_objects.rpc.rpc_client_base import RPCClientBase
from vali_objects.contract.contract_server import ContractServer
from vali_objects.vali_config import RPCConnectionMode, ValiConfig


class ContractClient(RPCClientBase):
    """
    Lightweight RPC client for ContractServer.

    Can be created in ANY process. No server ownership.
    Port is obtained from ValiConfig.RPC_CONTRACTMANAGER_PORT.

    In test mode (running_unit_tests=True), the client won't connect via RPC.
    Instead, use set_direct_server() to provide a direct ContractServer instance.
    """

    # Every ContractServer method waits on the chain; see ValiConfig.RPC_CHAIN_CALL_TIMEOUT_S.
    RPC_CALL_TIMEOUT_S = ValiConfig.RPC_CHAIN_CALL_TIMEOUT_S

    def __init__(self, port: int = None, running_unit_tests: bool = False,
                 connect_immediately: bool = False, connection_mode: RPCConnectionMode = RPCConnectionMode.RPC):
        """
        Initialize contract client.

        Args:
            port: Port number of the contract server (default: ValiConfig.RPC_CONTRACTMANAGER_PORT)
            running_unit_tests: If True, don't connect via RPC (use set_direct_server() instead)
            connect_immediately: If True, connect in __init__. If False, call connect() later.
        """
        self.running_unit_tests = running_unit_tests
        self._direct_server = None

        super().__init__(
            service_name=ValiConfig.RPC_CONTRACTMANAGER_SERVICE_NAME,
            port=port or ValiConfig.RPC_CONTRACTMANAGER_PORT,
            max_retries=5,
            retry_delay_s=1.0,
            connection_mode=connection_mode,
            connect_immediately=connect_immediately
        )

    # ==================== Slashing Methods ====================

    # fail-fast (retry=False): these mutate irreversible on-chain state (slash/burn/withdraw/deposit,
    # vault-signed with a fresh nonce = NOT idempotent). _invoke_rpc's self-heal RE-EXECUTES a call on
    # a transient error, so auto-retrying a lost ACK here would double-slash/double-withdraw real
    # funds. retry=False surfaces the failure to the caller instead of silently re-applying it.
    # Chain timeout: the slash and burn legitimately exceed the 60s default, and a timeout is taken as slashed.
    def slash_miner_collateral_proportion(self, miner_hotkey: str, slash_proportion: float=None) -> bool:
        """Slash miner's collateral by a proportion."""
        return self._invoke_rpc("slash_miner_collateral_proportion_rpc",
                                args=(miner_hotkey, slash_proportion), retry=False,
                                timeout_s=ValiConfig.RPC_CHAIN_CALL_TIMEOUT_S)

    def slash_miner_collateral(self, miner_hotkey: str, slash_amount: float = None, in_full: bool = False,
                               op_id: Optional[str] = None) -> bool:
        """Slash miner's collateral by a raw theta amount; in_full takes all of it or nothing. op_id, when given,
        lets get_slash_outcome tell whether it landed if this call raises."""
        return self._invoke_rpc("slash_miner_collateral_rpc",
                                args=(miner_hotkey, slash_amount, in_full, op_id), retry=False,
                                timeout_s=ValiConfig.RPC_CHAIN_CALL_TIMEOUT_S)

    def get_slash_outcome(self, op_id: str) -> str:
        """Whether the slash sent with op_id landed: landed, not_landed, in_progress or unknown."""
        return self._server.get_slash_outcome_rpc(op_id)

    # ==================== Collateral Balance Methods ====================

    def get_miner_collateral_balance(self, miner_address: str, max_retries: int = 4) -> Optional[float]:
        """Get a miner's current collateral balance in theta tokens."""
        return self._server.get_miner_collateral_balance_rpc(miner_address, max_retries)

    def get_total_collateral(self) -> int:
        """Get total collateral in the contract in theta."""
        return self._server.get_total_collateral_rpc()

    def get_slashed_collateral(self) -> int:
        """Get total slashed collateral in theta."""
        return self._server.get_slashed_collateral_rpc()

    # ==================== Deposit/Withdrawal Methods ====================

    def process_deposit_request(self, extrinsic_hex: str) -> Dict[str, Any]:
        """Process a collateral deposit request."""
        return self._server.process_deposit_request_rpc(extrinsic_hex)

    def process_withdrawal_request(
        self,
        amount: float,
        miner_coldkey: str,
        miner_hotkey: str,
        close_account: bool = False
    ) -> Dict[str, Any]:
        """Process a collateral withdrawal request; close_account consents to one that closes the account."""
        # fail-fast: irreversible on-chain slash + withdraw (see slashing note) — never auto-retry.
        return self._invoke_rpc("process_withdrawal_request_rpc",
                                args=(amount, miner_coldkey, miner_hotkey, close_account), retry=False)

    def query_withdrawal_request(self, amount: float, miner_hotkey: str) -> Dict[str, Any]:
        """Query withdrawal request (preview only - no execution)."""
        return self._server.query_withdrawal_request_rpc(amount, miner_hotkey)

    def force_deposit(self, amount: float, miner_hotkey: str) -> None:
        """Update contract deposit without a stake transfer."""
        # fail-fast: irreversible on-chain deposit (see slashing note) — never auto-retry.
        return self._invoke_rpc("force_deposit_rpc", args=(amount, miner_hotkey), retry=False)

    def refresh_miner_account_size(self, hotkey: str) -> bool:
        """Refresh a miner's cached account size from their current on-chain collateral balance."""
        return self._server.refresh_miner_account_size_rpc(hotkey)

    def open_standard_miner_account(self, hotkey: str, leverage_tier: int, drawdown_tier: Optional[str] = None,
                                    confirmed_collateral_pct: Optional[float] = None,
                                    account_size: Optional[int] = None, coldkey: Optional[str] = None,
                                    burn_consent: bool = False, netuid: Optional[int] = None,
                                    referral_hotkey: Optional[str] = None,
                                    burn_tx_hashes: Optional[list] = None, burn_extrinsics: Optional[list] = None,
                                    burn_blocks: Optional[dict] = None) -> tuple:
        """Open a standard miner's account: (opened, message for the miner, record dict). burn_consent: the miner signed
        that the opening burns its collateral; netuid: the subnet the request was signed for; referral_hotkey: the
        permissionless entity miner the miner signed as its referral; burn_tx_hashes / burn_extrinsics (with
        burn_blocks, the blocks they landed in): the EVM transactions and substrate extrinsics in which the miner burned
        the theta itself, instead of depositing it. Not retried: a transport error goes back to the miner, who sends a
        fresh request."""
        # The opening can wait up to a minute and a half for its burn: the default call timeout would answer the
        # miner "no answer" while it is still running
        return self._invoke_rpc("open_standard_miner_account_rpc",
                                args=(hotkey, leverage_tier, drawdown_tier, confirmed_collateral_pct, account_size,
                                      coldkey, burn_consent, netuid, referral_hotkey, burn_tx_hashes,
                                      burn_extrinsics, burn_blocks),
                                retry=False, timeout_s=ValiConfig.STANDARD_MINER_OPENING_RPC_TIMEOUT_S)

    def quote_standard_miner_opening(self, hotkey: str, leverage_tier: int, for_burn: bool = False,
                                     coldkey: Optional[str] = None) -> Dict[str, Any]:
        """What opening a standard miner's account would give now, by drawdown tier. Read only."""
        return self._server.quote_standard_miner_opening_rpc(hotkey, leverage_tier, for_burn, coldkey)

    def standard_miner_account_status(self, hotkey: str) -> Dict[str, Any]:
        """Where a hotkey's standard account stands (mothership): status (StandardAccountStatus) and its fields."""
        return self._invoke_rpc("standard_miner_account_status_rpc", args=(hotkey,))

    def has_pending_burn(self, hotkey: str) -> bool:
        """Whether an account opening's burn for this hotkey is not settled yet (mothership)."""
        return self._invoke_rpc("has_pending_burn_rpc", args=(hotkey,))

    def close_standard_miner_account(self, hotkey: str, netuid: Optional[int] = None) -> tuple:
        """Close an account that burned its collateral (netuid: the subnet the request was signed for): (closed, message
        for the miner, record dict). Not retried: a transport error goes back to the miner, who sends a fresh request."""
        return self._invoke_rpc("close_standard_miner_account_rpc", args=(hotkey, netuid), retry=False)

    def receive_standard_miner_opening(
        self, synapse: template.protocol.StandardMinerOpening
    ) -> template.protocol.StandardMinerOpening:
        """Receive a StandardMinerOpening synapse (for axon attachment). Applying a record never waits on the chain,
        so the ordinary call timeout bounds the axon thread, not the chain-call one above."""
        return self._invoke_rpc("receive_standard_miner_opening_rpc", args=(synapse,),
                                timeout_s=RPCClientBase.RPC_CALL_TIMEOUT_S)

    # ==================== Verification Methods ====================

    def verify_coldkey_owns_hotkey(self, coldkey_ss58: str, hotkey_ss58: str) -> bool:
        """Verify that a coldkey owns a specific hotkey using subtensor."""
        return self._server.verify_coldkey_owns_hotkey_rpc(coldkey_ss58, hotkey_ss58)

    # ==================== Test Data Injection Methods ====================

    def set_test_tiers_start_ms(self, start_ms: Optional[int], use_config: bool = False) -> None:
        """Override the drawdown tiers' start: None = never, use_config = the configured one again (TEST ONLY)."""
        return self._server.set_test_tiers_start_ms_rpc(start_ms, use_config)

    def set_test_burn_start_ms(self, start_ms: Optional[int], use_config: bool = False) -> None:
        """Override the opening burn's start: None = never, use_config = the configured one again (TEST ONLY)."""
        return self._server.set_test_burn_start_ms_rpc(start_ms, use_config)

    def set_test_collateral_balance(self, miner_hotkey: str, balance_rao: int) -> None:
        """Inject test collateral balance (TEST ONLY - requires running_unit_tests=True)."""
        return self._server.set_test_collateral_balance_rpc(miner_hotkey, balance_rao)

    def queue_test_collateral_balance(self, miner_hotkey: str, balance_rao: int) -> None:
        """Queue test collateral balance (TEST ONLY - requires running_unit_tests=True)."""
        return self._server.queue_test_collateral_balance_rpc(miner_hotkey, balance_rao)

    def clear_test_collateral_balances(self) -> None:
        """Clear all test collateral balances (TEST ONLY)."""
        return self._server.clear_test_collateral_balances_rpc()

    # ==================== Static Methods ====================

    @staticmethod
    def min_collateral_penalty(collateral: float) -> float:
        """Penalize miners who do not reach the min collateral."""
        return ContractServer.min_collateral_penalty(collateral)
