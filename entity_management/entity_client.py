# developer: jbonilla
# Copyright � 2024 Taoshi Inc
"""
EntityClient - Lightweight RPC client for entity miner management.

This client connects to the EntityServer via RPC.
Can be created in ANY process - just needs the server to be running.

Usage:
    from entitiy_management.entity_client import EntityClient
    from entitiy_management.entity_utils import is_synthetic_hotkey, parse_synthetic_hotkey

    # Connect to server (uses ValiConfig.RPC_ENTITY_PORT by default)
    client = EntityClient()

    # Register an entity
    success, message = client.register_entity("my_entity_hotkey")

    # Create a subaccount
    success, subaccount_info, message = client.create_subaccount("my_entity_hotkey")

    # Check if hotkey is synthetic (use entity_utils directly - no RPC overhead)
    if is_synthetic_hotkey(hotkey):
        entity_hotkey, subaccount_id = parse_synthetic_hotkey(hotkey)
"""
from typing import Optional, Tuple, Dict, List

from vali_objects.enums.miner_bucket_enum import MinerBucket
from vali_objects.enums.entity_role_enum import EntityRole

from template.protocol import SubaccountRegistration, EntityEndpointUpdate, EntityRegistration
from shared_objects.rpc.rpc_client_base import RPCClientBase
from vali_objects.vali_config import ValiConfig, RPCConnectionMode


class EntityClient(RPCClientBase):
    """
    Lightweight RPC client for EntityServer.

    Can be created in ANY process. No server ownership.
    Port is obtained from ValiConfig.RPC_ENTITY_PORT.

    In LOCAL mode (connection_mode=RPCConnectionMode.LOCAL), the client won't connect via RPC.
    Instead, use set_direct_server() to provide a direct EntityServer instance.
    """

    def __init__(
        self,
        port: int = None,
        connection_mode: RPCConnectionMode = RPCConnectionMode.RPC,
        running_unit_tests: bool = False,
        connect_immediately: bool = False
    ):
        """
        Initialize entity client.

        Args:
            port: Port number of the entity server (default: ValiConfig.RPC_ENTITY_PORT)
            connection_mode: RPCConnectionMode.LOCAL for tests (use set_direct_server()), RPCConnectionMode.RPC for production
            running_unit_tests: Whether running in test mode
            connect_immediately: Whether to connect immediately (default: False for lazy connection)
        """
        self._direct_server = None
        self.running_unit_tests = running_unit_tests

        # In LOCAL mode, don't connect via RPC - tests will set direct server
        super().__init__(
            service_name=ValiConfig.RPC_ENTITY_SERVICE_NAME,
            port=port or ValiConfig.RPC_ENTITY_PORT,
            max_retries=5,
            retry_delay_s=1.0,
            connect_immediately=connect_immediately,
            connection_mode=connection_mode
        )

    # ==================== Entity Registration Methods ====================

    def register_entity(
        self,
        entity_hotkey: str,
        role: str = EntityRole.ENTITY_MINER.value,
        pem_take: Optional[float] = None
    ) -> Tuple[bool, str]:
        """
        Register a new entity, or add a role to a registered one.

        Args:
            entity_hotkey: The VANTA_ENTITY_HOTKEY
            role: EntityRole value to register
            pem_take: Profit share, required for the permissionless_entity_miner role

        Returns:
            (success: bool, message: str)
        """
        # Chain timeout: slashes the registration fee on-chain, which legitimately exceeds the 60s
        # default. Keeps the auto-retry: the manager checks "already registered" before slashing.
        return self._invoke_rpc("register_entity_rpc", args=(entity_hotkey, role, pem_take),
                                timeout_s=ValiConfig.RPC_CHAIN_CALL_TIMEOUT_S)

    def create_subaccount(
        self,
        entity_hotkey: str,
        account_size: float,
        asset_class: str,
        collateral_exempt: bool = False,
        drawdown_criteria: str = "trailing",
        leverage_tier: Optional[int] = None,
        client_ref: Optional[str] = None,
        intraday_drawdown_threshold: Optional[float] = None,
        bucket: Optional[str] = None,
        pro_account_size: Optional[float] = None,
        eod_hwm_threshold: Optional[float] = None,
    ) -> Tuple[bool, Optional[dict], str]:
        """
        Create a new subaccount for an entity.

        Args:
            entity_hotkey: The VANTA_ENTITY_HOTKEY
            account_size: Account size in USD
            asset_class: Asset class selection
            collateral_exempt: If True, skip collateral slashing and exclude from payouts
            drawdown_criteria: "trailing" or "static"
            leverage_tier: Standard leverage tier 1 to 3; None = tier 0 (max of legacy limits and Base)
            client_ref: Optional idempotency key; the returned dict carries
                "duplicate": True when it matched a prior creation.
            intraday_drawdown_threshold: Optional, one of ValiConfig.SUBACCOUNT_INTRADAY_DRAWDOWN_VALUES; None keeps bucket defaults
            bucket, pro_account_size, eod_hwm_threshold: See EntityManager.create_subaccount_ex

        Returns:
            (success: bool, subaccount_info_dict: Optional[dict], message: str)
        """
        # Forward client_ref only when present so an older EntityServer whose
        # create_subaccount_rpc has no client_ref kwarg still receives a
        # byte-identical call (no unexpected-keyword TypeError).
        kwargs = {"collateral_exempt": collateral_exempt, "drawdown_criteria": drawdown_criteria,
                  "leverage_tier": leverage_tier}
        if client_ref is not None:
            kwargs["client_ref"] = client_ref
        if intraday_drawdown_threshold is not None:
            kwargs["intraday_drawdown_threshold"] = intraday_drawdown_threshold
        for name, value in (("bucket", bucket), ("pro_account_size", pro_account_size),
                            ("eod_hwm_threshold", eod_hwm_threshold)):
            if value is not None:
                kwargs[name] = value
        # fail-fast: reserves collateral + mints a subaccount; a re-execution creates a DUPLICATE
        # subaccount (fresh id) and double-reserves the fee — never auto-retry. client_ref makes a
        # *caller-driven* retry idempotent, but it is optional and callers may omit it, so the
        # transport still refuses to re-fire a lost ACK on its own.
        return self._invoke_rpc(
            "create_subaccount_rpc",
            args=(entity_hotkey, account_size, asset_class),
            kwargs=kwargs,
            retry=False,
        )

    def create_hl_subaccount(
        self,
        entity_hotkey: str,
        account_size: float,
        hl_address: str,
        asset_class: str = "hl_all",
        collateral_exempt: bool = False,
        payout_address: Optional[str] = None,
        client_ref: Optional[str] = None,
        intraday_drawdown_threshold: Optional[float] = None,
        bucket: Optional[str] = None,
        eod_hwm_threshold: Optional[float] = None,
    ) -> Tuple[bool, Optional[dict], str]:
        """
        Create a new subaccount linked to a Hyperliquid address.

        Args:
            entity_hotkey: The VANTA_ENTITY_HOTKEY
            account_size: Account size in USD
            hl_address: Hyperliquid address (0x-prefixed, 40 hex chars)
            asset_class: Asset class selection (default: "hl_all")
            collateral_exempt: If True, skip collateral slashing
            payout_address: Optional EVM address (0x + 40 hex) for USDC payouts
            intraday_drawdown_threshold: Optional, one of ValiConfig.SUBACCOUNT_INTRADAY_DRAWDOWN_VALUES; None keeps bucket defaults
            bucket: Optional, one of ValiConfig.HL_SUBACCOUNT_CREATION_BUCKETS; None means SUBACCOUNT_CHALLENGE
            eod_hwm_threshold: Optional, one of ValiConfig.SUBACCOUNT_EOD_DRAWDOWN_VALUES; SUBACCOUNT_FUNDED only

        Returns:
            (success: bool, subaccount_info_dict: Optional[dict], message: str)
        """
        # Stays on the auto-retrying self._server path: this wrapper already guards against a
        # retried lost ACK (check-before-slash / write-after-slash-completes), so a re-execution
        # safely no-ops. Forward client_ref only when present, so an older EntityServer whose
        # create_hl_subaccount_rpc has no client_ref kwarg still receives a byte-identical call.
        kwargs = dict(asset_class=asset_class, collateral_exempt=collateral_exempt, payout_address=payout_address)
        if client_ref is not None:
            kwargs["client_ref"] = client_ref
        if intraday_drawdown_threshold is not None:
            kwargs["intraday_drawdown_threshold"] = intraday_drawdown_threshold
        if bucket is not None:
            kwargs["bucket"] = bucket
        if eod_hwm_threshold is not None:
            kwargs["eod_hwm_threshold"] = eod_hwm_threshold
        return self._server.create_hl_subaccount_rpc(entity_hotkey, account_size, hl_address, **kwargs)

    def get_all_active_hl_subaccounts(self) -> List[Tuple[str, dict]]:
        """
        Get all active subaccounts with HL addresses.

        Returns:
            List of (hl_address, subaccount_info_dict) tuples
        """
        return self._server.get_all_active_hl_subaccounts_rpc()

    def get_synthetic_hotkey_for_hl_address(self, hl_address: str) -> Optional[str]:
        """
        O(1) lookup of synthetic hotkey for a Hyperliquid address.

        Args:
            hl_address: The Hyperliquid address

        Returns:
            Synthetic hotkey if found, None otherwise
        """
        return self._server.get_synthetic_hotkey_for_hl_address_rpc(hl_address)

    def is_instant_funded(self, synthetic_hotkey: str) -> bool:
        """True if the subaccount was created straight into a funded bucket (Instant Funded)."""
        return self._server.is_instant_funded_rpc(synthetic_hotkey)

    def is_mothership(self) -> bool:
        """Whether this validator is the mothership, the one whose subaccount sizing is broadcast."""
        return self._server.is_mothership_rpc()

    def is_testnet(self) -> bool:
        """Whether this validator runs on testnet."""
        return self._server.is_testnet_rpc()

    def get_subaccount_info_for_synthetic(self, synthetic_hotkey: str) -> Optional[dict]:
        """
        Get SubaccountInfo for a synthetic hotkey.

        Args:
            synthetic_hotkey: The synthetic hotkey

        Returns:
            SubaccountInfo dict if found, None otherwise
        """
        return self._server.get_subaccount_info_for_synthetic_rpc(synthetic_hotkey)

    def apply_bucket_account_size(
        self,
        synthetic_hotkey: str,
        target_bucket: MinerBucket,
        pro_account_size: Optional[float] = None,
        waive_promotion_fee: bool = False,
        payout_scale: Optional[float] = None,
    ) -> Tuple[bool, str]:
        """Point a subaccount at the account size its target bucket trades; waive_promotion_fee grants a
        pro size free of the promotion fee and its collateral check (auto-promotion)."""
        return self._server.apply_bucket_account_size_rpc(synthetic_hotkey, target_bucket, pro_account_size,
                                                          waive_promotion_fee=waive_promotion_fee,
                                                          payout_scale=payout_scale)

    def snapshot_bucket_account_size(self, synthetic_hotkey: str) -> Optional[dict]:
        """The sizing fields apply_bucket_account_size writes, read before it runs."""
        return self._server.snapshot_bucket_account_size_rpc(synthetic_hotkey)

    def restore_bucket_account_size(self, synthetic_hotkey: str, snapshot: dict) -> Tuple[bool, str]:
        """Undo an apply_bucket_account_size whose bucket move then failed."""
        return self._server.restore_bucket_account_size_rpc(synthetic_hotkey, snapshot)

    def get_payout_scale(self, synthetic_hotkey: str) -> float:
        """Multiplier applied to this subaccount's PnL when folded into the entity payout."""
        return self._server.get_payout_scale_rpc(synthetic_hotkey)

    def settle_wound_down_segment(
        self, synthetic_hotkey: str, from_bucket: str, promotion_ms: int
    ) -> bool:
        """Settle this payout week's earnings before an account switch wipes the account."""
        return self._server.settle_wound_down_segment_rpc(synthetic_hotkey, from_bucket, promotion_ms)

    def get_hl_subaccount_limits_data(self, hl_address: str) -> Optional[dict]:
        """
        Get lightweight limits data for an HL subaccount.

        Args:
            hl_address: The Hyperliquid address

        Returns:
            Dict with {account_size, asset_class, challenge_bucket} or None
        """
        return self._server.get_hl_subaccount_limits_data_rpc(hl_address)

    def update_subaccount_leverage_tier(
        self, entity_hotkey: str, synthetic_hotkey: str, leverage_tier: int
    ) -> Tuple[bool, str]:
        """Change a standard subaccount's leverage tier (1 to 3). Returns (success, message)."""
        return self._server.update_subaccount_leverage_tier_rpc(entity_hotkey, synthetic_hotkey, leverage_tier)

    def eliminate_subaccount(
        self,
        entity_hotkey: str,
        subaccount_id: int,
        reason: str = "unknown"
    ) -> Tuple[bool, str]:
        """
        Eliminate a subaccount.

        Args:
            entity_hotkey: The VANTA_ENTITY_HOTKEY
            subaccount_id: The subaccount ID to eliminate
            reason: Elimination reason

        Returns:
            (success: bool, message: str)
        """
        return self._server.eliminate_subaccount_rpc(entity_hotkey, subaccount_id, reason)

    def restore_subaccount(self, synthetic_hotkey: str) -> Tuple[bool, str]:
        """
        Restore an erroneously eliminated subaccount to active status.

        Args:
            synthetic_hotkey: The synthetic hotkey ({entity_hotkey}_{subaccount_id})

        Returns:
            (success: bool, message: str)
        """
        return self._server.restore_subaccount_rpc(synthetic_hotkey)

    def update_subaccount_asset_selection(self, synthetic_hotkey: str, asset_class: str) -> Tuple[bool, str]:
        """
        Update asset class selection for a subaccount in both AssetSelectionManager and EntityManager.

        Args:
            synthetic_hotkey: The synthetic hotkey ({entity_hotkey}_{subaccount_id})
            asset_class: The new asset class string

        Returns:
            (success: bool, message: str)
        """
        return self._server.update_subaccount_asset_selection_rpc(synthetic_hotkey, asset_class)

    def update_subaccount_drawdown_criteria(self, synthetic_hotkey: str, criteria: str) -> Tuple[bool, str]:
        """Update drawdown_criteria for a subaccount in EntityManager."""
        return self._server.update_subaccount_drawdown_criteria_rpc(synthetic_hotkey, criteria)

    def update_subaccount_account_size(self, synthetic_hotkey: str, account_size: float) -> Tuple[bool, str]:
        """Directly set a standard subaccount's live account size. Returns (success, message)."""
        return self._server.update_subaccount_account_size_rpc(synthetic_hotkey, account_size)

    # ==================== Query Methods ====================

    def get_subaccount_status(self, synthetic_hotkey: str) -> Tuple[bool, Optional[str], str]:
        """
        Get the status of a subaccount by synthetic hotkey.

        Args:
            synthetic_hotkey: The synthetic hotkey ({entity_hotkey}_{subaccount_id})

        Returns:
            (found: bool, status: Optional[str], synthetic_hotkey: str)
        """
        return self._server.get_subaccount_status_rpc(synthetic_hotkey)

    def get_entity_whitelist(self) -> Dict[str, dict]:
        """Hotkeys whose registration fee is waived: {hotkey: {"roles": [...], "note": str, "added_at_ms": int}}."""
        return self._server.get_entity_whitelist_rpc()

    def set_entity_whitelist_entry(self, hotkey: str, roles: List[str], note: Optional[str] = None) -> Tuple[bool, str]:
        """Add a hotkey to the entity whitelist, or replace its entry. Mothership only."""
        return self._server.set_entity_whitelist_entry_rpc(hotkey, roles, note)

    def remove_entity_whitelist_entry(self, hotkey: str) -> Tuple[bool, str]:
        """Remove a hotkey from the entity whitelist. Mothership only."""
        return self._server.remove_entity_whitelist_entry_rpc(hotkey)

    def is_permissionless_entity_miner(self, hotkey: str, active_only: bool = False) -> bool:
        """True if `hotkey` is a registered entity with the permissionless_entity_miner role; with active_only, one that
        has neither closed nor been blacklisted."""
        return self._server.is_permissionless_entity_miner_rpc(hotkey, active_only)

    def get_active_pem_takes(self) -> Dict[str, float]:
        """The take of each active permissionless entity miner (neither closed nor blacklisted): {hotkey: pem_take}."""
        return self._server.get_active_pem_takes_rpc()

    def get_pem_blacklist(self) -> Dict[str, dict]:
        """Blacklisted permissionless entity miners: {hotkey: {"blacklisted_at_ms": int}}."""
        return self._server.get_pem_blacklist_rpc()

    def set_pem_blacklisted(self, hotkey: str, blacklisted: bool = True) -> Tuple[bool, str]:
        """Blacklist a permissionless entity miner, or with blacklisted=False lift its blacklist. Mothership only."""
        return self._server.set_pem_blacklisted_rpc(hotkey, blacklisted)

    def close_permissionless_entity_miner(self, hotkey: str) -> Tuple[bool, str]:
        """Close a permissionless entity miner at its own request, for good. Mothership only."""
        return self._server.close_permissionless_entity_miner_rpc(hotkey)

    def get_entity_data(self, entity_hotkey: str) -> Optional[dict]:
        """
        Get full entity data.

        Args:
            entity_hotkey: The VANTA_ENTITY_HOTKEY

        Returns:
            Entity data as dict or None
        """
        return self._server.get_entity_data_rpc(entity_hotkey)

    def get_subaccount_dashboard(self, synthetic_hotkey: str) -> dict | None:
        return self._server.get_subaccount_dashboard_rpc(synthetic_hotkey)

    def get_all_entities(self) -> Dict[str, dict]:
        """
        Get all entities.

        Returns:
            Dict mapping entity_hotkey -> entity_data_dict
        """
        return self._server.get_all_entities_rpc()

    def get_hl_leaderboard_data(self, entity_hotkey: Optional[str] = None) -> dict:
        """
        Get aggregated HL leaderboard data.

        Args:
            entity_hotkey: Optional entity hotkey filter. If None, returns data
                across all entities (backwards compatible).

        Returns:
            Dict with summary, fundedTraders, challengeTraders, timestamp
        """
        return self._server.get_hl_leaderboard_data_rpc(entity_hotkey=entity_hotkey)

    def validate_hotkey_for_orders(self, hotkey: str) -> dict:
        """
        Validate a hotkey for order placement in a single RPC call.

        This consolidates multiple checks into one RPC call:
        - Synthetic hotkey detection (via entity_utils.is_synthetic_hotkey)
        - Subaccount status check
        - Entity data check

        Args:
            hotkey: The hotkey to validate

        Returns:
            dict with:
                - is_valid (bool): Whether hotkey can place orders
                - error_message (str): Error message if not valid, empty if valid
                - hotkey_type (str): 'synthetic', 'entity', or 'regular'
                - status (str|None): Status if synthetic hotkey, None otherwise
        """
        return self._server.validate_hotkey_for_orders_rpc(hotkey)

    def get_subaccount_dashboard_data(self, synthetic_hotkey: str) -> Optional[dict]:
        """
        Get comprehensive dashboard data for a subaccount.

        This method aggregates data from multiple RPC services:
        - Subaccount info (status, timestamps)
        - Challenge period status (bucket, start time)
        - Debt ledger data (DebtLedger instance)
        - Position data (positions, leverage)
        - Statistics (cached miner statistics with metrics, scores, rankings)
        - Elimination status (if eliminated)

        Args:
            synthetic_hotkey: The synthetic hotkey ({entity_hotkey}_{subaccount_id})

        Returns:
            Dict with aggregated dashboard data, or None if subaccount not found
        """
        return self._server.get_subaccount_dashboard_data_rpc(synthetic_hotkey)

    def broadcast_subaccount_dashboard(self, synthetic_hotkey: str) -> None:
        return self._server.broadcast_subaccount_dashboard_rpc(synthetic_hotkey)

    def set_reg_fee_time(self, entity_hotkey: str, subaccount_id: int, time: int | None) -> bool:
        """
        Set reg_fee_slashed_ms to the given timestamp for a subaccount.

        Pass a millisecond timestamp to mark the fee as slashed, or None to clear the
        mark (e.g. to revert an optimistic mark when an on-chain slash fails).

        Args:
            entity_hotkey: The VANTA_ENTITY_HOTKEY
            subaccount_id: The subaccount ID
            time: Millisecond timestamp to record, or None to clear.

        Returns:
            True if updated successfully, False if not found.
        """
        return self._server.set_reg_fee_time_rpc(entity_hotkey, subaccount_id, time)

    def set_pro_fee_pending(self, entity_hotkey: str, subaccount_id: int, theta: float) -> bool:
        """
        Set the unslashed portion of a subaccount's pro promotion fee.

        Pass 0.0 once the fee has been slashed on-chain, or the original amount to restore the
        claim when an on-chain slash fails.

        Args:
            entity_hotkey: The VANTA_ENTITY_HOTKEY
            subaccount_id: The subaccount ID
            theta: Theta still owed for the pro promotion.

        Returns:
            True if updated successfully, False if not found.
        """
        return self._server.set_pro_fee_pending_rpc(entity_hotkey, subaccount_id, theta)

    def calculate_subaccount_payout(
        self,
        subaccount_uuid: str,
        start_time_ms: int,
        end_time_ms: Optional[int]
    ) -> Optional[dict]:
        """
        Calculate payout for a subaccount based on debt ledger checkpoints.

        Args:
            subaccount_uuid: The subaccount UUID
            start_time_ms: Start timestamp (inclusive)
            end_time_ms: End timestamp (inclusive); if None, uses current time

        Returns:
            Dict with {hotkey, total_checkpoints, checkpoints, payout} or None
        """
        return self._server.calculate_subaccount_payout_rpc(
            subaccount_uuid,
            start_time_ms,
            end_time_ms
        )

    # ==================== Validator Broadcast Methods ====================

    def broadcast_subaccount_registration(
        self,
        entity_hotkey: str,
        subaccount_id: int,
        subaccount_uuid: str,
        synthetic_hotkey: str,
        account_size: float,
        asset_class: str,
        status: str = "active",
        hl_address: Optional[str] = None,
        payout_address: Optional[str] = None
    ) -> None:
        """
        Broadcast subaccount registration to other validators.

        Args:
            entity_hotkey: The VANTA_ENTITY_HOTKEY
            subaccount_id: The subaccount ID
            subaccount_uuid: The subaccount UUID
            synthetic_hotkey: The synthetic hotkey
            account_size: Account size in USD
            asset_class: Asset class selection
            status: Subaccount status (active, eliminated, unknown)
            hl_address: Optional Hyperliquid address for HL-linked subaccounts
            payout_address: Optional EVM address for USDC payouts
        """
        return self._server.broadcast_subaccount_registration_rpc(
            entity_hotkey, subaccount_id, subaccount_uuid, synthetic_hotkey,
            account_size, asset_class, status, hl_address=hl_address, payout_address=payout_address
        )

    def receive_subaccount_registration_update(self, subaccount_data: dict, sender_hotkey: str = None) -> bool:
        """
        Process incoming subaccount registration from another validator.

        Args:
            subaccount_data: Dict containing entity_hotkey, subaccount_id, subaccount_uuid, synthetic_hotkey
            sender_hotkey: The hotkey of the validator that sent this broadcast

        Returns:
            bool: True if successful, False otherwise
        """
        # Call the data-level RPC method (not the synapse handler)
        return self._server.receive_subaccount_registration_update_rpc(subaccount_data, sender_hotkey)

    def receive_entity_registration_update(self, entity_data: dict, sender_hotkey: str = None) -> bool:
        """Process an incoming entity registration from the mothership."""
        return self._server.receive_entity_registration_update_rpc(entity_data, sender_hotkey)

    def receive_entity_registration(self, synapse: EntityRegistration) -> EntityRegistration:
        """Receive an EntityRegistration synapse (for axon attachment)."""
        return self._server.receive_entity_registration_rpc(synapse)

    def receive_subaccount_registration(
        self,
        synapse: SubaccountRegistration
    ) -> SubaccountRegistration:
        """
        Receive subaccount registration synapse (for axon attachment).

        This delegates to the server's RPC handler. Used by validator_base.py for axon attachment.

        Args:
            synapse: SubaccountRegistration synapse from another validator

        Returns:
            Updated synapse with success/error status
        """
        return self._server.receive_subaccount_registration_rpc(synapse)

    # ==================== Entity Endpoint URL Methods ====================

    def set_endpoint_url(
        self,
        entity_hotkey: str,
        endpoint_url: str
    ) -> Tuple[bool, str]:
        """
        Set the public endpoint URL for an entity miner.

        Args:
            entity_hotkey: The VANTA_ENTITY_HOTKEY
            endpoint_url: The public-facing endpoint URL

        Returns:
            (success: bool, message: str)
        """
        return self._server.set_endpoint_url_rpc(entity_hotkey, endpoint_url)

    def get_endpoint_url_by_address(
        self,
        hl_address: str = None,
        subaccount: str = None
    ) -> Optional[str]:
        """
        Resolve an HL address or synthetic hotkey to the entity's endpoint URL.

        Args:
            hl_address: Hyperliquid address (0x-prefixed)
            subaccount: Synthetic hotkey (entity_hotkey_N)

        Returns:
            The entity's endpoint URL, or None if not found
        """
        return self._server.get_endpoint_url_by_address_rpc(hl_address=hl_address, subaccount=subaccount)

    def receive_entity_endpoint_update(self, endpoint_data: dict, sender_hotkey: str = None) -> bool:
        """
        Process incoming entity endpoint update from another validator.

        Args:
            endpoint_data: Dict containing entity_hotkey and endpoint_url
            sender_hotkey: The hotkey of the validator that sent this broadcast

        Returns:
            bool: True if successful, False otherwise
        """
        return self._server.receive_entity_endpoint_update_rpc(endpoint_data, sender_hotkey)

    def receive_entity_endpoint_synapse(
        self,
        synapse: EntityEndpointUpdate
    ) -> EntityEndpointUpdate:
        """
        Receive EntityEndpointUpdate synapse (for axon attachment).

        This delegates to the server's RPC handler. Used by validator_base.py for axon attachment.

        Args:
            synapse: EntityEndpointUpdate synapse from another validator

        Returns:
            Updated synapse with success/error status
        """
        return self._server.receive_entity_endpoint_synapse_rpc(synapse)

    # ==================== Health Check Methods ====================

    def health_check(self) -> dict:
        """
        Get health status from server.

        Returns:
            dict: Health status with 'status', 'service', 'timestamp_ms' and service-specific info
        """
        return self._server.health_check_rpc()

    # ==================== Testing/Admin Methods ====================

    def clear_all_entities(self) -> None:
        """Clear all entity data (for testing only)."""
        self._server.clear_all_entities_rpc()

    def to_checkpoint_dict(self) -> dict:
        """Get entity data as a checkpoint dict for serialization."""
        return self._server.to_checkpoint_dict_rpc()

    def sync_entity_data(self, entities_checkpoint_dict: dict) -> dict:
        """
        Sync entity data from checkpoint.

        Args:
            entities_checkpoint_dict: Dict from checkpoint (entity_hotkey -> EntityData dict)

        Returns:
            dict: Sync statistics (entities_added, subaccounts_added, subaccounts_updated)
        """
        return self._server.sync_entity_data_rpc(entities_checkpoint_dict)

    # ==================== Daemon Control Methods ====================

    def start_daemon(self) -> bool:
        """
        Start the daemon thread remotely via RPC.

        Returns:
            bool: True if daemon was started, False if already running
        """
        return self._server.start_daemon_rpc()

    def stop_daemon(self) -> bool:
        """
        Stop the daemon thread remotely via RPC.

        Returns:
            bool: True if daemon was stopped, False if not running
        """
        return self._server.stop_daemon_rpc()

    def is_daemon_running(self) -> bool:
        """
        Check if daemon is running via RPC.

        Returns:
            bool: True if daemon is running, False otherwise
        """
        return self._server.is_daemon_running_rpc()
