# developer: jbonilla
# Copyright � 2024 Taoshi Inc
"""
EntityServer - RPC server for entity miner management.

This server runs in its own process and exposes entity management via RPC.
Clients connect using EntityClient.

Follows the same pattern as ChallengePeriodServer.
"""
from typing import Optional, Tuple, Dict, List

from vali_objects.enums.miner_bucket_enum import MinerBucket
from vali_objects.enums.entity_role_enum import EntityRole

import template.protocol
from entity_management.entity_manager import EntityManager
from vali_objects.vali_config import ValiConfig, RPCConnectionMode
from shared_objects.rpc.rpc_server_base import RPCServerBase
from shared_objects.log import logger


class EntityServer(RPCServerBase):
    """
    RPC server for entity miner management.

    Wraps EntityManager and exposes its methods via RPC.
    All public methods ending in _rpc are exposed via RPC to EntityClient.

    This follows the same pattern as ChallengePeriodServer and EliminationServer.
    """
    service_name = ValiConfig.RPC_ENTITY_SERVICE_NAME
    service_port = ValiConfig.RPC_ENTITY_PORT

    def __init__(
        self,
        *,
        config=None,
        is_backtesting=False,
        slack_notifier=None,
        start_server=True,
        start_daemon=False,
        running_unit_tests: bool = False,
        connection_mode: RPCConnectionMode = RPCConnectionMode.RPC
    ):
        """
        Initialize EntityServer IN-PROCESS (never spawns).

        Args:
            config: Validator config (for netuid, wallet) - required for EntityManager
            is_backtesting: Whether running in backtesting mode
            slack_notifier: Slack notifier for alerts
            start_server: Whether to start RPC server immediately
            start_daemon: Whether to start daemon immediately
            running_unit_tests: Whether running in test mode
            connection_mode: RPCConnectionMode.LOCAL for tests, RPCConnectionMode.RPC for production
        """
        self.running_unit_tests = running_unit_tests

        # Create mock config if running tests and config not provided
        if running_unit_tests:
            from shared_objects.rpc.test_mock_factory import TestMockFactory
            config = TestMockFactory.create_mock_config_if_needed(config, netuid=116, network="test")

        # Create the actual EntityManager FIRST, before RPCServerBase.__init__
        # This ensures _manager exists before RPC server starts accepting calls (if start_server=True)
        # CRITICAL: Prevents race condition where RPC calls fail with AttributeError during initialization
        self._manager = EntityManager(
            is_backtesting=is_backtesting,
            running_unit_tests=running_unit_tests,
            connection_mode=connection_mode,
            config=config
        )

        logger.info("[ENTITY_SERVER] EntityManager initialized")

        # Initialize RPCServerBase (may start RPC server immediately if start_server=True)
        # At this point, self._manager exists, so RPC calls won't fail
        # daemon_interval_s: 5 minutes (challenge period + elimination assessment)
        # hang_timeout_s: Dynamically set to 2x interval to prevent false alarms during normal sleep
        daemon_interval_s = ValiConfig.ENTITY_ELIMINATION_CHECK_INTERVAL  # 300s (5 minutes)
        hang_timeout_s = daemon_interval_s * 2.0  # 600s (10 minutes, 2x interval)

        RPCServerBase.__init__(
            self,
            service_name=ValiConfig.RPC_ENTITY_SERVICE_NAME,
            port=ValiConfig.RPC_ENTITY_PORT,
            slack_notifier=slack_notifier,
            start_server=start_server,
            start_daemon=False,  # We'll start daemon after full initialization
            daemon_interval_s=daemon_interval_s,
            hang_timeout_s=hang_timeout_s,
            connection_mode=connection_mode
        )

        # Start daemon if requested (deferred until all initialization complete)
        if start_daemon:
            self.start_daemon()

    # ==================== RPCServerBase Abstract Methods ====================

    def run_daemon_iteration(self) -> None:
        """
        Single iteration of daemon work. Called by RPCServerBase daemon loop.

        Runs every 5 minutes to:
        - Check elimination registry and sync subaccount status
        - Mark eliminated subaccounts in EntityManager state
        """
        # Run elimination assessment - sync with central elimination registry
        elim_count = self._manager.assess_eliminations()

        logger.info(
            f"[ENTITY_SERVER] Daemon iteration complete: "
            f"{elim_count} eliminations synced"
        )

    # ==================== RPC Methods (exposed to client) ====================

    def get_health_check_details(self) -> dict:
        """Add service-specific health check details."""
        all_entities = self._manager.get_all_entities()
        total_subaccounts = sum(len(entity.subaccounts) for entity in all_entities.values())
        active_subaccounts = sum(len(entity.get_active_subaccounts()) for entity in all_entities.values())
        hl_subaccounts = len(self._manager.get_all_active_hl_subaccounts())

        return {
            "total_entities": len(all_entities),
            "total_subaccounts": total_subaccounts,
            "active_subaccounts": active_subaccounts,
            "hl_subaccounts": hl_subaccounts
        }

    # ==================== Entity Registration RPC Methods ====================

    def register_entity_rpc(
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
        return self._manager.register_entity(entity_hotkey, role=role, pem_take=pem_take)

    def create_subaccount_rpc(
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
            client_ref: Optional idempotency key. A repeat with the same
                (entity_hotkey, client_ref) returns the existing subaccount
                dict with an added "duplicate": True and creates nothing.
            intraday_drawdown_threshold: Optional, one of ValiConfig.SUBACCOUNT_INTRADAY_DRAWDOWN_VALUES; None keeps bucket defaults
            bucket, pro_account_size, eod_hwm_threshold: See EntityManager.create_subaccount_ex

        Returns:
            (success: bool, subaccount_info_dict: Optional[dict], message: str)
            The dict carries "duplicate": True when the ref matched a prior
            creation. Carrying the flag INSIDE the dict preserves the 3-tuple
            RPC contract for every existing caller.
        """
        success, subaccount_info, message, duplicate = self._manager.create_subaccount_ex(
            entity_hotkey, account_size, asset_class, collateral_exempt=collateral_exempt,
            drawdown_criteria=drawdown_criteria, leverage_tier=leverage_tier,
            client_ref=client_ref, intraday_drawdown_threshold=intraday_drawdown_threshold,
            bucket=bucket, pro_account_size=pro_account_size, eod_hwm_threshold=eod_hwm_threshold,
        )

        # Convert SubaccountInfo to dict for RPC serialization
        subaccount_dict = subaccount_info.model_dump() if subaccount_info else None
        if subaccount_dict is not None and duplicate:
            subaccount_dict["duplicate"] = True

        return success, subaccount_dict, message

    def create_hl_subaccount_rpc(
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
        success, subaccount_info, message, duplicate = self._manager.create_hl_subaccount_ex(
            entity_hotkey, account_size, hl_address, asset_class=asset_class, collateral_exempt=collateral_exempt,
            payout_address=payout_address, client_ref=client_ref,
            intraday_drawdown_threshold=intraday_drawdown_threshold, bucket=bucket,
            eod_hwm_threshold=eod_hwm_threshold,
        )
        subaccount_dict = subaccount_info.model_dump() if subaccount_info else None
        if subaccount_dict is not None and duplicate:
            subaccount_dict["duplicate"] = True
        return success, subaccount_dict, message

    def get_all_active_hl_subaccounts_rpc(self) -> List[Tuple[str, dict]]:
        """
        Get all active subaccounts with HL addresses.

        Returns:
            List of (hl_address, subaccount_info_dict) tuples
        """
        return self._manager.get_all_active_hl_subaccounts()

    def get_synthetic_hotkey_for_hl_address_rpc(self, hl_address: str) -> Optional[str]:
        """
        O(1) lookup of synthetic hotkey for a Hyperliquid address.

        Args:
            hl_address: The Hyperliquid address

        Returns:
            Synthetic hotkey if found, None otherwise
        """
        return self._manager.get_synthetic_hotkey_for_hl_address(hl_address)

    def is_instant_funded_rpc(self, synthetic_hotkey: str) -> bool:
        return self._manager.is_instant_funded(synthetic_hotkey)

    def is_mothership_rpc(self) -> bool:
        """Whether this validator is the mothership, the one whose subaccount sizing is broadcast."""
        return self._manager.is_mothership

    def is_testnet_rpc(self) -> bool:
        """Whether this validator runs on testnet."""
        return self._manager.is_testnet

    def get_subaccount_info_for_synthetic_rpc(self, synthetic_hotkey: str) -> Optional[dict]:
        """
        Get SubaccountInfo for a synthetic hotkey.

        Args:
            synthetic_hotkey: The synthetic hotkey

        Returns:
            SubaccountInfo dict if found, None otherwise
        """
        info = self._manager.get_subaccount_info_for_synthetic(synthetic_hotkey)
        return info.model_dump() if info else None

    def apply_bucket_account_size_rpc(
        self,
        synthetic_hotkey: str,
        target_bucket: MinerBucket,
        pro_account_size: Optional[float] = None,
        waive_promotion_fee: bool = False,
        payout_scale: Optional[float] = None,
    ) -> Tuple[bool, str]:
        """Point a subaccount at the account size its target bucket trades."""
        return self._manager.apply_bucket_account_size(synthetic_hotkey, target_bucket, pro_account_size,
                                                       waive_promotion_fee=waive_promotion_fee,
                                                       payout_scale=payout_scale)

    def snapshot_bucket_account_size_rpc(self, synthetic_hotkey: str) -> Optional[dict]:
        """The sizing fields apply_bucket_account_size writes, read before it runs."""
        return self._manager.snapshot_bucket_account_size(synthetic_hotkey)

    def restore_bucket_account_size_rpc(self, synthetic_hotkey: str, snapshot: dict) -> Tuple[bool, str]:
        """Undo an apply_bucket_account_size whose bucket move then failed."""
        return self._manager.restore_bucket_account_size(synthetic_hotkey, snapshot)

    def get_payout_scale_rpc(self, synthetic_hotkey: str) -> float:
        """Multiplier applied to this subaccount's PnL when folded into the entity payout."""
        return self._manager.get_payout_scale(synthetic_hotkey)

    def settle_wound_down_segment_rpc(
        self, synthetic_hotkey: str, from_bucket: str, promotion_ms: int
    ) -> bool:
        """Settle this payout week's earnings before an account switch wipes the account."""
        return self._manager.settle_wound_down_segment(synthetic_hotkey, from_bucket, promotion_ms)

    def get_hl_subaccount_limits_data_rpc(self, hl_address: str) -> Optional[dict]:
        """
        Get lightweight limits data for an HL subaccount.

        Args:
            hl_address: The Hyperliquid address

        Returns:
            Dict with {account_size, asset_class, challenge_bucket} or None
        """
        return self._manager.get_hl_subaccount_limits_data(hl_address)

    def update_subaccount_leverage_tier_rpc(
        self, entity_hotkey: str, synthetic_hotkey: str, leverage_tier: int
    ) -> Tuple[bool, str]:
        """Change a standard subaccount's leverage tier (1 to 3). Returns (success, message)."""
        return self._manager.update_subaccount_leverage_tier(entity_hotkey, synthetic_hotkey, leverage_tier)

    def eliminate_subaccount_rpc(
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
        return self._manager.eliminate_subaccount(entity_hotkey, subaccount_id, reason)

    def restore_subaccount_rpc(self, synthetic_hotkey: str) -> Tuple[bool, str]:
        """Restore an erroneously eliminated subaccount to active status."""
        return self._manager.restore_subaccount(synthetic_hotkey)

    def update_subaccount_asset_selection_rpc(self, synthetic_hotkey: str, asset_class: str) -> Tuple[bool, str]:
        """Update asset class selection for a subaccount in both AssetSelectionManager and EntityManager."""
        return self._manager.update_subaccount_asset_selection(synthetic_hotkey, asset_class)

    def update_subaccount_drawdown_criteria_rpc(self, synthetic_hotkey: str, criteria: str) -> Tuple[bool, str]:
        """Update drawdown_criteria for a subaccount in EntityManager."""
        return self._manager.update_subaccount_drawdown_criteria(synthetic_hotkey, criteria)

    def update_subaccount_account_size_rpc(self, synthetic_hotkey: str, account_size: float) -> Tuple[bool, str]:
        """Directly set a standard subaccount's live account size."""
        return self._manager.update_subaccount_account_size(synthetic_hotkey, account_size)

    # ==================== Query RPC Methods ====================

    def get_subaccount_status_rpc(self, synthetic_hotkey: str) -> Tuple[bool, Optional[str], str]:
        """
        Get the status of a subaccount by synthetic hotkey.

        Args:
            synthetic_hotkey: The synthetic hotkey ({entity_hotkey}_{subaccount_id})

        Returns:
            (found: bool, status: Optional[str], synthetic_hotkey: str)
        """
        return self._manager.get_subaccount_status(synthetic_hotkey)

    def get_entity_whitelist_rpc(self) -> Dict[str, dict]:
        """Hotkeys whose registration fee is waived, per role."""
        return self._manager.get_entity_whitelist()

    def set_entity_whitelist_entry_rpc(self, hotkey: str, roles: List[str], note: Optional[str] = None) -> Tuple[bool, str]:
        """Add a hotkey to the entity whitelist, or replace its entry."""
        return self._manager.set_entity_whitelist_entry(hotkey, roles, note)

    def remove_entity_whitelist_entry_rpc(self, hotkey: str) -> Tuple[bool, str]:
        """Remove a hotkey from the entity whitelist."""
        return self._manager.remove_entity_whitelist_entry(hotkey)

    def is_permissionless_entity_miner_rpc(self, hotkey: str, active_only: bool = False) -> bool:
        """True if `hotkey` is a registered entity with the permissionless_entity_miner role; with active_only, one that
        has neither closed nor been blacklisted."""
        return self._manager.is_permissionless_entity_miner(hotkey, active_only)

    def get_active_pem_takes_rpc(self) -> Dict[str, float]:
        """The take of each active permissionless entity miner."""
        return self._manager.get_active_pem_takes()

    def get_pem_blacklist_rpc(self) -> Dict[str, dict]:
        """Blacklisted permissionless entity miners."""
        return self._manager.get_pem_blacklist()

    def set_pem_blacklisted_rpc(self, hotkey: str, blacklisted: bool = True) -> Tuple[bool, str]:
        """Blacklist a permissionless entity miner, or lift its blacklist."""
        return self._manager.set_pem_blacklisted(hotkey, blacklisted)

    def close_permissionless_entity_miner_rpc(self, hotkey: str) -> Tuple[bool, str]:
        """Close a permissionless entity miner at its own request, for good."""
        return self._manager.close_permissionless_entity_miner(hotkey)

    def get_entity_data_rpc(self, entity_hotkey: str) -> Optional[dict]:
        """
        Get full entity data.

        Args:
            entity_hotkey: The VANTA_ENTITY_HOTKEY

        Returns:
            Entity data as dict or None
        """
        entity_data = self._manager.get_entity_data(entity_hotkey)
        return entity_data.model_dump() if entity_data else None

    def get_subaccount_dashboard_rpc(self, synthetic_hotkey: str) -> dict | None:
        return self._manager.get_subaccount_dashboard(synthetic_hotkey)

    def get_all_entities_rpc(self) -> Dict[str, dict]:
        """
        Get all entities.

        Returns:
            Dict mapping entity_hotkey -> entity_data_dict
        """
        all_entities = self._manager.get_all_entities()
        return {hotkey: entity.model_dump() for hotkey, entity in all_entities.items()}

    def get_hl_leaderboard_data_rpc(self, entity_hotkey: Optional[str] = None) -> dict:
        """
        Get aggregated HL leaderboard data (summary, funded traders, challenge traders).

        Args:
            entity_hotkey: Optional entity hotkey filter. If None, returns data
                across all entities (backwards compatible).

        Returns:
            Dict with summary, fundedTraders, challengeTraders, timestamp
        """
        return self._manager.get_hl_leaderboard_data(entity_hotkey=entity_hotkey)

    def validate_hotkey_for_orders_rpc(self, hotkey: str) -> dict:
        """
        Validate a hotkey for order placement in a single RPC call.

        Consolidates:
        - is_synthetic_hotkey() check
        - get_subaccount_status() check
        - get_entity_data() check

        Args:
            hotkey: The hotkey to validate

        Returns:
            dict with is_valid, error_message, hotkey_type, status
        """
        return self._manager.validate_hotkey_for_orders(hotkey)

    def get_subaccount_dashboard_data_rpc(self, synthetic_hotkey: str) -> Optional[dict]:
        """
        Get comprehensive dashboard data for a subaccount (RPC method).

        Aggregates data from:
        - ChallengePeriodClient: Challenge period status
        - DebtLedgerClient: Debt ledger data
        - PositionManagerClient: Positions and leverage
        - MinerStatisticsClient: Cached statistics (metrics, scores, rankings)
        - EliminationClient: Elimination status

        Args:
            synthetic_hotkey: The synthetic hotkey ({entity_hotkey}_{subaccount_id})

        Returns:
            Dict with aggregated dashboard data, or None if subaccount not found
        """
        return self._manager.get_subaccount_dashboard_data(synthetic_hotkey)

    def broadcast_subaccount_dashboard_rpc(self, synthetic_hotkey: str) -> None:
        self._manager.broadcast_subaccount_dashboard(synthetic_hotkey)

    def set_reg_fee_time_rpc(self, entity_hotkey: str, subaccount_id: int, time: int | None) -> bool:
        return self._manager.set_reg_fee_time(entity_hotkey, subaccount_id, time)

    def set_pro_fee_pending_rpc(self, entity_hotkey: str, subaccount_id: int, theta: float) -> bool:
        return self._manager.set_pro_fee_pending(entity_hotkey, subaccount_id, theta)

    def calculate_subaccount_payout_rpc(
        self,
        subaccount_uuid: str,
        start_time_ms: int,
        end_time_ms: Optional[int]
    ) -> Optional[dict]:
        """
        RPC method to calculate payout for a subaccount.

        Args:
            subaccount_uuid: The subaccount UUID
            start_time_ms: Start timestamp (inclusive)
            end_time_ms: End timestamp (inclusive); if None, uses current time

        Returns:
            Dict with payout data or None if not found
        """
        return self._manager.calculate_subaccount_payout(
            subaccount_uuid,
            start_time_ms,
            end_time_ms
        )

    # ==================== Validator Broadcast RPC Methods ====================

    def broadcast_subaccount_registration_rpc(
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
        self._manager.broadcast_subaccount_registration(
            entity_hotkey, subaccount_id, subaccount_uuid, synthetic_hotkey,
            account_size, asset_class, status, hl_address=hl_address, payout_address=payout_address
        )

    def receive_subaccount_registration_update_rpc(self, subaccount_data: dict, sender_hotkey: str = None) -> bool:
        """
        Process an incoming SubaccountRegistration synapse and update entity data (RPC method).

        This is the data-level handler that can be called directly via RPC or by the synapse handler.

        Args:
            subaccount_data: Dictionary containing entity_hotkey, subaccount_id, subaccount_uuid, synthetic_hotkey
            sender_hotkey: The hotkey of the validator that sent this broadcast

        Returns:
            bool: True if successful, False otherwise
        """
        return self._manager.receive_subaccount_registration_update(subaccount_data, sender_hotkey)

    def receive_entity_registration_update_rpc(self, entity_data: dict, sender_hotkey: str = None) -> bool:
        """Process an incoming entity registration from the mothership (data-level RPC method)."""
        return self._manager.receive_entity_registration_update(entity_data, sender_hotkey)

    def receive_entity_registration_rpc(
        self,
        synapse: template.protocol.EntityRegistration
    ) -> template.protocol.EntityRegistration:
        """Receive an EntityRegistration synapse (RPC method for the axon handler)."""
        try:
            sender_hotkey = synapse.dendrite.hotkey
            success = self.receive_entity_registration_update_rpc(synapse.entity_data, sender_hotkey)
            synapse.successfully_processed = bool(success)
            synapse.error_message = "" if success else "Failed to process entity registration"
        except Exception as e:
            synapse.successfully_processed = False
            synapse.error_message = f"Error processing entity registration: {e}"
            logger.error(f"[ENTITY_SERVER] Error processing EntityRegistration synapse: {e}")
        return synapse

    def receive_subaccount_registration_rpc(
        self,
        synapse: template.protocol.SubaccountRegistration
    ) -> template.protocol.SubaccountRegistration:
        """
        Receive subaccount registration synapse (RPC method for axon handler).

        This is called by the validator's axon when receiving a SubaccountRegistration synapse.

        Args:
            synapse: SubaccountRegistration synapse from another validator

        Returns:
            Updated synapse with success/error status
        """
        try:
            sender_hotkey = synapse.dendrite.hotkey
            logger.info(
                f"[ENTITY_SERVER] Received SubaccountRegistration synapse from validator hotkey [{sender_hotkey}]"
            )
            success = self.receive_subaccount_registration_update_rpc(synapse.subaccount_data, sender_hotkey)

            if success:
                synapse.successfully_processed = True
                synapse.error_message = ""
                logger.info(
                    f"[ENTITY_SERVER] Successfully processed SubaccountRegistration synapse from {sender_hotkey}"
                )
            else:
                synapse.successfully_processed = False
                synapse.error_message = "Failed to process subaccount registration"
                logger.warning(
                    f"[ENTITY_SERVER] Failed to process SubaccountRegistration synapse from {sender_hotkey}"
                )

        except Exception as e:
            synapse.successfully_processed = False
            synapse.error_message = f"Error processing subaccount registration: {e}"
            logger.error(f"[ENTITY_SERVER] Error processing SubaccountRegistration synapse: {e}")
            import traceback
            logger.error(traceback.format_exc())

        return synapse

    # ==================== Entity Endpoint URL RPC Methods ====================

    def set_endpoint_url_rpc(
        self,
        entity_hotkey: str,
        endpoint_url: str
    ) -> Tuple[bool, str]:
        """
        Set the public endpoint URL for an entity miner (RPC method).

        Args:
            entity_hotkey: The VANTA_ENTITY_HOTKEY
            endpoint_url: The public-facing endpoint URL

        Returns:
            (success: bool, message: str)
        """
        return self._manager.set_endpoint_url(entity_hotkey, endpoint_url)

    def get_endpoint_url_by_address_rpc(
        self,
        hl_address: str = None,
        subaccount: str = None
    ) -> Optional[str]:
        """
        Resolve an HL address or synthetic hotkey to the entity's endpoint URL (RPC method).

        Args:
            hl_address: Hyperliquid address (0x-prefixed)
            subaccount: Synthetic hotkey (entity_hotkey_N)

        Returns:
            The entity's endpoint URL, or None if not found
        """
        return self._manager.get_endpoint_url_by_address(hl_address=hl_address, subaccount=subaccount)

    def receive_entity_endpoint_update_rpc(self, endpoint_data: dict, sender_hotkey: str = None) -> bool:
        """
        Process an incoming EntityEndpointUpdate and update entity data (RPC method).

        Args:
            endpoint_data: Dictionary containing entity_hotkey and endpoint_url
            sender_hotkey: The hotkey of the validator that sent this broadcast

        Returns:
            bool: True if successful, False otherwise
        """
        return self._manager.receive_entity_endpoint_update(endpoint_data, sender_hotkey)

    def receive_entity_endpoint_synapse_rpc(
        self,
        synapse: template.protocol.EntityEndpointUpdate
    ) -> template.protocol.EntityEndpointUpdate:
        """
        Receive EntityEndpointUpdate synapse (RPC method for axon handler).

        Args:
            synapse: EntityEndpointUpdate synapse from another validator

        Returns:
            Updated synapse with success/error status
        """
        try:
            sender_hotkey = synapse.dendrite.hotkey
            logger.info(
                f"[ENTITY_SERVER] Received EntityEndpointUpdate synapse from validator hotkey [{sender_hotkey}]"
            )
            success = self.receive_entity_endpoint_update_rpc(synapse.endpoint_data, sender_hotkey)

            if success:
                synapse.successfully_processed = True
                synapse.error_message = ""
                logger.info(
                    f"[ENTITY_SERVER] Successfully processed EntityEndpointUpdate synapse from {sender_hotkey}"
                )
            else:
                synapse.successfully_processed = False
                synapse.error_message = "Failed to process entity endpoint update"
                logger.warning(
                    f"[ENTITY_SERVER] Failed to process EntityEndpointUpdate synapse from {sender_hotkey}"
                )

        except Exception as e:
            synapse.successfully_processed = False
            synapse.error_message = f"Error processing entity endpoint update: {e}"
            logger.error(f"[ENTITY_SERVER] Error processing EntityEndpointUpdate synapse: {e}")
            import traceback
            logger.error(traceback.format_exc())

        return synapse

    # ==================== Testing/Admin RPC Methods ====================

    def clear_all_entities_rpc(self) -> None:
        """Clear all entity data (for testing only)."""
        self._manager.clear_all_entities()

    def to_checkpoint_dict_rpc(self) -> dict:
        """Get entity data as a checkpoint dict for serialization."""
        return self._manager.to_checkpoint_dict()

    def sync_entity_data_rpc(self, entities_checkpoint_dict: dict) -> dict:
        """
        Sync entity data from checkpoint (RPC method).

        Args:
            entities_checkpoint_dict: Dict from checkpoint (entity_hotkey -> EntityData dict)

        Returns:
            dict: Sync statistics (entities_added, subaccounts_added, subaccounts_updated)
        """
        return self._manager.sync_entity_data(entities_checkpoint_dict)
