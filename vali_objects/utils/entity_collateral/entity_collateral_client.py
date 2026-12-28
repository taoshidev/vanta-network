# developer: Taoshi Inc
# Copyright (c) 2024 Taoshi Inc
"""
EntityCollateralClient - Lightweight RPC client for entity cross-margin collateral.

Connects to EntityCollateralServer via RPC. Can be created in ANY process.

Primary consumers:
- MarketOrderManager: calls can_open_position() before accepting orders from subaccounts.
- EliminationManager: calls try_slash_on_elimination() when funded subaccounts are eliminated.

Realized-loss slashing on position close is derived from position state by the
EntityCollateral daemon in process_pending_slashes(); no client-side call is made
by the order path.
"""

from typing import Optional, Tuple

from shared_objects.rpc.rpc_client_base import RPCClientBase
from vali_objects.vali_config import ValiConfig, RPCConnectionMode


class EntityCollateralClient(RPCClientBase):
    """
    Lightweight RPC client for EntityCollateralServer.

    Can be created in ANY process. No server ownership.
    """

    def __init__(
        self,
        port: int = None,
        running_unit_tests: bool = False,
        connect_immediately: bool = False,
        connection_mode: RPCConnectionMode = RPCConnectionMode.RPC,
    ):
        """
        Initialize EntityCollateralClient.

        Args:
            port: Port number (default: ValiConfig.RPC_ENTITY_COLLATERAL_PORT).
            running_unit_tests: If True, don't connect (use set_direct_server() instead).
            connect_immediately: If True, connect in __init__.
            connection_mode: RPCConnectionMode.LOCAL for tests, RPCConnectionMode.RPC for production.
        """
        self.running_unit_tests = running_unit_tests
        super().__init__(
            service_name=ValiConfig.RPC_ENTITY_COLLATERAL_SERVICE_NAME,
            port=port or ValiConfig.RPC_ENTITY_COLLATERAL_PORT,
            connect_immediately=connect_immediately,
            connection_mode=connection_mode,
        )

    # ==================== Order Gating ====================

    def can_open_position(
        self,
        entity_hotkey: str,
        synthetic_hotkey: str,
        additional_position_value: float,
    ) -> Tuple[bool, str]:
        """
        Check if a subaccount can open a new position given entity cross-margin availability.

        Skips the check for challenge period subaccounts.

        Args:
            entity_hotkey: The entity's hotkey.
            synthetic_hotkey: The subaccount's synthetic hotkey.
            additional_position_value: USD value of the proposed new position.

        Returns:
            (allowed: bool, reason: str) - reason is empty if allowed.
        """
        return self._server.can_open_position_rpc(
            entity_hotkey, synthetic_hotkey, additional_position_value
        )

    # ==================== Slashing ====================

    def slash_on_realized_loss(
        self,
        entity_hotkey: str,
        synthetic_hotkey: str,
        realized_loss: float,
    ) -> float:
        """
        Slash entity collateral when a subaccount closes a position with realized loss.

        Args:
            entity_hotkey: The entity's hotkey.
            synthetic_hotkey: The subaccount's synthetic hotkey.
            realized_loss: The realized loss in USD (positive number).

        Returns:
            Actual amount slashed in USD.
        """
        # fail-fast (retry=False): accumulates realized-loss that later drives an on-chain slash; a
        # re-execution inflates the tracked loss and over-slashes. No production client caller today
        # (defensive) — but if a future caller runs this as a POST-COMMIT side-effect, revisit:
        # fail-fast would then propagate into that flow (cf. offset_collateral_cache, left auto-retry).
        return self._invoke_rpc("slash_on_realized_loss_rpc",
                                args=(entity_hotkey, synthetic_hotkey, realized_loss), retry=False)

    def try_slash_on_elimination(self, hotkey: str) -> float:
        """
        Slash all remaining collateral for a funded subaccount being eliminated.

        Passes the remaining max_slash (max_slash - cumulative_slashed) to
        slash_on_realized_loss to collect all outstanding collateral in one shot.
        Challenge subaccounts and non-synthetic hotkeys are skipped.

        Args:
            hotkey: The miner hotkey (may or may not be a synthetic subaccount).

        Returns:
            Actual amount slashed in USD, or 0.0 if not applicable or nothing remaining.
        """
        return self._server.try_slash_on_elimination_rpc(hotkey)

    # ==================== Query Methods ====================

    def get_cached_collateral(self, entity_hotkey: str) -> Optional[float]:
        """
        Get the cached collateral balance for an entity.

        Args:
            entity_hotkey: The entity's hotkey.

        Returns:
            Deposited collateral in theta, or None if not found.
        """
        return self._server.get_cached_collateral_rpc(entity_hotkey)

    def offset_collateral_cache(self, entity_hotkey: str, theta: float, balance_if_missing: Optional[float] = None) -> None:
        """
        Adjust the cached collateral balance for an entity by a signed amount.

        Positive theta increments. Negative theta decrements
        (e.g. reserving a registration fee on subaccount creation before the
        daemon slashes it on-chain). Result is clamped at 0.

        Args:
            entity_hotkey: The entity's hotkey.
            theta: Signed amount in theta. Positive increments; negative decrements.
            balance_if_missing: The balance to offset from for an entity not in the cache yet;
                without it a missing entity is left out.
        """
        return self._server.offset_collateral_cache_rpc(entity_hotkey, theta, balance_if_missing)

    def set_withdrawing_theta(self, entity_hotkey: str, theta: float) -> None:
        """
        Keep theta out of the cached balance while its withdrawal is under way.

        Args:
            entity_hotkey: The entity's hotkey.
            theta: Amount being withdrawn in theta; 0 once it has landed or failed.
        """
        return self._server.set_withdrawing_theta_rpc(entity_hotkey, theta)

    def hold_collateral(self, entity_hotkey: str, theta: float) -> Optional[str]:
        """
        Count a fee as owed, for a withdrawal, while it is checked and recorded.

        Args:
            entity_hotkey: The entity's hotkey.
            theta: The fee in theta.

        Returns:
            The token to pass to release_collateral, or None for no fee.
        """
        return self._server.hold_collateral_rpc(entity_hotkey, theta)

    def release_collateral(self, token: Optional[str]) -> None:
        """End a hold taken by hold_collateral, once its fee is recorded or refused."""
        return self._server.release_collateral_rpc(token)

    def compute_entity_required_collateral(self, entity_hotkey: str, include_pending: bool = False) -> float:
        """
        Compute the total required collateral for an entity.

        Args:
            entity_hotkey: The entity's hotkey.
            include_pending: Add the fees and realized losses not slashed yet.

        Returns:
            Required collateral in theta.
        """
        return self._server.compute_entity_required_collateral_rpc(entity_hotkey, include_pending)

    def get_cumulative_slashed(self, synthetic_hotkey: str) -> float:
        """
        Get cumulative slashed amount for a subaccount.

        Args:
            synthetic_hotkey: The subaccount's synthetic hotkey.

        Returns:
            Cumulative slashed amount in USD.
        """
        return self._server.get_cumulative_slashed_rpc(synthetic_hotkey)

    def get_max_slash(self, synthetic_hotkey: str, bucket=None) -> float:
        """
        Get max slashable amount for a subaccount (account_balance * MDD%).

        Args:
            synthetic_hotkey: The subaccount's synthetic hotkey.
            bucket: The subaccount's bucket; pass it when already known so the bucket's own
                drawdown threshold is used without an extra lookup.

        Returns:
            Max slash amount in USD.
        """
        return self._server.get_max_slash_rpc(synthetic_hotkey, bucket)

    def compute_subaccount_margin_requirement(self, synthetic_hotkey: str, bucket=None) -> float:
        """
        Compute a single subaccount's margin requirement.

        Args:
            synthetic_hotkey: The subaccount's synthetic hotkey.
            bucket: The subaccount's bucket, when already known.

        Returns:
            Margin requirement in USD.
        """
        return self._server.compute_subaccount_margin_requirement_rpc(synthetic_hotkey, bucket)

    def get_entity_collateral_headroom(self, entity_hotkey: str) -> Optional[float]:
        """
        Get an entity's spare collateral in theta (deposited minus required).

        Returns:
            Headroom in theta, or None if the entity's balance is unknown.
        """
        return self._server.get_entity_collateral_headroom_rpc(entity_hotkey)

    # ==================== Utility ====================

    def health_check(self) -> dict:
        """Check server health."""
        return self._server.health_check_rpc()

    # ==================== Test Helpers ====================

    def set_test_collateral_cache(self, entity_hotkey: str, collateral_theta: float) -> None:
        """Test-only: Inject collateral cache value for an entity (in theta)."""
        return self._server.set_test_collateral_cache_rpc(entity_hotkey, collateral_theta)

    def set_test_slash_tracking(self, synthetic_hotkey: str, cumulative_realized_loss: float, cumulative_slashed: float) -> None:
        """Test-only: Inject slash tracking data for a subaccount."""
        return self._server.set_test_slash_tracking_rpc(synthetic_hotkey, cumulative_realized_loss, cumulative_slashed)

    def get_test_slash_tracking(self, synthetic_hotkey: str) -> Optional[dict]:
        """Test-only: Get raw slash tracking data for a subaccount."""
        return self._server.get_test_slash_tracking_rpc(synthetic_hotkey)

    def clear_test_state(self) -> None:
        """Test-only: Clear all state for test isolation."""
        return self._server.clear_test_state_rpc()

    def get_test_slash_file_path(self) -> str:
        """Test-only: Get the slash tracking file path."""
        return self._server.get_test_slash_file_path_rpc()
