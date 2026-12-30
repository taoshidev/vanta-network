# developer: Taoshi Inc
# Copyright (c) 2024 Taoshi Inc
"""
Entity Collateral unit tests using the client/server architecture.

Tests the entity cross-margin collateral system including:
- Cumulative MDD slashing model
- Order gating (can_open_position)
- Slash tracking persistence (disk load/save with legacy migration)
- Collateral cache management
- Server orchestrator registration
- Withdrawal blocking for entities with open positions
- Fees and realized losses still to be slashed: what a withdrawal leaves in, and what the slash takes
- Elimination-driven slashing
"""
import copy
import os
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import ANY, MagicMock, patch

from shared_objects.rpc.rpc_client_base import RPCCallTimeoutError
from shared_objects.rpc.server_orchestrator import ServerOrchestrator, ServerMode
from tests.vali_tests.base_objects.test_base import TestBase
from vali_objects.enums.elimination_reason_enum import EliminationReason
from vali_objects.enums.miner_bucket_enum import MinerBucket
from vali_objects.enums.order_source_enum import OrderSource
from vali_objects.enums.order_type_enum import OrderType
from vali_objects.utils.vali_utils import ValiUtils
from vali_objects.vali_config import RPCConnectionMode, TradePair, ValiConfig
from vali_objects.vali_dataclasses.order import Order
from vali_objects.vali_dataclasses.position import Position
from vali_objects.vali_dataclasses.price_source import PriceSource
from time_util.time_util import TimeUtil


class TestEntityCollateral(TestBase):
    """
    Entity Collateral unit tests using ServerOrchestrator.

    Tests the EntityCollateralManager through the EntityCollateralClient,
    validating:
    - Cumulative MDD slashing model (accumulate loss, dynamic max slash, delta slashing)
    - Order gating (can_open_position based on entity cross-margin)
    - Slash tracking persistence and legacy migration
    - Collateral cache operations
    - Integration with server orchestrator
    """

    # Class-level references (set in setUpClass via ServerOrchestrator)
    orchestrator = None
    entity_client = None
    entity_collateral_client = None
    metagraph_client = None
    contract_client = None
    position_client = None
    miner_account_client = None
    challenge_period_client = None

    @classmethod
    def setUpClass(cls):
        """One-time setup: Start all servers using ServerOrchestrator."""
        cls.orchestrator = ServerOrchestrator.get_instance()

        secrets = ValiUtils.get_secrets(running_unit_tests=True)
        cls.orchestrator.start_all_servers(
            mode=ServerMode.TESTING,
            secrets=secrets
        )

        # Get clients from orchestrator
        cls.entity_client = cls.orchestrator.get_client('entity')
        cls.entity_collateral_client = cls.orchestrator.get_client('entity_collateral')
        cls.metagraph_client = cls.orchestrator.get_client('metagraph')
        cls.contract_client = cls.orchestrator.get_client('contract')
        cls.position_client = cls.orchestrator.get_client('position_manager')
        cls.miner_account_client = cls.orchestrator.get_client('miner_account')
        cls.challenge_period_client = cls.orchestrator.get_client('challenge_period')

    @classmethod
    def tearDownClass(cls):
        """No action needed - orchestrator manages shutdown."""
        pass

    def setUp(self):
        """Per-test setup: Reset data state."""
        self.orchestrator.clear_all_test_data()
        # Also clear entity collateral state (not covered by clear_all_test_data)
        self.entity_collateral_client.clear_test_state()

        # Test entity hotkeys (avoid {text}_{number} pattern to prevent synthetic hotkey collision)
        self.ENTITY_HOTKEY = "entity_alpha"
        self.ENTITY_HOTKEY_2 = "entity_beta"

        # Initialize metagraph
        self.metagraph_client.set_hotkeys([
            self.ENTITY_HOTKEY,
            self.ENTITY_HOTKEY_2,
        ])

        # MDD percentage (same as manager uses)
        self.mdd_percent = ValiConfig.FUNDED_INTRADAY_DRAWDOWN_THRESHOLD

        # max_slash for the $100K subaccounts used throughout the slash tests.
        # Derive it from the config rather than hardcoding a percentage so these
        # tests stay correct when the threshold changes (it moved 0.10 -> 0.08 ->
        # 0.05; the old tests hardcoded the 0.08 era's $8K values for a $100K
        # account).
        self.max_slash_100k = 100_000 * self.mdd_percent

    def tearDown(self):
        """Per-test teardown: Clear data."""
        self.entity_collateral_client.clear_test_state()
        self.orchestrator.clear_all_test_data()

    # ==================== Helper Methods ====================

    def _register_entity_with_subaccount(self, entity_hotkey=None, account_size=100_000, asset_class="crypto"):
        """
        Helper: Register entity, create subaccount, set up account size.
        Returns (entity_hotkey, synthetic_hotkey, subaccount_info).
        """
        entity_hotkey = entity_hotkey or self.ENTITY_HOTKEY

        # Register entity
        success, msg = self.entity_client.register_entity(entity_hotkey=entity_hotkey)
        self.assertTrue(success, f"Entity registration failed: {msg}")

        # Create subaccount
        success, subaccount_info, msg = self.entity_client.create_subaccount(
            entity_hotkey=entity_hotkey,
            account_size=account_size,
            asset_class=asset_class
        )
        self.assertTrue(success, f"Subaccount creation failed: {msg}")

        synthetic_hotkey = subaccount_info['synthetic_hotkey']

        # Set the subaccount bucket to SUBACCOUNT_FUNDED so that slash/gating checks proceed
        self.challenge_period_client.set_miner_bucket(
            synthetic_hotkey,
            MinerBucket.SUBACCOUNT_FUNDED,
            TimeUtil.now_in_millis()
        )

        return entity_hotkey, synthetic_hotkey, subaccount_info

    def _expected_promotion_fee(self, pro_size, standard_size):
        """The promotion price at the default 5% daily loss limit: the pro size at the pro registration
        CPT less the standard size at the standard registration CPT."""
        return pro_size / ValiConfig.PRO_REG_CPT[0.05] - standard_size / ValiConfig.STD_REG_CPT[0.05]

    def _set_bucket(self, synthetic_hotkey, bucket):
        """Helper: Move a subaccount into a bucket."""
        self.challenge_period_client.set_miner_bucket(synthetic_hotkey, bucket, TimeUtil.now_in_millis())

    def _set_collateral_cache(self, entity_hotkey, collateral_theta):
        """Helper: Inject collateral cache value in theta via RPC."""
        self.entity_collateral_client.set_test_collateral_cache(entity_hotkey, collateral_theta)

    def _get_slash_tracking(self, synthetic_hotkey):
        """Helper: Get slash tracking data via RPC."""
        return self.entity_collateral_client.get_test_slash_tracking(synthetic_hotkey)

    def _set_slash_tracking(self, synthetic_hotkey, cumulative_realized_loss, cumulative_slashed):
        """Helper: Set slash tracking data via RPC."""
        self.entity_collateral_client.set_test_slash_tracking(
            synthetic_hotkey, cumulative_realized_loss, cumulative_slashed
        )

    def _clear_entity_collateral_state(self):
        """Helper: Clear all entity collateral state via RPC."""
        self.entity_collateral_client.clear_test_state()

    # ==================== Server Registration Tests ====================

    def test_server_registered_in_orchestrator(self):
        """Test that entity_collateral server is registered and accessible."""
        self.assertIn('entity_collateral', ServerOrchestrator.SERVERS)
        config = ServerOrchestrator.SERVERS['entity_collateral']
        self.assertTrue(config.required_in_testing)
        self.assertTrue(config.required_in_validator)
        self.assertFalse(config.required_in_miner)

    def test_client_accessible_from_orchestrator(self):
        """Test that entity_collateral client can be retrieved."""
        client = self.orchestrator.get_client('entity_collateral')
        self.assertIsNotNone(client)

    def test_server_classes_loaded(self):
        """Test that server and client classes are properly loaded."""
        from vali_objects.utils.entity_collateral.entity_collateral_server import EntityCollateralServer
        from vali_objects.utils.entity_collateral.entity_collateral_client import EntityCollateralClient
        config = ServerOrchestrator.SERVERS['entity_collateral']
        self.assertEqual(config.server_class, EntityCollateralServer)
        self.assertEqual(config.client_class, EntityCollateralClient)

    # ==================== Collateral Cache Tests ====================

    def test_get_cached_collateral_none_for_unknown(self):
        """Test that get_cached_collateral returns None for unknown entity."""
        result = self.entity_collateral_client.get_cached_collateral("unknown_entity")
        self.assertIsNone(result)

    def test_get_cached_collateral_returns_value(self):
        """Test that get_cached_collateral returns injected value (theta)."""
        self._set_collateral_cache(self.ENTITY_HOTKEY, 100.0)

        result = self.entity_collateral_client.get_cached_collateral(self.ENTITY_HOTKEY)
        self.assertAlmostEqual(result, 100.0)

    def test_cached_collateral_independent_per_entity(self):
        """Test that collateral cache is independent per entity."""
        self._set_collateral_cache(self.ENTITY_HOTKEY, 50.0)
        self._set_collateral_cache(self.ENTITY_HOTKEY_2, 100.0)

        self.assertAlmostEqual(
            self.entity_collateral_client.get_cached_collateral(self.ENTITY_HOTKEY), 50.0
        )
        self.assertAlmostEqual(
            self.entity_collateral_client.get_cached_collateral(self.ENTITY_HOTKEY_2), 100.0
        )

    def test_a_withdrawal_under_way_is_kept_out_of_the_cached_collateral(self):
        """Through the server: until its end is recorded."""
        self._set_collateral_cache(self.ENTITY_HOTKEY, 100.0)
        for theta, cached in ((30.0, 70.0), (130.0, 0.0), (0.0, 100.0)):
            self.entity_collateral_client.set_withdrawing_theta(self.ENTITY_HOTKEY, theta)
            self.assertAlmostEqual(self.entity_collateral_client.get_cached_collateral(self.ENTITY_HOTKEY), cached)

    # ==================== Order Gating Tests (can_open_position) ====================

    def test_can_open_position_allowed_with_sufficient_collateral(self):
        """Test that order is allowed when entity has sufficient collateral."""
        entity_hotkey, synthetic_hotkey, _ = self._register_entity_with_subaccount(
            account_size=100_000
        )

        # Required delta: min(50K, max_slash) / 46.67 = 107.14 theta (first order, no existing positions).
        # Set 5000 theta (well above that).
        self._set_collateral_cache(entity_hotkey, 5000.0)

        allowed, reason = self.entity_collateral_client.can_open_position(
            entity_hotkey, synthetic_hotkey, 50_000.0
        )

        self.assertTrue(allowed, f"Order should be allowed: {reason}")
        self.assertEqual(reason, "")

    def test_can_open_position_rejected_insufficient_collateral(self):
        """Test that order is rejected when entity has insufficient collateral."""
        entity_hotkey, synthetic_hotkey, _ = self._register_entity_with_subaccount(
            account_size=100_000
        )

        # Required delta: min(50K, max_slash) / 46.67 = 107.14 theta. Set only 10 theta → insufficient.
        self._set_collateral_cache(entity_hotkey, 10.0)

        allowed, reason = self.entity_collateral_client.can_open_position(
            entity_hotkey, synthetic_hotkey, 50_000.0
        )

        self.assertFalse(allowed)
        self.assertIn("Insufficient", reason)

    def test_can_open_position_rejected_no_cached_collateral(self):
        """Test that order is rejected when no collateral is cached."""
        entity_hotkey, synthetic_hotkey, _ = self._register_entity_with_subaccount(
            account_size=100_000
        )
        # Don't set any collateral cache

        allowed, reason = self.entity_collateral_client.can_open_position(
            entity_hotkey, synthetic_hotkey, 50_000.0
        )

        self.assertFalse(allowed)
        self.assertIn("no cached collateral", reason.lower())

    def test_can_open_position_multiple_subaccounts_margin_summed(self):
        """Test that margin requirements are summed across subaccounts."""
        # Register entity with two subaccounts
        self.entity_client.register_entity(entity_hotkey=self.ENTITY_HOTKEY)
        _, sa_info_1, _ = self.entity_client.create_subaccount(
            self.ENTITY_HOTKEY, account_size=100_000, asset_class="crypto"
        )
        _, sa_info_2, _ = self.entity_client.create_subaccount(
            self.ENTITY_HOTKEY, account_size=100_000, asset_class="crypto"
        )
        synthetic_1 = sa_info_1['synthetic_hotkey']
        synthetic_2 = sa_info_2['synthetic_hotkey']

        # Required delta: min(1K, max_slash) / 46.67 = 21.43 theta. Set 500 theta (sufficient).
        self._set_collateral_cache(self.ENTITY_HOTKEY, 500.0)

        # First subaccount with small order should work
        allowed, reason = self.entity_collateral_client.can_open_position(
            self.ENTITY_HOTKEY, synthetic_1, 1_000.0
        )
        self.assertTrue(allowed, f"First order should be allowed with sufficient margin: {reason}")

    # ==================== Cumulative MDD Slashing Model Tests ====================

    def test_slash_basic_single_loss(self):
        """Test basic slashing with a single realized loss."""
        entity_hotkey, synthetic_hotkey, _ = self._register_entity_with_subaccount(
            account_size=100_000
        )
        self._set_collateral_cache(entity_hotkey, 100.0)  # 100 theta

        # Loss of $5,000 on an account with max_slash = $100K * MDD%
        slashed = self.entity_collateral_client.slash_on_realized_loss(
            entity_hotkey, synthetic_hotkey, 5_000.0
        )

        # Should slash exactly $5,000 (loss < max_slash)
        self.assertAlmostEqual(slashed, 5_000.0)

        # Verify tracking: cumulative_realized_loss is updated immediately;
        # cumulative_slashed stays 0 until process_pending_slashes runs on-chain.
        tracking = self._get_slash_tracking(synthetic_hotkey)
        self.assertIsNotNone(tracking)
        self.assertAlmostEqual(tracking["cumulative_realized_loss"], 5_000.0)
        self.assertAlmostEqual(tracking["cumulative_slashed"], 0.0)

    def test_slash_zero_loss_no_slash(self):
        """Test that zero loss produces no slash."""
        entity_hotkey, synthetic_hotkey, _ = self._register_entity_with_subaccount(
            account_size=100_000
        )
        self._set_collateral_cache(entity_hotkey, 100.0)

        slashed = self.entity_collateral_client.slash_on_realized_loss(
            entity_hotkey, synthetic_hotkey, 0.0
        )

        self.assertAlmostEqual(slashed, 0.0)

    def test_slash_negative_loss_no_slash(self):
        """Test that negative loss (profit) produces no slash."""
        entity_hotkey, synthetic_hotkey, _ = self._register_entity_with_subaccount(
            account_size=100_000
        )
        self._set_collateral_cache(entity_hotkey, 100.0)

        slashed = self.entity_collateral_client.slash_on_realized_loss(
            entity_hotkey, synthetic_hotkey, -1_000.0
        )

        self.assertAlmostEqual(slashed, 0.0)

    def test_slash_cumulative_losses_across_multiple_trades(self):
        """Test that cumulative losses are tracked across multiple trades."""
        entity_hotkey, synthetic_hotkey, _ = self._register_entity_with_subaccount(
            account_size=100_000
        )
        self._set_collateral_cache(entity_hotkey, 100.0)

        max_slash = self.max_slash_100k  # $100K * MDD%

        # Trade 1: Lose $3K
        slashed_1 = self.entity_collateral_client.slash_on_realized_loss(
            entity_hotkey, synthetic_hotkey, 3_000.0
        )
        self.assertAlmostEqual(slashed_1, min(3_000.0, max_slash))

        # Trade 2: Lose $4K (cumulative_loss = $7K, capped at max_slash). Returns
        # total pending slash (min(cumulative_loss, max_slash) - cumulative_slashed),
        # not incremental (4K),
        # because cumulative_slashed stays 0 until process_pending_slashes runs.
        slashed_2 = self.entity_collateral_client.slash_on_realized_loss(
            entity_hotkey, synthetic_hotkey, 4_000.0
        )
        self.assertAlmostEqual(slashed_2, min(7_000.0, max_slash))

        # Verify cumulative tracking
        tracking = self._get_slash_tracking(synthetic_hotkey)
        self.assertAlmostEqual(tracking["cumulative_realized_loss"], 7_000.0)
        self.assertAlmostEqual(tracking["cumulative_slashed"], 0.0)

    def test_slash_capped_at_max_slash(self):
        """Test that slashing is capped at account_size * MDD%."""
        entity_hotkey, synthetic_hotkey, _ = self._register_entity_with_subaccount(
            account_size=100_000
        )
        self._set_collateral_cache(entity_hotkey, 100.0)

        max_slash = self.max_slash_100k  # $100K * MDD%

        # Trade 1: Lose exactly max_slash → exactly at cap, slash max_slash
        slashed_1 = self.entity_collateral_client.slash_on_realized_loss(
            entity_hotkey, synthetic_hotkey, max_slash
        )
        self.assertAlmostEqual(slashed_1, max_slash)

        # Trade 2: Lose $5K → still returns max_slash (total pending, capped at max_slash).
        # cumulative_slashed stays 0 until process_pending_slashes runs, so the
        # pending remains at the cap rather than going to 0.
        slashed_2 = self.entity_collateral_client.slash_on_realized_loss(
            entity_hotkey, synthetic_hotkey, 5_000.0
        )
        self.assertAlmostEqual(slashed_2, max_slash)

        # cumulative_realized_loss tracks all losses; cumulative_slashed stays 0
        # until process_pending_slashes commits the on-chain slash.
        tracking = self._get_slash_tracking(synthetic_hotkey)
        self.assertAlmostEqual(tracking["cumulative_slashed"], 0.0)
        self.assertAlmostEqual(tracking["cumulative_realized_loss"], max_slash + 5_000.0)

    def test_slash_completely_at_cap_returns_zero(self):
        """Test that no further slashing when already at cap."""
        entity_hotkey, synthetic_hotkey, _ = self._register_entity_with_subaccount(
            account_size=100_000
        )
        self._set_collateral_cache(entity_hotkey, 100.0)

        # Pre-fill tracking to exactly at cap (max_slash = $100K * MDD%)
        max_slash = self.max_slash_100k
        self._set_slash_tracking(synthetic_hotkey, max_slash, max_slash)

        # Try to slash more — should return 0
        slashed = self.entity_collateral_client.slash_on_realized_loss(
            entity_hotkey, synthetic_hotkey, 5_000.0
        )
        self.assertAlmostEqual(slashed, 0.0)

        # cumulative_realized_loss should still be updated
        tracking = self._get_slash_tracking(synthetic_hotkey)
        self.assertAlmostEqual(tracking["cumulative_realized_loss"], max_slash + 5_000.0)
        self.assertAlmostEqual(tracking["cumulative_slashed"], max_slash)

    def test_slash_no_account_size_returns_zero(self):
        """Test that slashing returns 0 when account has no size (max_slash=0)."""
        # Register entity but DON'T set up account size properly
        self.entity_client.register_entity(entity_hotkey=self.ENTITY_HOTKEY)
        # Create subaccount but with a hotkey that has no account size in miner_account
        # The synthetic hotkey won't have a miner account size
        synthetic_hotkey = f"{self.ENTITY_HOTKEY}_999"

        self._set_collateral_cache(self.ENTITY_HOTKEY, 100.0)

        slashed = self.entity_collateral_client.slash_on_realized_loss(
            self.ENTITY_HOTKEY, synthetic_hotkey, 5_000.0
        )
        self.assertAlmostEqual(slashed, 0.0)

    def test_slash_collateral_cache_decremented(self):
        """Test that collateral cache (theta) is decremented after successful slash."""
        entity_hotkey, synthetic_hotkey, _ = self._register_entity_with_subaccount(
            account_size=100_000
        )
        self._set_collateral_cache(entity_hotkey, 5000.0)  # 5000 theta

        # Slash $5,000 → decrement by 5000 / MARGIN_CPT(46.67) ≈ 107.143 theta
        self.entity_collateral_client.slash_on_realized_loss(
            entity_hotkey, synthetic_hotkey, 5_000.0
        )

        from vali_objects.vali_config import ValiConfig
        expected_cache = 5000.0 - (5_000.0 / ValiConfig.MARGIN_CPT)
        cached = self.entity_collateral_client.get_cached_collateral(entity_hotkey)
        self.assertAlmostEqual(cached, expected_cache)

    def test_slash_independent_per_subaccount(self):
        """Test that slash tracking is independent per subaccount."""
        # Register entity with two subaccounts
        self.entity_client.register_entity(entity_hotkey=self.ENTITY_HOTKEY)
        _, sa_info_1, _ = self.entity_client.create_subaccount(
            self.ENTITY_HOTKEY, account_size=100_000, asset_class="crypto"
        )
        _, sa_info_2, _ = self.entity_client.create_subaccount(
            self.ENTITY_HOTKEY, account_size=100_000, asset_class="crypto"
        )
        synthetic_1 = sa_info_1['synthetic_hotkey']
        synthetic_2 = sa_info_2['synthetic_hotkey']

        # Set funded bucket so slash checks proceed
        now_ms = TimeUtil.now_in_millis()
        self.challenge_period_client.set_miner_bucket(synthetic_1, MinerBucket.SUBACCOUNT_FUNDED, now_ms)
        self.challenge_period_client.set_miner_bucket(synthetic_2, MinerBucket.SUBACCOUNT_FUNDED, now_ms)

        self._set_collateral_cache(self.ENTITY_HOTKEY, 200.0)  # 200 theta

        # Slash subaccount 1
        slashed_1 = self.entity_collateral_client.slash_on_realized_loss(
            self.ENTITY_HOTKEY, synthetic_1, 5_000.0
        )
        self.assertAlmostEqual(slashed_1, 5_000.0)

        # Slash subaccount 2 independently
        slashed_2 = self.entity_collateral_client.slash_on_realized_loss(
            self.ENTITY_HOTKEY, synthetic_2, 3_000.0
        )
        self.assertAlmostEqual(slashed_2, 3_000.0)

        # Verify independent tracking
        tracking_1 = self._get_slash_tracking(synthetic_1)
        tracking_2 = self._get_slash_tracking(synthetic_2)
        self.assertAlmostEqual(tracking_1["cumulative_realized_loss"], 5_000.0)
        self.assertAlmostEqual(tracking_2["cumulative_realized_loss"], 3_000.0)

    def test_slash_cumulative_loss_tracked_even_when_no_new_slash(self):
        """Test that cumulative_realized_loss is always updated, even when already at slash cap."""
        entity_hotkey, synthetic_hotkey, _ = self._register_entity_with_subaccount(
            account_size=100_000
        )
        self._set_collateral_cache(entity_hotkey, 100.0)

        # Pre-fill: already at cap (max_slash = $100K * MDD%)
        max_slash = self.max_slash_100k
        self._set_slash_tracking(synthetic_hotkey, max_slash, max_slash)

        # Another loss of $3K → no slash, but loss tracked
        slashed = self.entity_collateral_client.slash_on_realized_loss(
            entity_hotkey, synthetic_hotkey, 3_000.0
        )
        self.assertAlmostEqual(slashed, 0.0)

        tracking = self._get_slash_tracking(synthetic_hotkey)
        self.assertAlmostEqual(tracking["cumulative_realized_loss"], max_slash + 3_000.0)
        self.assertAlmostEqual(tracking["cumulative_slashed"], max_slash)

    # ==================== Cumulative Slashed Query Tests ====================

    def test_get_cumulative_slashed_zero_for_unknown(self):
        """Test that get_cumulative_slashed returns 0 for unknown hotkey."""
        result = self.entity_collateral_client.get_cumulative_slashed("unknown_hotkey_0")
        self.assertAlmostEqual(result, 0.0)

    def test_get_cumulative_slashed_returns_tracked_value(self):
        """Test that get_cumulative_slashed returns the tracked value."""
        self._set_slash_tracking("test_hotkey_0", 5000.0, 3000.0)

        result = self.entity_collateral_client.get_cumulative_slashed("test_hotkey_0")
        self.assertAlmostEqual(result, 3000.0)

    # ==================== Max Slash Tests ====================

    def test_get_max_slash_returns_account_size_times_mdd(self):
        """Test that max_slash = account_size * MDD%."""
        _, synthetic_hotkey, _ = self._register_entity_with_subaccount(
            account_size=100_000
        )

        max_slash = self.entity_collateral_client.get_max_slash(synthetic_hotkey)
        expected = 100_000 * self.mdd_percent
        self.assertAlmostEqual(max_slash, expected)

    def test_get_max_slash_zero_for_unknown(self):
        """Test that max_slash returns 0 for unknown hotkey (no account)."""
        result = self.entity_collateral_client.get_max_slash("unknown_hotkey_0")
        self.assertAlmostEqual(result, 0.0)

    def test_get_max_slash_uses_the_pro_threshold_for_a_pro_account(self):
        """A pro account is slashable up to the pro threshold, which the manager resolves from
        the bucket even though the caller passes none."""
        _, synthetic_hotkey, _ = self._register_entity_with_subaccount(account_size=100_000)
        self._set_bucket(synthetic_hotkey, MinerBucket.PRO_FUNDED)

        max_slash = self.entity_collateral_client.get_max_slash(synthetic_hotkey)

        self.assertAlmostEqual(max_slash, 100_000 * ValiConfig.PRO_FUNDED_INTRADAY_DRAWDOWN_THRESHOLD)

    # ==================== Pro Promotion Fee Tests ====================

    def test_pro_promotion_charges_for_the_size_granted_above_the_standard_account(self):
        """Promotion bills the drawdown premium plus registration's rate on the granted size."""
        entity_hotkey, synthetic_hotkey, _ = self._register_entity_with_subaccount(account_size=100_000)
        self._set_collateral_cache(entity_hotkey, 1_000.0)

        success, message = self.entity_client.apply_bucket_account_size(
            synthetic_hotkey, MinerBucket.PRO_FUNDED, 1_000_000
        )
        self.assertTrue(success, message)

        expected_fee = self._expected_promotion_fee(1_000_000, 100_000)  # 250 - 50 theta
        subaccount = self.entity_client.get_subaccount_info_for_synthetic(synthetic_hotkey)
        self.assertAlmostEqual(subaccount["pro_fee_theta"], expected_fee)
        self.assertAlmostEqual(subaccount["pro_fee_theta_pending"], expected_fee)
        self.assertAlmostEqual(subaccount["account_size"], 1_000_000)

        # The fee is reserved against the cache until the daemon slashes it on-chain
        self.assertAlmostEqual(
            self.entity_collateral_client.get_cached_collateral(entity_hotkey), 1_000.0 - expected_fee
        )

    def test_pro_promotion_is_rejected_when_the_entity_cannot_cover_the_fee(self):
        """A promotion the entity cannot pay for leaves the account on its standard size."""
        entity_hotkey, synthetic_hotkey, _ = self._register_entity_with_subaccount(account_size=100_000)
        self._set_collateral_cache(entity_hotkey, 10.0)  # 200 theta owed: 1M / 4,000 - 100K / 2,000

        success, message = self.entity_client.apply_bucket_account_size(
            synthetic_hotkey, MinerBucket.PRO_FUNDED, 1_000_000
        )

        self.assertFalse(success)
        self.assertIn("Insufficient collateral", message)
        subaccount = self.entity_client.get_subaccount_info_for_synthetic(synthetic_hotkey)
        self.assertAlmostEqual(subaccount["account_size"], 100_000)
        self.assertAlmostEqual(subaccount["pro_fee_theta"], 0.0)
        self.assertAlmostEqual(self.entity_collateral_client.get_cached_collateral(entity_hotkey), 10.0)

    def test_pro_promotion_charges_only_the_increase_over_a_size_already_paid_for(self):
        """Stepping a pro account up bills the difference; re-entering at the same size is free."""
        entity_hotkey, synthetic_hotkey, _ = self._register_entity_with_subaccount(account_size=100_000)
        self._set_collateral_cache(entity_hotkey, 1_000.0)

        self.assertTrue(self.entity_client.apply_bucket_account_size(
            synthetic_hotkey, MinerBucket.PRO_FUNDED, 500_000)[0])
        first_fee = self._expected_promotion_fee(500_000, 100_000)  # 125 - 50 theta

        # Back to standard, then up to a larger pro account
        self.assertTrue(self.entity_client.apply_bucket_account_size(
            synthetic_hotkey, MinerBucket.SUBACCOUNT_FUNDED)[0])
        self.assertTrue(self.entity_client.apply_bucket_account_size(
            synthetic_hotkey, MinerBucket.PRO_FUNDED, 1_000_000)[0])

        total_fee = self._expected_promotion_fee(1_000_000, 100_000)  # 250 - 50 theta
        subaccount = self.entity_client.get_subaccount_info_for_synthetic(synthetic_hotkey)
        self.assertAlmostEqual(subaccount["pro_fee_theta"], total_fee)
        self.assertAlmostEqual(subaccount["pro_fee_theta_pending"], total_fee)
        self.assertAlmostEqual(
            self.entity_collateral_client.get_cached_collateral(entity_hotkey), 1_000.0 - total_fee
        )
        self.assertLess(first_fee, total_fee)

    def test_re_entering_the_pro_track_at_the_same_size_is_free(self):
        """A demotion and re-promotion at a size already paid for costs nothing extra."""
        entity_hotkey, synthetic_hotkey, _ = self._register_entity_with_subaccount(account_size=100_000)
        self._set_collateral_cache(entity_hotkey, 1_000.0)

        self.assertTrue(self.entity_client.apply_bucket_account_size(
            synthetic_hotkey, MinerBucket.PRO_FUNDED, 1_000_000)[0])
        balance_after_first = self.entity_collateral_client.get_cached_collateral(entity_hotkey)

        self.assertTrue(self.entity_client.apply_bucket_account_size(
            synthetic_hotkey, MinerBucket.SUBACCOUNT_FUNDED)[0])
        self.assertTrue(self.entity_client.apply_bucket_account_size(
            synthetic_hotkey, MinerBucket.PRO_FUNDED, 1_000_000)[0])

        self.assertAlmostEqual(
            self.entity_collateral_client.get_cached_collateral(entity_hotkey), balance_after_first
        )

    def test_the_transition_bucket_is_not_charged(self):
        """PRO_CHALLENGE_TRANSITION still trades the standard account, so nothing is billed yet."""
        entity_hotkey, synthetic_hotkey, _ = self._register_entity_with_subaccount(account_size=100_000)
        self._set_collateral_cache(entity_hotkey, 1_000.0)

        success, message = self.entity_client.apply_bucket_account_size(
            synthetic_hotkey, MinerBucket.PRO_CHALLENGE_TRANSITION, 1_000_000
        )

        self.assertTrue(success, message)
        subaccount = self.entity_client.get_subaccount_info_for_synthetic(synthetic_hotkey)
        self.assertAlmostEqual(subaccount["account_size"], 100_000)
        self.assertAlmostEqual(subaccount["pro_account_size"], 1_000_000)
        self.assertAlmostEqual(subaccount["pro_fee_theta"], 0.0)
        self.assertAlmostEqual(self.entity_collateral_client.get_cached_collateral(entity_hotkey), 1_000.0)

    def test_a_rolled_back_promotion_gives_the_fee_back(self):
        """A bucket move that fails after the resize must not leave the entity paying for it."""
        entity_hotkey, synthetic_hotkey, _ = self._register_entity_with_subaccount(account_size=100_000)
        self._set_collateral_cache(entity_hotkey, 1_000.0)

        snapshot = self.entity_client.snapshot_bucket_account_size(synthetic_hotkey)
        self.assertTrue(self.entity_client.apply_bucket_account_size(
            synthetic_hotkey, MinerBucket.PRO_FUNDED, 1_000_000)[0])

        restored, message = self.entity_client.restore_bucket_account_size(synthetic_hotkey, snapshot)

        self.assertTrue(restored, message)
        subaccount = self.entity_client.get_subaccount_info_for_synthetic(synthetic_hotkey)
        self.assertAlmostEqual(subaccount["account_size"], 100_000)
        self.assertAlmostEqual(subaccount["pro_fee_theta"], 0.0)
        self.assertAlmostEqual(subaccount["pro_fee_theta_pending"], 0.0)
        self.assertAlmostEqual(self.entity_collateral_client.get_cached_collateral(entity_hotkey), 1_000.0)

    def test_a_rollback_cannot_refund_a_fee_already_slashed_on_chain(self):
        """Once the daemon has taken the theta it is gone, and the fee stays assessed."""
        entity_hotkey, synthetic_hotkey, _ = self._register_entity_with_subaccount(account_size=100_000)
        self._set_collateral_cache(entity_hotkey, 1_000.0)

        snapshot = self.entity_client.snapshot_bucket_account_size(synthetic_hotkey)
        self.assertTrue(self.entity_client.apply_bucket_account_size(
            synthetic_hotkey, MinerBucket.PRO_FUNDED, 1_000_000)[0])
        fee = self._expected_promotion_fee(1_000_000, 100_000)

        # The daemon settles the fee on-chain before the rollback runs
        _, subaccount_id = synthetic_hotkey.rsplit("_", 1)
        self.entity_client.set_pro_fee_pending(entity_hotkey, int(subaccount_id), 0.0)

        self.assertTrue(self.entity_client.restore_bucket_account_size(synthetic_hotkey, snapshot)[0])

        subaccount = self.entity_client.get_subaccount_info_for_synthetic(synthetic_hotkey)
        self.assertAlmostEqual(subaccount["pro_fee_theta"], fee)
        self.assertAlmostEqual(subaccount["pro_fee_theta_pending"], 0.0)
        self.assertAlmostEqual(
            self.entity_collateral_client.get_cached_collateral(entity_hotkey), 1_000.0 - fee
        )

    def test_collateral_exempt_subaccounts_stay_exempt_on_the_pro_track(self):
        """A subaccount that paid no registration fee pays no promotion fee either."""
        self.entity_client.register_entity(entity_hotkey=self.ENTITY_HOTKEY)
        _, sa_info, _ = self.entity_client.create_subaccount(
            self.ENTITY_HOTKEY, account_size=100_000, asset_class="crypto", collateral_exempt=True
        )
        synthetic_hotkey = sa_info["synthetic_hotkey"]
        self._set_collateral_cache(self.ENTITY_HOTKEY, 1.0)

        success, message = self.entity_client.apply_bucket_account_size(
            synthetic_hotkey, MinerBucket.PRO_FUNDED, 1_000_000
        )

        self.assertTrue(success, message)
        subaccount = self.entity_client.get_subaccount_info_for_synthetic(synthetic_hotkey)
        self.assertAlmostEqual(subaccount["account_size"], 1_000_000)
        self.assertAlmostEqual(subaccount["pro_fee_theta"], 0.0)
        self.assertAlmostEqual(self.entity_collateral_client.get_cached_collateral(self.ENTITY_HOTKEY), 1.0)

    # ==================== Slash Tracking Persistence Tests ====================

    def test_slash_tracking_disk_persistence(self):
        """Test that slash tracking is persisted to disk after slashing."""
        entity_hotkey, synthetic_hotkey, _ = self._register_entity_with_subaccount(
            account_size=100_000
        )
        self._set_collateral_cache(entity_hotkey, 100.0)

        # Slash to create tracking data
        self.entity_collateral_client.slash_on_realized_loss(
            entity_hotkey, synthetic_hotkey, 5_000.0
        )

        # Verify tracking persisted (via RPC query — data was saved to disk by slash).
        # cumulative_slashed stays 0 until process_pending_slashes commits on-chain.
        tracking = self._get_slash_tracking(synthetic_hotkey)
        self.assertIsNotNone(tracking)
        self.assertAlmostEqual(tracking["cumulative_realized_loss"], 5_000.0)
        self.assertAlmostEqual(tracking["cumulative_slashed"], 0.0)

    def test_slash_tracking_legacy_format_migration(self):
        """Test that legacy format (hotkey -> float) is migrated correctly on load."""
        from vali_objects.utils.entity_collateral.entity_collateral_manager import EntityCollateralManager
        from vali_objects.utils.vali_bkp_utils import ValiBkpUtils

        # Create a temporary manager to test disk loading directly (LOCAL mode, no server)
        mgr = EntityCollateralManager(running_unit_tests=True)

        # Write legacy format to disk
        legacy_data = {
            "entity_alpha_0": 3000.0,
            "entity_beta_0": 7000.0
        }
        ValiBkpUtils.write_file(mgr._slash_file, legacy_data)

        # Load and verify migration
        loaded = mgr._load_slash_tracking_from_disk()

        self.assertIn("entity_alpha_0", loaded)
        self.assertAlmostEqual(loaded["entity_alpha_0"]["cumulative_realized_loss"], 3000.0)
        self.assertAlmostEqual(loaded["entity_alpha_0"]["cumulative_slashed"], 3000.0)

        self.assertIn("entity_beta_0", loaded)
        self.assertAlmostEqual(loaded["entity_beta_0"]["cumulative_realized_loss"], 7000.0)
        self.assertAlmostEqual(loaded["entity_beta_0"]["cumulative_slashed"], 7000.0)

    def test_slash_tracking_new_format_loads_correctly(self):
        """Test that new format loads correctly."""
        from vali_objects.utils.entity_collateral.entity_collateral_manager import EntityCollateralManager
        from vali_objects.utils.vali_bkp_utils import ValiBkpUtils

        mgr = EntityCollateralManager(running_unit_tests=True)

        # Write new format to disk
        new_data = {
            "entity_alpha_0": {
                "cumulative_realized_loss": 15000.0,
                "cumulative_slashed": 10000.0
            }
        }
        ValiBkpUtils.write_file(mgr._slash_file, new_data)

        # Load and verify
        loaded = mgr._load_slash_tracking_from_disk()

        self.assertIn("entity_alpha_0", loaded)
        self.assertAlmostEqual(loaded["entity_alpha_0"]["cumulative_realized_loss"], 15000.0)
        self.assertAlmostEqual(loaded["entity_alpha_0"]["cumulative_slashed"], 10000.0)

    # ==================== Required Collateral Calculation Tests ====================

    def test_compute_entity_required_collateral_zero_with_no_subaccounts(self):
        """Test required collateral is 0 for entity with no subaccounts."""
        self.entity_client.register_entity(entity_hotkey=self.ENTITY_HOTKEY)

        required = self.entity_collateral_client.compute_entity_required_collateral(self.ENTITY_HOTKEY)
        self.assertAlmostEqual(required, 0.0)

    def test_compute_entity_required_collateral_zero_for_unknown_entity(self):
        """Test required collateral is 0 for unknown entity."""
        required = self.entity_collateral_client.compute_entity_required_collateral("unknown_entity")
        self.assertAlmostEqual(required, 0.0)

    # ==================== Integration: Slashing Reduces Collateral Available for Gating ====================

    def test_slashing_reduces_available_collateral_for_gating(self):
        """Test that slashing reduces available collateral, potentially blocking new orders."""
        entity_hotkey, synthetic_hotkey, _ = self._register_entity_with_subaccount(
            account_size=100_000
        )

        # Entity has 5000 theta. $1K order delta: min(1K, max_slash) / 46.67 = 21.43 theta. 5000 > 21.43 → allowed.
        self._set_collateral_cache(entity_hotkey, 5000.0)

        allowed, _ = self.entity_collateral_client.can_open_position(
            entity_hotkey, synthetic_hotkey, 1_000.0
        )
        self.assertTrue(allowed)

        # Slash $5K → cache decremented by 5000 / MARGIN_CPT(46.67) ≈ 107.143 theta
        self.entity_collateral_client.slash_on_realized_loss(
            entity_hotkey, synthetic_hotkey, 5_000.0
        )

        from vali_objects.vali_config import ValiConfig
        expected_cache = 5000.0 - (5_000.0 / ValiConfig.MARGIN_CPT)
        cached = self.entity_collateral_client.get_cached_collateral(entity_hotkey)
        self.assertAlmostEqual(cached, expected_cache)

    # ==================== Edge Cases ====================

    def test_slash_very_small_loss(self):
        """Test slashing with a very small loss amount."""
        entity_hotkey, synthetic_hotkey, _ = self._register_entity_with_subaccount(
            account_size=100_000
        )
        self._set_collateral_cache(entity_hotkey, 100.0)

        slashed = self.entity_collateral_client.slash_on_realized_loss(
            entity_hotkey, synthetic_hotkey, 0.01
        )
        self.assertAlmostEqual(slashed, 0.01)

    def test_slash_exact_max_slash_amount(self):
        """Test slashing exactly the max_slash amount."""
        entity_hotkey, synthetic_hotkey, _ = self._register_entity_with_subaccount(
            account_size=100_000
        )
        self._set_collateral_cache(entity_hotkey, 100.0)

        # loss exactly max_slash
        max_slash = self.max_slash_100k
        slashed = self.entity_collateral_client.slash_on_realized_loss(
            entity_hotkey, synthetic_hotkey, max_slash
        )
        self.assertAlmostEqual(slashed, max_slash)

        # cumulative_realized_loss = max_slash; cumulative_slashed stays 0 until process_pending_slashes
        tracking = self._get_slash_tracking(synthetic_hotkey)
        self.assertAlmostEqual(tracking["cumulative_realized_loss"], max_slash)
        self.assertAlmostEqual(tracking["cumulative_slashed"], 0.0)

    def test_slash_loss_exceeds_max_slash_single_trade(self):
        """Test that a single trade loss exceeding max_slash is capped."""
        entity_hotkey, synthetic_hotkey, _ = self._register_entity_with_subaccount(
            account_size=100_000
        )
        self._set_collateral_cache(entity_hotkey, 100.0)

        # loss = $50K >> max_slash → only slash max_slash
        max_slash = self.max_slash_100k
        slashed = self.entity_collateral_client.slash_on_realized_loss(
            entity_hotkey, synthetic_hotkey, 50_000.0
        )
        self.assertAlmostEqual(slashed, max_slash)

        tracking = self._get_slash_tracking(synthetic_hotkey)
        self.assertAlmostEqual(tracking["cumulative_realized_loss"], 50_000.0)
        self.assertAlmostEqual(tracking["cumulative_slashed"], 0.0)

    def test_sequential_slashes_track_cumulative_loss_correctly(self):
        """Test a sequence of losses accumulates correctly in tracking."""
        entity_hotkey, synthetic_hotkey, _ = self._register_entity_with_subaccount(
            account_size=100_000
        )
        self._set_collateral_cache(entity_hotkey, 100.0)

        # Each call returns total pending slash (min(cumulative_loss, max_slash) - cumulative_slashed).
        # Since cumulative_slashed stays 0 until process_pending_slashes, each return is
        # the running cumulative loss capped at max_slash.
        max_slash = self.max_slash_100k
        losses = [1_000, 2_000, 3_000, 4_000, 5_000]
        last_slash = 0.0
        for loss in losses:
            last_slash = self.entity_collateral_client.slash_on_realized_loss(
                entity_hotkey, synthetic_hotkey, float(loss)
            )

        # Total losses = $15K > max_slash → last call returns the cap
        self.assertAlmostEqual(last_slash, min(15_000.0, max_slash))

        # All losses are tracked; cumulative_slashed stays 0 until process_pending_slashes
        tracking = self._get_slash_tracking(synthetic_hotkey)
        self.assertAlmostEqual(tracking["cumulative_realized_loss"], 15_000.0)
        self.assertAlmostEqual(tracking["cumulative_slashed"], 0.0)

    # ==================== DebtLedgerManager Wiring Tests ====================

    def test_debt_ledger_manager_has_entity_collateral_client(self):
        """Test that DebtLedgerManager creates an EntityCollateralClient.

        Entity collateral is non-blocking: orders are no longer gated on it in
        MarketOrderManager. The requirement is enforced as an emissions penalty on the
        entity debt ledger instead, so the client lives on DebtLedgerManager.
        """
        from vali_objects.vali_dataclasses.ledger.debt.debt_ledger_manager import DebtLedgerManager
        import inspect
        init_source = inspect.getsource(DebtLedgerManager.__init__)
        self.assertIn("EntityCollateralClient", init_source)
        self.assertIn("_entity_collateral_client", init_source)

    def test_debt_ledger_manager_applies_entity_collateral_penalty(self):
        """Test that entity ledger aggregation penalizes under-collateralized entities."""
        from vali_objects.vali_dataclasses.ledger.debt.debt_ledger_manager import DebtLedgerManager
        import inspect
        source = inspect.getsource(DebtLedgerManager.aggregate_entity_debt_ledgers)
        self.assertIn("_entity_collateral_client", source)
        self.assertIn("compute_entity_required_collateral", source)
        self.assertIn("get_cached_collateral", source)
        self.assertIn("entity_collateral_penalty", source)

    # ==================== EliminationManager Wiring Tests ====================

    def test_a_real_elimination_leaves_its_slash_owed(self):
        """Through the servers: the slash the elimination queued is still owed once the bucket is ELIMINATED."""
        entity_hotkey, synthetic_hotkey, info = self._register_entity_with_subaccount()
        self.entity_client.set_reg_fee_time(entity_hotkey, info["subaccount_id"], TimeUtil.now_in_millis())
        self.assertAlmostEqual(self.entity_collateral_client.compute_entity_required_collateral(
            entity_hotkey, include_pending=True), 0.0)

        self.orchestrator.get_client('elimination').append_elimination_row(
            synthetic_hotkey, EliminationReason.FAILED_FUNDED_PERIOD_INTRADAY_DRAWDOWN, elimination_drawdown_pct=5.0)
        self.challenge_period_client.set_miner_bucket(
            synthetic_hotkey, MinerBucket.ELIMINATED, TimeUtil.now_in_millis())

        self.assertAlmostEqual(self.entity_collateral_client.compute_entity_required_collateral(
            entity_hotkey, include_pending=True), ValiConfig.margin_theta(self.max_slash_100k))

    def test_a_real_promotion_leaves_the_loss_it_closed_owed(self):
        """Through the servers: the loss a promotion realizes stays owed once its position is archived, and a loss on
        the new account comes on top of it, at the Grow multiplier."""
        entity_hotkey, synthetic_hotkey, info = self._register_entity_with_subaccount()
        self.entity_client.set_reg_fee_time(entity_hotkey, info["subaccount_id"], TimeUtil.now_in_millis())
        self._set_collateral_cache(entity_hotkey, 1_000.0)

        def open_losing(loss):
            now_ms = TimeUtil.now_in_millis()
            position = Position(miner_hotkey=synthetic_hotkey, position_uuid=f"loses {loss}", open_ms=now_ms,
                                trade_pair=TradePair.BTCUSDC, position_type=OrderType.LONG, account_size=100_000)
            quote = PriceSource(start_ms=now_ms, bid=60_000.0 - loss, ask=60_000.0 - loss)
            position.add_order(Order(price=60_000.0, processed_ms=now_ms, order_uuid=f"order {loss}", quantity=1.0,
                                     trade_pair=TradePair.BTCUSDC, order_type=OrderType.LONG, leverage=0.6,
                                     value=60_000.0, quote_usd_rate=1.0, price_sources=[quote]))
            self.position_client.save_miner_position(position)

        def owed():
            return self.entity_collateral_client.compute_entity_required_collateral(entity_hotkey, include_pending=True)

        open_losing(1_000.0)
        now_ms = TimeUtil.now_in_millis()
        for time_ms, pro_size in ((now_ms, 500_000), (now_ms + 1, None)):  # the transition, then Grow
            moved, message = self.challenge_period_client.promote_subaccount(synthetic_hotkey, time_ms, pro_size)
            self.assertTrue(moved, message)
        self.assertEqual(self.position_client.get_positions_for_one_hotkey(synthetic_hotkey), [])
        promotion = self._expected_promotion_fee(500_000, 100_000)
        self.assertAlmostEqual(owed(), promotion + ValiConfig.margin_theta(1_000.0))

        open_losing(400.0)
        self.position_client.close_all_positions(
            synthetic_hotkey, TimeUtil.now_in_millis(), OrderSource.SUBACCOUNT_PROMOTION)
        self.assertAlmostEqual(owed(), promotion + ValiConfig.margin_theta(1_000.0) + ValiConfig.margin_theta(
            400.0, multiplier=ValiConfig.grow_payout_multiplier()))
        self.position_client.wipe_hotkey(synthetic_hotkey, wipe_positions=True)

    def test_elimination_manager_has_entity_collateral_client(self):
        """Test that EliminationManager creates an EntityCollateralClient."""

        # Access the elimination server's manager through the orchestrator
        elim_server = self.orchestrator._servers.get('elimination')
        if elim_server is None:
            self.skipTest("Elimination server not accessible in this mode")

        # In testing mode, the server handle is the process handle, not the manager directly.
        # Instead, verify the import works and the client exists by checking the elimination manager class
        from vali_objects.utils.elimination.elimination_manager import EliminationManager
        import inspect
        init_source = inspect.getsource(EliminationManager.__init__)
        self.assertIn("EntityCollateralClient", init_source)
        self.assertIn("_entity_collateral_client", init_source)

    # ==================== ValidatorContractManager Wiring Tests ====================

    def test_validator_contract_manager_has_entity_client(self):
        """Test that ValidatorContractManager imports EntityClient for withdrawal blocking."""
        from vali_objects.contract.validator_contract_manager import ValidatorContractManager
        import inspect
        source = inspect.getsource(ValidatorContractManager.__init__)
        self.assertIn("EntityClient", source)
        self.assertIn("_entity_client", source)

    def test_validator_contract_manager_withdrawal_blocking_code_exists(self):
        """Test that the withdrawal path blocks withdrawals that break entity collateral.

        The blocking checks were refactored out of process_withdrawal_request and now
        live in query_withdrawal_request; process_withdrawal_request must run them and
        bail out before withdrawing anything on-chain.
        """
        from vali_objects.contract.validator_contract_manager import ValidatorContractManager
        import inspect

        process_source = inspect.getsource(ValidatorContractManager.process_withdrawal_request)
        self.assertIn("query_withdrawal_request", process_source)
        self.assertIn('if not query_result["successfully_processed"]', process_source)
        self.assertIn("return query_result", process_source)

        query_source = inspect.getsource(ValidatorContractManager.query_withdrawal_request)
        # Withdrawal may not drop the entity below the collateral its subaccounts require
        self.assertIn("compute_entity_required_collateral", query_source)
        self.assertIn("required_min_theta", query_source)
        # ...and open positions block the withdrawal outright
        self.assertIn("is_open_position", query_source)

    def test_a_withdrawal_leaves_a_registration_fee_still_to_be_slashed(self):
        """Through the servers: the fee is owed until it is marked as slashed."""
        entity_hotkey, _, subaccount = self._register_entity_with_subaccount()
        fee = subaccount["reg_fee_theta"]
        required = self.entity_collateral_client.compute_entity_required_collateral
        self.assertAlmostEqual(required(entity_hotkey), 0.0)
        self.assertAlmostEqual(required(entity_hotkey, include_pending=True), fee)

        self.addCleanup(self.contract_client.clear_test_collateral_balances)
        self.contract_client.set_test_collateral_balance(entity_hotkey, int((fee + 10) * 10 ** 9))
        refused = self.contract_client.query_withdrawal_request(10.01, entity_hotkey)
        self.assertFalse(refused["successfully_processed"])
        self.assertIn(f"{fee:.2f} theta required", refused["error_message"])
        self.assertTrue(self.contract_client.query_withdrawal_request(10.0, entity_hotkey)["successfully_processed"])

        self.entity_client.set_reg_fee_time(entity_hotkey, subaccount["subaccount_id"], 1)
        self.assertTrue(self.contract_client.query_withdrawal_request(fee + 10, entity_hotkey)["successfully_processed"])

    def test_a_fee_held_is_owed_until_it_is_released(self):
        """Through the server."""
        entity_hotkey, _, subaccount = self._register_entity_with_subaccount()
        fee = subaccount["reg_fee_theta"]
        required = self.entity_collateral_client.compute_entity_required_collateral
        self.assertIsNone(self.entity_collateral_client.hold_collateral(entity_hotkey, 0.0))
        hold = self.entity_collateral_client.hold_collateral(entity_hotkey, 7.0)
        self.assertAlmostEqual(required(entity_hotkey, include_pending=True), fee + 7.0)
        self.assertAlmostEqual(required(entity_hotkey), 0.0)
        self.entity_collateral_client.release_collateral(hold)
        self.assertAlmostEqual(required(entity_hotkey, include_pending=True), fee)

    # ==================== Validator.py Wiring Tests ====================

    def test_validator_py_retrieves_entity_collateral_client(self):
        """Test that validator.py has the entity_collateral_client retrieval line."""
        # Read the validator module source to verify wiring
        with open("neurons/validator.py", "r") as f:
            source = f.read()
        self.assertIn("entity_collateral_client", source)
        self.assertIn("EntityCollateralClient()", source)

    def test_validator_py_starts_entity_collateral_daemon(self):
        """Test that validator.py starts entity_collateral daemon."""
        with open("neurons/validator.py", "r") as f:
            source = f.read()
        self.assertIn("'entity_collateral'", source)


class TestEntityCollateralBucketThresholds(unittest.TestCase):
    """
    Direct tests of the manager's bucket-driven slash ceiling.

    The orchestrator tests above run the manager in its own process, so they cannot vary the
    thresholds. These drive the manager in-process with stubbed clients, which is the only way
    to prove a pro account is sized off the pro threshold rather than the standard one while
    the two are configured to the same number.
    """

    PRO_MDD = 0.20

    def setUp(self):
        from vali_objects.utils.entity_collateral.entity_collateral_manager import EntityCollateralManager

        self.manager = EntityCollateralManager(
            running_unit_tests=True, connection_mode=RPCConnectionMode.LOCAL
        )
        self.manager._miner_account_client = MagicMock()
        self.manager._miner_account_client.get_miner_account_size.return_value = 100_000
        self.manager._challenge_period_client = MagicMock()
        self.manager._challenge_period_client.get_miner_bucket.return_value = MinerBucket.PRO_FUNDED
        self.manager._position_client = MagicMock()
        self.manager._position_client.get_positions_for_one_hotkey.return_value = []
        self.manager._entity_client = MagicMock()

    def _with_pro_threshold(self):
        return patch.object(ValiConfig, "PRO_FUNDED_INTRADAY_DRAWDOWN_THRESHOLD", self.PRO_MDD)

    def test_max_slash_resolves_the_bucket_when_the_caller_passes_none(self):
        with self._with_pro_threshold():
            self.assertAlmostEqual(self.manager.get_max_slash("entity_0"), 100_000 * self.PRO_MDD)

    def test_max_slash_trusts_the_bucket_it_is_given(self):
        """A passed bucket is used as-is, with no lookup of its own."""
        with self._with_pro_threshold():
            max_slash = self.manager.get_max_slash("entity_0", MinerBucket.SUBACCOUNT_FUNDED)

        self.assertAlmostEqual(max_slash, 100_000 * ValiConfig.FUNDED_INTRADAY_DRAWDOWN_THRESHOLD)
        self.manager._challenge_period_client.get_miner_bucket.assert_not_called()

    def test_max_slash_falls_back_for_a_bucket_with_no_drawdown_rule(self):
        """The entity hotkey itself never trades, so it has no threshold to read."""
        max_slash = self.manager.get_max_slash("entity_0", MinerBucket.ENTITY)
        self.assertAlmostEqual(max_slash, 100_000 * ValiConfig.FUNDED_INTRADAY_DRAWDOWN_THRESHOLD)

    def test_max_slash_zero_without_an_account_size(self):
        self.manager._miner_account_client.get_miner_account_size.return_value = None
        self.assertAlmostEqual(self.manager.get_max_slash("entity_0"), 0.0)

    def test_margin_requirement_caps_at_the_pro_slash_ceiling(self):
        """A pro account with a position larger than its slash ceiling margins at the ceiling."""
        self.manager._position_client.get_positions_for_one_hotkey.return_value = [
            SimpleNamespace(net_value=500_000.0)
        ]

        with self._with_pro_threshold():
            margin = self.manager.compute_subaccount_margin_requirement("entity_0", MinerBucket.PRO_FUNDED)

        self.assertAlmostEqual(margin, 100_000 * self.PRO_MDD)

    def test_margin_requirement_falls_back_to_the_position_value(self):
        """Below the slash ceiling the position value is what has to be collateralized."""
        self.manager._position_client.get_positions_for_one_hotkey.return_value = [
            SimpleNamespace(net_value=1_000.0)
        ]

        with self._with_pro_threshold():
            margin = self.manager.compute_subaccount_margin_requirement("entity_0", MinerBucket.PRO_FUNDED)

        self.assertAlmostEqual(margin, 1_000.0)

    def _promoted_from_standard(self, standard_account_size=100_000, pro_account_size=1_000_000):
        """A subaccount trading a pro account it was promoted onto from a standard one."""
        self.manager._miner_account_client.get_miner_account_size.return_value = pro_account_size
        self.manager._entity_client.get_subaccount_info_for_synthetic.return_value = {
            "synthetic_hotkey": "entity_0",
            "standard_account_size": standard_account_size,
            "pro_account_size": pro_account_size,
        }

    def test_pro_challenge_from_standard_is_exposed_at_the_standard_size(self):
        """The pro challenge trades the pro account but is paid as though it were still on the
        standard one, so the entity stays exposed to the standard account it collateralized."""
        self._promoted_from_standard()

        max_slash = self.manager.get_max_slash("entity_0", MinerBucket.PRO_CHALLENGE_FROM_STANDARD)

        self.assertAlmostEqual(max_slash, 100_000 * ValiConfig.PRO_CHALLENGE_INTRADAY_DRAWDOWN_THRESHOLD)

    def test_pro_funded_is_exposed_at_the_pro_size(self):
        """Only a funded pro account is charged against the size it was granted."""
        self._promoted_from_standard()

        max_slash = self.manager.get_max_slash("entity_0", MinerBucket.PRO_FUNDED)

        self.assertAlmostEqual(max_slash, 1_000_000 * ValiConfig.PRO_FUNDED_INTRADAY_DRAWDOWN_THRESHOLD)
        self.manager._entity_client.get_subaccount_info_for_synthetic.assert_not_called()

    def test_margin_requirement_steps_up_only_on_promotion_to_pro_funded(self):
        """One open position, margined at the standard ceiling in challenge and the pro ceiling once funded."""
        self._promoted_from_standard()
        self.manager._position_client.get_positions_for_one_hotkey.return_value = [
            SimpleNamespace(net_value=900_000.0)
        ]

        in_challenge = self.manager.compute_subaccount_margin_requirement(
            "entity_0", MinerBucket.PRO_CHALLENGE_FROM_STANDARD
        )
        funded = self.manager.compute_subaccount_margin_requirement("entity_0", MinerBucket.PRO_FUNDED)

        self.assertAlmostEqual(in_challenge, 100_000 * ValiConfig.PRO_CHALLENGE_INTRADAY_DRAWDOWN_THRESHOLD)
        self.assertAlmostEqual(funded, 1_000_000 * ValiConfig.PRO_FUNDED_INTRADAY_DRAWDOWN_THRESHOLD)
        self.assertLess(in_challenge, funded)

    def test_exposure_is_withheld_without_a_recorded_standard_size(self):
        """A record carrying no standard size leaves the exposure unknown, so nothing is charged."""
        self._promoted_from_standard(standard_account_size=None)

        max_slash = self.manager.get_max_slash("entity_0", MinerBucket.PRO_CHALLENGE_FROM_STANDARD)

        self.assertAlmostEqual(max_slash, 0.0)

    def test_exposure_is_withheld_when_the_entity_lookup_fails(self):
        """An unreachable entity service withholds the charge rather than guessing a size."""
        self._promoted_from_standard()
        self.manager._entity_client.get_subaccount_info_for_synthetic.side_effect = RuntimeError("rpc down")

        max_slash = self.manager.get_max_slash("entity_0", MinerBucket.PRO_CHALLENGE_FROM_STANDARD)

        self.assertAlmostEqual(max_slash, 0.0)

    def test_exposure_never_exceeds_the_traded_account(self):
        """A stale standard size above the pro account cannot inflate the exposure."""
        self._promoted_from_standard(standard_account_size=5_000_000)

        max_slash = self.manager.get_max_slash("entity_0", MinerBucket.PRO_CHALLENGE_FROM_STANDARD)

        self.assertAlmostEqual(max_slash, 1_000_000 * ValiConfig.PRO_CHALLENGE_INTRADAY_DRAWDOWN_THRESHOLD)


class TestMarginCpt(unittest.TestCase):
    """Theta held per USD of margin: PRO_MARGIN_CPT in PRO_FUNDED, MARGIN_CPT elsewhere, and twice the margin for
    a standard account growing into pro (PRO_CHALLENGE_FROM_STANDARD paid at the 2x payout multiplier). The CPTs
    are 140 / 3 (46.67) and 280 / 3 (93.33) USD per theta."""

    ENTITY = "entity"
    HOTKEY = "entity_0"
    STANDARD_SIZE = 100_000
    PRO_SIZE = 500_000

    def setUp(self):
        from vali_objects.utils.entity_collateral.entity_collateral_manager import EntityCollateralManager

        self.manager = EntityCollateralManager(
            running_unit_tests=True, connection_mode=RPCConnectionMode.LOCAL
        )
        self.manager._slash_tracking = {}
        self.manager._collateral_cache = {}
        self.manager._miner_account_client = MagicMock()
        self.manager._challenge_period_client = MagicMock()
        self.manager._position_client = MagicMock()
        self.manager._entity_client = MagicMock()

    def _subaccount(self, bucket, account_size, position_value=1_000_000.0, payout_scale=None):
        """One active subaccount with a position large enough to margin at its full 5% slash ceiling."""
        self.manager._slash_tracking = {}
        info = {"status": "active", "reg_fee_theta": 20.0, "synthetic_hotkey": self.HOTKEY,
                "standard_account_size": self.STANDARD_SIZE, "payout_scale": payout_scale}
        self.manager._entity_client.get_entity_data.return_value = {"subaccounts": {"0": info}}
        self.manager._entity_client.get_subaccount_info_for_synthetic.return_value = info
        self.manager._challenge_period_client.get_miner_bucket.return_value = bucket
        self.manager._challenge_period_client.get_miner_buckets.return_value = {self.HOTKEY: bucket}
        self.manager._miner_account_client.get_miner_account_size.return_value = account_size
        self.manager._position_client.get_positions_for_one_hotkey.return_value = (
            [SimpleNamespace(net_value=position_value)] if position_value else [])

    def test_required_collateral_by_state(self):
        cases = (
            ("standard funded", MinerBucket.SUBACCOUNT_FUNDED, self.STANDARD_SIZE, None, 5_000 / (140 / 3)),
            ("pro funded", MinerBucket.PRO_FUNDED, self.PRO_SIZE, None, 25_000 / (280 / 3)),
            ("grow", MinerBucket.PRO_CHALLENGE_FROM_STANDARD, self.PRO_SIZE, None, 2 * 5_000 / (140 / 3)),
            ("instant funded, eligible", MinerBucket.PRO_CHALLENGE_FROM_STANDARD, self.PRO_SIZE,
             ValiConfig.GROW_DIRECT_CREATION_PAYOUT_MULTIPLIER, 5_000 / (140 / 3)),
            ("pro challenge", MinerBucket.PRO_CHALLENGE_DIRECT, self.PRO_SIZE, None, 0.0),
        )
        for name, bucket, account_size, payout_scale, expected_theta in cases:
            with self.subTest(name):
                self._subaccount(bucket, account_size, payout_scale=payout_scale)
                self.assertAlmostEqual(self.manager.compute_entity_required_collateral(self.ENTITY), expected_theta)

    def test_an_order_is_gated_on_the_bucket_margin(self):
        """Opening a position worth more than the slash ceiling adds the full margin of the subaccount's state."""
        cases = (
            (MinerBucket.SUBACCOUNT_FUNDED, self.STANDARD_SIZE, 5_000 / (140 / 3)),
            (MinerBucket.PRO_FUNDED, self.PRO_SIZE, 25_000 / (280 / 3)),
            (MinerBucket.PRO_CHALLENGE_FROM_STANDARD, self.PRO_SIZE, 2 * 5_000 / (140 / 3)),
        )
        for bucket, account_size, needed_theta in cases:
            with self.subTest(bucket=bucket):
                self._subaccount(bucket, account_size, position_value=0.0)
                self.manager._collateral_cache = {self.ENTITY: needed_theta - 0.01}
                allowed, reason = self.manager.can_open_position(self.ENTITY, self.HOTKEY, 1_000_000.0)
                self.assertFalse(allowed)
                self.assertIn("Insufficient entity collateral", reason)

                self.manager._collateral_cache = {self.ENTITY: needed_theta + 0.01}
                allowed, reason = self.manager.can_open_position(self.ENTITY, self.HOTKEY, 1_000_000.0)
                self.assertTrue(allowed, reason)

    def _pending_loss_slash(self, bucket, account_size, realized_loss, payout_scale=None):
        """Run the slashing daemon over one subaccount carrying `realized_loss`; return the theta slashed."""
        self._subaccount(bucket, account_size, position_value=0.0, payout_scale=payout_scale)
        info = self.manager._entity_client.get_subaccount_info_for_synthetic.return_value
        info["reg_fee_slashed_ms"] = 1
        self.manager._entity_client.get_all_entities.return_value = {self.ENTITY: {"subaccounts": {"0": info}}}
        self.manager._challenge_period_client.get_miner_buckets.return_value = {self.HOTKEY: bucket}
        self.manager._slash_tracking = {self.HOTKEY: {"cumulative_realized_loss": realized_loss,
                                                      "cumulative_slashed": 0.0}}
        self.manager._contract_client = MagicMock()
        self.manager._contract_client.slash_miner_collateral.return_value = True
        self.manager.process_pending_slashes()
        return self.manager._contract_client.slash_miner_collateral.call_args.args[1]

    def test_grow_margin_follows_the_multiplier_fixed_with_the_pro_size(self):
        """Margin, the order gate, the reservation for a realized loss and the slash of a maximum loss, at each
        auto-promotion payout multiplier."""
        grow = MinerBucket.PRO_CHALLENGE_FROM_STANDARD
        for multiplier in ValiConfig.AUTO_PROMOTION_PAYOUT_MULTIPLIERS.values():
            with self.subTest(multiplier=multiplier):
                self._subaccount(grow, self.PRO_SIZE, payout_scale=multiplier)
                held = self.manager.compute_entity_required_collateral(self.ENTITY)
                self.assertAlmostEqual(held, multiplier * 5_000 / (140 / 3))

                self._subaccount(grow, self.PRO_SIZE, position_value=0.0, payout_scale=multiplier)
                self.manager._collateral_cache = {self.ENTITY: held - 0.01}
                self.assertFalse(self.manager.can_open_position(self.ENTITY, self.HOTKEY, 1_000_000.0)[0])
                self.manager._collateral_cache = {self.ENTITY: held + 0.01}
                self.assertTrue(self.manager.can_open_position(self.ENTITY, self.HOTKEY, 1_000_000.0)[0])

                self.manager._collateral_cache = {self.ENTITY: 1_000.0}
                self.manager.slash_on_realized_loss(self.ENTITY, self.HOTKEY, 700.0)
                self.assertAlmostEqual(self.manager._collateral_cache[self.ENTITY],
                                       1_000.0 - multiplier * 700 / (140 / 3))

                slashed = self._pending_loss_slash(grow, self.PRO_SIZE, 10_000_000.0, multiplier)
                self.assertAlmostEqual(slashed, held)

    def test_a_maximum_loss_slashes_exactly_the_margin_held(self):
        """Losses are slashed at the margin rate, so the whole 5% slash ceiling costs what the margin holds."""
        cases = (
            ("standard funded", MinerBucket.SUBACCOUNT_FUNDED, self.STANDARD_SIZE, None),
            ("pro funded", MinerBucket.PRO_FUNDED, self.PRO_SIZE, None),
            ("grow", MinerBucket.PRO_CHALLENGE_FROM_STANDARD, self.PRO_SIZE, None),
            ("instant funded, eligible", MinerBucket.PRO_CHALLENGE_FROM_STANDARD, self.PRO_SIZE,
             ValiConfig.GROW_DIRECT_CREATION_PAYOUT_MULTIPLIER),
        )
        for name, bucket, account_size, payout_scale in cases:
            with self.subTest(name):
                self._subaccount(bucket, account_size, payout_scale=payout_scale)
                held = self.manager.compute_entity_required_collateral(self.ENTITY)
                slashed = self._pending_loss_slash(bucket, account_size, 10_000_000.0, payout_scale)
                self.assertAlmostEqual(slashed, held)
        self.assertAlmostEqual(self._pending_loss_slash(MinerBucket.PRO_FUNDED, self.PRO_SIZE, 10_000_000.0),
                               267.86, places=2)

    def test_a_realized_loss_reserves_theta_at_the_margin_rate(self):
        for bucket, account_size, expected_theta in (
                (MinerBucket.SUBACCOUNT_FUNDED, self.STANDARD_SIZE, 7_000 / (140 / 3)),
                (MinerBucket.PRO_FUNDED, self.PRO_SIZE, 7_000 / (280 / 3)),
                (MinerBucket.PRO_CHALLENGE_FROM_STANDARD, self.PRO_SIZE, 2 * 7_000 / (140 / 3))):
            with self.subTest(bucket=bucket):
                self._subaccount(bucket, account_size, position_value=0.0)
                self.manager._slash_tracking = {}
                self.manager._collateral_cache = {self.ENTITY: 1_000.0}
                self.manager.slash_on_realized_loss(self.ENTITY, self.HOTKEY, 7_000.0)
                self.assertAlmostEqual(self.manager.get_cached_collateral(self.ENTITY), 1_000.0 - expected_theta)

    def test_an_order_looks_the_subaccount_up_once(self):
        """The standard size it is exposed at and the payout multiplier come from one record."""
        self._subaccount(MinerBucket.PRO_CHALLENGE_FROM_STANDARD, self.PRO_SIZE, position_value=0.0)
        self.manager._collateral_cache = {self.ENTITY: 1_000.0}
        self.manager.can_open_position(self.ENTITY, self.HOTKEY, 1_000_000.0)
        self.manager._entity_client.get_subaccount_info_for_synthetic.assert_called_once_with(self.HOTKEY)

    def test_required_collateral_reuses_the_entity_record(self):
        self._subaccount(MinerBucket.PRO_CHALLENGE_FROM_STANDARD, self.PRO_SIZE)
        self.manager.compute_entity_required_collateral(self.ENTITY)
        self.manager._entity_client.get_subaccount_info_for_synthetic.assert_not_called()

    def test_an_unreadable_record_withholds_the_charge(self):
        """As for the exposure itself: without the record the standard size is unknown, so nothing is charged."""
        self._subaccount(MinerBucket.PRO_CHALLENGE_FROM_STANDARD, self.PRO_SIZE, position_value=0.0)
        self.manager._entity_client.get_subaccount_info_for_synthetic.side_effect = RuntimeError("entity server down")
        self.manager._collateral_cache = {self.ENTITY: 0.0}
        allowed, reason = self.manager.can_open_position(self.ENTITY, self.HOTKEY, 1_000_000.0)
        self.assertTrue(allowed, reason)


    def test_an_order_that_adds_no_margin_is_allowed_when_short(self):
        """A subaccount already holding its whole slash ceiling adds no risk with a larger position."""
        self._subaccount(MinerBucket.SUBACCOUNT_FUNDED, self.STANDARD_SIZE)
        self.manager._collateral_cache = {self.ENTITY: 0.0}
        allowed, reason = self.manager.can_open_position(self.ENTITY, self.HOTKEY, 1_000_000.0)
        self.assertTrue(allowed, reason)

    def test_a_collateral_exempt_subaccount_is_not_checked(self):
        self._subaccount(MinerBucket.SUBACCOUNT_FUNDED, self.STANDARD_SIZE, position_value=0.0)
        self.manager._entity_client.get_subaccount_info_for_synthetic.return_value["reg_fee_theta"] = 0.0
        self.manager._collateral_cache = {self.ENTITY: 0.0}
        allowed, reason = self.manager.can_open_position(self.ENTITY, self.HOTKEY, 1_000_000.0)
        self.assertTrue(allowed, reason)

    def _two_subaccounts(self):
        """Two flat standard funded subaccounts, each margining 107.14 theta on a position past its ceiling."""
        self.manager._slash_tracking = {}

        def info(hotkey):
            return {"status": "active", "reg_fee_theta": 20.0, "synthetic_hotkey": hotkey}
        self.manager._entity_client.get_entity_data.return_value = {
            "subaccounts": {"0": info("entity_0"), "1": info("entity_1")}}
        self.manager._entity_client.get_subaccount_info_for_synthetic.side_effect = info
        self.manager._challenge_period_client.get_miner_bucket.return_value = MinerBucket.SUBACCOUNT_FUNDED
        self.manager._challenge_period_client.get_miner_buckets.side_effect = (
            lambda hotkeys: {hk: MinerBucket.SUBACCOUNT_FUNDED for hk in hotkeys})
        self.manager._miner_account_client.get_miner_account_size.return_value = self.STANDARD_SIZE
        self.manager._position_client.get_positions_for_one_hotkey.return_value = []
        return 5_000 / (140 / 3)

    def test_an_order_checked_counts_against_the_next_before_its_position_is_saved(self):
        margin = self._two_subaccounts()
        self.manager._collateral_cache = {self.ENTITY: 1.5 * margin}
        self.assertTrue(self.manager.can_open_position(self.ENTITY, "entity_0", 1_000_000.0)[0])
        allowed, reason = self.manager.can_open_position(self.ENTITY, "entity_1", 1_000_000.0)
        self.assertFalse(allowed)
        self.assertIn("Insufficient entity collateral", reason)

    def test_an_order_reads_only_its_own_subaccount(self):
        """The others' margins come from the last full computation until it is older than two refreshes."""
        self._two_subaccounts()
        self.manager._collateral_cache = {self.ENTITY: 1_000.0}
        self.manager.compute_entity_required_collateral(self.ENTITY)
        positions = self.manager._position_client.get_positions_for_one_hotkey
        positions.reset_mock()
        self.manager._entity_client.get_entity_data.reset_mock()

        self.assertTrue(self.manager.can_open_position(self.ENTITY, "entity_0", 1_000.0)[0])
        self.assertEqual({c.args[0] for c in positions.call_args_list}, {"entity_0"})
        self.manager._entity_client.get_entity_data.assert_not_called()

        self.manager._margins_ms[self.ENTITY] -= self.manager.MARGINS_MAX_AGE_MS + 1
        self.manager.can_open_position(self.ENTITY, "entity_0", 1_000.0)
        self.manager._entity_client.get_entity_data.assert_called_once()

    def test_a_full_computation_keeps_an_order_checked_while_it_ran(self):
        margin = self._two_subaccounts()
        self.manager._collateral_cache = {self.ENTITY: 1_000.0}
        self.manager.compute_entity_required_collateral(self.ENTITY)
        started_seq = next(self.manager._margin_seq)
        self.manager.can_open_position(self.ENTITY, "entity_0", 1_000_000.0)
        # Read the positions before the order's was saved
        self.manager._store_margins(self.ENTITY, {"entity_0": 0.0, "entity_1": 0.0}, started_seq)
        self.assertAlmostEqual(self.manager._margins[self.ENTITY]["entity_0"][0], margin)
        self.assertAlmostEqual(self.manager._margins[self.ENTITY]["entity_1"][0], 0.0)

class TestProPromotionFeeSlashing(unittest.TestCase):
    """The daemon leg: a charged promotion fee is slashed on-chain and cleared, or restored."""

    ENTITY = "entity"
    SUBACCOUNT_ID = 0
    PENDING_FEE = 180.0

    def _manager(self, slash_succeeds=True, pro_fee_pending=PENDING_FEE):
        from vali_objects.utils.entity_collateral.entity_collateral_manager import EntityCollateralManager

        manager = EntityCollateralManager(
            running_unit_tests=True, connection_mode=RPCConnectionMode.LOCAL
        )
        manager._entity_client = MagicMock()
        manager._entity_client.get_all_entities.return_value = {
            self.ENTITY: {
                "subaccounts": {
                    self.SUBACCOUNT_ID: {
                        "synthetic_hotkey": f"{self.ENTITY}_{self.SUBACCOUNT_ID}",
                        "reg_fee_theta": 20.0,
                        "reg_fee_slashed_ms": 1,  # registration fee already settled
                        "pro_fee_theta_pending": pro_fee_pending,
                    }
                }
            }
        }
        manager._challenge_period_client = MagicMock()
        manager._challenge_period_client.get_miner_buckets.return_value = {}
        manager._contract_client = MagicMock()
        manager._contract_client.slash_miner_collateral.return_value = slash_succeeds
        return manager

    def test_a_pending_promotion_fee_is_slashed_and_cleared(self):
        manager = self._manager()

        manager.process_pending_slashes()

        manager._contract_client.slash_miner_collateral.assert_called_once_with(self.ENTITY, self.PENDING_FEE, in_full=True,
                                                                                op_id=ANY)
        manager._entity_client.set_pro_fee_pending.assert_called_once_with(
            self.ENTITY, self.SUBACCOUNT_ID, 0.0
        )

    def test_a_failed_slash_restores_the_claim_for_the_next_pass(self):
        manager = self._manager(slash_succeeds=False)

        manager.process_pending_slashes()

        manager._entity_client.set_pro_fee_pending.assert_any_call(self.ENTITY, self.SUBACCOUNT_ID, 0.0)
        manager._entity_client.set_pro_fee_pending.assert_any_call(
            self.ENTITY, self.SUBACCOUNT_ID, self.PENDING_FEE
        )

    def test_nothing_is_slashed_when_no_promotion_fee_is_owed(self):
        manager = self._manager(pro_fee_pending=0.0)

        manager.process_pending_slashes()

        manager._contract_client.slash_miner_collateral.assert_not_called()
        manager._entity_client.set_pro_fee_pending.assert_not_called()


class TestWhatAnEntityOwes(unittest.TestCase):
    """An entity owing a registration fee, a promotion fee and a realized loss, on the real slashing pass, withdrawal
    and slash, with the contract replaced by one balance: a withdrawal leaves what is owed until it is slashed, and the
    slash takes all of it or nothing."""

    ENTITY = "entity"
    FUNDED = "entity_1"
    FEES = 50.0
    OWED = 80.0  # with 30 theta for a $1,400 loss at 140 / 3 USD per theta

    def setUp(self):
        from vali_objects.contract.validator_contract_manager import ValidatorContractManager
        from vali_objects.utils.entity_collateral.entity_collateral_manager import EntityCollateralManager

        self.subaccounts = {
            0: {"synthetic_hotkey": "entity_0", "status": "active", "reg_fee_theta": 20.0, "reg_fee_slashed_ms": None,
                "pro_fee_theta_pending": 0.0},
            1: {"synthetic_hotkey": self.FUNDED, "status": "active", "reg_fee_theta": 50.0, "reg_fee_slashed_ms": 1,
                "pro_fee_theta_pending": 30.0},
        }
        self.balance = 500.0

        self.manager = manager = EntityCollateralManager(running_unit_tests=True, connection_mode=RPCConnectionMode.LOCAL)
        manager._slash_tracking, manager._collateral_cache = {}, {}
        manager._unconfirmed_slashes, manager._slashing_theta = {}, {}
        self.addCleanup(lambda: [os.remove(file) for file in (manager._unconfirmed_file, manager._slash_file)
                                 if os.path.exists(file)])
        manager._entity_client = MagicMock()
        manager._entity_client.get_entity_data.side_effect = lambda _: self._entity()
        manager._entity_client.get_all_entities.side_effect = lambda: {self.ENTITY: self._entity()}
        manager._entity_client.set_reg_fee_time.side_effect = (
            lambda _, subaccount, time_ms: self.subaccounts[subaccount].update(reg_fee_slashed_ms=time_ms))
        manager._entity_client.set_pro_fee_pending.side_effect = (
            lambda _, subaccount, theta: self.subaccounts[subaccount].update(pro_fee_theta_pending=theta))
        buckets = {"entity_0": MinerBucket.SUBACCOUNT_CHALLENGE, self.FUNDED: MinerBucket.SUBACCOUNT_FUNDED}
        manager._challenge_period_client = MagicMock()
        manager._challenge_period_client.get_miner_bucket.side_effect = buckets.get
        manager._challenge_period_client.get_miner_buckets.side_effect = lambda hotkeys: {h: buckets[h] for h in hotkeys}
        manager._miner_account_client = MagicMock()
        manager._miner_account_client.get_miner_account_size.return_value = 100_000
        manager._position_client = MagicMock()
        manager._position_client.get_positions_for_one_hotkey.side_effect = (
            lambda hotkey, only_open_positions=False: [SimpleNamespace(realized_pnl=-1_400.0)]
            if hotkey == self.FUNDED and not only_open_positions else [])

        self.contract = contract = object.__new__(ValidatorContractManager)
        contract.is_mothership, contract.is_testnet, contract.running_unit_tests = True, False, False
        contract._account_locks, contract._account_locks_guard = {}, threading.Lock()
        contract.wallet, contract.collateral_manager = MagicMock(), MagicMock()
        contract.collateral_manager.slash.side_effect = lambda amount, **_: self._take(amount)
        contract.collateral_manager.withdraw.side_effect = (
            lambda amount, **_: self._take(amount) or SimpleNamespace(rao=amount))
        contract.get_miner_collateral_balance = lambda _: self.balance
        contract._set_miner_account_size = MagicMock()
        for client in ("_miner_account_client", "_position_client", "_elimination_client", "_perf_ledger_client",
                       "_challenge_period_client"):
            setattr(contract, client, MagicMock())
        contract._miner_account_client.get_standard_account.return_value = None
        contract._miner_account_client.get_account.return_value = None
        contract._position_client.get_positions_for_one_hotkey.return_value = []
        contract._elimination_client.get_elimination.return_value = None
        contract._perf_ledger_client.get_perf_ledger_for_hotkey.return_value = None
        contract._challenge_period_client.get_miner_bucket.return_value = MinerBucket.ENTITY
        contract._entity_collateral_client = manager
        manager._contract_client = contract
        secret = patch.object(ValiUtils, "get_secret", return_value="secret")
        secret.start()
        self.addCleanup(secret.stop)

    def _entity(self):
        return {"subaccounts": copy.deepcopy(self.subaccounts)}

    def _take(self, amount_rao):
        self.balance = round(self.balance - amount_rao / 10 ** 9, 9)

    def _withdraw(self, amount):
        return self.contract.process_withdrawal_request(amount, "coldkey", self.ENTITY)

    def _owed(self):
        return self.manager.compute_entity_required_collateral(self.ENTITY, include_pending=True)

    def _marks(self):
        """The registration fee slashed, the promotion fee slashed, the loss slashed."""
        return (self.subaccounts[0]["reg_fee_slashed_ms"] is not None,
                self.subaccounts[1]["pro_fee_theta_pending"] == 0.0,
                self.manager.get_cumulative_slashed(self.FUNDED) == 1_400.0)

    def test_a_withdrawal_leaves_the_fees_and_the_loss_owed(self):
        self.assertAlmostEqual(self.manager.compute_entity_required_collateral(self.ENTITY), 0.0)
        self.assertAlmostEqual(self._owed(), self.OWED)
        for amount in (420.01, 499.999, 500.0):
            with self.subTest(amount=amount):
                refused = self._withdraw(amount)
                self.assertFalse(refused["successfully_processed"])
                self.assertIn("80.00 theta required", refused["error_message"])
        self.contract.collateral_manager.withdraw.assert_not_called()
        self.assertTrue(self._withdraw(420.0)["successfully_processed"])

        self.manager.process_pending_slashes()
        self.assertAlmostEqual(self.balance, 0.0)
        self.assertEqual(self._marks(), (True, True, True))
        self.assertAlmostEqual(self._owed(), 0.0)

    def test_a_slash_that_lands_while_a_withdrawal_reads_what_is_owed_leaves_the_margin(self):
        """The slash pass lands after the withdrawal has read the balance and before it reads what is owed, with a
        margin of 20 theta still required once the slash is in."""
        real = self.manager.compute_entity_required_collateral
        margin = 20.0
        landed = []

        def required(hotkey, include_pending=False):
            if not landed:
                landed.append(True)
                self.manager.process_pending_slashes()
            return real(hotkey, include_pending) + margin

        with patch.object(self.manager, "compute_entity_required_collateral", side_effect=required):
            refused = self._withdraw(420.0)
            self.assertFalse(refused["successfully_processed"])
            self.assertIn(f"{margin:.2f} theta required", refused["error_message"])
            self.assertAlmostEqual(self.balance, 500.0 - self.OWED)
            self.contract.collateral_manager.withdraw.assert_not_called()
            self.assertTrue(self._withdraw(400.0)["successfully_processed"])
        self.assertAlmostEqual(self.balance, margin)

    def test_once_slashed_the_rest_withdraws(self):
        self.manager.process_pending_slashes()
        self.assertAlmostEqual(self.balance, 420.0)
        self.manager.process_pending_slashes()  # taken once
        self.assertAlmostEqual(self.balance, 420.0)
        self.assertTrue(self._withdraw(420.0)["successfully_processed"])

    def test_an_account_its_hotkey_opened_too_frees_nothing_it_owes(self):
        """An account on burned collateral leaves the whole deposit free, and a withdrawal into a fixed size pays out the
        whole balance: neither does for an entity that still owes."""
        from vali_objects.miner_account.account_size_lock import AccountSizeLock

        accounts = self.contract._miner_account_client
        accounts.get_standard_account.return_value = SimpleNamespace(burns_collateral=True)
        self.assertFalse(self._withdraw(500.0)["successfully_processed"])

        accounts.get_standard_account.return_value = None
        accounts.get_account.return_value = SimpleNamespace(
            size_lock=AccountSizeLock.from_collateral(480.0, 1), balance=1.0, account_size=1.0, max_return=1.0)
        self.assertEqual(self.contract.query_withdrawal_request(30.0, self.ENTITY)["new_balance"], 470.0)
        self.assertFalse(self.contract.query_withdrawal_request(420.1, self.ENTITY)["successfully_processed"])
        self.assertEqual(self.balance, 500.0)

    def test_it_is_owed_while_it_is_being_slashed(self):
        during = []

        def slash(amount, **_):
            during.append((self._marks(), self._owed()))
            self._take(amount)

        self.contract.collateral_manager.slash.side_effect = slash
        self.manager.process_pending_slashes()
        (marks, owed), = during
        self.assertEqual(marks, (True, True, True))
        self.assertAlmostEqual(owed, self.OWED)
        self.assertAlmostEqual(self._owed(), 0.0)

    def test_what_is_owed_for_a_loss_cannot_be_spent_on_another_subaccount(self):
        """The funded subaccount has closed its positions, so it needs no margin, but its loss is still owed."""
        self.manager.refresh_collateral_cache()
        spendable = self.manager.get_cached_collateral(self.ENTITY)
        self.assertAlmostEqual(spendable, 500.0 - self.OWED)
        # Spending all of it on another subaccount's fee leaves the balance covering everything owed
        self.subaccounts[2] = {"synthetic_hotkey": "entity_2", "status": "active", "reg_fee_theta": spendable,
                               "reg_fee_slashed_ms": None, "pro_fee_theta_pending": 0.0}
        self.manager._challenge_period_client.get_miner_buckets.side_effect = (
            lambda hotkeys: {h: {self.FUNDED: MinerBucket.SUBACCOUNT_FUNDED}.get(h, MinerBucket.SUBACCOUNT_CHALLENGE)
                             for h in hotkeys})
        self.manager.process_pending_slashes()
        self.assertAlmostEqual(self.balance, 0.0)
        self.assertEqual(self._marks(), (True, True, True))
        self.assertIsNotNone(self.subaccounts[2]["reg_fee_slashed_ms"])

    def test_a_balance_that_does_not_cover_it_is_left_and_all_of_it_stays_owed(self):
        self.balance = 79.0
        self.manager.process_pending_slashes()
        self.assertEqual((self.balance, self._marks()), (79.0, (False, False, False)))
        self.assertAlmostEqual(self._owed(), self.OWED)
        self.assertFalse(self._withdraw(0.01)["successfully_processed"])
        # Nothing of it can be spent on another subaccount
        self.manager.refresh_collateral_cache()
        self.assertEqual(self.manager.get_cached_collateral(self.ENTITY), 0.0)
        # Taken once a deposit covers it
        self.balance += 1.0
        self.manager.process_pending_slashes()
        self.assertAlmostEqual(self.balance, 0.0)
        self.assertEqual(self._marks(), (True, True, True))

    def test_more_than_max_theta_is_taken_whole(self):
        self.subaccounts[0]["reg_fee_theta"] = 1_500.0
        self.balance = 2_000.0
        self.manager.process_pending_slashes()
        self.assertAlmostEqual(self.balance, 2_000.0 - 1_500.0 - 60.0)
        self.assertEqual(self._marks(), (True, True, True))

    def _slash_times_out(self, landed):
        """The slash RPC times out while the contract carries on: it lands or not, and records which."""
        real = self.contract
        outcome = {"op_id": None}

        def slash(hotkey, theta, in_full=False, op_id=None):
            outcome["op_id"] = op_id
            if landed:
                real.slash_miner_collateral(hotkey, theta, in_full, op_id)
            else:
                real._set_slash_outcome(op_id, real.SLASH_NOT_LANDED)
            raise RPCCallTimeoutError("ContractServer", "slash", 600.0)

        contract = self.manager._contract_client = MagicMock()
        contract.slash_miner_collateral.side_effect = slash
        contract.get_slash_outcome.side_effect = real.get_slash_outcome
        return contract, outcome

    def test_a_slash_that_does_not_report_back_is_held_back_until_the_next_pass(self):
        contract, _ = self._slash_times_out(landed=True)
        self.manager.process_pending_slashes()
        self.assertEqual(self._marks(), (True, True, True))  # it landed, so it is not sent again
        self.assertAlmostEqual(self.balance, 500.0 - self.OWED)
        self.manager.process_pending_slashes()
        contract.slash_miner_collateral.assert_called_once()
        self.assertAlmostEqual(self._owed(), 0.0)
        self.assertEqual(self.manager._unconfirmed_slashes, {})

    def test_a_slash_that_timed_out_and_did_not_land_is_owed_and_taken_again(self):
        contract, _ = self._slash_times_out(landed=False)
        self.manager.process_pending_slashes()
        self.assertEqual(self._marks(), (False, False, False))
        self.assertAlmostEqual(self._owed(), self.OWED)
        self.assertFalse(self._withdraw(500.0)["successfully_processed"])

        self.manager._contract_client = self.contract
        self.manager.process_pending_slashes()
        self.assertAlmostEqual(self.balance, 500.0 - self.OWED)
        self.assertEqual(self._marks(), (True, True, True))

    def test_a_slash_still_running_is_owed_and_not_sent_again(self):
        contract, outcome = self._slash_times_out(landed=False)
        contract.get_slash_outcome.side_effect = None
        contract.get_slash_outcome.return_value = "in_progress"
        self.manager.process_pending_slashes()
        self.manager.process_pending_slashes()
        contract.slash_miner_collateral.assert_called_once()
        self.assertEqual(self._marks(), (True, True, True))
        self.assertAlmostEqual(self._owed(), self.OWED)
        self.assertFalse(self._withdraw(420.01)["successfully_processed"])

        # Once it ends without landing, the marks are put back and it is taken again
        contract.get_slash_outcome.return_value = "not_landed"
        contract.slash_miner_collateral.side_effect = self.contract.slash_miner_collateral
        self.manager.process_pending_slashes()
        self.assertEqual(contract.slash_miner_collateral.call_count, 2)
        self.assertAlmostEqual(self.balance, 500.0 - self.OWED)
        self.assertEqual(self._marks(), (True, True, True))

    def test_marks_made_before_a_failure_to_send_are_put_back(self):
        set_pro_fee_pending = self.manager._entity_client.set_pro_fee_pending.side_effect
        calls = []

        def fails_once(*args):
            calls.append(args)
            if len(calls) == 1:
                raise RuntimeError("entity server down")
            return set_pro_fee_pending(*args)

        self.manager._entity_client.set_pro_fee_pending.side_effect = fails_once
        self.manager.process_pending_slashes()
        self.assertEqual((self.balance, self._marks()), (500.0, (False, False, False)))
        self.assertEqual(self.manager._unconfirmed_slashes, {})
        self.assertAlmostEqual(self._owed(), self.OWED)

    def test_a_slash_cut_short_by_a_restart_is_settled_after_it(self):
        from vali_objects.utils.entity_collateral.entity_collateral_manager import EntityCollateralManager

        contract, outcome = self._slash_times_out(landed=False)
        contract.get_slash_outcome.side_effect = RuntimeError("contract server restarting")
        self.manager.process_pending_slashes()
        self.assertEqual(self._marks(), (True, True, True))

        restarted = EntityCollateralManager(running_unit_tests=True, connection_mode=RPCConnectionMode.LOCAL)
        self.assertEqual(restarted._unconfirmed_slashes[self.ENTITY]["op_id"], outcome["op_id"])
        self.assertAlmostEqual(restarted._slashing_theta[self.ENTITY], self.OWED)
        for client in ("_entity_client", "_challenge_period_client", "_miner_account_client", "_position_client"):
            setattr(restarted, client, getattr(self.manager, client))
        restarted._slash_tracking = self.manager._slash_tracking
        restarted._contract_client = self.contract
        self.manager = restarted
        self.assertAlmostEqual(self._owed(), self.OWED)

        restarted.process_pending_slashes()  # not landed: put back, then taken
        self.assertAlmostEqual(self.balance, 500.0 - self.OWED)
        self.assertEqual(self._marks(), (True, True, True))
        self.assertEqual(restarted._load_unconfirmed_slashes(), {})

    def test_a_slash_failing_while_a_withdrawal_is_checked_is_still_owed(self):
        marked = {"subaccounts": {i: {**s, "reg_fee_slashed_ms": 1, "pro_fee_theta_pending": 0.0}
                                  for i, s in self.subaccounts.items()}}
        self.manager._slash_tracking[self.FUNDED] = {"cumulative_realized_loss": 1_400.0,
                                                     "cumulative_slashed": 1_400.0}
        self.manager._slashing_theta[self.ENTITY] = self.OWED

        def read_then_the_slash_fails(_):
            # The marks are read before the failed slash puts them back and drops its entry
            if len(self.manager._entity_client.get_entity_data.call_args_list) > 1:
                self.manager._slashing_theta.pop(self.ENTITY, None)
            return marked

        self.manager._entity_client.get_entity_data.side_effect = read_then_the_slash_fails
        self.assertAlmostEqual(self._owed(), self.OWED)
        self.assertEqual(self.manager._slashing_theta, {})

    def _only_the_funded_subaccount(self, bucket=MinerBucket.SUBACCOUNT_FUNDED):
        """No fee owed and no loss yet: only what the funded subaccount itself is exposed to."""
        self.subaccounts[0]["reg_fee_slashed_ms"] = 1
        self.subaccounts[1]["pro_fee_theta_pending"] = 0.0
        self.manager._position_client.get_positions_for_one_hotkey.side_effect = lambda *_, **__: []
        self._move_to(bucket)

    def _move_to(self, bucket):
        buckets = {"entity_0": MinerBucket.SUBACCOUNT_CHALLENGE, self.FUNDED: bucket}
        client = self.manager._challenge_period_client
        client.get_miner_bucket.side_effect = buckets.get
        client.get_miner_buckets.side_effect = lambda hotkeys: {h: buckets[h] for h in hotkeys}

    def _eliminate(self):
        """As the elimination does it: the slash is queued in the old bucket, which the subaccount then leaves."""
        self.manager.try_slash_on_elimination(self.FUNDED)
        self._move_to(MinerBucket.ELIMINATED)

    MAX_SLASH_USD = 100_000 * ValiConfig.FUNDED_INTRADAY_DRAWDOWN_THRESHOLD

    def test_an_eliminated_subaccount_still_owes_its_slash(self):
        self._only_the_funded_subaccount()
        theta = ValiConfig.margin_theta(self.MAX_SLASH_USD)
        self._eliminate()
        self.assertAlmostEqual(self._owed(), theta)
        self.assertFalse(self._withdraw(500.0)["successfully_processed"])

        self.manager.process_pending_slashes()
        self.assertAlmostEqual(self.balance, 500.0 - theta, places=6)
        self.manager.process_pending_slashes()  # taken once
        self.assertAlmostEqual(self.balance, 500.0 - theta, places=6)
        self.assertAlmostEqual(self._owed(), 0.0)
        self.assertTrue(self._withdraw(self.balance)["successfully_processed"])

    def test_what_was_slashed_before_the_elimination_is_not_slashed_again(self):
        self.manager.process_pending_slashes()  # the fees and the $1,400 loss
        self._eliminate()
        self.assertAlmostEqual(self._owed(), ValiConfig.margin_theta(self.MAX_SLASH_USD - 1_400.0))
        self.manager.process_pending_slashes()
        self.assertAlmostEqual(self.balance, 500.0 - self.FEES - ValiConfig.margin_theta(self.MAX_SLASH_USD), places=6)

    def test_an_elimination_slash_is_taken_at_the_rate_of_the_bucket_it_left(self):
        for bucket in (MinerBucket.PRO_FUNDED, MinerBucket.PRO_CHALLENGE_FROM_STANDARD):
            with self.subTest(bucket=bucket):
                self.manager._slash_tracking.clear()
                self.subaccounts[1]["standard_account_size"] = 50_000
                self.manager._entity_client.get_subaccount_info_for_synthetic.return_value = self.subaccounts[1]
                self._only_the_funded_subaccount(bucket)
                self.manager.try_slash_on_elimination(self.FUNDED)
                before = self._owed()
                self.assertGreater(before, 0.0)
                self._move_to(MinerBucket.ELIMINATED)
                self.assertAlmostEqual(self._owed(), before)

    def test_an_elimination_slash_the_balance_does_not_cover_stays_owed(self):
        self._only_the_funded_subaccount()
        self.balance = 50.0
        self._eliminate()
        self.manager.process_pending_slashes()
        self.assertEqual(self.balance, 50.0)
        self.assertFalse(self._withdraw(0.01)["successfully_processed"])
        self.balance = 500.0
        self.manager.process_pending_slashes()
        self.assertAlmostEqual(self.balance, 500.0 - ValiConfig.margin_theta(self.MAX_SLASH_USD), places=6)

    def test_an_elimination_slash_survives_a_restart_and_the_loss_of_the_account(self):
        self._only_the_funded_subaccount()
        self._eliminate()
        owed = self._owed()
        self.assertGreater(owed, 0.0)
        self.manager._slash_tracking = self.manager._load_slash_tracking_from_disk()
        self.manager._miner_account_client.get_miner_account_size.return_value = None
        self.assertAlmostEqual(self._owed(), owed)

    def test_an_elimination_from_before_the_debt_was_recorded_is_not_charged(self):
        self._only_the_funded_subaccount(MinerBucket.ELIMINATED)
        self.manager._slash_tracking[self.FUNDED] = {"cumulative_realized_loss": 5_000.0, "cumulative_slashed": 0.0}
        self.manager.process_pending_slashes()
        self.assertEqual(self.balance, 500.0)
        self.assertAlmostEqual(self._owed(), 0.0)

    def test_an_eliminated_challenge_subaccount_owes_nothing(self):
        self._only_the_funded_subaccount(MinerBucket.SUBACCOUNT_CHALLENGE)
        self._eliminate()
        self.assertAlmostEqual(self._owed(), 0.0)

    def test_marking_a_subaccount_eliminated_frees_no_margin_of_its_open_positions(self):
        """POST /entity/subaccount/eliminate changes the entity's record alone; the position stays open."""
        self._only_the_funded_subaccount()
        position = SimpleNamespace(realized_pnl=0.0, net_value=50_000.0)
        self.manager._position_client.get_positions_for_one_hotkey.side_effect = (
            lambda hotkey, only_open_positions=False: [position] if hotkey == self.FUNDED else [])
        margin = self.manager.compute_entity_required_collateral(self.ENTITY)
        self.assertGreater(margin, 0.0)

        self.subaccounts[1]["status"] = "eliminated"
        self.assertAlmostEqual(self.manager.compute_entity_required_collateral(self.ENTITY), margin)
        self.assertFalse(self._withdraw(500.0)["successfully_processed"])
        self.assertTrue(self._withdraw(500.0 - margin - 0.01)["successfully_processed"])

    GROW_MULTIPLIER = 1.5
    PROMOTED = (MinerBucket.PRO_CHALLENGE_TRANSITION, MinerBucket.PRO_CHALLENGE_FROM_STANDARD)

    def _trading(self, *path):
        """The funded subaccount on positions and a bucket history of its own, moved through these buckets."""
        self._only_the_funded_subaccount()
        self.subaccounts[1].update(standard_account_size=100_000, payout_scale=self.GROW_MULTIPLIER)
        self.live, self.archive, self.history, self.now = [], [], [], 0
        self.manager._position_client.get_positions_for_one_hotkey.side_effect = (
            lambda hotkey, only_open_positions=False, archived_positions=False:
            [] if hotkey != self.FUNDED or only_open_positions
            else self.live + (self.archive if archived_positions else []))
        self.manager._challenge_period_client.get_bucket_history.side_effect = (
            lambda hotkey: self.history if hotkey == self.FUNDED else None)
        self._promote(*path)

    def _promote(self, *path):
        """As the challenge period does it: a bucket that switches the account archives its positions."""
        for bucket in path:
            self.now += 1
            if bucket.switches_account:
                self.archive, self.live = self.archive + self.live, []
            self.history = self.history + [{"bucket": bucket.value, "start_time_ms": self.now, "reverted_ms": None}]
            self._move_to(bucket)

    def _lose(self, usd):
        self.now += 1
        self.live = self.live + [SimpleNamespace(position_uuid=str(self.now), open_ms=self.now, realized_pnl=-usd)]

    def _slash(self):
        """The theta one pass takes."""
        before = self.balance
        self.manager.process_pending_slashes()
        return before - self.balance

    def _grow_theta(self, usd):
        return ValiConfig.margin_theta(usd, multiplier=self.GROW_MULTIPLIER)

    def test_a_loss_after_a_promotion_adds_to_the_ones_before_it(self):
        self._trading(MinerBucket.SUBACCOUNT_CHALLENGE, MinerBucket.SUBACCOUNT_FUNDED)
        self._lose(1_400.0)
        self.assertAlmostEqual(self._slash(), ValiConfig.margin_theta(1_400.0), places=6)
        self._promote(*self.PROMOTED)
        self.assertAlmostEqual(self._slash(), 0.0)

        self._lose(1_300.0)
        self.assertAlmostEqual(self._owed(), self._grow_theta(1_300.0))
        self.assertFalse(self._withdraw(self.balance)["successfully_processed"])
        self.assertAlmostEqual(self._slash(), self._grow_theta(1_300.0), places=6)
        self.assertAlmostEqual(self._slash(), 0.0)

        # One cap over the subaccount's life; a promotion to PRO_FUNDED keeps the account and raises the cap
        self._lose(9_000.0)
        self.assertAlmostEqual(self._slash(), self._grow_theta(self.MAX_SLASH_USD - 2_700.0), places=6)
        self.manager._miner_account_client.get_miner_account_size.return_value = 200_000
        self._promote(MinerBucket.PRO_FUNDED)
        self.assertAlmostEqual(self._slash(), ValiConfig.margin_theta(self.MAX_SLASH_USD, pro_funded=True), places=6)

    def test_what_a_promotion_closes_at_a_loss_is_slashed_without_the_multiplier(self):
        self._trading(MinerBucket.SUBACCOUNT_CHALLENGE, MinerBucket.SUBACCOUNT_FUNDED)
        self._lose(1_400.0)
        self._slash()
        self._lose(600.0)
        self._promote(*self.PROMOTED)
        self._lose(300.0)
        owed = ValiConfig.margin_theta(600.0) + self._grow_theta(300.0)
        self.assertAlmostEqual(self._owed(), owed)
        self.assertAlmostEqual(self._slash(), owed, places=6)
        self.assertAlmostEqual(self._slash(), 0.0)

    def test_the_losses_of_a_challenge_are_never_slashed(self):
        self._trading(MinerBucket.SUBACCOUNT_CHALLENGE)
        self._lose(3_000.0)
        self._promote(MinerBucket.SUBACCOUNT_FUNDED)
        self.assertAlmostEqual(self._slash(), 0.0)
        # Nor is the archive read before there is a loss in it that counts
        self.assertNotIn(True, [call.kwargs.get("archived_positions")
                                for call in self.manager._position_client.get_positions_for_one_hotkey.call_args_list])
        self._lose(100.0)
        self._promote(*self.PROMOTED)
        self.assertAlmostEqual(self._slash(), ValiConfig.margin_theta(100.0), places=6)

    def test_a_loss_missed_before_archived_losses_counted_is_not_charged(self):
        self._trading(MinerBucket.SUBACCOUNT_CHALLENGE, MinerBucket.SUBACCOUNT_FUNDED)
        self._lose(1_400.0)
        self._lose(600.0)
        self._promote(*self.PROMOTED)
        self._lose(1_300.0)
        self.manager._slash_tracking[self.FUNDED] = {"cumulative_realized_loss": 1_400.0, "cumulative_slashed": 1_400.0}
        self.assertAlmostEqual(self._owed(), 0.0)

        # Kept on disk, so a loss made before the next pass is still one after it
        self._lose(200.0)
        self.manager._slash_tracking = self.manager._load_slash_tracking_from_disk()
        self.assertAlmostEqual(self._slash(), self._grow_theta(200.0), places=6)
        self.manager._slash_tracking = self.manager._load_slash_tracking_from_disk()
        self._lose(50.0)
        self.assertAlmostEqual(self._slash(), self._grow_theta(50.0), places=6)

    def test_nothing_is_decided_on_an_archive_that_cannot_be_read(self):
        """The loss the promotion closed is charged once it can be read, or left as missed for a record from before."""
        for tracked, usd in ((None, 600.0),
                             ({"cumulative_realized_loss": 1_400.0, "cumulative_slashed": 1_400.0}, 0.0)):
            with self.subTest(tracked=tracked):
                self.manager._slash_tracking.clear()
                self._trading(MinerBucket.SUBACCOUNT_CHALLENGE, MinerBucket.SUBACCOUNT_FUNDED)
                self._lose(1_400.0)
                self._slash()
                if tracked:
                    self.manager._slash_tracking[self.FUNDED] = tracked
                self._lose(600.0)
                self._promote(*self.PROMOTED)
                history = self.manager._challenge_period_client.get_bucket_history
                read, history.side_effect = history.side_effect, ConnectionError("down")
                self.assertAlmostEqual(self._slash(), 0.0)
                history.side_effect = read
                self.assertAlmostEqual(self._slash(), ValiConfig.margin_theta(usd), places=6)
                self._lose(250.0)
                self.assertAlmostEqual(self._slash(), self._grow_theta(250.0), places=6)

    def test_a_rounding_difference_is_not_slashed(self):
        self._trading(MinerBucket.SUBACCOUNT_FUNDED)
        self.manager._slash_tracking[self.FUNDED] = {"cumulative_realized_loss": 1_400.0000000000002,
                                                     "cumulative_slashed": 1_400.0}
        self.manager.process_pending_slashes()
        self.contract.collateral_manager.slash.assert_not_called()

    def test_a_pass_during_a_promotion_charges_each_loss_once(self):
        self._trading(MinerBucket.SUBACCOUNT_CHALLENGE, MinerBucket.SUBACCOUNT_FUNDED)
        self._lose(1_400.0)
        # Archived, the new bucket not recorded yet
        self.archive, self.live = self.archive + self.live, []
        self.assertAlmostEqual(self._slash(), 0.0)
        self._promote(*self.PROMOTED)
        self.assertAlmostEqual(self._slash(), ValiConfig.margin_theta(1_400.0), places=6)

        # Archived between the read of the live positions and the read of the archive
        self._lose(500.0)
        self._promote(MinerBucket.SUBACCOUNT_FUNDED)
        self._lose(200.0)
        client = self.manager._position_client.get_positions_for_one_hotkey
        read = client.side_effect

        def archived_after_the_first_read(*args, **kwargs):
            positions = read(*args, **kwargs)
            self.archive, self.live = self.archive + self.live, []
            return positions

        client.side_effect = archived_after_the_first_read
        self.assertAlmostEqual(self._slash(), ValiConfig.margin_theta(700.0), places=6)
        self.assertAlmostEqual(self._slash(), 0.0)

    def test_an_elimination_undone_starts_no_new_account(self):
        self._trading(MinerBucket.SUBACCOUNT_CHALLENGE, MinerBucket.SUBACCOUNT_FUNDED)
        self._lose(400.0)
        self.now += 1
        self.history = self.history + [{"bucket": bucket.value, "start_time_ms": self.now, "reverted_ms": None}
                                       for bucket in (MinerBucket.ELIMINATED, MinerBucket.SUBACCOUNT_FUNDED)]
        self._lose(100.0)
        self.assertAlmostEqual(self._slash(), ValiConfig.margin_theta(500.0), places=6)
        self.assertAlmostEqual(self._slash(), 0.0)

    def test_a_fee_held_while_it_is_checked_is_owed(self):
        """A withdrawal leaves a held fee in until it is released."""
        hold = self.manager.hold_collateral(self.ENTITY, 100.0)
        self.manager.hold_collateral("another entity", 50.0)
        self.assertAlmostEqual(self._owed(), self.OWED + 100.0)
        self.assertFalse(self._withdraw(320.01)["successfully_processed"])
        self.manager.release_collateral(hold)
        self.manager.release_collateral(hold)  # once
        self.assertAlmostEqual(self._owed(), self.OWED)
        self.assertTrue(self._withdraw(420.0)["successfully_processed"])

    def test_a_hold_whose_release_is_not_recorded_lapses(self):
        self.manager.hold_collateral(self.ENTITY, 100.0)
        later_ms = TimeUtil.now_in_millis() + self.manager.HOLD_MAX_MS + 1
        with patch.object(TimeUtil, "now_in_millis", return_value=later_ms):
            self.assertAlmostEqual(self._owed(), self.OWED)
        self.assertEqual(self.manager._held, {})

    def _cached(self):
        return self.manager.get_cached_collateral(self.ENTITY)

    def test_a_withdrawal_under_way_cannot_be_spent(self):
        self.manager.refresh_collateral_cache()
        self.assertAlmostEqual(self._cached(), 420.0)
        while_sent = []

        def withdraw(amount, **_):
            while_sent.append(self._cached())
            self.manager.refresh_collateral_cache()  # the balance still holds it
            while_sent.append(self._cached())
            self._take(amount)
            return SimpleNamespace(rao=amount)

        self.contract.collateral_manager.withdraw.side_effect = withdraw
        self.assertTrue(self._withdraw(400.0)["successfully_processed"])
        self.assertEqual([round(theta, 6) for theta in while_sent], [20.0, 20.0])
        self.assertAlmostEqual(self._cached(), 20.0)

    def test_a_withdrawal_that_is_refused_or_fails_can_be_spent_again(self):
        self.manager.refresh_collateral_cache()
        self.contract.collateral_manager.withdraw.side_effect = RuntimeError("reverted")
        for amount in (500.0, 400.0):  # refused, then not sent
            with self.subTest(amount=amount):
                self.assertFalse(self._withdraw(amount)["successfully_processed"])
                self.assertAlmostEqual(self._cached(), 420.0)

    def test_a_withdrawal_whose_end_is_not_recorded_stands_and_lapses(self):
        self.manager.refresh_collateral_cache()
        begin = self.manager.set_withdrawing_theta

        def lose_the_end(entity_hotkey, theta):
            if theta == 0.0:
                raise ConnectionError("collateral server down")
            begin(entity_hotkey, theta)

        with patch.object(self.manager, "set_withdrawing_theta", side_effect=lose_the_end):
            self.assertTrue(self._withdraw(100.0)["successfully_processed"])
        self.assertAlmostEqual(self._cached(), 220.0)
        later_ms = TimeUtil.now_in_millis() + self.manager.WITHDRAWAL_MAX_MS + 1
        with patch.object(TimeUtil, "now_in_millis", return_value=later_ms):
            self.assertAlmostEqual(self._cached(), 320.0)

    def test_nothing_is_withdrawn_when_it_cannot_be_kept_from_being_spent(self):
        with patch.object(self.manager, "set_withdrawing_theta", side_effect=ConnectionError("collateral server down")):
            self.assertFalse(self._withdraw(100.0)["successfully_processed"])
        self.contract.collateral_manager.withdraw.assert_not_called()

    def test_a_refresh_keeps_the_fees_and_the_loss_reserved(self):
        self.manager.refresh_collateral_cache()
        self.assertAlmostEqual(self.manager.get_cached_collateral(self.ENTITY), 500.0 - self.OWED)
        self.manager.process_pending_slashes()
        self.manager.refresh_collateral_cache()
        self.assertAlmostEqual(self.manager.get_cached_collateral(self.ENTITY), 500.0 - self.OWED)


if __name__ == '__main__':
    unittest.main()
