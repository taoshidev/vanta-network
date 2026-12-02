import unittest
from unittest.mock import patch

from shared_objects.rpc.server_orchestrator import ServerOrchestrator, ServerMode
from tests.vali_tests.base_objects.test_base import TestBase
from time_util.time_util import TimeUtil
from vali_objects.enums.order_type_enum import OrderType, StopCondition
from vali_objects.enums.execution_type_enum import ExecutionType
from vali_objects.vali_dataclasses.position import Position
from vali_objects.utils.limit_order.limit_order_client import LimitOrderClient
from vali_objects.utils.market_order.market_order_manager import MarketOrderManager
from vali_objects.utils.order_processor import OrderProcessor
from vali_objects.utils.vali_utils import ValiUtils
from vali_objects.vali_config import TradePair, ValiConfig
from vali_objects.vali_dataclasses.order import Order
from vali_objects.vali_dataclasses.order_signal import Signal
from vali_objects.enums.order_source_enum import OrderSource
from vali_objects.exceptions.signal_exception import SignalException
from vali_objects.vali_dataclasses.price_source import PriceSource, NASDAQ_BASIC_TRADE_SOURCE


class TestLimitOrderIntegration(TestBase):
    """
    INTEGRATION TESTS for limit order management using client/server data injection.

    These tests run full production code paths WITHOUT mocking internal methods:
    - NO mocking of market_order_manager (tests actual position updates)
    - NO mocking of internal server methods (_write_to_disk, _get_best_price_source)
    - Data injection through direct server access for test setup
    - Real code paths execute end-to-end

    Goal: Verify end-to-end correctness of limit order fills, position updates,
    bracket order creation, and error handling using client/server architecture.
    """

    # Class-level references (set in setUpClass via ServerOrchestrator)
    orchestrator = None
    live_price_fetcher_client = None
    live_price_fetcher_server = None  # Direct access for test data injection
    metagraph_client = None
    position_client = None
    perf_ledger_client = None
    elimination_client = None
    limit_order_client = None

    DEFAULT_MINER_HOTKEY = "integration_test_miner"

    @classmethod
    def setUpClass(cls):
        """One-time setup: Start all servers using ServerOrchestrator (shared across all test classes)."""
        # Get the singleton orchestrator and start all required servers
        cls.orchestrator = ServerOrchestrator.get_instance()

        # Start all servers in TESTING mode (idempotent - safe if already started by another test class)
        secrets = ValiUtils.get_secrets(running_unit_tests=True)
        cls.orchestrator.start_all_servers(
            mode=ServerMode.TESTING,
            secrets=secrets
        )

        # Get clients from orchestrator (servers guaranteed ready, no connection delays)
        cls.live_price_fetcher_client = cls.orchestrator.get_client('live_price_fetcher')
        cls.metagraph_client = cls.orchestrator.get_client('metagraph')
        cls.perf_ledger_client = cls.orchestrator.get_client('perf_ledger')
        cls.elimination_client = cls.orchestrator.get_client('elimination')
        cls.position_client = cls.orchestrator.get_client('position_manager')
        cls.limit_order_client: LimitOrderClient = cls.orchestrator.get_client('limit_order')

    @classmethod
    def tearDownClass(cls):
        """
        One-time teardown: No action needed.

        Note: Servers and clients are managed by ServerOrchestrator singleton and shared
        across all test classes. They will be shut down automatically at process exit.
        """
        pass

    def setUp(self):
        """Per-test setup: Reset data state (fast - no server restarts)."""
        # Clear all data for test isolation (both memory and disk)
        self.orchestrator.clear_all_test_data()

        # Set up test data
        self.metagraph_client.set_hotkeys([self.DEFAULT_MINER_HOTKEY])
        self.DEFAULT_TRADE_PAIR = TradePair.NVDA

    def tearDown(self):
        """Per-test teardown: Clear data for next test."""
        self.orchestrator.clear_all_test_data()

    # ============================================================================
    # Helper Methods
    # ============================================================================

    def create_test_position(self, order_type=OrderType.LONG, leverage=1.0):
        """Create and save a test position with an initial order."""
        now_ms = TimeUtil.now_in_millis()
        position = Position(
            miner_hotkey=self.DEFAULT_MINER_HOTKEY,
            position_uuid=f"pos_{now_ms}",
            open_ms=now_ms,
            trade_pair=self.DEFAULT_TRADE_PAIR,
            position_type=order_type,
            account_size=ValiConfig.MIN_CAPITAL
        )

        # Add initial market order to position
        initial_order = Order(
            trade_pair=self.DEFAULT_TRADE_PAIR,
            order_uuid=f"initial_{now_ms}",
            processed_ms=now_ms,
            price=50000.0,
            order_type=order_type,
            leverage=leverage,
            execution_type=ExecutionType.MARKET,
            src=OrderSource.ORGANIC  # ORGANIC is used for miner-generated orders
        )
        initial_order.bid = 50000.0
        initial_order.ask = 50000.0

        # Add order to position (requires live_price_fetcher for return calculation)
        position.add_order(initial_order, self.live_price_fetcher_client)
        self.position_client.save_miner_position(position)
        return position

    def create_limit_order(self, order_type: OrderType=OrderType.LONG, limit_price=51000.0,
                          leverage=0.5, stop_loss=None, take_profit=None, order_uuid=None):
        """Create a limit order (not yet submitted)."""
        if order_uuid is None:
            order_uuid = f"limit_{TimeUtil.now_in_millis()}"
        return Order(
            trade_pair=self.DEFAULT_TRADE_PAIR,
            order_uuid=order_uuid,
            processed_ms=TimeUtil.now_in_millis(),
            price=0.0,
            order_type=order_type,
            leverage=leverage,
            execution_type=ExecutionType.LIMIT,
            limit_price=limit_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            src=OrderSource.LIMIT_UNFILLED
        )

    def create_price_source(self, price, bid=None, ask=None):
        """Create a price source for test data injection."""
        if bid is None:
            bid = price
        if ask is None:
            ask = price
        return PriceSource(
            source='test',
            timespan_ms=0,
            open=price,
            close=price,
            vwap=None,
            high=price,
            low=price,
            start_ms=TimeUtil.now_in_millis(),
            websocket=True,
            lag_ms=100,
            bid=bid,
            ask=ask
        )

    def inject_price_data(self, trade_pair, price_source):
        """
        Inject test price data using client RPC methods.

        Uses the live_price_fetcher_client to inject test price data through
        proper RPC channels instead of direct server manipulation.

        Args:
            trade_pair: TradePair to inject price for
            price_source: Single PriceSource to inject (or None to disable fallback)
        """
        # Use client RPC method to inject test price (single source, not list)
        self.live_price_fetcher_client.set_test_price_source(trade_pair, price_source)

    def set_market_open(self, is_open=True):
        """
        Configure market hours state using client RPC methods.

        Uses the live_price_fetcher_client to set test market state through
        proper RPC channels.
        """
        # Use client RPC method to set market open state
        self.live_price_fetcher_client.set_test_market_open(is_open)

    # ============================================================================
    # Integration Tests: Full Fill Path
    # ============================================================================

    def test_end_to_end_long_limit_order_fill(self):
        """
        INTEGRATION TEST: Complete LONG limit order fill using client/server data injection.

        Tests:
        - Position is created and updated correctly
        - Limit order triggers at correct price
        - Position contains both initial and limit orders
        - Leverage is applied correctly
        - Order is removed from memory after fill

        Uses test data injection instead of mocking.
        """
        # Create initial LONG position (BTCUSD max leverage is 0.5)
        initial_position = self.create_test_position(order_type=OrderType.LONG, leverage=0.3)

        # Verify initial position
        self.assertEqual(len(initial_position.orders), 1)

        # Create LONG limit order to add to position (0.3 + 0.2 = 0.5, within max leverage)
        limit_order = self.create_limit_order(order_type=OrderType.LONG, limit_price=48000.0, leverage=0.2)

        # Ensure no price data available during order submission (prevents immediate fill)
        # Orchestrator cleanup already cleared price sources, inject None to keep it clear
        self.inject_price_data(self.DEFAULT_TRADE_PAIR, None)

        # Submit order (stored unfilled - won't fill until we run daemon with price data)
        result = self.limit_order_client.process_limit_order(self.DEFAULT_MINER_HOTKEY, limit_order)
        self.assertEqual(result["status"], "success")

        # Verify order is stored unfilled
        orders = self.limit_order_client.get_limit_orders_for_trade_pair(
            self.DEFAULT_TRADE_PAIR.trade_pair_id
        ).get(self.DEFAULT_MINER_HOTKEY, [])
        self.assertEqual(len(orders), 1, "Should have 1 unfilled limit order in memory")
        self.assertEqual(orders[0]['src'], OrderSource.LIMIT_UNFILLED)

        # Set up test environment: market OPEN and price source that WILL trigger the order
        # For LONG order with limit 48000, ask=47500 will trigger (ask <= limit)
        trigger_price_source = self.create_price_source(47500.0, bid=47500.0, ask=47500.0)
        self.live_price_fetcher_client.set_test_market_open(True)
        self.live_price_fetcher_client.set_test_price_source(self.DEFAULT_TRADE_PAIR, trigger_price_source)

        # Run daemon via client - server will use injected test data
        self.limit_order_client.check_and_fill_limit_orders()

        # Verify order removed from memory (filled orders are cleaned up)
        orders_after = self.limit_order_client.get_limit_orders_for_trade_pair(
            self.DEFAULT_TRADE_PAIR.trade_pair_id
        ).get(self.DEFAULT_MINER_HOTKEY, [])
        self.assertEqual(len(orders_after), 0, "Filled order should be removed from memory")

        # Verify REAL position was updated with the limit order
        updated_position = self.position_client.get_open_position_for_trade_pair(
            self.DEFAULT_MINER_HOTKEY,
            self.DEFAULT_TRADE_PAIR.trade_pair_id
        )
        self.assertIsNotNone(updated_position, "Position should exist after fill")
        self.assertEqual(len(updated_position.orders), 2, "Position should have initial + limit order")

        # Verify limit order details
        limit_order_in_position = updated_position.orders[-1]
        self.assertEqual(limit_order_in_position.order_type, OrderType.LONG)
        self.assertAlmostEqual(limit_order_in_position.leverage, 0.2, places=3)
        self.assertGreater(limit_order_in_position.price, 0, "Filled order should have price set")
        self.assertEqual(limit_order_in_position.src, OrderSource.LIMIT_FILLED)
        self.assertEqual(limit_order_in_position.limit_price, 48000.0, "Filled order keeps the miner's limit")

        # Verify position net leverage updated
        expected_leverage = 0.3 + 0.2
        self.assertAlmostEqual(updated_position.net_leverage, expected_leverage, places=2)

    def test_end_to_end_short_limit_order_fill(self):
        """
        INTEGRATION TEST: Complete SHORT limit order fill using client/server data injection.

        Tests SHORT-specific logic:
        - SHORT order triggers when bid >= limit_price
        - Position net leverage decreases (SHORT reduces LONG exposure)

        Uses test data injection instead of mocking.
        """
        # Create initial LONG position (BTCUSD max leverage is 0.5)
        self.create_test_position(order_type=OrderType.LONG, leverage=0.4)

        # Create SHORT limit order to reduce position
        limit_order = self.create_limit_order(order_type=OrderType.SHORT, limit_price=51000.0, leverage=-0.2)

        # Inject None to prevent immediate fill during order processing
        self.inject_price_data(self.DEFAULT_TRADE_PAIR, None)

        # Submit order via client (no price source available, so it won't trigger immediately)
        self.limit_order_client.process_limit_order(self.DEFAULT_MINER_HOTKEY, limit_order)

        # Inject test price data: bid=51500 >= limit=51000 triggers SHORT
        trigger_price_source = self.create_price_source(51500.0, bid=51500.0, ask=51500.0)
        self.inject_price_data(self.DEFAULT_TRADE_PAIR, trigger_price_source)

        # Configure market as open
        self.set_market_open(is_open=True)

        # Run daemon - server uses injected data through client/server architecture
        self.limit_order_client.check_and_fill_limit_orders()

        # Verify REAL position updated
        updated_position = self.position_client.get_open_position_for_trade_pair(
            self.DEFAULT_MINER_HOTKEY,
            self.DEFAULT_TRADE_PAIR.trade_pair_id
        )
        self.assertIsNotNone(updated_position)
        self.assertEqual(len(updated_position.orders), 2)

        # Verify SHORT order details
        short_order = updated_position.orders[-1]
        self.assertEqual(short_order.order_type, OrderType.SHORT)
        self.assertAlmostEqual(short_order.leverage, -0.2, places=3)
        self.assertGreater(short_order.price, 0, "Filled order should have price set")
        self.assertEqual(short_order.src, OrderSource.LIMIT_FILLED)

        # Verify net leverage reduced
        expected_leverage = 0.4 - 0.2
        self.assertAlmostEqual(updated_position.net_leverage, expected_leverage, places=2)

    def test_immediate_fill_keeps_limit_price(self):
        """A limit that is marketable on submission fills immediately; the filled order keeps the miner's limit."""
        self.create_test_position(order_type=OrderType.LONG, leverage=0.3)
        self.live_price_fetcher_client.set_test_market_open(True)
        self.inject_price_data(self.DEFAULT_TRADE_PAIR, self.create_price_source(47500.0, bid=47500.0, ask=47500.0))
        limit_order = self.create_limit_order(order_type=OrderType.LONG, limit_price=48000.0, leverage=0.2)

        result = self.limit_order_client.process_limit_order(self.DEFAULT_MINER_HOTKEY, limit_order)

        self.assertEqual(result["status"], "success")
        position = self.position_client.get_open_position_for_trade_pair(self.DEFAULT_MINER_HOTKEY,
                                                                         self.DEFAULT_TRADE_PAIR.trade_pair_id)
        filled = next(o for o in position.orders if o.order_uuid == limit_order.order_uuid)
        self.assertEqual(filled.limit_price, 48000.0)

    def test_end_to_end_bracket_order_creation_and_trigger(self):
        """
        INTEGRATION TEST: Test full bracket order lifecycle using test data injection.

        Tests:
        1. Limit order with SL/TP fills
        2. Bracket order is created automatically
        3. Bracket order triggers when stop loss hit
        4. Position is closed by bracket order
        """
        # Create initial LONG position (BTCUSD max leverage is 0.5)
        self.create_test_position(order_type=OrderType.LONG, leverage=0.3)

        # Create limit order with stop loss and take profit
        limit_order = self.create_limit_order(
            order_type=OrderType.LONG,
            limit_price=48000.0,
            leverage=0.2,
            stop_loss=45000.0,
            take_profit=52000.0
        )

        # Inject None to prevent immediate fill during order processing
        self.inject_price_data(self.DEFAULT_TRADE_PAIR, None)

        # Submit limit order (no price source available, so it won't trigger immediately)
        self.limit_order_client.process_limit_order(self.DEFAULT_MINER_HOTKEY, limit_order)

        # Inject test price data to fill the limit order
        trigger_price_source = self.create_price_source(47000.0, bid=47000.0, ask=47000.0)
        self.inject_price_data(self.DEFAULT_TRADE_PAIR, trigger_price_source)
        self.set_market_open(is_open=True)

        # Fill the limit order
        self.limit_order_client.check_and_fill_limit_orders(call_id=1)

        # Verify bracket order was created
        bracket_orders = self.limit_order_client.get_limit_orders_for_trade_pair(
            self.DEFAULT_TRADE_PAIR.trade_pair_id
        ).get(self.DEFAULT_MINER_HOTKEY, [])
        self.assertEqual(len(bracket_orders), 1, "Bracket order should be created")
        bracket_order = bracket_orders[0]
        self.assertEqual(bracket_order['execution_type'], 'BRACKET')  # RPC serializes enum to string
        self.assertEqual(bracket_order['stop_loss'], 45000.0)
        self.assertEqual(bracket_order['take_profit'], 52000.0)
        self.assertEqual(bracket_order['src'], OrderSource.BRACKET_UNFILLED)

        # Clear fill interval to allow bracket order to fill immediately
        self.limit_order_client.set_last_fill_time(
            self.DEFAULT_TRADE_PAIR.trade_pair_id,
            self.DEFAULT_MINER_HOTKEY,
            0
        )

        # Trigger stop loss (price falls below 45000)
        stop_loss_price_source = self.create_price_source(44000.0, bid=44000.0, ask=44000.0)
        self.inject_price_data(self.DEFAULT_TRADE_PAIR, stop_loss_price_source)
        # Market should still be open from previous set_market_open call, but verify
        self.set_market_open(is_open=True)

        # Verify position still exists before trying to fill bracket
        position_before_bracket = self.position_client.get_open_position_for_trade_pair(
            self.DEFAULT_MINER_HOTKEY,
            self.DEFAULT_TRADE_PAIR.trade_pair_id
        )
        print(f"DEBUG: Position before bracket fill exists: {position_before_bracket is not None}")
        if position_before_bracket:
            print(f"DEBUG: Position has {len(position_before_bracket.orders)} orders")
            print(f"DEBUG: Position net leverage: {position_before_bracket.net_leverage}")

        # Force fresh RPC connection to avoid caching
        self.limit_order_client.disconnect()
        self.limit_order_client.connect()

        # Fill the bracket order
        print("[TEST DEBUG] About to call check_and_fill_limit_orders(call_id=2)")
        result = self.limit_order_client.check_and_fill_limit_orders(call_id=2)
        print(f"[TEST DEBUG] Result from second call: {result}")

        # Verify bracket order filled (position closed/reduced)
        bracket_orders_after = self.limit_order_client.get_limit_orders_for_trade_pair(
            self.DEFAULT_TRADE_PAIR.trade_pair_id
        ).get(self.DEFAULT_MINER_HOTKEY, [])
        print(f"DEBUG: Bracket orders after fill: {len(bracket_orders_after)}")
        if bracket_orders_after:
            print(f"DEBUG: Bracket order still unfilled: {bracket_orders_after[0]}")
        self.assertEqual(len(bracket_orders_after), 0, "Bracket order should be removed after fill")

        # The bracket carries no size field, so it defaults to bracket_pct=1.0 and closes
        # the whole position (step 4 above) - look it up among the closed positions.
        self.assertIsNone(self.position_client.get_open_position_for_trade_pair(
            self.DEFAULT_MINER_HOTKEY,
            self.DEFAULT_TRADE_PAIR.trade_pair_id
        ), "Bracket fill should close the position")
        closed_positions = [
            p for p in self.position_client.get_positions_for_one_hotkey(self.DEFAULT_MINER_HOTKEY)
            if p.is_closed_position
        ]
        self.assertEqual(len(closed_positions), 1)
        final_position = closed_positions[0]
        # Position should have 3 orders: initial, limit, bracket
        self.assertEqual(len(final_position.orders), 3)

        # Verify the bracket fill offsets the LONG position entirely (recorded as FLAT)
        bracket_fill = final_position.orders[-1]
        self.assertEqual(bracket_fill.order_type, OrderType.FLAT)
        self.assertLess(bracket_fill.quantity, 0, "Bracket fill should offset the LONG position")
        self.assertEqual(bracket_fill.src, OrderSource.BRACKET_FILLED)
        self.assertEqual(final_position.orders[1].limit_price, 48000.0, "Limit fill keeps the miner's limit")
        self.assertIsNone(bracket_fill.limit_price, "Bracket fills have no limit price")

    def test_bracket_pct_full_close(self):
        """
        INTEGRATION TEST: BRACKET order with bracket_pct=1.0 closes the entire position.

        Verifies that bracket_pct is resolved against live net_quantity inside
        market_order_manager (under the position lock) and that bracket_pct=1.0 produces
        a FLAT close, irrespective of the bracket order carrying no leverage/value/quantity
        at submission time.
        """
        position = self.create_test_position(order_type=OrderType.LONG, leverage=0.3)
        original_net_quantity = position.net_quantity
        self.assertNotEqual(original_net_quantity, 0)

        bracket_order = Order(
            trade_pair=self.DEFAULT_TRADE_PAIR,
            order_uuid="bracket_pct_full",
            processed_ms=TimeUtil.now_in_millis(),
            price=0.0,
            order_type=OrderType.LONG,
            execution_type=ExecutionType.BRACKET,
            stop_loss=49000.0,
            src=OrderSource.BRACKET_UNFILLED,
        )
        # _validate_bracket_order defaults bracket_pct=1.0 when no size field is provided.

        self.inject_price_data(self.DEFAULT_TRADE_PAIR, self.create_price_source(50000.0))
        self.set_market_open(is_open=True)
        self.limit_order_client.process_limit_order(self.DEFAULT_MINER_HOTKEY, bracket_order)

        self.limit_order_client.set_last_fill_time(
            self.DEFAULT_TRADE_PAIR.trade_pair_id, self.DEFAULT_MINER_HOTKEY, 0
        )

        # Drop price below SL to trigger the bracket fill.
        self.inject_price_data(self.DEFAULT_TRADE_PAIR, self.create_price_source(48000.0, bid=48000.0, ask=48000.0))
        self.limit_order_client.check_and_fill_limit_orders(call_id=900)

        # Position should be closed.
        open_pos = self.position_client.get_open_position_for_trade_pair(
            self.DEFAULT_MINER_HOTKEY, self.DEFAULT_TRADE_PAIR.trade_pair_id
        )
        self.assertIsNone(open_pos, "bracket_pct=1.0 bracket fill should close the position")

        # The closing order should exactly offset net_quantity.
        all_positions = self.position_client.get_positions_for_one_hotkey(self.DEFAULT_MINER_HOTKEY)
        closed = [p for p in all_positions if p.is_closed_position]
        self.assertEqual(len(closed), 1)
        closing_order = closed[0].orders[-1]
        self.assertAlmostEqual(closing_order.quantity, -original_net_quantity, places=6)

    def test_bracket_pct_partial_close(self):
        """
        INTEGRATION TEST: BRACKET order with bracket_pct=0.5 closes half of the position.

        Verifies that fractional bracket_pct is resolved against live net_quantity (not at
        submission time) and that the resulting close is in the opposite direction.
        """
        position = self.create_test_position(order_type=OrderType.LONG, leverage=0.3)
        original_net_quantity = position.net_quantity
        self.assertGreater(original_net_quantity, 0)

        bracket_order = Order(
            trade_pair=self.DEFAULT_TRADE_PAIR,
            order_uuid="bracket_pct_half",
            processed_ms=TimeUtil.now_in_millis(),
            price=0.0,
            order_type=OrderType.LONG,
            execution_type=ExecutionType.BRACKET,
            stop_loss=49000.0,
            bracket_pct=0.5,
            src=OrderSource.BRACKET_UNFILLED,
        )

        self.inject_price_data(self.DEFAULT_TRADE_PAIR, self.create_price_source(50000.0))
        self.set_market_open(is_open=True)
        self.limit_order_client.process_limit_order(self.DEFAULT_MINER_HOTKEY, bracket_order)

        self.limit_order_client.set_last_fill_time(
            self.DEFAULT_TRADE_PAIR.trade_pair_id, self.DEFAULT_MINER_HOTKEY, 0
        )

        self.inject_price_data(self.DEFAULT_TRADE_PAIR, self.create_price_source(48000.0, bid=48000.0, ask=48000.0))
        self.limit_order_client.check_and_fill_limit_orders(call_id=901)

        # Position should still be open with ~50% of original quantity.
        open_pos = self.position_client.get_open_position_for_trade_pair(
            self.DEFAULT_MINER_HOTKEY, self.DEFAULT_TRADE_PAIR.trade_pair_id
        )
        self.assertIsNotNone(open_pos, "bracket_pct=0.5 should leave the position open")
        self.assertAlmostEqual(open_pos.net_quantity, 0.5 * original_net_quantity, places=6)

    def test_position_closed_when_no_position_exists(self):
        """
        INTEGRATION TEST: Bracket order should be cancelled if position no longer exists.

        This tests the production error path using test data injection.
        """
        # Create and then close a position (BTCUSD max leverage is 0.5)
        initial_position = self.create_test_position(order_type=OrderType.LONG, leverage=0.3)

        # Create limit order with stop loss
        limit_order = self.create_limit_order(
            order_type=OrderType.LONG,
            limit_price=48000.0,
            leverage=0.2,
            stop_loss=45000.0
        )

        # Inject None to prevent immediate fill during order processing
        self.inject_price_data(self.DEFAULT_TRADE_PAIR, None)

        # Submit limit order
        self.limit_order_client.process_limit_order(self.DEFAULT_MINER_HOTKEY, limit_order)

        # Fill limit order
        trigger_price_source = self.create_price_source(47000.0, bid=47000.0, ask=47000.0)
        self.inject_price_data(self.DEFAULT_TRADE_PAIR, trigger_price_source)
        self.set_market_open(is_open=True)

        self.limit_order_client.check_and_fill_limit_orders()

        # Verify bracket order created
        bracket_orders = self.limit_order_client.get_limit_orders_for_trade_pair(
            self.DEFAULT_TRADE_PAIR.trade_pair_id
        ).get(self.DEFAULT_MINER_HOTKEY, [])
        self.assertEqual(len(bracket_orders), 1)

        # Clear fill interval
        self.limit_order_client.set_last_fill_time(
            self.DEFAULT_TRADE_PAIR.trade_pair_id,
            self.DEFAULT_MINER_HOTKEY,
            0
        )

        # Close the position manually (simulate position being closed elsewhere)
        self.position_client.clear_all_miner_positions_and_disk()

        # Try to trigger bracket order when position doesn't exist
        stop_loss_price_source = self.create_price_source(44000.0, bid=44000.0, ask=44000.0)
        self.inject_price_data(self.DEFAULT_TRADE_PAIR, stop_loss_price_source)

        # Should not crash, should cancel bracket order
        self.limit_order_client.check_and_fill_limit_orders()

        # Verify bracket order was cancelled (removed from memory)
        bracket_orders_after = self.limit_order_client.get_limit_orders_for_trade_pair(
            self.DEFAULT_TRADE_PAIR.trade_pair_id
        ).get(self.DEFAULT_MINER_HOTKEY, [])
        self.assertEqual(len(bracket_orders_after), 0, "Bracket order should be cancelled when position missing")

    def test_multiple_limit_orders_fill_sequentially_with_interval(self):
        """
        INTEGRATION TEST: Multiple limit orders respect fill interval.

        Tests REAL timing enforcement using test data injection.
        """
        # Create initial position (BTCUSD max leverage is 0.5)
        self.create_test_position(order_type=OrderType.LONG, leverage=0.2)

        # Create multiple limit orders
        order1 = self.create_limit_order(order_uuid="order1", limit_price=48000.0, leverage=0.1)
        order2 = self.create_limit_order(order_uuid="order2", limit_price=48000.0, leverage=0.1)
        order3 = self.create_limit_order(order_uuid="order3", limit_price=48000.0, leverage=0.1)

        # Inject None to prevent immediate fills during order processing
        self.inject_price_data(self.DEFAULT_TRADE_PAIR, None)

        # Submit all orders
        for order in [order1, order2, order3]:
            self.limit_order_client.process_limit_order(self.DEFAULT_MINER_HOTKEY, order)

        # Set up test price data and market hours for daemon
        trigger_price = self.create_price_source(47000.0, bid=47000.0, ask=47000.0)
        self.inject_price_data(self.DEFAULT_TRADE_PAIR, trigger_price)
        self.set_market_open(is_open=True)

        # First daemon run - should fill only one order
        self.limit_order_client.check_and_fill_limit_orders()

        # Verify only one order filled
        remaining_orders = self.limit_order_client.get_limit_orders_for_trade_pair(
            self.DEFAULT_TRADE_PAIR.trade_pair_id
        ).get(self.DEFAULT_MINER_HOTKEY, [])
        self.assertEqual(len(remaining_orders), 2, "Two orders should remain (one filled)")

        # Second daemon run immediately - should NOT fill (within interval)
        self.limit_order_client.check_and_fill_limit_orders()

        # Verify still two orders remain
        remaining_orders = self.limit_order_client.get_limit_orders_for_trade_pair(
            self.DEFAULT_TRADE_PAIR.trade_pair_id
        ).get(self.DEFAULT_MINER_HOTKEY, [])
        self.assertEqual(len(remaining_orders), 2, "Still two orders (fill interval enforced)")

        # Verify position has 2 orders (initial + first limit)
        position = self.position_client.get_open_position_for_trade_pair(
            self.DEFAULT_MINER_HOTKEY,
            self.DEFAULT_TRADE_PAIR.trade_pair_id
        )
        self.assertEqual(len(position.orders), 2)
        self.assertAlmostEqual(position.net_leverage, 0.2 + 0.1, places=2)

    def test_limit_order_does_not_fill_when_market_closed(self):
        """
        INTEGRATION TEST: Orders should not fill when market is closed.

        Tests market hours enforcement using test data injection.
        """
        # Create position (BTCUSD max leverage is 0.5)
        self.create_test_position(order_type=OrderType.LONG, leverage=0.3)

        # Create limit order
        limit_order = self.create_limit_order(limit_price=48000.0)

        # Inject None to prevent immediate fill during order processing
        self.inject_price_data(self.DEFAULT_TRADE_PAIR, None)

        # Submit order via client
        self.limit_order_client.process_limit_order(self.DEFAULT_MINER_HOTKEY, limit_order)

        # Inject test price data that would trigger the order
        trigger_price = self.create_price_source(47000.0, bid=47000.0, ask=47000.0)
        self.inject_price_data(self.DEFAULT_TRADE_PAIR, trigger_price)

        # Configure market as CLOSED
        self.set_market_open(is_open=False)

        self.assertFalse(self.live_price_fetcher_client.is_market_open(limit_order.trade_pair))

        # Run daemon - market closed prevents fill
        self.limit_order_client.check_and_fill_limit_orders()

        # Verify order NOT filled
        orders = self.limit_order_client.get_limit_orders_for_trade_pair(
            self.DEFAULT_TRADE_PAIR.trade_pair_id
        ).get(self.DEFAULT_MINER_HOTKEY, [])
        self.assertEqual(len(orders), 1, "Order should remain unfilled when market closed")
        self.assertEqual(orders[0]['src'], OrderSource.LIMIT_UNFILLED)

        # Verify position unchanged
        position = self.position_client.get_open_position_for_trade_pair(
            self.DEFAULT_MINER_HOTKEY,
            self.DEFAULT_TRADE_PAIR.trade_pair_id
        )
        self.assertEqual(len(position.orders), 1, "Position should have only initial order")

    # ============================================================================
    # Integration Tests: Price Source Logic
    # ============================================================================

    def test_best_price_source_selection_uses_median(self):
        """
        INTEGRATION TEST: This test duplicates test_end_to_end_long_limit_order_fill.

        Since the first test already thoroughly validates the complete fill flow
        using test data injection (including price source usage, market hours,
        position updates, etc.), this test is kept for backward compatibility
        but essentially verifies the same behavior.
        """
        # This test is identical to test_end_to_end_long_limit_order_fill
        # Create initial LONG position
        initial_position = self.create_test_position(order_type=OrderType.LONG, leverage=0.3)
        self.assertEqual(len(initial_position.orders), 1)

        # Create LONG limit order
        limit_order = self.create_limit_order(order_type=OrderType.LONG, limit_price=48000.0, leverage=0.2)

        # Inject None to prevent immediate fill
        self.inject_price_data(self.DEFAULT_TRADE_PAIR, None)

        # Submit order
        result = self.limit_order_client.process_limit_order(self.DEFAULT_MINER_HOTKEY, limit_order)
        self.assertEqual(result["status"], "success")

        # Inject trigger price: ask=47500 < limit=48000 triggers LONG
        trigger_price_source = self.create_price_source(47500.0, bid=47500.0, ask=47500.0)
        self.inject_price_data(self.DEFAULT_TRADE_PAIR, trigger_price_source)
        self.set_market_open(is_open=True)

        # Run daemon
        self.limit_order_client.check_and_fill_limit_orders()

        # Verify order filled and removed
        orders_after = self.limit_order_client.get_limit_orders_for_trade_pair(
            self.DEFAULT_TRADE_PAIR.trade_pair_id
        ).get(self.DEFAULT_MINER_HOTKEY, [])
        self.assertEqual(len(orders_after), 0)

        # Verify position updated
        updated_position = self.position_client.get_open_position_for_trade_pair(
            self.DEFAULT_MINER_HOTKEY,
            self.DEFAULT_TRADE_PAIR.trade_pair_id
        )
        self.assertIsNotNone(updated_position)
        self.assertEqual(len(updated_position.orders), 2)

        # Verify limit order details
        limit_order_filled = updated_position.orders[-1]
        self.assertEqual(limit_order_filled.order_type, OrderType.LONG)
        self.assertEqual(limit_order_filled.src, OrderSource.LIMIT_FILLED)

    # ============================================================================
    # Integration Tests: SL/TP Validation Against Fill Price
    # ============================================================================

    def test_long_limit_order_invalid_stop_loss_above_fill_price(self):
        """
        INTEGRATION TEST: LONG limit order with SL >= limit price should be rejected.

        For LONG positions, stop loss must be BELOW limit price (sell at a loss).
        Invalid SL should be rejected at order submission time with SignalException.
        """
        # Create initial LONG position
        self.create_test_position(order_type=OrderType.LONG, leverage=0.3)

        # LONG limit order with INVALID stop loss (equal to limit price)
        # SL=48000 equals limit_price=48000 (invalid for LONG - must be strictly less)
        limit_order = self.create_limit_order(
            order_type=OrderType.LONG,
            limit_price=48000.0,
            leverage=0.2,
            stop_loss=48000.0,  # INVALID: SL must be < limit_price for LONG
            take_profit=52000.0
        )
        with self.assertRaises(SignalException):
            self.limit_order_client.process_limit_order(self.DEFAULT_MINER_HOTKEY, limit_order)

    def test_long_limit_order_invalid_take_profit_below_limit_price(self):
        """
        INTEGRATION TEST: LONG limit order with TP <= limit price should be rejected.

        For LONG positions, take profit must be ABOVE limit price (sell at a gain).
        Invalid TP should be rejected at order submission time with SignalException.
        """
        # Create initial LONG position
        self.create_test_position(order_type=OrderType.LONG, leverage=0.3)

        # LONG limit order with INVALID take profit (equal to limit price)
        # TP=48000 equals limit_price=48000 (invalid for LONG - must be strictly greater)
        limit_order = self.create_limit_order(
            order_type=OrderType.LONG,
            limit_price=48000.0,
            leverage=0.2,
            stop_loss=45000.0,
            take_profit=48000.0  # INVALID: TP must be > limit_price for LONG
        )
        with self.assertRaises(SignalException):
            self.limit_order_client.process_limit_order(self.DEFAULT_MINER_HOTKEY, limit_order)

    def test_short_limit_order_invalid_stop_loss_below_limit_price(self):
        """
        INTEGRATION TEST: SHORT limit order with SL <= limit price should be rejected.

        For SHORT positions, stop loss must be ABOVE limit price (buy back at a loss).
        Invalid SL should be rejected at order submission time with SignalException.
        """
        # Create initial LONG position
        self.create_test_position(order_type=OrderType.LONG, leverage=0.4)

        # SHORT limit order with INVALID stop loss (equal to limit price)
        # SL=51000 equals limit_price=51000 (invalid for SHORT - must be strictly greater)
        limit_order = self.create_limit_order(
            order_type=OrderType.SHORT,
            limit_price=51000.0,
            leverage=-0.2,
            stop_loss=51000.0,  # INVALID: SL must be > limit_price for SHORT
            take_profit=48000.0
        )
        with self.assertRaises(SignalException):
            self.limit_order_client.process_limit_order(self.DEFAULT_MINER_HOTKEY, limit_order)

    def test_short_limit_order_invalid_take_profit_above_limit_price(self):
        """
        INTEGRATION TEST: SHORT limit order with TP >= limit price should be rejected.

        For SHORT positions, take profit must be BELOW limit price (buy back at a gain).
        Invalid TP should be rejected at order submission time with SignalException.
        """
        # Create initial LONG position
        self.create_test_position(order_type=OrderType.LONG, leverage=0.4)

        # SHORT limit order with INVALID take profit (equal to limit price)
        # TP=51000 equals limit_price=51000 (invalid for SHORT - must be strictly less)
        limit_order = self.create_limit_order(
            order_type=OrderType.SHORT,
            limit_price=51000.0,
            leverage=-0.2,
            stop_loss=54000.0,
            take_profit=51000.0  # INVALID: TP must be < limit_price for SHORT
        )
        with self.assertRaises(SignalException):
            self.limit_order_client.process_limit_order(self.DEFAULT_MINER_HOTKEY, limit_order)

    def test_long_limit_order_valid_sl_tp_creates_bracket(self):
        """
        INTEGRATION TEST: LONG limit order with VALID SL/TP creates bracket order.

        For LONG positions:
        - SL must be < fill price
        - TP must be > fill price

        This is a positive test to confirm valid SL/TP still works.
        """
        # Create initial LONG position
        self.create_test_position(order_type=OrderType.LONG, leverage=0.3)

        # Create LONG limit order with VALID SL/TP
        # Expected fill price ~47000
        # SL=45000 < 47000 (valid)
        # TP=52000 > 47000 (valid)
        limit_order = self.create_limit_order(
            order_type=OrderType.LONG,
            limit_price=48000.0,
            leverage=0.2,
            stop_loss=45000.0,  # VALID: < fill price
            take_profit=52000.0  # VALID: > fill price
        )

        # Inject None to prevent immediate fill
        self.inject_price_data(self.DEFAULT_TRADE_PAIR, None)

        # Submit order
        self.limit_order_client.process_limit_order(self.DEFAULT_MINER_HOTKEY, limit_order)

        # Fill limit order at ~47000
        trigger_price_source = self.create_price_source(47000.0, bid=47000.0, ask=47000.0)
        self.inject_price_data(self.DEFAULT_TRADE_PAIR, trigger_price_source)
        self.set_market_open(is_open=True)

        self.limit_order_client.check_and_fill_limit_orders()

        # Verify bracket order WAS created (valid SL/TP accepted)
        bracket_orders = self.limit_order_client.get_limit_orders_for_trade_pair(
            self.DEFAULT_TRADE_PAIR.trade_pair_id
        ).get(self.DEFAULT_MINER_HOTKEY, [])
        self.assertEqual(len(bracket_orders), 1, "Valid SL/TP should create bracket order")

        # Verify bracket order has correct values
        bracket_order = bracket_orders[0]
        self.assertEqual(bracket_order['stop_loss'], 45000.0)
        self.assertEqual(bracket_order['take_profit'], 52000.0)
        self.assertEqual(bracket_order['src'], OrderSource.BRACKET_UNFILLED)

    def test_short_limit_order_valid_sl_tp_creates_bracket(self):
        """
        INTEGRATION TEST: SHORT limit order with VALID SL/TP creates bracket order.

        For SHORT positions:
        - SL must be > fill price
        - TP must be < fill price

        This is a positive test to confirm valid SL/TP still works.
        """
        # Create initial SHORT position - the bracket takes the direction of the open
        # position, so a SHORT position is what makes SL > fill > TP the valid ordering.
        self.create_test_position(order_type=OrderType.SHORT, leverage=-0.4)

        # Create SHORT limit order with VALID SL/TP
        # Expected fill price ~52000
        # SL=54000 > 52000 (valid)
        # TP=48000 < 52000 (valid)
        limit_order = self.create_limit_order(
            order_type=OrderType.SHORT,
            limit_price=51000.0,
            leverage=-0.2,
            stop_loss=54000.0,  # VALID: > fill price
            take_profit=48000.0  # VALID: < fill price
        )

        # Inject None to prevent immediate fill
        self.inject_price_data(self.DEFAULT_TRADE_PAIR, None)

        # Submit order
        self.limit_order_client.process_limit_order(self.DEFAULT_MINER_HOTKEY, limit_order)

        # Fill limit order at ~52000
        trigger_price_source = self.create_price_source(52000.0, bid=52000.0, ask=52000.0)
        self.inject_price_data(self.DEFAULT_TRADE_PAIR, trigger_price_source)
        self.set_market_open(is_open=True)

        self.limit_order_client.check_and_fill_limit_orders()

        # Verify bracket order WAS created (valid SL/TP accepted)
        bracket_orders = self.limit_order_client.get_limit_orders_for_trade_pair(
            self.DEFAULT_TRADE_PAIR.trade_pair_id
        ).get(self.DEFAULT_MINER_HOTKEY, [])
        self.assertEqual(len(bracket_orders), 1, "Valid SL/TP should create bracket order")

        # Verify bracket order has correct values
        bracket_order = bracket_orders[0]
        self.assertEqual(bracket_order['stop_loss'], 54000.0)
        self.assertEqual(bracket_order['take_profit'], 48000.0)
        self.assertEqual(bracket_order['src'], OrderSource.BRACKET_UNFILLED)


    # ============================================================================
    # Pre-market / after-hours: LIMIT orders fill on Nasdaq Basic round-lot trades
    # ============================================================================

    def enter_session(self, session='post'):
        self.live_price_fetcher_client.set_test_market_open(False)
        self.live_price_fetcher_client.set_test_equity_session(session)

    def inject_trade(self, price, t_ms=None):
        self.inject_price_data(self.DEFAULT_TRADE_PAIR, PriceSource(
            source=NASDAQ_BASIC_TRADE_SOURCE, open=price, close=price, high=price, low=price, vwap=price,
            start_ms=t_ms if t_ms is not None else TimeUtil.now_in_millis(), websocket=True, bid=price, ask=price))

    def unfilled_orders(self):
        return self.limit_order_client.get_limit_orders_for_trade_pair(
            self.DEFAULT_TRADE_PAIR.trade_pair_id).get(self.DEFAULT_MINER_HOTKEY, [])

    def submit_in_session(self, order, session='post'):
        self.enter_session(session)
        result = self.limit_order_client.process_limit_order(self.DEFAULT_MINER_HOTKEY, order)
        self.assertEqual(result["status"], "success")
        self.assertEqual(len(self.unfilled_orders()), 1, "No immediate fill outside regular hours")
        # The daemon runs continuously in production; one pass observes the session and the order's arrival
        # before any trade is injected
        self.daemon_pass()

    def daemon_pass(self):
        self.limit_order_client.check_and_fill_limit_orders()

    def last_fill(self):
        position = self.position_client.get_open_position_for_trade_pair(self.DEFAULT_MINER_HOTKEY,
                                                                         self.DEFAULT_TRADE_PAIR.trade_pair_id)
        return position.orders[-1]

    def test_after_hours_marketable_on_arrival_fills_at_trade_price(self):
        self.create_test_position(order_type=OrderType.LONG, leverage=0.3)
        self.submit_in_session(self.create_limit_order(order_type=OrderType.LONG, limit_price=48000.0, leverage=0.2))

        # The first trade after the order is already through the limit: the order was marketable on arrival
        self.inject_trade(47900.0)
        self.daemon_pass()

        self.assertEqual(self.unfilled_orders(), [])
        filled = self.last_fill()
        self.assertEqual(filled.src, OrderSource.LIMIT_FILLED)
        self.assertEqual(filled.price, 47900.0, "Marketable on arrival: limit or better, at the first trade")
        self.assertEqual(filled.limit_price, 48000.0, "The miner's limit is kept for auditing the fill")

    def test_after_hours_resting_order_fills_at_limit_price(self):
        self.create_test_position(order_type=OrderType.LONG, leverage=0.3)
        self.submit_in_session(self.create_limit_order(order_type=OrderType.LONG, limit_price=48000.0, leverage=0.2))

        self.inject_trade(48100.0)  # first trade after arrival is not through the limit: the order rests
        self.daemon_pass()
        self.assertEqual(len(self.unfilled_orders()), 1)

        self.inject_trade(47900.0)
        self.daemon_pass()
        self.assertEqual(self.unfilled_orders(), [])
        self.assertEqual(self.last_fill().price, 48000.0, "A resting order fills at the miner's limit price")
        self.assertEqual(self.last_fill().limit_price, 48000.0)

    def test_overnight_order_marketable_at_pre_market_open(self):
        # Submitted while closed; it arrives when pre-market opens and the market is already below the limit
        self.create_test_position(order_type=OrderType.LONG, leverage=0.3)
        self.submit_in_session(self.create_limit_order(order_type=OrderType.LONG, limit_price=48000.0, leverage=0.2),
                               session='closed')
        self.enter_session('pre')
        self.daemon_pass()  # session opens

        self.inject_trade(47900.0)
        self.daemon_pass()
        self.assertEqual(self.unfilled_orders(), [])
        self.assertEqual(self.last_fill().price, 47900.0)

    def test_order_carried_over_from_regular_session_rests(self):
        self.create_test_position(order_type=OrderType.LONG, leverage=0.3)
        self.inject_price_data(self.DEFAULT_TRADE_PAIR, None)
        self.live_price_fetcher_client.set_test_market_open(True)
        self.live_price_fetcher_client.set_test_equity_session('regular')
        result = self.limit_order_client.process_limit_order(
            self.DEFAULT_MINER_HOTKEY, self.create_limit_order(order_type=OrderType.LONG, limit_price=48000.0, leverage=0.2))
        self.assertEqual(result["status"], "success")
        self.daemon_pass()  # resting on the book during the regular session

        self.enter_session('post')
        self.daemon_pass()
        self.inject_trade(47900.0)
        self.daemon_pass()
        self.assertEqual(self.unfilled_orders(), [])
        self.assertEqual(self.last_fill().price, 48000.0, "Carried over from an earlier session: resting")

    def test_order_submitted_before_server_start_rests(self):
        # The server cannot know which trades such an order already rested through, so it is resting
        self.create_test_position(order_type=OrderType.LONG, leverage=0.3)
        order = self.create_limit_order(order_type=OrderType.LONG, limit_price=48000.0, leverage=0.2)
        order.processed_ms = TimeUtil.now_in_millis() - 2 * 60 * 60 * 1000
        self.submit_in_session(order)

        self.inject_trade(47900.0)
        self.daemon_pass()
        self.assertEqual(self.unfilled_orders(), [])
        self.assertEqual(self.last_fill().price, 48000.0)

    def test_edit_makes_the_order_arrive_again(self):
        self.create_test_position(order_type=OrderType.LONG, leverage=0.3)
        order = self.create_limit_order(order_type=OrderType.LONG, limit_price=47000.0, leverage=0.2)
        self.submit_in_session(order)
        self.inject_trade(47900.0)  # not through 47000: the order rests
        self.daemon_pass()
        self.assertEqual(len(self.unfilled_orders()), 1)

        edited = self.create_limit_order(order_type=OrderType.LONG, limit_price=48000.0, leverage=0.2,
                                         order_uuid=order.order_uuid)
        result = self.limit_order_client.process_limit_order(self.DEFAULT_MINER_HOTKEY, edited, is_edit=True)
        self.assertEqual(result["status"], "success")
        self.daemon_pass()  # the edited order arrives
        self.inject_trade(47950.0)
        self.daemon_pass()
        self.assertEqual(self.unfilled_orders(), [])
        self.assertEqual(self.last_fill().price, 47950.0, "Edited order was marketable on arrival")

    def test_pre_market_short_marketable_fills_at_trade_price(self):
        self.create_test_position(order_type=OrderType.LONG, leverage=0.3)
        self.submit_in_session(self.create_limit_order(order_type=OrderType.SHORT, limit_price=52000.0, leverage=-0.1),
                               session='pre')
        self.inject_trade(52100.0)
        self.daemon_pass()
        self.assertEqual(self.unfilled_orders(), [])
        self.assertEqual(self.last_fill().price, 52100.0)

    def test_pre_market_trade_at_limit_fills_short(self):
        self.create_test_position(order_type=OrderType.LONG, leverage=0.3)
        self.submit_in_session(self.create_limit_order(order_type=OrderType.SHORT, limit_price=52000.0, leverage=-0.1),
                               session='pre')

        self.inject_trade(52000.0)
        self.limit_order_client.check_and_fill_limit_orders()

        self.assertEqual(self.unfilled_orders(), [])
        position = self.position_client.get_open_position_for_trade_pair(self.DEFAULT_MINER_HOTKEY,
                                                                         self.DEFAULT_TRADE_PAIR.trade_pair_id)
        self.assertEqual(position.orders[-1].price, 52000.0)

    def test_after_hours_trade_not_through_limit_does_not_fill(self):
        self.create_test_position(order_type=OrderType.LONG, leverage=0.3)
        self.submit_in_session(self.create_limit_order(order_type=OrderType.LONG, limit_price=48000.0, leverage=0.2))
        self.inject_trade(48100.0)
        self.limit_order_client.check_and_fill_limit_orders()
        self.assertEqual(len(self.unfilled_orders()), 1)

    def test_after_hours_trade_before_order_ignored(self):
        self.create_test_position(order_type=OrderType.LONG, leverage=0.3)
        order = self.create_limit_order(order_type=OrderType.LONG, limit_price=48000.0, leverage=0.2)
        self.submit_in_session(order)
        self.inject_trade(47900.0, t_ms=order.processed_ms - 1000)
        self.limit_order_client.check_and_fill_limit_orders()
        self.assertEqual(len(self.unfilled_orders()), 1)

    def test_after_hours_without_nasdaq_trades_does_not_fill(self):
        self.create_test_position(order_type=OrderType.LONG, leverage=0.3)
        self.submit_in_session(self.create_limit_order(order_type=OrderType.LONG, limit_price=48000.0, leverage=0.2))
        # A non-trade price that crosses the limit (e.g. FMV) does not fill outside regular hours
        self.inject_price_data(self.DEFAULT_TRADE_PAIR, self.create_price_source(47000.0))
        self.limit_order_client.check_and_fill_limit_orders()
        self.assertEqual(len(self.unfilled_orders()), 1)

    def test_after_hours_stop_limit_waits_for_regular_session(self):
        self.create_test_position(order_type=OrderType.LONG, leverage=0.3)
        stop_limit = Order(
            trade_pair=self.DEFAULT_TRADE_PAIR, order_uuid=f"stop_limit_{TimeUtil.now_in_millis()}",
            processed_ms=TimeUtil.now_in_millis(), price=0.0, order_type=OrderType.LONG, leverage=0.2,
            execution_type=ExecutionType.STOP_LIMIT, stop_price=52000.0, stop_condition=StopCondition.GTE,
            limit_price=52500.0, src=OrderSource.STOP_LIMIT_UNFILLED)
        self.submit_in_session(stop_limit)
        self.inject_trade(52100.0)  # would trigger the stop in regular hours
        self.limit_order_client.check_and_fill_limit_orders()
        orders = self.unfilled_orders()
        self.assertEqual([o['src'] for o in orders], [OrderSource.STOP_LIMIT_UNFILLED])

    def test_closed_session_does_not_fill(self):
        self.create_test_position(order_type=OrderType.LONG, leverage=0.3)
        self.submit_in_session(self.create_limit_order(order_type=OrderType.LONG, limit_price=48000.0, leverage=0.2),
                               session='closed')
        self.inject_trade(47900.0)
        self.limit_order_client.check_and_fill_limit_orders()
        self.assertEqual(len(self.unfilled_orders()), 1)


class TestFlatAllBracketScope(TestBase):
    """
    INTEGRATION TESTS for FLAT_ALL through OrderProcessor, against the market order and limit order
    servers with nothing mocked: a FLAT_ALL cancels the bracket orders of the positions it closed
    and leaves the stop loss of every other position resting.

    Each test starts with a BTC, an ETH and a SOL position, each opened with a stop loss.
    """

    orchestrator = None
    live_price_fetcher_client = None
    metagraph_client = None
    position_client = None
    limit_order_client = None
    market_order_client = None
    miner_account_client = None
    processor = None

    MINER_HOTKEY = "flat_all_test_miner"
    BTC = TradePair.BTCUSDC.trade_pair_id
    ETH = TradePair.ETHUSDC.trade_pair_id
    SOL = TradePair.SOLUSDC.trade_pair_id
    TRADE_PAIRS = (TradePair.BTCUSDC, TradePair.ETHUSDC, TradePair.SOLUSDC)
    # Every pair is priced at 50000 by the test price fallback, so this stop loss rests untriggered
    STOP_LOSS = 40000.0

    @classmethod
    def setUpClass(cls):
        cls.orchestrator = ServerOrchestrator.get_instance()
        secrets = ValiUtils.get_secrets(running_unit_tests=True)
        cls.orchestrator.start_all_servers(mode=ServerMode.TESTING, secrets=secrets)

        cls.live_price_fetcher_client = cls.orchestrator.get_client('live_price_fetcher')
        cls.metagraph_client = cls.orchestrator.get_client('metagraph')
        cls.position_client = cls.orchestrator.get_client('position_manager')
        cls.limit_order_client = cls.orchestrator.get_client('limit_order')
        cls.market_order_client = cls.orchestrator.get_client('market_order')
        cls.miner_account_client = cls.orchestrator.get_client('miner_account')
        # The clients the validator hands its own OrderProcessor
        cls.processor = OrderProcessor(
            limit_order_client=cls.limit_order_client,
            market_order_client=cls.market_order_client,
            miner_account_client=cls.miner_account_client,
        )

    def setUp(self):
        self.orchestrator.clear_all_test_data()
        self.metagraph_client.set_hotkeys([self.MINER_HOTKEY])
        self.now_ms = TimeUtil.now_in_millis()
        self.position_uuids = {
            trade_pair.trade_pair_id: self.open_with_a_stop_loss(trade_pair, self.now_ms) for trade_pair in self.TRADE_PAIRS
        }
        self.assertEqual(self.open_pairs(), [self.BTC, self.ETH, self.SOL])
        self.assertEqual(self.pairs_with_a_stop_loss(), [self.BTC, self.ETH, self.SOL])

    def tearDown(self):
        self.orchestrator.clear_all_test_data()

    def open_with_a_stop_loss(self, trade_pair, now_ms):
        """Open a LONG position with a stop loss attached, the way a trader does. Returns its position uuid."""
        result = self.processor.process_vanta_signal(
            self.MINER_HOTKEY,
            Signal(trade_pair=trade_pair, order_type=OrderType.LONG, value=500.0,
                   bracket_orders=[{"stop_loss": self.STOP_LOSS}]),
            f"open_{trade_pair.trade_pair_id}_{now_ms}",
            now_ms,
        )
        return result.updated_position.position_uuid

    def close_without_the_bracket_cancel(self, position_uuids=None, close_all=False):
        """A FLAT_ALL whose closes are committed and whose caller never reaches the bracket cancel:
        the processor timed out waiting for close_positions, or died right after it."""
        return self.market_order_client.close_positions(
            hotkey=self.MINER_HOTKEY, position_uuids=position_uuids, close_all=close_all, now_ms=self.now_ms + 1000
        )

    def open_pairs(self):
        positions = self.position_client.get_positions_for_hotkeys(
            [self.MINER_HOTKEY], only_open_positions=True
        ).get(self.MINER_HOTKEY) or []
        return sorted(p.trade_pair.trade_pair_id for p in positions)

    def pairs_with_a_stop_loss(self):
        """The trade pair of every bracket order still resting for the miner."""
        orders = self.limit_order_client.to_dashboard_dict(self.MINER_HOTKEY) or []
        for order in orders:
            self.assertEqual(order['execution_type'], 'BRACKET')
            self.assertEqual(order['stop_loss'], self.STOP_LOSS)
        return sorted(order['trade_pair_id'] for order in orders)

    def flat_all(self, order_uuid, processor=None, now_ms=None):
        result = (processor or self.processor).process_vanta_signal(
            self.MINER_HOTKEY, Signal(execution_type=ExecutionType.FLAT_ALL), order_uuid, now_ms or self.now_ms + 1000
        )
        self.assertEqual(result.execution_type, ExecutionType.FLAT_ALL)

    def test_flat_all_of_one_position_keeps_the_stop_losses_of_the_others(self):
        """Closing SOL by its position uuid used to cancel the stop losses on BTC and ETH as well."""
        self.flat_all(self.position_uuids[self.SOL])

        self.assertEqual(self.open_pairs(), [self.BTC, self.ETH])
        self.assertEqual(self.pairs_with_a_stop_loss(), [self.BTC, self.ETH])

    def test_flat_all_of_a_uuid_list_cancels_only_the_listed_positions_brackets(self):
        self.flat_all(f"{self.position_uuids[self.BTC]}, {self.position_uuids[self.SOL]}")

        self.assertEqual(self.open_pairs(), [self.ETH])
        self.assertEqual(self.pairs_with_a_stop_loss(), [self.ETH])

    def test_flat_all_matching_no_position_cancels_no_bracket(self):
        for order_uuid in ("not_a_position_uuid", ""):
            with self.subTest(order_uuid=order_uuid):
                self.flat_all(order_uuid)

                self.assertEqual(self.open_pairs(), [self.BTC, self.ETH, self.SOL])
                self.assertEqual(self.pairs_with_a_stop_loss(), [self.BTC, self.ETH, self.SOL])

    def test_flat_all_all_cancels_the_brackets_of_every_position(self):
        self.flat_all("ALL")

        self.assertEqual(self.open_pairs(), [])
        self.assertEqual(self.pairs_with_a_stop_loss(), [])

    def test_flat_all_in_a_closed_market_closes_nothing_and_keeps_every_stop_loss(self):
        """FLAT_ALL skips positions whose market is closed; they stay open, so their brackets stay."""
        self.live_price_fetcher_client.set_test_market_open(False)

        self.flat_all("ALL")

        self.assertEqual(self.open_pairs(), [self.BTC, self.ETH, self.SOL])
        self.assertEqual(self.pairs_with_a_stop_loss(), [self.BTC, self.ETH, self.SOL])

    def test_resent_flat_all_cancels_the_brackets_its_first_attempt_left_behind(self):
        sol_uuid = self.position_uuids[self.SOL]
        self.assertEqual(self.close_without_the_bracket_cancel([sol_uuid]), [self.SOL])
        self.assertEqual(self.open_pairs(), [self.BTC, self.ETH])
        self.assertEqual(self.pairs_with_a_stop_loss(), [self.BTC, self.ETH, self.SOL])

        # The trader gets no answer and sends the same FLAT_ALL again. Nothing is open under that
        # uuid any more, and the stop loss its position left behind is cancelled all the same
        self.flat_all(sol_uuid, now_ms=self.now_ms + 2000)

        self.assertEqual(self.open_pairs(), [self.BTC, self.ETH])
        self.assertEqual(self.pairs_with_a_stop_loss(), [self.BTC, self.ETH])

    def test_resent_flat_all_keeps_the_brackets_of_a_pair_reopened_since(self):
        sol_uuid = self.position_uuids[self.SOL]
        self.close_without_the_bracket_cancel([sol_uuid])
        # Before the resend arrives, a new SOL position is opened with a stop loss of its own
        reopened_ms = self.now_ms + 1000 + ValiConfig.ORDER_COOLDOWN_MS + 1
        new_sol_uuid = self.open_with_a_stop_loss(TradePair.SOLUSDC, reopened_ms)
        self.assertNotEqual(new_sol_uuid, sol_uuid)
        self.assertEqual(self.pairs_with_a_stop_loss(), [self.BTC, self.ETH, self.SOL, self.SOL])

        self.flat_all(sol_uuid, now_ms=reopened_ms + 1000)

        # SOL has an open position: none of the brackets on the pair is touched, and it stays open
        self.assertEqual(self.open_pairs(), [self.BTC, self.ETH, self.SOL])
        self.assertEqual(self.pairs_with_a_stop_loss(), [self.BTC, self.ETH, self.SOL, self.SOL])
        open_sol = self.position_client.get_open_position_for_trade_pair(self.MINER_HOTKEY, self.SOL)
        self.assertEqual(open_sol.position_uuid, new_sol_uuid)

    def test_resent_flat_all_all_leaves_the_brackets_to_the_limit_order_daemon(self):
        """The limit of the resend: "ALL" names no position, so with nothing open it reports nothing
        to cancel. The limit order daemon cancels brackets whose pair has no open position."""
        self.assertEqual(sorted(self.close_without_the_bracket_cancel(close_all=True)), [self.BTC, self.ETH, self.SOL])
        self.assertEqual(self.open_pairs(), [])

        self.flat_all("ALL", now_ms=self.now_ms + 2000)

        self.assertEqual(self.pairs_with_a_stop_loss(), [self.BTC, self.ETH, self.SOL])

    def test_flat_all_keeps_the_stop_loss_of_a_position_it_failed_to_close(self):
        """ETH's close fails inside the market order manager: ETH stays open, so its stop loss must stay too."""
        manager = MarketOrderManager(False, running_unit_tests=True)
        processor = OrderProcessor(
            limit_order_client=self.limit_order_client,
            market_order_client=manager,
            miner_account_client=self.miner_account_client,
        )
        execute_order = manager.execute_order

        def fail_eth(*args, **kwargs):
            if kwargs["trade_pair"] == TradePair.ETHUSDC:
                raise SignalException("Order Rejected: no live prices being found for ETHUSDC. Please try again.")
            return execute_order(*args, **kwargs)

        with patch.object(manager, "execute_order", side_effect=fail_eth):
            self.flat_all("ALL", processor=processor)

        self.assertEqual(self.open_pairs(), [self.ETH])
        self.assertEqual(self.pairs_with_a_stop_loss(), [self.ETH])


if __name__ == '__main__':
    unittest.main()
