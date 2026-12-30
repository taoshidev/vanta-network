# developer: Taoshidev
# Copyright (c) 2024 Taoshi Inc
"""
Market order manager tests using the client/server architecture.

MarketOrderManager's current surface is execute_order() (with internal
_apply_order()), close_positions(), enforce_order_cooldown(),
clear_order_cooldown_cache(), and the static _is_effective_close(). This
covers all of them: pure-logic unit tests for cooldown/effective-close,
and ServerOrchestrator-backed integration tests for order execution and
position closing.
"""
from unittest.mock import patch

from shared_objects.rpc.server_orchestrator import ServerOrchestrator, ServerMode
from tests.vali_tests.base_objects.test_base import TestBase
from time_util.time_util import TimeUtil
from vali_objects.enums.execution_type_enum import ExecutionType
from vali_objects.enums.miner_bucket_enum import MinerBucket
from vali_objects.enums.miner_asset_class_enum import MinerAssetClass
from vali_objects.enums.order_type_enum import OrderType
from vali_objects.exceptions.signal_exception import SignalException
from vali_objects.vali_dataclasses.position import Position
from vali_objects.utils.market_order.market_order_manager import MarketOrderManager
from vali_objects.utils.limit_order.order_utils import OrderSize
from vali_objects.utils.vali_utils import ValiUtils
from vali_objects.vali_config import TradePair, ValiConfig
from vali_objects.vali_dataclasses.order import Order
from vali_objects.enums.order_source_enum import OrderSource
from vali_objects.vali_dataclasses.price_source import PriceSource
from data_generator.polygon_nasdaq_basic_data_service import NASDAQ_BASIC_SOURCE
from vali_objects.vali_dataclasses.price_source import NASDAQ_BASIC_TRADE_SOURCE


class TestMarketOrderManager(TestBase):
    """
    Integration tests for Market Order Manager using ServerOrchestrator.

    Servers start once (via singleton orchestrator) and are shared across
    all test methods/classes; per-test isolation comes from clearing data
    state rather than restarting servers.
    """

    orchestrator = None
    live_price_fetcher_client = None
    metagraph_client = None
    position_client = None
    market_order_manager = None

    DEFAULT_MINER_HOTKEY = "test_miner"
    # BTCUSD is a blocked/deprecated native pair; MarketOrderManager itself doesn't
    # enforce is_blocked (that lives in OrderProcessor.validate), but BTCUSDC keeps
    # these tests aligned with the currently-tradable pair.
    DEFAULT_TRADE_PAIR = TradePair.BTCUSDC

    @classmethod
    def setUpClass(cls):
        cls.orchestrator = ServerOrchestrator.get_instance()

        secrets = ValiUtils.get_secrets(running_unit_tests=True)
        cls.orchestrator.start_all_servers(
            mode=ServerMode.TESTING,
            secrets=secrets
        )

        cls.live_price_fetcher_client = cls.orchestrator.get_client('live_price_fetcher')
        cls.metagraph_client = cls.orchestrator.get_client('metagraph')
        cls.position_client = cls.orchestrator.get_client('position_manager')

        cls.market_order_manager = MarketOrderManager(False, running_unit_tests=True)

        cls.metagraph_client.set_hotkeys([cls.DEFAULT_MINER_HOTKEY])

    @classmethod
    def tearDownClass(cls):
        pass

    def setUp(self):
        self.orchestrator.clear_all_test_data()
        self.market_order_manager.last_order_time_cache.clear()
        self.live_price_fetcher_client.clear_test_market_open()
        self.metagraph_client.set_hotkeys([self.DEFAULT_MINER_HOTKEY])

    def tearDown(self):
        self.orchestrator.clear_all_test_data()
        self.market_order_manager.last_order_time_cache.clear()
        self.live_price_fetcher_client.clear_test_market_open()

    # ============================================================================
    # Helper Methods
    # ============================================================================

    def create_test_price_source(self, price, bid=None, ask=None, start_ms=None):
        if start_ms is None:
            start_ms = TimeUtil.now_in_millis()
        if bid is None:
            bid = price - 10
        if ask is None:
            ask = price + 10

        return PriceSource(
            source='test',
            timespan_ms=0,
            open=price,
            close=price,
            vwap=None,
            high=price,
            low=price,
            start_ms=start_ms,
            websocket=True,
            lag_ms=100,
            bid=bid,
            ask=ask
        )

    def create_test_position(self, trade_pair=None, miner_hotkey=None, position_type=OrderType.LONG):
        if trade_pair is None:
            trade_pair = self.DEFAULT_TRADE_PAIR
        if miner_hotkey is None:
            miner_hotkey = self.DEFAULT_MINER_HOTKEY

        return Position(
            miner_hotkey=miner_hotkey,
            position_uuid=f"pos_{TimeUtil.now_in_millis()}",
            open_ms=TimeUtil.now_in_millis(),
            trade_pair=trade_pair,
            position_type=position_type,
            account_size=1000.0,
        )

    def execute(self, hotkey, order_uuid, order_type, price, value=None, leverage=None, quantity=None,
                bracket_pct=None, now_ms=None, trade_pair=None, enforce_cooldown=False, **kwargs):
        """Convenience wrapper: pass an explicit fill_price + price_sources so the
        manager never needs to reach into the live price fetcher for a fill."""
        if now_ms is None:
            now_ms = TimeUtil.now_in_millis()
        if trade_pair is None:
            trade_pair = self.DEFAULT_TRADE_PAIR
        price_source = self.create_test_price_source(price, start_ms=now_ms)
        order_size = OrderSize(value=value, leverage=leverage, quantity=quantity, bracket_pct=bracket_pct)
        return self.market_order_manager.execute_order(
            hotkey, order_uuid, trade_pair, ExecutionType.MARKET, order_type, order_size,
            fill_price=price, price_sources=[price_source], now_ms=now_ms,
            enforce_cooldown=enforce_cooldown, **kwargs,
        )

    # ============================================================================
    # Test: enforce_order_cooldown
    # ============================================================================

    def test_enforce_order_cooldown_first_order(self):
        now_ms = TimeUtil.now_in_millis()
        msg = self.market_order_manager.enforce_order_cooldown(
            self.DEFAULT_TRADE_PAIR.trade_pair_id, now_ms, self.DEFAULT_MINER_HOTKEY
        )
        self.assertIsNone(msg)

    def test_enforce_order_cooldown_within_cooldown_period(self):
        now_ms = TimeUtil.now_in_millis()
        cache_key = (self.DEFAULT_MINER_HOTKEY, self.DEFAULT_TRADE_PAIR.trade_pair_id)
        self.market_order_manager.last_order_time_cache[cache_key] = now_ms

        second_order_ms = now_ms + (ValiConfig.ORDER_COOLDOWN_MS // 2)
        msg = self.market_order_manager.enforce_order_cooldown(
            self.DEFAULT_TRADE_PAIR.trade_pair_id, second_order_ms, self.DEFAULT_MINER_HOTKEY
        )

        self.assertIsNotNone(msg)
        self.assertIn("too soon", msg)

    def test_enforce_order_cooldown_after_cooldown_period(self):
        now_ms = TimeUtil.now_in_millis()
        cache_key = (self.DEFAULT_MINER_HOTKEY, self.DEFAULT_TRADE_PAIR.trade_pair_id)
        self.market_order_manager.last_order_time_cache[cache_key] = now_ms

        second_order_ms = now_ms + ValiConfig.ORDER_COOLDOWN_MS + 1000
        msg = self.market_order_manager.enforce_order_cooldown(
            self.DEFAULT_TRADE_PAIR.trade_pair_id, second_order_ms, self.DEFAULT_MINER_HOTKEY
        )
        self.assertIsNone(msg)

    def test_enforce_order_cooldown_different_trade_pairs(self):
        now_ms = TimeUtil.now_in_millis()
        cache_key_btc = (self.DEFAULT_MINER_HOTKEY, TradePair.BTCUSDC.trade_pair_id)
        self.market_order_manager.last_order_time_cache[cache_key_btc] = now_ms

        msg = self.market_order_manager.enforce_order_cooldown(
            TradePair.ETHUSDC.trade_pair_id, now_ms + 100, self.DEFAULT_MINER_HOTKEY
        )
        self.assertIsNone(msg)

    def test_clear_order_cooldown_cache_requires_test_mode(self):
        production_manager = MarketOrderManager(False, running_unit_tests=False)
        with self.assertRaises(Exception):
            production_manager.clear_order_cooldown_cache()

    def test_clear_order_cooldown_cache_clears_entries(self):
        cache_key = (self.DEFAULT_MINER_HOTKEY, self.DEFAULT_TRADE_PAIR.trade_pair_id)
        self.market_order_manager.last_order_time_cache[cache_key] = TimeUtil.now_in_millis()
        self.market_order_manager.clear_order_cooldown_cache()
        self.assertEqual(len(self.market_order_manager.last_order_time_cache), 0)

    # ============================================================================
    # Test: _is_effective_close (static)
    # ============================================================================

    def test_is_effective_close_flat_order_type_always_closes(self):
        position = self.create_test_position(position_type=OrderType.LONG)
        self.assertTrue(
            MarketOrderManager._is_effective_close(position, OrderType.FLAT, -1.0, -100.0)
        )

    def test_is_effective_close_no_existing_direction_is_never_close(self):
        position = self.create_test_position(position_type=OrderType.LONG)
        position.position_type = None
        self.assertFalse(
            MarketOrderManager._is_effective_close(position, OrderType.LONG, 1.0, 100.0)
        )

    def test_is_effective_close_same_direction_is_never_close(self):
        position = self.create_test_position(position_type=OrderType.LONG)
        self.assertFalse(
            MarketOrderManager._is_effective_close(position, OrderType.LONG, 1.0, 100.0)
        )

    def test_is_effective_close_long_position_flips_to_flat_on_quantity_cross(self):
        position = self.create_test_position(position_type=OrderType.LONG)
        position.net_quantity = 1.0
        position.net_value = 1000.0
        position.unrealized_pnl = 0.0
        # SHORT order that fully offsets net_quantity.
        self.assertTrue(
            MarketOrderManager._is_effective_close(position, OrderType.SHORT, -1.0, -1000.0)
        )

    def test_is_effective_close_long_position_partial_reduce_is_not_close(self):
        position = self.create_test_position(position_type=OrderType.LONG)
        position.net_quantity = 2.0
        position.net_value = 2000.0
        position.unrealized_pnl = 0.0
        # SHORT order that only offsets part of net_quantity/net_value.
        self.assertFalse(
            MarketOrderManager._is_effective_close(position, OrderType.SHORT, -0.5, -500.0)
        )

    def test_is_effective_close_short_position_flips_to_flat_on_quantity_cross(self):
        position = self.create_test_position(position_type=OrderType.SHORT)
        position.net_quantity = -1.0
        position.net_value = -1000.0
        position.unrealized_pnl = 0.0
        self.assertTrue(
            MarketOrderManager._is_effective_close(position, OrderType.LONG, 1.0, 1000.0)
        )

    def test_is_effective_close_short_position_partial_reduce_is_not_close(self):
        position = self.create_test_position(position_type=OrderType.SHORT)
        position.net_quantity = -2.0
        position.net_value = -2000.0
        position.unrealized_pnl = 0.0
        self.assertFalse(
            MarketOrderManager._is_effective_close(position, OrderType.LONG, 0.5, 500.0)
        )

    # ============================================================================
    # Test: execute_order
    # ============================================================================

    def test_execute_order_creates_new_position_for_long(self):
        order, position = self.execute(self.DEFAULT_MINER_HOTKEY, "uuid_long", OrderType.LONG, 50000.0, value=500.0)

        self.assertIsNotNone(order)
        self.assertIsNotNone(position)
        self.assertEqual(position.miner_hotkey, self.DEFAULT_MINER_HOTKEY)
        self.assertEqual(position.trade_pair, self.DEFAULT_TRADE_PAIR)
        self.assertEqual(position.position_uuid, "uuid_long")
        self.assertEqual(position.position_type, OrderType.LONG)
        self.assertFalse(position.is_closed_position)
        self.assertEqual(order.order_type, OrderType.LONG)
        self.assertEqual(order.price, 50000.0)

    def test_execute_order_creates_new_position_for_short(self):
        # SHORT orders arrive with a pre-negated size (Signal validation negates it
        # upstream before MarketOrderManager ever sees it); OrderSize sign, not
        # order_type, determines buy/sell direction inside _apply_order.
        order, position = self.execute(self.DEFAULT_MINER_HOTKEY, "uuid_short", OrderType.SHORT, 50000.0, value=-500.0)

        self.assertIsNotNone(position)
        self.assertEqual(position.position_type, OrderType.SHORT)
        self.assertFalse(position.is_closed_position)

    def test_execute_order_flat_with_no_position_returns_none(self):
        result = self.execute(self.DEFAULT_MINER_HOTKEY, "uuid_flat", OrderType.FLAT, 50000.0, quantity=0.0)
        self.assertIsNone(result)

    def test_execute_order_adds_to_existing_position(self):
        _, position = self.execute(self.DEFAULT_MINER_HOTKEY, "uuid_1", OrderType.LONG, 50000.0, value=500.0)
        now_ms2 = TimeUtil.now_in_millis() + 1
        _, position2 = self.execute(
            self.DEFAULT_MINER_HOTKEY, "uuid_2", OrderType.LONG, 51000.0, value=300.0, now_ms=now_ms2
        )

        self.assertEqual(position2.position_uuid, position.position_uuid)
        self.assertEqual(len(position2.orders), 2)

    def test_execute_order_partial_reduce_keeps_position_open(self):
        _, position = self.execute(self.DEFAULT_MINER_HOTKEY, "uuid_1", OrderType.LONG, 50000.0, value=800.0)
        now_ms2 = TimeUtil.now_in_millis() + 1
        _, position2 = self.execute(
            self.DEFAULT_MINER_HOTKEY, "uuid_2", OrderType.SHORT, 50000.0, value=-200.0, now_ms=now_ms2
        )

        self.assertEqual(position2.position_uuid, position.position_uuid)
        self.assertFalse(position2.is_closed_position)
        self.assertEqual(position2.position_type, OrderType.LONG)

    def test_execute_order_full_close_via_bracket_pct(self):
        _, position = self.execute(self.DEFAULT_MINER_HOTKEY, "uuid_1", OrderType.LONG, 50000.0, value=500.0)
        now_ms2 = TimeUtil.now_in_millis() + 1

        order2, position2 = self.execute(
            self.DEFAULT_MINER_HOTKEY, "uuid_close", OrderType.FLAT, 50000.0, bracket_pct=1.0, now_ms=now_ms2
        )

        self.assertEqual(order2.order_type, OrderType.FLAT)
        self.assertTrue(position2.is_closed_position)
        self.assertEqual(position2.position_uuid, position.position_uuid)

    def test_execute_order_enforces_cooldown(self):
        self.execute(self.DEFAULT_MINER_HOTKEY, "uuid_1", OrderType.LONG, 50000.0, value=500.0, enforce_cooldown=True)

        now_ms2 = TimeUtil.now_in_millis() + 100
        with self.assertRaises(SignalException) as ctx:
            self.execute(
                self.DEFAULT_MINER_HOTKEY, "uuid_2", OrderType.LONG, 50000.0, value=500.0,
                now_ms=now_ms2, enforce_cooldown=True,
            )
        self.assertIn("too soon", str(ctx.exception))

    def test_execute_order_bypasses_cooldown_when_disabled(self):
        self.execute(self.DEFAULT_MINER_HOTKEY, "uuid_1", OrderType.LONG, 50000.0, value=500.0, enforce_cooldown=True)

        now_ms2 = TimeUtil.now_in_millis() + 100
        # Should not raise, since enforce_cooldown=False bypasses the check.
        order, position = self.execute(
            self.DEFAULT_MINER_HOTKEY, "uuid_2", OrderType.LONG, 50000.0, value=500.0,
            now_ms=now_ms2, enforce_cooldown=False,
        )
        self.assertIsNotNone(order)

    def test_execute_order_market_closed_raises(self):
        self.live_price_fetcher_client.set_test_market_open(False)
        with self.assertRaises(SignalException) as ctx:
            self.execute(
                self.DEFAULT_MINER_HOTKEY, "uuid_1", OrderType.LONG, 50000.0, value=500.0,
                trade_pair=TradePair.EURUSD,
            )
        self.assertIn("currently closed", str(ctx.exception))

    def test_execute_order_max_orders_per_position_rejects(self):
        existing_position = self.create_test_position(position_type=OrderType.LONG)
        now_ms = TimeUtil.now_in_millis()
        for i in range(ValiConfig.MAX_ORDERS_PER_POSITION):
            order = Order(
                trade_pair=self.DEFAULT_TRADE_PAIR,
                order_type=OrderType.LONG,
                leverage=0.01,
                price=50000.0,
                processed_ms=now_ms + i,
                order_uuid=f"order_{i}",
                execution_type=ExecutionType.MARKET,
            )
            existing_position.orders.append(order)
        existing_position.rebuild_position_with_updated_orders(self.live_price_fetcher_client)
        self.position_client.save_miner_position(existing_position)

        now_ms2 = now_ms + ValiConfig.MAX_ORDERS_PER_POSITION + 1000
        with self.assertRaises(SignalException) as ctx:
            self.execute(
                self.DEFAULT_MINER_HOTKEY, "new_order", OrderType.LONG, 51000.0, value=500.0, now_ms=now_ms2
            )
        self.assertIn("order limit", str(ctx.exception))

        # The position is left untouched: no new position, no auto-close order.
        all_positions = self.position_client.get_positions_for_one_hotkey(self.DEFAULT_MINER_HOTKEY)
        self.assertEqual(len(all_positions), 1)
        self.assertEqual(all_positions[0].position_uuid, existing_position.position_uuid)
        self.assertFalse(all_positions[0].is_closed_position)
        self.assertEqual(len(all_positions[0].orders), ValiConfig.MAX_ORDERS_PER_POSITION)

    def test_execute_order_multiple_miners_isolated(self):
        miner2 = "miner2"
        self.metagraph_client.set_hotkeys([self.DEFAULT_MINER_HOTKEY, miner2])

        _, pos1 = self.execute(self.DEFAULT_MINER_HOTKEY, "m1_order", OrderType.LONG, 50000.0, value=500.0)
        _, pos2 = self.execute(miner2, "m2_order", OrderType.LONG, 50000.0, value=500.0)

        self.assertNotEqual(pos1.miner_hotkey, pos2.miner_hotkey)
        self.assertNotEqual(pos1.position_uuid, pos2.position_uuid)

    def test_execute_order_trigger_price_caps_unfavorable_slippage(self):
        # Slippage would push the LONG fill from 100 to 110, past the trigger (limit/TP/SL)
        # boundary of 105 - the fill must be capped at the boundary with slippage zeroed out.
        order, _ = self.execute(
            self.DEFAULT_MINER_HOTKEY, "uuid_capped", OrderType.LONG, 100.0, value=1000.0,
            slippage=0.10, trigger_price=105.0,
        )
        self.assertEqual(order.price, 105.0)
        self.assertEqual(order.slippage, 0)

        # Same slippage, but the trigger boundary (200) is beyond the natural fill (110) -
        # the more favorable natural market price passes through untouched.
        order2, _ = self.execute(
            self.DEFAULT_MINER_HOTKEY, "uuid_uncapped", OrderType.LONG, 100.0, value=1000.0,
            slippage=0.10, trigger_price=200.0, trade_pair=TradePair.ETHUSDC,
        )
        self.assertEqual(order2.price, 100.0)
        self.assertEqual(order2.slippage, 0.10)

    def test_execute_order_multiple_trade_pairs(self):
        _, btc_pos = self.execute(
            self.DEFAULT_MINER_HOTKEY, "btc_order", OrderType.LONG, 50000.0, value=500.0,
            trade_pair=TradePair.BTCUSDC,
        )
        now_ms2 = TimeUtil.now_in_millis() + 1
        _, eth_pos = self.execute(
            self.DEFAULT_MINER_HOTKEY, "eth_order", OrderType.LONG, 3000.0, value=500.0,
            trade_pair=TradePair.ETHUSDC, now_ms=now_ms2,
        )

        self.assertNotEqual(btc_pos.trade_pair, eth_pos.trade_pair)
        self.assertNotEqual(btc_pos.position_uuid, eth_pos.position_uuid)

    # ============================================================================
    # Test: close_positions
    # ============================================================================

    def test_close_positions_closes_all(self):
        trade_pairs = [TradePair.BTCUSDC, TradePair.ETHUSDC, TradePair.SOLUSDC]
        now_ms = TimeUtil.now_in_millis()

        for i, trade_pair in enumerate(trade_pairs):
            self.execute(
                self.DEFAULT_MINER_HOTKEY, f"position_{i}", OrderType.LONG, 1000.0 + i * 10, value=500.0,
                trade_pair=trade_pair, now_ms=now_ms + i,
            )

        open_positions_before = self.position_client.get_positions_for_hotkeys(
            [self.DEFAULT_MINER_HOTKEY], only_open_positions=True
        ).get(self.DEFAULT_MINER_HOTKEY)
        self.assertEqual(len(open_positions_before), 3)

        closed = self.market_order_manager.close_positions(
            hotkey=self.DEFAULT_MINER_HOTKEY, close_all=True, now_ms=now_ms + 10000
        )

        # The closed pairs come back as plain trade_pair_id strings (they cross RPC)
        self.assertEqual(sorted(closed), sorted(tp.trade_pair_id for tp in trade_pairs))
        self.assertTrue(all(type(trade_pair_id) is str for trade_pair_id in closed))

        all_positions = self.position_client.get_positions_for_one_hotkey(self.DEFAULT_MINER_HOTKEY)
        self.assertEqual(len(all_positions), 3)
        for position in all_positions:
            self.assertTrue(position.is_closed_position)
            last_order = position.orders[-1]
            self.assertEqual(last_order.order_type, OrderType.FLAT)
            # close_positions() doesn't pass order_src, so execute_order's default (ORGANIC) applies.
            self.assertEqual(last_order.src, OrderSource.ORGANIC)

    def test_close_positions_closes_only_matching_uuids(self):
        now_ms = TimeUtil.now_in_millis()
        _, pos1 = self.execute(
            self.DEFAULT_MINER_HOTKEY, "keep_open", OrderType.LONG, 1000.0, value=500.0,
            trade_pair=TradePair.BTCUSDC, now_ms=now_ms,
        )
        _, pos2 = self.execute(
            self.DEFAULT_MINER_HOTKEY, "to_close", OrderType.LONG, 2000.0, value=500.0,
            trade_pair=TradePair.ETHUSDC, now_ms=now_ms + 1,
        )

        closed = self.market_order_manager.close_positions(
            hotkey=self.DEFAULT_MINER_HOTKEY, position_uuids=[pos2.position_uuid], now_ms=now_ms + 10000
        )

        self.assertEqual(closed, [TradePair.ETHUSDC.trade_pair_id])
        all_positions = self.position_client.get_positions_for_one_hotkey(self.DEFAULT_MINER_HOTKEY)
        by_uuid = {p.position_uuid: p for p in all_positions}
        self.assertFalse(by_uuid[pos1.position_uuid].is_closed_position)
        self.assertTrue(by_uuid[pos2.position_uuid].is_closed_position)

    def open_btc_eth_sol(self, now_ms):
        for i, trade_pair in enumerate((TradePair.BTCUSDC, TradePair.ETHUSDC, TradePair.SOLUSDC)):
            self.execute(
                self.DEFAULT_MINER_HOTKEY, f"position_{i}", OrderType.LONG, 1000.0 + i * 10, value=500.0,
                trade_pair=trade_pair, now_ms=now_ms + i,
            )

    def open_trade_pair_ids(self):
        positions = self.position_client.get_positions_for_hotkeys(
            [self.DEFAULT_MINER_HOTKEY], only_open_positions=True
        ).get(self.DEFAULT_MINER_HOTKEY) or []
        return sorted(p.trade_pair.trade_pair_id for p in positions)

    def test_close_positions_leaves_out_a_pair_whose_close_failed(self):
        now_ms = TimeUtil.now_in_millis()
        self.open_btc_eth_sol(now_ms)
        execute_order = self.market_order_manager.execute_order

        def fail_eth(*args, **kwargs):
            if kwargs["trade_pair"] == TradePair.ETHUSDC:
                raise SignalException("Order Rejected: no live prices being found for ETHUSDC. Please try again.")
            return execute_order(*args, **kwargs)

        with patch.object(self.market_order_manager, "execute_order", side_effect=fail_eth):
            closed = self.market_order_manager.close_positions(
                hotkey=self.DEFAULT_MINER_HOTKEY, close_all=True, now_ms=now_ms + 10000
            )

        # ETH is still open, so it must not be reported: the caller cancels brackets on what is listed
        self.assertEqual(sorted(closed), [TradePair.BTCUSDC.trade_pair_id, TradePair.SOLUSDC.trade_pair_id])
        self.assertEqual(self.open_trade_pair_ids(), [TradePair.ETHUSDC.trade_pair_id])

    def test_close_positions_leaves_out_a_position_that_was_no_longer_open(self):
        now_ms = TimeUtil.now_in_millis()
        self.open_btc_eth_sol(now_ms)
        execute_order = self.market_order_manager.execute_order

        def eth_already_closed(*args, **kwargs):
            if kwargs["trade_pair"] == TradePair.ETHUSDC:
                # Something else (a stop loss, another FLAT) closes ETH between the listing and its
                # turn, so the FLAT finds no open position and returns None
                execute_order(
                    self.DEFAULT_MINER_HOTKEY, "eth_closed_elsewhere", TradePair.ETHUSDC, ExecutionType.MARKET,
                    OrderType.FLAT, OrderSize(), now_ms=now_ms + 5000, enforce_cooldown=False,
                )
            return execute_order(*args, **kwargs)

        with patch.object(self.market_order_manager, "execute_order", side_effect=eth_already_closed):
            closed = self.market_order_manager.close_positions(
                hotkey=self.DEFAULT_MINER_HOTKEY, close_all=True, now_ms=now_ms + 10000
            )

        self.assertEqual(sorted(closed), [TradePair.BTCUSDC.trade_pair_id, TradePair.SOLUSDC.trade_pair_id])
        self.assertEqual(self.open_trade_pair_ids(), [])

    def test_close_positions_leaves_out_a_position_its_order_did_not_close(self):
        now_ms = TimeUtil.now_in_millis()
        _, position = self.execute(self.DEFAULT_MINER_HOTKEY, "order_1", OrderType.LONG, 1000.0, value=500.0, now_ms=now_ms)
        # The position already holds an order under the uuid close_positions uses, so execute_order
        # answers with that order as a replay and closes nothing. Not raising is not closing.
        self.execute(
            self.DEFAULT_MINER_HOTKEY, f"{position.position_uuid}-flat-all", OrderType.LONG, 1000.0, value=100.0,
            now_ms=now_ms + 1,
        )

        closed = self.market_order_manager.close_positions(
            hotkey=self.DEFAULT_MINER_HOTKEY, close_all=True, now_ms=now_ms + 10000
        )

        self.assertEqual(closed, [])
        self.assertEqual(self.open_trade_pair_ids(), [self.DEFAULT_TRADE_PAIR.trade_pair_id])

    # A FLAT_ALL resent with the same position uuids: its first attempt closed the positions, but the
    # caller never got to cancel their bracket orders (it timed out or died in between)

    def test_close_positions_reports_the_pair_of_a_named_position_already_closed(self):
        now_ms = TimeUtil.now_in_millis()
        self.open_btc_eth_sol(now_ms)
        by_pair = {p.trade_pair.trade_pair_id: p.position_uuid for p in self.position_client.get_positions_for_one_hotkey(self.DEFAULT_MINER_HOTKEY)}
        eth, sol = TradePair.ETHUSDC.trade_pair_id, TradePair.SOLUSDC.trade_pair_id
        first = self.market_order_manager.close_positions(
            hotkey=self.DEFAULT_MINER_HOTKEY, position_uuids=[by_pair[eth]], now_ms=now_ms + 10000
        )
        self.assertEqual(first, [eth])

        # The resend names ETH again, and SOL, which is still open
        resent = self.market_order_manager.close_positions(
            hotkey=self.DEFAULT_MINER_HOTKEY, position_uuids=[by_pair[eth], by_pair[sol], by_pair[eth]], now_ms=now_ms + 11000
        )

        self.assertEqual(sorted(resent), [eth, sol])
        self.assertEqual(self.open_trade_pair_ids(), [TradePair.BTCUSDC.trade_pair_id])
        # With nothing left open under the named uuids, the pairs are reported all the same
        again = self.market_order_manager.close_positions(
            hotkey=self.DEFAULT_MINER_HOTKEY, position_uuids=[by_pair[sol], by_pair[eth]], now_ms=now_ms + 12000
        )
        self.assertEqual(again, [sol, eth])
        self.assertEqual(self.open_trade_pair_ids(), [TradePair.BTCUSDC.trade_pair_id])

    def test_close_positions_leaves_out_a_closed_named_position_whose_pair_was_reopened(self):
        now_ms = TimeUtil.now_in_millis()
        _, old = self.execute(self.DEFAULT_MINER_HOTKEY, "old_order", OrderType.LONG, 1000.0, value=500.0, now_ms=now_ms)
        self.market_order_manager.close_positions(
            hotkey=self.DEFAULT_MINER_HOTKEY, position_uuids=[old.position_uuid], now_ms=now_ms + 1000
        )
        _, new = self.execute(self.DEFAULT_MINER_HOTKEY, "new_order", OrderType.LONG, 1000.0, value=500.0, now_ms=now_ms + 2000)
        self.assertNotEqual(new.position_uuid, old.position_uuid)

        # The pair has an open position again: its brackets are that position's, so the pair is not
        # reported, and the position named is the old one, so the new one is not closed either
        resent = self.market_order_manager.close_positions(
            hotkey=self.DEFAULT_MINER_HOTKEY, position_uuids=[old.position_uuid], now_ms=now_ms + 3000
        )

        self.assertEqual(resent, [])
        open_position = self.position_client.get_open_position_for_trade_pair(
            self.DEFAULT_MINER_HOTKEY, self.DEFAULT_TRADE_PAIR.trade_pair_id
        )
        self.assertEqual(open_position.position_uuid, new.position_uuid)

    def test_close_positions_leaves_out_a_pair_opened_since_the_listing(self):
        now_ms = TimeUtil.now_in_millis()
        _, old = self.execute(self.DEFAULT_MINER_HOTKEY, "old_order", OrderType.LONG, 1000.0, value=500.0, now_ms=now_ms)
        self.market_order_manager.close_positions(
            hotkey=self.DEFAULT_MINER_HOTKEY, position_uuids=[old.position_uuid], now_ms=now_ms + 1000
        )
        position_client = self.market_order_manager._position_client
        get_position = position_client.get_position

        def reopen_then_get(hotkey, position_uuid):
            # The pair is opened again after the request listed the open positions (none) and
            # before it looks the named position up
            self.execute(self.DEFAULT_MINER_HOTKEY, "new_order", OrderType.LONG, 1000.0, value=500.0, now_ms=now_ms + 2000)
            return get_position(hotkey, position_uuid)

        with patch.object(position_client, "get_position", side_effect=reopen_then_get):
            resent = self.market_order_manager.close_positions(
                hotkey=self.DEFAULT_MINER_HOTKEY, position_uuids=[old.position_uuid], now_ms=now_ms + 3000
            )

        self.assertEqual(resent, [])
        self.assertEqual(self.open_trade_pair_ids(), [self.DEFAULT_TRADE_PAIR.trade_pair_id])

    def test_close_positions_ignores_a_uuid_of_another_hotkey_or_of_no_position(self):
        other_hotkey = "other_miner"
        self.metagraph_client.set_hotkeys([self.DEFAULT_MINER_HOTKEY, other_hotkey])
        now_ms = TimeUtil.now_in_millis()
        _, theirs = self.execute(other_hotkey, "their_order", OrderType.LONG, 1000.0, value=500.0, now_ms=now_ms)
        self.market_order_manager.close_positions(hotkey=other_hotkey, position_uuids=[theirs.position_uuid], now_ms=now_ms + 1000)
        named = [theirs.position_uuid, "not_a_real_uuid", ""]

        closed = self.market_order_manager.close_positions(
            hotkey=self.DEFAULT_MINER_HOTKEY, position_uuids=named, now_ms=now_ms + 2000
        )

        self.assertEqual(closed, [])
        # The same closed position counts for the hotkey it belongs to
        self.assertEqual(
            self.market_order_manager.close_positions(hotkey=other_hotkey, position_uuids=named, now_ms=now_ms + 2000),
            [self.DEFAULT_TRADE_PAIR.trade_pair_id],
        )

    def test_close_positions_close_all_reports_nothing_once_everything_is_closed(self):
        # A resent "ALL" names no position: what its first attempt closed is not reported again
        now_ms = TimeUtil.now_in_millis()
        self.open_btc_eth_sol(now_ms)
        first = self.market_order_manager.close_positions(hotkey=self.DEFAULT_MINER_HOTKEY, close_all=True, now_ms=now_ms + 10000)
        self.assertEqual(len(first), 3)

        resent = self.market_order_manager.close_positions(hotkey=self.DEFAULT_MINER_HOTKEY, close_all=True, now_ms=now_ms + 11000)

        self.assertEqual(resent, [])

    def test_close_positions_looks_up_no_closed_position_when_every_named_one_is_open(self):
        now_ms = TimeUtil.now_in_millis()
        self.open_btc_eth_sol(now_ms)
        uuids = [p.position_uuid for p in self.position_client.get_positions_for_one_hotkey(self.DEFAULT_MINER_HOTKEY)]
        position_client = self.market_order_manager._position_client

        with patch.object(position_client, "get_position", wraps=position_client.get_position) as get_position:
            closed = self.market_order_manager.close_positions(
                hotkey=self.DEFAULT_MINER_HOTKEY, position_uuids=uuids, now_ms=now_ms + 10000
            )
            self.assertEqual(len(closed), 3)
            get_position.assert_not_called()
            self.market_order_manager.close_positions(hotkey=self.DEFAULT_MINER_HOTKEY, close_all=True, now_ms=now_ms + 11000)
            get_position.assert_not_called()

    def test_close_positions_caps_the_closed_position_lookups(self):
        now_ms = TimeUtil.now_in_millis()
        self.open_btc_eth_sol(now_ms)
        uuids = [p.position_uuid for p in self.position_client.get_positions_for_one_hotkey(self.DEFAULT_MINER_HOTKEY)]
        self.market_order_manager.close_positions(hotkey=self.DEFAULT_MINER_HOTKEY, close_all=True, now_ms=now_ms + 10000)
        position_client = self.market_order_manager._position_client

        with patch.object(self.market_order_manager, "MAX_CLOSED_POSITION_LOOKUPS", 2), \
                patch.object(position_client, "get_position", wraps=position_client.get_position) as get_position:
            resent = self.market_order_manager.close_positions(
                hotkey=self.DEFAULT_MINER_HOTKEY, position_uuids=["unknown_1"] + uuids, now_ms=now_ms + 11000
            )

        # Two lookups: the unknown uuid and the first closed position. The rest is left to the daemon
        self.assertEqual(get_position.call_count, 2)
        self.assertEqual(len(resent), 1)

    def test_close_positions_no_open_positions_is_noop(self):
        # Should not raise even though the miner has no positions at all.
        closed = self.market_order_manager.close_positions(hotkey="miner_with_no_positions", close_all=True)
        self.assertEqual(closed, [])

    def test_close_positions_no_matching_uuids_is_noop(self):
        now_ms = TimeUtil.now_in_millis()
        _, pos = self.execute(self.DEFAULT_MINER_HOTKEY, "order_1", OrderType.LONG, 1000.0, value=500.0, now_ms=now_ms)

        closed = self.market_order_manager.close_positions(
            hotkey=self.DEFAULT_MINER_HOTKEY, position_uuids=["not_a_real_uuid"], now_ms=now_ms + 10000
        )

        self.assertEqual(closed, [])
        refreshed = self.position_client.get_positions_for_one_hotkey(self.DEFAULT_MINER_HOTKEY)
        self.assertFalse(next(p for p in refreshed if p.position_uuid == pos.position_uuid).is_closed_position)

    # ============================================================================
    # Test: received_ms (when the request behind an order was received)
    # ============================================================================

    def test_order_records_received_ms_apart_from_processed_ms(self):
        now_ms = TimeUtil.now_in_millis()
        order, _ = self.execute(self.DEFAULT_MINER_HOTKEY, "order_1", OrderType.LONG, 1000.0, value=500.0,
                                now_ms=now_ms, received_ms=now_ms - 3000)

        self.assertEqual(order.received_ms, now_ms - 3000)
        self.assertEqual(order.processed_ms, now_ms)
        stored = self.position_client.get_positions_for_one_hotkey(self.DEFAULT_MINER_HOTKEY)
        self.assertEqual(next(o for p in stored for o in p.orders if o.order_uuid == "order_1").received_ms,
                         now_ms - 3000)

    def test_order_without_a_request_has_no_received_ms(self):
        order, _ = self.execute(self.DEFAULT_MINER_HOTKEY, "order_1", OrderType.LONG, 1000.0, value=500.0)
        self.assertIsNone(order.received_ms)

    def test_close_positions_records_received_ms_on_every_close(self):
        now_ms = TimeUtil.now_in_millis()
        for i, trade_pair in enumerate([TradePair.BTCUSDC, TradePair.ETHUSDC]):
            self.execute(self.DEFAULT_MINER_HOTKEY, f"open_{i}", OrderType.LONG, 1000.0 + i, value=500.0,
                         trade_pair=trade_pair, now_ms=now_ms + i)

        self.market_order_manager.close_positions(
            hotkey=self.DEFAULT_MINER_HOTKEY, close_all=True, now_ms=now_ms + 10000, received_ms=now_ms + 9000
        )

        positions = self.position_client.get_positions_for_one_hotkey(self.DEFAULT_MINER_HOTKEY)
        self.assertEqual(len(positions), 2)
        for position in positions:
            self.assertTrue(position.is_closed_position)
            self.assertEqual(position.orders[-1].received_ms, now_ms + 9000)
            self.assertIsNone(position.orders[0].received_ms)

    def test_received_ms_survives_saving_and_loading(self):
        now_ms = TimeUtil.now_in_millis()
        order, position = self.execute(self.DEFAULT_MINER_HOTKEY, "order_1", OrderType.LONG, 1000.0, value=500.0,
                                       now_ms=now_ms, received_ms=now_ms - 3000)

        self.assertEqual(Order.from_dict(order.to_python_dict()).received_ms, now_ms - 3000)
        self.assertEqual(Position.model_validate_json(str(position)).orders[-1].received_ms, now_ms - 3000)

    def test_order_saved_before_received_ms_loads_without_it(self):
        order, _ = self.execute(self.DEFAULT_MINER_HOTKEY, "order_1", OrderType.LONG, 1000.0, value=500.0,
                                received_ms=123)
        saved = order.to_python_dict()
        del saved['received_ms']

        self.assertIsNone(Order.from_dict(saved).received_ms)

    # ============================================================================
    # Test: entity collateral check
    # ============================================================================

    SUBACCOUNT = "entity_hotkey_0"

    def in_bucket(self, bucket):
        """Accounts come back in `bucket`, as the challenge period refresh would push it."""
        get_or_create = self.market_order_manager._miner_account_client.get_or_create

        def with_bucket(hotkey):
            account = get_or_create(hotkey)
            account.miner_bucket = bucket
            account.asset_class = account.asset_class or MinerAssetClass.CRYPTO
            return account
        return patch.object(self.market_order_manager._miner_account_client, "get_or_create", side_effect=with_bucket)

    def collateral_check(self, allowed=True, error=None):
        return patch.object(self.market_order_manager._entity_collateral_client, "can_open_position",
                            side_effect=error, return_value=(allowed, "" if allowed else "Insufficient entity collateral"))

    def test_a_funded_subaccount_cannot_open_or_add_beyond_its_entitys_collateral(self):
        self.metagraph_client.set_hotkeys([self.SUBACCOUNT])
        with self.in_bucket(MinerBucket.SUBACCOUNT_FUNDED):
            with self.collateral_check(allowed=False) as check:
                with self.assertRaises(SignalException) as ctx:
                    self.execute(self.SUBACCOUNT, "open", OrderType.LONG, 50000.0, value=500.0)
                self.assertIn("collateral does not cover", str(ctx.exception))
                check.assert_called_once()
                entity_hotkey, hotkey, value = check.call_args.args
                self.assertEqual((entity_hotkey, hotkey), ("entity_hotkey", self.SUBACCOUNT))
                self.assertAlmostEqual(value, 500.0)
            self.assertEqual(self.position_client.get_positions_for_one_hotkey(self.SUBACCOUNT), [])

            with self.collateral_check():
                self.execute(self.SUBACCOUNT, "open", OrderType.LONG, 50000.0, value=500.0)
            with self.collateral_check(allowed=False):
                with self.assertRaises(SignalException):
                    self.execute(self.SUBACCOUNT, "add", OrderType.LONG, 50000.0, value=300.0,
                                 now_ms=TimeUtil.now_in_millis() + 1)

    def test_a_funded_subaccount_can_always_reduce_or_close(self):
        self.metagraph_client.set_hotkeys([self.SUBACCOUNT])
        with self.in_bucket(MinerBucket.SUBACCOUNT_FUNDED):
            with self.collateral_check():
                self.execute(self.SUBACCOUNT, "open", OrderType.LONG, 50000.0, value=800.0)
            with self.collateral_check(allowed=False) as check:
                _, position = self.execute(self.SUBACCOUNT, "reduce", OrderType.SHORT, 50000.0, value=-200.0,
                                           now_ms=TimeUtil.now_in_millis() + 1)
                self.assertFalse(position.is_closed_position)
                _, position = self.execute(self.SUBACCOUNT, "close", OrderType.FLAT, 50000.0,
                                           now_ms=TimeUtil.now_in_millis() + 2)
                self.assertTrue(position.is_closed_position)
            check.assert_not_called()

    def test_an_order_is_refused_when_the_collateral_cannot_be_checked(self):
        self.metagraph_client.set_hotkeys([self.SUBACCOUNT])
        with self.in_bucket(MinerBucket.SUBACCOUNT_FUNDED), self.collateral_check(error=ConnectionError("down")):
            with self.assertRaises(SignalException) as ctx:
                self.execute(self.SUBACCOUNT, "open", OrderType.LONG, 50000.0, value=500.0)
        self.assertIn("could not be checked", str(ctx.exception))

    def test_only_funded_subaccounts_are_checked(self):
        self.metagraph_client.set_hotkeys([self.SUBACCOUNT, self.DEFAULT_MINER_HOTKEY])
        with self.collateral_check(allowed=False) as check:
            with self.in_bucket(MinerBucket.SUBACCOUNT_CHALLENGE):
                self.execute(self.SUBACCOUNT, "challenge", OrderType.LONG, 50000.0, value=500.0)
            with self.in_bucket(MinerBucket.MAINCOMP):
                self.execute(self.DEFAULT_MINER_HOTKEY, "regular", OrderType.LONG, 50000.0, value=500.0)
        check.assert_not_called()

    # ============================================================================
    # Test: fills handed to the markout score
    # ============================================================================

    def test_each_fill_is_handed_to_the_markout_score(self):
        with patch.object(self.market_order_manager._miner_account_client, "record_markout_fill") as record:
            opened, _ = self.execute(self.DEFAULT_MINER_HOTKEY, "order_1", OrderType.LONG, 1000.0, value=500.0)
            closed, _ = self.execute(self.DEFAULT_MINER_HOTKEY, "order_2", OrderType.FLAT, 1010.0)

        self.assertEqual(record.call_count, 2)
        for call, order, side, mid in zip(record.call_args_list, (opened, closed), (1, -1), (1000.0, 1010.0)):
            hotkey, trade_pair, fill_ms, call_side, ref_mid, notional = call.args
            self.assertEqual((hotkey, trade_pair, call_side, ref_mid, notional),
                             (self.DEFAULT_MINER_HOTKEY, self.DEFAULT_TRADE_PAIR, side, mid, abs(order.value)))
            self.assertAlmostEqual(fill_ms, TimeUtil.now_in_millis(), delta=60_000)

    def test_a_hyperliquid_fill_is_not_scored(self):
        with patch.object(self.market_order_manager._miner_account_client, "record_markout_fill") as record:
            self.execute(self.DEFAULT_MINER_HOTKEY, "order_1", OrderType.LONG, 1000.0, value=500.0,
                         order_src=OrderSource.HYPERLIQUID)
        record.assert_not_called()

    def test_a_resting_order_fill_is_not_scored(self):
        # A resting order fills when our own quotes reach it: there is nothing to time against them
        with patch.object(self.market_order_manager._miner_account_client, "record_markout_fill") as record:
            self.execute(self.DEFAULT_MINER_HOTKEY, "order_1", OrderType.LONG, 1000.0, value=500.0,
                         order_src=OrderSource.LIMIT_FILLED)
            self.execute(self.DEFAULT_MINER_HOTKEY, "order_2", OrderType.FLAT, 1010.0,
                         order_src=OrderSource.BRACKET_FILLED)
        record.assert_not_called()

    def test_a_fill_its_caller_leaves_out_is_not_scored(self):
        # A stop-limit's limit order that fills as the stop triggers: a fill the market triggered
        with patch.object(self.market_order_manager._miner_account_client, "record_markout_fill") as record:
            self.execute(self.DEFAULT_MINER_HOTKEY, "order_1", OrderType.LONG, 1000.0, value=500.0,
                         score_markout=False)
        record.assert_not_called()

    def test_the_markout_score_never_fails_an_order(self):
        with patch.object(self.market_order_manager._miner_account_client, "record_markout_fill",
                          side_effect=RuntimeError("down")):
            order, position = self.execute(self.DEFAULT_MINER_HOTKEY, "order_1", OrderType.LONG, 1000.0, value=500.0)
        self.assertEqual(position.orders[-1].order_uuid, "order_1")
        stored = self.position_client.get_positions_for_one_hotkey(self.DEFAULT_MINER_HOTKEY)
        self.assertEqual([o.order_uuid for p in stored for o in p.orders], ["order_1"])

    # ============================================================================
    # Test: a request the account's speed bump held (max_price_age_ms, bracket_orders)
    # ============================================================================

    def stored_order_uuids(self):
        stored = self.position_client.get_positions_for_one_hotkey(self.DEFAULT_MINER_HOTKEY)
        return [o.order_uuid for p in stored for o in p.orders]

    def test_an_order_is_priced_on_no_price_older_than_max_price_age_ms(self):
        now_ms = TimeUtil.now_in_millis()
        with patch.object(self.market_order_manager._live_price_client, "get_sorted_price_sources_for_trade_pair",
                          return_value=[self.create_test_price_source(1000.0, start_ms=now_ms)]) as prices:
            for i, max_price_age_ms in enumerate((ValiConfig.SPEED_BUMP_MS, None)):
                self.market_order_manager.execute_order(
                    self.DEFAULT_MINER_HOTKEY, f"order_{i}", self.DEFAULT_TRADE_PAIR, ExecutionType.MARKET,
                    OrderType.LONG, OrderSize(value=500.0), now_ms=now_ms + i, enforce_cooldown=False,
                    max_price_age_ms=max_price_age_ms,
                )
        self.assertEqual([c.kwargs["max_price_age_ms"] for c in prices.call_args_list], [ValiConfig.SPEED_BUMP_MS, None])

    def test_an_order_with_no_price_young_enough_is_refused(self):
        with patch.object(self.market_order_manager._live_price_client, "get_sorted_price_sources_for_trade_pair",
                          return_value=None), self.assertRaises(SignalException) as ctx:
            self.market_order_manager.execute_order(
                self.DEFAULT_MINER_HOTKEY, "order_1", self.DEFAULT_TRADE_PAIR, ExecutionType.MARKET, OrderType.LONG,
                OrderSize(value=500.0), enforce_cooldown=False, max_price_age_ms=ValiConfig.SPEED_BUMP_MS,
            )
        self.assertIn("no live prices", str(ctx.exception))
        self.assertEqual(self.stored_order_uuids(), [])

    def test_close_positions_prices_every_close_with_max_price_age_ms(self):
        now_ms = TimeUtil.now_in_millis()
        for i, trade_pair in enumerate([TradePair.BTCUSDC, TradePair.ETHUSDC]):
            self.execute(self.DEFAULT_MINER_HOTKEY, f"open_{i}", OrderType.LONG, 1000.0, value=500.0,
                         trade_pair=trade_pair, now_ms=now_ms + i)

        with patch.object(self.market_order_manager._live_price_client, "get_sorted_price_sources_for_trade_pair",
                          side_effect=lambda tp, t, **_: [self.create_test_price_source(1000.0, start_ms=t)]) as prices:
            closed = self.market_order_manager.close_positions(
                hotkey=self.DEFAULT_MINER_HOTKEY, close_all=True, now_ms=now_ms + 10000,
                max_price_age_ms=ValiConfig.SPEED_BUMP_MS,
            )

        self.assertEqual(sorted(closed), [TradePair.BTCUSDC.trade_pair_id, TradePair.ETHUSDC.trade_pair_id])
        self.assertEqual([c.kwargs["max_price_age_ms"] for c in prices.call_args_list], [ValiConfig.SPEED_BUMP_MS] * 2)

    def test_an_order_whose_brackets_are_crossed_at_the_fill_price_is_refused_whole(self):
        # Filled at 1000: a LONG's stop loss must be below it and its take profit above, a SHORT's the other way
        crossed = [(OrderType.LONG, 500.0, {"stop_loss": 1000.0}), (OrderType.LONG, 500.0, {"take_profit": 995.0}),
                   (OrderType.SHORT, -500.0, {"stop_loss": 990.0}), (OrderType.SHORT, -500.0, {"take_profit": 1005.0})]
        for i, (order_type, value, bracket) in enumerate(crossed):
            with self.subTest(order_type=order_type, bracket=bracket), self.assertRaises(SignalException):
                self.execute(self.DEFAULT_MINER_HOTKEY, f"order_{i}", order_type, 1000.0, value=value,
                             bracket_orders=[{"stop_loss": 990.0}, bracket] if order_type == OrderType.LONG else [bracket])
        self.assertEqual(self.stored_order_uuids(), [])

        _, position = self.execute(self.DEFAULT_MINER_HOTKEY, "order_ok", OrderType.LONG, 1000.0, value=500.0,
                                   bracket_orders=[{"stop_loss": 990.0, "take_profit": 1010.0}, {"trailing_percent": 0.01}])
        self.assertFalse(position.is_closed_position)
        self.assertEqual(self.stored_order_uuids(), ["order_ok"])

    def test_brackets_are_checked_against_the_position_they_would_protect(self):
        now_ms = TimeUtil.now_in_millis()
        self.execute(self.DEFAULT_MINER_HOTKEY, "open", OrderType.LONG, 1000.0, value=800.0, now_ms=now_ms)

        # A reducing order's stop loss would have to suit both the SHORT order and the LONG position, which no price
        # does: this one, above the fill, fails the LONG position's check
        with self.assertRaises(SignalException):
            self.execute(self.DEFAULT_MINER_HOTKEY, "reduce", OrderType.SHORT, 1000.0, value=-200.0, now_ms=now_ms + 1,
                         bracket_orders=[{"stop_loss": 1010.0}])
        self.assertEqual(self.stored_order_uuids(), ["open"])

        # An order that closes the position places no brackets, so they refuse nothing
        _, position = self.execute(self.DEFAULT_MINER_HOTKEY, "close", OrderType.FLAT, 1000.0, now_ms=now_ms + 2,
                                   bracket_orders=[{"stop_loss": 1010.0}])
        self.assertTrue(position.is_closed_position)

    # ============================================================================
    # Test: equity fills from Nasdaq Basic quotes
    # ============================================================================

    def inject_equity_prices(self, now_ms, nasdaq_bid=None, nasdaq_ask=None):
        """Business FMV at 100.0, plus a Nasdaq Basic quote when bid/ask are given."""
        self.live_price_fetcher_client.set_test_market_open(True)
        self.live_price_fetcher_client.set_test_price_source(TradePair.AAPL, PriceSource(
            source='Polygon_ws', open=100.0, close=100.0, high=100.0, low=100.0, vwap=100.0,
            start_ms=now_ms - 50, websocket=True, bid=100.0, ask=100.0))
        if nasdaq_bid is not None:
            mid = (nasdaq_bid + nasdaq_ask) / 2
            self.live_price_fetcher_client.set_test_price_source(TradePair.AAPL, PriceSource(
                source=NASDAQ_BASIC_SOURCE, open=mid, close=mid, high=mid, low=mid, vwap=mid,
                start_ms=now_ms - 100, websocket=True, bid=nasdaq_bid, ask=nasdaq_ask))

    def execute_live_equity(self, order_uuid, order_type, now_ms, value=None, bracket_pct=None):
        """No fill_price/price_sources, so the manager prices the order from the live price fetcher."""
        return self.market_order_manager.execute_order(
            self.DEFAULT_MINER_HOTKEY, order_uuid, TradePair.AAPL, ExecutionType.MARKET, order_type,
            OrderSize(value=value, bracket_pct=bracket_pct), now_ms=now_ms, enforce_cooldown=False,
        )

    def test_equity_long_fills_at_nasdaq_ask(self):
        now_ms = TimeUtil.now_in_millis()
        self.inject_equity_prices(now_ms, 99.99, 100.01)
        order, _ = self.execute_live_equity("aapl_long", OrderType.LONG, now_ms, value=500.0)
        self.assertEqual(order.price, 100.01)
        self.assertEqual((order.bid, order.ask), (99.99, 100.01))
        self.assertEqual(order.price_sources[0].source, NASDAQ_BASIC_SOURCE)

    def test_equity_short_fills_at_nasdaq_bid(self):
        now_ms = TimeUtil.now_in_millis()
        self.inject_equity_prices(now_ms, 99.99, 100.01)
        order, _ = self.execute_live_equity("aapl_short", OrderType.SHORT, now_ms, value=-500.0)
        self.assertEqual(order.price, 99.99)

    def test_equity_close_of_long_fills_at_nasdaq_bid(self):
        now_ms = TimeUtil.now_in_millis()
        self.inject_equity_prices(now_ms, 99.99, 100.01)
        self.execute_live_equity("aapl_open", OrderType.LONG, now_ms, value=500.0)
        close_order, position = self.execute_live_equity("aapl_close", OrderType.FLAT, now_ms + 1, bracket_pct=1.0)
        self.assertTrue(position.is_closed_position)
        self.assertEqual(close_order.price, 99.99)

    def test_equity_invalid_quote_falls_back_to_fmv(self):
        now_ms = TimeUtil.now_in_millis()
        self.inject_equity_prices(now_ms, 99.0, 101.0)  # 200 bps spread exceeds the cap
        order, _ = self.execute_live_equity("aapl_wide", OrderType.LONG, now_ms, value=500.0)
        self.assertEqual(order.price, 100.0)
        self.assertEqual(order.price_sources[0].source, 'Polygon_ws')

    def test_equity_without_nasdaq_basic_fills_at_fmv(self):
        now_ms = TimeUtil.now_in_millis()
        self.inject_equity_prices(now_ms)
        order, _ = self.execute_live_equity("aapl_fmv", OrderType.LONG, now_ms, value=500.0)
        self.assertEqual(order.price, 100.0)
        self.assertEqual(order.price_sources[0].source, 'Polygon_ws')

    # ============================================================================
    # Test: pre-market / after-hours / night session
    # ============================================================================

    def set_session(self, session):
        self.live_price_fetcher_client.set_test_market_open(session == 'regular')
        self.live_price_fetcher_client.set_test_equity_session(session)

    def test_market_order_rejected_in_extended_hours(self):
        for session in ('pre', 'post', 'night'):
            self.set_session(session)
            with self.assertRaises(SignalException) as ctx:
                self.execute_live_equity(f"aapl_{session}", OrderType.LONG, TimeUtil.now_in_millis(), value=500.0)
            self.assertIn("Only limit orders are accepted", str(ctx.exception))

    def test_orders_rejected_when_session_closed(self):
        self.set_session('closed')
        with self.assertRaises(SignalException) as ctx:
            self.execute_live_equity("aapl_closed", OrderType.LONG, TimeUtil.now_in_millis(), value=500.0)
        self.assertIn("currently closed", str(ctx.exception))

    def test_limit_fill_allowed_in_extended_hours_at_fill_price(self):
        self.set_session('post')
        now_ms = TimeUtil.now_in_millis()
        trade = PriceSource(source=NASDAQ_BASIC_TRADE_SOURCE, open=99.5, close=99.5, high=99.5, low=99.5, vwap=99.5,
                            start_ms=now_ms, websocket=True, bid=99.5, ask=99.5)
        order, position = self.market_order_manager.execute_order(
            self.DEFAULT_MINER_HOTKEY, "aapl_limit_post", TradePair.AAPL, ExecutionType.LIMIT, OrderType.LONG,
            OrderSize(value=500.0), fill_price=100.0, trigger_price=100.0, price_sources=[trade], slippage=0,
            order_src=OrderSource.LIMIT_FILLED, now_ms=now_ms, enforce_cooldown=False,
        )
        self.assertEqual(order.price, 100.0)
        self.assertFalse(position.is_closed_position)

    def test_limit_fill_allowed_in_night_session_at_fill_price(self):
        self.set_session('night')
        now_ms = TimeUtil.now_in_millis()
        trade = PriceSource(source=NASDAQ_BASIC_TRADE_SOURCE, open=99.5, close=99.5, high=99.5, low=99.5, vwap=99.5,
                            start_ms=now_ms, websocket=True, bid=99.5, ask=99.5)
        order, position = self.market_order_manager.execute_order(
            self.DEFAULT_MINER_HOTKEY, "aapl_limit_night", TradePair.AAPL, ExecutionType.LIMIT, OrderType.LONG,
            OrderSize(value=500.0), fill_price=100.0, trigger_price=100.0, price_sources=[trade], slippage=0,
            order_src=OrderSource.LIMIT_FILLED, now_ms=now_ms, enforce_cooldown=False,
        )
        self.assertEqual(order.price, 100.0)
        self.assertFalse(position.is_closed_position)
