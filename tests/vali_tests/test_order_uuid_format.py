# developer: Taoshidev
# Copyright (c) 2026 Taoshi Inc
"""
Intake checks on incoming orders (Signal.validate_intake: order uuid format, numeric bracket values) and the
trailing_stop / bracket_orders field filter (Signal.drop_unknown_bracket_fields).
"""
import unittest

from vali_objects.enums.execution_type_enum import ExecutionType
from vali_objects.enums.order_type_enum import OrderType
from vali_objects.vali_config import TradePair, ValiConfig
from vali_objects.enums.order_source_enum import OrderSource
from vali_objects.vali_dataclasses.order import Order
from vali_objects.vali_dataclasses.order_signal import Signal

BAD = "a/b.c"


def market(**kw):
    return Signal(trade_pair=TradePair.BTCUSDC, order_type=OrderType.LONG, leverage=0.1, **kw)


class TestOrderUuidIntake(unittest.TestCase):

    def test_accepts_the_uuids_miners_send(self):
        for u in ("f47ac10b-58cc-4372-a567-0e02b2c3d479", "stop_limit_1765000000000", "abc123",
                  "order-xyz-789", "a:b.c", "x" * 128, "", None):
            Signal.validate_intake(u, market())

    def test_refuses_other_formats(self):
        for u in (BAD, "../x", "/abc", "a/b", "a\\b", ".", "..", "a\x00b", "x" * 129,
                  "has space", "semi;colon", "ümlaut"):
            with self.assertRaises(ValueError, msg=repr(u)):
                Signal.validate_intake(u, market())

    def test_list_execution_types_check_each_item(self):
        for et in (ExecutionType.FLAT_ALL, ExecutionType.LIMIT_CANCEL):
            sig = Signal(execution_type=et)
            Signal.validate_intake("ALL", sig)
            Signal.validate_intake("uuid-1, uuid-2,uuid-3", sig)
            Signal.validate_intake("uuid-1, ", sig)
            with self.assertRaises(ValueError):
                Signal.validate_intake(f"uuid-1, {BAD}", sig)
        # A comma is not allowed in a single uuid
        with self.assertRaises(ValueError):
            Signal.validate_intake("uuid-1,uuid-2", market())

    def test_refuses_a_miner_set_bracket_uuid(self):
        sig = market(bracket_orders=[{"stop_loss": 1000.0, "order_uuid": BAD}])
        with self.assertRaises(ValueError):
            Signal.validate_intake("ok-uuid", sig)
        # Brackets without a uuid get a generated one and pass
        Signal.validate_intake("ok-uuid", market(bracket_orders=[{"stop_loss": 1000.0}]))
        Signal.validate_intake("ok-uuid", market(stop_loss=1000.0, trailing_stop={"trailing_percent": 0.5}))

    def test_non_string_bracket_uuid_refused(self):
        with self.assertRaises(ValueError):
            Signal.validate_intake("ok", market(bracket_orders=[{"stop_loss": 1000.0, "order_uuid": 5}]))



class TestBracketFields(unittest.TestCase):

    def test_unknown_trailing_stop_fields_dropped(self):
        sig = market(trailing_stop={"trailing_percent": 0.5, "a": "x", "b": 5})
        self.assertEqual(sig.trailing_stop, {"trailing_percent": 0.5})
        self.assertEqual(sig.bracket_orders[0].keys() - {"order_uuid"}, {"stop_loss", "take_profit", "trailing_percent"})

    def test_unknown_bracket_fields_dropped(self):
        sig = market(bracket_orders=[{"stop_loss": 1000.0, "value": 50.0, "order_uuid": "u1", "a": "x", "b": {"c": 1}}])
        self.assertEqual(sig.bracket_orders, [{"stop_loss": 1000.0, "value": 50.0, "order_uuid": "u1"}])

    def test_stored_order_with_unknown_fields_loads_without_them(self):
        order = Order(
            trade_pair=TradePair.BTCUSDC, order_uuid="u1", processed_ms=1, price=0.0, order_type=OrderType.LONG,
            leverage=0.1, execution_type=ExecutionType.LIMIT, limit_price=1.0, src=OrderSource.LIMIT_UNFILLED,
            trailing_stop={"trailing_percent": 0.5, "a": "x", "b": 5},
            bracket_orders=[{"stop_loss": 1.0, "order_uuid": "u1-b", "a": "x"}],
        )
        self.assertEqual(order.trailing_stop, {"trailing_percent": 0.5})
        self.assertEqual(order.bracket_orders, [{"stop_loss": 1.0, "order_uuid": "u1-b"}])
        reloaded = Order(**order.model_dump())
        self.assertEqual(reloaded.trailing_stop, {"trailing_percent": 0.5})

    def test_intake_requires_numeric_bracket_values(self):
        Signal.validate_intake("ok", market(bracket_orders=[{"stop_loss": 1000, "value": 5.5, "bracket_pct": None}]))
        for bad in ({"stop_loss": "1000"}, {"take_profit": True}, {"value": [1]}, {"stop_loss": 1.0, "leverage": {"a": 1}}):
            with self.assertRaises(ValueError, msg=repr(bad)):
                Signal.validate_intake("ok", market(bracket_orders=[bad]))
        with self.assertRaises(Exception):
            market(bracket_orders=["x"])



class TestIntakeValues(unittest.TestCase):

    def test_top_level_values_must_be_finite(self):
        for field in ("limit_price", "stop_loss", "take_profit", "stop_price"):
            for bad in (float("nan"), float("inf"), float("-inf")):
                sig = market().model_copy(update={field: bad})
                with self.assertRaises(ValueError, msg=f"{field}={bad}"):
                    Signal.validate_intake("ok", sig)
        for field in ("leverage", "value", "quantity", "bracket_pct"):
            sig = market().model_copy(update={field: float("nan")})
            with self.assertRaises(ValueError, msg=field):
                Signal.validate_intake("ok", sig)
        Signal.validate_intake("ok", market(limit_price=100.0, stop_loss=90.0, take_profit=110.0))

    def test_bracket_values_must_be_finite(self):
        for bad in (float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                Signal.validate_intake("ok", market(bracket_orders=[{"stop_loss": bad}]))
            with self.assertRaises(ValueError):
                Signal.validate_intake("ok", market(bracket_orders=[{"stop_loss": 1.0, "value": bad}]))

    def test_trailing_value_must_be_finite(self):
        sig = market().model_copy(update={"trailing_stop": {"trailing_value": float("inf")}})
        with self.assertRaises(ValueError):
            Signal.validate_intake("ok", sig)

    def test_bracket_pct_range(self):
        Signal.validate_intake("ok", market(bracket_orders=[{"stop_loss": 1.0, "bracket_pct": 0.5}]))
        for bad in (-0.1, 1.5):
            with self.assertRaises(ValueError):
                Signal.validate_intake("ok", market(bracket_orders=[{"stop_loss": 1.0, "bracket_pct": bad}]))

    def test_bracket_count_cap(self):
        n = ValiConfig.MAX_BRACKET_ORDERS_PER_ORDER
        Signal.validate_intake("ok", market(bracket_orders=[{"stop_loss": 1.0} for _ in range(n)]))
        with self.assertRaises(ValueError):
            Signal.validate_intake("ok", market(bracket_orders=[{"stop_loss": 1.0} for _ in range(n + 1)]))


class TestRateLimiterPrune(unittest.TestCase):

    def test_expired_entries_are_dropped(self):
        from unittest.mock import patch
        from shared_objects.rate_limiter import RateLimiter
        rl = RateLimiter(max_requests_per_window=10, rate_limit_window_duration_seconds=60)
        with patch("shared_objects.rate_limiter.time.time", return_value=1000.0):
            for i in range(50):
                rl.is_allowed(f"k{i}")
        self.assertEqual(len(rl.requests_history), 50)
        with patch("shared_objects.rate_limiter.time.time", return_value=1200.0):
            rl.is_allowed("new")
        self.assertEqual(set(rl.requests_history), {"new"})


if __name__ == "__main__":
    unittest.main()
