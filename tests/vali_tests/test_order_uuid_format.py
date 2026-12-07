# developer: Taoshidev
# Copyright (c) 2026 Taoshi Inc
"""
Order uuid format enforced at intake (Signal.validate_order_uuids, ValiConfig.ORDER_UUID_PATTERN).
"""
import unittest

from vali_objects.enums.execution_type_enum import ExecutionType
from vali_objects.enums.order_type_enum import OrderType
from vali_objects.vali_config import TradePair
from vali_objects.vali_dataclasses.order_signal import Signal

BAD = "a/b.c"


def market(**kw):
    return Signal(trade_pair=TradePair.BTCUSDC, order_type=OrderType.LONG, leverage=0.1, **kw)


class TestOrderUuidIntake(unittest.TestCase):

    def test_accepts_the_uuids_miners_send(self):
        for u in ("f47ac10b-58cc-4372-a567-0e02b2c3d479", "stop_limit_1765000000000", "abc123",
                  "order-xyz-789", "a:b.c", "x" * 128, "", None):
            Signal.validate_order_uuids(u, market())

    def test_refuses_other_formats(self):
        for u in (BAD, "../x", "/abc", "a/b", "a\\b", ".", "..", "a\x00b", "x" * 129,
                  "has space", "semi;colon", "ümlaut"):
            with self.assertRaises(ValueError, msg=repr(u)):
                Signal.validate_order_uuids(u, market())

    def test_list_execution_types_check_each_item(self):
        for et in (ExecutionType.FLAT_ALL, ExecutionType.LIMIT_CANCEL):
            sig = Signal(execution_type=et)
            Signal.validate_order_uuids("ALL", sig)
            Signal.validate_order_uuids("uuid-1, uuid-2,uuid-3", sig)
            Signal.validate_order_uuids("uuid-1, ", sig)
            with self.assertRaises(ValueError):
                Signal.validate_order_uuids(f"uuid-1, {BAD}", sig)
        # A comma is not allowed in a single uuid
        with self.assertRaises(ValueError):
            Signal.validate_order_uuids("uuid-1,uuid-2", market())

    def test_refuses_a_miner_set_bracket_uuid(self):
        sig = market(bracket_orders=[{"stop_loss": 1000.0, "order_uuid": BAD}])
        with self.assertRaises(ValueError):
            Signal.validate_order_uuids("ok-uuid", sig)
        # Brackets without a uuid get a generated one and pass
        Signal.validate_order_uuids("ok-uuid", market(bracket_orders=[{"stop_loss": 1000.0}]))
        Signal.validate_order_uuids("ok-uuid", market(stop_loss=1000.0, trailing_stop={"trailing_percent": 0.5}))

    def test_non_string_bracket_uuid_refused(self):
        with self.assertRaises(ValueError):
            Signal.validate_order_uuids("ok", market(bracket_orders=[{"stop_loss": 1000.0, "order_uuid": 5}]))


if __name__ == "__main__":
    unittest.main()
