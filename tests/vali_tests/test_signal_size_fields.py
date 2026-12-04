"""
Signal.validate_size_fields: exactly one of leverage, value or quantity, except for LIMIT_CANCEL, FLAT_ALL and FLAT
orders, with BRACKET orders also taking bracket_pct (docs/signal_reference.md). The validator runs before pydantic
parses the fields, so order_type reaches it either as an OrderType or as its string value: a trader's signed payload
and a miner's signal validated again on the validator from JSON both carry the string. Both must give the same result.
"""
import unittest

from pydantic import ValidationError

from vali_objects.enums.execution_type_enum import ExecutionType
from vali_objects.enums.order_type_enum import OrderType
from vali_objects.vali_config import TradePair
from vali_objects.vali_dataclasses.order_signal import Signal

TRADE_PAIR_ID = "BTCUSDC"
SIZE_FIELDS = ("leverage", "value", "quantity")


def _validate(**fields):
    return Signal.model_validate({"trade_pair": TRADE_PAIR_ID, **fields})


def _outcome(**fields):
    """'accepted', or the size rule's error message."""
    try:
        _validate(**fields)
        return "accepted"
    except ValidationError as e:
        return e.errors()[0]["msg"]


class TestFlatWithoutSize(unittest.TestCase):

    def test_a_market_flat_without_size_is_accepted(self):
        # docs/signal_reference.md, "FLAT (close position)": execution_type, trade_pair and order_type only
        for order_type in ("FLAT", OrderType.FLAT):
            for execution_type in ("MARKET", ExecutionType.MARKET, None):
                with self.subTest(order_type=order_type, execution_type=execution_type):
                    fields = {"order_type": order_type}
                    if execution_type is not None:
                        fields["execution_type"] = execution_type
                    signal = _validate(**fields)
                    self.assertEqual(signal.order_type, OrderType.FLAT)
                    self.assertEqual(signal.execution_type, ExecutionType.MARKET)
                    self.assertEqual(signal.trade_pair, TradePair.BTCUSDC)
                    for field in SIZE_FIELDS:
                        self.assertIsNone(getattr(signal, field))

    def test_a_flat_survives_the_validators_second_validation(self):
        # The miner sends model_dump(mode='json') (with and without exclude_none) and the validator validates it again
        signal = Signal(trade_pair=TradePair.BTCUSDC, order_type=OrderType.FLAT, execution_type=ExecutionType.MARKET)
        for dumped in (signal.model_dump(mode="json", exclude_none=True), signal.model_dump(mode="json")):
            with self.subTest(dumped=dumped):
                self.assertEqual(dumped["order_type"], "FLAT")
                again = Signal.model_validate(dumped)
                self.assertEqual(again.order_type, OrderType.FLAT)
                self.assertEqual(again.execution_type, ExecutionType.MARKET)
                self.assertEqual(again.trade_pair, TradePair.BTCUSDC)
                for field in SIZE_FIELDS:
                    self.assertIsNone(getattr(again, field))

    def test_a_market_order_without_size_is_still_refused(self):
        for order_type in ("LONG", "SHORT", OrderType.LONG, OrderType.SHORT):
            with self.subTest(order_type=order_type):
                with self.assertRaisesRegex(ValidationError, "Exactly one of"):
                    _validate(execution_type="MARKET", order_type=order_type)
        with self.assertRaisesRegex(ValidationError, "Exactly one of"):
            _validate(execution_type="MARKET")

    def test_an_order_type_that_is_not_flat_is_not_exempt(self):
        # Order types are case-sensitive: "flat" is not FLAT, and is refused either way
        for order_type in ("flat", "Flat", "FLAT "):
            with self.subTest(order_type=order_type):
                with self.assertRaises(ValidationError):
                    _validate(execution_type="MARKET", order_type=order_type)


class TestSizeRulesUnchanged(unittest.TestCase):
    """Every other size rule, with the order type given as the enum and as its string value."""

    CASES = [
        # (fields without order_type, expected outcome: 'accepted' or a fragment of the error)
        (dict(execution_type="MARKET", leverage=0.1), "accepted"),
        (dict(execution_type="MARKET", value=1000.0), "accepted"),
        (dict(execution_type="MARKET", quantity=0.01), "accepted"),
        (dict(execution_type="MARKET"), "Exactly one of"),
        (dict(execution_type="MARKET", leverage=0.1, value=1000.0), "Exactly one of"),
        (dict(execution_type="MARKET", leverage=0.1, value=1000.0, quantity=0.01), "Exactly one of"),
        (dict(execution_type="MARKET", leverage=0.1, bracket_pct=0.5), "bracket_pct is only supported for BRACKET"),
        (dict(execution_type="LIMIT", limit_price=50000.0), "Exactly one of"),
        (dict(execution_type="LIMIT", limit_price=50000.0, value=1000.0), "accepted"),
        (dict(execution_type="STOP_LIMIT", stop_price=50000.0, limit_price=50100.0, stop_condition="GTE"),
         "Exactly one of"),
        (dict(execution_type="BRACKET", stop_loss=40000.0), "accepted"),
        (dict(execution_type="BRACKET", stop_loss=40000.0, bracket_pct=0.5), "accepted"),
        (dict(execution_type="BRACKET", stop_loss=40000.0, bracket_pct=1.5), "bracket_pct must be between 0 and 1"),
        (dict(execution_type="BRACKET", stop_loss=40000.0, leverage=0.1, bracket_pct=0.5), "cannot be combined"),
        (dict(execution_type="LIMIT_EDIT"), "Exactly one of"),
        (dict(execution_type="LIMIT_EDIT", leverage=0.1), "accepted"),
        (dict(execution_type="LIMIT_CANCEL"), "accepted"),
        (dict(execution_type="FLAT_ALL"), "accepted"),
    ]

    def _check(self, order_types):
        for fields, expected in self.CASES:
            for order_type in order_types:
                with self.subTest(fields=fields, order_type=order_type):
                    outcome = _outcome(order_type=order_type, **fields)
                    if expected == "accepted":
                        self.assertEqual(outcome, "accepted")
                    else:
                        self.assertIn(expected, outcome)

    def test_long_and_short(self):
        self._check(("LONG", OrderType.LONG, "SHORT", OrderType.SHORT))

    def test_flat_skips_the_size_rules_given_either_way(self):
        # FLAT is exempt from every size rule for every execution type, as the enum always was; which execution types
        # take a FLAT is the order processor's decision, not the size rule's
        for fields, _ in self.CASES:
            for order_type in ("FLAT", OrderType.FLAT):
                with self.subTest(fields=fields, order_type=order_type):
                    self.assertEqual(_outcome(order_type=order_type, **fields), "accepted")


if __name__ == "__main__":
    unittest.main()
