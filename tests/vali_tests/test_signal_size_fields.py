"""
Signal.validate_size_fields: exactly one of leverage, value or quantity, except for LIMIT_CANCEL, FLAT_ALL and FLAT
orders, with BRACKET orders also taking bracket_pct (docs/signal_reference.md). The validator runs before pydantic
parses the fields, so order_type reaches it either as an OrderType or as its string value: a trader's signed payload
and a miner's signal validated again on the validator from JSON both carry the string. Both must give the same result,
for the size rule and for the LONG/SHORT rules (size sign, stop_loss/take_profit side of the limit price), because
Signal.normalize_order_type converts the string to the enum before any other validator runs.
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


class TestLongShortRulesGivenAsString(unittest.TestCase):
    """The LONG/SHORT rules apply the same with the order type as the enum and as its string value."""

    def test_a_short_size_is_made_negative(self):
        for order_type in ("SHORT", OrderType.SHORT):
            for field in SIZE_FIELDS:
                with self.subTest(order_type=order_type, field=field):
                    signal = _validate(order_type=order_type, **{field: 0.5})
                    self.assertEqual(signal.order_type, OrderType.SHORT)
                    self.assertEqual(getattr(signal, field), -0.5)

    def test_a_long_with_a_negative_size_is_refused(self):
        for order_type in ("LONG", OrderType.LONG):
            for field in SIZE_FIELDS:
                with self.subTest(order_type=order_type, field=field):
                    with self.assertRaisesRegex(ValidationError, "must be positive for LONG"):
                        _validate(order_type=order_type, **{field: -0.5})

    def test_stop_loss_and_take_profit_on_the_wrong_side_are_refused(self):
        limit = dict(execution_type="LIMIT", limit_price=100.0, leverage=0.1)
        stop_limit = dict(execution_type="STOP_LIMIT", stop_price=99.0, limit_price=100.0, stop_condition="GTE",
                          leverage=0.1)
        cases = [
            ("LONG", OrderType.LONG, limit, dict(stop_loss=110.0), "LONG LIMIT orders must satisfy"),
            ("LONG", OrderType.LONG, limit, dict(take_profit=90.0), "LONG LIMIT orders must satisfy"),
            ("SHORT", OrderType.SHORT, limit, dict(stop_loss=90.0), "SHORT LIMIT orders must satisfy"),
            ("SHORT", OrderType.SHORT, limit, dict(take_profit=110.0), "SHORT LIMIT orders must satisfy"),
            ("LONG", OrderType.LONG, stop_limit, dict(stop_loss=110.0), "LONG STOP_LIMIT orders must satisfy"),
            ("SHORT", OrderType.SHORT, stop_limit, dict(stop_loss=90.0), "SHORT STOP_LIMIT orders must satisfy"),
        ]
        for as_string, as_enum, base, prices, error in cases:
            for order_type in (as_string, as_enum):
                with self.subTest(order_type=order_type, base=base["execution_type"], prices=prices):
                    with self.assertRaisesRegex(ValidationError, error):
                        _validate(order_type=order_type, **base, **prices)

    def test_stop_loss_and_take_profit_on_the_right_side_are_accepted(self):
        for order_type, prices in (("LONG", dict(stop_loss=90.0, take_profit=110.0)),
                                   ("SHORT", dict(stop_loss=110.0, take_profit=90.0))):
            with self.subTest(order_type=order_type):
                signal = _validate(order_type=order_type, execution_type="LIMIT", limit_price=100.0, leverage=0.1,
                                   **prices)
                self.assertEqual(signal.order_type, OrderType[order_type])

    def test_an_unknown_order_type_string_is_still_refused(self):
        for order_type in ("BUY", "long", ""):
            with self.subTest(order_type=order_type):
                with self.assertRaises(ValidationError):
                    _validate(order_type=order_type, leverage=0.1)


if __name__ == "__main__":
    unittest.main()
