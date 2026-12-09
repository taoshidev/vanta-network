import math
from typing import NamedTuple

from vali_objects.enums.order_type_enum import OrderType
from vali_objects.exceptions.signal_exception import SignalException
from vali_objects.vali_config import ValiConfig
from vali_objects.trade_pair import TradePair


class OrderSize(NamedTuple):
    quantity: float | None = None
    leverage: float | None = None
    value: float | None = None
    bracket_pct: float | None = None

    def __str__(self) -> str:
        parts = []
        if self.quantity is not None:
            parts.append(f"qty={self.quantity:.6g}")
        if self.leverage is not None:
            parts.append(f"lev={self.leverage:.4g}x")
        if self.value is not None:
            parts.append(f"val=${self.value:.4f}")
        if self.bracket_pct is not None:
            parts.append(f"bracket={self.bracket_pct:.2%}")
        return f"OrderSize({', '.join(parts) if parts else 'empty'})"

    @classmethod
    def from_dict(cls, _dict: dict) -> "OrderSize":
        def to_float(value):
            return float(value) if value is not None else None

        return cls(
            quantity=to_float(_dict.get("quantity")),
            value=to_float(_dict.get("value")),
            leverage=to_float(_dict.get("leverage")),
            bracket_pct=to_float(_dict.get("bracket_pct")),
        )


def convert_order_sizes(
    order_size: OrderSize,
    usd_base_conversion: float,
    trade_pair: TradePair,
    balance: float,
    round_qty=True,
    use_floor=False,
    use_nano_increment=False,
):
    """
    parses an order signal and calculates leverage, value, and quantity
    """
    leverage = order_size.leverage
    value = order_size.value
    quantity = order_size.quantity

    fields_set = [x is not None for x in (leverage, value, quantity)]
    if sum(fields_set) != 1:
        raise ValueError("Exactly one of 'leverage', 'value', or 'quantity' must be set")

    if leverage is not None:
        quantity = (leverage * balance * usd_base_conversion) / trade_pair.lot_size
    elif value is not None:
        quantity = (value * usd_base_conversion) / trade_pair.lot_size

    if quantity is None:
        raise ValueError(
            f"Could not compute quantity from order_size={order_size!r}, "
            f"trade_pair={trade_pair}, balance={balance:.2f}, usd_base_conversion={usd_base_conversion:.4f}"
        )

    if round_qty:
        if trade_pair.is_forex:
            increment = ValiConfig.FOREX_MIN_ORDER_SIZE_SUB_NANO if use_nano_increment else ValiConfig.FOREX_MIN_ORDER_SIZE
        elif trade_pair.is_crypto:
            increment = ValiConfig.CRYPTO_MIN_ORDER_SIZE
        elif trade_pair.is_equities:
            increment = ValiConfig.EQUITIES_MIN_ORDER_SIZE
        elif trade_pair.is_commodities:
            increment = ValiConfig.COMMODITIES_MIN_ORDER_SIZE
        else:
            increment = ValiConfig.CRYPTO_MIN_ORDER_SIZE
        quantity = math.trunc(quantity / increment) * increment if use_floor else round(quantity / increment) * increment

    value = quantity * trade_pair.lot_size / usd_base_conversion
    leverage = value / balance

    return quantity, leverage, value


def validate_sltp_against_price(order_type, stop_loss, take_profit, reference_price, order_uuid=None):
    """
    Validate stop loss and take profit values against a reference price.

    Args:
        order_type: OrderType.LONG or OrderType.SHORT
        stop_loss: Stop loss price (or None)
        take_profit: Take profit price (or None)
        reference_price: The price to validate against (fill price or limit price)
        order_uuid: Optional order UUID for error messages

    Raises:
        SignalException: If validation fails
    """
    order_id = f"[{order_uuid}]" if order_uuid else ""

    if order_type == OrderType.LONG:
        # For LONG: SL must be below reference, TP must be above reference
        if stop_loss is not None and stop_loss >= reference_price:
            raise SignalException(
                f"Invalid LONG bracket order {order_id}: "
                f"stop_loss ({stop_loss}) must be < reference_price ({reference_price})"
            )
        if take_profit is not None and take_profit <= reference_price:
            raise SignalException(
                f"Invalid LONG bracket order {order_id}: "
                f"take_profit ({take_profit}) must be > reference_price ({reference_price})"
            )
    elif order_type == OrderType.SHORT:
        # For SHORT: SL must be above reference, TP must be below reference
        if stop_loss is not None and stop_loss <= reference_price:
            raise SignalException(
                f"Invalid SHORT bracket order {order_id}: "
                f"stop_loss ({stop_loss}) must be > reference_price ({reference_price})"
            )
        if take_profit is not None and take_profit >= reference_price:
            raise SignalException(
                f"Invalid SHORT bracket order {order_id}: "
                f"take_profit ({take_profit}) must be < reference_price ({reference_price})"
            )
    else:
        raise SignalException(
            f"Invalid order type for bracket order {order_id}: {order_type}. Must be LONG or SHORT"
        )
