# developer: Taoshidev
# Copyright (c) 2024 Taoshi Inc
import math
import re
import uuid
from typing import Optional

from vali_objects.enums.execution_type_enum import ExecutionType
from vali_objects.vali_config import TradePair, ValiConfig
from vali_objects.enums.order_type_enum import OrderType, StopCondition
from pydantic import BaseModel, model_validator, field_validator

# Fields of a trailing_stop dict and of a bracket_orders entry. Any other field is dropped.
TRAILING_STOP_FIELDS = frozenset({'trailing_percent', 'trailing_value'})
BRACKET_ORDER_PRICE_SIZE_FIELDS = frozenset({
    'stop_loss', 'take_profit', 'trailing_percent', 'trailing_value', 'leverage', 'value', 'quantity', 'bracket_pct',
})
BRACKET_ORDER_FIELDS = BRACKET_ORDER_PRICE_SIZE_FIELDS | {'order_uuid'}
SIGNAL_PRICE_SIZE_FIELDS = (
    'leverage', 'value', 'quantity', 'bracket_pct', 'limit_price', 'stop_loss', 'take_profit', 'stop_price',
)


class Signal(BaseModel):
    trade_pair: Optional[TradePair] = None
    order_type: Optional[OrderType] = None
    leverage: Optional[float] = None    # Multiplier of account size
    value: Optional[float] = None       # USD notional value
    quantity: Optional[float] = None    # Base currency, number of lots/coins/shares/etc.
    bracket_pct: Optional[float] = None  # fraction of the open position to close on BRACKET orders [0, 1]
    execution_type: ExecutionType = ExecutionType.MARKET
    limit_price: Optional[float] = None
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    stop_price: Optional[float] = None
    stop_condition: Optional[StopCondition] = None
    trailing_stop: Optional[dict] = None
    bracket_orders: Optional[list[dict]] = None

    @field_validator('trade_pair', mode='before')
    @classmethod
    def convert_trade_pair(cls, v):
        if isinstance(v, str):
            return TradePair.from_trade_pair_id(v) or v
        if isinstance(v, dict) and 'trade_pair_id' in v:
            return TradePair.from_trade_pair_id(v['trade_pair_id']) or v['trade_pair_id']
        if isinstance(v, list) and len(v) >= 1:
            return TradePair.from_trade_pair_id(v[0]) or v[0]
        return v

    @staticmethod
    def validate_intake(order_uuid: str | None, signal: "Signal") -> None:
        """
        Intake checks on an incoming order:
        - the order uuid format (ValiConfig.ORDER_UUID_PATTERN) on its uuid, each item of a FLAT_ALL /
          LIMIT_CANCEL comma-separated list, and each bracket order uuid. An empty uuid is fine (the
          validator generates one);
        - every price and size value (top level, trailing_stop, each bracket_orders entry) is a finite
          number or null; each bracket's bracket_pct is in [0, 1];
        - at most ValiConfig.MAX_BRACKET_ORDERS_PER_ORDER bracket_orders entries.

        Called at intake only, not from a model validator: Order subclasses Signal, and stored orders
        must still load. Raises ValueError.
        """
        bracket_orders = signal.bracket_orders or []
        if len(bracket_orders) > ValiConfig.MAX_BRACKET_ORDERS_PER_ORDER:
            raise ValueError(
                f"At most {ValiConfig.MAX_BRACKET_ORDERS_PER_ORDER} bracket_orders entries per order, got {len(bracket_orders)}"
            )
        numeric = [(k, getattr(signal, k)) for k in SIGNAL_PRICE_SIZE_FIELDS]
        numeric += [(f"trailing_stop.{k}", v) for k, v in (signal.trailing_stop or {}).items()]
        for i, bracket in enumerate(bracket_orders):
            if not isinstance(bracket, dict):
                raise ValueError(f"bracket_orders[{i}] must be an object")
            numeric += [(f"bracket_orders[{i}].{k}", bracket.get(k)) for k in BRACKET_ORDER_PRICE_SIZE_FIELDS]
        for name, v in numeric:
            if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)):
                raise ValueError(f"{name} must be a finite number, got {v!r}")
        for i, bracket in enumerate(bracket_orders):
            pct = bracket.get('bracket_pct')
            if pct is not None and not (0 <= pct <= 1):
                raise ValueError(f"bracket_orders[{i}].bracket_pct must be between 0 and 1, got {pct}")

        if signal.execution_type in (ExecutionType.FLAT_ALL, ExecutionType.LIMIT_CANCEL):
            uuids = [u.strip() for u in order_uuid.split(',') if u.strip()] if order_uuid else []
        else:
            uuids = [order_uuid] if order_uuid else []
        for bracket in signal.bracket_orders or []:
            if isinstance(bracket, dict) and 'order_uuid' in bracket:
                uuids.append(bracket['order_uuid'])
        for u in uuids:
            if not isinstance(u, str) or u in ('.', '..') or not re.fullmatch(ValiConfig.ORDER_UUID_PATTERN, u):
                raise ValueError(
                    f"Invalid order uuid {u!r}: use 1-128 characters from A-Z a-z 0-9 _ - : ."
                )

    # Pydantic v2 runs mode='before' validators in REVERSE definition order.
    # normalize_bracket_orders is defined first so it runs LAST.

    @model_validator(mode="before")
    @classmethod
    def normalize_bracket_orders(cls, values):
        """Convert top-level stop_loss/take_profit/trailing_stop into bracket_orders entries."""
        bracket_orders = values.get('bracket_orders')
        stop_loss = values.get('stop_loss')
        take_profit = values.get('take_profit')
        trailing_stop = values.get('trailing_stop')
        has_sl_tp = stop_loss is not None or take_profit is not None
        has_trailing = trailing_stop is not None

        execution_type = values.get('execution_type', ExecutionType.MARKET)
        if execution_type not in [ExecutionType.MARKET, ExecutionType.LIMIT, ExecutionType.STOP_LIMIT, ExecutionType.LIMIT_EDIT]:
            return values

        if (has_sl_tp or has_trailing) and not bracket_orders:
            bracket_entry = {'stop_loss': stop_loss, 'take_profit': take_profit, 'order_uuid': str(uuid.uuid4())}
            if has_trailing:
                if 'trailing_percent' in trailing_stop:
                    bracket_entry['trailing_percent'] = trailing_stop['trailing_percent']
                if 'trailing_value' in trailing_stop:
                    bracket_entry['trailing_value'] = trailing_stop['trailing_value']
            values['bracket_orders'] = [bracket_entry]
            return values

        if not bracket_orders:
            return values

        for bracket in bracket_orders:
            if not bracket.get('order_uuid'):
                bracket['order_uuid'] = str(uuid.uuid4())

        return values

    @model_validator(mode='before')
    @classmethod
    def validate_trailing_stop(cls, values):
        """Validate trailing_stop dict structure and range."""
        trailing_stop = values.get('trailing_stop')
        if trailing_stop is None:
            return values

        if not isinstance(trailing_stop, dict):
            raise ValueError("trailing_stop must be a dict")

        has_percent = 'trailing_percent' in trailing_stop
        has_value = 'trailing_value' in trailing_stop

        if has_percent == has_value:
            raise ValueError("trailing_stop must contain exactly one of 'trailing_percent' or 'trailing_value'")

        if has_percent:
            pct = float(trailing_stop['trailing_percent'])
            if not (0 < pct < 1):
                raise ValueError(f"trailing_percent must be between 0 and 1 (exclusive), got {pct}")

        if has_value:
            val = float(trailing_stop['trailing_value'])
            if val <= 0:
                raise ValueError(f"trailing_value must be greater than 0, got {val}")

        return values

    @model_validator(mode='before')
    @classmethod
    def drop_unknown_bracket_fields(cls, values):
        """Keep only TRAILING_STOP_FIELDS in trailing_stop and BRACKET_ORDER_FIELDS in each bracket_orders entry."""
        if not isinstance(values, dict):
            return values
        trailing_stop = values.get('trailing_stop')
        if isinstance(trailing_stop, dict):
            values['trailing_stop'] = {k: v for k, v in trailing_stop.items() if k in TRAILING_STOP_FIELDS}
        bracket_orders = values.get('bracket_orders')
        if isinstance(bracket_orders, list):
            values['bracket_orders'] = [
                {k: v for k, v in b.items() if k in BRACKET_ORDER_FIELDS} if isinstance(b, dict) else b
                for b in bracket_orders
            ]
        return values

    @model_validator(mode='before')
    def validate_order_type(cls, values):
        """Validate order type restrictions and normalize size sign for SHORT."""
        execution_type = values.get('execution_type')
        if execution_type in [ExecutionType.LIMIT_EDIT, ExecutionType.LIMIT_CANCEL, ExecutionType.FLAT_ALL]:
            return values

        order_type = values.get('order_type')
        for field in ['leverage', 'value', 'quantity']:
            size = values.get(field)
            if size is not None:
                if order_type == OrderType.LONG and size < 0:
                    raise ValueError(f"{field} must be positive for LONG orders.")
                elif order_type == OrderType.SHORT:
                    values[field] = -1.0 * abs(size)

        return values

    @model_validator(mode='before')
    def validate_size_fields(cls, values):
        """Exactly one of leverage/value/quantity must be provided."""
        execution_type = values.get('execution_type')
        order_type = values.get('order_type')
        if execution_type in [ExecutionType.LIMIT_CANCEL, ExecutionType.FLAT_ALL] or order_type == OrderType.FLAT:
            return values

        fields = ['leverage', 'value', 'quantity']
        filled = [f for f in fields if values.get(f) is not None]

        if execution_type != ExecutionType.BRACKET and len(filled) != 1:
            raise ValueError(f"Exactly one of {fields} must be provided, got {filled}")

        bracket_pct = values.get('bracket_pct')
        if execution_type != ExecutionType.BRACKET and bracket_pct is not None:
            raise ValueError("bracket_pct is only supported for BRACKET orders")

        if len(filled) == 1 and bracket_pct is not None:
            raise ValueError(f"bracket_pct cannot be combined with size fields {filled} on BRACKET orders")

        if execution_type == ExecutionType.BRACKET and bracket_pct is not None:
            if not (0 <= float(bracket_pct) <= 1):
                raise ValueError(f"bracket_pct must be between 0 and 1 (inclusive), got {bracket_pct}")

        return values

    @model_validator(mode='before')
    def validate_price_fields(cls, values):
        """Validate price fields based on execution type."""
        execution_type = values.get('execution_type')
        order_type = values.get('order_type')

        if execution_type == ExecutionType.LIMIT:
            limit_price = values.get('limit_price')
            if not limit_price:
                raise ValueError("Limit price must be specified for LIMIT orders")

            sl = values.get('stop_loss')
            tp = values.get('take_profit')
            has_trailing = values.get('trailing_stop') is not None
            if order_type == OrderType.LONG and (((sl and not has_trailing) and sl >= limit_price) or (tp and tp <= limit_price)):
                raise ValueError(
                    f"LONG LIMIT orders must satisfy: stop_loss < limit_price < take_profit. "
                    f"Got stop_loss={sl}, limit_price={limit_price}, take_profit={tp}"
                )
            elif order_type == OrderType.SHORT and (((sl and not has_trailing) and sl <= limit_price) or (tp and tp >= limit_price)):
                raise ValueError(
                    f"SHORT LIMIT orders must satisfy: take_profit < limit_price < stop_loss. "
                    f"Got take_profit={tp}, limit_price={limit_price}, stop_loss={sl}"
                )

        elif execution_type == ExecutionType.STOP_LIMIT:
            stop_price = values.get('stop_price')
            limit_price = values.get('limit_price')
            stop_condition = values.get('stop_condition')

            if not stop_price or float(stop_price) <= 0:
                raise ValueError("stop_price must be specified and > 0 for STOP_LIMIT orders")
            if not limit_price or float(limit_price) <= 0:
                raise ValueError("limit_price must be specified and > 0 for STOP_LIMIT orders")
            if stop_condition is None:
                raise ValueError("stop_condition must be specified for STOP_LIMIT orders (GTE or LTE)")
            # Validate stop_condition is a valid enum value
            if isinstance(stop_condition, str):
                try:
                    StopCondition.from_string(stop_condition)
                except ValueError:
                    raise ValueError(f"Invalid stop_condition '{stop_condition}'. Must be GTE or LTE")

            # Validate SL/TP against limit_price (same as LIMIT order validation)
            sl = values.get('stop_loss')
            tp = values.get('take_profit')
            has_trailing = values.get('trailing_stop') is not None
            if order_type == OrderType.LONG and (((sl and not has_trailing) and sl >= float(limit_price)) or (tp and tp <= float(limit_price))):
                raise ValueError(
                    f"LONG STOP_LIMIT orders must satisfy: stop_loss < limit_price < take_profit. "
                    f"Got stop_loss={sl}, limit_price={limit_price}, take_profit={tp}"
                )
            elif order_type == OrderType.SHORT and (((sl and not has_trailing) and sl <= float(limit_price)) or (tp and tp >= float(limit_price))):
                raise ValueError(
                    f"SHORT STOP_LIMIT orders must satisfy: take_profit < limit_price < stop_loss. "
                    f"Got take_profit={tp}, limit_price={limit_price}, stop_loss={sl}"
                )

        elif execution_type == ExecutionType.BRACKET:
            sl = values.get('stop_loss')
            tp = values.get('take_profit')
            trailing_stop = values.get('trailing_stop')
            bracket_orders = values.get('bracket_orders')

            if sl is None and tp is None and trailing_stop is None and bracket_orders:
                if len(bracket_orders) != 1:
                    raise ValueError("bracket_orders must contain exactly one entry when used for BRACKET orders")
                sl = bracket_orders[0].get('stop_loss')
                tp = bracket_orders[0].get('take_profit')
                if bracket_orders[0].get('trailing_percent') is not None or bracket_orders[0].get('trailing_value') is not None:
                    trailing_stop = bracket_orders[0]

            if sl is None and tp is None and trailing_stop is None:
                raise ValueError("Bracket order must specify at least one of stop_loss, take_profit, or trailing_stop")

            if sl is not None and float(sl) <= 0:
                raise ValueError("stop_loss must be greater than 0")

            if tp is not None and float(tp) <= 0:
                raise ValueError("take_profit must be greater than 0")

            if sl is not None and tp is not None and float(sl) == float(tp):
                raise ValueError("stop_loss and take_profit must be unique")

        return values

    # Defined last so it runs first among the mode='before' validators (reverse definition order). Keep it last.
    @model_validator(mode='before')
    @classmethod
    def normalize_order_type(cls, values):
        """Convert a string order_type to OrderType before the other validators compare it with the members.

        These validators run before field parsing, so order_type is the raw input: an OrderType, or its string value
        when the signal comes from JSON (a miner's signal validated again on the validator). OrderType is a plain
        Enum, so the string never equals the member and the LONG/SHORT/FLAT rules would be skipped. A string that is
        not an OrderType value is left as is for field parsing to refuse.
        """
        if isinstance(values, dict) and isinstance(values.get('order_type'), str):
            try:
                values['order_type'] = OrderType(values['order_type'])
            except ValueError:
                pass
        return values

    @staticmethod
    def parse_trade_pair_from_signal(signal) -> TradePair | None:
        if not signal or not isinstance(signal, dict):
            return None
        if 'trade_pair' not in signal:
            return None
        temp = signal["trade_pair"]
        # Handle list format from model_dump(mode='json'): ['BTCUSD', 'BTC/USD', ...]
        if isinstance(temp, list) and len(temp) >= 1:
            return TradePair.from_trade_pair_id(temp[0])
        # Handle dict format: {'trade_pair_id': 'BTCUSD', ...}
        if isinstance(temp, dict) and 'trade_pair_id' in temp:
            return TradePair.from_trade_pair_id(temp['trade_pair_id'])
        # Handle string format: 'BTCUSD'
        if isinstance(temp, str):
            return TradePair.from_trade_pair_id(temp)
        return None

    def __str__(self):
        base = {
            'trade_pair': str(self.trade_pair) if self.trade_pair else None,
            'order_type': str(self.order_type),
            'leverage': self.leverage,
            'value': self.value,
            'quantity': self.quantity,
            'execution_type': str(self.execution_type),
            'bracket_orders': self.bracket_orders
        }
        if self.execution_type == ExecutionType.MARKET:
            return str(base)

        elif self.execution_type == ExecutionType.LIMIT:
            base.update({
                'limit_price': self.limit_price,
                'stop_loss': self.stop_loss,
                'take_profit': self.take_profit
            })
            return str(base)

        elif self.execution_type == ExecutionType.STOP_LIMIT:
            base.update({
                'stop_price': self.stop_price,
                'stop_condition': str(self.stop_condition) if self.stop_condition else None,
                'limit_price': self.limit_price,
                'stop_loss': self.stop_loss,
                'take_profit': self.take_profit
            })
            return str(base)

        elif self.execution_type == ExecutionType.LIMIT_CANCEL:
            return str(base)

        elif self.execution_type == ExecutionType.FLAT_ALL:
            return str(base)

        return str({**base, 'Error': 'Unknown execution type'})
