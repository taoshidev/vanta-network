# developer: Taoshidev
# Copyright (c) 2024 Taoshi Inc

from typing import Optional as OptionalType
import uuid

from time_util.time_util import TimeUtil
from pydantic import field_validator, model_validator

from vali_objects.enums.order_source_enum import OrderSource
from vali_objects.enums.execution_type_enum import ExecutionType
from vali_objects.vali_config import TradePair
from vali_objects.enums.order_type_enum import StopCondition
from vali_objects.vali_dataclasses.order_signal import Signal
from vali_objects.vali_dataclasses.price_source import PriceSource


class Order(Signal):
    price: float                # Quote currency
    bid: float = 0              # Quote currency
    ask: float = 0              # Quote currency
    slippage: float = 0
    quote_usd_rate: float = 0.0 # Conversion rate from quote currency to USD
    usd_base_rate: float = 0.0  # Conversion rate from usd to base currency
    processed_ms: int
    # When the validator received the request that created this order. processed_ms can move away from it (a limit
    # order filled on arrival takes its quote's time); None for orders no request created and orders from before.
    received_ms: OptionalType[int] = None
    order_uuid: str
    price_sources: list = []
    src: int = OrderSource.ORGANIC
    realized_pnl: float = 0
    margin_loan: float = 0.0
    # Liquidity flag. None=unknown (priced as taker), True=taker, False=maker.
    is_hl_taker: OptionalType[bool] = None
    # Permissionless entity miner that relayed the trader's order (docs/pem_envelope.md). None for an order the
    # miner sent itself, and for orders the validator generates (elimination and deprecation closes, corrections)
    relay_hotkey: OptionalType[str] = None

    @field_validator('trade_pair', mode='before')
    @classmethod
    def convert_trade_pair(cls, v):
        """Convert trade_pair_id string or dict to TradePair object if needed."""
        if isinstance(v, str):
            return TradePair.from_trade_pair_id(v)
        elif isinstance(v, dict):
            # Handle dict with 'trade_pair_id' key (from disk serialization)
            if 'trade_pair_id' in v:
                return TradePair.from_trade_pair_id(v['trade_pair_id'])
        elif isinstance(v, list) and len(v) >= 1:
            # Handle list format ['BTCUSD', 'BTC/USD'] from to_python_dict()
            return TradePair.from_trade_pair_id(v[0])
        return v

    @field_validator('execution_type', mode='before')
    @classmethod
    def convert_execution_type(cls, v):
        """Convert execution_type string to ExecutionType enum if needed."""
        if isinstance(v, str):
            return ExecutionType.from_string(v)
        return v

    @field_validator('stop_condition', mode='before')
    @classmethod
    def convert_stop_condition(cls, v):
        """Convert stop_condition string to StopCondition enum if needed."""
        if isinstance(v, str):
            return StopCondition.from_string(v)
        return v

    @model_validator(mode='before')
    @classmethod
    def handle_trade_pair_id(cls, values):
        """Handle dict input with 'trade_pair_id' instead of 'trade_pair'."""
        if isinstance(values, dict) and 'trade_pair_id' in values and 'trade_pair' not in values:
            # Create new dict with trade_pair instead of trade_pair_id (immutable approach)
            return {k: v for k, v in values.items() if k != 'trade_pair_id'} | {'trade_pair': values['trade_pair_id']}
        return values

    @model_validator(mode="after")
    def set_conversion_defaults(self):
        """
        Initializes quote_usd_rate and usd_base_rate based on the trade pair.
        Only sets values if they were left at the default 0.
        """
        # Skip for FLAT_ALL or other cases where trade_pair is None
        if self.trade_pair is None:
            return self

        base = self.trade_pair.base  # e.g. BTC in BTCUSDC
        quote = self.trade_pair.quote  # e.g. USDC in BTCUSDC
        price = self.price

        if price == 0:
            return self

        if self.quote_usd_rate == 0:
            if "USD" in quote:
                self.quote_usd_rate = 1.0
            elif base == "USD":
                self.quote_usd_rate = 1.0 / price

        if self.usd_base_rate == 0:
            if base == "USD":
                self.usd_base_rate = 1.0
            elif "USD" in quote:
                self.usd_base_rate = 1.0 / price

        return self

    @field_validator('price', 'processed_ms', mode='before')
    def validate_values(cls, v, info):
        if info.field_name == 'price' and v < 0:
            raise ValueError("Price must be greater than 0")
        if info.field_name == 'processed_ms' and v < 0:
            raise ValueError("processed_ms must be greater than 0")
        return v

    @field_validator('order_uuid', mode='before')
    def ensure_order_uuid_is_string(cls, v):
        if not isinstance(v, str):
            v = str(v)
        return v

    @field_validator('price_sources', mode='before')
    def validate_price_sources(cls, v):
        if isinstance(v, list):
            return [PriceSource(**ps) if isinstance(ps, dict) else ps for ps in v]
        return v

    @field_validator('bracket_orders', mode='before')
    @classmethod
    def ensure_bracket_order_uuids(cls, v):
        if isinstance(v, list):
            for sub in v:
                if isinstance(sub, dict) and 'order_uuid' not in sub:
                    sub['order_uuid'] = str(uuid.uuid4())
        return v

    # @model_validator(mode='before')
    # def validate_size(cls, values):
    #     """
    #     Ensure that size meets min and maximum requirements
    #     """
    #     order_type = values['order_type']
    #     is_flat_order = order_type == OrderType.FLAT or order_type == 'FLAT'
    #     lev = values['leverage']
    #     val = values.get('value')
    #     if not is_flat_order and not (ValiConfig.ORDER_MIN_LEVERAGE <= abs(lev) <= ValiConfig.ORDER_MAX_LEVERAGE):
    #         raise ValueError(
    #             f"Order leverage must be between {ValiConfig.ORDER_MIN_LEVERAGE} and {ValiConfig.ORDER_MAX_LEVERAGE}, provided - lev [{lev}] and order_type [{order_type}] ({type(order_type)})")
    #     if val is not None and not is_flat_order and not ValiConfig.ORDER_MIN_VALUE <= abs(val):
    #         raise ValueError(f"Order value must be greater than {ValiConfig.ORDER_MIN_VALUE}, provided value is {abs(val)}")
    #     return values

    @model_validator(mode="before")
    def validate_size_fields(cls, values):
        """
        Overrides inherited validate_size_fields from Signal.
        Order can have all three leverage/value/quantity fields filled.
        """
        return values

    @model_validator(mode='before')
    @classmethod
    def validate_price_fields(cls, values):
        """
        Overrides inherited validate_price_fields from Signal.
        Filled orders don't require limit_price/stop_price — those were trigger conditions.
        """
        return values

    @model_validator(mode='before')
    @classmethod
    def normalize_order_type(cls, values):
        """
        Overrides inherited normalize_order_type from Signal.
        A stored order (disk, checkpoint, sync, websocket) is a record of what was applied: its order_type stays a
        string here, so the LONG/SHORT entry rules in validate_order_type skip it as they always did, and an order
        accepted before those rules held for strings (e.g. a LONG with a negative size, which reduced the position)
        still loads. Field parsing still converts it to OrderType. Orders built in code pass the enum and are
        still checked; miner signals are checked as Signal.
        """
        return values

    @classmethod
    def from_dict(cls, order_dict):
        """
        Create Order from dict. Pydantic validators handle all conversions:
        - trade_pair_id (str) -> trade_pair (TradePair)
        - order_type (str) -> order_type (OrderType)
        """
        return cls(**order_dict)

    def get_order_age(self, order):
        return TimeUtil.now_in_millis() - order.processed_ms

    def to_python_dict(self):
        trade_pair_id = None
        trade_pair_name = None
        if self.trade_pair is not None:
            trade_pair_id = self.trade_pair.trade_pair_id if hasattr(self.trade_pair, 'trade_pair_id') else 'unknown'
            trade_pair_name = self.trade_pair.trade_pair if hasattr(self.trade_pair, 'trade_pair') else 'unknown'

        return {
            'trade_pair_id': trade_pair_id,
            'trade_pair': [trade_pair_id, trade_pair_name],
            'order_type': self.order_type.name,
            'leverage': self.leverage,
            'value': self.value,
            'quantity': self.quantity,
            'price': self.price,
            'bid': self.bid,
            'ask': self.ask,
            'slippage': self.slippage,
            'quote_usd_rate': self.quote_usd_rate,
            'usd_base_rate': self.usd_base_rate,
            'processed_ms': self.processed_ms,
            'received_ms': self.received_ms,
            'price_sources': self.price_sources,
            'order_uuid': self.order_uuid,
            'src': self.src,
            'is_hl_taker': self.is_hl_taker,
            'relay_hotkey': self.relay_hotkey,
            'execution_type': self.execution_type.name if self.execution_type else None,
            'realized_pnl': self.realized_pnl,
            'limit_price': self.limit_price,
            'stop_loss': self.stop_loss,
            'take_profit': self.take_profit,
            'margin_loan': self.margin_loan,
            'trailing_stop': self.trailing_stop,
            'bracket_orders': self.bracket_orders,
            'stop_price': self.stop_price,
            'stop_condition': str(self.stop_condition) if self.stop_condition else None,
            'bracket_pct': self.bracket_pct,
        }

    def to_dashboard(self, include_trade_pair: bool = False) -> dict:
        results = {
            "t": self.order_type.name,
            "v": self.value,
            "e": self.execution_type.name,
            "p": self.processed_ms,
        }

        if self.leverage is not None:
            results["l"] = self.leverage

        if self.quantity is not None:
            results["q"] = self.quantity

        if self.bracket_pct is not None:
            results["bpct"] = self.bracket_pct

        if self.price:
            results["pr"] = self.price

        if self.slippage:
            results["s"] = self.slippage

        if self.realized_pnl:
            results["rp"] = self.realized_pnl

        if include_trade_pair and self.trade_pair is not None:
            results["tp"] = self.trade_pair.trade_pair

        if self.limit_price is not None:
            results["lp"] = self.limit_price

        if self.stop_loss is not None:
            results["sl"] = self.stop_loss

        if self.trailing_stop is not None:
            tsl_compact = {}
            if 'trailing_percent' in self.trailing_stop:
                tsl_compact["pct"] = self.trailing_stop["trailing_percent"]
            if 'trailing_value' in self.trailing_stop:
                tsl_compact["val"] = self.trailing_stop["trailing_value"]
            results["tsl"] = tsl_compact

        if self.take_profit is not None:
            results["tk"] = self.take_profit

        if self.bracket_orders is not None:
            unfilled_orders = {}
            for sub_order in self.bracket_orders:
                sub_bracket_orders = {}
                if sl := sub_order.get("stop_loss"):
                    sub_bracket_orders["sl"] = sl
                if tp := sub_order.get("take_profit"):
                    sub_bracket_orders["tp"] = tp
                if val := sub_order.get("value"):
                    sub_bracket_orders["v"] = val
                if qty := sub_order.get("quantity"):
                    sub_bracket_orders["q"] = qty
                if bpct := sub_order.get("bracket_pct"):
                    sub_bracket_orders["bpct"] = bpct

                tsl_compact = {}
                if 'trailing_percent' in sub_order:
                    tsl_compact["pct"] = sub_order["trailing_percent"]
                if 'trailing_value' in sub_order:
                    tsl_compact["val"] = sub_order["trailing_value"]

                if tsl_compact:
                    sub_bracket_orders["tsl"] = tsl_compact

                unfilled_orders[sub_order["order_uuid"]] = sub_bracket_orders
            results["uo"] = unfilled_orders  # index as uo to match positions

        if self.execution_type == ExecutionType.STOP_LIMIT:
            results["sp"] = self.stop_price
            results["cond"] = self.stop_condition.name

        return results

    def __str__(self):
        # Ensuring the `trade_pair.trade_pair_id` is accessible for the string representation
        # This assumes that trade_pair_id is a valid attribute of trade_pair
        d = self.to_python_dict()
        return str(d)
