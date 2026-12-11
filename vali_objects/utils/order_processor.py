import uuid
import json
from dataclasses import dataclass
from typing import Optional


from vali_objects.enums.execution_type_enum import ExecutionType
from vali_objects.enums.order_type_enum import OrderType
from vali_objects.enums.order_source_enum import OrderSource
from vali_objects.exceptions.signal_exception import SignalException
from vali_objects.trade_pair import NATIVE_CRYPTO_TO_HL_TRADE_PAIR, TradePair
from vali_objects.vali_config import ValiConfig
from vali_objects.utils.limit_order.limit_order_client import LimitOrderClient
from vali_objects.utils.market_order.market_order_client import MarketOrderClient
from vali_objects.miner_account.account_size_lock import AccountSizeLock
from vali_objects.miner_account.miner_account_client import MinerAccountClient
from vali_objects.miner_account.standard_miner import StandardMinerAccount
from vali_objects.enums.miner_bucket_enum import EXISTING_RULES_BUCKETS, MinerBucket
from vali_objects.vali_dataclasses.order import Order
from vali_objects.vali_dataclasses.order_signal import Signal
from vali_objects.vali_dataclasses.position import Position
from vali_objects.vali_dataclasses.price_source import PriceSource
from vali_objects.utils.limit_order.order_utils import OrderSize
from vali_objects.vali_config import ValiConfig
from entity_management.entity_utils import is_synthetic_hotkey
from shared_objects.log import logger
from shared_objects.rpc.rpc_client_base import RPCCallTimeoutError

def _max_price_age_ms(speed_bumped: bool) -> Optional[int]:
    """A request the account's speed bump held fills on no websocket price more than SPEED_BUMP_MS old, on a REST price
    instead (see ValiConfig.SPEED_BUMP_MS)."""
    return ValiConfig.SPEED_BUMP_MS if speed_bumped else None


def _validate_required(value, field_type: type):
    if not value:
        raise SignalException(f"{field_type.__name__} could not be validated")
    return value


def _validate_single_size(quantity: float | None, value: float | None, leverage: float | None):
    specified = sum(x is not None for x in (quantity, value, leverage))
    if specified != 1:
        raise SignalException(
            "Exactly one of quantity, value, or leverage must be provided."
        )

@dataclass(frozen=True)
class OrderProcessingResult:
    """
    Standardized result from order processing.

    Attributes:
        execution_type: Type of execution (MARKET, LIMIT, BRACKET, LIMIT_CANCEL)
        success: Whether processing succeeded (always True if no exception raised)
        order: The created/processed Order object (None for LIMIT_CANCEL)
        result_dict: Result dictionary (used for LIMIT_CANCEL response)
        updated_position: Updated position (used for MARKET orders)
        should_track_uuid: Whether to add UUID to tracker (False for LIMIT_CANCEL)
        binding_cap: Which limit shrank the order, when one did. None on a full fill.
    """
    execution_type: ExecutionType
    success: bool = True
    order: Optional[Order] = None
    result_dict: Optional[dict] = None
    updated_position: Optional[Position] = None
    should_track_uuid: bool = True
    binding_cap: Optional[str] = None

    @property
    def order_for_logging(self) -> Optional[Order]:
        return self.order

    def get_response_json(self) -> str:
        if self.order:
            # An order that was sized down still succeeds, so the cap is the only signal the
            # miner gets that they did not get the size they asked for.
            if self.binding_cap:
                return str({**self.order.to_python_dict(), 'binding_cap': self.binding_cap})
            return self.order.__str__()
        elif self.result_dict:
            return json.dumps(self.result_dict)
        return ""


class OrderProcessor:
    def __init__(
        self,
        limit_order_client: LimitOrderClient,
        market_order_client: MarketOrderClient,
        miner_account_client: MinerAccountClient,
    ):
        self.limit_order_client = limit_order_client
        self.market_order_client = market_order_client
        self.miner_account_client = miner_account_client

    def validate(
        self,
        hotkey: str,
        execution_type: ExecutionType,
        trade_pair: TradePair | None,
        order_type: OrderType | None,
    ) -> tuple[bool, str, Optional[TradePair]]:
        """
        Returns (ok, error_msg, resolved_trade_pair). Covers elimination,
        native crypto remapping, trade pair validity, asset class, and market hours.
        """
        # Native crypto remapping
        if trade_pair is not None and trade_pair in NATIVE_CRYPTO_TO_HL_TRADE_PAIR:
            trade_pair = NATIVE_CRYPTO_TO_HL_TRADE_PAIR[trade_pair]
            logger.info(f"Remapped native trade pair {trade_pair.trade_pair_id}")

        # Trade pair checks
        if execution_type not in (ExecutionType.LIMIT_CANCEL, ExecutionType.LIMIT_EDIT, ExecutionType.FLAT_ALL):
            if trade_pair is None:
                return False, "Invalid trade pair in signal.", None
            if trade_pair.is_blocked:
                return False, f"Trade pair [{trade_pair.trade_pair_id}] is no longer supported.", trade_pair

        # Flat-only check
        if trade_pair is not None and trade_pair.is_flat_only and order_type != OrderType.FLAT:
            return False, f"Trade pair [{trade_pair.trade_pair_id}] is being discontinued. Please close your position.", trade_pair

        miner_account = self.miner_account_client.get_account(hotkey)

        # A hotkey registered after the standard miner cutoff block trades only the account it opened. Orders that
        # close or cancel always pass, so nobody is held in a position while the registration answer is pending
        record = getattr(miner_account, "standard_account", None)
        if not isinstance(record, StandardMinerAccount):
            record = None  # also for the mocked accounts of tests
        closing = execution_type in (ExecutionType.FLAT_ALL, ExecutionType.LIMIT_CANCEL) or order_type == OrderType.FLAT
        # A hotkey already trading on the existing rules (a state from before its validator knew the cutoff) stays there
        on_existing_rules = getattr(miner_account, "miner_bucket", None) in EXISTING_RULES_BUCKETS
        if record is None and not closing and not on_existing_rules and not is_synthetic_hotkey(hotkey):
            after_cutoff = self.miner_account_client.is_registered_after_cutoff(hotkey)
            if after_cutoff is None:
                msg = f"The registration of hotkey [{hotkey}] is not known yet. Please try again shortly."
                logger.warning(msg)
                return False, msg, trade_pair
            if after_cutoff is True:
                msg = f"Hotkey [{hotkey}] must open an account before placing orders."
                logger.warning(msg)
                return False, msg, trade_pair
        elif record is not None and record.is_closed and not closing:
            msg = f"The account of hotkey [{hotkey}] is closed and cannot trade again."
            logger.warning(msg)
            return False, msg, None
        size_lock = getattr(miner_account, "size_lock", None)
        if isinstance(size_lock, AccountSizeLock) and size_lock.is_closed and not closing:
            msg = f"The account of hotkey [{hotkey}] is closed and cannot trade again."
            logger.warning(msg)
            return False, msg, None

        if not miner_account:
            msg = f"Miner account for hotkey [{hotkey}] is not yet initialized. Please try again shortly."
            logger.warning(msg)
            return False, msg, trade_pair

        # Elimination check
        if miner_account.miner_bucket == MinerBucket.ELIMINATED:
            msg = (
                f"This miner hotkey {hotkey} has been eliminated and cannot participate in this subnet. "
                f"Try again after re-registering."
            )
            logger.warning(msg)
            return False, msg, None
        elif miner_account.miner_bucket == MinerBucket.ENTITY:
            msg = (f"Entity hotkey {hotkey} cannot place orders directly. "
                   f"Please use a subaccount (synthetic hotkey) to place orders.")
            logger.warning(msg)
            return False, msg, None


        # Asset class check (FLAT market orders bypass this)
        if trade_pair is not None and order_type != OrderType.FLAT and execution_type != ExecutionType.FLAT_ALL:
            if not miner_account.asset_class:
                msg = (
                    f"No asset class selected for hotkey [{hotkey}]. "
                    f"Select an asset class with `vanta asset select` before placing orders "
                    f"(docs/miner.md, Selecting an asset class with the Vanta CLI)"
                )
                return False, msg, trade_pair
            is_pro = bool(miner_account.miner_bucket and miner_account.miner_bucket.is_pro)
            if not miner_account.asset_class.can_trade(trade_pair, is_pro):
                msg = f"Selected asset class [{miner_account.asset_class}] cannot submit orders for trade pair [{trade_pair.trade_pair}]."
                return False, msg, trade_pair

        return True, "", trade_pair

    def process_vanta_signal(
        self,
        hotkey: str,
        signal: Signal,
        order_uuid: str,
        now_ms: int,
        received_ms: Optional[int] = None,
        speed_bumped: bool = False,
        relay_hotkey: Optional[str] = None,
    ) -> OrderProcessingResult:
        """speed_bumped: the account's speed bump held the request, which is processed at now_ms as if it arrived then.
        relay_hotkey is the permissionless entity miner that relayed a trader's order, recorded on every
        order this signal creates (and on the fills and brackets that later come from them)."""
        order_uuid = order_uuid or str(uuid.uuid4())
        execution_type = signal.execution_type
        # The signal is processed as it arrives unless the caller says when it arrived
        received_ms = now_ms if received_ms is None else received_ms

        if execution_type == ExecutionType.MARKET:
            return self.process_market_order(hotkey, signal, order_uuid, now_ms, received_ms=received_ms,
                                             speed_bumped=speed_bumped, relay_hotkey=relay_hotkey)

        elif execution_type == ExecutionType.FLAT_ALL:
            return self.process_flat_all(hotkey, order_uuid, now_ms, received_ms=received_ms,
                                         speed_bumped=speed_bumped, relay_hotkey=relay_hotkey)

        elif execution_type in (ExecutionType.LIMIT, ExecutionType.BRACKET, ExecutionType.STOP_LIMIT):
            order = self.process_unfilled_order(hotkey, signal, order_uuid, now_ms, execution_type,
                                                received_ms=received_ms, speed_bumped=speed_bumped,
                                                relay_hotkey=relay_hotkey)
            return OrderProcessingResult(execution_type=execution_type, order=order, should_track_uuid=True)

        elif execution_type == ExecutionType.LIMIT_CANCEL:
            result = self.process_limit_cancel(hotkey, signal.trade_pair, order_uuid, now_ms)
            return OrderProcessingResult(execution_type=ExecutionType.LIMIT_CANCEL, result_dict=result, should_track_uuid=False)

        elif execution_type == ExecutionType.LIMIT_EDIT:
            order = self.process_limit_edit(hotkey, signal, order_uuid, now_ms, received_ms=received_ms,
                                            speed_bumped=speed_bumped, relay_hotkey=relay_hotkey)
            return OrderProcessingResult(execution_type=ExecutionType.LIMIT_EDIT, order=order, should_track_uuid=False)

        else:
            raise SignalException(f"{hotkey} {order_uuid} invalid execution type")

    def process_market_order(
        self,
        hotkey: str,
        signal: Signal,
        order_uuid: str,
        now_ms: int,
        received_ms: Optional[int] = None,
        speed_bumped: bool = False,
        relay_hotkey: Optional[str] = None,
    ) -> OrderProcessingResult:
        order_size = OrderSize(leverage=signal.leverage, value=signal.value, quantity=signal.quantity)
        trade_pair = _validate_required(signal.trade_pair, TradePair)
        order_type = _validate_required(signal.order_type, OrderType)
        if signal.bracket_orders:
            total_unfilled = self.limit_order_client.count_unfilled_orders_for_hotkey(hotkey)
            if total_unfilled + len(signal.bracket_orders) > ValiConfig.MAX_UNFILLED_LIMIT_ORDERS:
                raise SignalException(
                    f"miner has too many unfilled limit orders "
                    f"[{total_unfilled}] + [{len(signal.bracket_orders)}] > [{ValiConfig.MAX_UNFILLED_LIMIT_ORDERS}]"
                )
        result = self.market_order_client.execute_order(
            hotkey,
            order_uuid,
            trade_pair,
            ExecutionType.MARKET,
            order_type,
            order_size,
            order_src=OrderSource.ORGANIC,
            now_ms=now_ms,
            enforce_cooldown=True,
            received_ms=received_ms,
            max_price_age_ms=_max_price_age_ms(speed_bumped),
            # Held, the brackets were set against an older price: an order they no longer fit is refused, not
            # filled without them
            bracket_orders=signal.bracket_orders if speed_bumped else None,
            relay_hotkey=relay_hotkey,
        )
        if result is None:
            return OrderProcessingResult(ExecutionType.MARKET)

        created_order, updated_position = result
        binding_cap = getattr(result, 'binding_cap', None)
        # POST-COMMIT side effects: the position write above is durable. A failure past this point
        # must NOT propagate — the handler's except path treats any exception as "apply failed",
        # releases the uuid claim, and invites the placer to resend, which would double-apply a
        # committed order. Brackets/cancels are best-effort against a bouncing LimitOrderServer.
        try:
            if updated_position and updated_position.is_closed_position:
                self.process_limit_cancel(hotkey, trade_pair, "ALL", now_ms, ExecutionType.BRACKET)

            if created_order and (updated_position and not updated_position.is_closed_position) and signal.bracket_orders:
                created_order.bracket_orders = signal.bracket_orders
                self.limit_order_client.create_sltp_order(hotkey, created_order)
        except Exception as e:
            logger.error(
                f"[ORDER_PROCESSOR] {hotkey} {order_uuid} order COMMITTED but post-commit "
                f"bracket/cancel side effect failed (order stands, brackets may be missing): {e}"
            )

        return OrderProcessingResult(
            execution_type=ExecutionType.MARKET,
            order=created_order,
            updated_position=updated_position,
            should_track_uuid=True,
            binding_cap=binding_cap,
        )

    def process_flat_all(
        self,
        hotkey: str,
        order_uuid: str,
        now_ms: int,
        received_ms: Optional[int] = None,
        speed_bumped: bool = False,
        relay_hotkey: Optional[str] = None,
    ) -> OrderProcessingResult:
        close_all = bool(order_uuid and order_uuid.strip().upper() == "ALL")
        position_uuids = None if close_all else [u.strip() for u in order_uuid.split(',')] if order_uuid else []
        closed_trade_pair_ids = self.market_order_client.close_positions(
            hotkey=hotkey,
            position_uuids=position_uuids,
            close_all=close_all,
            now_ms=now_ms,
            received_ms=received_ms,
            max_price_age_ms=_max_price_age_ms(speed_bumped),
            relay_hotkey=relay_hotkey,
        )
        self._cancel_brackets_of_closed_pairs(hotkey, closed_trade_pair_ids, now_ms)
        return OrderProcessingResult(execution_type=ExecutionType.FLAT_ALL, should_track_uuid=True)

    def _cancel_brackets_of_closed_pairs(self, hotkey: str, closed_trade_pair_ids: list[str] | None, now_ms: int) -> None:
        """
        Cancel the bracket orders of the trade pairs close_positions reported for a FLAT_ALL (the
        pairs it closed, see MarketOrderManager.close_positions), and of no other pair: the rule a
        single FLAT follows for its own pair. A position this FLAT_ALL left open (not in the uuid
        list, or its close failed) keeps its stop loss and take profit; closing nothing cancels
        nothing.

        Post-commit: the closes are durable, so nothing here may raise (see process_market_order).
        Each pair is cancelled on its own, so one failure leaves the other pairs' cancels to run.
        The exception is a call that times out: the limit order server is not answering, and every
        further cancel would wait out the same timeout while this request holds its handler
        thread, so the loop stops there.

        A bracket this leaves on a closed pair is not gone for good, and not gone at once either.
        The limit order daemon (LimitOrderManager.check_and_fill_limit_orders) cancels a bracket
        whose pair has no open position, or whose open position was opened after the bracket was
        placed, but only on a pass that evaluates the pair's brackets: not while the pair is
        blocked, while its market is closed, during the equities pre-market, after-hours and night
        sessions, or while no recent websocket price has arrived for it. Until such a pass the
        bracket rests, and a position that opens on the pair dated at or before the bracket (a
        limit order filled from an earlier quote) keeps it as its own. A FLAT_ALL resent with the
        same position uuids cancels it, unless a position is open on the pair by then
        (close_positions reports the pair of a named position that is already closed).
        """
        if not isinstance(closed_trade_pair_ids, (list, tuple)):
            # Cancel nothing rather than guess which pairs closed
            logger.warning(
                f"[ORDER_PROCESSOR] {hotkey} FLAT_ALL: close_positions returned "
                f"{type(closed_trade_pair_ids).__name__}, not the list of closed trade pairs (a "
                f"MarketOrderServer still on the previous code during a restart?). No bracket order "
                f"is cancelled by this request; the limit order daemon cancels those of closed positions."
            )
            return
        for i, trade_pair_id in enumerate(closed_trade_pair_ids):
            try:
                trade_pair = TradePair.from_trade_pair_id(trade_pair_id)
                if trade_pair is None:
                    # Never fall through: process_limit_cancel reads no trade pair as every trade pair
                    raise ValueError("unknown trade pair")
                self.process_limit_cancel(hotkey, trade_pair, "ALL", now_ms, ExecutionType.BRACKET)
            except RPCCallTimeoutError as e:
                logger.error(
                    f"[ORDER_PROCESSOR] {hotkey} FLAT_ALL COMMITTED but post-commit bracket cancel "
                    f"timed out for [{trade_pair_id}]: {e}. Not attempting the remaining pairs "
                    f"{list(closed_trade_pair_ids[i + 1:])}; their brackets are left to the limit order daemon."
                )
                break
            except Exception as e:
                logger.error(
                    f"[ORDER_PROCESSOR] {hotkey} FLAT_ALL COMMITTED but post-commit bracket cancel "
                    f"failed for [{trade_pair_id}]: {e}"
                )


    def process_hyperliquid_order(
        self,
        hotkey: str,
        order_uuid: str,
        trade_pair: TradePair,
        order_type: OrderType,
        order_size: OrderSize,
        *,
        fill_price: Optional[float] = None,
        price_sources: Optional[list[PriceSource]] = None,
        is_taker: Optional[bool] = None,
        now_ms: Optional[int] = None,
    ):
        """Direct market execution with HL defaults: no cooldown, HYPERLIQUID source, is_hl=True."""
        _validate_required(trade_pair, TradePair)
        _validate_required(order_type, OrderType)
        _validate_single_size(order_size.quantity, order_size.value, order_size.leverage)
        return self.market_order_client.execute_order(
            hotkey,
            order_uuid,
            trade_pair,
            ExecutionType.MARKET,
            order_type,
            order_size,
            fill_price=fill_price,
            price_sources=price_sources,
            slippage=0.0,
            order_src=OrderSource.HYPERLIQUID,
            is_hl=True,
            is_hl_taker=is_taker,
            now_ms=now_ms,
            enforce_cooldown=False,
        )

    _UNFILLED_SRC_BY_EXEC = {
        ExecutionType.LIMIT: OrderSource.LIMIT_UNFILLED,
        ExecutionType.STOP_LIMIT: OrderSource.STOP_LIMIT_UNFILLED,
        ExecutionType.BRACKET: OrderSource.BRACKET_UNFILLED,
    }

    def process_unfilled_order(
        self,
        hotkey: str,
        signal: Signal,
        order_uuid: str,
        now_ms: int,
        execution_type: ExecutionType,
        is_edit: bool = False,
        received_ms: Optional[int] = None,
        speed_bumped: bool = False,
        relay_hotkey: Optional[str] = None,
    ) -> Order:
        if execution_type == ExecutionType.BRACKET:
            # Default bracket_pct=1.0 when no explicit size is provided.
            if (signal.leverage is None and signal.value is None
                    and signal.quantity is None and signal.bracket_pct is None):
                signal = signal.model_copy(update={"bracket_pct": 1.0})
            order_type = OrderType.FLAT
        else:
            _validate_single_size(signal.quantity, signal.value, signal.leverage)
            order_type = _validate_required(signal.order_type, OrderType)

        trade_pair = _validate_required(signal.trade_pair, TradePair)
        order_src = _validate_required(self._UNFILLED_SRC_BY_EXEC.get(execution_type), OrderSource)
        order = Order(
            trade_pair=trade_pair,
            order_uuid=order_uuid,
            processed_ms=now_ms,
            received_ms=received_ms,
            price=0.0,
            order_type=order_type,
            leverage=signal.leverage,
            value=signal.value,
            quantity=signal.quantity,
            execution_type=execution_type,
            limit_price=signal.limit_price,
            stop_price=signal.stop_price,
            stop_condition=signal.stop_condition,
            stop_loss=signal.stop_loss,
            take_profit=signal.take_profit,
            trailing_stop=signal.trailing_stop,
            bracket_orders=signal.bracket_orders,
            bracket_pct=signal.bracket_pct,
            src=order_src,
            relay_hotkey=relay_hotkey,
        )
        if execution_type == ExecutionType.BRACKET:
            # BRACKET orders never carry a limit_price.
            order.limit_price = None

        self.limit_order_client.process_limit_order(hotkey, order, is_edit=is_edit,
                                                    max_price_age_ms=_max_price_age_ms(speed_bumped))
        logger.info(
            f"[ORDER_PROCESSOR] Processed {execution_type.name} order{'(EDIT)' if is_edit else ''}: "
            f"{order.order_uuid} for {hotkey}"
        )
        return order

    def process_limit_cancel(
        self,
        hotkey: str,
        trade_pair: Optional[TradePair],
        order_uuid: str,
        now_ms: int,
        execution_type: Optional[ExecutionType] = None,
    ) -> dict:
        result = self.limit_order_client.cancel_limit_order(
            hotkey,
            trade_pair.trade_pair_id if trade_pair else None,
            order_uuid,
            now_ms,
            execution_type,
        )
        logger.debug(f"Cancelled LIMIT order(s) for {hotkey}: {order_uuid or 'all'}")
        return result

    def process_limit_edit(
        self,
        hotkey: str,
        signal: Signal,
        order_uuid: str,
        now_ms: int,
        received_ms: Optional[int] = None,
        speed_bumped: bool = False,
        relay_hotkey: Optional[str] = None,
    ) -> Optional[Order]:
        """The edited order is recorded as relayed by whoever relayed the edit, the trader's latest instruction."""
        existing_order_dict = self.limit_order_client.get_limit_order_by_uuid(hotkey, order_uuid)

        # If the envelope uuid is also listed in bracket_orders, defer to the
        # bulk path so a single request can't double-process the same order.
        if existing_order_dict:
            bracket_orders_list = signal.bracket_orders or []
            if any(b.get("order_uuid") == order_uuid for b in bracket_orders_list):
                existing_order_dict = None

        if existing_order_dict:
            existing_order = Order.from_dict(existing_order_dict)

            if existing_order.src not in [OrderSource.LIMIT_UNFILLED, OrderSource.BRACKET_UNFILLED, OrderSource.STOP_LIMIT_UNFILLED]:
                raise SignalException(f"Cannot edit order {order_uuid}: order is not unfilled (status: {existing_order.src})")
            if signal.trade_pair is None:
                raise SignalException("Invalid trade pair in signal for LIMIT_EDIT")
            if signal.trade_pair != existing_order.trade_pair:
                raise SignalException(f"Cannot edit order {order_uuid}: trade pair mismatch")

            # Execution type cannot be mutated via edit; preserve the existing one.
            edit_signal = signal.model_copy(update={"execution_type": existing_order.execution_type})
            return self.process_unfilled_order(
                hotkey, edit_signal, order_uuid, now_ms, existing_order.execution_type, is_edit=True,
                received_ms=received_ms, speed_bumped=speed_bumped, relay_hotkey=relay_hotkey,
            )

        if signal.bracket_orders:
            return self._apply_bulk_bracket_update(hotkey, signal, now_ms, received_ms=received_ms,
                                                   speed_bumped=speed_bumped, relay_hotkey=relay_hotkey)

        raise SignalException(f"Cannot edit order {order_uuid}: order not found")

    def _apply_bulk_bracket_update(
        self, hotkey: str, signal: Signal, now_ms: int, received_ms: Optional[int] = None,
        speed_bumped: bool = False, relay_hotkey: Optional[str] = None,
    ) -> Optional[Order]:
        trade_pair = _validate_required(signal.trade_pair, TradePair)
        processed_orders: list[Order] = []
        cancelled_count = 0

        if not signal.bracket_orders:
            raise SignalException("No bracket edits to process")

        for bracket in signal.bracket_orders:
            bracket_uuid = bracket.get("order_uuid")
            if not bracket_uuid:
                bracket_uuid = str(uuid.uuid4())
                # raise SignalException("bulk bracket order updates must require bracket uuid") TODO enforce

            existing_bracket = self.limit_order_client.get_limit_order_by_uuid(hotkey, bracket_uuid)

            if existing_bracket and self._is_bracket_cancel_intent(bracket):
                self.process_limit_cancel(hotkey, None, bracket_uuid, now_ms)
                cancelled_count += 1
                continue

            bracket_signal = self._build_bracket_signal(trade_pair, bracket)
            order = self.process_unfilled_order(
                hotkey, bracket_signal, bracket_uuid, now_ms,
                ExecutionType.BRACKET, is_edit=bool(existing_bracket), received_ms=received_ms,
                speed_bumped=speed_bumped, relay_hotkey=relay_hotkey,
            )
            processed_orders.append(order)

        logger.info(f"[ORDER_PROCESSOR] Processed bulk bracket update for {hotkey}: {len(processed_orders)} orders")
        return None

    @staticmethod
    def _is_bracket_cancel_intent(bracket: dict) -> bool:
        # An existing bracket with no SL/TP/trailing in the update payload
        # is interpreted as a cancel request.
        return (
            bracket.get("stop_loss") is None
            and bracket.get("take_profit") is None
            and bracket.get("trailing_percent") is None
            and bracket.get("trailing_value") is None
        )

    @staticmethod
    def _build_bracket_signal(trade_pair: TradePair, bracket: dict) -> Signal:
        trailing_stop = None
        if bracket.get("trailing_percent") is not None:
            trailing_stop = {"trailing_percent": bracket["trailing_percent"]}
        elif bracket.get("trailing_value") is not None:
            trailing_stop = {"trailing_value": bracket["trailing_value"]}

        return Signal(
            execution_type=ExecutionType.BRACKET,
            trade_pair=trade_pair,
            stop_loss=bracket.get("stop_loss"),
            take_profit=bracket.get("take_profit"),
            trailing_stop=trailing_stop,
            leverage=bracket.get("leverage"),
            value=bracket.get("value"),
            quantity=bracket.get("quantity"),
            bracket_pct=bracket.get("bracket_pct"),
        )

