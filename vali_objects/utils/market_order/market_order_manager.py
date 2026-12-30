"""

Modularize the logic that was originally in validator.py. No IPC communication here.
"""
from vali_objects.enums.miner_asset_class_enum import MinerAssetClass
from vali_objects.miner_account.markout import MARKOUT_SOURCES
from vali_objects.miner_account.miner_account_manager import MinerAccount
from vali_objects.trade_pair import TradePairSource
from vali_objects.vali_dataclasses.price_source import PriceSource
from vanta_api.websocket_notifier import WebSocketNotifierClient
from time_util.time_util import TimeUtil, EQUITY_LIMIT_ONLY_SESSIONS
from vali_objects.enums.execution_type_enum import ExecutionType
from vali_objects.enums.order_type_enum import OrderType
from vali_objects.exceptions.signal_exception import SignalException
from vali_objects.enums.miner_bucket_enum import MinerBucket

from vali_objects.vali_dataclasses.position import Position
from vali_objects.vali_config import ValiConfig, RPCConnectionMode
from vali_objects.trade_pair import TradePair
from vali_objects.utils.leverage_utils import get_max_order_size
from vali_objects.vali_dataclasses.order import Order
from vali_objects.enums.order_source_enum import OrderSource
from vali_objects.utils.limit_order.order_utils import OrderSize, convert_order_sizes, validate_sltp_against_price
from vali_objects.miner_account.miner_account_client import MinerAccountClient
from vali_objects.price_fetcher.live_price_client import LivePriceFetcherClient
from vali_objects.position_management.position_manager_client import PositionManagerClient
from vali_objects.utils.entity_collateral.entity_collateral_client import EntityCollateralClient
from entity_management.entity_utils import is_synthetic_hotkey, parse_synthetic_hotkey
from shared_objects.locks.position_lock_client import PositionLockClient
from shared_objects.log import logger


class OrderExecution:
    """Result of execute_order: the filled order, its position, and what capped its size.

    Iterates as (order, position) so existing two-value unpacking keeps working; `binding_cap`
    is set only when a cap actually shrank the order, and is how a client learns an order was
    sized down rather than filled as requested.
    """

    __slots__ = ("order", "position", "binding_cap")

    def __init__(self, order, position, binding_cap=None):
        self.order = order
        self.position = position
        self.binding_cap = binding_cap

    def __iter__(self):
        return iter((self.order, self.position))


class MarketOrderManager():

    # The most position uuids a FLAT_ALL may name without their position being open and still have
    # looked up (_pairs_of_closed_named_positions). Each one is an RPC to the position server, and
    # how many a request names is its sender's choice; an account holds far fewer positions.
    MAX_CLOSED_POSITION_LOOKUPS = 100

    def __init__(self, serve:bool, running_unit_tests=False, connection_mode=RPCConnectionMode.RPC):
        self.serve = serve
        self.running_unit_tests = running_unit_tests

        ws_connection_mode = RPCConnectionMode.LOCAL if running_unit_tests else connection_mode

        self.websocket_notifier = WebSocketNotifierClient(connection_mode=ws_connection_mode, connect_immediately=False)

        self._miner_account_client = MinerAccountClient(connection_mode=connection_mode, running_unit_tests=running_unit_tests)
        self._live_price_client = LivePriceFetcherClient(connection_mode=connection_mode, running_unit_tests=running_unit_tests)
        self._position_client = PositionManagerClient(connection_mode=connection_mode, running_unit_tests=running_unit_tests)
        self._entity_collateral_client = EntityCollateralClient(connection_mode=connection_mode, running_unit_tests=running_unit_tests, connect_immediately=False)
        self._position_lock_client = PositionLockClient(running_unit_tests=running_unit_tests)

        self.last_order_time_cache = {}

    def execute_order(
        self,
        hotkey: str,
        order_uuid: str,
        trade_pair: TradePair,
        execution_type: ExecutionType,
        order_type: OrderType,
        order_size: OrderSize,
        *,
        fill_price: float | None = None,
        trigger_price: float | None = None,  # limit/take-profit/stop-loss price; caps slippage so the fill is never worse
        price_sources: list[PriceSource] | None = None,
        slippage: float | None = None,
        order_src: OrderSource = OrderSource.ORGANIC,
        is_hl: bool = False,
        is_hl_taker: bool | None = None,
        now_ms: int | None = None,
        enforce_cooldown: bool = True,
        received_ms: int | None = None,  # when the validator received the request behind this order; None if no request did
        # When the order is priced here (no price_sources given): how old the newest websocket price may be; older
        # goes to REST and is refused if REST has nothing. None = WEBSOCKET_PRICE_MAX_AGE_MS.
        max_price_age_ms: int | None = None,
        # The stop losses and take profits the request attached: the whole order is refused if they are invalid at the
        # fill price, instead of filling and leaving the position without them
        bracket_orders: list[dict] | None = None,
        # Whether the fill counts in the markout score: not for a stop-limit's limit order that fills as the stop
        # triggers, a fill the market triggered
        score_markout: bool = True,
        relay_hotkey: str | None = None,
    ) -> tuple[Order, Position] | None:
        _start = TimeUtil.now_in_millis()
        now_ms = now_ms or _start

        if not self._live_price_client.is_market_open(trade_pair):
            # Equities pre-market/after-hours/night session: only limit orders fill (from Nasdaq Basic trades). The
            # session is taken at the fill time so a trade just before the session ends still fills rather than
            # failing, which would cancel the limit order.
            if self._live_price_client.get_equity_session(trade_pair, now_ms) not in EQUITY_LIMIT_ONLY_SESSIONS:
                raise SignalException(f"The market for {trade_pair.trade_pair_id} is currently closed.")
            if execution_type != ExecutionType.LIMIT:
                raise SignalException(f"Only limit orders are accepted for {trade_pair.trade_pair_id} during "
                                      f"pre-market, after-hours and the night session.")

        logger.info(
            f"[ORDER_EXECUTION] {hotkey} {order_uuid} {trade_pair.trade_pair_id} "
            f"{order_type} {execution_type} size={order_size} src={order_src}"
        )

        with self._position_lock_client.get_lock(hotkey, trade_pair.trade_pair_id):

            miner_account = self._miner_account_client.get_or_create(hotkey)
            position = self._position_client.get_open_position_for_trade_pair(hotkey, trade_pair.trade_pair_id)
            position_type = position.position_type if position else order_type

            # Idempotent replay guard: if this order_uuid is already committed to durable position
            # state, return the committed result instead of applying again. This is what makes the
            # RPC layer's at-least-once retry (and a placer resend after a lost ack) safe — the
            # retry can land on a freshly restarted server whose in-memory caches (cooldown, dedup)
            # are empty, so only the on-disk position can witness the first apply. Runs under the
            # position lock, so it is serialized with all writers of this (hotkey, pair).
            replayed = self._find_committed_order(hotkey, trade_pair.trade_pair_id, order_uuid, position)
            if replayed is not None:
                logger.warning(
                    f"[ORDER_EXECUTION] {hotkey} {order_uuid} replay of an already-committed order "
                    f"— returning the committed result (idempotent no-op)"
                )
                return replayed

            # Cooldown is enforced under the lock (as its docstring requires) and AFTER the replay
            # guard, so a legitimate replay is answered idempotently rather than bounced as
            # "placed too soon" against its own first apply.
            if enforce_cooldown:
                err = self.enforce_order_cooldown(trade_pair.trade_pair_id, now_ms, hotkey)
                if err:
                    raise SignalException(err)

            if not price_sources:
                price_sources = self._live_price_client.get_sorted_price_sources_for_trade_pair(
                    trade_pair, now_ms, max_price_age_ms=max_price_age_ms)
                if not price_sources:
                    raise SignalException(f"Order Rejected: no live prices being found for {trade_pair.trade_pair_id}. Please try again.")

            if fill_price is None:
                fill_price = price_sources[0].parse_appropriate_price(now_ms, trade_pair.is_forex, order_type, position_type)


            usd_base_rate = self._live_price_client.get_usd_base_conversion(trade_pair, now_ms, fill_price, order_type, position_type)
            quote_usd_rate = self._live_price_client.get_quote_usd_conversion(trade_pair, now_ms, fill_price, order_type, position_type)

            logger.info(
                f"[ORDER_EXECUTION] {hotkey} {order_uuid} pricing: fill={fill_price} usd_base={usd_base_rate:.6g} "
                f"quote_usd={quote_usd_rate:.6g} source={price_sources[0].source} "
                f"bid/ask={price_sources[0].bid}/{price_sources[0].ask}"
            )

            if position is not None and len(position.orders) >= ValiConfig.MAX_ORDERS_PER_POSITION and order_type != OrderType.FLAT:
                raise SignalException(
                    f"Order Rejected {hotkey} hit {ValiConfig.MAX_ORDERS_PER_POSITION} order limit. "
                    f"Rejecting {trade_pair.trade_pair_id} with {len(position.orders)} orders."
                    f"Only FLAT orders will be accepted for this position."
                )

            if not position:
                if order_type == OrderType.FLAT:
                    return None
                position = Position(
                    miner_hotkey=hotkey,
                    position_uuid=order_uuid,
                    open_ms=now_ms,
                    trade_pair=trade_pair,
                    position_type=order_type,
                    account_size=miner_account.account_size,
                    is_hl=is_hl,
                    is_pro=bool(miner_account.miner_bucket and miner_account.miner_bucket.is_pro),
                )

            order, binding_cap = self._apply_order(
                position, miner_account,
                execution_type, order_type, order_size,
                order_uuid, now_ms, price_sources, order_src,
                fill_price, usd_base_rate, quote_usd_rate,
                slippage, is_hl_taker, trigger_price, received_ms=received_ms, bracket_orders=bracket_orders,
                relay_hotkey=relay_hotkey,
            )
            logger.info(f"[ORDER_EXECUTION] {hotkey} {order_uuid} completed in {TimeUtil.now_in_millis() - _start}ms")

        # Once the fill is saved and the position lock released
        if score_markout:
            self._record_markout_fill(hotkey, trade_pair, order)
        return OrderExecution(order, position, binding_cap)

    def _record_markout_fill(self, hotkey: str, trade_pair: TradePair, order: Order) -> None:
        """Hand a fill a trader's request made to the markout score, priced on the mid of the quote it filled on. The
        mothership scores it and the other validators drop it; a failure here never fails the order."""
        if order.src not in MARKOUT_SOURCES:
            return
        try:
            ref_mid = (order.bid + order.ask) / 2 if order.bid > 0 and order.ask > 0 else order.price
            self._miner_account_client.record_markout_fill(
                hotkey, trade_pair, TimeUtil.now_in_millis(), 1 if order.quantity > 0 else -1, ref_mid,
                abs(order.value))
        except Exception as e:
            logger.error(f"[MARKOUT] Could not hand fill {order.order_uuid} of {hotkey} to the markout score: {e}")

    def _find_committed_order(
        self,
        hotkey: str,
        trade_pair_id: str,
        order_uuid: str,
        open_position: Position | None,
    ) -> tuple[Order, Position] | None:
        """
        Return the committed (order, position) for order_uuid if a prior apply already persisted
        it, else None. Caller must hold the position lock. The open position (already fetched by
        the caller) answers the common case without extra I/O; the closed-position scan only runs
        when the uuid might have closed its position (e.g. the first apply flattened it).
        """
        if not order_uuid:
            return None
        if open_position is not None:
            for o in open_position.orders:
                if o.order_uuid == order_uuid:
                    return o, open_position
        # Not in the open position: the first apply may have closed the position (FLAT or an
        # effective close), leaving the uuid only in a closed position for this trade pair.
        try:
            all_positions = self._position_client.get_positions_for_one_hotkey(hotkey) or []
        except Exception as e:
            # Best-effort widening of the guard: if the lookup fails, fall through to the normal
            # apply path (the open-position check above already covered the likeliest replay).
            logger.warning(f"[ORDER_EXECUTION] {hotkey} {order_uuid} replay-guard closed-position lookup failed: {e}")
            return None
        for p in all_positions:
            if p.trade_pair.trade_pair_id != trade_pair_id:
                continue
            for o in p.orders:
                if o.order_uuid == order_uuid:
                    return o, p
        return None

    def _apply_order(
        self,
        position: Position,
        miner_account: MinerAccount,
        execution_type: ExecutionType,
        order_type: OrderType,
        order_size: OrderSize,
        order_uuid: str,
        now_ms: int,
        price_sources: list[PriceSource],
        order_src: OrderSource,
        fill_price: float,
        usd_base_rate: float,
        quote_usd_rate: float,
        slippage: float | None = None,
        is_hl_taker: bool | None = None,
        trigger_price: float | None = None,
        received_ms: int | None = None,
        bracket_orders: list[dict] | None = None,
        relay_hotkey: str | None = None,
    ) -> Order:
        """Build and execute an order. Caller must hold the position lock."""
        trade_pair = position.trade_pair
        hotkey = position.miner_hotkey
        balance = miner_account.balance
        best_price_source = price_sources[0]

        quantity, leverage, value, bracket_pct = order_size
        if bracket_pct:
            quantity = -position.net_quantity * bracket_pct
        if order_type == OrderType.FLAT or quantity == -position.net_quantity:
            order_type = OrderType.FLAT
            sizing = OrderSize(quantity=-position.net_quantity)
        else:
            sizing = OrderSize(quantity=quantity, leverage=leverage, value=value)

        use_nano_increment = miner_account.account_size <= ValiConfig.FOREX_SMALL_ACCOUNT_THRESHOLD
        quantity, leverage, value = convert_order_sizes(
            sizing, usd_base_rate, trade_pair, balance,
            round_qty=(order_type != OrderType.FLAT),
            use_nano_increment=use_nano_increment,
        )

        logger.info(
            f"[ORDER_EXECUTION] {hotkey} {order_uuid} sizing: qty={quantity:.6g} val=${value:.4f} (from {order_size})"
        )

        prev_unrealized_pnl = position.unrealized_pnl
        position.set_returns(fill_price, quote_usd_conversion=quote_usd_rate)
        if self._is_effective_close(position, order_type, quantity, value):
            order_type = OrderType.FLAT
            quantity, leverage, value = -position.net_quantity, -position.net_leverage, -position.net_value

        if bracket_orders and order_type != OrderType.FLAT:
            # The checks LimitOrderManager.create_sltp_order makes once the order has filled and left the position
            # open, against the order's side and the position's, made before anything is filled
            for side in dict.fromkeys((order_type, position.position_type)):
                for i, bracket in enumerate(bracket_orders):
                    validate_sltp_against_price(
                        side,
                        float(bracket['stop_loss']) if bracket.get('stop_loss') is not None else None,
                        float(bracket['take_profit']) if bracket.get('take_profit') is not None else None,
                        fill_price, f"{order_uuid}-bracket-{i}",
                    )

        is_buy = order_type == position.position_type
        # add_order can flip this to FLAT, and correlated exposure has to be released from the
        # side the position was actually on.
        prev_position_type = position.position_type

        if is_buy and miner_account.miner_bucket == MinerBucket.PRO_CHALLENGE_TRANSITION:
            raise SignalException(
                "Your account is transitioning to a Pro Account. You cannot open new positions or increase "
                "existing ones - close your open positions to begin trading your Pro Account."
            )

        binding_cap = None
        if is_buy:
            max_order_value, binding_cap = get_max_order_size(miner_account, position)
            logger.info(f"[ORDER_EXECUTION] {hotkey} {order_uuid} max_order_value=${max_order_value:.4f}")

            if max_order_value <= 0:
                msg = f"No buying power remaining for {trade_pair.trade_pair_id} (capped by {binding_cap})"
                logger.error(f"[ORDER_EXECUTION] {hotkey} {order_uuid} {msg}")
                raise SignalException(msg)

            if abs(value) > max_order_value:
                sign = 1 if value >= 0 else -1
                clamped_value = sign * max_order_value
                logger.info(
                    f"[ORDER_EXECUTION] {hotkey} {order_uuid} order value clamped from ${value:.4f} to ${clamped_value:.4f} by {binding_cap}"
                )
                quantity, leverage, value = convert_order_sizes(
                    OrderSize(value=clamped_value), usd_base_rate, trade_pair, balance,
                    round_qty=True,
                    use_floor=True,
                    use_nano_increment=use_nano_increment,
                )
            else:
                # Nothing was cut, so there is no cap worth reporting.
                binding_cap = None

        if abs(value) < 1e-9 or abs(quantity) < 1e-9:
            raise SignalException("Error processing order: 0 order size after clamping")

        order = Order(
            trade_pair=trade_pair,
            order_type=order_type,
            quantity=quantity,
            value=value,
            leverage=leverage,
            price=fill_price,
            processed_ms=now_ms,
            received_ms=received_ms,
            order_uuid=order_uuid,
            price_sources=price_sources,
            bid=best_price_source.bid or 0,
            ask=best_price_source.ask or 0,
            src=order_src,
            execution_type=execution_type,
            usd_base_rate=usd_base_rate,
            quote_usd_rate=quote_usd_rate,
            is_hl_taker=is_hl_taker,
            relay_hotkey=relay_hotkey,
        )

        if slippage is None:
            slippage = self._live_price_client.calculate_slippage(order.bid, order.ask, order)

        if trigger_price is not None:
            is_buy_side = quantity > 0
            effective_price = fill_price * (1 + slippage if is_buy_side else 1 - slippage)
            final_price = min(effective_price, trigger_price) if is_buy_side else max(effective_price, trigger_price)
            if final_price != effective_price:
                order.price = final_price
                slippage = 0

        order.slippage = slippage

        logger.info(f"[ORDER_EXECUTION] {hotkey} {order_uuid} slippage={order.slippage:.6g}")

        if not order.value or not order.quantity:
            raise SignalException(f"Order value and quantity must be set before applying order. value={order.value}, quantity={order.quantity}")

        if is_buy and trade_pair.is_equities and trade_pair.src == TradePairSource.VANTA and miner_account.asset_class == MinerAssetClass.EQUITIES:
            cash_available = balance - (miner_account.capital_used - miner_account.total_borrowed_amount)
            if abs(order.value) > cash_available:
                order.margin_loan = abs(order.value) * 0.5

        if is_buy:
            self._check_entity_collateral(hotkey, miner_account, order_uuid, order.value)

        realized_pnl, transaction_fee, loan_repaid = position.add_order(order)

        if is_buy:
            self._miner_account_client.process_order_buy(
                hotkey, abs(order.value), order.margin_loan, transaction_fee, trade_pair.trade_pair_category,
                trade_pair=trade_pair, position_type=prev_position_type,
            )
        else:
            entry_value = abs(order.quantity) * trade_pair.lot_size * position.average_entry_price * order.quote_usd_rate
            unrealized_pnl_released = prev_unrealized_pnl - position.unrealized_pnl
            self._miner_account_client.process_order_sell(
                hotkey, entry_value, realized_pnl, loan_repaid, transaction_fee, trade_pair.trade_pair_category,
                unrealized_pnl_released=unrealized_pnl_released,
                trade_pair=trade_pair, position_type=prev_position_type,
            )

        self._position_client.save_miner_position(position)

        # Resync unrealized PnL from the open positions; best effort, the next MDD pass sets it anyway
        try:
            self._miner_account_client.update_unrealized_pnl(
                {hotkey: self._position_client.get_unrealized_pnl(hotkey)})
        except Exception as e:
            logger.error(f"[ORDER_EXECUTION] {hotkey} {order_uuid} could not resync unrealized PnL: {e}")

        self.last_order_time_cache[(hotkey, trade_pair.trade_pair_id)] = now_ms

        if self.serve:
            self.websocket_notifier.broadcast_position_update(position)

        return order, binding_cap

    def _check_entity_collateral(self, hotkey: str, miner_account: MinerAccount, order_uuid: str, value: float) -> None:
        """Refuse an order that opens or adds to a funded subaccount's position beyond its entity's collateral."""
        bucket = miner_account.miner_bucket
        if not is_synthetic_hotkey(hotkey) or bucket is None or not bucket.is_subaccount_earning:
            return
        entity_hotkey, _ = parse_synthetic_hotkey(hotkey)
        if not entity_hotkey:
            return
        try:
            allowed, reason = self._entity_collateral_client.can_open_position(entity_hotkey, hotkey, abs(value))
        except Exception as e:
            logger.error(f"[ORDER_EXECUTION] {hotkey} {order_uuid} entity collateral check unavailable: {e}")
            raise SignalException("Order rejected: the entity's collateral could not be checked. Please try again.")
        if not allowed:
            logger.error(f"[ORDER_EXECUTION] {hotkey} {order_uuid} entity collateral check failed: {reason}")
            raise SignalException(
                "Order rejected: the entity's collateral does not cover the margin this order needs. "
                "Closing or reducing positions is still allowed."
            )

    def close_positions(self, hotkey: str, position_uuids: list[str] | None = None, close_all: bool = False,
                        now_ms: int | None = None, received_ms: int | None = None,
                        max_price_age_ms: int | None = None, relay_hotkey: str | None = None) -> list[str]:
        """Close every open position of the hotkey (close_all) or the ones named in position_uuids, each priced as
        execute_order prices it with max_price_age_ms.

        Returns the trade_pair_ids whose bracket orders the caller should cancel, as plain strings
        so the list crosses RPC as it is: the pair of each position this call closed and, for a
        request that names position uuids, the pair of each named position that was already closed
        and whose pair has no open position (_pairs_of_closed_named_positions; this is how a resent
        FLAT_ALL cancels the brackets its first attempt left behind). A position whose close raised,
        or that was no longer open when its turn came, is left out, and so is every pair with an
        open position: a pair listed by mistake would lose the stop loss of a position that is
        still open.

        A resent close_all names no position, so it reports only what it closes itself; brackets a
        first attempt left behind stay with the limit order daemon.

        relay_hotkey: the permissionless entity miner that relayed the FLAT_ALL, recorded on each close.
        """
        logger.info(f"Processing close_positions for miner [{hotkey}] (close_all={close_all})")

        open_positions = self._position_client.get_positions_for_hotkeys([hotkey], only_open_positions=True).get(hotkey) or []
        named_uuids = [] if close_all else [u for u in dict.fromkeys(position_uuids or []) if u]

        if close_all:
            positions_to_close = open_positions
        else:
            target_uuids = set(named_uuids)
            positions_to_close = [p for p in open_positions if p.position_uuid in target_uuids]

        if not open_positions:
            logger.warning(f"No open positions found for miner [{hotkey}]")
        elif not positions_to_close:
            logger.info(f"No matching positions found for UUIDs {position_uuids} for miner [{hotkey}]")

        total_positions = len(positions_to_close)
        closed_trade_pair_ids: list[str] = []

        if positions_to_close:
            logger.info(f"Found {total_positions} positions to close for miner [{hotkey}]")

        for i, position in enumerate(positions_to_close):
            position_close_uuid = f"{position.position_uuid}-flat-all"
            trade_pair_id = position.trade_pair.trade_pair_id
            try:
                result = self.execute_order(
                    hotkey=hotkey,
                    order_uuid=position_close_uuid,
                    trade_pair=position.trade_pair,
                    execution_type=ExecutionType.MARKET,
                    order_type=OrderType.FLAT,
                    order_size=OrderSize(),
                    now_ms=now_ms,
                    enforce_cooldown=False,
                    received_ms=received_ms,
                    max_price_age_ms=max_price_age_ms,
                    relay_hotkey=relay_hotkey,
                )
                # None: the position was already gone (a stop or another order closed it since the
                # listing above), and its brackets belong to whatever closed it. Otherwise the
                # returned position says whether the pair is flat now.
                _, closed_position = result if result is not None else (None, None)
                if closed_position is None or not closed_position.is_closed_position:
                    logger.warning(
                        f"[FLAT_ALL] Position {i+1}/{total_positions} [{trade_pair_id}] for miner [{hotkey}] "
                        f"was not closed by this request"
                    )
                elif trade_pair_id not in closed_trade_pair_ids:
                    closed_trade_pair_ids.append(trade_pair_id)

            except Exception as e:
                logger.error(
                    f"[FLAT_ALL] Failed to close position {i+1}/{total_positions} "
                    f"[{trade_pair_id}] for miner [{hotkey}]: {str(e)}"
                )
                continue

        if positions_to_close:
            logger.info(
                f"[FLAT_ALL] Completed for miner [{hotkey}]: "
                f"{len(closed_trade_pair_ids)}/{total_positions} positions closed"
            )

        # Last, so that the pairs are checked for an open position as late as possible
        for trade_pair_id in self._pairs_of_closed_named_positions(hotkey, named_uuids, open_positions):
            if trade_pair_id not in closed_trade_pair_ids:
                closed_trade_pair_ids.append(trade_pair_id)
        return closed_trade_pair_ids

    def _pairs_of_closed_named_positions(self, hotkey: str, named_uuids: list[str], open_positions: list[Position]) -> list[str]:
        """
        The trade pairs of the positions a FLAT_ALL named by uuid that are already closed, where
        the pair has no open position. open_positions is the listing the request started from.

        This is what a resent FLAT_ALL finds when its first attempt closed the positions and never
        got to cancel their bracket orders (the caller timed out or died in between): nothing is
        open under those uuids, so without this the resend would report nothing and the brackets
        would rest until the limit order daemon reaches them, which can be long (closed market, no
        recent price) and is where a new position on the pair can inherit them.

        A pair is left out when it had an open position at the listing or has one now: its brackets
        belong to that position, whatever was closed on the pair before. A uuid is looked up in the
        hotkey's own positions only, so one that belongs to another hotkey, or to none, counts for
        nothing. Best effort: a failed lookup ends it, the closes above stand.
        """
        open_uuids = {p.position_uuid for p in open_positions}
        open_trade_pair_ids = {p.trade_pair.trade_pair_id for p in open_positions}
        not_open_uuids = [u for u in named_uuids if u not in open_uuids]
        if len(not_open_uuids) > self.MAX_CLOSED_POSITION_LOOKUPS:
            logger.warning(
                f"[FLAT_ALL] miner [{hotkey}] named {len(not_open_uuids)} positions that are not open; "
                f"looking up the first {self.MAX_CLOSED_POSITION_LOOKUPS} only"
            )
            not_open_uuids = not_open_uuids[:self.MAX_CLOSED_POSITION_LOOKUPS]

        trade_pair_ids: list[str] = []
        try:
            for position_uuid in not_open_uuids:
                # Indexed on the position server: hotkey -> position_uuid -> Position
                position = self._position_client.get_position(hotkey, position_uuid)
                if position is None or not position.is_closed_position:
                    continue
                trade_pair_id = position.trade_pair.trade_pair_id
                if trade_pair_id in open_trade_pair_ids or trade_pair_id in trade_pair_ids:
                    continue
                # The listing is as old as the closes above took; ask again (indexed as well)
                if self._position_client.get_open_position_for_trade_pair(hotkey, trade_pair_id) is not None:
                    continue
                trade_pair_ids.append(trade_pair_id)
        except Exception as e:
            logger.error(f"[FLAT_ALL] Lookup of already closed positions failed for miner [{hotkey}]: {e}")

        if trade_pair_ids:
            logger.info(
                f"[FLAT_ALL] miner [{hotkey}] named positions already closed on {trade_pair_ids}; "
                f"reporting these pairs so that the bracket orders left on them are cancelled"
            )
        return trade_pair_ids

    @staticmethod
    def _is_effective_close(position: Position, order_type: OrderType, order_quantity: float, order_value: float) -> bool:
        if order_type == OrderType.FLAT:
            return True
        if position.position_type is None or position.position_type == order_type:
            return False
        proposed_quantity = position.net_quantity + order_quantity
        position_sign = 1 if position.position_type == OrderType.LONG else -1
        proposed_value = position.net_value + position_sign * position.unrealized_pnl + order_value
        if position.position_type == OrderType.LONG:
            return proposed_quantity <= 1e-6 or proposed_value <= 1.0
        if position.position_type == OrderType.SHORT:
            return proposed_quantity >= -1e-6 or proposed_value >= -1.0
        return False

    def enforce_order_cooldown(self, trade_pair_id, now_ms, miner_hotkey) -> str | None:
        """
        Enforce cooldown between orders for the same trade pair using an efficient cache.
        This method must be called within the position lock to prevent race conditions.
        """
        cache_key = (miner_hotkey, trade_pair_id)
        current_order_time_ms = now_ms

        # Get the last order time from cache
        cached_last_order_time = self.last_order_time_cache.get(cache_key, 0)
        msg = None
        if cached_last_order_time > 0:
            time_since_last_order_ms = current_order_time_ms - cached_last_order_time

            if time_since_last_order_ms < ValiConfig.ORDER_COOLDOWN_MS:
                previous_order_time = TimeUtil.millis_to_formatted_date_str(cached_last_order_time)
                current_time = TimeUtil.millis_to_formatted_date_str(current_order_time_ms)
                time_to_wait_in_s = (ValiConfig.ORDER_COOLDOWN_MS - time_since_last_order_ms) / 1000
                msg = (
                    f"Order for trade pair [{trade_pair_id}] was placed too soon after the previous order. "
                    f"Last order was placed at [{previous_order_time}] and current order was placed at [{current_time}]. "
                    f"Please wait {time_to_wait_in_s:.1f} seconds before placing another order."
                )

        return msg

    def clear_order_cooldown_cache(self):
        """Clear the order cooldown cache. Used for testing."""
        if not self.running_unit_tests:
            raise Exception('clear_order_cooldown_cache can only be called in unit test mode')
        self.last_order_time_cache.clear()
        logger.debug("Cleared market order cooldown cache")

