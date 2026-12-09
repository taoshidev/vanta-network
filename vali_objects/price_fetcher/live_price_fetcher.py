import threading
import time
from dataclasses import replace
from typing import List, Optional, Tuple, Dict

import numpy as np
from data_generator.tiingo_data_service import TiingoDataService
from data_generator.polygon_data_service import PolygonDataService
from data_generator.polygon_nasdaq_basic_data_service import PolygonNasdaqBasicDataService, NASDAQ_BASIC_SOURCE
from vali_objects.vali_dataclasses.price_source import NASDAQ_BASIC_TRADE_SOURCE
from data_generator.databento_data_service import DatabentoDataService
from data_generator.hyperliquid_data_service import HyperliquidDataService
from time_util.time_util import TimeUtil, EQUITY_LIMIT_ONLY_SESSIONS
from vali_objects.utils.vali_utils import ValiUtils
from vali_objects.trade_pair import NATIVE_CRYPTO_TO_HL_TRADE_PAIR, TradePair, TradePairSource
from vali_objects.vali_config import ValiConfig
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError

from vali_objects.vali_dataclasses.price_source import PriceSource
from shared_objects.log import logger


class LivePriceFetcher:
    def __init__(self, secrets, disable_ws=False, is_backtesting=False, running_unit_tests=False):
        self.is_backtesting = is_backtesting
        self.running_unit_tests = running_unit_tests
        self.last_health_check_ms = 0
        if "tiingo_apikey" in secrets:
            self.tiingo_data_service = TiingoDataService(api_key=secrets["tiingo_apikey"], disable_ws=disable_ws,
                                                         running_unit_tests=running_unit_tests)
        else:
            raise Exception("Tiingo API key not found in secrets.json")
        if "polygon_apikey" in secrets:
            self.polygon_data_service = PolygonDataService(api_key=secrets["polygon_apikey"], disable_ws=disable_ws,
                                                           is_backtesting=is_backtesting, running_unit_tests=running_unit_tests)
        else:
            raise Exception("Polygon API key not found in secrets.json")

        # Nasdaq Basic quotes for equities. Enabled only if the key's subscribe replies succeed;
        # otherwise equities keep pricing from Business FMV.
        self.polygon_nasdaq_basic_data_service = PolygonNasdaqBasicDataService(
            api_key=secrets["polygon_apikey"],
            disable_ws=disable_ws,
            running_unit_tests=running_unit_tests
        )

        # Optional Databento service for equities
        self.databento_data_service = None
        if "databento_apikey" in secrets:
            self.databento_data_service = DatabentoDataService(
                api_key=secrets["databento_apikey"],
                disable_ws=True,
                running_unit_tests=running_unit_tests
            )

        # Hyperliquid service for crypto (no API key needed)
        self.hyperliquid_data_service = HyperliquidDataService(
            disable_ws=disable_ws,
            running_unit_tests=running_unit_tests
        )

        from vali_objects.utils.price_slippage_model import PriceSlippageModel
        self._price_slippage_model = PriceSlippageModel(
            live_price_fetcher=self,
            running_unit_tests=running_unit_tests,
            is_backtesting=is_backtesting,
        )
        if not running_unit_tests and not is_backtesting:
            _refresher = PriceSlippageModel.FeatureRefresher(
                price_slippage_model=self._price_slippage_model,
            )
            threading.Thread(
                target=_refresher.run_update_loop,
                daemon=True,
                name="SlippageRefresher",
            ).start()
            logger.info("Slippage feature refresher thread started")


    def stop_all_threads(self):
        self.tiingo_data_service.stop_threads()
        self.polygon_data_service.stop_threads()
        self.polygon_nasdaq_basic_data_service.stop_threads()
        if self.databento_data_service:
            self.databento_data_service.stop_threads()
        self.hyperliquid_data_service.stop_threads()

    def calculate_slippage(self, bid: float, ask: float, order) -> float:
        """Route slippage calculation: HL source pairs use live L2 orderbook; all others use PriceSlippageModel."""
        from vali_objects.utils.price_slippage_model import PriceSlippageModel
        if abs(order.value) <= 1000:
            return 0.0
        if order.trade_pair.src == TradePairSource.HYPERLIQUID:
            is_buy = order.leverage > 0
            return self.hyperliquid_data_service.simulate_slippage(
                order.trade_pair, abs(order.value), is_buy, order_uuid=order.order_uuid
            ) or 0.0
        return PriceSlippageModel.calculate_slippage(bid, ask, order)

    def refresh_features_daily(self, time_ms: int = None, allow_blocking: bool = False) -> bool:
        from vali_objects.utils.price_slippage_model import PriceSlippageModel
        return PriceSlippageModel.refresh_features_daily(time_ms=time_ms, allow_blocking=allow_blocking)

    def simulate_slippage(self, trade_pair: TradePair, size_usd: float, is_buy: bool,
                           order_uuid: str = None) -> Optional[float]:
        """Simulate slippage by walking the Hyperliquid L2 orderbook.

        Returns slippage as a fraction (e.g. 0.001 for 0.1%), or None if unavailable.
        """
        return self.hyperliquid_data_service.simulate_slippage(trade_pair, size_usd, is_buy, order_uuid=order_uuid)

    def simulate_avg_fill_price(self, trade_pair: TradePair, size_usd: float, is_buy: bool) -> Optional[float]:
        """Simulate avg fill price by walking the Hyperliquid L2 orderbook.

        Returns the average fill price, or None if unavailable.
        """
        return self.hyperliquid_data_service.simulate_avg_fill_price(trade_pair, size_usd, is_buy)

    def set_test_price_source(self, trade_pair: TradePair, price_source: PriceSource) -> None:
        """
        Test-only method to inject price sources for specific trade pairs.
        Delegates to PolygonDataService, or to the Nasdaq Basic service (which it also enables) when the
        source is a Nasdaq Basic quote or trade (injected as a round lot).
        """
        if price_source is not None and price_source.source == NASDAQ_BASIC_SOURCE:
            self.polygon_nasdaq_basic_data_service.set_test_quote(trade_pair, price_source)
            return
        if price_source is not None and price_source.source == NASDAQ_BASIC_TRADE_SOURCE:
            self.polygon_nasdaq_basic_data_service.set_test_trade(trade_pair, price_source.open,
                                                                  ValiConfig.NASDAQ_TRADE_MIN_SIZE, price_source.start_ms)
            return
        self.polygon_data_service.set_test_price_source(trade_pair, price_source)

    def clear_test_price_sources(self) -> None:
        """Clear all test price sources, including Nasdaq Basic quotes and entitlement."""
        self.polygon_data_service.clear_test_price_sources()
        self.polygon_nasdaq_basic_data_service.clear_test_quotes()

    def set_test_market_open(self, is_open: bool) -> None:
        """
        Test-only method to override market open status.
        When set, all markets will return this status regardless of actual time.
        """
        self.polygon_data_service.set_test_market_open(is_open)
        self.polygon_nasdaq_basic_data_service.set_test_market_open(is_open)

    def set_test_equity_session(self, session: str) -> None:
        """Test-only override of the equities session. Cleared by clear_test_market_open."""
        self.polygon_data_service.set_test_equity_session(session)
        self.polygon_nasdaq_basic_data_service.set_test_equity_session(session)

    def clear_test_market_open(self) -> None:
        """Clear market open and equities session overrides and use the real calendar."""
        self.polygon_data_service.clear_test_market_open()
        self.polygon_nasdaq_basic_data_service.clear_test_market_open()

    def set_test_candle_data(self, trade_pair: TradePair, start_ms: int, end_ms: int, candles: List[PriceSource]) -> None:
        """
        Test-only method to inject candle data for specific trade pair and time window.
        Delegates to PolygonDataService.
        """
        self.polygon_data_service.set_test_candle_data(trade_pair, start_ms, end_ms, candles)

    def clear_test_candle_data(self) -> None:
        """Clear all test candle data. Delegates to PolygonDataService."""
        self.polygon_data_service.clear_test_candle_data()

    def health_check(self) -> dict:
        """
        Health check method for RPC connection between client and server.
        Returns a simple status indicating the server is alive and responsive.
        """
        current_time_ms = TimeUtil.now_in_millis()
        return {
            "status": "ok",
            "timestamp_ms": current_time_ms,
            "is_backtesting": self.is_backtesting
        }

    def is_market_open(self, trade_pair: TradePair, time_ms=None) -> bool:
        """
        Check if market is open for a trade pair.

        Args:
            trade_pair: The trade pair to check
            time_ms: Optional timestamp in milliseconds (defaults to now)

        Returns:
            bool: True if market is open, False otherwise
        """
        if time_ms is None:
            time_ms = TimeUtil.now_in_millis()
        return self.polygon_data_service.is_market_open(trade_pair, time_ms)

    def get_equity_session(self, trade_pair: TradePair, time_ms=None) -> str | None:
        """'pre', 'regular', 'post', 'night' or 'closed' for Vanta equities, None for anything else."""
        return self.polygon_data_service.get_equity_session(trade_pair, time_ms)

    def get_currency_conversion(self, base: str, quote: str):
        return self.polygon_data_service.get_currency_conversion(base=base, quote=quote)

    def unified_candle_fetcher(self, trade_pair, start_date, order_date, timespan="day"):
        return self.polygon_data_service.unified_candle_fetcher(trade_pair, start_date, order_date, timespan=timespan)

    def sorted_valid_price_sources(self, price_events: List[PriceSource | None], current_time_ms: int, filter_recent_only=True,
                                   max_price_age_ms: int | None = None) -> List[PriceSource] | None:
        """
        Sorts a list of price events by their recency and validity.
        max_price_age_ms: with filter_recent_only, how old the newest event may be; None = WEBSOCKET_PRICE_MAX_AGE_MS.
        """
        valid_events = [event for event in price_events if event]
        if not valid_events:
            return None

        if not current_time_ms:
            current_time_ms = TimeUtil.now_in_millis()

        # Equities: a Nasdaq Basic quote within WEBSOCKET_PRICE_MAX_AGE_MS replaces FMV, otherwise the quote is dropped
        valid_events = PriceSource.apply_nasdaq_fmv_rule(valid_events, current_time_ms)

        best_event = PriceSource.get_winning_event(valid_events, current_time_ms)
        if not best_event:
            return None

        max_age_ms = ValiConfig.WEBSOCKET_PRICE_MAX_AGE_MS if max_price_age_ms is None else max_price_age_ms
        if filter_recent_only and best_event.time_delta_from_now_ms(current_time_ms) > max_age_ms:
            return None

        return PriceSource.non_null_events_sorted(valid_events, current_time_ms)

    def dual_rest_get(self, trade_pairs: List[TradePair], time_ms, live) -> Tuple[Dict[TradePair, PriceSource], Dict[TradePair, PriceSource], Dict[TradePair, PriceSource]]:
        """
        Fetch REST prices from Polygon, Tiingo, and Hyperliquid (crypto only) in parallel,
        using ThreadPoolExecutor to run calls concurrently.
        """
        polygon_results = {}
        tiingo_results = {}
        hyperliquid_results = {}
        mapped_trade_pairs = [NATIVE_CRYPTO_TO_HL_TRADE_PAIR.get(tp, tp) for tp in trade_pairs]
        hl_pairs = [tp for tp in mapped_trade_pairs if tp.src == TradePairSource.HYPERLIQUID]
        with ThreadPoolExecutor(max_workers=3) as executor:
            poly_fut = executor.submit(self.polygon_data_service.get_price_rest, trade_pairs, time_ms, live)
            tiingo_fut = executor.submit(self.tiingo_data_service.get_price_rest, trade_pairs, time_ms, live)
            hl_fut = executor.submit(self.hyperliquid_data_service.get_price_rest, hl_pairs, time_ms, live) if hl_pairs else None

            try:
                polygon_results = poly_fut.result(timeout=10)
                tiingo_results = tiingo_fut.result(timeout=10)
                if hl_fut:
                    hyperliquid_results = hl_fut.result(timeout=10)
            except FuturesTimeoutError:
                poly_fut.cancel()
                tiingo_fut.cancel()
                if hl_fut:
                    hl_fut.cancel()
                logger.warning(f"dual_rest_get REST API requests timed out. trade_pairs: {trade_pairs}.")

        return polygon_results, tiingo_results, hyperliquid_results

    def get_ws_price_sources_in_window(self, trade_pair: TradePair, start_ms: int, end_ms: int) -> List[PriceSource]:
        trade_pair = NATIVE_CRYPTO_TO_HL_TRADE_PAIR.get(trade_pair, trade_pair) # default to trade pair

        hl_sources = self.hyperliquid_data_service.trade_pair_to_recent_events[trade_pair.trade_pair].get_events_in_range(start_ms, end_ms)
        if trade_pair.src == TradePairSource.HYPERLIQUID:
            return hl_sources

        # Equities in pre-market/after-hours/night session: only Nasdaq Basic trades fill (limit orders), and
        # without the Nasdaq Basic expansion nothing does
        if self.get_equity_session(trade_pair, end_ms) in EQUITY_LIMIT_ONLY_SESSIONS:
            if not self.nasdaq_quotes_enabled():
                return []
            return self.polygon_nasdaq_basic_data_service.get_trades_in_range(trade_pair, start_ms, end_ms)

        databento_sources = []
        # NOTE re-enable after resolving databento spread
        # if self.databento_data_service and trade_pair.is_equities:
        #     databento_sources = self.databento_data_service.trade_pair_to_recent_events[trade_pair.trade_pair].get_events_in_range(start_ms, end_ms)

        nasdaq_sources = []
        if self.nasdaq_quotes_enabled() and trade_pair.is_equities:
            nasdaq_sources = self.polygon_nasdaq_basic_data_service.get_events_in_range(trade_pair, start_ms, end_ms)

        poly_sources = self.polygon_data_service.trade_pair_to_recent_events[trade_pair.trade_pair].get_events_in_range(start_ms, end_ms)
        t_sources = self.tiingo_data_service.trade_pair_to_recent_events[trade_pair.trade_pair].get_events_in_range(start_ms, end_ms)
        # Equities: if the window has Nasdaq Basic quotes, triggers use them instead of FMV
        return PriceSource.apply_nasdaq_fmv_rule(poly_sources + t_sources + hl_sources + databento_sources + nasdaq_sources)

    def get_latest_price(self, trade_pair: TradePair, time_ms=None) -> Tuple[float, List[PriceSource]] | Tuple[None, None]:
        """
        Gets the latest price for a single trade pair by utilizing WebSocket and possibly REST data sources.
        Tries to get the price as close to time_ms as possible.
        """
        price_sources = self.get_sorted_price_sources_for_trade_pair(trade_pair, time_ms)
        winning_event = PriceSource.get_winning_event(price_sources, time_ms)
        return winning_event.parse_best_best_price_legacy(time_ms), price_sources

    def get_sorted_price_sources_for_trade_pair(self, trade_pair: TradePair, time_ms: int, live=True,
                                                max_price_age_ms: int | None = None) -> List[PriceSource] | None:
        temp = self.get_tp_to_sorted_price_sources([trade_pair], time_ms, live, max_price_age_ms=max_price_age_ms)
        return temp.get(trade_pair)

    def get_tp_to_sorted_price_sources(self, trade_pairs: List[TradePair], time_ms: int, live=True,
                                       websocket_only=False, max_price_age_ms: int | None = None) -> Dict[TradePair, List[PriceSource]]:
        """
        Retrieves the latest prices for multiple trade pairs, leveraging both WebSocket and REST APIs as needed.
        websocket_only: the newest websocket price of any age, no Databento or REST (marks closed markets).
        max_price_age_ms: a pair whose newest websocket price is older than this goes to REST, and a websocket price
        older than this is never used, not even when REST has nothing (the pair then has no prices). A REST price
        without a bid and ask then takes the spread of the newest quote. None keeps WEBSOCKET_PRICE_MAX_AGE_MS, with
        the websocket prices kept for when REST has nothing.
        """
        if not time_ms:
            time_ms = TimeUtil.now_in_millis()

        # Map trade pairs to corresponding HL pair
        mapped_trade_pairs = [NATIVE_CRYPTO_TO_HL_TRADE_PAIR.get(tp, tp) for tp in trade_pairs]

        # Get Hyperliquid prices for all HL-sourced pairs
        websocket_prices_hyperliquid = {}
        hl_pairs = [tp for tp in mapped_trade_pairs if tp.src == TradePairSource.HYPERLIQUID]
        if hl_pairs:
            websocket_prices_hyperliquid = self.hyperliquid_data_service.get_closes_websocket(hl_pairs, time_ms)

        # Pass vanta native trade pairs to non-hyperliquid data services
        # Get Databento prices for equities
        websocket_prices_databento = {}
        equity_pairs = [tp for tp in mapped_trade_pairs if tp.is_equities and tp.src == TradePairSource.VANTA]
        if self.databento_data_service and not websocket_only:
            if equity_pairs:
                websocket_prices_databento = self.databento_data_service.get_closes_websocket(equity_pairs, time_ms)

        websocket_prices_polygon = self.polygon_data_service.get_closes_websocket(trade_pairs, time_ms)
        websocket_prices_tiingo_data = self.tiingo_data_service.get_closes_websocket(trade_pairs, time_ms)

        websocket_prices_nasdaq = {}
        if self.nasdaq_quotes_enabled() and equity_pairs:
            websocket_prices_nasdaq = self.polygon_nasdaq_basic_data_service.get_closes_websocket(equity_pairs, time_ms)

        trade_pairs_needing_rest_data: list[TradePair] = []
        results = {}
        for tp in trade_pairs:
            mapped_tp = NATIVE_CRYPTO_TO_HL_TRADE_PAIR.get(tp, tp)
            if mapped_tp.src == TradePairSource.HYPERLIQUID:
                events = [websocket_prices_hyperliquid.get(mapped_tp)]
            elif mapped_tp.is_equities:
                events = [
                    websocket_prices_nasdaq.get(tp),
                    websocket_prices_databento.get(tp),
                    websocket_prices_polygon.get(tp)
                ]
            else:
                events = [
                    websocket_prices_polygon.get(tp),
                    websocket_prices_tiingo_data.get(tp),
                ]

            if websocket_only:
                # No time: FMV stops streaming at the close while Nasdaq Basic quotes run to 20:00, so any quote wins
                events = PriceSource.apply_nasdaq_fmv_rule([e for e in events if e])
                sources = PriceSource.non_null_events_sorted(events, time_ms) if events else None
            else:
                sources = self.sorted_valid_price_sources(events, time_ms, filter_recent_only=True,
                                                          max_price_age_ms=max_price_age_ms)
            if sources:
                results[tp] = sources
            else:
                trade_pairs_needing_rest_data.append(tp)

        # Fetch from REST APIs if needed
        if websocket_only or not trade_pairs_needing_rest_data:
            return results

        rest_prices_polygon, rest_prices_tiingo, rest_prices_hyperliquid = self.dual_rest_get(trade_pairs_needing_rest_data, time_ms, live)

        for tp in trade_pairs_needing_rest_data:
            mapped_tp = NATIVE_CRYPTO_TO_HL_TRADE_PAIR.get(tp, tp)
            if mapped_tp.src == TradePairSource.HYPERLIQUID:
                events = [
                    websocket_prices_hyperliquid.get(mapped_tp),
                    rest_prices_hyperliquid.get(mapped_tp),
                ]
            elif mapped_tp.is_equities:
                events = [
                    websocket_prices_databento.get(tp),
                    websocket_prices_polygon.get(tp),
                    rest_prices_polygon.get(tp),
                ]
            else:
                events = [
                    websocket_prices_polygon.get(tp),
                    websocket_prices_tiingo_data.get(tp),
                    rest_prices_polygon.get(tp),
                    rest_prices_tiingo.get(tp),
                ]
            if max_price_age_ms is not None:
                # The newest quote, too old to fill on, still gives the spread: a REST price without a bid and ask
                # (Hyperliquid's REST has the mid alone, a Polygon equity bar neither) takes it around its price, so
                # the order still pays it. FMV counts as a quote with no spread, which still gives the equity slippage
                # model the bid and ask it needs.
                quotes = [e for e in events + [websocket_prices_nasdaq.get(tp)]
                          if e and e.websocket and 0 < (e.bid or 0) <= (e.ask or 0)]
                quote = max(quotes, key=lambda e: e.start_ms) if quotes else None
                events = [e for e in events
                          if e and (not e.websocket or e.time_delta_from_now_ms(time_ms) <= max_price_age_ms)]
                if quote:
                    half_spread = (quote.ask - quote.bid) / (quote.ask + quote.bid)
                    events = [replace(e, bid=e.close * (1 - half_spread), ask=e.close * (1 + half_spread))
                              if not e.websocket and e.close and not ((e.bid or 0) > 0 and (e.ask or 0) > 0) else e
                              for e in events]

            sources = self.sorted_valid_price_sources(events, time_ms, filter_recent_only=False)
            if sources:
                results[tp] = sources

        return results

    def time_since_last_ws_ping_s(self, trade_pair: TradePair) -> float | None:
        if trade_pair.is_blocked:
            return None
        now_ms = TimeUtil.now_in_millis()
        t1 = self.polygon_data_service.get_websocket_lag_for_trade_pair_s(tp=trade_pair.trade_pair, now_ms=now_ms)
        t2 = self.tiingo_data_service.get_websocket_lag_for_trade_pair_s(tp=trade_pair.trade_pair, now_ms=now_ms)
        t3 = None
        if self.databento_data_service and trade_pair.is_equities:
            t3 = self.databento_data_service.get_websocket_lag_for_trade_pair_s(tp=trade_pair.trade_pair, now_ms=now_ms)
        t4 = None
        if trade_pair.src == TradePairSource.HYPERLIQUID:
            t4 = self.hyperliquid_data_service.get_websocket_lag_for_trade_pair_s(tp=trade_pair.trade_pair, now_ms=now_ms)
        lags = [x for x in (t1, t2, t3, t4) if x]
        return max(lags) if lags else None

    def filter_outliers(self, unique_data: List[PriceSource]) -> List[PriceSource]:
        """
        Filters out outliers and duplicates from a list of price sources.
        """
        if not unique_data:
            return []

        # Filter out price sources with None close values before processing
        # This prevents NaN contamination in numpy calculations
        valid_data = [x for x in unique_data if x.close is not None]

        # If all sources have None close, return empty list
        if not valid_data:
            logger.warning("All price sources have None close values, returning empty list")
            return []

        # Function to calculate bounds
        def calculate_bounds(prices):
            median_val = np.median(prices)
            # Calculate bounds as 5% less than and more than the median
            lower_bound = median_val * 0.95
            upper_bound = median_val * 1.05
            return lower_bound, upper_bound

        # Calculate bounds for each price type (using only valid data)
        close_prices = np.array([x.close for x in valid_data])
        # high_prices = np.array([x.high for x in valid_data])
        # low_prices = np.array([x.low for x in valid_data])

        close_lower_bound, close_upper_bound = calculate_bounds(close_prices)
        # high_lower_bound, high_upper_bound = calculate_bounds(high_prices)
        # low_lower_bound, low_upper_bound = calculate_bounds(low_prices)

        # Filter data by checking all price points against their respective bounds
        filtered_data = [x for x in valid_data if close_lower_bound <= x.close <= close_upper_bound]
        # filtered_data = [x for x in valid_data if close_lower_bound <= x.close <= close_upper_bound and
        #                 high_lower_bound <= x.high <= high_upper_bound and
        #                 low_lower_bound <= x.low <= low_upper_bound]

        # Sort the data by timestamp in ascending order
        filtered_data.sort(key=lambda x: x.start_ms, reverse=True)
        return filtered_data


    def get_quote(self, trade_pair: TradePair, processed_ms: int) -> Tuple[float, float, int]:
        """
        Returns the bid and ask quote for a trade_pair at processed_ms.
        Uses Nasdaq Basic then Databento for equities, Polygon for other asset classes.
        """
        if trade_pair.is_equities and self.nasdaq_quotes_enabled():
            price_source = self.polygon_nasdaq_basic_data_service.get_closes_websocket([trade_pair], processed_ms).get(trade_pair)
            if (price_source and price_source.bid and price_source.ask and price_source.bid > 0 and price_source.ask > 0
                    and price_source.time_delta_from_now_ms(processed_ms) <= ValiConfig.WEBSOCKET_PRICE_MAX_AGE_MS):
                return price_source.bid, price_source.ask, price_source.start_ms
        if trade_pair.is_equities and self.databento_data_service:
            price_source = self.databento_data_service.get_closes_websocket([trade_pair], processed_ms).get(trade_pair)
            if price_source and price_source.bid and price_source.ask and price_source.bid > 0 and price_source.ask > 0:
                return price_source.bid, price_source.ask, price_source.start_ms
        return self.polygon_data_service.get_quote(trade_pair, processed_ms)

    def nasdaq_quotes_enabled(self) -> bool:
        return self.polygon_nasdaq_basic_data_service.is_enabled()

    def get_candles(self, trade_pairs, start_time_ms, end_time_ms) -> dict:
        ans = {}
        debug = {}
        one_second_rest_candles = self.polygon_data_service.get_candles(
            trade_pairs=trade_pairs, start_time_ms=start_time_ms, end_time_ms=end_time_ms)

        for tp in trade_pairs:
            rest_candles = one_second_rest_candles.get(tp, [])
            ws_candles = self.get_ws_price_sources_in_window(tp, start_time_ms, end_time_ms)
            non_null_sources = list(set(rest_candles + ws_candles))
            filtered_sources = self.filter_outliers(non_null_sources)
            # Get the sources removed to debug
            removed_sources = [x for x in non_null_sources if x not in filtered_sources]
            ans[tp] = filtered_sources
            min_time = min((x.start_ms for x in non_null_sources)) if non_null_sources else 0
            max_time = max((x.end_ms for x in non_null_sources)) if non_null_sources else 0
            debug[
                tp.trade_pair] = f"R{len(rest_candles)}W{len(ws_candles)}U{len(non_null_sources)}T[{(max_time - min_time) / 1000.0:.2f}]"
            if removed_sources:
                mi = min((x.close for x in non_null_sources))
                ma = max((x.close for x in non_null_sources))
                debug[tp.trade_pair] += f" Removed {[x.close for x in removed_sources]} Original min/max {mi}/{ma}"

        logger.info(f"Fetched candles {debug} in window"
                        f" {TimeUtil.millis_to_formatted_date_str(start_time_ms)} to "
                        f"{TimeUtil.millis_to_formatted_date_str(end_time_ms)}")

        # If Polygon has any missing keys, it is intentional and corresponds to a closed market. We don't want to use twelvedata for this TODO: fall back to live price from TD/POLY.
        # if self.twelvedata_available and len(ans) == 0:
        #    logger.info(f"Fetching candles from TD for {[x.trade_pair for x in trade_pairs]} from {start_time_ms} to {end_time_ms}")
        #    closes = self.twelve_data.get_closes(trade_pairs=trade_pairs)
        #    ans.update(closes)
        return ans

    def get_close_at_date(self, trade_pair, timestamp_ms, order=None, verbose=True):
        if self.is_backtesting:
            assert order, 'Must provide order for validation during backtesting'

        trade_pair = NATIVE_CRYPTO_TO_HL_TRADE_PAIR.get(trade_pair, trade_pair)
        if trade_pair.src == TradePairSource.HYPERLIQUID:
            results = self.hyperliquid_data_service.get_price_rest([trade_pair], timestamp_ms, live=False)
            price_source = results.get(trade_pair)
            if not price_source:
                logger.warning(f"Hyperliquid REST returned no price source for {trade_pair.trade_pair} at {timestamp_ms} ms")
            return price_source

        price_source = None
        if not self.polygon_data_service.is_market_open(trade_pair, time_ms=timestamp_ms):
            if self.is_backtesting and order and order.src == 0:
                raise Exception(f"Backtesting validation failure: Attempting to price fill during closed market. TP {trade_pair.trade_pair_id} at {TimeUtil.millis_to_formatted_date_str(timestamp_ms)}")
            else:
                price_source = self.polygon_data_service.get_event_before_market_close(trade_pair, timestamp_ms)
                print(f'Used previous close to fill price for {trade_pair.trade_pair_id} at {TimeUtil.millis_to_formatted_date_str(timestamp_ms)}')

        if price_source is None:
            price_source = self.polygon_data_service.get_close_at_date_second(trade_pair=trade_pair, target_timestamp_ms=timestamp_ms)
        if price_source is None:
            price_source = self.polygon_data_service.get_close_at_date_minute_fallback(trade_pair=trade_pair, target_timestamp_ms=timestamp_ms)
            if price_source:
                logger.warning(
                    f"Fell back to Polygon get_date_minute_fallback for price of {trade_pair.trade_pair} at {TimeUtil.timestamp_ms_to_eastern_time_str(timestamp_ms)}, price_source: {price_source}")

        if price_source is None:
            tiingo_results = self.tiingo_data_service.get_price_rest([trade_pair], timestamp_ms, live=False)
            price_source = tiingo_results.get(trade_pair)
            if verbose and price_source is not None:
                logger.warning(
                    f"Fell back to Tiingo get_date for price of {trade_pair.trade_pair} at {TimeUtil.timestamp_ms_to_eastern_time_str(timestamp_ms)}, ms: {timestamp_ms}")

        """
        if price is None:
            price, time_delta = self.polygon_data_service.get_close_in_past_hour_fallback(trade_pair=trade_pair,
                                                                             timestamp_ms=timestamp_ms)
            if price:
                formatted_date = TimeUtil.timestamp_ms_to_eastern_time_str(timestamp_ms)
                logger.warning(
                    f"Fell back to Polygon get_close_in_past_hour_fallback for price of {trade_pair.trade_pair} at {formatted_date}, ms: {timestamp_ms}")
        if price is None:
            formatted_date = TimeUtil.timestamp_ms_to_eastern_time_str(timestamp_ms)
            logger.error(
                f"Failed to get data at ET date {formatted_date} for {trade_pair.trade_pair}. Timestamp ms: {timestamp_ms}."
                f" Ask a team member to investigate this issue.")
        """
        return price_source

    def get_quote_usd_conversion(self, trade_pair, time_ms, price, order_type, position_type):
        """
        Return the conversion rate between an order's quote currency and USD
        """
        if price == 0:
            return 0.0

        if not (trade_pair.is_forex and trade_pair.quote != "USD"):
            return 1.0

        if trade_pair.base == "USD":
            return 1.0 / price

        # A/B cross pair: need to convert quote currency B to USD
        # Try B/USD first (more common)
        b_usd = True
        conversion_trade_pair = TradePair.from_trade_pair_id(f"{trade_pair.quote}USD")
        if conversion_trade_pair is None:
            # fall back to USD/B format
            b_usd = False
            conversion_trade_pair = TradePair.from_trade_pair_id(f"USD{trade_pair.quote}")

        price_sources = self.get_sorted_price_sources_for_trade_pair(
            trade_pair=conversion_trade_pair,
            time_ms=time_ms
        )
        if price_sources and len(price_sources) > 0:
            best_price_source = price_sources[0]
            usd_conversion = best_price_source.parse_appropriate_price(
                now_ms=time_ms,
                is_forex=True,
                order_type=order_type,
                position_type=position_type if position_type else order_type
            )
            return usd_conversion if b_usd else 1.0 / usd_conversion

        logger.error(f"Unable to fetch quote currency {trade_pair.quote} to USD conversion at time {time_ms}. No price sources available (websocket or REST).")
        return 1.0
        # TODO: raise Exception(f"Unable to fetch currency conversion from {from_currency} to USD at time {time_ms}.")

    def get_usd_base_conversion(self, trade_pair, time_ms, price, order_type, position_type):
        """
        Return the conversion rate between USD and an order's base currency
        """
        if price == 0:
            return 0.0

        if trade_pair.base == "USD":
            return 1.0

        if not trade_pair.is_forex or trade_pair.quote == "USD":
            return 1.0 / price

        # A/B cross pair: need to convert usd to base currency A
        # Try USD/A first (more common)
        usd_a = True
        conversion_trade_pair = TradePair.from_trade_pair_id(f"USD{trade_pair.base}")
        if conversion_trade_pair is None:
            # fall back to A/USD format
            usd_a = False
            conversion_trade_pair = TradePair.from_trade_pair_id(f"{trade_pair.base}USD")

        price_sources = self.get_sorted_price_sources_for_trade_pair(
            trade_pair=conversion_trade_pair,
            time_ms=time_ms
        )
        if price_sources and len(price_sources) > 0:
            best_price_source = price_sources[0]
            usd_conversion = best_price_source.parse_appropriate_price(
                now_ms=time_ms,
                is_forex=True,
                order_type=order_type,
                position_type=position_type if position_type else order_type
            )
            return usd_conversion if usd_a else 1.0 / usd_conversion

        logger.error(f"Unable to fetch USD to base currency {trade_pair.base} conversion at time {time_ms}. No price sources available (websocket or REST).")
        return 1.0

    def get_corporate_actions(self, start_date_str: str, end_date_str: str | None = None) -> dict:
        if not self.databento_data_service:
            return {}
        return self.databento_data_service.get_corporate_actions(start_date_str, end_date_str)


if __name__ == "__main__":
    secrets = ValiUtils.get_secrets()
    live_price_fetcher = LivePriceFetcher(secrets, disable_ws=True)
    ans = live_price_fetcher.get_close_at_date(TradePair.TAOUSD, 1733304060475)
    print('@@@@', ans, '@@@@@')
    time.sleep(100000)

    trade_pairs = [TradePair.BTCUSD, TradePair.ETHUSD, ]
    now_ms = TimeUtil.now_in_millis()
    while True:
        for tp in TradePair:
            print(f"{tp.trade_pair}: {live_price_fetcher.get_close_at_date(tp, now_ms)}")
        time.sleep(10)
    # ans = live_price_fetcher.get_closes(trade_pairs)
    # for k, v in ans.items():
    #    print(f"{k.trade_pair_id}: {v}")
    # print("Done")
