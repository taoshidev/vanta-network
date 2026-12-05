# developer: Taoshidev
# Copyright (c) 2024 Taoshi Inc
import functools
import re
import threading
import time
from datetime import datetime, timedelta, timezone, date
from typing import List, Optional, Tuple
from functools import lru_cache
from zoneinfo import ZoneInfo  # Make sure to use Python 3.9 or later

import pandas as pd

from vali_objects.vali_config import TradePair, TradePairSource, ValiConfig

pd.set_option('future.no_silent_downcasting', True)
from pandas.tseries.holiday import USFederalHolidayCalendar  # noqa: E402

import pandas_market_calendars as mcal  # noqa: E402
from pandas.tseries.holiday import Holiday, nearest_workday, GoodFriday  # noqa: E402
from shared_objects.log import logger
MS_IN_1_HOUR = 3600000
MS_IN_8_HOURS =  28800000
MS_IN_24_HOURS = 86400000
EASTERN_TZ = ZoneInfo('America/New_York')
MS_IN_WEEK = 604_800_000
S_IN_24_HOURS = 86400
# Equities sessions outside the regular session where only LIMIT orders fill, against Nasdaq Basic trades
EQUITY_LIMIT_ONLY_SESSIONS = ('pre', 'post', 'night')


class ForexHolidayCalendar(USFederalHolidayCalendar):
    """
    Calendar for global Forex trading holidays.
    """
    rules = [
        Holiday("New Year's Day", month=1, day=1, observance=nearest_workday),
        GoodFriday,
        Holiday("Christmas Day", month=12, day=25, observance=nearest_workday),
        Holiday("Boxing Day", month=12, day=26, observance=nearest_workday)
    ]

    def __init__(self):
        # Call to the superclass constructor
        self.rules = ForexHolidayCalendar.rules
        super().__init__()

        # Cache to store holiday lists by year
        self.holidays_cache = {}

        # Initialize cache attributes to zero
        self.cache_valid_min_ms = 0
        self.cache_valid_max_ms = 0
        self.cache_valid_ans = False
        self._cache_lock = threading.Lock()

    def get_holidays(self, timestamp):
        # Check if the holidays for the given year are already cached
        if timestamp.year not in self.holidays_cache:
            # If not cached, calculate and cache them
            start_date = pd.Timestamp(f"{timestamp.year}-01-01")
            end_date = pd.Timestamp(f"{timestamp.year}-12-31")

            self.holidays_cache[timestamp.year] = self.holidays(start=start_date, end=end_date)
        return self.holidays_cache[timestamp.year]

    def is_forex_market_open(self, ms_timestamp):
        with self._cache_lock:
            # Check if our answer is cached.
            if self.cache_valid_min_ms <= ms_timestamp <= self.cache_valid_max_ms:
                return self.cache_valid_ans
            # Convert millisecond timestamp to pandas Timestamp in UTC
            timestamp = pd.Timestamp(ms_timestamp, unit='ms', tz='UTC')

            # Convert timestamp to New York time using zoneinfo
            ny_timezone = ZoneInfo('America/New_York')
            ny_timestamp = timestamp.astimezone(ny_timezone)

            ans = True
            # Check if the day is a weekend in New York time
            if ny_timestamp.weekday() < 4:  # Monday to Thursday
                self.cache_valid_max_ms = ny_timestamp.replace(hour=23, minute=59, second=59).timestamp() * 1000
            elif ny_timestamp.weekday() == 5:  # Saturday all day
                self.cache_valid_max_ms = ny_timestamp.replace(hour=23, minute=59, second=59).timestamp() * 1000
                ans = False
            elif ny_timestamp.weekday() == 4:
                if ny_timestamp.hour >= 17:  # Market closes at 5 PM Friday NY time
                    ans = False
                    self.cache_valid_max_ms = ny_timestamp.replace(hour=23, minute=59, second=59).timestamp() * 1000
                else:
                    ans = True
                    self.cache_valid_max_ms = ny_timestamp.replace(hour=16, minute=59, second=59).timestamp() * 1000
            elif ny_timestamp.weekday() == 6:
                if ny_timestamp.hour < 17:  # Market opens at 5 PM Sunday NY time
                    ans = False
                    self.cache_valid_max_ms = ny_timestamp.replace(hour=16, minute=59, second=59).timestamp() * 1000
                else:
                    ans = True
                    self.cache_valid_max_ms = ny_timestamp.replace(hour=23, minute=59, second=59).timestamp() * 1000
            else:
                raise Exception(f"Unexpected weekday: {ny_timestamp.weekday()}")

            if ans:
                # Check if the day is a holiday (assuming holiday impacts the full day)
                # Ensure get_holidays function is aware of local dates
                holidays = self.get_holidays(ny_timestamp)
                if ny_timestamp.strftime('%Y-%m-%d') in holidays:
                    ans = False
                    self.cache_valid_max_ms = ny_timestamp.replace(hour=23, minute=59, second=59).timestamp() * 1000

            self.cache_valid_min_ms = ms_timestamp
            self.cache_valid_ans = ans
            return ans

    def is_forex_market_closed_full_day(self, testing_day: date) -> bool:
        """Check if the Forex market is closed for the entire UTC day."""

        if testing_day is None or not isinstance(testing_day, date):
            logger.info(f"testing day is invalid, returning false: {testing_day}")
            return False

        # Check start, middle, and end of UTC day
        for hour in [0, 12, 23]:
            timestamp = datetime(testing_day.year, testing_day.month, testing_day.day, hour, tzinfo=timezone.utc)
            timestamp_ms = int(timestamp.timestamp() * 1000)

            if self.is_forex_market_open(timestamp_ms):
                return False

        return True


class IndicesMarketCalendar:
    def __init__(self):
        # Create market calendars for NYSE, NASDAQ, and CBOE
        self.nyse_calendar = mcal.get_calendar('NYSE')
        self.nasdaq_calendar = mcal.get_calendar('NASDAQ')
        self.cboe_calendar = mcal.get_calendar('CBOE_Index_Options')  # For VIX

        # Cache keyed by market calendar name (e.g. 'NASDAQ') since every ticker on the
        # same calendar shares identical hours -- market_name -> (min_ms, max_ms, ans)
        self._cache = {}
        self._cache_lock = threading.Lock()


    def get_market_calendar(self, ticker):
        ticker = ticker.upper()
        tp = TradePair.get_latest_trade_pair_from_trade_pair_id(ticker)
        # Return the appropriate calendar based on the ticker
        if ticker in ['SPX', 'DJI']:  # S&P 500 and Dow Jones are on the NYSE
            return self.nyse_calendar
        elif ticker == 'NDX' or tp and tp.is_equities:  # NASDAQ 100 is on the NASDAQ
            return self.nasdaq_calendar
        elif ticker == 'VIX':  # Volatility Index is derived from CBOE
            return self.cboe_calendar
        else:
            raise ValueError(f"Ticker not supported {ticker}")

    @lru_cache(maxsize=3000)
    def schedule_from_cache(self, tsn, market_name):
        # Normalize the timestamp to ensure cache consistency
        if market_name == 'CBOE_Index_Options':
            market_calendar = self.cboe_calendar
        elif market_name == 'NYSE':
            market_calendar = self.nyse_calendar
        elif market_name == 'NASDAQ':
            market_calendar = self.nasdaq_calendar
        else:
            raise ValueError(f"Market calendar not supported {market_name}")
        #start_date = tsn - timedelta(days=5)
        #end_date = tsn + timedelta(days=5)
        schedule = market_calendar.schedule(start_date=tsn, end_date=tsn)
        return schedule


    def is_market_open(self, ticker, timestamp_ms):
        # Indices in this list never trade; check this before touching the cache
        # so a cached verdict for one calendar can never be returned for another.
        if ticker in ['SPX', 'DJI', 'NDX', 'VIX', 'GDAXI', 'FTSE']:
            return False

        # Every ticker on the same calendar shares identical hours, so cache by calendar.
        # This lookup only reads immutable calendar objects, so it's safe outside the lock.
        market_calendar = self.get_market_calendar(ticker)
        cache_key = market_calendar.name

        with self._cache_lock:
            cached = self._cache.get(cache_key)
            if cached is not None:
                cache_valid_min_ms, cache_valid_max_ms, cache_valid_ans = cached
                if cache_valid_min_ms <= timestamp_ms <= cache_valid_max_ms:
                    return cache_valid_ans

            # Convert millisecond timestamp to pandas Timestamp in UTC
            timestamp = pd.Timestamp(timestamp_ms, unit='ms', tz='UTC')

            # Calculate the start and end dates for the schedule
            tsn = timestamp.normalize()
            schedule = self.schedule_from_cache(tsn, market_calendar.name)

            if schedule.empty:
                cache_valid_ans = False
                cache_valid_min_ms = timestamp_ms
                # Bound to the end of this calendar day, not 24h from an arbitrary intraday
                # timestamp, so a Sunday check can't stay cached into Monday's open.
                cache_valid_max_ms = TimeUtil.timestamp_to_millis(tsn) + MS_IN_24_HOURS
                self._cache[cache_key] = (cache_valid_min_ms, cache_valid_max_ms, cache_valid_ans)
                return cache_valid_ans
            #print('schedule', schedule, 'ts', timestamp, 'ts_m', timestamp_ms)

            start_time_ms = TimeUtil.timestamp_to_millis(schedule.iloc[0]['market_open'])
            end_time_ms = TimeUtil.timestamp_to_millis(schedule.iloc[0]['market_close'])
            if timestamp_ms < start_time_ms:
                cache_valid_ans = False
                cache_valid_min_ms = timestamp_ms
                cache_valid_max_ms = start_time_ms - 1
            elif timestamp_ms < end_time_ms:
                cache_valid_ans = True
                cache_valid_min_ms = timestamp_ms
                cache_valid_max_ms = end_time_ms - 1
            else:
                cache_valid_ans = False
                cache_valid_min_ms = timestamp_ms
                cache_valid_max_ms = TimeUtil.timestamp_to_millis(tsn) + MS_IN_24_HOURS

            self._cache[cache_key] = (cache_valid_min_ms, cache_valid_max_ms, cache_valid_ans)
            # Check if the timestamp is within trading hours
            #market_open = market_calendar.open_at_time(schedule, timestamp, include_close=False)
            return cache_valid_ans

    @lru_cache(maxsize=3000)
    def extended_session_times_ms(self, et_date: date, market_name: str):
        """(pre, market_open, market_close, post) in ms for an Eastern trading date, or None if the market is closed.
        On early-close days the calendar sets post equal to market_close, so there is no after-hours session."""
        if market_name == 'NYSE':
            market_calendar = self.nyse_calendar
        elif market_name == 'NASDAQ':
            market_calendar = self.nasdaq_calendar
        else:
            raise ValueError(f"Extended hours not supported for market calendar {market_name}")
        schedule = market_calendar.schedule(start_date=et_date, end_date=et_date, start='pre', end='post')
        if schedule.empty:
            return None
        row = schedule.iloc[0]
        return tuple(TimeUtil.timestamp_to_millis(row[col]) for col in ('pre', 'market_open', 'market_close', 'post'))

    def get_equity_session_bounds(self, ticker, timestamp_ms) -> Tuple[str, int, int]:
        """
        ('pre' | 'regular' | 'post' | 'night' | 'closed', start_ms, end_ms): the equities session at timestamp_ms
        and the [start_ms, end_ms) span it holds for. Uses the Eastern date, since after-hours (to 20:00 ET) runs
        past midnight UTC in winter.

        The night session (Nasdaq 23/5) runs 21:00-04:00 ET on the evening before each trading day: Sunday to
        Thursday nights, none before a holiday, and none starting before ValiConfig.NASDAQ_NIGHT_SESSION_START_MS.
        Each Eastern date is split at midnight, so a night is two spans: 21:00-24:00 and 00:00-pre-market.
        20:00-21:00 (the nightly pause) stays closed.
        """
        market_calendar = self.get_market_calendar(ticker)
        et_date = datetime.fromtimestamp(timestamp_ms / 1000, tz=EASTERN_TZ).date()
        day_start_ms = int(datetime(et_date.year, et_date.month, et_date.day, tzinfo=EASTERN_TZ).timestamp() * 1000)
        next_day = et_date + timedelta(days=1)
        day_end_ms = int(datetime(next_day.year, next_day.month, next_day.day, tzinfo=EASTERN_TZ).timestamp() * 1000)

        # Tonight's night session belongs to tomorrow's trading date, so it runs only if tomorrow trades
        night_start_ms = ValiConfig.NASDAQ_NIGHT_SESSION_START_MS
        tonight_ms = int(datetime(et_date.year, et_date.month, et_date.day, 21, tzinfo=EASTERN_TZ).timestamp() * 1000)
        night_tonight = (night_start_ms is not None and tonight_ms >= night_start_ms
                         and self.extended_session_times_ms(next_day, market_calendar.name) is not None)

        times = self.extended_session_times_ms(et_date, market_calendar.name)
        if times is None:
            if not night_tonight:
                return 'closed', day_start_ms, day_end_ms
            if timestamp_ms < tonight_ms:
                return 'closed', day_start_ms, tonight_ms
            return 'night', tonight_ms, day_end_ms
        pre_ms, open_ms, close_ms, post_ms = times
        if timestamp_ms < pre_ms:
            # Today trades, so last night's session ran if it started on or after the night session start
            prev_day = et_date - timedelta(days=1)
            last_night_ms = int(datetime(prev_day.year, prev_day.month, prev_day.day, 21, tzinfo=EASTERN_TZ).timestamp() * 1000)
            if night_start_ms is not None and last_night_ms >= night_start_ms:
                return 'night', day_start_ms, pre_ms
            return 'closed', day_start_ms, pre_ms
        if timestamp_ms < open_ms:
            return 'pre', pre_ms, open_ms
        if timestamp_ms < close_ms:
            return 'regular', open_ms, close_ms
        if timestamp_ms < post_ms:
            return 'post', close_ms, post_ms
        if not night_tonight:
            return 'closed', max(post_ms, close_ms), day_end_ms
        if timestamp_ms < tonight_ms:
            return 'closed', max(post_ms, close_ms), tonight_ms
        return 'night', tonight_ms, day_end_ms

"""
Make a decorator called "timeme" which prints the function name and the time it took to complete.
Example usage: @timeme
               def my_function():
                 pass
"""
def timeme(func):
    @functools.wraps(func)
    def wrapper(self, *args, **kwargs):  # Explicitly declare self
        if isinstance(self, object) and hasattr(self, "is_backtesting") and self.is_backtesting:
            #print(f"Skipping timing for {func.__name__} because is_backtesting is True")
            return func(self, *args, **kwargs)  # Call function without timing

        # Time the function execution
        start = time.time()
        result = func(self, *args, **kwargs)
        end = time.time()
        print(f"{func.__name__} took {end - start:.6f} s to run")
        return result

    return functools.update_wrapper(wrapper, func)

class UnifiedMarketCalendar:
    def __init__(self):
        # Initialize both market calendars
        self.indices_calendar = IndicesMarketCalendar()
        self.forex_calendar = ForexHolidayCalendar()

    def is_market_open(self, trade_pair, timestamp_ms:int):
        #t0 = time.time()
        if not trade_pair:
            raise ValueError("Trade pair is required")
        # HL-sourced pairs trade 24/7 on HyperLiquid regardless of category
        if trade_pair.src == TradePairSource.HYPERLIQUID:
            return True
        if trade_pair.is_crypto:
            # Crypto markets are assumed to be always open
            return True
        elif trade_pair.is_forex:
            ans = self.forex_calendar.is_forex_market_open(timestamp_ms)
            #tf = time.time()
            #print(f"found forex {trade_pair.trade_pair_id} in {tf - t0}")
            # Check if the Forex market is open using the Forex calendar
            return ans
        elif trade_pair.is_indices or trade_pair.is_equities:
            ticker = trade_pair.trade_pair_id  # Use the trade_pair_id as the ticker
            ans = self.indices_calendar.is_market_open(ticker, timestamp_ms)
            #tf = time.time()
            #print(f"found index {ticker} in {tf - t0}")
            # Check if the index market is open using the indices calendar
            return ans
        else:
            raise ValueError("Unsupported trade pair category")

    def get_equity_session_bounds(self, trade_pair, timestamp_ms: int) -> Tuple[str, int, int] | None:
        """('pre' | 'regular' | 'post' | 'night' | 'closed', start_ms, end_ms) for Vanta equities, None for anything else."""
        if not trade_pair.is_equities or trade_pair.src != TradePairSource.VANTA:
            return None
        return self.indices_calendar.get_equity_session_bounds(trade_pair.trade_pair_id, timestamp_ms)

    def get_equity_session(self, trade_pair, timestamp_ms: int) -> str | None:
        """'pre', 'regular', 'post', 'night' or 'closed' for Vanta equities, None for anything else."""
        bounds = self.get_equity_session_bounds(trade_pair, timestamp_ms)
        return bounds[0] if bounds else None

class StageTimer:
    """
    Times consecutive stages of a loop. Each lap() records the time since the previous lap
    (or since construction) under the given stage name.

        timer = StageTimer()
        fetch()
        timer.lap("fetch")
        compute()
        timer.lap("compute")
        logger.info(f"timings: {timer.summary()}")  # total=12ms | fetch=8ms | compute=4ms
    """

    def __init__(self):
        self._start = time.perf_counter()
        self._last = self._start
        self.stages: list[tuple[str, float]] = []

    def lap(self, stage: str) -> float:
        """Record the elapsed ms since the previous lap under stage, and return it."""
        now = time.perf_counter()
        elapsed_ms = (now - self._last) * 1000
        self.stages.append((stage, elapsed_ms))
        self._last = now
        return elapsed_ms

    @property
    def total_ms(self) -> float:
        return (time.perf_counter() - self._start) * 1000

    def summary(self) -> str:
        stages = " | ".join(f"{stage}={ms:.0f}ms" for stage, ms in self.stages)
        return f"total={self.total_ms:.0f}ms | {stages}" if stages else f"total={self.total_ms:.0f}ms"


class TimeUtil:

    @staticmethod
    def generate_range_timestamps(start_date: datetime, end_date_days: int, print_timestamps=False) -> List[
        Tuple[datetime, datetime]]:
        end_date = start_date + timedelta(days=end_date_days)

        timestamps = []

        current_date = start_date
        while current_date <= end_date:
            start_timestamp = current_date.replace(hour=0, minute=0, second=0, microsecond=0)
            end_timestamp = current_date.replace(hour=23, minute=59, second=59, microsecond=999999)
            if end_timestamp > end_date:
                end_timestamp = end_date
            timestamps.append(
                (start_timestamp.replace(tzinfo=timezone.utc), end_timestamp.replace(tzinfo=timezone.utc)))
            current_date += timedelta(days=1)

        if print_timestamps:
            print(timestamps)

        return timestamps

    @staticmethod
    def generate_start_timestamp(days: int) -> datetime:
        return datetime.now(timezone.utc) - timedelta(days=days)

    @staticmethod
    def convert_range_timestamps_to_millis(timestamps: List[Tuple[datetime, datetime]]) -> List[Tuple[int, int]]:
        return [(int(row[0].timestamp() * 1000), int(row[1].timestamp() * 1000)) for row in timestamps]

    @staticmethod
    def now_in_millis() -> int:
        return int(time.time() * 1000)

    @staticmethod
    def millis_to_datetime(millis: int) -> datetime:
        """
        Convert a timestamp in milliseconds to a datetime object in UTC.

        Parameters:
        - millis: An integer representing a timestamp in milliseconds.

        Returns:
        - A datetime object representing the timestamp in UTC.
        """
        # Convert milliseconds to seconds
        seconds = millis / 1000.0
        # Convert seconds to a datetime object, and make it timezone-aware in UTC
        return datetime.fromtimestamp(seconds, tz=timezone.utc)

    @staticmethod
    def millis_to_short_date_str(millis: int) -> str:
        temp = TimeUtil.millis_to_datetime(millis)
        return temp.strftime("%Y-%m-%d")

    @staticmethod
    def millis_to_formatted_date_str(millis: int) -> str:
        temp = TimeUtil.millis_to_datetime(millis)
        return temp.strftime("%Y-%m-%d %H:%M:%S")

    @staticmethod
    def millis_to_verbose_formatted_date_str(millis: int) -> str:
        temp = TimeUtil.millis_to_datetime(millis)
        # Include milliseconds in the format. The `[:-3]` trims the microseconds to milliseconds.
        return temp.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]

    @staticmethod
    def formatted_date_str_to_millis(date_string: str) -> int:
        date_format = '%Y-%m-%d %H:%M:%S'
        # Parse the string as a UTC datetime object
        datetime_obj = datetime.strptime(date_string, date_format)
        # Assume the datetime object is in UTC
        datetime_obj = datetime_obj.replace(tzinfo=timezone.utc)
        # Convert the UTC datetime object to a timestamp in seconds
        timestamp_seconds = datetime_obj.timestamp()
        # Convert the timestamp to milliseconds
        timestamp_milliseconds = int(timestamp_seconds * 1000)
        return timestamp_milliseconds

    @staticmethod
    def parse_iso_to_ms(iso_string: str) -> int:
        """
        Parses an ISO 8601 formatted string into a timestamp in milliseconds.

        Args:
            iso_string (str): The ISO 8601 formatted string, e.g., '2024-11-20T15:47:40.062000+00:00',
                              '2025-03-21T00:00:00.000Z'.

        Returns:
            int: The timestamp in milliseconds since the Unix epoch.
        """
        # Use regex to match ISO 8601 patterns with optional fractional seconds
        iso_regex = r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,9})?)([+-]\d{2}:\d{2}|Z)?"
        match = re.fullmatch(iso_regex, iso_string)

        if not match:
            raise ValueError(f"Invalid ISO 8601 format: {iso_string}")

        main_part = match.group(1)  # Datetime with optional fractional seconds
        timezone_part = match.group(2) or ""  # Timezone (optional)

        # Handle 'Z' timezone indicator by replacing it with +00:00 (UTC)
        if timezone_part == "Z":
            timezone_part = "+00:00"

        # Truncate fractional seconds to six digits
        if '.' in main_part:
            main_part, fractional_part = main_part.split('.')
            fractional_part = fractional_part[:6]  # Keep up to six digits
            main_part = f"{main_part}.{fractional_part}"

        sanitized_iso = f"{main_part}{timezone_part}"

        # Parse the sanitized ISO string
        dt = datetime.fromisoformat(sanitized_iso)

        # Convert to a timestamp in milliseconds
        return int(dt.timestamp() * 1000)

    @staticmethod
    def format_nasdaq_api_date(date):
        return datetime.strptime(date, "%m/%d/%Y").strftime("%Y-%m-%d")

    @staticmethod
    def timestamp_ms_to_eastern_time_str(timestamp_ms, short=False):
        timestamp_s = timestamp_ms / 1000.0
        utc_datetime = datetime.fromtimestamp(timestamp_s, tz=ZoneInfo("UTC"))
        eastern_datetime = utc_datetime.astimezone(ZoneInfo("America/New_York"))

        if short:
            return eastern_datetime.strftime('%Y-%m-%d')
        return eastern_datetime.strftime('%A, %Y-%m-%d %H:%M:%S %Z')

    @staticmethod
    def timestamp_to_millis(dt) -> int:
        return int(dt.timestamp() * 1000)

    @staticmethod
    def seconds_to_timestamp(seconds: int) -> datetime:
        return datetime.fromtimestamp(seconds, tz=timezone.utc)

    @staticmethod
    def millis_to_timestamp(millis: int, tzone=timezone.utc, change_timezone=True) -> datetime:
        if change_timezone:
            return datetime.fromtimestamp(millis / 1000, tz=tzone)
        else:
            return datetime.fromtimestamp(millis / 1000, tz=timezone.utc).replace(tzinfo=None)

    @staticmethod
    def minute_in_millis(minutes: int) -> int:
        return minutes * 60000

    @staticmethod
    def hours_in_millis(hours: int = 24) -> int:
        # standard is 1 day
        return 60000 * 60 * hours * 1 * 1

    @staticmethod
    def ms_at_start_of_day(dt: datetime) -> int:
        return int(dt.replace(hour=0, minute=0, second=0, microsecond=0).timestamp() * 1000)

    @staticmethod
    def get_start_of_day_ms(timestamp_ms: Optional[int] = None) -> int:
        """Return Unix ms for 00:00:00 UTC of the given timestamp, or of now if None."""
        ms = timestamp_ms if timestamp_ms is not None else TimeUtil.now_in_millis()
        dt = datetime.fromtimestamp(ms / 1000, tz=timezone.utc)
        return TimeUtil.ms_at_start_of_day(dt)

    @staticmethod
    def ms_at_start_of_week(time: int) -> int:
        start_dt = TimeUtil.millis_to_datetime(time)
        monday = start_dt - timedelta(days=start_dt.weekday())
        return int(monday.replace(hour=0, minute=0, second=0, microsecond=0).timestamp() * 1000)


    @staticmethod
    def ms_to_next_hour(t_ms: int) -> int:
        """Return ms remaining until the next full UTC hour boundary."""
        dt = TimeUtil.millis_to_timestamp(t_ms, change_timezone=False)
        next_hour = dt.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
        return int((next_hour - dt).total_seconds() * 1000)

    @staticmethod
    def n_hours_elapsed(start_ms: int, current_ms: int) -> int:
        """Return the number of full UTC hour boundaries between start_ms and current_ms."""
        dt_start = TimeUtil.millis_to_timestamp(start_ms, change_timezone=False)
        dt_end = TimeUtil.millis_to_timestamp(current_ms, change_timezone=False)
        # Align to next hour boundary from start
        next_hour = dt_start.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
        if next_hour > dt_end:
            return 0
        # Count full hour boundaries
        count = 0
        while next_hour <= dt_end:
            count += 1
            next_hour += timedelta(hours=1)
        return count

    @staticmethod
    def delta_ms_to_next_crypto_interval(t_ms: int):
        # Convert the timestamp to a datetime object in UTC
        dt = TimeUtil.millis_to_timestamp(t_ms, change_timezone=False)

        # Get the current hour
        hour = dt.hour

        # Calculate the start of the next day (UTC)
        if hour < 4:
            next_interval = dt.replace(hour=4, minute=0, second=0, microsecond=0)
        elif hour < 12:
            next_interval = dt.replace(hour=12, minute=0, second=0, microsecond=0)
        elif hour < 20:
            next_interval = dt.replace(hour=20, minute=0, second=0, microsecond=0)
        elif hour < 24:
            temp = dt + timedelta(days=1)
            next_interval = temp.replace(hour=4, minute=0, second=0, microsecond=0)
        else:
            raise Exception(f'Unexpected hour: {hour}')

        # Calculate the difference in milliseconds
        delta_ms = (next_interval - dt).total_seconds() * 1000
        return int(delta_ms)

    @staticmethod
    def n_intervals_elapsed_crypto(start_ms:int, current_time_ms:int) -> Tuple[int, int]:
        elapsed_ms = current_time_ms - start_ms
        #print(f'Start time {TimeUtil.millis_to_formatted_date_str(start_ms)} end time {TimeUtil.millis_to_formatted_date_str(current_time_ms)}')

        n_intervals = elapsed_ms // MS_IN_8_HOURS
        remainder_ms = elapsed_ms % MS_IN_8_HOURS
        #print(f'n_intervals {n_intervals} remainder_ms {remainder_ms}')
        delta_ms_to_first_interval = TimeUtil.delta_ms_to_next_crypto_interval(start_ms)
        if remainder_ms >= delta_ms_to_first_interval:
            n_intervals += 1

        return n_intervals, TimeUtil.delta_ms_to_next_crypto_interval(current_time_ms)

    @staticmethod
    def delta_ms_to_next_forex_indices_interval(t_ms: int):
        # Convert the timestamp to a datetime object in UTC
        dt = TimeUtil.millis_to_timestamp(t_ms, change_timezone=False)

        # Get the current hour
        hour = dt.hour

        # Calculate the start of the next day (UTC)
        if hour < 21:
            next_interval = dt.replace(hour=21, minute=0, second=0, microsecond=0)
        else:
            temp = dt + timedelta(days=1)
            next_interval = temp.replace(hour=21, minute=0, second=0, microsecond=0)

        # Calculate the difference in milliseconds
        delta_ms = (next_interval - dt).total_seconds() * 1000
        return int(delta_ms)

    @staticmethod
    def n_intervals_elapsed_forex_indices(start_ms: int, current_time_ms: int) -> Tuple[int, int]:
        elapsed_ms = current_time_ms - start_ms

        n_intervals = elapsed_ms // MS_IN_24_HOURS
        remainder_ms = elapsed_ms % MS_IN_24_HOURS

        delta_ms_to_first_interval = TimeUtil.delta_ms_to_next_forex_indices_interval(start_ms)
        if remainder_ms >= delta_ms_to_first_interval:
            n_intervals += 1

        return n_intervals, TimeUtil.delta_ms_to_next_forex_indices_interval(current_time_ms)

    @staticmethod
    def get_day_of_week_from_timestamp(ms_timestamp: int) -> int:
        # Convert the milliseconds timestamp to a datetime object in UTC
        dt = datetime.fromtimestamp(ms_timestamp / 1000, tz=timezone.utc)

        # Get the day of the week (0 = Monday, ..., 6 = Sunday)
        day_of_week = dt.weekday()

        return day_of_week

    @staticmethod
    def align_to_12hour_checkpoint_boundary(timestamp_ms: int) -> int:
        """
        Align a timestamp to the NEXT 12-hour checkpoint boundary (UTC boundaries).
        
        For 12-hour checkpoints, boundaries are at 00:00:00 and 12:00:00 UTC each day.
        This function always snaps forward to the next boundary, never backward.
        
        Args:
            timestamp_ms: Timestamp in milliseconds to align
            
        Returns:
            Aligned timestamp in milliseconds (always >= input timestamp)
            
        Examples:
            11:45:00 -> 12:00:00 (next boundary)
            12:00:00 -> 12:00:00 (already on boundary, no change)
            12:00:01 -> 00:00:00 next day (next boundary) 
            23:59:59 -> 00:00:00 next day (next boundary)
        """
        # Convert to datetime to work with hour/minute/second
        dt = TimeUtil.millis_to_datetime(timestamp_ms)
        
        # Check if we're already exactly on a 12-hour boundary
        if dt.hour in [0, 12] and dt.minute == 0 and dt.second == 0 and dt.microsecond == 0:
            # Already on boundary, return as-is
            return timestamp_ms
        
        # Otherwise, find the next boundary
        if dt.hour < 12:
            # Next boundary is 12:00:00 today
            boundary_dt = dt.replace(hour=12, minute=0, second=0, microsecond=0)
        else:
            # Next boundary is 00:00:00 tomorrow
            boundary_dt = dt.replace(hour=0, minute=0, second=0, microsecond=0)
            boundary_dt += timedelta(days=1)
        
        return int(boundary_dt.timestamp() * 1000)
