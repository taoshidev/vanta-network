"""
The markout score, which finds latency arbitrage. A fill's markout is how far our own mid moved its way in the
MARKOUT_HORIZON_MS after it, times its size: a trader who fills on prices we have not caught up with yet sees markouts
come out positive far more often than chance. An account's score is Z = sum / sqrt(sum of squares) of its markouts
over each of MARKOUT_WINDOWS_MS, its fills at most MARKOUT_MERGE_MS apart counting as one, since their markouts
overlap. The mothership alone keeps it, with the IPs each account's requests came from, for its alerts, and a log of
every fill it scored.
"""
import csv
import math
import os
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable, Dict, List, Optional, Set, Tuple

from shared_objects.log import logger
from vali_objects.enums.order_source_enum import OrderSource
from vali_objects.trade_pair import TradePair
from vali_objects.vali_config import ValiConfig
from vali_objects.vali_dataclasses.price_source import PriceSource

# The fills a trader's request makes as it arrives: market orders, limit orders that fill on arrival, FLAT_ALL. A
# resting order fills when our own quotes reach it, so it cannot be timed against them, and it fills on the best quote
# since it could last fill, which would read as a markout its way. Hyperliquid fills (an HL-linked subaccount's) are
# not scored either, and system orders (eliminations, promotions) never reach a fill here.
MARKOUT_SOURCES = frozenset({OrderSource.ORGANIC})
# The mid at a fill's horizon is read this long after it, so that the quotes stamped up to the horizon have arrived
SETTLE_MS = 2000
# How far before the horizon the last quote is looked for: the last few seconds first, as a busy pair has many
# quotes, then back to WEBSOCKET_PRICE_MAX_AGE_MS before the fill, the oldest quote a fill is normally priced on. An
# older last quote means the feed had stopped, so the mid at the horizon is not known. Without one the fill is not
# scored.
MID_LOOKBACKS_MS = (5_000, ValiConfig.MARKOUT_HORIZON_MS + ValiConfig.WEBSOCKET_PRICE_MAX_AGE_MS)
# The most IPs an account keeps, its most recent, so that its requests cannot grow the IPs kept without end
MAX_IPS_PER_ACCOUNT = 20
HOUR_MS = 60 * 60 * 1000
# The mothership's scoring thread: how often it scores due fills, and how often it saves the scores
MARKOUT_INTERVAL_S = 0.5
MARKOUT_SAVE_INTERVAL_MS = 60_000
# A Slack alert that could not be sent is tried again up to this many times, this many seconds apart
MARKOUT_ALERT_RETRIES = 3
MARKOUT_ALERT_RETRY_S = 10
# The markout log has a file a UTC day, a row a fill: ref_mid is the mid of the quote it was priced on, horizon_mid
# our mid MARKOUT_HORIZON_MS after it. A fill without a usable mid has no markout_usd, and no horizon_mid if no mid
# was found. A fill from before the score restarted (an admin turned the speed bump off) keeps its markout_usd here,
# though the score leaves it out.
MARKOUT_LOG_COLUMNS = ("fill_ms", "hotkey", "trade_pair", "side", "ref_mid", "horizon_mid", "notional_usd",
                       "markout_usd")
# How many other accounts a Slack alert names on each of the account's IPs; it counts the rest
MARKOUT_ALERT_NAMES = 10


def last_mid(price_sources: Optional[List[PriceSource]], at_ms: int) -> Optional[float]:
    """The mid of the last quote at or before at_ms, or a trade's price where there is no bid and ask."""
    quotes = [ps for ps in price_sources or [] if ps.start_ms <= at_ms]
    if not quotes:
        return None
    quote = max(quotes, key=lambda ps: ps.start_ms)
    if quote.bid and quote.ask and quote.bid > 0 and quote.ask > 0:
        return (quote.bid + quote.ask) / 2
    return quote.close or quote.open or None


@dataclass
class PendingFill:
    """A fill waiting for its horizon."""
    hotkey: str
    trade_pair: TradePair
    fill_ms: int  # when it filled
    side: int  # 1 bought, -1 sold
    ref_mid: float  # the mid of the quote it was priced on
    notional: float  # USD


@dataclass
class _Cluster:
    """An account's fills, each at most MARKOUT_MERGE_MS after the one before. fills counts those with a markout."""
    first_ms: int
    last_ms: int
    markout: float = 0.0
    fills: int = 0
    notional: float = 0.0


@dataclass(frozen=True)
class MarkoutScore:
    z: float
    clusters: int  # merged fills
    fills: int
    markout_usd: float  # the sum of the markouts
    notional_usd: float
    window_ms: int  # the window it is taken over


class MarkoutTracker:
    """An account's markouts summed by the hour over the window, so the score needs no per-fill history. mid_at(trade
    pair, ms) gives our own mid at a time; it is called outside the lock, as process_due's off_ms_of is. With a
    log_dir, every fill scored is appended to the markout log there."""

    def __init__(self, mid_at: Callable[[TradePair, int], Optional[float]], log_dir: Optional[str] = None):
        self._mid_at = mid_at
        self._log_dir = log_dir
        self._lock = threading.Lock()
        self._pending: List[PendingFill] = []
        self._open: Dict[str, _Cluster] = {}  # the cluster each account is still adding to
        # hotkey -> hour start -> [clusters, fills, sum of markouts, sum of their squares, notional]
        self._hours: Dict[str, Dict[int, List[float]]] = {}
        # When each account's score last restarted (an admin turned its speed bump off): no fill before counts
        self._reset_ms: Dict[str, int] = {}
        # hotkey -> IP -> the last hour a request of the account came from it, over the longest window
        self._ips: Dict[str, Dict[str, int]] = {}
        # The accounts Slack has heard reached MARKOUT_ALERT_Z, until they fall back below it
        self._alerted: Set[str] = set()
        self._dirty = False

    def record_fill(self, hotkey: str, trade_pair: TradePair, fill_ms: int, side: int, ref_mid: float,
                    notional: float) -> None:
        with self._lock:
            if fill_ms > self._reset_ms.get(hotkey, 0):
                self._pending.append(PendingFill(hotkey, trade_pair, fill_ms, side, ref_mid, notional))

    def process_due(self, now_ms: int, off_ms_of: Callable[[str], Optional[int]]) -> Set[str]:
        """Score the fills whose horizon has passed and close every cluster no later fill can join. Returns the
        hotkeys whose score took a cluster. off_ms_of(hotkey) is when the account's speed bump was turned off, if it
        is off: its score restarts from then."""
        ready_ms = now_ms - ValiConfig.MARKOUT_HORIZON_MS - SETTLE_MS  # fills up to this are due
        with self._lock:
            due = [fill for fill in self._pending if fill.fill_ms <= ready_ms]
            if due:
                self._pending = [fill for fill in self._pending if fill.fill_ms > ready_ms]
            hotkeys = {fill.hotkey for fill in due} | set(self._open)
        if not hotkeys:
            return set()
        off_ms = {hotkey: off_ms_of(hotkey) for hotkey in hotkeys}
        # A fill without a usable mid adds no markout, but still joins the fills around it into one
        scored = [(fill, *self._markout(fill)) for fill in sorted(due, key=lambda fill: fill.fill_ms)]
        if scored and self._log_dir:
            try:
                append_markout_log(self._log_dir, scored)
            except Exception as e:
                logger.error(f"[MARKOUT] Could not log {len(scored)} fills: {e}")

        touched = set()
        with self._lock:
            for hotkey, restart_ms in off_ms.items():
                if restart_ms is not None and restart_ms > self._reset_ms.get(hotkey, 0):
                    self._reset_ms[hotkey] = restart_ms
                    self._hours.pop(hotkey, None)
                    self._open.pop(hotkey, None)
                    self._alerted.discard(hotkey)
                    self._dirty = True
            for fill, _, markout in scored:
                if fill.fill_ms <= self._reset_ms.get(fill.hotkey, 0):
                    continue
                cluster = self._open.get(fill.hotkey)
                if cluster is not None and fill.fill_ms - cluster.last_ms > ValiConfig.MARKOUT_MERGE_MS:
                    self._close(fill.hotkey)
                    touched.add(fill.hotkey)
                    cluster = None
                if cluster is None:
                    cluster = self._open[fill.hotkey] = _Cluster(fill.fill_ms, fill.fill_ms)
                cluster.last_ms = max(cluster.last_ms, fill.fill_ms)
                if markout is not None:
                    cluster.markout += markout
                    cluster.fills += 1
                    cluster.notional += fill.notional
            # A fill that could still join a cluster filled by last_ms + merge, and is due once that is
            for hotkey, cluster in list(self._open.items()):
                if cluster.last_ms + ValiConfig.MARKOUT_MERGE_MS <= ready_ms:
                    self._close(hotkey)
                    touched.add(hotkey)
            self._prune(now_ms, touched)
        return touched

    def _markout(self, fill: PendingFill) -> Tuple[Optional[float], Optional[float]]:
        """Our mid at the fill's horizon, and its markout: side x (that mid - the mid it was priced on) / the latter x
        notional. Both None without a usable mid, the markout None too where the mid moved over MARKOUT_MAX_MOVE."""
        try:
            mid = self._mid_at(fill.trade_pair, fill.fill_ms + ValiConfig.MARKOUT_HORIZON_MS)
        except Exception as e:
            logger.warning(f"[MARKOUT] No mid for {fill.trade_pair.trade_pair_id} at the horizon of a fill of "
                           f"{fill.hotkey}: {e}")
            return None, None
        # A price that is not a number (NaN, inf) would make the sums, and the saved scores, unusable
        if not mid or not math.isfinite(mid) or mid <= 0:
            return None, None
        if (not math.isfinite(fill.ref_mid) or fill.ref_mid <= 0
                or abs(mid / fill.ref_mid - 1) > ValiConfig.MARKOUT_MAX_MOVE):
            return mid, None
        markout = fill.side * (mid - fill.ref_mid) / fill.ref_mid * fill.notional
        return mid, markout if math.isfinite(markout) else None

    def _close(self, hotkey: str) -> None:
        """Add the account's open cluster to its hour, unless none of its fills had a markout. Caller holds _lock."""
        cluster = self._open.pop(hotkey)
        if not cluster.fills:
            return
        hour = cluster.first_ms - cluster.first_ms % HOUR_MS
        sums = self._hours.setdefault(hotkey, {}).setdefault(hour, [0, 0, 0.0, 0.0, 0.0])
        sums[0] += 1
        sums[1] += cluster.fills
        sums[2] += cluster.markout
        sums[3] += cluster.markout ** 2
        sums[4] += cluster.notional
        self._dirty = True

    def _prune(self, now_ms: int, hotkeys) -> None:
        """Drop the hours and the IPs that have left the longest window. An account left with no score is no longer
        one Slack heard reached MARKOUT_ALERT_Z. Caller holds _lock."""
        start_ms = now_ms - max(ValiConfig.MARKOUT_WINDOWS_MS)
        for hotkey in list(hotkeys):
            hours = self._hours.get(hotkey)
            if hours is not None:
                for hour in [hour for hour in hours if hour + HOUR_MS <= start_ms]:
                    del hours[hour]
                    self._dirty = True
                if not hours:
                    del self._hours[hotkey]
                    self._alerted.discard(hotkey)
            ips = self._ips.get(hotkey)
            if ips is not None:
                for ip in [ip for ip, hour in ips.items() if hour + HOUR_MS <= start_ms]:
                    del ips[ip]
                    self._dirty = True
                if not ips:
                    del self._ips[hotkey]

    def score(self, hotkey: str, now_ms: int, window_ms: Optional[int] = None) -> MarkoutScore:
        """The account's score over window_ms (by default the shortest of MARKOUT_WINDOWS_MS), from its closed
        clusters."""
        window_ms = min(ValiConfig.MARKOUT_WINDOWS_MS) if window_ms is None else window_ms
        start_ms = now_ms - window_ms
        with self._lock:
            rows = [list(sums) for hour, sums in self._hours.get(hotkey, {}).items() if hour + HOUR_MS > start_ms]
        clusters, fills, total, squares, notional = [sum(column) for column in zip(*rows)] if rows else [0] * 5
        z = total / math.sqrt(squares) if squares > 0 else 0.0
        return MarkoutScore(z, int(clusters), int(fills), float(total), float(notional), window_ms)

    def highest_score(self, hotkey: str, now_ms: int) -> MarkoutScore:
        """The account's highest score over MARKOUT_WINDOWS_MS."""
        return max((self.score(hotkey, now_ms, window_ms) for window_ms in ValiConfig.MARKOUT_WINDOWS_MS),
                   key=lambda score: score.z)

    def reset_ms_of(self, hotkey: str) -> int:
        """When the account's score last restarted, 0 if never: only its fills after then count."""
        with self._lock:
            return self._reset_ms.get(hotkey, 0)

    def reached_alert(self, hotkey: str, z: float) -> bool:
        """Whether the account's score z has just reached MARKOUT_ALERT_Z: true once, then not until it has fallen
        below it or the score restarted."""
        with self._lock:
            if z < ValiConfig.MARKOUT_ALERT_Z:
                if hotkey in self._alerted:
                    self._alerted.discard(hotkey)
                    self._dirty = True
                return False
            if hotkey in self._alerted:
                return False
            self._alerted.add(hotkey)
            self._dirty = True
            return True

    def note_request_ip(self, hotkey: str, ip: str, ms: int) -> None:
        """Note that a request of the account came from ip at ms (kept to the hour). The account keeps its
        MAX_IPS_PER_ACCOUNT most recent IPs."""
        hour = ms - ms % HOUR_MS
        with self._lock:
            ips = self._ips.setdefault(hotkey, {})
            if ips.get(ip, -1) < hour:
                ips[ip] = hour
                if len(ips) > MAX_IPS_PER_ACCOUNT:
                    del ips[min(ips, key=ips.get)]
                self._dirty = True

    def shared_ips(self, hotkey: str, since_ms: int) -> Dict[str, List[str]]:
        """Each IP the account's requests came from since since_ms (to the hour), with the other accounts whose
        requests came from it since then."""
        with self._lock:
            mine = [ip for ip, hour in self._ips.get(hotkey, {}).items() if hour + HOUR_MS > since_ms]
            return {ip: sorted(other for other, ips in self._ips.items()
                               if other != hotkey and ip in ips and ips[ip] + HOUR_MS > since_ms)
                    for ip in mine}

    def snapshot_if_changed(self, now_ms: int) -> Optional[dict]:
        """The scores to save, with the IPs and the accounts alerted, if they changed since the last snapshot."""
        with self._lock:
            self._prune(now_ms, set(self._hours) | set(self._ips))
            if not self._dirty:
                return None
            self._dirty = False
            return {
                "hours": {hotkey: {str(hour): list(sums) for hour, sums in hours.items()}
                          for hotkey, hours in self._hours.items()},
                "reset_ms": dict(self._reset_ms),
                "ips": {hotkey: dict(ips) for hotkey, ips in self._ips.items()},
                "alerted": sorted(self._alerted),
            }

    def mark_unsaved(self) -> None:
        """The last snapshot could not be saved: the next is taken even if nothing changed since."""
        with self._lock:
            self._dirty = True

    def load(self, data: dict) -> None:
        """Take saved scores, as snapshot_if_changed gave them."""
        hours = {hotkey: {int(hour): [int(sums[0]), int(sums[1]), float(sums[2]), float(sums[3]), float(sums[4])]
                          for hour, sums in by_hour.items()}
                 for hotkey, by_hour in (data.get("hours") or {}).items()}
        reset_ms = {hotkey: int(ms) for hotkey, ms in (data.get("reset_ms") or {}).items()}
        ips = {hotkey: {ip: int(hour) for ip, hour in by_ip.items()}
               for hotkey, by_ip in (data.get("ips") or {}).items()}
        alerted = set(data.get("alerted") or [])
        with self._lock:
            self._hours, self._reset_ms, self._ips, self._alerted = hours, reset_ms, ips, alerted


def append_markout_log(log_dir: str, scored: List[Tuple[PendingFill, Optional[float], Optional[float]]]) -> None:
    """Append each fill, with its mid at the horizon and its markout, to the markout log of its UTC day."""
    by_day: Dict[str, list] = {}
    for fill, mid, markout in scored:
        day = datetime.fromtimestamp(fill.fill_ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
        by_day.setdefault(day, []).append([fill.fill_ms, fill.hotkey, fill.trade_pair.trade_pair_id, fill.side,
                                           fill.ref_mid, "" if mid is None else mid, fill.notional,
                                           "" if markout is None else markout])
    os.makedirs(log_dir, exist_ok=True)
    for day, rows in by_day.items():
        path = os.path.join(log_dir, f"{day}.csv")
        is_new = not os.path.exists(path)
        with open(path, "a", newline="") as f:
            writer = csv.writer(f)
            if is_new:
                writer.writerow(MARKOUT_LOG_COLUMNS)
            writer.writerows(rows)
