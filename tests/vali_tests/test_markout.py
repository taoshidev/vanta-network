"""
The markout score: each fill a trader's request makes marked to our own mid 3s later, fills up to 3s apart merged,
Z = sum / sqrt(sum of squares) over 7 days and over 30. At 5 in either the mothership turns the account's speed bump
on; after an admin turns it off the score starts again. Slack hears of each speed bump it turns on and of each score
reaching 3, with the accounts on the same IPs and coldkey, and every fill scored goes to the day's markout log.
"""
import csv
import os
import shutil
import tempfile
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from shared_objects.rpc.rpc_server_base import RPCServerBase
from shared_objects.rpc.server_registry import ServerRegistry
from tests.vali_tests.base_objects.test_base import TestBase
from vali_objects.enums.miner_bucket_enum import MinerBucket
from vali_objects.miner_account.markout import (HOUR_MS, MARKOUT_ALERT_RETRIES, MARKOUT_LOG_COLUMNS,
                                                MAX_IPS_PER_ACCOUNT, SETTLE_MS, MarkoutTracker, last_mid)
from vali_objects.miner_account.miner_account_manager import MinerAccountManager
from vali_objects.miner_account.miner_account_server import MinerAccountServer
from vali_objects.miner_account.speed_bump import SpeedBump
from vali_objects.utils.vali_bkp_utils import ValiBkpUtils
from vali_objects.vali_config import RPCConnectionMode, TradePair, ValiConfig
from vali_objects.vali_dataclasses.price_source import PriceSource

MINER = "miner_hotkey"
OTHER = "other_hotkey"
HL_SUBACCOUNT = "entity_hotkey_2"
T = 1_700_000_000_000
HORIZON = ValiConfig.MARKOUT_HORIZON_MS
DUE = HORIZON + SETTLE_MS  # a fill is scored this long after it
CLOSED = DUE + ValiConfig.MARKOUT_MERGE_MS  # and its cluster closes this long after its last fill
SPACED = 10_000  # fills this far apart are clusters of their own
# Priced at 128 with the mid at 129 three seconds later, a $1,280 buy marks out at exactly +$10
REF, UP, DOWN, NOTIONAL = 128.0, 129.0, 127.0, 1280.0
MONTH = max(ValiConfig.MARKOUT_WINDOWS_MS)


def log_rows(log_dir, ms):
    """The rows of the markout log of ms's day."""
    day = datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
    with open(os.path.join(log_dir, f"{day}.csv"), newline="") as f:
        return list(csv.reader(f))


class MidsMixin:
    """Our mid at each fill's horizon, set by the test."""

    def setUp(self):
        super().setUp()
        self.mids = {}

    def mid_at(self, trade_pair, at_ms):
        return self.mids.get((trade_pair.trade_pair_id, at_ms))

    def fill(self, record, fill_ms, side=1, mid=UP, trade_pair=TradePair.BTCUSDC, hotkey=MINER, notional=NOTIONAL):
        self.mids[(trade_pair.trade_pair_id, fill_ms + HORIZON)] = mid
        record(hotkey, trade_pair, fill_ms, side, REF, notional)


class TestLastMid(TestBase):

    def test_the_mid_is_the_last_quote_at_or_before_the_time(self):
        quotes = [PriceSource(start_ms=T - 2000, bid=99.0, ask=101.0), PriceSource(start_ms=T, bid=101.0, ask=103.0),
                  PriceSource(start_ms=T + 1, bid=200.0, ask=202.0)]
        self.assertEqual(last_mid(quotes, T), 102.0)
        # A trade carries no bid and ask: its price
        self.assertEqual(last_mid([PriceSource(start_ms=T, close=50.0, bid=0.0, ask=0.0)], T), 50.0)
        self.assertIsNone(last_mid([], T))
        self.assertIsNone(last_mid([PriceSource(start_ms=T + 1, bid=1.0, ask=2.0)], T))


class TestMarkoutTracker(MidsMixin, TestBase):

    def setUp(self):
        super().setUp()
        self.tracker = MarkoutTracker(self.mid_at)
        self.off_ms = None  # when the speed bump was turned off, if it is off

    def process(self, now_ms):
        return self.tracker.process_due(now_ms, lambda hotkey: self.off_ms)

    def test_a_markout_is_the_move_its_way_times_the_size(self):
        self.fill(self.tracker.record_fill, T, side=1, mid=UP)
        self.fill(self.tracker.record_fill, T + SPACED, side=-1, mid=UP)
        self.fill(self.tracker.record_fill, T + 2 * SPACED, side=-1, mid=DOWN, notional=2 * NOTIONAL)
        self.assertEqual(self.process(T + 2 * SPACED + CLOSED), {MINER})

        score = self.tracker.score(MINER, T + 2 * SPACED + CLOSED)
        self.assertEqual((score.clusters, score.fills, score.markout_usd, score.notional_usd), (3, 3, 20.0, 5120.0))
        self.assertAlmostEqual(score.z, 20 / (100 + 100 + 400) ** 0.5)

    def test_a_fill_waits_for_its_horizon_and_the_quotes_stamped_before_it(self):
        mid_at = MagicMock(return_value=UP)
        tracker = MarkoutTracker(mid_at)
        tracker.record_fill(MINER, TradePair.BTCUSDC, T, 1, REF, NOTIONAL)
        tracker.process_due(T + DUE - 1, lambda hotkey: None)
        mid_at.assert_not_called()
        tracker.process_due(T + DUE, lambda hotkey: None)
        mid_at.assert_called_once_with(TradePair.BTCUSDC, T + HORIZON)

    def test_fills_up_to_3s_apart_count_as_one_whatever_the_pair(self):
        for offset, trade_pair in ((0, TradePair.BTCUSDC), (3000, TradePair.ETHUSDC), (6000, TradePair.BTCUSDC)):
            self.fill(self.tracker.record_fill, T + offset, trade_pair=trade_pair)
        self.fill(self.tracker.record_fill, T + 9001)
        # The chain can still grow until every fill that could join it is due
        self.assertEqual(self.process(T + 6000 + CLOSED - 1), set())
        self.assertEqual(self.process(T + 6000 + CLOSED), {MINER})
        score = self.tracker.score(MINER, T + 6000 + CLOSED)
        self.assertEqual((score.clusters, score.fills, score.markout_usd), (1, 3, 30.0))

        self.process(T + 9001 + CLOSED)
        score = self.tracker.score(MINER, T + 9001 + CLOSED)
        self.assertEqual((score.clusters, score.fills), (2, 4))
        self.assertAlmostEqual(score.z, 40 / (30 ** 2 + 10 ** 2) ** 0.5)

    def test_25_clusters_all_marking_out_the_same_way_score_5(self):
        for i in range(25):
            self.fill(self.tracker.record_fill, T + i * SPACED, side=1 if i % 2 else -1, mid=UP if i % 2 else DOWN)
        now_ms = T + 24 * SPACED + CLOSED
        self.process(now_ms)
        self.assertEqual(self.tracker.score(MINER, now_ms).z, 5.0)
        self.assertEqual(self.tracker.score(OTHER, now_ms).z, 0.0)

    def test_a_fill_without_a_usable_mid_is_left_out(self):
        self.fill(self.tracker.record_fill, T, mid=None)
        self.fill(self.tracker.record_fill, T + SPACED, mid=REF * 1.03)  # moved more than 2%: bad data
        tracker = MarkoutTracker(MagicMock(side_effect=RuntimeError("no feed")))
        tracker.record_fill(MINER, TradePair.BTCUSDC, T, 1, REF, NOTIONAL)
        for each in (self.tracker, tracker):
            each.process_due(T + SPACED + CLOSED, lambda hotkey: None)
            self.assertEqual(each.score(MINER, T + SPACED + CLOSED).clusters, 0)

    def test_a_price_that_is_not_a_number_is_left_out(self):
        # It would make the sums, and the saved scores, unusable
        self.fill(self.tracker.record_fill, T, mid=float("nan"))
        self.tracker.record_fill(MINER, TradePair.BTCUSDC, T + SPACED, 1, float("nan"), NOTIONAL)
        self.mids[(TradePair.BTCUSDC.trade_pair_id, T + SPACED + HORIZON)] = UP
        self.process(T + SPACED + CLOSED)
        self.assertEqual(self.tracker.score(MINER, T + SPACED + CLOSED).clusters, 0)

    def test_a_fill_left_out_still_joins_the_fills_around_it(self):
        self.fill(self.tracker.record_fill, T)
        self.fill(self.tracker.record_fill, T + 2000, mid=None)
        self.fill(self.tracker.record_fill, T + 4000)
        self.process(T + 4000 + CLOSED)
        score = self.tracker.score(MINER, T + 4000 + CLOSED)
        self.assertEqual((score.clusters, score.fills, score.markout_usd), (1, 2, 20.0))

    def test_the_score_covers_the_last_7_days_and_the_last_30(self):
        self.fill(self.tracker.record_fill, T)
        self.process(T + CLOSED)
        week, month = ValiConfig.MARKOUT_WINDOWS_MS
        self.assertEqual(self.tracker.score(MINER, T + week - 1, week).clusters, 1)
        # Kept by the hour: the cluster's hour has left the week, not the month
        hour_end = T - T % 3_600_000 + 3_600_000
        self.assertEqual(self.tracker.score(MINER, hour_end + week, week).clusters, 0)
        self.assertEqual(self.tracker.score(MINER, hour_end + week, month).clusters, 1)
        self.assertEqual(self.tracker.score(MINER, hour_end + month, month).clusters, 0)
        # Nor is it pruned before it leaves the month
        self.process(hour_end + week)
        self.assertEqual(self.tracker.score(MINER, hour_end + week, month).clusters, 1)

    def test_turning_the_speed_bump_off_restarts_the_score(self):
        for i in range(3):
            self.fill(self.tracker.record_fill, T + i * SPACED)
        self.process(T + 2 * SPACED + CLOSED)
        self.assertEqual(self.tracker.score(MINER, T + 2 * SPACED + CLOSED).clusters, 3)

        # A fill made before an admin turns it off, scored after: it does not count either
        before_off_ms = T + 3 * SPACED
        self.fill(self.tracker.record_fill, before_off_ms)
        self.off_ms = before_off_ms + 1
        self.fill(self.tracker.record_fill, self.off_ms + 1)
        self.process(self.off_ms + 1 + CLOSED)
        score = self.tracker.score(MINER, self.off_ms + 1 + CLOSED)
        self.assertEqual((score.clusters, score.fills), (1, 1))

        # The same off is not a new restart, saved or not
        saved = self.tracker.snapshot_if_changed(self.off_ms + 1 + CLOSED)
        reloaded = MarkoutTracker(self.mid_at)
        reloaded.load(saved)
        for tracker in (self.tracker, reloaded):
            self.fill(tracker.record_fill, self.off_ms + SPACED)
            tracker.process_due(self.off_ms + SPACED + CLOSED, lambda hotkey: self.off_ms)
            self.assertEqual(tracker.score(MINER, self.off_ms + SPACED + CLOSED).clusters, 2)

    def test_scores_survive_a_save_and_load(self):
        for i in range(3):
            self.fill(self.tracker.record_fill, T + i * SPACED, hotkey=MINER if i else OTHER)
        now_ms = T + 2 * SPACED + CLOSED
        self.process(now_ms)
        saved = self.tracker.snapshot_if_changed(now_ms)
        self.assertIsNone(self.tracker.snapshot_if_changed(now_ms))

        reloaded = MarkoutTracker(self.mid_at)
        reloaded.load(saved)
        for hotkey in (MINER, OTHER):
            self.assertEqual(reloaded.score(hotkey, now_ms), self.tracker.score(hotkey, now_ms))

    def test_every_fill_scored_goes_to_the_log_of_its_day(self):
        log_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, log_dir, ignore_errors=True)
        tracker = MarkoutTracker(self.mid_at, log_dir=log_dir)
        self.fill(tracker.record_fill, T, side=1, mid=UP)
        self.fill(tracker.record_fill, T + SPACED, side=-1, mid=131.0)  # moved over 2%: no markout
        tracker.record_fill(MINER, TradePair.ETHUSDC, T + 2 * SPACED, 1, REF, NOTIONAL)  # no mid at all
        tracker.process_due(T + 2 * SPACED + DUE, lambda hotkey: None)
        self.fill(tracker.record_fill, T + 3 * SPACED, side=-1, mid=DOWN)
        tracker.process_due(T + 3 * SPACED + DUE, lambda hotkey: None)

        self.assertEqual(log_rows(log_dir, T), [
            list(MARKOUT_LOG_COLUMNS),
            [str(T), MINER, "BTCUSDC", "1", "128.0", "129.0", "1280.0", "10.0"],
            [str(T + SPACED), MINER, "BTCUSDC", "-1", "128.0", "131.0", "1280.0", ""],
            [str(T + 2 * SPACED), MINER, "ETHUSDC", "1", "128.0", "", "1280.0", ""],
            [str(T + 3 * SPACED), MINER, "BTCUSDC", "-1", "128.0", "127.0", "1280.0", "10.0"],
        ])

    def test_the_ips_an_account_sends_from_name_the_others_on_them(self):
        tracker = self.tracker
        for hotkey, ip in ((MINER, "1.1.1.1"), (OTHER, "1.1.1.1"), (MINER, "2.2.2.2"), (OTHER, "3.3.3.3")):
            tracker.note_request_ip(hotkey, ip, T)
        self.assertEqual(tracker.shared_ips(MINER, T), {"1.1.1.1": [OTHER], "2.2.2.2": []})

        # Kept over the longest window, to the hour, and saved with the scores
        later_ms = T + MONTH + HOUR_MS
        tracker.note_request_ip(MINER, "2.2.2.2", later_ms)
        self.assertEqual(tracker.shared_ips(MINER, later_ms - MONTH), {"2.2.2.2": []})
        reloaded = MarkoutTracker(self.mid_at)
        reloaded.load(tracker.snapshot_if_changed(later_ms))
        self.assertEqual(reloaded.shared_ips(MINER, 0), {"2.2.2.2": []})
        self.assertEqual(reloaded.shared_ips(OTHER, 0), {})

    def test_an_account_keeps_its_most_recent_ips(self):
        # Its requests cannot grow the IPs kept without end
        for i in range(MAX_IPS_PER_ACCOUNT + 5):
            self.tracker.note_request_ip(MINER, f"10.0.0.{i}", T + i * HOUR_MS)
        self.assertEqual(sorted(self.tracker.shared_ips(MINER, 0)),
                         sorted(f"10.0.0.{i}" for i in range(5, MAX_IPS_PER_ACCOUNT + 5)))

    def test_an_account_reaches_the_alert_once_until_it_falls_back_below(self):
        tracker = self.tracker
        self.assertFalse(tracker.reached_alert(MINER, 2.9))
        self.assertTrue(tracker.reached_alert(MINER, 3.0))
        self.assertFalse(tracker.reached_alert(MINER, 4.5))
        self.assertFalse(tracker.reached_alert(MINER, 2.9))
        self.assertTrue(tracker.reached_alert(MINER, 3.1))
        reloaded = MarkoutTracker(self.mid_at)
        reloaded.load(tracker.snapshot_if_changed(T))
        self.assertFalse(reloaded.reached_alert(MINER, 3.2))

    def test_a_restarted_score_can_reach_the_alert_again(self):
        self.fill(self.tracker.record_fill, T)
        self.process(T + CLOSED)
        self.assertTrue(self.tracker.reached_alert(MINER, 3.0))
        # An admin turns the speed bump off: the score restarts with the account's next fill
        self.off_ms = T + CLOSED
        self.fill(self.tracker.record_fill, self.off_ms + SPACED)
        self.process(self.off_ms + SPACED + DUE)
        self.assertTrue(self.tracker.reached_alert(MINER, 3.0))

    def test_a_score_whose_fills_all_left_the_window_can_reach_the_alert_again(self):
        self.fill(self.tracker.record_fill, T)
        self.process(T + CLOSED)
        self.assertTrue(self.tracker.reached_alert(MINER, 3.0))
        later_ms = T + MONTH + HOUR_MS
        self.tracker.snapshot_if_changed(later_ms)
        self.assertEqual(self.tracker.score(MINER, later_ms, MONTH).clusters, 0)
        self.assertTrue(self.tracker.reached_alert(MINER, 3.0))


class TestMarkoutsOnTheMothership(MidsMixin, TestBase):

    def setUp(self):
        super().setUp()
        self.manager = self.new_manager()
        self.remove_scores_file()
        self.addCleanup(self.remove_scores_file)
        self.addCleanup(shutil.rmtree, self.manager.MARKOUT_LOG_DIR, ignore_errors=True)
        self.manager.sync_miner_account_sizes_data({})
        for hotkey in (MINER, OTHER):
            self.manager.set_miner_account_size(hotkey, 300.0, T - 1)
        self.manager.get_or_create(HL_SUBACCOUNT).hl_address = "0xabc"
        self.assertTrue(self.manager.start_markouts(mid_at=self.mid_at))

    def new_manager(self):
        manager = MinerAccountManager(running_unit_tests=True, connection_mode=RPCConnectionMode.LOCAL)
        manager.is_mothership = True
        manager._broadcast_to_validators = MagicMock()
        return manager

    def remove_scores_file(self):
        if os.path.exists(self.manager.MARKOUT_SCORES_FILE):
            os.remove(self.manager.MARKOUT_SCORES_FILE)

    def trade(self, count, start_ms, hotkey=MINER):
        """count fills marking out +$10 each, far enough apart to be clusters of their own; returns when the last
        has closed."""
        for i in range(count):
            self.fill(self.manager.record_markout_fill, start_ms + i * SPACED, hotkey=hotkey)
        return start_ms + (count - 1) * SPACED + CLOSED

    def test_a_score_of_5_turns_the_speed_bump_on(self):
        now_ms = self.trade(24, T)
        self.assertEqual(self.manager.process_markouts(now_ms), [])
        self.assertFalse(self.manager.accounts[MINER].speed_bump_on)

        now_ms = self.trade(1, now_ms)
        self.assertEqual(self.manager.process_markouts(now_ms), [MINER])
        self.assertEqual(self.manager.accounts[MINER].speed_bump, SpeedBump(True, now_ms, "markout"))
        self.assertEqual(self.manager._broadcast_to_validators.call_args.kwargs["broadcast_name"], "SpeedBumps")
        self.assertFalse(self.manager.accounts[OTHER].speed_bump_on)

        # Already on: nothing more
        self.manager._broadcast_to_validators.reset_mock()
        self.assertEqual(self.manager.process_markouts(self.trade(1, now_ms)), [])
        self.manager._broadcast_to_validators.assert_not_called()

    def test_after_an_admin_turns_it_off_the_score_starts_again(self):
        now_ms = self.trade(25, T)
        self.manager.process_markouts(now_ms)
        off_ms = now_ms + 1000
        self.manager.set_speed_bump(MINER, False, "admin", now_ms=off_ms)

        now_ms = self.trade(24, off_ms + 1)
        self.assertEqual(self.manager.process_markouts(now_ms), [])
        self.assertFalse(self.manager.accounts[MINER].speed_bump_on)
        self.assertEqual(self.manager._markouts.score(MINER, now_ms).clusters, 24)

        now_ms = self.trade(1, now_ms)
        self.assertEqual(self.manager.process_markouts(now_ms), [MINER])
        self.assertEqual(self.manager.accounts[MINER].speed_bump.source, "markout")

    def test_a_score_of_5_over_30_days_turns_it_on_too(self):
        # One fill a day: no week holds more than 8 of them, so no week's score reaches 5
        day = ValiConfig.DAILY_MS
        for i in range(25):
            self.fill(self.manager.record_markout_fill, T + i * day)
        now_ms = T + 24 * day + CLOSED
        self.assertEqual(self.manager.process_markouts(now_ms), [MINER])
        week, month = ValiConfig.MARKOUT_WINDOWS_MS
        self.assertLess(self.manager._markouts.score(MINER, now_ms, week).z, ValiConfig.MARKOUT_SPEED_BUMP_Z)
        self.assertEqual(self.manager._markouts.score(MINER, now_ms, month).z, 5.0)
        self.assertEqual(self.manager.accounts[MINER].speed_bump, SpeedBump(True, now_ms, "markout"))

    def test_an_admin_turning_it_off_while_fills_are_scored_is_not_undone(self):
        now_ms = self.trade(25, T)
        self.assertEqual(self.manager.process_markouts(now_ms), [MINER])

        # The next pass reads the speed bump on, then fetches its mids while the admin turns it off
        later_ms = self.trade(1, now_ms)
        off_ms = later_ms - 1
        mid_at = self.manager._markouts._mid_at

        def admin_turns_it_off_meanwhile(trade_pair, at_ms):
            self.manager.set_speed_bump(MINER, False, "admin", now_ms=off_ms)
            return mid_at(trade_pair, at_ms)
        self.manager._markouts._mid_at = admin_turns_it_off_meanwhile
        self.assertEqual(self.manager.process_markouts(later_ms), [])
        self.assertEqual(self.manager.accounts[MINER].speed_bump, SpeedBump(False, off_ms, "admin"))

        # Its next fill restarts the score from the admin's off
        self.manager._markouts._mid_at = mid_at
        now_ms = self.trade(1, later_ms)
        self.assertEqual(self.manager.process_markouts(now_ms), [])
        self.assertEqual(self.manager._markouts.score(MINER, now_ms).clusters, 1)

    def test_scores_that_could_not_be_saved_are_saved_next_time(self):
        now_ms = self.trade(1, T)
        self.manager.process_markouts(now_ms)
        with patch.object(ValiBkpUtils, "write_file", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self.manager._save_markouts(self.manager._markouts, now_ms)
        self.manager._save_markouts(self.manager._markouts, now_ms)
        reloaded = self.new_manager()
        self.assertTrue(reloaded.start_markouts(mid_at=self.mid_at))
        self.assertEqual(reloaded._markouts.score(MINER, now_ms).clusters, 1)

    def test_slack_hears_once_when_a_score_reaches_3(self):
        slack = self.manager._markout_slack = MagicMock()
        now_ms = self.trade(8, T)  # sqrt(8): under 3
        self.manager.process_markouts(now_ms)
        slack.send_message.assert_not_called()

        now_ms = self.trade(1, now_ms)  # 3
        self.manager.process_markouts(now_ms)
        slack.send_message.assert_called_once()
        self.assertTrue(slack.send_message.call_args.args[0].startswith("Markout score reached 3\n"))
        self.assertEqual(slack.send_message.call_args.kwargs, {"level": "info", "bypass_cooldown": True})

        # Still 3 or more: not again
        now_ms = self.trade(3, now_ms)  # 120 / sqrt(1200)
        self.manager.process_markouts(now_ms)
        self.assertEqual(slack.send_message.call_count, 1)

        # Below 3, then 3 again: again
        for i in range(2):
            self.fill(self.manager.record_markout_fill, now_ms + i * SPACED, mid=DOWN)
        now_ms += SPACED + CLOSED  # 100 / sqrt(1400)
        self.manager.process_markouts(now_ms)
        self.assertEqual(slack.send_message.call_count, 1)
        self.manager.process_markouts(self.trade(2, now_ms))  # 120 / sqrt(1600)
        self.assertEqual(slack.send_message.call_count, 2)

    def test_slack_hears_when_a_score_turns_the_speed_bump_on(self):
        slack = self.manager._markout_slack = MagicMock()
        now_ms = self.trade(9, T)
        self.manager.process_markouts(now_ms)
        now_ms = self.trade(16, now_ms)
        self.assertEqual(self.manager.process_markouts(now_ms), [MINER])
        self.assertEqual(slack.send_message.call_count, 2)
        self.assertTrue(slack.send_message.call_args.args[0].startswith(
            "Speed bump turned on: markout score reached 5\n"))

        # On: nothing more, whatever the score
        self.manager.process_markouts(self.trade(5, now_ms))
        self.assertEqual(slack.send_message.call_count, 2)

    def test_an_alert_slack_did_not_take_is_tried_again(self):
        slack = self.manager._markout_slack = MagicMock()
        slack.send_message.side_effect = [False, RuntimeError("timed out"), True]
        with patch("vali_objects.miner_account.miner_account_manager.MARKOUT_ALERT_RETRY_S", 0):
            now_ms = self.trade(9, T)  # 3
            self.manager.process_markouts(now_ms)
            self.assertEqual(slack.send_message.call_count, 3)
            self.assertEqual(len({call.args[0] for call in slack.send_message.call_args_list}), 1)

            # At most MARKOUT_ALERT_RETRIES more times
            slack.send_message.reset_mock()
            slack.send_message.side_effect = None
            slack.send_message.return_value = False
            now_ms = self.trade(16, now_ms)  # 5: the speed bump turns on
            self.assertEqual(self.manager.process_markouts(now_ms), [MINER])
            self.assertEqual(slack.send_message.call_count, 1 + MARKOUT_ALERT_RETRIES)

            # Slack without a webhook would send nothing, so nothing is tried
            slack.send_message.reset_mock()
            slack.enabled = False
            self.manager._alert_markout(self.manager._markouts, MINER, self.manager.accounts.get(MINER), now_ms,
                                        speed_bump_on=False)
            slack.send_message.assert_not_called()

    def test_an_alert_says_who_the_account_is_and_who_shares_its_ips_and_coldkey(self):
        slack = self.manager._markout_slack = MagicMock()
        self.manager.accounts[MINER].miner_bucket = MinerBucket.MAINCOMP
        for hotkey, ip in ((MINER, "1.1.1.1"), (OTHER, "1.1.1.1"), (MINER, "2.2.2.2"), (OTHER, "3.3.3.3")):
            self.manager.note_request_ip(hotkey, ip, T)
        metagraph = self.manager._metagraph_client = MagicMock()
        metagraph.get_neurons.return_value = [SimpleNamespace(hotkey=MINER, coldkey="cold"), None,
                                              SimpleNamespace(hotkey="twin", coldkey="cold"),
                                              SimpleNamespace(hotkey=OTHER, coldkey="warm")]
        self.manager.process_markouts(self.trade(25, T))
        self.assertEqual(slack.send_message.call_args.args[0].split("\n"), [
            "Speed bump turned on: markout score reached 5",
            f"Account: {MINER} (miner, MAINCOMP)",
            "Score: 5.00 over 7 days, 5.00 over 30 days",
            f"Other accounts from IP 1.1.1.1: {OTHER}",
            "Other accounts from IP 2.2.2.2: none",
            "Other hotkeys under the same coldkey (cold): twin",
        ])

        # The metagraph out of reach: the alert still goes
        metagraph.get_neurons.side_effect = RuntimeError("down")
        self.manager.process_markouts(self.trade(9, T, hotkey=OTHER))
        lines = slack.send_message.call_args.args[0].split("\n")
        self.assertEqual(lines[1], f"Account: {OTHER} (miner, no bucket)")
        self.assertEqual(lines[-3:], [
            f"Other accounts from IP 1.1.1.1: {MINER}",
            "Other accounts from IP 3.3.3.3: none",
            "Could not read the coldkey from the metagraph: down",
        ])

    def test_only_the_ips_of_accounts_that_exist_are_kept(self):
        # A request sent for a subaccount never created is refused, and would grow the IPs kept without end
        self.manager.note_request_ip(MINER, "1.1.1.1", T)
        self.manager.note_request_ip(f"{MINER}_7", "1.1.1.1", T)
        self.assertEqual(self.manager._markouts.shared_ips(MINER, 0), {"1.1.1.1": []})

    def test_an_alert_on_a_subaccount_counts_the_other_subaccounts_of_its_entity(self):
        slack = self.manager._markout_slack = MagicMock()
        subaccount = "entity_hotkey_1"
        self.manager.get_or_create(subaccount)
        outsiders = [f"outsider{i:02d}" for i in range(11)]
        for hotkey in [subaccount, "entity_hotkey_3", "entity_hotkey_4", *outsiders]:
            self.manager.get_or_create(hotkey)
            self.manager.note_request_ip(hotkey, "9.9.9.9", T)
        self.manager._metagraph_client = MagicMock()
        self.manager._metagraph_client.get_neurons.return_value = [SimpleNamespace(hotkey="entity_hotkey",
                                                                                   coldkey="ecold")]
        self.manager.process_markouts(self.trade(9, T, hotkey=subaccount))
        lines = slack.send_message.call_args.args[0].split("\n")
        self.assertEqual(lines[1], f"Account: {subaccount} (subaccount of entity entity_hotkey, no bucket)")
        self.assertEqual(lines[-2:], [
            f"Other accounts from IP 9.9.9.9: {', '.join(outsiders[:10])} and 1 more; "
            "plus 2 subaccounts of the same entity",
            "Other hotkeys under the entity's coldkey (ecold): none",
        ])

    def test_the_mothership_logs_every_fill_it_scores(self):
        self.manager.process_markouts(self.trade(2, T))
        rows = log_rows(self.manager.MARKOUT_LOG_DIR, T)
        self.assertEqual([row[:2] for row in rows[1:]], [[str(T), MINER], [str(T + SPACED), MINER]])

    def test_an_hl_linked_subaccount_is_never_scored(self):
        now_ms = self.trade(30, T, hotkey=HL_SUBACCOUNT)
        self.assertEqual(self.manager.process_markouts(now_ms), [])
        self.assertEqual(self.manager._markouts.score(HL_SUBACCOUNT, now_ms).clusters, 0)
        self.assertIsNone(self.manager.accounts[HL_SUBACCOUNT].speed_bump)

    def test_only_the_mothership_keeps_a_score(self):
        peer = MinerAccountManager(running_unit_tests=True, connection_mode=RPCConnectionMode.LOCAL)
        self.assertFalse(peer.start_markouts(mid_at=self.mid_at))
        self.fill(peer.record_markout_fill, T)
        peer.note_request_ip(MINER, "1.1.1.1", T)
        self.assertEqual(peer.process_markouts(T + CLOSED), [])
        self.assertIsNone(peer._markouts)
        # Nor does the mothership start twice
        self.assertFalse(self.manager.start_markouts(mid_at=self.mid_at))

    def test_stopping_saves_the_scores_and_starting_takes_them_up(self):
        now_ms = self.trade(3, T)
        self.manager.process_markouts(now_ms)
        self.manager.stop_markouts(now_ms)
        self.assertIsNone(self.manager._markouts)
        self.fill(self.manager.record_markout_fill, now_ms)  # dropped while stopped

        for manager in (self.new_manager(), self.manager):
            self.assertTrue(manager.start_markouts(mid_at=self.mid_at))
            self.assertEqual(manager._markouts.score(MINER, now_ms).clusters, 3)

    def test_the_mid_comes_from_the_live_feeds_the_last_seconds_first(self):
        windows = self.manager._live_price_client = MagicMock()
        windows.get_ws_price_sources_in_window.return_value = [PriceSource(start_ms=T - 500, bid=100.0, ask=101.0)]
        self.assertEqual(self.manager._live_mid_at(TradePair.BTCUSDC, T), 100.5)
        windows.get_ws_price_sources_in_window.assert_called_once_with(TradePair.BTCUSDC, T - 5_000, T)

        # No quote in the last seconds: the last since WEBSOCKET_PRICE_MAX_AGE_MS before the fill, 3s before T
        windows.get_ws_price_sources_in_window.reset_mock()
        windows.get_ws_price_sources_in_window.side_effect = [[], [PriceSource(start_ms=T - 10_000, close=99.0)]]
        self.assertEqual(self.manager._live_mid_at(TradePair.BTCUSDC, T), 99.0)
        self.assertEqual([call.args for call in windows.get_ws_price_sources_in_window.call_args_list],
                         [(TradePair.BTCUSDC, T - 5_000, T), (TradePair.BTCUSDC, T - 11_000, T)])
        # None since then: the feed had stopped, so the mid at the horizon is not known and the fill is not scored
        windows.get_ws_price_sources_in_window.side_effect = [[], []]
        self.assertIsNone(self.manager._live_mid_at(TradePair.BTCUSDC, T))

    def test_the_account_server_starts_the_score_with_its_daemon(self):
        slack = MagicMock()
        with patch.object(ServerRegistry, "register"):
            server = MinerAccountServer(running_unit_tests=True, start_server=False, slack_notifier=slack,
                                        connection_mode=RPCConnectionMode.LOCAL)
        server._manager.is_mothership = True
        with patch.object(RPCServerBase, "start_daemon") as start_daemon:
            server.start_daemon()
        start_daemon.assert_called_once()
        self.assertIsNotNone(server._manager._markouts)
        self.assertIs(server._manager._markout_slack, slack)
        server.record_markout_fill(MINER, TradePair.BTCUSDC, T, 1, REF, NOTIONAL)
        self.assertEqual(len(server._manager._markouts._pending), 1)
        server._manager.get_or_create(MINER)
        server.note_request_ip(MINER, "1.1.1.1", T)
        self.assertEqual(server._manager._markouts.shared_ips(MINER, T), {"1.1.1.1": []})

        with patch.object(RPCServerBase, "stop_daemon") as stop_daemon:
            server.stop_daemon()
        stop_daemon.assert_called_once()
        self.assertIsNone(server._manager._markouts)
