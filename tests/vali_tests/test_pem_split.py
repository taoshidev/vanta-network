"""
The split of a standard account's gross weekly payout F with the permissionless entity miners it owes: its referral,
named at opening, is paid (pem_take - PEM_TERMINAL_SHARE) x F whoever relays; PEM_TERMINAL_SHARE x F goes to the relays
of the week's orders by the profit each one's orders realized, a part no relay earns being paid to no one; the trader
keeps at most its miner_share of F and, with a referral, at most (1 - pem_take) x F. Only active PEMs are paid. In the
weights each PEM's shares are owed emission, capped as a standard miner's, and a hotkey with payouts of its own as well
counts what it received against both pro rata.
"""
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from tests.vali_tests.base_objects.test_base import TestBase
from time_util.time_util import MS_IN_WEEK, TimeUtil
from vali_objects.enums.miner_bucket_enum import MinerBucket
from vali_objects.miner_account.standard_miner import StandardMinerAccount
from vali_objects.scoring.debt_based_scoring import DebtBasedScoring, PayoutSettlement
from vali_objects.scoring.weight_calculator_manager import WeightCalculatorManager
from vali_objects.vali_config import ValiConfig
from vali_objects.vali_dataclasses.ledger.debt.debt_ledger import DebtCheckpoint, DebtLedger

TRADER, OTHER_TRADER, LEGACY = "pem_trader", "pem_other_trader", "pem_legacy_miner"
REFERRAL, TERMINAL, OTHER_TERMINAL, CLOSED = "pem_referral", "pem_terminal", "pem_other_terminal", "pem_closed"
WEEK = ValiConfig.PEM_TERMINAL_SHARE_START_MS + 2 * MS_IN_WEEK
DAY_MS = 24 * 60 * 60 * 1000
TERMINAL_SHARE = ValiConfig.PEM_TERMINAL_SHARE
DUST = ValiConfig.CHALLENGE_PERIOD_MIN_WEIGHT


def order(realized_pnl, relay=None):
    return SimpleNamespace(realized_pnl=realized_pnl, relay_hotkey=relay)


def week(gross, orders=(), start_ms=WEEK, share=1.0):
    """A settlement of gross payout `gross`, the trader's share of it as its payout_penalized."""
    return PayoutSettlement(start_ms=start_ms, end_ms=start_ms + MS_IN_WEEK, balance=gross, unrealized_pnl=0.0,
                            payout_raw=gross, payout_penalized=gross * share, orders=list(orders))


def split(gross, orders=(), referral=None, takes=None, share=0.8):
    """One week of gross payout `gross` for TRADER at miner_share `share`: the trader's part and the PEMs' shares."""
    takes = {REFERRAL: 0.2, TERMINAL: 0.3, OTHER_TERMINAL: 0.25} if takes is None else takes
    settlements, shares = DebtBasedScoring.split_pem_shares(
        {TRADER: [week(gross, orders, share=share)]}, {TRADER: referral} if referral else {}, takes,
        miner_shares={TRADER: share})
    return round(settlements[TRADER][0].payout_penalized, 9), {
        pem: {start_ms: round(usd, 9) for start_ms, usd in by_week.items()} for pem, by_week in shares.items()}


class TestTheSplit(TestBase):

    def test_at_a_take_of_20_percent_the_trader_keeps_80_the_pem_15_and_the_relay_5(self):
        trader, shares = split(1000.0, [order(100.0, TERMINAL)], referral=REFERRAL)
        self.assertEqual((trader, shares), (800.0, {REFERRAL: {WEEK: 150.0}, TERMINAL: {WEEK: 50.0}}))
        # The referral relaying too is paid both
        trader, shares = split(1000.0, [order(100.0, REFERRAL)], referral=REFERRAL)
        self.assertEqual((trader, shares), (800.0, {REFERRAL: {WEEK: 200.0}}))

    def test_recomputing_across_the_rate_change_preserves_the_old_split(self):
        start = ValiConfig.PEM_TERMINAL_SHARE_START_MS
        self.assertEqual(TimeUtil.ms_at_start_of_week(start), start)
        previous = start - MS_IN_WEEK
        weeks = [week(1000.0, [order(100.0, TERMINAL)], start_ms=ms, share=0.8) for ms in (previous, start)]
        settlements, shares = DebtBasedScoring.split_pem_shares(
            {TRADER: weeks}, {TRADER: REFERRAL}, {REFERRAL: 0.2, TERMINAL: 0.3}, miner_shares={TRADER: 0.8})
        self.assertEqual([w.payout_penalized for w in settlements[TRADER]], [800.0, 800.0])
        self.assertAlmostEqual(shares[REFERRAL][previous], 190.0)
        self.assertAlmostEqual(shares[REFERRAL][start], 150.0)
        self.assertEqual(shares[TERMINAL], {previous: 10.0, start: 50.0})

    def test_one_terminal_earns_five_percent_across_different_referral_takes(self):
        settlements, shares = DebtBasedScoring.split_pem_shares(
            {trader: [week(1000.0, [order(100.0, TERMINAL)], share=0.8)] for trader in (TRADER, OTHER_TRADER)},
            {TRADER: REFERRAL, OTHER_TRADER: OTHER_TERMINAL}, {REFERRAL: 0.2, OTHER_TERMINAL: 0.3, TERMINAL: 0.4},
            miner_shares={TRADER: 0.8, OTHER_TRADER: 0.8})
        self.assertAlmostEqual(settlements[TRADER][0].payout_penalized, 800.0)
        self.assertAlmostEqual(settlements[OTHER_TRADER][0].payout_penalized, 700.0)
        self.assertAlmostEqual(shares[REFERRAL][WEEK], 150.0)
        self.assertAlmostEqual(shares[OTHER_TERMINAL][WEEK], 250.0)
        self.assertAlmostEqual(shares[TERMINAL][WEEK], 100.0)

    def test_the_relay_share_no_relay_earns_is_paid_to_no_one(self):
        for orders in ((), [order(100.0)]):
            with self.subTest(orders=orders):
                trader, shares = split(1000.0, orders, referral=REFERRAL)
                self.assertEqual((trader, shares), (800.0, {REFERRAL: {WEEK: 150.0}}))

    def test_a_higher_take_comes_out_of_the_traders_part(self):
        trader, shares = split(1000.0, [order(100.0, OTHER_TERMINAL)], referral=TERMINAL)  # TERMINAL's take is 0.3
        self.assertEqual((trader, shares), (700.0, {TERMINAL: {WEEK: 250.0}, OTHER_TERMINAL: {WEEK: 50.0}}))
        trader, shares = split(1000.0, [order(100.0, TERMINAL)], referral=REFERRAL, takes={REFERRAL: 1.0, TERMINAL: 0.2})
        self.assertEqual((trader, shares), (0.0, {REFERRAL: {WEEK: 950.0}, TERMINAL: {WEEK: 50.0}}))

    def test_with_no_referral_the_trader_keeps_its_miner_share_and_a_relay_is_paid_from_the_rest(self):
        trader, shares = split(1000.0, [order(50.0, TERMINAL), order(30.0, TERMINAL)])
        self.assertEqual((trader, shares), (800.0, {TERMINAL: {WEEK: 50.0}}))
        trader, shares = split(1000.0, [order(50.0)])
        self.assertEqual((trader, shares), (800.0, {}))

    def test_an_account_paid_its_whole_payout_pays_its_pems_out_of_it(self):
        # Opened before the miner share: the referral still caps the trader at 1 - pem_take
        trader, shares = split(1000.0, [order(100.0, TERMINAL)], referral=REFERRAL, share=1.0)
        self.assertEqual((trader, shares), (800.0, {REFERRAL: {WEEK: 150.0}, TERMINAL: {WEEK: 50.0}}))
        trader, shares = split(1000.0, referral=REFERRAL, share=1.0)
        self.assertEqual((trader, shares), (800.0, {REFERRAL: {WEEK: 150.0}}))
        trader, shares = split(1000.0, [order(100.0, TERMINAL)], share=1.0)
        self.assertEqual((trader, shares), (950.0, {TERMINAL: {WEEK: 50.0}}))

    def test_the_relay_share_follows_the_profit_each_relay_realized(self):
        orders = [order(300.0, TERMINAL), order(-100.0, TERMINAL), order(100.0, OTHER_TERMINAL), order(200.0)]
        trader, shares = split(1000.0, orders, referral=REFERRAL)
        # Profits 200 / 100 / 200 (direct): the relays take 2/5 and 1/5 of the 5%, the other 2/5 is paid to no one
        self.assertEqual(shares, {REFERRAL: {WEEK: 150.0}, TERMINAL: {WEEK: 20.0}, OTHER_TERMINAL: {WEEK: 10.0}})
        self.assertEqual(trader, 800.0)

    def test_a_relay_whose_orders_lost_on_balance_gets_nothing(self):
        trader, shares = split(1000.0, [order(-50.0, TERMINAL), order(10.0, TERMINAL), order(100.0, OTHER_TERMINAL)])
        self.assertEqual((trader, shares), (800.0, {OTHER_TERMINAL: {WEEK: 50.0}}))
        # No group in profit (the week paid on earlier gains): no relay is paid
        trader, shares = split(1000.0, [order(-50.0, TERMINAL), order(-10.0)])
        self.assertEqual((trader, shares), (800.0, {}))

    def test_an_inactive_pem_is_paid_nothing_and_the_trader_keeps_its_miner_share(self):
        trader, shares = split(1000.0, [order(100.0, CLOSED), order(100.0, TERMINAL)], referral=CLOSED)
        self.assertEqual((trader, shares), (800.0, {TERMINAL: {WEEK: 25.0}}))

    def test_a_week_with_no_payout_is_left_alone(self):
        trader, shares = split(0.0, [order(-100.0, TERMINAL)], referral=REFERRAL)
        self.assertEqual((trader, shares), (0.0, {}))

    def test_a_trader_relaying_for_itself_is_a_direct_order(self):
        settlements, shares = DebtBasedScoring.split_pem_shares(
            {TRADER: [week(1000.0, [order(100.0, TRADER), order(100.0, TERMINAL)])]}, {}, {TRADER: 0.2, TERMINAL: 0.2})
        self.assertEqual(set(shares), {TERMINAL})
        self.assertAlmostEqual(shares[TERMINAL][WEEK], 25.0)

    def test_the_settlements_given_are_not_changed_and_weeks_add_up_per_pem(self):
        first = week(1000.0, [order(10.0, TERMINAL)], share=0.8)
        second = week(2000.0, start_ms=WEEK + MS_IN_WEEK, share=0.8)
        settlements, shares = DebtBasedScoring.split_pem_shares(
            {TRADER: [first, second], OTHER_TRADER: [week(100.0, [order(5.0, TERMINAL)], share=0.8)]},
            {TRADER: TERMINAL}, {TERMINAL: 0.3}, miner_shares={TRADER: 0.8, OTHER_TRADER: 0.8})
        self.assertEqual((first.payout_penalized, second.payout_penalized), (800.0, 1600.0))
        self.assertAlmostEqual(shares[TERMINAL][WEEK], 250.0 + 50.0 + 5.0)
        self.assertAlmostEqual(shares[TERMINAL][WEEK + MS_IN_WEEK], 500.0)
        self.assertAlmostEqual(settlements[TRADER][1].payout_penalized, 1400.0)
        self.assertAlmostEqual(settlements[OTHER_TRADER][0].payout_penalized, 80.0)

    def test_the_breakdown_names_each_shares_trader_and_source(self):
        breakdown = {}
        DebtBasedScoring.split_pem_shares(
            {TRADER: [week(1000.0, [order(100.0, REFERRAL), order(100.0, TERMINAL)], share=0.8)],
             OTHER_TRADER: [week(100.0, [order(5.0, REFERRAL)], share=0.8)]},
            {TRADER: REFERRAL}, {REFERRAL: 0.2, TERMINAL: 0.3}, miner_shares={TRADER: 0.8, OTHER_TRADER: 0.8},
            breakdown=breakdown)
        self.assertEqual(set(breakdown), {REFERRAL, TERMINAL})
        self.assertEqual(set(breakdown[REFERRAL][WEEK]), {TRADER, OTHER_TRADER})
        trader = breakdown[REFERRAL][WEEK][TRADER]
        self.assertEqual({key: round(value, 9) for key, value in trader.items()},
                         {"gross_usd": 1000.0, "trader_usd": 800.0, "referral_usd": 150.0, "terminal_usd": 25.0})
        other = breakdown[REFERRAL][WEEK][OTHER_TRADER]
        self.assertEqual({key: round(value, 9) for key, value in other.items()},
                         {"gross_usd": 100.0, "trader_usd": 80.0, "referral_usd": 0.0, "terminal_usd": 5.0})
        self.assertAlmostEqual(breakdown[TERMINAL][WEEK][TRADER]["terminal_usd"], 25.0)


class TestPemSharesInTheWeights(TestBase):
    """_compute_miner_weights with a trader whose gross payout for the week that closed is 875: it keeps its 80%, 700;
    its referral (also the relay of half its profit) is owed 0.15 x 875 + 0.025 x 875 = 153.125."""

    E_DAILY = 10_000.0
    PEM_OWED = (0.2 - TERMINAL_SHARE) * 875.0 + TERMINAL_SHARE * 875.0 / 2
    TRADER_OWED = 700.0

    def setUp(self):
        super().setUp()
        c = object.__new__(WeightCalculatorManager)
        c.is_mainnet = True
        c._last_verbose_ms = 0
        c.pem_splits, c.pem_splits_computed_ms, c._results_lock = {}, None, threading.Lock()
        c.pem_daily_paid = {}
        for client in ("_debt_ledger_client", "_position_client", "_perf_ledger_client", "_challengeperiod_client",
                       "_miner_account_client", "_metagraph_client", "_entity_client"):
            setattr(c, client, MagicMock())
        c._position_client.get_positions_for_all_miners.return_value = {}
        c._perf_ledger_client.get_perf_ledgers.return_value = {}
        self.debt_ledgers = {
            hotkey: DebtLedger(hotkey, [DebtCheckpoint(timestamp_ms=WEEK, challenge_period_status=bucket.value)])
            for hotkey, bucket in ((TRADER, MinerBucket.SUBACCOUNT_FUNDED), (LEGACY, MinerBucket.MAINCOMP))}
        c._debt_ledger_client.get_all_debt_ledgers.side_effect = lambda: self.debt_ledgers
        c._debt_ledger_client.get_all_settled_segments.return_value = {}
        c._miner_account_client.get_standard_accounts.return_value = {TRADER: StandardMinerAccount(
            opened_at_ms=WEEK, opening_leverage_tier=2, asset_class="crypto", account_size=50_000.0,
            locked_theta=70.0, opening_price_usd=7.857, referral_hotkey=REFERRAL, miner_share=0.8)}
        c._entity_client.get_active_pem_takes.side_effect = lambda: self.active_takes
        self.active_takes = {REFERRAL: 0.2}
        buckets = {TRADER: MinerBucket.SUBACCOUNT_FUNDED, LEGACY: MinerBucket.MAINCOMP, REFERRAL: MinerBucket.ENTITY}
        c._challengeperiod_client.get_miner_bucket.side_effect = buckets.get
        c._challengeperiod_client.get_hotkeys_by_bucket.side_effect = lambda b: [
            hotkey for hotkey, bucket in buckets.items() if bucket in (b if isinstance(b, list) else [b])]
        self.received = {hotkey: [(WEEK - 2 * MS_IN_WEEK, 0.0)] for hotkey in (TRADER, LEGACY, REFERRAL)}
        c._debt_ledger_client.get_all_emissions_ledgers.side_effect = lambda: {
            hotkey: SimpleNamespace(checkpoints=[SimpleNamespace(chunk_start_ms=start, chunk_end_ms=start + DAY_MS // 2,
                                                                 chunk_emissions_usd=usd)
                                                 for start, usd in chunks]) for hotkey, chunks in self.received.items()}
        self.calculator = c
        self.settlements = {
            TRADER: [week(875.0, [order(200.0, REFERRAL), order(200.0)], start_ms=WEEK - MS_IN_WEEK, share=0.8)],
            LEGACY: [week(300.0, start_ms=WEEK - MS_IN_WEEK)]}
        self.hotkey_to_idx = {TRADER: 0, LEGACY: 1, REFERRAL: 2, "burn": 3}

    def _weights_on(self, day, entity_payout=None):
        now_ms = WEEK + day * DAY_MS + 60 * 60 * 1000
        with patch.object(TimeUtil, "now_in_millis", return_value=now_ms), \
                patch.object(DebtBasedScoring, "generate_payout_settlements", return_value=self.settlements), \
                patch.object(DebtBasedScoring, "_estimate_alpha_emissions_until_target",
                             side_effect=lambda metagraph_client, days_until_target, **kwargs: self.E_DAILY * days_until_target), \
                patch.object(DebtBasedScoring, "_convert_alpha_to_usd", side_effect=lambda alpha_amount, **kwargs: alpha_amount), \
                patch.object(DebtBasedScoring, "log_projections"), \
                patch.object(DebtBasedScoring, "calculate_payout_from_checkpoints",
                             side_effect=entity_payout or DebtBasedScoring.calculate_payout_from_checkpoints), \
                patch.object(DebtBasedScoring, "_get_burn_address_hotkey", return_value="burn"):
            hotkeys = [hotkey for hotkey in (TRADER, LEGACY, REFERRAL) if hotkey in self.hotkey_to_idx]
            _, results = self.calculator._compute_miner_weights(hotkeys, self.hotkey_to_idx, now_ms)
        return dict(results), now_ms

    def _paid_over_the_week(self):
        paid = {hotkey: 0.0 for hotkey in self.received}
        for day in range(7):
            weights, now_ms = self._weights_on(day)
            for hotkey in paid:
                usd = weights.get(hotkey, 0.0) * self.E_DAILY
                paid[hotkey] += usd
                self.received[hotkey].append((now_ms, usd))
        return paid

    def test_the_pem_is_paid_its_shares_over_the_week_and_the_trader_the_rest(self):
        paid = self._paid_over_the_week()
        self.assertAlmostEqual(paid[REFERRAL], self.PEM_OWED, places=6)
        self.assertAlmostEqual(paid[TRADER], self.TRADER_OWED, places=6)
        # The trader's 20% the PEM is not paid (the unused half of the relay share) goes to the other miners
        self.assertAlmostEqual(paid[LEGACY], 7 * self.E_DAILY - self.TRADER_OWED - self.PEM_OWED, places=6)
        # The settlements read are left as they were, and nothing is paid twice
        self.assertEqual(self.settlements[TRADER][0].payout_penalized, 700.0)
        paid = self._paid_over_the_week()
        self.assertLess(paid[REFERRAL], 7 * self.E_DAILY * 5 * DUST)  # its entity floor only
        self.assertAlmostEqual(paid[TRADER], 0.0, places=6)

    def test_the_latest_run_is_kept_for_the_splits_read(self):
        self.assertEqual(self.calculator.get_pem_splits(REFERRAL), {"computed_ms": None, "weeks": []})
        self._weights_on(0)
        splits = self.calculator.get_pem_splits(REFERRAL)
        self.assertIsNotNone(splits["computed_ms"])
        [only_week] = splits["weeks"]
        self.assertEqual(only_week["week_start_ms"], WEEK - MS_IN_WEEK)
        self.assertAlmostEqual(only_week["referral_usd"], (0.2 - TERMINAL_SHARE) * 875.0)
        self.assertAlmostEqual(only_week["terminal_usd"], TERMINAL_SHARE * 875.0 / 2)
        self.assertAlmostEqual(only_week["total_usd"], self.PEM_OWED)
        self.assertEqual([trader["hotkey"] for trader in only_week["traders"]], [TRADER])
        self.assertEqual(self.calculator.get_pem_splits(REFERRAL, from_week_ms=WEEK)["weeks"], [])
        self.assertEqual(self.calculator.get_pem_splits(REFERRAL, to_week_ms=WEEK - 2 * MS_IN_WEEK)["weeks"], [])
        self.assertEqual(self.calculator.get_pem_splits("someone_else")["weeks"], [])
        # Blacklisted: the next run computes no shares for it
        self.active_takes = {}
        self._weights_on(0)
        self.assertEqual(self.calculator.get_pem_splits(REFERRAL)["weeks"], [])

    def test_the_daily_read_is_what_the_pem_received_each_day_against_its_shares(self):
        self.assertEqual(self.calculator.get_pem_splits(REFERRAL, by_day=True), {"computed_ms": None, "days": []})
        paid = self._paid_over_the_week()
        self._weights_on(6)  # a run after the last day's emissions are recorded
        days = self.calculator.get_pem_splits(REFERRAL, by_day=True)["days"]
        self.assertEqual([day["day_start_ms"] for day in days], [WEEK + i * DAY_MS for i in range(6, -1, -1)])
        self.assertAlmostEqual(sum(day["received_usd"] for day in days), paid[REFERRAL], places=6)
        self.assertAlmostEqual(sum(day["paid_to_shares_usd"] for day in days), self.PEM_OWED, places=6)
        for day in days:
            [trader] = day["traders"]
            self.assertEqual((trader["hotkey"], trader["week_start_ms"]), (TRADER, WEEK - MS_IN_WEEK))
            self.assertAlmostEqual(trader["total_usd"], day["paid_to_shares_usd"], places=9)
            self.assertAlmostEqual(trader["referral_usd"] + trader["terminal_usd"], trader["total_usd"], places=9)
        # The emissions ledger has recorded past every day but the last
        self.assertEqual([day["final"] for day in days], [False] + [True] * 6)
        self.assertAlmostEqual(sum(day["traders"][0]["terminal_usd"] for day in days),
                               TERMINAL_SHARE * 875.0 / 2, places=6)
        bounded = self.calculator.get_pem_splits(REFERRAL, WEEK + DAY_MS, WEEK + 2 * DAY_MS, by_day=True)["days"]
        self.assertEqual([day["day_start_ms"] for day in bounded], [WEEK + 2 * DAY_MS, WEEK + DAY_MS])

    def test_the_oldest_week_owed_is_paid_first(self):
        # Owed for the week before last too, unpaid: the first receipts pay it before the week that just closed
        self.settlements[TRADER].insert(0, week(875.0, start_ms=WEEK - 2 * MS_IN_WEEK, share=0.8))
        self._paid_over_the_week()
        self._weights_on(6)
        days = sorted(self.calculator.get_pem_splits(REFERRAL, by_day=True)["days"], key=lambda d: d["day_start_ms"])
        paid_by_week = {}
        for day in days:
            for trader in day["traders"]:
                paid_by_week[trader["week_start_ms"]] = paid_by_week.get(trader["week_start_ms"], 0.0) + trader["total_usd"]
        self.assertEqual({trader["week_start_ms"] for trader in days[0]["traders"]}, {WEEK - 2 * MS_IN_WEEK})
        self.assertAlmostEqual(paid_by_week[WEEK - 2 * MS_IN_WEEK], (0.2 - TERMINAL_SHARE) * 875.0, places=6)
        self.assertAlmostEqual(paid_by_week[WEEK - MS_IN_WEEK], self.PEM_OWED, places=6)
        last_old = max(i for i, day in enumerate(days)
                       if any(t["week_start_ms"] == WEEK - 2 * MS_IN_WEEK for t in day["traders"]))
        first_new = min(i for i, day in enumerate(days)
                        if any(t["week_start_ms"] == WEEK - MS_IN_WEEK for t in day["traders"]))
        self.assertLessEqual(last_old, first_new)

    def test_an_inactive_pem_is_paid_nothing_and_the_trader_keeps_it(self):
        self.active_takes = {}
        weights, _ = self._weights_on(0)
        self.assertAlmostEqual(weights[TRADER] * self.E_DAILY, 100.0, places=6)
        self.assertLess(weights[REFERRAL], 5 * DUST)  # its entity floor only
        # Lifted: the week is owed to it again
        self.active_takes = {REFERRAL: 0.2}
        weights, _ = self._weights_on(0)
        self.assertAlmostEqual(weights[REFERRAL] * self.E_DAILY, self.PEM_OWED / 7, places=6)

    def test_a_pem_not_in_the_metagraph_is_paid_nothing_yet(self):
        del self.hotkey_to_idx[REFERRAL]
        weights, _ = self._weights_on(0)
        self.assertNotIn(REFERRAL, weights)
        self.assertAlmostEqual(weights[TRADER] * self.E_DAILY, (self.TRADER_OWED) / 7, places=6)

    def test_an_entity_miner_that_is_also_the_pem_counts_what_it_received_against_both_pro_rata(self):
        # Its subaccounts earned 300 in each of the two weeks before (cumulative 300 per checkpoint); the week before
        # last is still unpaid, so the entity is owed 300 + 300 alongside the 153.125 of shares
        self.debt_ledgers[REFERRAL] = DebtLedger(REFERRAL, [
            DebtCheckpoint(timestamp_ms=WEEK - 2 * MS_IN_WEEK, challenge_period_status=MinerBucket.ENTITY.value),
            DebtCheckpoint(timestamp_ms=WEEK, challenge_period_status=MinerBucket.ENTITY.value)])
        entity_payout = lambda checkpoints: 300.0 * len(checkpoints)

        def expected(days_left, entity_paid, shares_paid, trader_target):
            shares_target = max(0.0, self.PEM_OWED - shares_paid) / days_left
            entity_daily = (300.0 + max(0.0, 300.0 - entity_paid)) / days_left
            capped = (trader_target + shares_target) / self.E_DAILY
            return shares_target / self.E_DAILY + (1.0 - capped) * entity_daily / (entity_daily + 300.0 / days_left)

        weights, _ = self._weights_on(0, entity_payout)
        self.assertAlmostEqual(weights[REFERRAL], expected(7, 0.0, 0.0, (self.TRADER_OWED) / 7), places=9)
        # 200 received: 600 of its own owed against 153.125 of shares, so 600/753.125 of it pays the entity's overflow
        # and the rest the shares, where counting all of it twice would have left the entity owed only 100
        self.received[REFERRAL].append((WEEK + 60 * 60 * 1000, 200.0))
        own = 600.0 / (600.0 + self.PEM_OWED)
        weights, _ = self._weights_on(1, entity_payout)
        self.assertAlmostEqual(weights[REFERRAL],
                               expected(6, 200.0 * own, 200.0 * (1 - own), (self.TRADER_OWED) / 6), places=9)
