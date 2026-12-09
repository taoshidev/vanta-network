"""
PRO_FUNDED payout history, end to end: a real ChallengePeriodManager moves the subaccount between
buckets, latches soft breaches and freezes closed payout weeks, and a real EntityManager prices
every segment. Only the RPC clients are faked (positions in memory, a debt ledger stamped from
the live bucket entries and latched breach weeks, a 0.2 standard/pro payout scale).

What every scenario holds to:
  * A breached week stays breached and a clean week stays clean once frozen, whatever the ledger
    says later.
  * Settlement rows never overlap and leave no gap inside a segment, and a segment's gross payouts
    add up to its high water mark, so no PnL is paid twice.
  * PRO_FUNDED keeps the closed positions of its PRO_CHALLENGE_FROM_STANDARD stint, but pays at full
    scale only on what it makes after the promotion. The challenge stint is paid once, at the
    standard scale, from its payout record.
  * Nothing accrues while eliminated. A reverted elimination resumes the payout as though the
    account had stayed active and simply not traded.

Tests marked xfail(strict=True) assert the intended behaviour where the code does not deliver it
yet; each reason says what goes wrong.
"""
import contextlib
import os
import shutil
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from entity_management.entity_manager import EntityManager
from tests.vali_tests.test_bucket_history import _CP_CLIENT_PATHS, FakePositions
from time_util.time_util import TimeUtil
from vali_objects.challenge_period.challengeperiod_manager import ChallengePeriodManager
from vali_objects.enums.elimination_reason_enum import EliminationReason
from vali_objects.enums.miner_bucket_enum import MinerBucket
from vali_objects.enums.order_type_enum import OrderType
from vali_objects.utils.vali_bkp_utils import ValiBkpUtils
from vali_objects.vali_config import TradePair, ValiConfig
from vali_objects.vali_dataclasses.ledger.debt.debt_ledger import DebtCheckpoint, DebtLedger
from vali_objects.vali_dataclasses.order import Order
from vali_objects.vali_dataclasses.position import Position

DAY = ValiConfig.DAILY_MS
WEEK = 7 * DAY
CP_MS = ValiConfig.TARGET_CHECKPOINT_DURATION_MS
MON = 1_767_571_200_000  # 2026-01-05 00:00:00 UTC, a Monday
HK = "pro_payout_entity_1"
SCALE = 0.2  # 100K standard inside a 500K pro account

BREACHED = MinerBucket.PRO_FUNDED.calmar_threshold - 1.0
CLEAN = MinerBucket.PRO_FUNDED.calmar_threshold + 1.0


def W(n: int, days: float = 0) -> int:
    """Monday 00:00 of payout week n, plus days."""
    return int(MON + n * WEEK + days * DAY)


class ClosingPositions(FakePositions):
    """FakePositions whose close-all realizes a set PnL on each open position, as the real force
    close does: a FLAT order stamped at the close time."""

    def __init__(self):
        super().__init__()
        self.close_pnl: dict[str, float] = {}

    def close_all_positions(self, hotkey, close_time_ms, order_source=None):
        for position in self.live.get(hotkey, []):
            if position.is_open_position:
                position.orders.append(_order(OrderType.FLAT, close_time_ms, self.close_pnl.get(position.position_uuid, 0.0),
                                              f"{position.position_uuid}-close"))
                position.is_closed_position = True
                position.close_ms = close_time_ms


def _order(kind: OrderType, ms: int, pnl: float, uuid: str) -> Order:
    return Order(order_type=kind, leverage=1.0 if kind == OrderType.LONG else 0.0, price=1.0, processed_ms=ms,
                 order_uuid=uuid, trade_pair=TradePair.EURUSD, realized_pnl=pnl)


class Scenario:
    """One subaccount's life, driven through the challenge period manager one refresh at a time."""

    def __init__(self, cpm: ChallengePeriodManager, positions: ClosingPositions):
        self.cpm = cpm
        self.positions = positions
        self.now_ms = MON
        self.calmar = CLEAN
        # (after_ms, through_ms, status): checkpoints stamped with a status other than the entries say
        self.stamp_overrides: list[tuple[int, int, str]] = []
        self._n = 0

        em = object.__new__(EntityManager)
        em.running_unit_tests = True
        em.get_entity_data = lambda _hk: SimpleNamespace(subaccounts={1: {'id': 1}})
        em.get_payout_scale = lambda _hk: SCALE
        em._debt_ledger_client = SimpleNamespace(get_ledger=lambda _hk: self.debt_ledger())
        em._perf_ledger_client = SimpleNamespace(
            get_perf_ledger_for_hotkey=lambda hk: {hk: SimpleNamespace(get_checkpoint_at_time=lambda *_a: None)},
            get_frozen_ledgers=lambda: {},
        )
        em._challenge_period_client = SimpleNamespace(get_miner_bucket=cpm.get_miner_bucket,
                                                      get_bucket_segments=cpm.get_bucket_segments)
        em._position_client = positions
        self.em = em

        entity = cpm._entity_client
        entity.calculate_segment_payout_record.side_effect = em.calculate_segment_payout_record
        entity.calculate_segment_closed_weeks.side_effect = em.calculate_segment_closed_weeks
        entity.get_payout_scale.side_effect = em.get_payout_scale
        entity.apply_bucket_account_size.return_value = (True, "")
        entity.is_instant_funded.return_value = False
        entity.get_subaccount_info_for_synthetic.return_value = None

    @property
    def state(self):
        return self.cpm.miner_states[HK]

    # ── The fake debt ledger ──────────────────────────────────────────────────

    def debt_ledger(self) -> DebtLedger:
        """12h checkpoints from the first bucket entry through now, each stamped the way the penalty
        ledger stamps it: the bucket in force at its end (reverted entries skipped), and a zero weekly
        penalty in a soft-breach bucket when the week has a latched breach day."""
        weeks = self.state.pro_stats.soft_breach_weeks
        checkpoints = []
        cp_ms = self.state.entries[0].start_time_ms + CP_MS
        while cp_ms <= self.now_ms:
            status = self.cpm.get_miner_bucket(HK, cp_ms)
            for after_ms, through_ms, override in self.stamp_overrides:
                if after_ms < cp_ms <= through_ms:
                    status = MinerBucket(override)
            breached = status.soft_breach_applies and bool(weeks.get(TimeUtil.ms_at_start_of_week(cp_ms - 1)))
            checkpoints.append(DebtCheckpoint(timestamp_ms=cp_ms, weekly_penalty=0.0 if breached else 1.0,
                                              challenge_period_status=status.value))
            cp_ms += CP_MS
        return DebtLedger(HK, checkpoints=checkpoints)

    # ── Driving the subaccount ────────────────────────────────────────────────

    def refresh(self, t: int, calmar: float | None = None) -> None:
        """The parts of a refresh that feed the payout: latch a soft breach, capture the payout
        scale, freeze the payout weeks that have closed."""
        self.now_ms = t
        if calmar is not None:
            self.calmar = calmar
        self.state.pro_stats.calmar = self.calmar
        self.cpm._latch_soft_breaches([HK], t)
        self.cpm._record_bucket_stats([HK], t)
        self.cpm._freeze_closed_weeks([HK], t)

    def run_until(self, t: int, breach_days: tuple[int, ...] = ()) -> None:
        """Refresh at noon of every UTC day from the next one through t. A day in breach_days (day
        starts) is refreshed in breach; every other day is clean."""
        day = TimeUtil.get_start_of_day_ms(self.now_ms) + DAY
        while day + DAY // 2 <= t:
            self.refresh(day + DAY // 2, BREACHED if day in breach_days else CLEAN)
            day += DAY
        self.now_ms = max(self.now_ms, t)

    def trade(self, open_ms: int, close_ms: int, pnl: float) -> Position:
        self._n += 1
        uuid = f"p{self._n}"
        return self.positions.add(Position(
            miner_hotkey=HK, position_uuid=uuid, open_ms=open_ms, trade_pair=TradePair.EURUSD,
            position_type=OrderType.FLAT, is_closed_position=True, close_ms=close_ms,
            orders=[_order(OrderType.LONG, open_ms, 0.0, f"{uuid}-o"), _order(OrderType.FLAT, close_ms, pnl, f"{uuid}-c")],
        ))

    def open(self, open_ms: int, pnl_when_closed: float) -> Position:
        self._n += 1
        uuid = f"p{self._n}"
        self.positions.close_pnl[uuid] = pnl_when_closed
        return self.positions.add(Position(
            miner_hotkey=HK, position_uuid=uuid, open_ms=open_ms, trade_pair=TradePair.EURUSD,
            position_type=OrderType.LONG, orders=[_order(OrderType.LONG, open_ms, 0.0, f"{uuid}-o")],
        ))

    def promote(self, t: int, target: MinerBucket | None = None) -> None:
        self.run_until(t)
        bucket = self.state.current_bucket
        assert self.cpm.promote_hotkeys({HK: bucket}, t)
        assert self.state.current_bucket == (target or bucket.next_bucket)

    def eliminate(self, t: int) -> None:
        """Eliminate as the elimination manager does: open positions are flattened at t first."""
        self.run_until(t)
        self.positions.close_all_positions(HK, t)
        self.cpm.eliminate_hotkeys({HK: EliminationReason.FAILED_PRO_FUNDED_PERIOD_INTRADAY_DRAWDOWN}, t)
        assert self.state.current_bucket == MinerBucket.ELIMINATED

    def revert(self, t: int) -> None:
        self.run_until(t)
        with patch.object(TimeUtil, "now_in_millis", return_value=t):
            assert self.cpm.revert_elimination(HK)

    # ── Reading the payout ────────────────────────────────────────────────────

    def payout(self, end_ms: int | None = None, start_ms: int = 0, instant_payouts: list | None = None) -> dict:
        end_ms = self.now_ms if end_ms is None else end_ms
        result = self.em._calculate_payout_for_hotkey(HK, start_ms, end_ms, instant_payouts)
        assert result is not None
        assert_no_double_payout_or_holes(result, self.cpm.get_bucket_segments(HK))
        return result

    def segment(self, bucket: MinerBucket, start_ms: int):
        segment = self.cpm._bucket_history.get_segment(HK, start_ms, bucket.value)
        assert segment is not None, f"no {bucket.value} segment at {start_ms}"
        return segment


def spans(result) -> list[tuple]:
    """(bucket, start, end, payout) per settlement row, start and end as (week, day) offsets."""
    def at(ms):
        return divmod(round((ms - MON) / DAY, 3), 7)
    return [(r['bucket'], at(r['start_ms']), at(r['end_ms']), round(r['payout'], 6))
            for r in result['weekly_settlements']]


def assert_no_double_payout_or_holes(result: dict, segments: list[dict]) -> None:
    rows = result['weekly_settlements']
    for a, b in zip(rows, rows[1:]):
        assert a['end_ms'] <= b['start_ms'], f"overlapping rows pay a stretch twice: {a} / {b}"
    for segment in segments:
        own = [r for r in rows if segment['start_ms'] <= r['start_ms']
               and (segment['end_ms'] is None or r['start_ms'] < segment['end_ms'])]
        if not own:
            continue
        assert all(r['bucket'] == segment['bucket'] for r in own), f"a row priced in the wrong bucket: {own}"
        for a, b in zip(own, own[1:]):
            assert a['end_ms'] == b['start_ms'], f"hole inside {segment['bucket']}: {a['end_ms']} -> {b['start_ms']}"
        assert sum(r['gross_payout'] for r in own) == pytest.approx(own[-1]['payout_hwm']), \
            f"gross payouts of {segment['bucket']} exceed its high water mark"
        owed = sum(r['gross_payout'] * r['payout_scale'] for r in own)
        settled = sum(r['payout'] + r['promotion_held'] - r['promotion_released'] + r['deferred_forfeited']
                      for r in own) + own[-1]['deferred_balance']
        assert settled == pytest.approx(owed), f"escrow of {segment['bucket']} does not balance"
    held = sum(r['promotion_held'] for r in rows)
    assert held == pytest.approx(sum(r['promotion_released'] + r['promotion_forfeited'] for r in rows)
                                 + result['promotion_balance']), "the promotion hold does not balance"


@pytest.fixture
def scenario(request):
    """Starts in PRO_CHALLENGE_FROM_STANDARD at MON, or in the bucket passed by indirect parametrization."""
    with contextlib.ExitStack() as stack:
        for path in _CP_CLIENT_PATHS:
            stack.enter_context(patch(path))
        cpm = ChallengePeriodManager(is_backtesting=True, running_unit_tests=True)
        cpm._bucket_history.clear_for_test()
        miner_dir = f"{ValiBkpUtils.get_miner_dir(running_unit_tests=True)}{HK}"
        os.makedirs(miner_dir, exist_ok=True)
        positions = ClosingPositions()
        cpm._position_client = positions
        cpm._miner_account_client.get_accounts.side_effect = lambda hks: {
            hk: SimpleNamespace(balance=500_000.0, equity=500_000.0, get_account_size=lambda: 500_000.0) for hk in hks}
        stack.enter_context(patch.object(cpm, "_sync_buckets_to_accounts"))
        stack.enter_context(patch("entity_management.entity_manager.read_all_snapshots", return_value=[]))
        cpm.set_miner_bucket(HK, getattr(request, "param", MinerBucket.PRO_CHALLENGE_FROM_STANDARD), MON)
        yield Scenario(cpm, positions)
        cpm._bucket_history.clear_for_test()
        shutil.rmtree(miner_dir, ignore_errors=True)


def pro_funded_from_week_1(s: Scenario, challenge_pnl: float = 1_000.0) -> None:
    """A week of PRO_CHALLENGE_FROM_STANDARD earning challenge_pnl, promoted at Monday 00:00 of week 1."""
    s.trade(W(0, 1), W(0, 2), challenge_pnl)
    s.promote(W(1))


# ── Promotion: PRO_FUNDED keeps the challenge positions, pays only its own PnL ────

def test_pro_funded_keeps_the_challenge_positions_but_pays_full_scale_only_after_promotion(scenario):
    s = scenario
    challenge = [s.trade(W(0, 1), W(0, 2), 1_000.0), s.trade(W(1, 0.5), W(1, 1), 500.0)]
    s.promote(W(1, 2))
    funded = [s.trade(W(1, 3), W(1, 4), 300.0), s.trade(W(2, 1), W(2, 2), 200.0)]
    s.run_until(W(3, 0.5))

    # Nothing was archived: the challenge positions are still on the live account
    assert {p.position_uuid for p in s.positions.get_positions_for_one_hotkey(HK)} == \
        {p.position_uuid for p in challenge + funded}
    assert s.positions.archived == {}
    # ...and kept in the challenge segment's directory
    copied = {p["position_uuid"] for p in s.cpm._bucket_history.read_positions(
        s.segment(MinerBucket.PRO_CHALLENGE_FROM_STANDARD, MON))}
    assert copied == {p.position_uuid for p in challenge}
    assert s.segment(MinerBucket.PRO_FUNDED, W(1, 2)).account_start_ms == MON

    result = s.payout(W(3))
    assert spans(result) == [
        ("PRO_CHALLENGE_FROM_STANDARD", (0, 0), (1, 0), 200.0),   # 1000 at 0.2
        ("PRO_CHALLENGE_FROM_STANDARD", (1, 0), (1, 2), 100.0),   # 500 at 0.2, cut at the promotion
        ("PRO_FUNDED", (1, 2), (2, 0), 300.0),             # full scale from the promotion on
        ("PRO_FUNDED", (2, 0), (3, 0), 200.0),
    ]
    assert [r['payout_record'] for r in result['weekly_settlements']] == [True, True, False, False]
    assert result['payout'] == pytest.approx(800.0)


def test_pro_funded_starts_its_high_water_mark_at_zero_on_the_promotion(scenario):
    """Promoted up 30K, PRO_FUNDED loses 1K and wins back 3K: it is paid the 2K above where it
    started, never the challenge's 30K a second time."""
    s = scenario
    pro_funded_from_week_1(s, challenge_pnl=30_000.0)
    s.trade(W(1, 1), W(1, 2), -1_000.0)
    s.trade(W(2, 1), W(2, 2), 3_000.0)
    s.run_until(W(3, 0.5))

    result = s.payout(W(3))
    assert spans(result) == [
        ("PRO_CHALLENGE_FROM_STANDARD", (0, 0), (1, 0), 6_000.0),
        ("PRO_FUNDED", (1, 0), (2, 0), 0.0),
        ("PRO_FUNDED", (2, 0), (3, 0), 2_000.0),
    ]


def test_a_position_force_closed_by_the_promotion_is_paid_once_at_the_standard_scale(scenario):
    """The close is stamped 1ms before the promotion: the challenge record pays it, and
    PRO_FUNDED, which keeps the closed position on the account, does not pay it again."""
    s = scenario
    s.open(W(0, 1), pnl_when_closed=400.0)
    s.promote(W(0, 3))
    s.trade(W(0, 4), W(0, 5), 100.0)
    s.run_until(W(1, 0.5))

    result = s.payout(W(1))
    assert spans(result) == [
        ("PRO_CHALLENGE_FROM_STANDARD", (0, 0), (0, 3), 80.0),
        ("PRO_FUNDED", (0, 3), (1, 0), 100.0),
    ]
    record = s.segment(MinerBucket.PRO_CHALLENGE_FROM_STANDARD, MON).payout_record
    assert (record['payout_usd'], record['gross_payout_usd']) == (80.0, 400.0)


@pytest.mark.parametrize("scenario", [MinerBucket.SUBACCOUNT_FUNDED], indirect=True)
def test_a_position_force_closed_by_an_account_switch_is_paid_by_the_segment_it_leaves(scenario):
    """The hop onto the pro account switches account: the open position is closed 1ms before it,
    paid unscaled by SUBACCOUNT_FUNDED, and archived, so PRO_CHALLENGE_FROM_STANDARD starts from nothing."""
    s = scenario
    s.open(W(0, 1), pnl_when_closed=400.0)
    s.run_until(W(0, 4))
    assert s.cpm.admin_set_bucket(HK, MinerBucket.PRO_CHALLENGE_FROM_STANDARD, W(0, 4))[0]
    assert s.positions.get_positions_for_one_hotkey(HK) == []
    s.trade(W(0, 5), W(0, 6), 100.0)
    s.run_until(W(1, 0.5))

    result = s.payout(W(1))
    assert spans(result) == [
        ("SUBACCOUNT_FUNDED", (0, 0), (0, 4), 400.0),
        ("PRO_CHALLENGE_FROM_STANDARD", (0, 4), (1, 0), 20.0),
    ]


# ── Promotion hold: the week of a promotion is paid net of the new account's loss ─

def funded_then_challenge(s: Scenario, funded_pnl: float, challenge_pnl: float) -> None:
    """SUBACCOUNT_FUNDED makes funded_pnl, moves to the pro account on day 4 of week 0 and makes
    challenge_pnl there before the week ends."""
    s.trade(W(0, 1), W(0, 2), funded_pnl)
    s.run_until(W(0, 4))
    assert s.cpm.admin_set_bucket(HK, MinerBucket.PRO_CHALLENGE_FROM_STANDARD, W(0, 4))[0]
    s.trade(W(0, 5), W(0, 6), challenge_pnl)


@pytest.mark.parametrize("scenario", [MinerBucket.SUBACCOUNT_FUNDED], indirect=True)
def test_a_loss_after_the_promotion_holds_the_funded_payout_until_it_is_won_back(scenario):
    """Funded made 1,000; the challenge is down 2,000, which it would be paid 400 for at its scale.
    That 400 is held, released as the loss shrinks, and the challenge only earns above zero."""
    s = scenario
    funded_then_challenge(s, 1_000.0, -2_000.0)
    s.run_until(W(1, 0.5))

    result = s.payout(W(1))
    assert spans(result) == [
        ("SUBACCOUNT_FUNDED", (0, 0), (0, 4), 600.0),
        ("PRO_CHALLENGE_FROM_STANDARD", (0, 4), (1, 0), 0.0),
    ]
    assert result['weekly_settlements'][0]['promotion_held'] == pytest.approx(400.0)
    assert (result['payout'], result['promotion_balance']) == (pytest.approx(600.0), pytest.approx(400.0))

    s.trade(W(1, 1), W(1, 2), 1_500.0)   # down 500
    s.trade(W(2, 1), W(2, 2), 1_500.0)   # up 1,000
    s.run_until(W(3, 0.5))
    result = s.payout(W(3))
    assert [round(r['payout'], 6) for r in result['weekly_settlements']] == [600.0, 0.0, 300.0, 300.0]
    assert [round(r['promotion_released'], 6) for r in result['weekly_settlements']] == [0.0, 0.0, 300.0, 100.0]
    assert (result['payout'], result['promotion_balance']) == (pytest.approx(1_200.0), 0.0)
    assert s.payout(W(3), start_ms=W(1))['payout'] == pytest.approx(600.0)


@pytest.mark.parametrize("scenario", [MinerBucket.SUBACCOUNT_FUNDED], indirect=True)
def test_the_hold_is_capped_at_the_funded_payout_and_a_released_part_is_not_taken_back(scenario):
    s = scenario
    funded_then_challenge(s, 300.0, -2_000.0)   # a 400 loss at scale against 300 earned
    s.trade(W(1, 1), W(1, 2), 1_000.0)          # down 1,000: 200 at scale, 100 released
    s.trade(W(2, 1), W(2, 2), -1_000.0)         # down 2,000 again
    s.trade(W(3, 1), W(3, 2), 2_000.0)          # back to zero
    s.run_until(W(4, 0.5))

    result = s.payout(W(4))
    assert [round(r['payout'], 6) for r in result['weekly_settlements']] == [0.0, 0.0, 100.0, 0.0, 200.0]
    assert [round(r['promotion_balance'], 6) for r in result['weekly_settlements']] == [0.0, 300.0, 200.0, 200.0, 0.0]


@pytest.mark.parametrize("scenario", [MinerBucket.SUBACCOUNT_FUNDED], indirect=True)
def test_a_loss_won_back_before_the_week_ends_holds_nothing(scenario):
    s = scenario
    funded_then_challenge(s, 1_000.0, -2_000.0)
    s.trade(W(0, 6.2), W(0, 6.5), 2_000.0)
    s.run_until(W(1, 0.5))

    result = s.payout(W(1))
    assert [r['payout'] for r in result['weekly_settlements']] == [1_000.0, 0.0]
    assert result['promotion_balance'] == 0.0


@pytest.mark.parametrize("scenario", [MinerBucket.SUBACCOUNT_FUNDED], indirect=True)
def test_a_funded_payout_already_paid_instantly_is_not_held(scenario):
    s = scenario
    funded_then_challenge(s, 1_000.0, -2_000.0)
    s.run_until(W(1, 0.5))

    result = s.payout(W(1), instant_payouts=[cut(W(0, 3), 1_000.0)])
    assert (result['payout'], result['instant_paid_usd'], result['promotion_balance']) == (0.0, 1_000.0, 0.0)


def test_a_pro_funded_loss_holds_the_challenge_payout_one_for_one(scenario):
    s = scenario
    s.trade(W(0, 1), W(0, 2), 5_000.0)   # 1,000 at the challenge scale
    s.promote(W(0, 3))
    s.trade(W(0, 4), W(0, 5), -600.0)
    s.trade(W(1, 1), W(1, 2), 600.0)
    s.run_until(W(2, 0.5))

    result = s.payout(W(2))
    assert spans(result) == [
        ("PRO_CHALLENGE_FROM_STANDARD", (0, 0), (0, 3), 400.0),
        ("PRO_FUNDED", (0, 3), (1, 0), 0.0),
        ("PRO_FUNDED", (1, 0), (2, 0), 600.0),
    ]
    assert s.payout(W(1))['promotion_balance'] == pytest.approx(600.0)
    # The weights read the same rows
    table = _entity_view(s).payout_rows_for_payee("entity", W(2))
    assert [round(r['payout'], 6) for r in table['rows']] == [400.0, 0.0, 600.0]


def test_a_hold_drops_out_with_an_elimination_and_is_owed_again_once_it_is_reverted(scenario):
    s = scenario
    s.trade(W(0, 1), W(0, 2), 5_000.0)
    s.promote(W(0, 3))
    s.trade(W(0, 4), W(0, 5), -600.0)
    s.eliminate(W(1, 2))
    s.run_until(W(2, 0.5))
    assert s.payout(W(2))['weekly_settlements'] == []

    s.revert(W(2, 1))
    s.trade(W(2, 2), W(2, 3), 600.0)
    s.run_until(W(3, 0.5))
    result = s.payout(W(3))
    assert [round(r['payout'], 6) for r in result['weekly_settlements']] == [400.0, 0.0, 0.0, 600.0]
    assert (result['promotion_balance'], result['promotion_forfeited']) == (0.0, 0.0)


# ── Soft breaches ─────────────────────────────────────────────────────────────

def test_a_soft_breach_withholds_the_week_and_the_next_clean_week_releases_it(scenario):
    s = scenario
    pro_funded_from_week_1(s)
    s.trade(W(1, 1), W(1, 2), 500.0)
    s.trade(W(2, 1), W(2, 2), 100.0)
    s.run_until(W(3, 0.5), breach_days=(W(1, 3),))

    result = s.payout(W(3))
    week_1, week_2 = result['weekly_settlements'][1:]
    assert (week_1['payout'], week_1['deferred'], week_1['weekly_penalty']) == (0.0, 500.0, 0.0)
    assert (week_2['payout'], week_2['deferred_released']) == (600.0, 500.0)
    assert result['deferred_forfeited'] == 0.0


def test_consecutive_breached_weeks_hold_the_escrow_until_a_clean_one(scenario):
    s = scenario
    pro_funded_from_week_1(s)
    for week in (1, 2, 3):
        s.trade(W(week, 1), W(week, 2), 100.0)
    s.run_until(W(4, 0.5), breach_days=(W(1, 4), W(2, 6)))

    rows = s.payout(W(4))['weekly_settlements'][1:]
    assert [r['payout'] for r in rows] == [0.0, 0.0, 300.0]
    assert [r['deferred_balance'] for r in rows] == [100.0, 200.0, 0.0]


def test_a_frozen_breached_week_stays_breached_after_the_breach_is_cleared(scenario):
    """Week 1 froze withheld. Clearing its latched breach afterwards restates the ledger, but the
    frozen week still pays nothing and the escrow is still only released by week 2."""
    s = scenario
    pro_funded_from_week_1(s)
    s.trade(W(1, 1), W(1, 2), 500.0)
    s.run_until(W(2, 0.5), breach_days=(W(1, 3),))
    assert s.segment(MinerBucket.PRO_FUNDED, W(1)).closed_weeks[0]['payout'] == 0.0
    before = s.payout(W(2))

    assert s.cpm.admin_set_soft_breach_week(HK, W(1), [])[0]
    assert s.debt_ledger().weekly_payout_context()[W(1)].weekly_penalty == 1.0  # the ledger says clean now
    assert spans(s.payout(W(2))) == spans(before)
    assert before['weekly_settlements'][-1]['payout'] == 0.0

    s.trade(W(2, 1), W(2, 2), 100.0)
    s.run_until(W(3, 0.5))
    assert [r['payout'] for r in s.payout(W(3))['weekly_settlements'][1:]] == [0.0, 600.0]


def test_a_frozen_clean_week_stays_clean_after_a_breach_is_latched_into_it(scenario):
    s = scenario
    pro_funded_from_week_1(s)
    s.trade(W(1, 1), W(1, 2), 500.0)
    s.run_until(W(2, 0.5))
    before = s.payout(W(2))

    assert s.cpm.admin_set_soft_breach_week(HK, W(1), [W(1, 3)])[0]
    assert s.debt_ledger().weekly_payout_context()[W(1)].weekly_penalty == 0.0  # the ledger says breached now
    assert spans(s.payout(W(2))) == spans(before)
    assert before['weekly_settlements'][-1]['payout'] == 500.0


def test_the_open_week_follows_the_ledger_until_it_freezes(scenario):
    """Only closed weeks are frozen: a breach latched on the week still running withholds it."""
    s = scenario
    pro_funded_from_week_1(s)
    s.trade(W(1, 1), W(1, 2), 500.0)
    s.run_until(W(1, 3.5))
    assert s.payout(W(1, 4))['weekly_settlements'][-1]['payout'] == 500.0

    s.run_until(W(1, 4.5), breach_days=(W(1, 4),))
    assert s.payout(W(1, 5))['weekly_settlements'][-1]['payout'] == 0.0


def test_closed_weeks_are_never_restated_as_later_weeks_close(scenario):
    s = scenario
    pro_funded_from_week_1(s)
    for week in range(1, 6):
        s.trade(W(week, 1), W(week, 2), 100.0 * week)
    breach_days = (W(2, 2), W(4, 5))
    paid = {}
    for week in range(2, 7):
        s.run_until(W(week, 0.5), breach_days=breach_days)
        for row in s.payout(W(week))['weekly_settlements']:
            key = (row['start_ms'], row['end_ms'])
            assert paid.setdefault(key, row['payout']) == row['payout'], f"week {key} restated"
    assert [paid[(W(w), W(w + 1))] for w in range(1, 6)] == [100.0, 0.0, 500.0, 0.0, 900.0]


def test_a_breach_latched_in_the_challenge_never_withholds_pro_funded(scenario):
    """Breaches only latch in a soft-breach bucket, so the challenge week pays at its scale and
    PRO_FUNDED pays its own clean week."""
    s = scenario
    s.trade(W(0, 1), W(0, 2), 1_000.0)
    s.run_until(W(0, 6.5), breach_days=(W(0, 3),))
    s.promote(W(1))
    s.trade(W(1, 1), W(1, 2), 500.0)
    s.run_until(W(2, 0.5))

    assert s.state.pro_stats.soft_breach_weeks.get(W(0)) is None
    assert [r['payout'] for r in s.payout(W(2))['weekly_settlements']] == [200.0, 500.0]


# ── Elimination and its revert ────────────────────────────────────────────────

def test_nothing_accrues_while_eliminated(scenario):
    """An eliminated subaccount is paid nothing, for any week, by the endpoint or the weights. Its
    frozen weeks are kept for a revert."""
    s = scenario
    pro_funded_from_week_1(s)
    s.trade(W(1, 1), W(1, 2), 500.0)
    s.trade(W(2, 0.5), W(2, 1), 200.0)
    s.open(W(2, 1), pnl_when_closed=100.0)
    s.eliminate(W(2, 2))
    frozen = list(s.segment(MinerBucket.PRO_FUNDED, W(1)).closed_weeks)

    s.run_until(W(6, 0.5))
    for end_ms in (W(1), W(3), W(6)):
        result = s.payout(end_ms)
        assert (result['weekly_settlements'], result['payout']) == ([], 0)
    assert _entity_view(s).payout_rows_for_payee("entity", W(6))['rows'] == []
    assert s.segment(MinerBucket.PRO_FUNDED, W(1)).closed_weeks == frozen
    assert s.segment(MinerBucket.PRO_FUNDED, W(1)).payout_record is None


def test_a_reverted_pro_funded_elimination_resumes_as_if_it_had_not_traded(scenario):
    s = scenario
    pro_funded_from_week_1(s)
    s.trade(W(1, 1), W(1, 2), 500.0)
    s.trade(W(2, 0.5), W(2, 1), 200.0)
    s.open(W(2, 1), pnl_when_closed=100.0)
    s.eliminate(W(2, 2))
    s.revert(W(4, 1))
    s.trade(W(4, 2), W(4, 3), 300.0)
    s.run_until(W(5, 0.5))

    assert s.state.current_bucket == MinerBucket.PRO_FUNDED
    funded = s.segment(MinerBucket.PRO_FUNDED, W(1))
    assert funded.is_live and funded.end_ms is None
    assert s.segment(MinerBucket.ELIMINATED, W(2, 2)).reverted_ms == W(4, 1)

    result = s.payout(W(5))
    assert spans(result) == [
        ("PRO_CHALLENGE_FROM_STANDARD", (0, 0), (1, 0), 200.0),
        ("PRO_FUNDED", (1, 0), (2, 0), 500.0),
        ("PRO_FUNDED", (2, 0), (3, 0), 300.0),   # the elimination flattened the open position at +100
        ("PRO_FUNDED", (3, 0), (4, 0), 0.0),     # eliminated the whole week: nothing traded
        ("PRO_FUNDED", (4, 0), (5, 0), 300.0),
    ]
    assert result['payout'] == pytest.approx(1_300.0)


def test_a_drawdown_carried_through_a_reverted_elimination_is_not_paid_twice(scenario):
    s = scenario
    pro_funded_from_week_1(s)
    s.trade(W(1, 1), W(1, 2), 1_000.0)
    s.trade(W(2, 0.5), W(2, 1), -400.0)
    s.eliminate(W(2, 2))
    s.revert(W(3, 1))
    s.trade(W(3, 2), W(3, 3), 600.0)
    s.run_until(W(4, 0.5))

    assert [r['payout'] for r in s.payout(W(4))['weekly_settlements'][1:]] == [1_000.0, 0.0, 200.0]


def test_a_breached_week_stays_breached_through_an_elimination_and_its_revert(scenario):
    """The latched breach days survive the elimination, so the withheld week stays withheld and
    its escrow is released by the first clean week after the revert, not forfeited."""
    s = scenario
    pro_funded_from_week_1(s)
    s.trade(W(1, 1), W(1, 2), 500.0)
    s.run_until(W(2, 0.5), breach_days=(W(1, 3),))
    s.eliminate(W(2, 0.75))
    assert s.state.pro_stats.breach_days(W(1)) == [W(1, 3)]
    s.revert(W(3, 1))
    s.trade(W(3, 2), W(3, 3), 100.0)
    s.run_until(W(4, 0.5))

    assert s.state.pro_stats.breach_days(W(1)) == [W(1, 3)]
    result = s.payout(W(4))
    rows = result['weekly_settlements'][1:]
    assert [r['payout'] for r in rows] == [0.0, 500.0, 100.0]
    assert rows[1]['deferred_released'] == 500.0
    assert result['deferred_forfeited'] == 0.0


def test_a_clean_week_stays_clean_through_an_elimination_and_its_revert(scenario):
    s = scenario
    pro_funded_from_week_1(s)
    s.trade(W(1, 1), W(1, 2), 500.0)
    s.run_until(W(2, 0.5))
    s.eliminate(W(2, 1))
    s.revert(W(3, 1))
    s.run_until(W(4, 0.5), breach_days=(W(3, 4),))

    rows = s.payout(W(4))['weekly_settlements'][1:]
    assert [(r['payout'], r['weekly_penalty']) for r in rows] == [(500.0, 1.0), (0.0, 1.0), (0.0, 0.0)]


@pytest.mark.xfail(strict=True, reason=(
    "A checkpoint built while the miner was eliminated keeps its ELIMINATED stamp after the revert "
    "(PenaltyLedgerManager.build_penalty_ledgers copies the old status on a full rebuild, and a "
    "delta update never revisits it). weekly_payout_context reads such a week as OFF_TRACK, and "
    "apply_deferral then forfeits the escrow of an elimination that was undone."))
def test_escrow_survives_checkpoints_stamped_while_eliminated(scenario):
    s = scenario
    pro_funded_from_week_1(s)
    s.trade(W(1, 1), W(1, 2), 500.0)
    s.run_until(W(2, 0.5), breach_days=(W(1, 3),))
    s.eliminate(W(2, 1))
    s.revert(W(3, 1))
    s.stamp_overrides.append((W(2, 1), W(3, 1), MinerBucket.ELIMINATED.value))
    s.trade(W(3, 2), W(3, 3), 100.0)
    s.run_until(W(4, 0.5))

    result = s.payout(W(4))
    assert result['deferred_forfeited'] == 0.0
    assert result['payout'] == pytest.approx(200.0 + 600.0)


def test_a_payout_queried_for_the_eliminated_stretch_after_the_revert_reads_it_as_pro_funded(scenario):
    s = scenario
    pro_funded_from_week_1(s)
    s.trade(W(1, 1), W(1, 2), 500.0)
    s.trade(W(2, 0.5), W(2, 1), 200.0)
    s.eliminate(W(2, 2))
    s.revert(W(4, 1))
    s.run_until(W(5, 0.5))

    assert s.cpm.get_miner_bucket(HK, W(3)) == MinerBucket.PRO_FUNDED
    assert spans(s.payout(W(3, 3)))[-2:] == [
        ("PRO_FUNDED", (2, 0), (3, 0), 200.0),
        ("PRO_FUNDED", (3, 0), (3, 3), 0.0),
    ]


@pytest.mark.xfail(strict=True, reason=(
    "revert_elimination only marks the ELIMINATED entry reverted for PRO_FUNDED. Anywhere else the "
    "restored bucket opens a new segment at the revert time (PRO_CHALLENGE_FROM_STANDARD switches_account, "
    "so it also starts a new account), which drops the PnL of the week cut short by the elimination "
    "and restarts the high water mark at zero."))
def test_a_reverted_pro_challenge_funded_elimination_resumes_its_segment(scenario):
    s = scenario
    s.trade(W(0, 1), W(0, 2), 1_000.0)
    s.trade(W(1, 0.5), W(1, 1), 500.0)
    s.eliminate(W(1, 2))
    s.revert(W(2, 1))
    s.trade(W(2, 2), W(2, 3), 100.0)
    s.run_until(W(3, 0.5))

    assert [r['payout'] for r in s.payout(W(3))['weekly_settlements']] == [200.0, 100.0, 20.0]


# ── Instant payouts: a cut splits the week, and what it paid is not owed again ────

def cut(at_ms: int, paid_usd: float) -> dict:
    return {'cut_ms': at_ms, 'payout_usd': paid_usd}


def test_no_instant_payouts_leave_the_payout_unchanged(scenario):
    s = scenario
    pro_funded_from_week_1(s)
    s.trade(W(1, 1), W(1, 2), 500.0)
    s.run_until(W(2, 0.5))

    result = s.payout(W(2))
    assert s.payout(W(2), instant_payouts=[]) == result
    assert result['instant_paid_usd'] == 0.0
    assert all(r['instant_paid'] == 0.0 for r in result['weekly_settlements'])


def test_an_instant_payout_splits_its_week_and_only_the_rest_is_still_owed(scenario):
    s = scenario
    pro_funded_from_week_1(s)
    s.trade(W(1, 1), W(1, 2), 500.0)
    s.trade(W(1, 4), W(1, 5), 300.0)
    s.run_until(W(2, 0.5))
    without = s.payout(W(2), start_ms=W(1))

    result = s.payout(W(2), start_ms=W(1), instant_payouts=[cut(W(1, 3), 500.0)])
    assert spans(result)[1:] == [("PRO_FUNDED", (1, 0), (1, 3), 500.0), ("PRO_FUNDED", (1, 3), (2, 0), 300.0)]
    assert [r['instant_paid'] for r in result['weekly_settlements'][1:]] == [500.0, 0.0]
    assert (result['payout'], result['instant_paid_usd']) == (300.0, 500.0)
    assert result['payout'] + result['instant_paid_usd'] == pytest.approx(without['payout'])
    # The challenge week before the cut's week is left to the weekly payout
    assert s.payout(W(2), instant_payouts=[cut(W(1, 3), 500.0)])['instant_paid_usd'] == 500.0


def test_a_loss_after_an_instant_payout_is_won_back_before_anything_more_is_paid(scenario):
    """Paid 500 at the cut, then down 200 and up 300: only the 100 above the cut is owed. Without
    the split the week would close its high water mark at 300 and pay the 200 recovery twice."""
    s = scenario
    pro_funded_from_week_1(s)
    s.trade(W(1, 1), W(1, 2), 500.0)
    s.trade(W(1, 4), W(1, 5), -200.0)
    s.trade(W(2, 1), W(2, 2), 300.0)
    s.run_until(W(3, 0.5))

    result = s.payout(W(3), start_ms=W(1), instant_payouts=[cut(W(1, 3), 500.0)])
    assert [r['payout'] for r in result['weekly_settlements'][1:]] == [500.0, 0.0, 100.0]
    assert (result['payout'], result['instant_paid_usd']) == (100.0, 500.0)


def test_a_breach_after_an_instant_payout_only_withholds_what_was_made_after_it(scenario):
    s = scenario
    pro_funded_from_week_1(s)
    s.trade(W(1, 1), W(1, 2), 500.0)
    s.trade(W(1, 3.5), W(1, 4), 300.0)
    s.run_until(W(3, 0.5), breach_days=(W(1, 5),))

    result = s.payout(W(3), start_ms=W(1), instant_payouts=[cut(W(1, 3), 500.0)])
    paid, after_cut, week_2 = result['weekly_settlements'][1:]
    assert (paid['payout'], paid['weekly_penalty'], paid['deferred']) == (500.0, 1.0, 0.0)
    assert (after_cut['payout'], after_cut['deferred'], after_cut['deferred_balance']) == (0.0, 300.0, 300.0)
    assert (week_2['payout'], week_2['deferred_released']) == (300.0, 300.0)
    assert (result['payout'], result['instant_paid_usd']) == (300.0, 500.0)


def test_two_instant_payouts_in_one_week(scenario):
    s = scenario
    pro_funded_from_week_1(s)
    s.trade(W(1, 1), W(1, 1.5), 200.0)
    s.trade(W(1, 2.5), W(1, 3), 300.0)
    s.trade(W(1, 5), W(1, 6), 100.0)
    s.run_until(W(2, 0.5))

    result = s.payout(W(2), start_ms=W(1), instant_payouts=[cut(W(1, 4), 300.0), cut(W(1, 2), 200.0)])
    assert spans(result)[1:] == [
        ("PRO_FUNDED", (1, 0), (1, 2), 200.0),
        ("PRO_FUNDED", (1, 2), (1, 4), 300.0),
        ("PRO_FUNDED", (1, 4), (2, 0), 100.0),
    ]
    assert (result['payout'], result['instant_paid_usd']) == (100.0, 500.0)


def test_an_instant_payout_before_a_promotion_is_netted_from_the_payout_record(scenario):
    """The record is pinned without the cut, so the amount the instant payout paid is taken off
    the record's week instead."""
    s = scenario
    s.trade(W(0, 1), W(0, 2), 1_000.0)
    s.trade(W(0, 4), W(0, 5), 500.0)
    s.promote(W(0, 6))
    s.run_until(W(1, 0.5))

    result = s.payout(W(1), instant_payouts=[cut(W(0, 3), 200.0)])
    record_row = result['weekly_settlements'][0]
    assert (record_row['payout_record'], record_row['payout'], record_row['instant_paid']) == (True, 300.0, 200.0)
    assert (result['payout'], result['instant_paid_usd']) == (100.0, 200.0)



# ── The payout table the weights read ─────────────────────────────────────────

def _entity_view(s: Scenario, collateral=(1.0, 1.0)):
    """The scenario's EntityManager answering for an entity holding HK, with a live collateral factor."""
    em = s.em
    em.get_entity_data = lambda hk: (SimpleNamespace(subaccounts={1: SimpleNamespace(synthetic_hotkey=HK)},
                                                     collateral_factor_by_week=em._factors)
                                     if hk == "entity" else SimpleNamespace(subaccounts={1: {'id': 1}}))
    em._factors = {}
    em._entity_collateral_client = SimpleNamespace(compute_entity_required_collateral=lambda _hk: collateral[1],
                                                   get_cached_collateral=lambda _hk: collateral[0])
    em._get_entity_lock = lambda _hk: contextlib.nullcontext()
    em._write_entities_from_memory_to_disk = lambda: None
    return em


def test_the_payout_table_holds_the_weeks_the_endpoint_pays(scenario):
    """E34: the weights' owed per closed week is the endpoint's payout, times the entity's collateral factor."""
    s = scenario
    pro_funded_from_week_1(s)
    s.trade(W(1, 1), W(1, 2), 500.0)
    s.trade(W(2, 1), W(2, 2), 100.0)
    s.run_until(W(3, 0.5), breach_days=(W(1, 3),))
    em = _entity_view(s, collateral=(50.0, 100.0))

    table = em.payout_rows_for_payee("entity", W(3))
    endpoint = s.payout(W(3))
    by_week = lambda rows: {r['start_ms']: round(r['payout'], 6) for r in rows}
    assert by_week(table['rows']) == by_week(endpoint['weekly_settlements']) == {W(0): 200.0, W(1): 0.0, W(2): 600.0}
    assert table['first_earning_week_ms'] == W(0)
    assert table['collateral_factor_by_week'] == {W(0): 0.5, W(1): 0.5, W(2): 0.5}

    from vali_objects.scoring.debt_based_scoring import DebtBasedScoring
    target = DebtBasedScoring.payout_table_target(table, [], W(3))
    assert (target['owed_current_week'], target['overflow'], target['target']) == (300.0, 0.0, 300.0)


def test_a_collateral_change_does_not_restate_closed_weeks(scenario):
    """E33 / D23: a closed week keeps the factor frozen when it was first read after closing."""
    s = scenario
    pro_funded_from_week_1(s)
    s.trade(W(1, 1), W(1, 2), 500.0)
    s.run_until(W(2, 0.5))
    em = _entity_view(s, collateral=(50.0, 100.0))
    assert em.payout_rows_for_payee("entity", W(2))['collateral_factor_by_week'] == {W(0): 0.5, W(1): 0.5}

    em._entity_collateral_client = SimpleNamespace(compute_entity_required_collateral=lambda _hk: 100.0,
                                                   get_cached_collateral=lambda _hk: 100.0)
    s.trade(W(2, 1), W(2, 2), 100.0)
    s.run_until(W(3, 0.5))
    assert em.payout_rows_for_payee("entity", W(3))['collateral_factor_by_week'] == {W(0): 0.5, W(1): 0.5, W(2): 1.0}


def test_an_override_on_a_closed_week_reaches_the_overflow(scenario):
    """E28: raising a closed week's payout raises what emissions still owe, on the next cycle."""
    from vali_objects.scoring.debt_based_scoring import DebtBasedScoring
    s = scenario
    pro_funded_from_week_1(s)
    s.trade(W(1, 1), W(1, 2), 500.0)
    s.trade(W(2, 1), W(2, 2), 100.0)
    s.run_until(W(3, 0.5))
    em = _entity_view(s)
    # Emissions from W(1) on paid the 200 of the challenge week and the 500 of week 1 exactly
    emissions = [SimpleNamespace(chunk_start_ms=W(0), chunk_emissions_usd=0.0),
                 SimpleNamespace(chunk_start_ms=W(1, 1), chunk_emissions_usd=700.0)]
    before = DebtBasedScoring.payout_table_target(em.payout_rows_for_payee("entity", W(3)), emissions, W(3))
    assert (before['overflow'], before['target']) == (0.0, 100.0)

    assert s.cpm.admin_set_payout_override(HK, W(1), W(1), 650.0, now_ms=W(3, 0.5))[0]
    after = DebtBasedScoring.payout_table_target(em.payout_rows_for_payee("entity", W(3)), emissions, W(3))
    assert (after['overflow'], after['target']) == (150.0, 250.0)
    assert [w['unpaid'] for w in after['weeks']] == [0.0, 150.0, 100.0]


def test_wiping_a_debt_ledger_leaves_the_owed_weeks_and_the_start_alone(scenario):
    """E32: the table is built from segments, records and frozen rows, so a ledger restarted after the weeks
    froze moves neither the payee's start nor any earlier week."""
    s = scenario
    pro_funded_from_week_1(s)
    s.trade(W(1, 1), W(1, 2), 500.0)
    s.trade(W(2, 1), W(2, 2), 100.0)
    s.run_until(W(3, 0.5))
    em = _entity_view(s)
    before = em.payout_rows_for_payee("entity", W(3))

    em._debt_ledger_client = SimpleNamespace(get_ledger=lambda _hk: None)
    after = em.payout_rows_for_payee("entity", W(3))
    by_week = lambda table: {r['start_ms']: r['payout'] for r in table['rows']}
    assert by_week(after) == by_week(before) == {W(0): 200.0, W(1): 500.0, W(2): 100.0}
    assert after['first_earning_week_ms'] == before['first_earning_week_ms'] == W(0)


# ── A standard miner: the same segments, paid to its own hotkey ───────────────

@pytest.fixture
def standard_miner(scenario):
    """The scenario's hotkey as a standard miner: a real hotkey with a 100K account inside a 500K pro account,
    its Grow multiplier 1.0, paid to itself rather than an entity."""
    from vali_objects.miner_account.standard_miner import StandardMinerAccount
    s = scenario
    record = StandardMinerAccount(opened_at_ms=MON - WEEK, opening_leverage_tier=2, asset_class="crypto",
                                  account_size=100_000.0, locked_theta=70.0, opening_price_usd=7.857,
                                  pro_account_size=500_000.0, trading_account_size=500_000.0, payout_scale=1.0)
    s.cpm._miner_account_client.get_standard_account.return_value = record
    s.cpm._entity_client.get_payout_scale.side_effect = AssertionError("a standard miner's scale is on its record")
    s.em.get_entity_data = lambda _hk: None
    with patch("vali_objects.challenge_period.challengeperiod_manager.is_synthetic_hotkey", return_value=False):
        yield s


def test_a_standard_miner_is_paid_per_segment_like_a_subaccount(standard_miner):
    """Its Grow segment is pinned at the scale on its record, PRO_FUNDED starts from zero, a soft breach withholds
    its week until a clean one: the payout table the weights read holds the same weeks as a subaccount's."""
    from vali_objects.scoring.debt_based_scoring import DebtBasedScoring
    s = standard_miner
    pro_funded_from_week_1(s)
    s.trade(W(1, 1), W(1, 2), 500.0)
    s.trade(W(2, 1), W(2, 2), 100.0)
    s.run_until(W(3, 0.5), breach_days=(W(1, 3),))

    grow = s.segment(MinerBucket.PRO_CHALLENGE_FROM_STANDARD, MON)
    assert grow.payout_scale == pytest.approx(SCALE) and grow.payout_record['payout_usd'] == pytest.approx(200.0)
    table = s.em.payout_rows_for_payee(HK, W(3))
    assert [(r['start_ms'], r['payout']) for r in table['rows']] == [(W(0), 200.0), (W(1), 0.0), (W(2), 600.0)]
    assert table['collateral_factor_by_week'] == {}

    # E28 / E34 for a standard miner: what it is owed is the table, and a raised closed week reaches the overflow
    emissions = [SimpleNamespace(chunk_start_ms=W(0), chunk_emissions_usd=0.0),
                 SimpleNamespace(chunk_start_ms=W(1, 1), chunk_emissions_usd=200.0)]
    before = DebtBasedScoring.payout_table_target(table, emissions, W(3))
    assert (before['owed_current_week'], before['overflow'], before['target']) == (600.0, 0.0, 600.0)
    assert s.cpm.admin_set_payout_override(HK, W(1), W(1), 250.0, now_ms=W(3, 0.5))[0]
    after = DebtBasedScoring.payout_table_target(s.em.payout_rows_for_payee(HK, W(3)), emissions, W(3))
    assert (after['overflow'], after['target']) == (250.0, 850.0)
