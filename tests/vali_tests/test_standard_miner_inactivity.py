"""
The inactivity check on standard accounts (EliminationManager.handle_idle_miners). One with no live order is read with
its archived orders (a move to a new stage archives its positions) and counted from the last of them, an admin
reopening restarting the count. One with no order at all, never traded or reset, is left alone like any miner without
orders: it earns nothing, so it is the first to be deregistered. Miners on the existing rules and entity subaccounts
are checked as before.
"""
import threading
from unittest.mock import MagicMock

from tests.vali_tests.base_objects.test_base import TestBase
from time_util.time_util import TimeUtil
from vali_objects.enums.elimination_reason_enum import EliminationReason
from vali_objects.enums.miner_bucket_enum import MinerBucket
from vali_objects.enums.order_type_enum import OrderType
from vali_objects.miner_account.standard_miner import StandardMinerAccount
from vali_objects.utils.elimination.elimination_manager import EliminationManager
from vali_objects.vali_config import TradePair, ValiConfig
from vali_objects.vali_dataclasses.order import Order
from vali_objects.vali_dataclasses.position import Position

DAY_MS = ValiConfig.DAILY_MS
IDLE_MS = ValiConfig.IDLE_MINER_MAXIMUM_MS  # 60 days
NOW_MS = TimeUtil.now_in_millis()
HOTKEY = "standard_miner_hotkey"
OTHER = "other_standard_miner_hotkey"
LEGACY = "legacy_miner_hotkey"
SUBACCOUNT = "entity_hotkey_1"
OPENING = dict(opened_at_ms=NOW_MS - 3 * IDLE_MS, opening_leverage_tier=3, asset_class="all_markets",
               account_size=25_000.0, locked_theta=10.0, opening_price_usd=25.0)


def record(**overrides) -> StandardMinerAccount:
    return StandardMinerAccount(**{**OPENING, **overrides})


def position(hotkey: str, order_ms: int) -> Position:
    """A position with one order, at order_ms."""
    return Position(miner_hotkey=hotkey, position_uuid=f"{hotkey}_{order_ms}", open_ms=order_ms,
                    trade_pair=TradePair.BTCUSD, position_type=OrderType.LONG,
                    orders=[Order(price=60000, processed_ms=order_ms, order_uuid=f"{hotkey}_{order_ms}",
                                  trade_pair=TradePair.BTCUSD, order_type=OrderType.LONG, leverage=0.1)])


class TestStandardAccountInactivity(TestBase):

    def setUp(self):
        super().setUp()
        m = EliminationManager.__new__(EliminationManager)
        m.eliminations = {}
        m._challenge_period_client = MagicMock()
        m._position_client = MagicMock()
        m._miner_account_client = MagicMock()
        m.append_elimination_row = MagicMock()
        self.m = m

    def _check(self, records=None, staged=(), live=None, archived=None) -> dict:
        """Run the check on `records`, the standard accounts by hotkey, with `staged` the hotkeys in an active stage and
        `live` / `archived` the order times of each hotkey's positions. Returns the elimination times by hotkey."""
        live, archived = live or {}, archived or {}
        self.m._miner_account_client.get_standard_accounts.return_value = records or {}
        self.m._challenge_period_client.get_hotkeys_by_bucket.return_value = list(staged)

        def positions_for(hotkeys, only_open_positions=False, archived_positions=False):
            return {hotkey: [position(hotkey, ms) for ms in
                             live.get(hotkey, []) + (archived.get(hotkey, []) if archived_positions else [])]
                    for hotkey in hotkeys}
        self.m._position_client.get_positions_for_hotkeys.side_effect = positions_for

        self.m.handle_idle_miners()
        eliminated = {}
        for call in self.m.append_elimination_row.call_args_list:
            self.assertEqual(call.kwargs["reason"], EliminationReason.INACTIVE)
            eliminated[call.kwargs["hotkey"]] = call.kwargs["elimination_time_ms"]
        return eliminated

    def test_an_account_that_never_traded_is_never_eliminated_for_inactivity(self):
        # Opened long ago, in SUBACCOUNT_CHALLENGE as the opening leaves it, or in no stage
        self.assertEqual(self._check({HOTKEY: record(), OTHER: record()}, staged=(HOTKEY,)), {})

    def test_an_admin_reopening_restarts_the_count(self):
        # Both idle since a stage move long ago; one was reopened more than 60 days ago, the other yesterday
        old, reopened = NOW_MS - 2 * IDLE_MS, NOW_MS - IDLE_MS - DAY_MS
        eliminated = self._check({HOTKEY: record(reopened_at_ms=reopened),
                                  OTHER: record(reopened_at_ms=NOW_MS - DAY_MS)},
                                 staged=(HOTKEY, OTHER), archived={HOTKEY: [old], OTHER: [old]})
        self.assertEqual(eliminated, {HOTKEY: reopened + IDLE_MS})

    def test_an_account_idle_since_a_stage_move_counts_from_its_last_archived_order(self):
        # Both opened long ago, and a move to Earn archived their positions: the last order was more than 60 days ago
        # for one, a day ago for the other
        last_order = NOW_MS - IDLE_MS - DAY_MS
        eliminated = self._check({HOTKEY: record(), OTHER: record()}, staged=(HOTKEY, OTHER),
                                 archived={HOTKEY: [last_order - DAY_MS, last_order], OTHER: [NOW_MS - DAY_MS]})
        self.assertEqual(eliminated, {HOTKEY: last_order + IDLE_MS})

    def test_an_account_in_a_stage_with_no_order_at_all_is_left_alone(self):
        # An admin reset deletes every position, live and archived, and leaves the account in its stage
        self.assertEqual(self._check({HOTKEY: record()}, staged=(HOTKEY,)), {})

    def test_a_closed_or_eliminated_account_is_not_checked(self):
        # Both idle since a stage move more than 60 days ago
        old = NOW_MS - IDLE_MS - DAY_MS
        self.m.eliminations = {OTHER: MagicMock()}
        self.assertEqual(self._check({HOTKEY: record(closed_at_ms=NOW_MS - IDLE_MS), OTHER: record()},
                                     staged=(HOTKEY, OTHER), archived={HOTKEY: [old], OTHER: [old]}), {})

    def test_a_live_order_is_read_as_before(self):
        # A recent live order keeps an account whose archived orders are old, an old one eliminates it from that order,
        # and archived positions are read only for an account with no live order
        old = NOW_MS - IDLE_MS - DAY_MS
        eliminated = self._check({HOTKEY: record(), OTHER: record()}, staged=(HOTKEY, OTHER),
                                 live={HOTKEY: [NOW_MS - DAY_MS], OTHER: [old]}, archived={HOTKEY: [old], OTHER: [old]})
        self.assertEqual(eliminated, {OTHER: old + IDLE_MS})
        for call in self.m._position_client.get_positions_for_hotkeys.call_args_list:
            self.assertFalse(call.kwargs.get("archived_positions", False))

    def test_miners_without_a_standard_account_are_checked_as_before(self):
        # A miner on the existing rules and an entity subaccount in a stage, with no live order and old archived ones
        old = NOW_MS - IDLE_MS - DAY_MS
        self.assertEqual(self._check(staged=(LEGACY, SUBACCOUNT), archived={LEGACY: [old], SUBACCOUNT: [old]}), {})
        self.assertEqual(self.m._position_client.get_positions_for_hotkeys.call_count, 1)


class TestIdleAccountElimination(TestBase):
    """The elimination of an account idle since a stage move archived its positions, through append_elimination_row:
    with no drawdown nothing is slashed, so all its collateral comes back on withdrawal, and its record closes, which
    frees its slot."""

    def setUp(self):
        super().setUp()
        self.record = record()
        self.last_order_ms = NOW_MS - IDLE_MS - DAY_MS
        m = EliminationManager.__new__(EliminationManager)
        m.eliminations = {}
        m.eliminations_lock = threading.Lock()
        m._eliminations_in_progress = set()
        m._slashed_before_row = {}
        m._save_eliminations_to_disk = MagicMock()
        m._perf_ledger_client = MagicMock()
        m._perf_ledger_client.filtered_ledger_for_scoring.return_value = {}
        m._challenge_period_client = MagicMock()
        m._challenge_period_client.get_hotkeys_by_bucket.return_value = [HOTKEY]
        m._challenge_period_client.get_miner_bucket.return_value = None
        m._challenge_period_client.get_drawdown_stats.return_value = None
        m._entity_collateral_client = MagicMock()
        m._limit_order_client = MagicMock()
        m._position_client = MagicMock()
        m._position_client.get_positions_for_hotkeys.side_effect = lambda hotkeys, archived_positions=False, **kwargs: {
            hotkey: [position(hotkey, self.last_order_ms)] if archived_positions else [] for hotkey in hotkeys}
        m._miner_account_client = MagicMock()
        m._miner_account_client.get_standard_accounts.return_value = {HOTKEY: self.record}
        m._miner_account_client.get_standard_account.side_effect = (
            lambda hotkey: self.record if hotkey == HOTKEY else None)
        m._contract_client = MagicMock()
        self.m = m

    def test_nothing_is_slashed_and_the_account_closes(self):
        self.m.handle_idle_miners()
        row = self.m.eliminations[HOTKEY]
        self.assertEqual(row.reason, EliminationReason.INACTIVE.value)
        self.assertEqual(row.elimination_initiated_time_ms, self.last_order_ms + IDLE_MS)
        self.assertTrue(row.collateral_slashed)
        self.m._contract_client.slash_miner_collateral.assert_not_called()
        self.m._contract_client.slash_miner_collateral_proportion.assert_not_called()
        self.m._miner_account_client.close_standard_account.assert_called_once_with(
            HOTKEY, row.elimination_initiated_time_ms, reason=EliminationReason.INACTIVE.value)
        self.m._miner_account_client.set_miner_bucket.assert_called_once_with(HOTKEY, MinerBucket.ELIMINATED)
