"""
Standard accounts that burn their collateral at opening (from ValiConfig.STANDARD_MINER_BURN_START_MS on): the burn
of the collateral the account is sized on, the rest of the deposit withdrawable freely, no slash on any elimination,
the refund decided when the account ends (its dollar cost, when it was closed or went inactive with net PnL since
funded above that cost; nothing otherwise), the signed close, and the refund paid through the weights over
STANDARD_MINER_REFUND_PAYOUT_DAYS days. Every service is mocked: no test servers are started.
"""
import json
import threading
import unittest
import uuid
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from bittensor_wallet import Keypair
from flask import Flask

from tests.vali_tests.base_objects.test_base import TestBase
from time_util.time_util import MS_IN_WEEK, TimeUtil
from vali_objects.contract.validator_contract_manager import ValidatorContractManager
from vali_objects.enums.elimination_reason_enum import EliminationReason
from vali_objects.enums.miner_bucket_enum import MinerBucket
from vali_objects.miner_account.miner_account_manager import MinerAccountManager
from vali_objects.miner_account.standard_miner import (REFUND_KEEPING_REASONS, StandardMinerAccount, funded_since_ms,
                                                       net_pnl_since_usd, refund_earned_usd)
from vali_objects.scoring.debt_based_scoring import DebtBasedScoring, PayoutSettlement
from vali_objects.scoring.weight_calculator_manager import WeightCalculatorManager
from vali_objects.utils.elimination.elimination_manager import EliminationManager
from vali_objects.vali_config import RPCConnectionMode, ValiConfig
from vali_objects.vali_dataclasses.ledger.debt.debt_ledger import DebtCheckpoint, DebtLedger
from vanta_api.nonce_manager import NonceManager
from vanta_api.validator_rest_server import ValidatorRestServer
from vanta_cli.src.commands.account import close_request

HOTKEY = "standard_miner_hotkey"
MOTHERSHIP = "mothership_hotkey"
COLDKEY = "miner_coldkey"
NOW_MS = 1_700_000_000_000
DAY_MS = 24 * 60 * 60 * 1000
LOCKED = 5.0
PRICE = 100.0
COST = LOCKED * PRICE  # $500: what the account cost, and the refund it can earn
FUNDED_MS = NOW_MS + 10 * DAY_MS
OPENING = dict(opened_at_ms=NOW_MS, opening_leverage_tier=3, asset_class="crypto", account_size=50_000.0,
               locked_theta=LOCKED, opening_price_usd=PRICE)
HISTORY = [{"bucket": MinerBucket.SUBACCOUNT_CHALLENGE.value, "start_time_ms": NOW_MS, "reverted_ms": None},
           {"bucket": MinerBucket.SUBACCOUNT_FUNDED.value, "start_time_ms": FUNDED_MS, "reverted_ms": None}]
ACCOUNT_CLOSED = EliminationReason.ACCOUNT_CLOSED


def record(**overrides) -> StandardMinerAccount:
    return StandardMinerAccount(**{**OPENING, **overrides})


def burned(**overrides) -> StandardMinerAccount:
    return record(burned_theta=LOCKED, **overrides)


def position(open_ms, realized=0.0, unrealized=0.0, fees=0.0, credits=(), unapplied_credits=(), debits=()):
    dividends = ([SimpleNamespace(type="long_credit", amount=a, applied=True) for a in credits]
                 + [SimpleNamespace(type="long_credit", amount=a, applied=False) for a in unapplied_credits]
                 + [SimpleNamespace(type="short_debit", amount=a, applied=True) for a in debits])
    return SimpleNamespace(open_ms=open_ms, realized_pnl=realized, unrealized_pnl=unrealized, total_fees=fees,
                           dividend_history=dividends)


class TestTheRecord(TestBase):

    def test_the_burn_and_the_refund_are_kept_and_checked(self):
        account = burned(closed_at_ms=NOW_MS + 1, refund_usd=COST)
        self.assertTrue(account.burns_collateral)
        self.assertAlmostEqual(account.cost_usd, COST)
        self.assertEqual(StandardMinerAccount.from_dict(account.to_dict()), account)
        self.assertFalse(record().burns_collateral)
        self.assertIsNone(record().cost_usd)
        self.assertEqual(record(refund_usd=0).refund_usd, 0.0)
        for bad in (dict(burned_theta=0.0), dict(burned_theta=-1.0), dict(burned_theta=True), dict(refund_usd=-1.0),
                    dict(refund_usd=float("nan")), dict(refund_usd=False)):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    record(**bad)

    def test_a_decided_refund_is_a_later_stage(self):
        closed = burned(closed_at_ms=NOW_MS + 1)
        decided = replace(closed, refund_usd=0.0)
        self.assertTrue(decided.supersedes(closed))
        self.assertFalse(closed.supersedes(decided))
        self.assertTrue(closed.supersedes(burned()))
        # A later reopening still outranks a decided close
        self.assertTrue(burned(reopened_at_ms=NOW_MS + 2).supersedes(decided))


class TestTheRefundRule(TestBase):

    def test_funded_since_is_the_first_funded_entry_not_reverted(self):
        self.assertEqual(funded_since_ms(HISTORY), FUNDED_MS)
        self.assertIsNone(funded_since_ms(HISTORY[:1]))
        self.assertIsNone(funded_since_ms(None))
        reverted = [HISTORY[0], {**HISTORY[1], "reverted_ms": FUNDED_MS + 1},
                    {"bucket": MinerBucket.SUBACCOUNT_FUNDED.value, "start_time_ms": FUNDED_MS + 5 * DAY_MS}]
        self.assertEqual(funded_since_ms(reverted), FUNDED_MS + 5 * DAY_MS)
        # Grow and Pro come after the funded entry: still counted from it
        later = HISTORY + [{"bucket": MinerBucket.PRO_CHALLENGE_FROM_STANDARD.value, "start_time_ms": FUNDED_MS + DAY_MS},
                           {"bucket": MinerBucket.PRO_FUNDED.value, "start_time_ms": FUNDED_MS + 2 * DAY_MS}]
        self.assertEqual(funded_since_ms(list(reversed(later))), FUNDED_MS)

    def test_net_pnl_counts_the_positions_opened_since_funded_net_of_fees_with_the_credits_paid(self):
        positions = [
            position(NOW_MS, realized=10_000.0),  # the challenge: never counted
            position(FUNDED_MS, realized=400.0, fees=20.0, credits=(5.0,), unapplied_credits=(7.0,), debits=(3.0,)),
            position(FUNDED_MS + DAY_MS, realized=-100.0, unrealized=50.0, fees=10.0),  # an archived Grow position
        ]
        self.assertAlmostEqual(net_pnl_since_usd(positions, FUNDED_MS), 400.0 - 20.0 + 5.0 - 100.0 + 50.0 - 10.0)
        self.assertEqual(net_pnl_since_usd([], FUNDED_MS), 0.0)

    def test_only_a_close_or_inactivity_above_the_cost_earns_the_refund(self):
        self.assertEqual(REFUND_KEEPING_REASONS, {ACCOUNT_CLOSED, EliminationReason.INACTIVE})
        account = burned()
        for reason in REFUND_KEEPING_REASONS:
            with self.subTest(reason=reason):
                self.assertAlmostEqual(refund_earned_usd(account, reason, COST + 0.01), COST)
                self.assertEqual(refund_earned_usd(account, reason, COST), 0.0)  # it has to exceed the cost
                self.assertEqual(refund_earned_usd(account, reason, -1_000.0), 0.0)
                self.assertEqual(refund_earned_usd(account, reason, None), 0.0)  # never funded
        for reason in (EliminationReason.DEREGISTERED, EliminationReason.FAILED_FUNDED_PERIOD_EOD_DRAWDOWN,
                       EliminationReason.PLAGIARISM, EliminationReason.ZOMBIE, EliminationReason.MARTINGALE):
            with self.subTest(reason=reason):
                self.assertEqual(refund_earned_usd(account, reason, 1_000_000.0), 0.0)


class TestTheRefundOnTheRecord(TestBase):
    """The mothership alone records a refund, once, on a closed account that burned its collateral; a copy read before
    the decision keeps it, and an admin reopening clears it."""

    def setUp(self):
        super().setUp()
        mothership_hotkey = patch.object(ValiConfig, "MOTHERSHIP_HOTKEY_TESTNET", MOTHERSHIP)
        mothership_hotkey.start()
        self.addCleanup(mothership_hotkey.stop)
        self.mothership = self._manager(is_mothership=True)
        self.mothership._broadcast_to_validators = Mock()
        self.peer = self._manager(is_mothership=False)

    def _manager(self, is_mothership) -> MinerAccountManager:
        manager = MinerAccountManager(running_unit_tests=True, connection_mode=RPCConnectionMode.LOCAL, is_testnet=True)
        manager.is_mothership = is_mothership
        manager.sync_miner_account_sizes_data({})
        self.addCleanup(manager.sync_miner_account_sizes_data, {})
        return manager

    def test_the_mothership_records_a_refund_once_on_a_closed_burned_account(self):
        self.mothership.open_standard_account(HOTKEY, burned())
        self.assertFalse(self.mothership.set_standard_refund(HOTKEY, COST))  # still open
        self.mothership.close_standard_account(HOTKEY, NOW_MS + 5)
        self.assertTrue(self.mothership.set_standard_refund(HOTKEY, COST))
        self.assertTrue(self.mothership.set_standard_refund(HOTKEY, 0.0))  # decided already: stands
        self.assertEqual(self.mothership.get_standard_account(HOTKEY), burned(closed_at_ms=NOW_MS + 5, refund_usd=COST))
        # An account on the old rules has no refund to decide
        self.mothership.open_standard_account("old_rules", record())
        self.mothership.close_standard_account("old_rules", NOW_MS + 5)
        self.assertFalse(self.mothership.set_standard_refund("old_rules", COST))
        self.assertIsNone(self.mothership.get_standard_account("old_rules").refund_usd)

    def test_a_peer_waits_for_the_mothership(self):
        self.peer.open_standard_account(HOTKEY, burned(closed_at_ms=NOW_MS + 5))
        self.assertFalse(self.peer.set_standard_refund(HOTKEY, COST))
        self.assertIsNone(self.peer.get_standard_account(HOTKEY).refund_usd)

    def test_a_copy_read_before_the_decision_keeps_it_and_a_reopening_clears_it(self):
        self.mothership.open_standard_account(HOTKEY, burned())
        self.mothership.close_standard_account(HOTKEY, NOW_MS + 5)
        stale = self.mothership.get_standard_account(HOTKEY)
        self.mothership.set_standard_refund(HOTKEY, COST)
        self.mothership.set_standard_account(HOTKEY, replace(stale, trading_account_size=50_000.0))
        self.assertEqual(self.mothership.get_standard_account(HOTKEY).refund_usd, COST)
        # A copy read while it was open keeps the close and the refund
        self.mothership.set_standard_account(HOTKEY, burned())
        self.assertEqual(self.mothership.get_standard_account(HOTKEY).refund_usd, COST)
        self.assertTrue(self.mothership.get_standard_account(HOTKEY).is_closed)
        self.assertTrue(self.mothership.reopen_standard_account(HOTKEY, NOW_MS + 7))
        reopened = self.mothership.get_standard_account(HOTKEY)
        self.assertFalse(reopened.is_closed)
        self.assertIsNone(reopened.refund_usd)


def bare_contract_manager() -> ValidatorContractManager:
    m = object.__new__(ValidatorContractManager)
    m.is_mothership = True
    m.is_testnet = False
    m.running_unit_tests = False
    m._account_locks = {}
    m._account_locks_guard = threading.Lock()
    m._burned_without_record = {}
    return m


class TestTheOpeningBurn(TestBase):
    """From the start date on, an opening burns the locked theta before the record is written; before it, or with the
    switch off, nothing changes."""

    def setUp(self):
        super().setUp()
        m = bare_contract_manager()
        m._standard_miner_opening = MagicMock(return_value=(record(), False))
        m.slash_miner_collateral = MagicMock(return_value=True)
        m._challenge_period_client = MagicMock()
        m._challenge_period_client.has_miner.return_value = False
        m._trade_all_markets = MagicMock()
        m._miner_account_client = MagicMock()
        m._miner_account_client.open_standard_account.side_effect = lambda hotkey, rec: rec
        m._broadcast_standard_miner_opening = MagicMock()
        m._add_opening_state = MagicMock()
        self.m = m

    def _start(self, mainnet=None, testnet=None):
        for name, value in (("STANDARD_MINER_BURN_START_MS", mainnet), ("STANDARD_MINER_BURN_START_MS_TESTNET", testnet)):
            switch = patch.object(ValiConfig, name, value)
            switch.start()
            self.addCleanup(switch.stop)

    def test_off_or_before_the_start_nothing_is_burned(self):
        for mainnet in (None, NOW_MS + 1):
            with self.subTest(start=mainnet):
                self._start(mainnet=mainnet, testnet=NOW_MS)
                self.m.slash_miner_collateral.reset_mock()
                opened, message, account = self.m.open_standard_miner_account(HOTKEY, 3)
                self.assertTrue(opened, message)
                self.m.slash_miner_collateral.assert_not_called()
                self.assertIsNone(account["burned_theta"])
                self.assertIn("locking", message)

    def test_from_the_start_the_locked_theta_is_burned_and_recorded(self):
        self._start(mainnet=NOW_MS)
        opened, message, account = self.m.open_standard_miner_account(HOTKEY, 3)
        self.assertTrue(opened, message)
        self.m.slash_miner_collateral.assert_called_once_with(HOTKEY, LOCKED)
        self.assertEqual(account["burned_theta"], LOCKED)
        self.assertIn("burning", message)
        self.assertIn("$500.00", message)
        self.assertIn("withdraws freely", message)
        self.assertEqual(self.m._burned_without_record, {})
        self.m._broadcast_standard_miner_opening.assert_called_once_with(HOTKEY, burned())

    def test_the_testnet_reads_its_own_start(self):
        self._start(mainnet=None, testnet=NOW_MS)
        self.m.is_testnet = True
        _, _, account = self.m.open_standard_miner_account(HOTKEY, 3)
        self.assertEqual(account["burned_theta"], LOCKED)

    def test_a_burn_that_did_not_land_opens_nothing(self):
        self._start(mainnet=NOW_MS)
        self.m.slash_miner_collateral.return_value = False
        opened, message, account = self.m.open_standard_miner_account(HOTKEY, 3)
        self.assertFalse(opened)
        self.assertIn("could not be burned", message)
        self.assertIsNone(account)
        self.m._miner_account_client.open_standard_account.assert_not_called()
        self.m._broadcast_standard_miner_opening.assert_not_called()

    def test_a_record_that_failed_to_write_after_the_burn_opens_on_retry_without_a_second_burn(self):
        self._start(mainnet=NOW_MS)
        self.m._miner_account_client.open_standard_account.side_effect = RuntimeError("miner account server down")
        with self.assertRaises(RuntimeError):
            self.m.open_standard_miner_account(HOTKEY, 3)
        self.assertEqual(self.m._burned_without_record, {HOTKEY: burned()})
        self.m._miner_account_client.open_standard_account.side_effect = lambda hotkey, rec: rec
        opened, message, account = self.m.open_standard_miner_account(HOTKEY, 3)
        self.assertTrue(opened, message)
        self.m.slash_miner_collateral.assert_called_once()
        self.m._standard_miner_opening.assert_called_once()
        self.assertEqual(account["burned_theta"], LOCKED)
        self.assertEqual(self.m._burned_without_record, {})

    def test_an_account_already_opened_is_not_burned_again(self):
        self._start(mainnet=NOW_MS)
        self.m._standard_miner_opening.return_value = (burned(), True)
        self.m._challenge_period_client.has_miner.return_value = True
        opened, message, _ = self.m.open_standard_miner_account(HOTKEY, 3)
        self.assertTrue(opened)
        self.assertIn("already opened", message)
        self.m.slash_miner_collateral.assert_not_called()


class TestFreeWithdrawals(TestBase):
    """What is left in the contract after the burn withdraws freely, open, eliminated or closed: nothing slashed, no
    close."""

    def setUp(self):
        super().setUp()
        m = bare_contract_manager()
        m.get_miner_collateral_balance = MagicMock(return_value=3.0)
        m._miner_account_client = MagicMock()
        m._elimination_client = MagicMock()
        self.m = m

    def test_the_rest_withdraws_freely_whatever_the_account_state(self):
        for account, elimination in ((burned(), None),
                                     (burned(closed_at_ms=NOW_MS), {"reason": ACCOUNT_CLOSED.value}),
                                     (burned(closed_at_ms=NOW_MS), {"reason": "MAX_TOTAL_DRAWDOWN",
                                                                    "collateral_slashed": False})):
            with self.subTest(account=account, elimination=elimination):
                self.m._miner_account_client.get_standard_account.return_value = account
                self.m._elimination_client.get_elimination.return_value = elimination
                result = self.m.query_withdrawal_request(3.0, HOTKEY)
                self.assertTrue(result["successfully_processed"], result)
                self.assertFalse(result["closes_account"])
                self.assertEqual(result["slashed_amount"], 0.0)
        self.assertFalse(self.m.query_withdrawal_request(3.5, HOTKEY)["successfully_processed"])


class TestTheClose(TestBase):
    """close_standard_miner_account: a burned account closes with ACCOUNT_CLOSED and nothing slashed, and says what it
    is refunded; an account on the old rules closes by withdrawal; an eliminated one earns nothing."""

    def setUp(self):
        super().setUp()
        m = bare_contract_manager()
        m._miner_account_client = MagicMock()
        m._miner_account_client.get_standard_account.return_value = burned()
        m._elimination_client = MagicMock()
        m._elimination_client.get_elimination.return_value = None
        m._elimination_client.append_elimination_row.side_effect = self._closes
        self.m = m
        self.refund = COST

    def _closes(self, **kwargs):
        self.m._elimination_client.get_elimination.return_value = {"reason": kwargs["reason"].value}
        self.m._miner_account_client.get_standard_account.return_value = burned(closed_at_ms=NOW_MS,
                                                                                refund_usd=self.refund)

    def test_a_burned_account_closes_with_nothing_slashed_and_its_refund(self):
        closed, message, account = self.m.close_standard_miner_account(HOTKEY)
        self.assertTrue(closed, message)
        kwargs = self.m._elimination_client.append_elimination_row.call_args.kwargs
        self.assertEqual((kwargs["hotkey"], kwargs["reason"], kwargs["slash_theta"]), (HOTKEY, ACCOUNT_CLOSED, 0.0))
        self.assertIn("refunded $500.00 over the next 7 days", message)
        self.assertEqual(account["refund_usd"], COST)
        # Closing again reports the same and writes nothing more
        closed, message, _ = self.m.close_standard_miner_account(HOTKEY)
        self.assertTrue(closed)
        self.m._elimination_client.append_elimination_row.assert_called_once()

    def test_no_refund_is_said_so(self):
        self.refund = 0.0
        closed, message, _ = self.m.close_standard_miner_account(HOTKEY)
        self.assertTrue(closed)
        self.assertIn("no refund", message)

    def test_what_cannot_close_this_way(self):
        self.m._miner_account_client.get_standard_account.return_value = None
        self.assertIn("no account", self.m.close_standard_miner_account(HOTKEY)[1])
        self.m._miner_account_client.get_standard_account.return_value = record()
        closed, message, _ = self.m.close_standard_miner_account(HOTKEY)
        self.assertFalse(closed)
        self.assertIn("withdrawing", message)
        self.m._miner_account_client.get_standard_account.return_value = burned()
        self.m._elimination_client.get_elimination.return_value = {"reason": "FAILED_FUNDED_PERIOD_EOD_DRAWDOWN"}
        closed, message, _ = self.m.close_standard_miner_account(HOTKEY)
        self.assertFalse(closed)
        self.assertIn("no refund", message)
        self.m._elimination_client.append_elimination_row.assert_not_called()
        self.m.is_mothership = False
        self.assertIn("mothership", self.m.close_standard_miner_account(HOTKEY)[1])

    def test_a_row_that_did_not_land_leaves_the_account_open(self):
        self.m._elimination_client.append_elimination_row.side_effect = None
        closed, message, _ = self.m.close_standard_miner_account(HOTKEY)
        self.assertFalse(closed)
        self.assertIn("not recorded", message)


class TestEliminationOfABurnedAccount(TestBase):
    """append_elimination_row on a bare EliminationManager: nothing is slashed for any reason, and once every position
    is closed the refund is decided from the net PnL since funded."""

    def setUp(self):
        super().setUp()
        m = EliminationManager.__new__(EliminationManager)
        m.eliminations = {}
        m.eliminations_lock = threading.Lock()
        m._eliminations_in_progress = set()
        m._slashed_before_row = {}
        m._save_eliminations_to_disk = MagicMock()
        m._perf_ledger_client = MagicMock()
        m._perf_ledger_client.filtered_ledger_for_scoring.return_value = {}
        m._challenge_period_client = MagicMock()
        m._challenge_period_client.get_miner_bucket.return_value = MinerBucket.SUBACCOUNT_FUNDED
        m._challenge_period_client.get_drawdown_stats.return_value = None
        m._challenge_period_client.get_bucket_history.return_value = HISTORY
        m._entity_collateral_client = MagicMock()
        m._limit_order_client = MagicMock()
        m._position_client = MagicMock()
        self.positions = [position(FUNDED_MS, realized=COST + 100.0)]
        m._position_client.get_positions_for_one_hotkey.side_effect = lambda hotkey, **kwargs: self.positions
        m._miner_account_client = MagicMock()
        self.held = burned()
        m._miner_account_client.get_standard_account.side_effect = lambda hotkey: self.held
        m._miner_account_client.close_standard_account.side_effect = self._close
        m._contract_client = MagicMock()
        self.m = m

    def _close(self, hotkey, closed_at_ms):
        self.held = replace(self.held, closed_at_ms=closed_at_ms)
        return True

    def _eliminate(self, reason, **kwargs):
        self.m.eliminations.clear()
        self.held = burned()
        self.m._miner_account_client.set_standard_refund.reset_mock()
        self.m.append_elimination_row(HOTKEY, reason, **kwargs)
        return self.m.eliminations[HOTKEY]

    def _refund(self):
        self.m._miner_account_client.set_standard_refund.assert_called_once()
        hotkey, refund = self.m._miner_account_client.set_standard_refund.call_args.args
        self.assertEqual(hotkey, HOTKEY)
        return refund

    def test_nothing_is_slashed_and_the_refund_follows_the_reason(self):
        for reason, kwargs, refund in (
            (ACCOUNT_CLOSED, dict(slash_theta=0.0), COST),
            (EliminationReason.INACTIVE, {}, COST),
            (EliminationReason.DEREGISTERED, {}, 0.0),
            (EliminationReason.FAILED_FUNDED_PERIOD_EOD_DRAWDOWN, dict(elimination_drawdown_pct=5.2), 0.0),
            (EliminationReason.PLAGIARISM, dict(elimination_drawdown_pct=5.0), 0.0),
        ):
            with self.subTest(reason=reason):
                row = self._eliminate(reason, **kwargs)
                self.assertTrue(row.collateral_slashed)
                self.m._contract_client.slash_miner_collateral.assert_not_called()
                self.m._contract_client.slash_miner_collateral_proportion.assert_not_called()
                self.assertAlmostEqual(self._refund(), refund)

    def test_the_refund_is_decided_after_the_positions_close(self):
        order = []
        self.m._position_client.close_all_positions.side_effect = lambda *args: order.append("close") or True
        self.m._miner_account_client.set_standard_refund.side_effect = lambda *args: order.append("refund") or True
        self._eliminate(ACCOUNT_CLOSED, slash_theta=0.0)
        self.assertEqual(order, ["close", "refund"])
        kwargs = self.m._position_client.get_positions_for_one_hotkey.call_args_list[-1].kwargs
        self.assertTrue(kwargs.get("archived_positions"))

    def test_net_pnl_at_or_below_the_cost_or_never_funded_earns_nothing(self):
        self.positions = [position(FUNDED_MS, realized=COST)]
        self._eliminate(ACCOUNT_CLOSED, slash_theta=0.0)
        self.assertEqual(self._refund(), 0.0)
        self.positions = [position(FUNDED_MS, realized=COST + 100.0)]
        self.m._challenge_period_client.get_bucket_history.return_value = HISTORY[:1]
        self._eliminate(EliminationReason.INACTIVE)
        self.assertEqual(self._refund(), 0.0)

    def test_a_decided_refund_is_not_decided_again(self):
        self.m._miner_account_client.get_standard_account.side_effect = lambda hotkey: burned(closed_at_ms=NOW_MS,
                                                                                              refund_usd=COST)
        self.m.append_elimination_row(HOTKEY, ACCOUNT_CLOSED, slash_theta=0.0)
        self.m._miner_account_client.set_standard_refund.assert_not_called()

    def test_a_decision_that_fails_never_holds_up_the_elimination_and_is_made_on_a_later_pass(self):
        self.m._miner_account_client.set_standard_refund.side_effect = RuntimeError("miner account server down")
        self.m.append_elimination_row(HOTKEY, ACCOUNT_CLOSED, slash_theta=0.0)
        self.assertIn(HOTKEY, self.m.eliminations)
        self.assertTrue(self.held.is_closed)
        self.m._miner_account_client.set_standard_refund.side_effect = None
        self.m._miner_account_client.set_standard_refund.reset_mock()
        self.m._miner_account_client.get_standard_accounts.return_value = {
            HOTKEY: self.held, "still_open": burned(), "decided": burned(closed_at_ms=NOW_MS, refund_usd=0.0),
            "old_rules": record(closed_at_ms=NOW_MS), "no_row": burned(closed_at_ms=NOW_MS)}
        self.m._decide_pending_refunds()
        self.m._miner_account_client.set_standard_refund.assert_called_once_with(HOTKEY, COST)

    def test_an_account_on_the_old_rules_is_untouched(self):
        self.m._miner_account_client.get_standard_account.side_effect = lambda hotkey: record()
        self.m._contract_client.slash_miner_collateral.return_value = True
        self.m.append_elimination_row(HOTKEY, EliminationReason.FAILED_FUNDED_PERIOD_EOD_DRAWDOWN,
                                      elimination_drawdown_pct=5.2)
        self.m._contract_client.slash_miner_collateral.assert_called_once_with(HOTKEY, LOCKED)
        self.m._miner_account_client.set_standard_refund.assert_not_called()


class TestTheRefundSchedule(TestBase):

    def test_emission_received_since_the_close_counts_a_straddling_chunk_in_part(self):
        half_day = DAY_MS // 2
        chunks = [SimpleNamespace(chunk_start_ms=NOW_MS - half_day, chunk_end_ms=NOW_MS, chunk_emissions_usd=99.0),
                  SimpleNamespace(chunk_start_ms=NOW_MS, chunk_end_ms=NOW_MS + half_day, chunk_emissions_usd=40.0),
                  SimpleNamespace(chunk_start_ms=NOW_MS + half_day, chunk_end_ms=NOW_MS + DAY_MS,
                                  chunk_emissions_usd=20.0)]
        self.assertAlmostEqual(WeightCalculatorManager.emissions_received_since_usd(chunks, NOW_MS), 60.0)
        self.assertAlmostEqual(WeightCalculatorManager.emissions_received_since_usd(chunks, NOW_MS + half_day // 2), 40.0)
        self.assertEqual(WeightCalculatorManager.emissions_received_since_usd([], NOW_MS), 0.0)

    def test_a_day_pays_a_seventh_of_the_refund_until_it_is_paid(self):
        c = object.__new__(WeightCalculatorManager)
        c._miner_account_client = MagicMock()
        c._miner_account_client.get_standard_accounts.return_value = {
            HOTKEY: burned(closed_at_ms=NOW_MS, refund_usd=700.0),
            "no_refund": burned(closed_at_ms=NOW_MS, refund_usd=0.0),
            "undecided": burned(closed_at_ms=NOW_MS),
            "open": burned(),
            "old_rules": record(closed_at_ms=NOW_MS),
            "deregistered": burned(closed_at_ms=NOW_MS, refund_usd=700.0),
        }
        registered = {HOTKEY, "no_refund", "undecided", "open", "old_rules"}

        def received(usd):
            return {HOTKEY: SimpleNamespace(checkpoints=[SimpleNamespace(
                chunk_start_ms=NOW_MS, chunk_end_ms=NOW_MS + DAY_MS, chunk_emissions_usd=usd)])}

        self.assertEqual(c._standard_refunds_usd(registered, {}), {HOTKEY: (100.0, 700.0)})
        self.assertEqual(c._standard_refunds_usd(registered, received(650.0)), {HOTKEY: (50.0, 50.0)})
        self.assertEqual(c._standard_refunds_usd(registered, received(700.0)), {})


class TestRefundWeights(TestBase):
    """_compute_miner_weights with a closed account owed its refund: capped at a seventh of it a day, alongside the
    others' payouts, with nothing burned that someone is owed."""

    E_DAILY = 10_000.0
    WEEK = TimeUtil.ms_at_start_of_week(1_700_000_000_000)
    LEGACY = "legacy_miner"

    def setUp(self):
        super().setUp()
        c = object.__new__(WeightCalculatorManager)
        c.is_mainnet = True
        c._last_verbose_ms = 0
        c._debt_ledger_client = MagicMock()
        c._position_client = MagicMock()
        c._perf_ledger_client = MagicMock()
        c._challengeperiod_client = MagicMock()
        c._miner_account_client = MagicMock()
        c._metagraph_client = MagicMock()
        c._position_client.get_positions_for_all_miners.return_value = {}
        c._perf_ledger_client.get_perf_ledgers.return_value = {}
        c._debt_ledger_client.get_all_debt_ledgers.return_value = {self.LEGACY: DebtLedger(
            self.LEGACY, [DebtCheckpoint(timestamp_ms=self.WEEK, challenge_period_status=MinerBucket.MAINCOMP.value)])}
        c._debt_ledger_client.get_all_settled_segments.return_value = {}
        c._miner_account_client.get_standard_accounts.return_value = {
            HOTKEY: burned(closed_at_ms=self.WEEK, refund_usd=700.0)}
        buckets = {HOTKEY: MinerBucket.ELIMINATED, self.LEGACY: MinerBucket.MAINCOMP}
        c._challengeperiod_client.get_miner_bucket.side_effect = buckets.get
        c._challengeperiod_client.get_hotkeys_by_bucket.side_effect = lambda b: [
            hotkey for hotkey, bucket in buckets.items() if bucket in (b if isinstance(b, list) else [b])]
        self.received = {HOTKEY: [], self.LEGACY: []}
        c._debt_ledger_client.get_all_emissions_ledgers.side_effect = lambda: {
            hotkey: SimpleNamespace(checkpoints=[SimpleNamespace(chunk_start_ms=start, chunk_end_ms=start + DAY_MS,
                                                                 chunk_emissions_usd=usd) for start, usd in chunks])
            for hotkey, chunks in self.received.items() if chunks}
        self.calculator = c
        self.settlements = {self.LEGACY: [PayoutSettlement(
            start_ms=self.WEEK - MS_IN_WEEK, end_ms=self.WEEK, balance=300.0, unrealized_pnl=0.0, payout_raw=300.0,
            payout_penalized=300.0)]}

    def _weights_on(self, day):
        now_ms = self.WEEK + day * DAY_MS + 60 * 60 * 1000
        with patch.object(TimeUtil, "now_in_millis", return_value=now_ms), \
                patch.object(DebtBasedScoring, "generate_payout_settlements", return_value=self.settlements), \
                patch.object(DebtBasedScoring, "_estimate_alpha_emissions_until_target",
                             side_effect=lambda metagraph_client, days_until_target, **kwargs: self.E_DAILY * days_until_target), \
                patch.object(DebtBasedScoring, "_convert_alpha_to_usd", side_effect=lambda alpha_amount, **kwargs: alpha_amount), \
                patch.object(DebtBasedScoring, "log_projections"), \
                patch.object(DebtBasedScoring, "_get_burn_address_hotkey", return_value="burn"):
            _, results = self.calculator._compute_miner_weights([self.LEGACY], {HOTKEY: 0, self.LEGACY: 1, "burn": 2},
                                                                now_ms)
        return dict(results), now_ms

    def test_the_refund_is_paid_over_seven_days_and_then_stops(self):
        paid = 0.0
        for day in range(7):
            weights, now_ms = self._weights_on(day)
            self.assertAlmostEqual(weights[HOTKEY] * self.E_DAILY, 100.0, places=6)
            self.assertAlmostEqual(weights.get("burn", 0.0), 0.0, places=9)
            paid += weights[HOTKEY] * self.E_DAILY
            self.received[HOTKEY].append((now_ms, weights[HOTKEY] * self.E_DAILY))
        self.assertAlmostEqual(paid, 700.0, places=6)
        weights, _ = self._weights_on(7)
        self.assertEqual(weights.get(HOTKEY, 0.0), 0.0)

    def test_a_day_short_is_made_up_but_never_more_than_a_seventh(self):
        weights, now_ms = self._weights_on(0)
        self.received[HOTKEY].append((now_ms, 40.0))  # emissions came in short: 40 of the 100
        weights, now_ms = self._weights_on(1)
        self.assertAlmostEqual(weights[HOTKEY] * self.E_DAILY, 100.0, places=6)
        self.received[HOTKEY].append((now_ms, 650.0))
        weights, _ = self._weights_on(2)
        self.assertAlmostEqual(weights[HOTKEY] * self.E_DAILY, 10.0, places=6)


class TestCloseEndpoint(unittest.TestCase):
    """POST /account/close against the real Flask handler with the contract client mocked."""

    def setUp(self):
        self.coldkey = Keypair.create_from_uri("//Alice")
        self.hotkey = Keypair.create_from_uri("//Bob")
        server = object.__new__(ValidatorRestServer)
        server._contract_client = MagicMock()
        server._contract_client.close_standard_miner_account.return_value = (True, "The account is closed", {})
        server._verify_coldkey_owns_hotkey = MagicMock(return_value=True)
        server.nonce_manager = NonceManager()
        app = Flask(__name__)
        app.config['TESTING'] = True
        app.route("/account/close", methods=["POST"])(server.close_account)
        self.server, self.client = server, app.test_client()
        self.closing = server._contract_client.close_standard_miner_account

    def _post(self, body):
        response = self.client.post("/account/close", json=body)
        return response.status_code, response.get_json()

    def _body(self, close_account=True):
        fields = {"miner_coldkey": self.coldkey.ss58_address, "miner_hotkey": self.hotkey.ss58_address,
                  "nonce": uuid.uuid4().hex, "timestamp": TimeUtil.now_in_millis()}
        signed = {**fields, "close_account": True} if close_account else fields
        signature = self.coldkey.sign(json.dumps(signed, sort_keys=True).encode("utf-8")).hex()
        return {**fields, "signature": signature, "version": ValiConfig.VANTA_CLI_MINIMUM_VERSION}

    def test_the_request_the_cli_signs_closes_the_account(self):
        body = {**close_request(self.coldkey, self.hotkey.ss58_address), "version": ValiConfig.VANTA_CLI_MINIMUM_VERSION}
        status, reply = self._post(body)
        self.assertEqual(status, 200, reply)
        self.assertTrue(reply["successfully_processed"])
        self.closing.assert_called_once_with(self.hotkey.ss58_address)
        # Replayed, it is refused
        status, _ = self._post(body)
        self.assertEqual(status, 401)
        self.closing.assert_called_once()

    def test_a_signature_over_anything_but_a_close_is_refused(self):
        status, reply = self._post(self._body(close_account=False))
        self.assertEqual(status, 401, reply)
        tampered = {**self._body(), "miner_hotkey": Keypair.create_from_uri("//Charlie").ss58_address}
        status, _ = self._post(tampered)
        self.assertEqual(status, 401)
        self.closing.assert_not_called()

    def test_ownership_and_the_outcome_are_reported(self):
        self.server._verify_coldkey_owns_hotkey.return_value = False
        self.assertEqual(self._post(self._body())[0], 403)
        self.server._verify_coldkey_owns_hotkey.return_value = True
        self.closing.return_value = (False, "This account keeps its collateral in the contract", None)
        status, reply = self._post(self._body())
        self.assertEqual(status, 400)
        self.assertIn("keeps its collateral", reply["error_message"])
        self.closing.side_effect = RuntimeError("contract server down")
        self.assertEqual(self._post(self._body())[0], 503)


if __name__ == "__main__":
    unittest.main()
