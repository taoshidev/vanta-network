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
from vali_objects.utils.vali_bkp_utils import ValiBkpUtils
from vali_objects.scoring.debt_based_scoring import DebtBasedScoring, PayoutSettlement
from vali_objects.scoring.weight_calculator_manager import WeightCalculatorManager
from vali_objects.utils.elimination.elimination_manager import EliminationManager
from vali_objects.vali_config import RPCConnectionMode, ValiConfig
from vali_objects.vali_dataclasses.ledger.debt.debt_ledger import DebtCheckpoint, DebtLedger
from vanta_api.nonce_manager import NonceManager
from vanta_api.validator_rest_server import ValidatorRestServer
from vanta_cli.src.commands.account import close_request, network_netuid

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
CHUNK_MS = ValiConfig.TARGET_CHECKPOINT_DURATION_MS
REFUND_FROM_MS = (NOW_MS // CHUNK_MS + 1) * CHUNK_MS  # the ledger chunk boundary after a decision at NOW_MS
HOUR_MS = 60 * 60 * 1000
FLAT_STATS = {"daily_open_balance": 1.0, "eod_hwm": 1.0, "intraday_drawdown_threshold": 0.03,
              "eod_drawdown_threshold": 0.05, "static_drawdown_threshold": 0.05, "static_rules_apply": True}


def record(**overrides) -> StandardMinerAccount:
    return StandardMinerAccount(**{**OPENING, **overrides})


def burned(**overrides) -> StandardMinerAccount:
    return record(burned_theta=LOCKED, **overrides)


def position(open_ms, realized=0.0, unrealized=0.0, fees=0.0, credits=(), unapplied_credits=(), debits=(),
             uuid=None):
    dividends = ([SimpleNamespace(type="long_credit", amount=a, applied=True) for a in credits]
                 + [SimpleNamespace(type="long_credit", amount=a, applied=False) for a in unapplied_credits]
                 + [SimpleNamespace(type="short_debit", amount=a, applied=True) for a in debits])
    return SimpleNamespace(open_ms=open_ms, realized_pnl=realized, unrealized_pnl=unrealized, total_fees=fees,
                           dividend_history=dividends, position_uuid=uuid)


class TestTheRecord(TestBase):

    def test_the_burn_the_close_and_the_refund_are_kept_and_checked(self):
        account = burned(closed_at_ms=NOW_MS + 1, closed_reason=ACCOUNT_CLOSED.value, refund_usd=COST,
                         refund_from_ms=REFUND_FROM_MS, refund_done_ms=REFUND_FROM_MS + DAY_MS)
        self.assertTrue(account.burns_collateral)
        self.assertAlmostEqual(account.cost_usd, COST)
        self.assertEqual(StandardMinerAccount.from_dict(account.to_dict()), account)
        self.assertFalse(record().burns_collateral)
        self.assertIsNone(record().cost_usd)
        self.assertEqual(record(refund_usd=0).refund_usd, 0.0)
        for bad in (dict(burned_theta=0.0), dict(burned_theta=-1.0), dict(burned_theta=True), dict(refund_usd=-1.0),
                    dict(refund_usd=float("nan")), dict(refund_usd=False), dict(closed_reason=3),
                    dict(refund_from_ms=1.5), dict(refund_done_ms=True)):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    record(**bad)

    def test_a_decided_then_paid_refund_is_a_later_stage(self):
        closed = burned(closed_at_ms=NOW_MS + 1)
        decided = replace(closed, refund_usd=COST, refund_from_ms=REFUND_FROM_MS)
        paid = replace(decided, refund_done_ms=REFUND_FROM_MS + DAY_MS)
        for later, earlier in ((decided, closed), (paid, decided), (closed, burned())):
            self.assertTrue(later.supersedes(earlier))
            self.assertFalse(earlier.supersedes(later))
        # A later reopening still outranks a decided close
        self.assertTrue(burned(reopened_at_ms=NOW_MS + 2).supersedes(paid))
        # A copy read earlier takes the close, its reason and its refund whole
        self.assertEqual(burned(trading_account_size=60_000.0).with_end_of(paid), replace(paid, trading_account_size=60_000.0))


class TestTheRefundRule(TestBase):

    def test_funded_since_is_the_first_funded_entry_not_reverted(self):
        self.assertEqual(funded_since_ms(HISTORY), FUNDED_MS)
        self.assertIsNone(funded_since_ms(HISTORY[:1]))
        with self.assertRaises(ValueError):
            funded_since_ms(None)  # no history at all: decided later, not as never funded
        reverted = [HISTORY[0], {**HISTORY[1], "reverted_ms": FUNDED_MS + 1},
                    {"bucket": MinerBucket.SUBACCOUNT_FUNDED.value, "start_time_ms": FUNDED_MS + 5 * DAY_MS}]
        self.assertEqual(funded_since_ms(reverted), FUNDED_MS + 5 * DAY_MS)
        # Grow and Pro come after the funded entry: still counted from it
        later = HISTORY + [{"bucket": MinerBucket.PRO_CHALLENGE_FROM_STANDARD.value, "start_time_ms": FUNDED_MS + DAY_MS},
                           {"bucket": MinerBucket.PRO_FUNDED.value, "start_time_ms": FUNDED_MS + 2 * DAY_MS}]
        self.assertEqual(funded_since_ms(list(reversed(later))), FUNDED_MS)
        # An account an admin moved straight past SUBACCOUNT_FUNDED is funded from that move
        moved = [HISTORY[0], {"bucket": MinerBucket.PRO_FUNDED.value, "start_time_ms": FUNDED_MS + 3 * DAY_MS}]
        self.assertEqual(funded_since_ms(moved), FUNDED_MS + 3 * DAY_MS)

    def test_net_pnl_counts_the_positions_opened_since_funded_net_of_fees_with_the_credits_paid(self):
        positions = [
            position(NOW_MS, realized=10_000.0),  # the challenge: never counted
            position(FUNDED_MS, realized=400.0, fees=20.0, credits=(5.0,), unapplied_credits=(7.0,), debits=(3.0,),
                     uuid="a"),
            position(FUNDED_MS + DAY_MS, realized=-100.0, unrealized=50.0, fees=10.0, uuid="b"),  # archived Grow
            position(FUNDED_MS, realized=400.0, fees=20.0, credits=(5.0,), uuid="a"),  # left live and archived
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
    """The mothership alone records a refund, once, on a closed account that burned its collateral, and marks it paid;
    a copy read before either keeps them, a broadcast overtaken by a later one is not taken, and an admin reopening
    clears the close and its refund."""

    def setUp(self):
        super().setUp()
        mothership_hotkey = patch.object(ValiConfig, "MOTHERSHIP_HOTKEY_TESTNET", MOTHERSHIP)
        mothership_hotkey.start()
        self.addCleanup(mothership_hotkey.stop)
        clock = patch.object(TimeUtil, "now_in_millis", return_value=NOW_MS)
        clock.start()
        self.addCleanup(clock.stop)
        self.mothership = self._manager(is_mothership=True)
        self.mothership._broadcast_to_validators = Mock()
        self.peer = self._manager(is_mothership=False)

    def _manager(self, is_mothership) -> MinerAccountManager:
        manager = MinerAccountManager(running_unit_tests=True, connection_mode=RPCConnectionMode.LOCAL, is_testnet=True)
        manager.is_mothership = is_mothership
        manager.sync_miner_account_sizes_data({})
        self.addCleanup(manager.sync_miner_account_sizes_data, {})
        return manager

    def test_the_mothership_records_a_refund_once_from_the_next_ledger_chunk(self):
        self.mothership.open_standard_account(HOTKEY, burned())
        self.assertFalse(self.mothership.set_standard_refund(HOTKEY, COST))  # still open
        self.mothership.close_standard_account(HOTKEY, NOW_MS - 5, reason=ACCOUNT_CLOSED.value)
        self.assertTrue(self.mothership.set_standard_refund(HOTKEY, COST))
        self.assertTrue(self.mothership.set_standard_refund(HOTKEY, 0.0))  # decided already: stands
        self.assertEqual(self.mothership.get_standard_account(HOTKEY),
                         burned(closed_at_ms=NOW_MS - 5, closed_reason=ACCOUNT_CLOSED.value, refund_usd=COST,
                                refund_from_ms=REFUND_FROM_MS))
        self.assertTrue(self.mothership.set_standard_refund_done(HOTKEY, NOW_MS + DAY_MS))
        self.assertTrue(self.mothership.set_standard_refund_done(HOTKEY, NOW_MS + 2 * DAY_MS))
        self.assertEqual(self.mothership.get_standard_account(HOTKEY).refund_done_ms, NOW_MS + DAY_MS)
        # An account on the old rules has no refund to decide
        self.mothership.open_standard_account("old_rules", record())
        self.mothership.close_standard_account("old_rules", NOW_MS + 5)
        self.assertFalse(self.mothership.set_standard_refund("old_rules", COST))
        self.assertIsNone(self.mothership.get_standard_account("old_rules").refund_usd)

    def test_a_peer_waits_for_the_mothership(self):
        self.peer.open_standard_account(HOTKEY, burned(closed_at_ms=NOW_MS + 5))
        self.assertFalse(self.peer.set_standard_refund(HOTKEY, COST))
        self.assertIsNone(self.peer.get_standard_account(HOTKEY).refund_usd)
        self.peer.open_standard_account("refunded", burned(closed_at_ms=NOW_MS + 5, refund_usd=COST))
        self.assertFalse(self.peer.set_standard_refund_done("refunded", NOW_MS))

    def test_a_broadcast_overtaken_by_a_later_one_is_not_taken(self):
        decided = burned(closed_at_ms=NOW_MS + 5, closed_reason=ACCOUNT_CLOSED.value, refund_usd=COST,
                         refund_from_ms=REFUND_FROM_MS)
        for later, earlier in ((decided, burned(closed_at_ms=NOW_MS + 5, closed_reason=ACCOUNT_CLOSED.value)),
                               (burned(reopened_at_ms=NOW_MS + 9), decided)):
            with self.subTest(later=later):
                self.assertTrue(self.peer.receive_standard_miner_record_update(
                    {"hotkey": HOTKEY, "record": later.to_dict()}, sender_hotkey=MOTHERSHIP))
                self.peer.receive_standard_miner_record_update(
                    {"hotkey": HOTKEY, "record": earlier.to_dict()}, sender_hotkey=MOTHERSHIP)
                self.assertEqual(self.peer.get_standard_account(HOTKEY), later)

    def test_a_copy_read_before_the_decision_keeps_it_and_a_reopening_clears_it(self):
        self.mothership.open_standard_account(HOTKEY, burned())
        self.mothership.close_standard_account(HOTKEY, NOW_MS + 5, reason=EliminationReason.INACTIVE.value)
        stale = self.mothership.get_standard_account(HOTKEY)
        self.mothership.set_standard_refund(HOTKEY, COST)
        self.mothership.set_standard_account(HOTKEY, replace(stale, trading_account_size=50_000.0))
        held = self.mothership.get_standard_account(HOTKEY)
        self.assertEqual((held.refund_usd, held.refund_from_ms, held.trading_account_size),
                         (COST, REFUND_FROM_MS, 50_000.0))
        # A copy read while it was open keeps the close, its reason and the refund
        self.mothership.set_standard_account(HOTKEY, burned())
        held = self.mothership.get_standard_account(HOTKEY)
        self.assertEqual((held.closed_at_ms, held.closed_reason, held.refund_usd),
                         (NOW_MS + 5, EliminationReason.INACTIVE.value, COST))
        self.assertTrue(self.mothership.reopen_standard_account(HOTKEY, NOW_MS + 7))
        reopened = self.mothership.get_standard_account(HOTKEY)
        self.assertEqual((reopened.closed_at_ms, reopened.closed_reason, reopened.refund_usd, reopened.refund_from_ms),
                         (None, None, None, None))


def bare_contract_manager() -> ValidatorContractManager:
    m = object.__new__(ValidatorContractManager)
    m.is_mothership = True
    m.is_testnet = False
    m.running_unit_tests = False
    m.config = SimpleNamespace(netuid=8)
    m._account_locks = {}
    m._account_locks_guard = threading.Lock()
    m._burn_intents = {}
    m._save_burn_intents = MagicMock()
    return m


class TestTheOpeningBurn(TestBase):
    """From the start date on, an opening burns the locked theta, with the miner's signed consent, before the record is
    written; the burn is kept on disk until the record exists, so neither a retry nor a restart burns twice; before the
    start, or with the switch off, nothing changes."""

    def setUp(self):
        super().setUp()
        m = bare_contract_manager()
        self.balance = 10.0
        m.get_miner_collateral_balance = MagicMock(side_effect=lambda hotkey: self.balance)
        m.slash_miner_collateral = MagicMock(side_effect=self._slash)
        m._standard_miner_opening = MagicMock(side_effect=lambda hotkey, tier: (record(), False))
        m._challenge_period_client = MagicMock()
        m._challenge_period_client.has_miner.return_value = False
        m._trade_all_markets = MagicMock()
        m._miner_account_client = MagicMock()
        m._miner_account_client.open_standard_account.side_effect = lambda hotkey, rec: rec
        m._broadcast_standard_miner_opening = MagicMock()
        m._add_opening_state = MagicMock()
        m._elimination_client = MagicMock()
        m._elimination_client.get_elimination.return_value = None
        m._entity_collateral_client = MagicMock()
        m._entity_collateral_client.compute_entity_required_collateral.return_value = 0.0
        self.m = m
        self.lands = True

    def _slash(self, hotkey, amount):
        if self.lands:
            self.balance -= amount
        return self.lands

    def _start(self, mainnet=None, testnet=None):
        for name, value in (("STANDARD_MINER_BURN_START_MS", mainnet), ("STANDARD_MINER_BURN_START_MS_TESTNET", testnet)):
            switch = patch.object(ValiConfig, name, value)
            switch.start()
            self.addCleanup(switch.stop)

    def _open(self, consent=True):
        return self.m.open_standard_miner_account(HOTKEY, 3, consent)

    def test_off_or_before_the_start_nothing_is_burned(self):
        for mainnet in (None, NOW_MS + 1):
            with self.subTest(start=mainnet):
                self._start(mainnet=mainnet, testnet=NOW_MS)
                self.m.slash_miner_collateral.reset_mock()
                opened, message, account = self._open(consent=False)
                self.assertTrue(opened, message)
                self.m.slash_miner_collateral.assert_not_called()
                self.assertIsNone(account["burned_theta"])
                self.assertIn("locking", message)

    def test_from_the_start_the_locked_theta_is_burned_with_consent_and_recorded(self):
        self._start(mainnet=NOW_MS)
        opened, message, _ = self._open(consent=False)
        self.assertFalse(opened)
        self.assertIn("burn_collateral", message)
        self.m.slash_miner_collateral.assert_not_called()
        opened, message, account = self._open()
        self.assertTrue(opened, message)
        self.m.slash_miner_collateral.assert_called_once_with(HOTKEY, LOCKED)
        self.assertEqual(account["burned_theta"], LOCKED)
        self.assertIn("burning", message)
        self.assertIn("$500.00", message)
        self.assertIn("withdraws freely", message)
        self.assertEqual(self.m._burn_intents, {})
        self.assertEqual(self.balance, 5.0)
        self.m._broadcast_standard_miner_opening.assert_called_once_with(HOTKEY, burned())

    def test_the_testnet_reads_its_own_start(self):
        self._start(mainnet=None, testnet=NOW_MS)
        self.m.is_testnet = True
        _, _, account = self._open()
        self.assertEqual(account["burned_theta"], LOCKED)

    def test_more_than_one_burn_takes_is_refused(self):
        self._start(mainnet=NOW_MS)
        self.balance = 5_000.0
        self.m._standard_miner_opening.side_effect = lambda hotkey, tier: (record(locked_theta=1_500.0), False)
        opened, message, _ = self._open()
        self.assertFalse(opened)
        self.assertIn("one burn takes", message)
        self.m.slash_miner_collateral.assert_not_called()

    def test_an_unconfirmed_burn_that_lands_later_opens_without_a_second_burn(self):
        self._start(mainnet=NOW_MS)
        self.lands = False
        opened, message, _ = self._open()
        self.assertFalse(opened)
        self.assertIn("could not be confirmed", message)
        self.assertFalse(self.m._burn_intents[HOTKEY]["landed"])
        self.m._miner_account_client.open_standard_account.assert_not_called()
        # The balance has not moved yet: still waiting, nothing sent again
        opened, message, _ = self._open()
        self.assertFalse(opened)
        self.assertIn("still being confirmed", message)
        # Meanwhile the collateral stays where it is
        self.assertIn("being settled", self.m.query_withdrawal_request(1.0, HOTKEY)["error_message"])
        # It lands: the account opens on the record the burn was for
        self.balance -= LOCKED
        opened, message, account = self._open()
        self.assertTrue(opened, message)
        self.assertEqual(self.m.slash_miner_collateral.call_count, 1)
        self.assertEqual(self.m._standard_miner_opening.call_count, 1)
        self.assertEqual(account["burned_theta"], LOCKED)
        self.assertEqual(self.m._burn_intents, {})

    def test_an_unconfirmed_burn_that_never_shows_is_dropped_after_the_settle_time(self):
        self._start(mainnet=NOW_MS)
        self.lands = False
        self._open()
        self.m._burn_intents[HOTKEY]["created_ms"] -= ValiConfig.STANDARD_MINER_BURN_SETTLE_MS + 1
        self.lands = True
        opened, message, account = self._open()
        self.assertTrue(opened, message)
        self.assertEqual(self.m.slash_miner_collateral.call_count, 2)
        self.assertEqual(self.balance, 5.0)  # burned once
        self.assertEqual(self.m._burn_intents, {})

    def test_a_record_that_failed_to_write_after_the_burn_opens_on_retry_without_a_second_burn(self):
        self._start(mainnet=NOW_MS)
        self.m._miner_account_client.open_standard_account.side_effect = RuntimeError("miner account server down")
        with self.assertRaises(RuntimeError):
            self._open()
        self.assertTrue(self.m._burn_intents[HOTKEY]["landed"])
        self.m._miner_account_client.open_standard_account.side_effect = lambda hotkey, rec: rec
        opened, message, account = self._open()
        self.assertTrue(opened, message)
        self.m.slash_miner_collateral.assert_called_once()
        self.m._standard_miner_opening.assert_called_once()
        self.assertEqual(account["burned_theta"], LOCKED)
        self.assertEqual(self.m._burn_intents, {})

    def test_a_pending_burn_survives_a_restart(self):
        self._start(mainnet=NOW_MS)
        self.lands = False
        self._open()
        path = ValiBkpUtils.get_vali_dir(running_unit_tests=True) + "standard_miner_burn_intents_test.json"
        self.addCleanup(lambda: __import__("os").path.exists(path) and __import__("os").remove(path))
        self.m._burn_intents_file = MagicMock(return_value=path)
        ValidatorContractManager._save_burn_intents(self.m)
        restarted = bare_contract_manager()
        restarted._burn_intents_file = MagicMock(return_value=path)
        self.assertEqual(ValidatorContractManager._load_burn_intents(restarted), self.m._burn_intents)

    def test_deposits_wait_while_a_burn_is_pending(self):
        self._start(mainnet=NOW_MS)
        self.lands = False
        self._open()
        self.m.collateral_manager = MagicMock()
        self.m.collateral_manager.decode_extrinsic.return_value = SimpleNamespace(value={"call": {"call_args": [
            {"name": "hotkey", "value": HOTKEY}, {"name": "alpha_amount", "value": 10 ** 9}]}})
        result = self.m.process_deposit_request("00")
        self.assertFalse(result["successfully_processed"])
        self.assertIn("being settled", result["error_message"])
        self.m.collateral_manager.deposit.assert_not_called()

    def test_an_account_already_opened_is_not_burned_again(self):
        self._start(mainnet=NOW_MS)
        self.m._standard_miner_opening.side_effect = lambda hotkey, tier: (burned(), True)
        self.m._challenge_period_client.has_miner.return_value = True
        opened, message, _ = self._open()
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
    """close_standard_miner_account: a flat burned account closes with ACCOUNT_CLOSED and nothing slashed and says what
    it is refunded; what ends an account by elimination (a loss limit, plagiarism review, an elimination under way)
    cannot be turned into a close; an account on the old rules closes by withdrawal."""

    def setUp(self):
        super().setUp()
        m = bare_contract_manager()
        m._miner_account_client = MagicMock()
        m._miner_account_client.get_standard_account.return_value = burned()
        m._miner_account_client.get_account.return_value = SimpleNamespace(balance=50_000.0,
                                                                           get_account_size=lambda: 50_000.0)
        m._elimination_client = MagicMock()
        m._elimination_client.get_elimination.return_value = None
        m._elimination_client.append_elimination_row.side_effect = self._closes
        m._position_client = MagicMock()
        m._position_client.get_positions_for_one_hotkey.return_value = []
        m._challenge_period_client = MagicMock()
        m._challenge_period_client.get_miner_bucket.return_value = MinerBucket.SUBACCOUNT_FUNDED
        m._challenge_period_client.get_drawdown_stats.return_value = FLAT_STATS
        self.m = m
        self.refund = COST

    def _closes(self, **kwargs):
        self.m._elimination_client.get_elimination.return_value = {"reason": kwargs["reason"].value}
        self.m._miner_account_client.get_standard_account.return_value = burned(
            closed_at_ms=NOW_MS, closed_reason=kwargs["reason"].value, refund_usd=self.refund)

    def _refused(self, contains, netuid=8):
        closed, message, account = self.m.close_standard_miner_account(HOTKEY, netuid)
        self.assertFalse(closed, message)
        self.assertIn(contains, message)
        self.assertIsNone(account)
        self.m._elimination_client.append_elimination_row.assert_not_called()

    def test_a_flat_burned_account_closes_with_nothing_slashed_and_its_refund(self):
        closed, message, account = self.m.close_standard_miner_account(HOTKEY, 8)
        self.assertTrue(closed, message)
        kwargs = self.m._elimination_client.append_elimination_row.call_args.kwargs
        self.assertEqual((kwargs["hotkey"], kwargs["reason"], kwargs["slash_theta"]), (HOTKEY, ACCOUNT_CLOSED, 0.0))
        self.assertIn("refunded $500.00", message)
        self.assertEqual(account["refund_usd"], COST)
        # Closing again reports the same and writes nothing more
        closed, message, _ = self.m.close_standard_miner_account(HOTKEY, 8)
        self.assertTrue(closed)
        self.m._elimination_client.append_elimination_row.assert_called_once()

    def test_no_refund_is_said_so(self):
        self.refund = 0.0
        closed, message, _ = self.m.close_standard_miner_account(HOTKEY, 8)
        self.assertTrue(closed)
        self.assertIn("no refund", message)

    def test_what_cannot_close_this_way(self):
        self.m._miner_account_client.get_standard_account.return_value = None
        self._refused("no account")
        self.m._miner_account_client.get_standard_account.return_value = record()
        self._refused("withdrawing")
        self.m._miner_account_client.get_standard_account.return_value = burned()
        self._refused("signed for subnet 116", netuid=116)
        self.m.is_mothership = False
        self._refused("mothership")

    def test_an_account_ending_by_elimination_cannot_be_turned_into_a_close(self):
        self.m._elimination_client.get_elimination.return_value = {"reason": "FAILED_FUNDED_PERIOD_EOD_DRAWDOWN"}
        self._refused("forfeits the refund")
        self.m._elimination_client.get_elimination.return_value = {"reason": EliminationReason.INACTIVE.value}
        self._refused("decided as for a close")
        # An elimination cut short after the close of the record, before its row
        self.m._elimination_client.get_elimination.return_value = None
        self.m._miner_account_client.get_standard_account.return_value = burned(
            closed_at_ms=NOW_MS, closed_reason=EliminationReason.FAILED_FUNDED_PERIOD_EOD_DRAWDOWN.value)
        self._refused("forfeits the refund")
        self.m._miner_account_client.get_standard_account.return_value = burned()
        self.m._challenge_period_client.get_miner_bucket.return_value = MinerBucket.PLAGIARISM
        self._refused("plagiarism review")

    def test_positions_close_first_and_a_loss_limit_cannot_be_escaped(self):
        self.m._position_client.get_positions_for_one_hotkey.return_value = [SimpleNamespace(
            is_open_position=True, trade_pair=SimpleNamespace(trade_pair_id="BTCUSD"))]
        self._refused("every position")
        self.m._position_client.get_positions_for_one_hotkey.return_value = []
        # Down 3.2% today against the 3% daily limit, on the balance right now
        self.m._miner_account_client.get_account.return_value = SimpleNamespace(balance=48_400.0,
                                                                                get_account_size=lambda: 50_000.0)
        self._refused("loss limit")
        # Down 2%: closes
        self.m._miner_account_client.get_account.return_value = SimpleNamespace(balance=49_000.0,
                                                                                get_account_size=lambda: 50_000.0)
        self.assertTrue(self.m.close_standard_miner_account(HOTKEY, 8)[0])

    def test_a_close_cut_short_is_finished_by_closing_again(self):
        self.m._miner_account_client.get_standard_account.return_value = burned(
            closed_at_ms=NOW_MS, closed_reason=ACCOUNT_CLOSED.value)
        closed, message, _ = self.m.close_standard_miner_account(HOTKEY, 8)
        self.assertTrue(closed, message)
        self.m._elimination_client.append_elimination_row.assert_called_once()

    def test_a_row_that_did_not_land_leaves_the_account_open(self):
        self.m._elimination_client.append_elimination_row.side_effect = None
        closed, message, _ = self.m.close_standard_miner_account(HOTKEY, 8)
        self.assertFalse(closed)
        self.assertIn("not recorded", message)


class TestEliminationOfABurnedAccount(TestBase):
    """append_elimination_row on a bare EliminationManager: nothing is slashed for any reason, and once every position
    is closed the refund is decided from the net PnL since funded, on the reason the account was closed for."""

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

    def _close(self, hotkey, closed_at_ms, reason=None):
        if not self.held.is_closed:
            self.held = replace(self.held, closed_at_ms=closed_at_ms, closed_reason=reason)
        return True

    def _eliminate(self, reason, held=None, **kwargs):
        self.m.eliminations.clear()
        self.held = held or burned()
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
                self.assertEqual(self.held.closed_reason, reason.value)

    def test_the_reason_the_account_was_closed_for_stands(self):
        # A breach elimination closed the record and was cut short; a later attempt as a close changes nothing
        breached = burned(closed_at_ms=NOW_MS, closed_reason=EliminationReason.FAILED_FUNDED_PERIOD_EOD_DRAWDOWN.value)
        self._eliminate(ACCOUNT_CLOSED, held=breached, slash_theta=0.0)
        self.assertEqual(self._refund(), 0.0)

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
        for failure in ("set_standard_refund", "no_history"):
            with self.subTest(failure=failure):
                if failure == "set_standard_refund":
                    self.m._miner_account_client.set_standard_refund.side_effect = RuntimeError("server down")
                else:
                    self.m._challenge_period_client.get_bucket_history.return_value = None
                self._eliminate(ACCOUNT_CLOSED, slash_theta=0.0)
                self.assertIn(HOTKEY, self.m.eliminations)
                self.assertTrue(self.held.is_closed)
                self.m._miner_account_client.set_standard_refund.side_effect = None
                self.m._challenge_period_client.get_bucket_history.return_value = HISTORY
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


def chunks(*spans):
    """An emissions ledger: (chunk_start_ms, usd) chunks of CHUNK_MS."""
    return SimpleNamespace(checkpoints=[SimpleNamespace(chunk_start_ms=start, chunk_end_ms=start + CHUNK_MS,
                                                        chunk_emissions_usd=usd) for start, usd in spans])


class TestTheRefundSchedule(TestBase):
    """_standard_refunds_usd: a seventh of the refund a day, counted from the ledger chunk after the decision, net of
    what the lagging ledger has not recorded yet; held while the ledger is stale or does not reach back far enough;
    never again once marked paid."""

    REFUND = 700.0
    DAILY = REFUND / 7

    def setUp(self):
        super().setUp()
        c = object.__new__(WeightCalculatorManager)
        c._miner_account_client = MagicMock()
        c._miner_account_client.get_standard_accounts.return_value = {
            HOTKEY: burned(closed_at_ms=NOW_MS, refund_usd=self.REFUND, refund_from_ms=REFUND_FROM_MS),
            "no_refund": burned(closed_at_ms=NOW_MS, refund_usd=0.0, refund_from_ms=REFUND_FROM_MS),
            "undecided": burned(closed_at_ms=NOW_MS),
            "open": burned(),
            "old_rules": record(closed_at_ms=NOW_MS),
            "paid": burned(closed_at_ms=NOW_MS, refund_usd=self.REFUND, refund_from_ms=REFUND_FROM_MS,
                           refund_done_ms=NOW_MS + 9 * DAY_MS),
            "deregistered": burned(closed_at_ms=NOW_MS, refund_usd=self.REFUND, refund_from_ms=REFUND_FROM_MS),
        }
        self.c = c
        self.registered = {HOTKEY, "no_refund", "undecided", "open", "old_rules", "paid"}
        # The chunk before the refund carries the account's own payouts: never counted
        self.before = (REFUND_FROM_MS - CHUNK_MS, 5_000.0)

    def _refunds(self, now_ms, *spans):
        return self.c._standard_refunds_usd(self.registered, {HOTKEY: chunks(self.before, *spans)}, now_ms)

    def test_emission_received_since_counts_a_straddling_chunk_in_part(self):
        half_day = DAY_MS // 2
        spans = [SimpleNamespace(chunk_start_ms=NOW_MS - half_day, chunk_end_ms=NOW_MS, chunk_emissions_usd=99.0),
                 SimpleNamespace(chunk_start_ms=NOW_MS, chunk_end_ms=NOW_MS + half_day, chunk_emissions_usd=40.0),
                 SimpleNamespace(chunk_start_ms=NOW_MS + half_day, chunk_end_ms=NOW_MS + DAY_MS,
                                 chunk_emissions_usd=20.0)]
        self.assertAlmostEqual(WeightCalculatorManager.emissions_received_since_usd(spans, NOW_MS), 60.0)
        self.assertAlmostEqual(WeightCalculatorManager.emissions_received_since_usd(spans, NOW_MS + half_day // 2), 40.0)
        self.assertEqual(WeightCalculatorManager.emissions_received_since_usd([], NOW_MS), 0.0)

    def test_it_starts_at_the_chunk_after_the_decision_and_pays_a_seventh_a_day(self):
        self.assertEqual(self._refunds(REFUND_FROM_MS - 1), {})
        refunds = self._refunds(REFUND_FROM_MS + HOUR_MS)
        self.assertEqual(set(refunds), {HOTKEY})
        daily, owed = refunds[HOTKEY]
        self.assertAlmostEqual(daily, self.DAILY)
        self.assertAlmostEqual(owed, self.REFUND - self.DAILY / 24)  # an hour taken as paid, not yet recorded

    def test_what_the_ledger_has_not_recorded_yet_is_taken_as_paid(self):
        # Two chunks recorded (60 + 40), the newest ending 12h after the start; 18h more not recorded yet
        refunds = self._refunds(REFUND_FROM_MS + 30 * HOUR_MS, (REFUND_FROM_MS, 60.0),
                                (REFUND_FROM_MS + CHUNK_MS, 40.0))
        self.assertAlmostEqual(refunds[HOTKEY][1], self.REFUND - 100.0 - self.DAILY * 6 / 24)
        # Near the end the estimate only pauses it: once the ledger shows less paid, it resumes
        spans = [(REFUND_FROM_MS + i * CHUNK_MS, 50.0) for i in range(13)]  # 650 recorded, up to 6.5 days in
        self.assertEqual(self._refunds(REFUND_FROM_MS + 8 * DAY_MS, *spans), {})
        daily, owed = self._refunds(REFUND_FROM_MS + 6 * DAY_MS + 12 * HOUR_MS, *spans)[HOTKEY]
        self.assertAlmostEqual((daily, owed), (50.0, 50.0))

    def test_a_stale_or_short_ledger_holds_the_refund(self):
        self.assertEqual(self._refunds(REFUND_FROM_MS + ValiConfig.STANDARD_MINER_REFUND_LEDGER_MAX_AGE_MS + 1), {})
        late_ledger = {HOTKEY: chunks((REFUND_FROM_MS + CHUNK_MS, 0.0))}
        self.assertEqual(self.c._standard_refunds_usd(self.registered, late_ledger, REFUND_FROM_MS + DAY_MS), {})
        self.assertEqual(self.c._standard_refunds_usd(self.registered, {}, REFUND_FROM_MS + HOUR_MS), {})

    def test_a_refund_fully_received_is_marked_paid_and_stops(self):
        spans = [(REFUND_FROM_MS + i * CHUNK_MS, 50.0) for i in range(14)]  # 700
        self.assertEqual(self._refunds(REFUND_FROM_MS + 7 * DAY_MS + HOUR_MS, *spans), {})
        self.c._miner_account_client.set_standard_refund_done.assert_called_once_with(
            HOTKEY, REFUND_FROM_MS + 7 * DAY_MS + HOUR_MS)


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
            HOTKEY: burned(closed_at_ms=self.WEEK - HOUR_MS, refund_usd=700.0, refund_from_ms=self.WEEK)}
        buckets = {HOTKEY: MinerBucket.ELIMINATED, self.LEGACY: MinerBucket.MAINCOMP}
        c._challengeperiod_client.get_miner_bucket.side_effect = buckets.get
        c._challengeperiod_client.get_hotkeys_by_bucket.side_effect = lambda b: [
            hotkey for hotkey, bucket in buckets.items() if bucket in (b if isinstance(b, list) else [b])]
        # (chunk_start_ms, chunk_end_ms, usd); paid emission is recorded at once here, the lag is tested above
        self.received = {HOTKEY: [(self.WEEK - CHUNK_MS, self.WEEK, 900.0)], self.LEGACY: []}
        c._debt_ledger_client.get_all_emissions_ledgers.side_effect = lambda: {
            hotkey: SimpleNamespace(checkpoints=[SimpleNamespace(chunk_start_ms=start, chunk_end_ms=end,
                                                                 chunk_emissions_usd=usd) for start, end, usd in spans])
            for hotkey, spans in self.received.items() if spans}
        self.calculator = c
        self.settlements = {self.LEGACY: [PayoutSettlement(
            start_ms=self.WEEK - MS_IN_WEEK, end_ms=self.WEEK, balance=300.0, unrealized_pnl=0.0, payout_raw=300.0,
            payout_penalized=300.0)]}

    def _weights_on(self, day):
        now_ms = self.WEEK + day * DAY_MS + HOUR_MS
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

    def _paid(self, now_ms, usd):
        self.received[HOTKEY].append((now_ms, now_ms + DAY_MS, usd))

    def test_the_refund_is_paid_over_seven_days_and_then_stops(self):
        paid = 0.0
        for day in range(7):
            weights, now_ms = self._weights_on(day)
            self.assertAlmostEqual(weights[HOTKEY] * self.E_DAILY, 100.0, places=6)
            self.assertAlmostEqual(weights.get("burn", 0.0), 0.0, places=9)
            paid += weights[HOTKEY] * self.E_DAILY
            self._paid(now_ms, weights[HOTKEY] * self.E_DAILY)
        self.assertAlmostEqual(paid, 700.0, places=6)
        weights, _ = self._weights_on(7)
        self.assertEqual(weights.get(HOTKEY, 0.0), 0.0)
        self.calculator._miner_account_client.set_standard_refund_done.assert_called_once()

    def test_a_day_short_is_made_up_but_never_more_than_a_seventh(self):
        weights, now_ms = self._weights_on(0)
        self._paid(now_ms, 40.0)  # emissions came in short: 40 of the 100
        weights, now_ms = self._weights_on(1)
        self.assertAlmostEqual(weights[HOTKEY] * self.E_DAILY, 100.0, places=6)
        self._paid(now_ms, 650.0)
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
        server._miner_account_client = MagicMock()
        server._miner_account_client.get_standard_account.return_value = burned()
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

    def _body(self, close_account=True, netuid=8, signed_netuid=None):
        fields = {"miner_coldkey": self.coldkey.ss58_address, "miner_hotkey": self.hotkey.ss58_address,
                  "netuid": netuid, "nonce": uuid.uuid4().hex, "timestamp": TimeUtil.now_in_millis()}
        signed = {**fields, "netuid": netuid if signed_netuid is None else signed_netuid}
        if close_account:
            signed["close_account"] = True
        signature = self.coldkey.sign(json.dumps(signed, sort_keys=True).encode("utf-8")).hex()
        return {**fields, "signature": signature, "version": ValiConfig.VANTA_CLI_MINIMUM_VERSION}

    def test_the_request_the_cli_signs_closes_the_account(self):
        self.assertEqual((network_netuid("finney"), network_netuid("test")), (8, 116))
        body = {**close_request(self.coldkey, self.hotkey.ss58_address, 8),
                "version": ValiConfig.VANTA_CLI_MINIMUM_VERSION}
        status, reply = self._post(body)
        self.assertEqual(status, 200, reply)
        self.assertTrue(reply["successfully_processed"])
        self.closing.assert_called_once_with(self.hotkey.ss58_address, 8)
        # Replayed, it is refused
        status, _ = self._post(body)
        self.assertEqual(status, 401)
        self.closing.assert_called_once()

    def test_a_signature_over_anything_but_this_close_is_refused(self):
        for body in (self._body(close_account=False), self._body(netuid=8, signed_netuid=116),
                     {**self._body(), "miner_hotkey": Keypair.create_from_uri("//Charlie").ss58_address}):
            with self.subTest(body=body):
                status, reply = self._post(body)
                self.assertEqual(status, 401, reply)
        for netuid in (None, "8", True):
            with self.subTest(netuid=netuid):
                body = self._body()
                if netuid is None:
                    del body["netuid"]
                else:
                    body["netuid"] = netuid
                self.assertEqual(self._post(body)[0], 400)
        self.closing.assert_not_called()

    def test_a_hotkey_without_a_burned_account_is_refused_before_the_chain_is_asked(self):
        for held in (None, record()):
            with self.subTest(held=held):
                self.server._miner_account_client.get_standard_account.return_value = held
                status, reply = self._post(self._body())
                self.assertEqual(status, 400)
                self.assertIn("closes this way", reply["error_message"])
        self.server._verify_coldkey_owns_hotkey.assert_not_called()
        self.closing.assert_not_called()

    def test_ownership_and_the_outcome_are_reported(self):
        self.server._verify_coldkey_owns_hotkey.return_value = False
        self.assertEqual(self._post(self._body())[0], 403)
        self.server._verify_coldkey_owns_hotkey.return_value = True
        self.closing.return_value = (False, "The account is at or past a loss limit", None)
        status, reply = self._post(self._body())
        self.assertEqual(status, 400)
        self.assertIn("loss limit", reply["error_message"])
        self.closing.side_effect = RuntimeError("contract server down")
        self.assertEqual(self._post(self._body())[0], 503)


class TestAdminReopen(unittest.TestCase):
    """A refund granted is never reopened by an admin, so it cannot be earned twice."""

    def test_a_granted_refund_blocks_the_reopening(self):
        server = object.__new__(ValidatorRestServer)
        server._elimination_client = MagicMock()
        server._elimination_client.get_elimination.return_value = {"reason": EliminationReason.INACTIVE.value}
        server._miner_account_client = MagicMock()
        server._miner_account_client.get_account.return_value = None
        for held, refused in ((burned(closed_at_ms=NOW_MS, refund_usd=COST), True),
                              (burned(closed_at_ms=NOW_MS, refund_usd=0.0), False),
                              (burned(closed_at_ms=NOW_MS), False), (record(closed_at_ms=NOW_MS), False)):
            with self.subTest(held=held):
                server._miner_account_client.get_standard_account.return_value = held
                refusal = server._closed_by_its_miner(HOTKEY)
                self.assertEqual(refusal is not None, refused, refusal)


if __name__ == "__main__":
    unittest.main()
