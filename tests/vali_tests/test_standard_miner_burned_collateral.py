"""
Standard accounts that burn their collateral at opening (from ValiConfig.STANDARD_MINER_BURN_START_MS on): the burn
of the collateral the account is sized on, the rest of the deposit withdrawable freely, no slash on any elimination,
the refund decided when the account ends (its dollar cost, when it was closed or went inactive with net PnL since
funded above that cost; nothing otherwise), the signed close, and the refund paid through the weights over
STANDARD_MINER_REFUND_PAYOUT_DAYS days. Every service is mocked: no test servers are started.
"""
import json
import os
import shutil
import tempfile
import threading
import unittest
import uuid
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from bittensor_wallet import Keypair
from flask import Flask

from hexbytes import HexBytes
from web3.exceptions import TransactionNotFound

from entity_management.entity_manager import EntityManager
from tests.vali_tests.base_objects.test_base import TestBase
from time_util.time_util import MS_IN_WEEK, TimeUtil
from vali_objects.contract import opening_burn
from vali_objects.contract.contract_client import ContractClient
from vali_objects.contract.validator_contract_manager import ValidatorContractManager
from vali_objects.enums.elimination_reason_enum import EliminationReason
from vali_objects.enums.miner_bucket_enum import MinerBucket
from vali_objects.miner_account.miner_account_manager import MinerAccountManager
from vali_objects.miner_account.standard_miner import (REFUND_KEEPING_REASONS, OpeningRejected, StandardMinerAccount,
                                                       funded_since_ms, net_pnl_since_usd, refund_earned_usd)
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

    def test_a_position_opened_once_the_close_was_checked_counts_only_a_loss(self):
        CLOSED_MS = FUNDED_MS + 30 * DAY_MS
        # An order that passed the order gate between the close's check and its row
        before = position(FUNDED_MS, realized=600.0, uuid="before")
        won = position(CLOSED_MS, realized=1_000.0, uuid="won")
        lost = position(CLOSED_MS + 1, realized=-200.0, uuid="lost")
        self.assertEqual(net_pnl_since_usd([before, won], FUNDED_MS, closed_at_ms=CLOSED_MS), 600.0)
        self.assertEqual(net_pnl_since_usd([before, won, lost], FUNDED_MS, closed_at_ms=CLOSED_MS), 400.0)
        # No close time: every position counts in full
        self.assertEqual(net_pnl_since_usd([before, won, lost], FUNDED_MS), 1_400.0)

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
    m._chain_read_failures = {}
    m._chain_read_lock = threading.Lock()
    m._burn_read_times, m._burn_read_times_lock = {}, threading.Lock()
    m._burn_reads_paused_until, m._burn_rate_limit_backoff_s = 0.0, 0.0
    m._account_locks = {}
    m._account_locks_guard = threading.Lock()
    m._burn_intents = {}
    m._burn_intents_lock = threading.Lock()
    m._burn_intents_unreadable = False
    m._save_burn_intents = MagicMock()
    m._burn_refusals = {}
    m._collateral_subtensor_endpoint, m._node_collateral_manager = None, None  # no node of its own
    m._node_burn_substrate, m._node_burn_evm = None, None
    m._burn_refusals_lock = threading.Lock()
    m._save_burn_refusals = MagicMock()
    m._opening_lock = threading.Lock()
    m._opening_generation = 0
    m._test_burn_start = None
    m._slack_notifier = None
    m.BURN_WAIT_S = 0.0
    m.BURN_POLL_S = 0.0
    m._entity_collateral_client = MagicMock()
    m._entity_collateral_client.compute_entity_required_collateral.return_value = 0.0  # not an entity
    return m


class TestTheOpeningBurn(TestBase):
    """From the start date on, an opening burns the locked theta, with the miner's signed consent for this subnet, as
    one signed transaction written to disk before it is sent. It opens only once that transaction landed; while it can
    still land, every retry sends the same transaction again and nothing else is signed, however long it takes; only
    once it can never land does a new opening sign a new one. Before the start, or with the switch off, nothing
    changes. The chain is faked at the transaction: signed, sent, and its outcome."""

    def setUp(self):
        super().setUp()
        m = bare_contract_manager()
        m.get_miner_collateral_balance = MagicMock(return_value=10.0)
        m._standard_miner_opening = MagicMock(side_effect=lambda hotkey, tier, *terms: (record(), False))
        m._opening_checks = MagicMock(return_value=None)
        m._challenge_period_client = MagicMock()
        m._challenge_period_client.has_miner.return_value = False
        m._trade_all_markets = MagicMock()
        m._miner_account_client = MagicMock()
        m._miner_account_client.open_standard_account.side_effect = lambda hotkey, rec: rec
        m._broadcast_standard_miner_opening = MagicMock()
        m._add_opening_state = MagicMock()
        m.slash_miner_collateral = MagicMock(side_effect=AssertionError("an opening burn never goes through the "
                                                                        "capped slash"))
        m.collateral_manager = MagicMock()
        m.wallet = MagicMock()
        m._sign_opening_burn = MagicMock(side_effect=self._sign)
        m._send_opening_burn = MagicMock()
        m._opening_burn_outcome = MagicMock(side_effect=lambda burn: self.outcomes[burn["tx_hash"]])
        secrets = patch("vali_objects.contract.validator_contract_manager.ValiUtils.get_secret", return_value="secret")
        secrets.start()
        self.addCleanup(secrets.stop)
        self.m = m
        self.signed = []
        self.outcomes = {}

    def _sign(self, hotkey, amount_rao):
        tx_hash = f"0xtx{len(self.signed) + 1}"
        self.signed.append((hotkey, amount_rao))
        self.outcomes[tx_hash] = opening_burn.LANDED
        return {"tx_hash": tx_hash, "raw_tx": "0xraw", "nonce": 40 + len(self.signed), "amount_rao": amount_rao}

    def _start(self, mainnet=None, testnet=None):
        for name, value in (("STANDARD_MINER_BURN_START_MS", mainnet), ("STANDARD_MINER_BURN_START_MS_TESTNET", testnet)):
            switch = patch.object(ValiConfig, name, value)
            switch.start()
            self.addCleanup(switch.stop)

    def _open(self, consent=True, netuid=8):
        return self.m.open_standard_miner_account(HOTKEY, 3, burn_consent=consent, netuid=netuid)

    def _pending_first(self):
        """The next signed burn stays pending until told otherwise."""
        sign = self.m._sign_opening_burn.side_effect

        def sign_pending(hotkey, amount_rao):
            burn = sign(hotkey, amount_rao)
            self.outcomes[burn["tx_hash"]] = opening_burn.PENDING
            self.m._sign_opening_burn.side_effect = sign
            return burn
        self.m._sign_opening_burn.side_effect = sign_pending

    def test_off_or_before_the_start_nothing_is_burned(self):
        for mainnet in (None, NOW_MS + 1):
            with self.subTest(start=mainnet):
                self._start(mainnet=mainnet, testnet=NOW_MS)
                opened, message, account = self._open(consent=False, netuid=None)
                self.assertTrue(opened, message)
                self.assertIsNone(account["burned_theta"])
                self.assertIn("locking", message)
        self.assertEqual(self.signed, [])

    def test_from_the_start_the_locked_theta_is_burned_once_with_consent_for_this_subnet(self):
        self._start(mainnet=NOW_MS)
        for consent, netuid, refusal in ((False, 8, "burn_collateral"), (True, None, "netuid 8"),
                                         (True, 116, "netuid 8"), (True, True, "netuid 8")):
            with self.subTest(consent=consent, netuid=netuid):
                opened, message, _ = self._open(consent=consent, netuid=netuid)
                self.assertFalse(opened)
                self.assertIn(refusal, message)
        self.assertEqual(self.signed, [])
        opened, message, account = self._open()
        self.assertTrue(opened, message)
        self.assertEqual(self.signed, [(HOTKEY, 5_000_000_000)])
        self.m._send_opening_burn.assert_called_once()
        self.assertEqual(account["burned_theta"], LOCKED)
        self.assertIn("burning", message)
        self.assertIn("$500.00", message)
        self.assertIn("withdraws freely", message)
        self.assertEqual(self.m._burn_intents, {})
        self.m._broadcast_standard_miner_opening.assert_called_once_with(HOTKEY, burned())
        # The vault's share is burned once, from the landed transaction's amount
        self.m.collateral_manager.burn.assert_called_once()
        self.assertEqual(self.m.collateral_manager.burn.call_args.kwargs["amount"],
                         int(5_000_000_000 * ValiConfig.SLASH_BURN_PROPORTION))

    def test_the_burn_is_signed_sent_and_its_vault_share_burned_under_the_collateral_signing_lock(self):
        """The burn takes the owner's next nonce, so from signing to its first send no other collateral transaction may
        sign; the vault's share goes over the SDK's one websocket like every other collateral transaction."""
        self._start(mainnet=NOW_MS)
        seen = {}

        def active(name):
            def record_active(*args, **kwargs):
                seen.setdefault(name, (ValidatorContractManager._chain_write_active or {}).get("operation"))
                return self._sign(*args) if name == "sign" else None
            return record_active
        self.m._sign_opening_burn.side_effect = active("sign")
        self.m._send_opening_burn.side_effect = active("send")
        self.m.collateral_manager.burn.side_effect = active("vault burn")
        opened, message, _ = self._open()
        self.assertTrue(opened, message)
        self.assertEqual(seen, {"sign": "opening_burn", "send": "opening_burn", "vault burn": "burn"})
        self.assertIsNone(ValidatorContractManager._chain_write_active)

    def test_a_busy_collateral_signing_lock_refuses_the_opening_with_nothing_signed(self):
        self._start(mainnet=NOW_MS)
        self.m.OPENING_CHAIN_WRITE_WAIT_S = 0.05
        held, release = threading.Event(), threading.Event()

        def hold():
            with self.m._chain_write("slash", "other"):
                held.set()
                release.wait(5)
        holder = threading.Thread(target=hold)
        holder.start()
        try:
            held.wait(5)
            opened, message, _ = self._open()
        finally:
            release.set()
            holder.join(5)
        self.assertFalse(opened)
        self.assertIn("Another collateral transaction is in progress; nothing was taken", message)
        self.assertEqual(self.signed, [])
        self.m._send_opening_burn.assert_not_called()
        self.assertEqual(self.m._burn_intents, {})
        # Once the lock is free the same request opens
        opened, message, _ = self._open()
        self.assertTrue(opened, message)

    def test_the_testnet_reads_its_own_start(self):
        self._start(mainnet=None, testnet=NOW_MS)
        self.m.is_testnet = True
        self.m.config = SimpleNamespace(netuid=116)
        _, _, account = self._open(netuid=116)
        self.assertEqual(account["burned_theta"], LOCKED)

    def test_what_is_refused_before_anything_is_signed(self):
        self._start(mainnet=NOW_MS)
        self.m._standard_miner_opening.side_effect = lambda hotkey, tier, *terms: (record(locked_theta=1_500.0), False)
        self.assertIn("one burn takes", self._open()[1])
        self.m._standard_miner_opening.side_effect = lambda hotkey, tier, *terms: (record(), False)
        self.m.get_miner_collateral_balance.return_value = LOCKED - 0.01  # withdrawn since the sizing read
        message = self._open()[1]
        self.assertIn("is below the", message)
        self.assertIn("nothing was taken", message)
        self.assertNotIn("could not be read", message)
        self.m.get_miner_collateral_balance.return_value = None
        self.assertIn("could not be read", self._open()[1])
        self.m.get_miner_collateral_balance.return_value = 10.0
        self.m._burn_intents_unreadable = True
        self.assertIn("paused", self._open()[1])
        self.assertEqual(self.signed, [])
        self.assertEqual(self.m._burn_intents, {})

    def test_a_burn_that_cannot_be_signed_or_written_is_never_sent(self):
        self._start(mainnet=NOW_MS)
        self.m._sign_opening_burn.side_effect = RuntimeError("execution reverted: balance too low")
        opened, message, _ = self._open()
        self.assertFalse(opened)
        self.assertIn("nothing was taken", message)
        self.m._sign_opening_burn.side_effect = self._sign
        self.m._save_burn_intents.side_effect = OSError("disk full")
        opened, message, _ = self._open()
        self.assertFalse(opened)
        self.assertIn("nothing was taken", message)
        self.m._send_opening_burn.assert_not_called()
        self.assertEqual(self.m._burn_intents, {})

    def test_a_pending_burn_is_sent_again_and_never_replaced_however_long_it_takes(self):
        self._start(mainnet=NOW_MS)
        self._pending_first()
        opened, message, _ = self._open()
        self.assertFalse(opened)
        self.assertIn("not confirmed yet", message)
        burn = self.m._burn_intents[HOTKEY]["burn"]
        self.m._miner_account_client.open_standard_account.assert_not_called()
        # Retries, the alert time long past: the same transaction is sent again, nothing new is signed
        self.m._slack_notifier = MagicMock()
        for _ in range(3):
            opened, message, _ = self._open()
            self.assertFalse(opened)
            self.assertIn("still being confirmed", message)
        self.m._slack_notifier.send_message.assert_not_called()
        self.m._burn_intents[HOTKEY]["created_ms"] -= ValiConfig.STANDARD_MINER_BURN_ALERT_MS
        self.assertFalse(self._open()[0])
        self.m._slack_notifier.send_message.assert_called_once()
        self.assertEqual(len(self.signed), 1)
        self.assertTrue(all(call.args == (burn,) for call in self.m._send_opening_burn.call_args_list))
        self.assertEqual(self.m._send_opening_burn.call_count, 5)
        # It lands: the account opens on the record it paid for, not sized again
        self.outcomes[burn["tx_hash"]] = opening_burn.LANDED
        opened, message, account = self._open()
        self.assertTrue(opened, message)
        self.assertEqual(len(self.signed), 1)
        self.assertEqual(self.m._standard_miner_opening.call_count, 1)
        self.assertEqual(account["burned_theta"], LOCKED)
        self.assertEqual(self.m._burn_intents, {})
        self.m.collateral_manager.burn.assert_called_once()

    def test_a_burn_that_can_never_land_is_dropped_and_a_new_opening_signs_afresh(self):
        self._start(mainnet=NOW_MS)
        # Reverted at once (the collateral was withdrawn meanwhile): refused, nothing taken
        sign = self.m._sign_opening_burn.side_effect
        self.m._sign_opening_burn.side_effect = lambda hotkey, amount: {
            **sign(hotkey, amount), "tx_hash": "0xreverted"}
        self.outcomes["0xreverted"] = opening_burn.REVERTED
        opened, message, _ = self._open()
        self.assertFalse(opened)
        self.assertIn("did not go through", message)
        self.assertEqual(self.m._burn_intents, {})
        self.m.collateral_manager.burn.assert_not_called()
        # Pending, then proven replaced (another transaction holds its nonce): the retry signs a new burn and opens on it
        self.m._sign_opening_burn.side_effect = sign
        self._pending_first()
        self.assertFalse(self._open()[0])
        first = self.m._burn_intents[HOTKEY]["burn"]["tx_hash"]
        self.outcomes[first] = opening_burn.REPLACED
        opened, message, account = self._open()
        self.assertTrue(opened, message)
        self.assertEqual(len(self.signed), 3)
        self.assertEqual(account["burned_theta"], LOCKED)
        self.m.collateral_manager.burn.assert_called_once()

    def test_a_record_that_failed_to_write_after_the_burn_opens_on_retry_without_a_second_burn(self):
        self._start(mainnet=NOW_MS)
        self.m._miner_account_client.open_standard_account.side_effect = RuntimeError("miner account server down")
        with self.assertRaises(RuntimeError):
            self._open()
        self.assertTrue(self.m._burn_intents[HOTKEY]["landed"])
        self.m._miner_account_client.open_standard_account.side_effect = lambda hotkey, rec: rec
        self.m._send_opening_burn.reset_mock()
        opened, message, account = self._open()
        self.assertTrue(opened, message)
        self.assertEqual(len(self.signed), 1)
        self.m._send_opening_burn.assert_not_called()
        self.m._standard_miner_opening.assert_called_once()
        self.m.collateral_manager.burn.assert_called_once()
        self.assertEqual(account["burned_theta"], LOCKED)
        self.assertEqual(self.m._burn_intents, {})

    def test_a_landed_burn_whose_hotkey_may_no_longer_open_is_kept_and_alerted(self):
        self._start(mainnet=NOW_MS)
        self._pending_first()
        self._open()
        burn = self.m._burn_intents[HOTKEY]["burn"]
        self.outcomes[burn["tx_hash"]] = opening_burn.LANDED
        self.m._opening_checks.side_effect = OpeningRejected("An entity hotkey cannot open a trading account")
        self.m._slack_notifier = MagicMock()
        opened, message, _ = self._open()
        self.assertFalse(opened)
        self.assertIn("entity", message)
        # The miner is told the burn went through, not only the refusal
        self.assertIn(f"burn of {LOCKED:.4f} theta went through", message)
        self.assertIn("operator has been alerted", message)
        self.m._slack_notifier.send_message.assert_called_once()
        self.assertTrue(self.m._burn_intents[HOTKEY]["landed"])
        self.m._miner_account_client.open_standard_account.assert_not_called()
        # Asked again, nothing is signed or sent again
        self.m._send_opening_burn.reset_mock()
        self.assertFalse(self._open()[0])
        self.assertEqual(len(self.signed), 1)
        self.m._send_opening_burn.assert_not_called()
        self.m.collateral_manager.burn.assert_called_once()

    def test_a_burn_that_lands_in_the_first_request_still_rechecks_the_hotkey(self):
        # An entity registration raced the opening while its burn was being mined
        self._start(mainnet=NOW_MS)
        self.m._opening_checks.side_effect = OpeningRejected("An entity hotkey cannot open a trading account")
        self.m._slack_notifier = MagicMock()
        opened, message, _ = self._open()
        self.assertFalse(opened)
        self.assertIn("entity", message)
        self.assertIn("went through", message)
        self.assertTrue(self.m._burn_intents[HOTKEY]["landed"])
        self.m._miner_account_client.open_standard_account.assert_not_called()
        self.m._slack_notifier.send_message.assert_called_once()

    def test_a_request_sent_again_while_the_first_holds_the_hotkey_is_answered_at_once(self):
        # The first request still waits for its burn (or a withdrawal runs): the second does not queue behind it
        self._start(mainnet=NOW_MS)
        self.m.OPENING_LOCK_WAIT_S = 0.01
        lock = self.m._account_lock(HOTKEY)
        lock.acquire()
        try:
            opened, message, _ = self._open()
        finally:
            lock.release()
        self.assertFalse(opened)
        self.assertIn("already being processed", message)
        self.assertEqual(self.signed, [])
        # Released, the next request goes through
        self.assertTrue(self._open()[0])

    def test_the_opening_rpc_outlasts_the_opening(self):
        # The hotkey's lock, then the opening lock, then the burn
        self.assertGreater(ValiConfig.STANDARD_MINER_OPENING_RPC_TIMEOUT_S,
                           2 * ValidatorContractManager.OPENING_LOCK_WAIT_S + ValidatorContractManager.BURN_WAIT_S
                           + 2 * ValidatorContractManager.BURN_POLL_S)
        client = object.__new__(ContractClient)
        client._invoke_rpc = MagicMock(return_value=(True, "", {}))
        client.open_standard_miner_account(HOTKEY, 3, burn_consent=True, netuid=8)
        self.assertEqual(client._invoke_rpc.call_args.kwargs["timeout_s"],
                         ValiConfig.STANDARD_MINER_OPENING_RPC_TIMEOUT_S)

    def test_a_crash_after_the_record_was_written_opens_nothing_new(self):
        self._start(mainnet=NOW_MS)
        self.m._burn_intents[HOTKEY] = {"record": burned().to_dict(), "landed": True, "created_ms": NOW_MS,
                                        "alpha_burn_sent": True,
                                        "burn": {"tx_hash": "0xold", "raw_tx": "0x", "nonce": 1, "amount_rao": 1}}
        self.m._opening_checks.return_value = burned()
        self.m._challenge_period_client.has_miner.return_value = True
        opened, message, _ = self._open()
        self.assertTrue(opened)
        self.assertIn("already opened", message)
        self.assertEqual(self.signed, [])
        self.m.collateral_manager.burn.assert_not_called()
        self.assertEqual(self.m._burn_intents, {})

    def test_an_account_already_opened_is_not_burned_again(self):
        self._start(mainnet=NOW_MS)
        self.m._standard_miner_opening.side_effect = lambda hotkey, tier, *terms: (burned(), True)
        self.m._challenge_period_client.has_miner.return_value = True
        opened, message, _ = self._open()
        self.assertTrue(opened)
        self.assertIn("already opened", message)
        self.assertEqual(self.signed, [])

    def test_the_pending_burns_survive_a_restart_and_an_unreadable_file_pauses_openings(self):
        directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, directory)
        path = os.path.join(directory, "standard_miner_burn_intents.json")
        self.m._burn_intents_file = MagicMock(return_value=path)
        self.m._burn_intents_marker = lambda: ValidatorContractManager._burn_intents_marker(self.m)
        self.m._burn_intents = {HOTKEY: {"record": burned().to_dict(), "landed": False, "created_ms": NOW_MS,
                                         "burn": {"tx_hash": "0xa", "raw_tx": "0xb", "nonce": 7, "amount_rao": 5}}}
        ValidatorContractManager._save_burn_intents(self.m)
        self.assertEqual(sorted(os.listdir(directory)),
                         ["standard_miner_burn_intents.json", "standard_miner_burn_intents.marker"])
        restarted = bare_contract_manager()
        restarted._burn_intents_file = MagicMock(return_value=path)
        self.assertEqual(ValidatorContractManager._load_burn_intents(restarted), self.m._burn_intents)
        self.assertFalse(restarted._burn_intents_unreadable)
        with open(path, "w") as f:
            f.write('{"standard_miner_hotkey": {"rec')
        self.assertEqual(ValidatorContractManager._load_burn_intents(restarted), {})
        self.assertTrue(restarted._burn_intents_unreadable)
        # Never written here: no pending burns. Written once and now missing (deleted, left behind): paused
        fresh = bare_contract_manager()
        fresh._burn_intents_file = MagicMock(return_value=os.path.join(directory, "none.json"))
        self.assertEqual(ValidatorContractManager._load_burn_intents(fresh), {})
        self.assertFalse(fresh._burn_intents_unreadable)
        os.remove(path)
        lost = bare_contract_manager()
        lost._burn_intents_file = MagicMock(return_value=path)
        self.assertEqual(ValidatorContractManager._load_burn_intents(lost), {})
        self.assertTrue(lost._burn_intents_unreadable)

    def test_the_settler_opens_a_landed_burn_and_never_signs(self):
        self._start(mainnet=NOW_MS)
        self._pending_first()
        self._open()
        burn = self.m._burn_intents[HOTKEY]["burn"]
        self.m._slack_notifier = MagicMock()
        self.m.settle_pending_burns()
        self.m._miner_account_client.open_standard_account.assert_not_called()
        # Unsettled past the alert time: alerted once an hour, not every pass
        self.m._burn_intents[HOTKEY]["created_ms"] -= ValiConfig.STANDARD_MINER_BURN_ALERT_MS
        self.m.settle_pending_burns()
        self.m.settle_pending_burns()
        self.m._slack_notifier.send_message.assert_called_once()
        # A hotkey whose opening is running is left to it
        with self.m._account_lock(HOTKEY):
            self.outcomes[burn["tx_hash"]] = opening_burn.LANDED
            self.m.settle_pending_burns()
        self.m._miner_account_client.open_standard_account.assert_not_called()
        # Landed: the account opens with no request from the miner
        self.m.settle_pending_burns()
        self.m._miner_account_client.open_standard_account.assert_called_once_with(HOTKEY, burned())
        self.m._broadcast_standard_miner_opening.assert_called_once_with(HOTKEY, burned())
        self.assertEqual(self.m._burn_intents, {})
        self.assertEqual(len(self.signed), 1)
        self.m.collateral_manager.burn.assert_called_once()

    def test_the_settler_drops_a_burn_proven_never_to_land_and_signs_nothing(self):
        self._start(mainnet=NOW_MS)
        self._pending_first()
        self._open()
        self.outcomes[self.m._burn_intents[HOTKEY]["burn"]["tx_hash"]] = opening_burn.REPLACED
        self.m.settle_pending_burns()
        self.assertEqual(self.m._burn_intents, {})
        self.assertEqual(len(self.signed), 1)
        self.m._miner_account_client.open_standard_account.assert_not_called()


OWNER = "0x00000000000000000000000000000000000000aa"
OURS = "0x" + "ab" * 32
THEIRS = "0x" + "cd" * 32


class FakeEth:
    """The eth calls opening_burn makes, on a chain whose finalized block, owner nonces, block contents and receipt are
    set. Block n has hash "0xblock<n>"."""

    def __init__(self, finalized=97, nonce_at=None, receipt=None, known=False, finalized_served=True, blocks=None):
        self.finalized, self.nonce_at = finalized, nonce_at or (lambda block: 0)
        self.receipt, self.finalized_served, self.blocks = receipt, finalized_served, blocks or {}
        self.block_number = finalized + 3
        self.sent, self.read_blocks = [], []

    def get_transaction_receipt(self, tx_hash):
        if isinstance(self.receipt, Exception):
            raise self.receipt
        if self.receipt is None:
            raise TransactionNotFound("not found")
        return self.receipt

    def get_block(self, block, full_transactions=False):
        if block == "finalized":
            if not self.finalized_served:
                raise ValueError("unknown block tag")
            return {"number": self.finalized}
        self.read_blocks.append(block)
        return {"hash": f"0xblock{block}", "transactions": self.blocks.get(block, [])}

    def get_transaction_count(self, address, block_identifier):
        return self.nonce_at(block_identifier)

    def send_raw_transaction(self, raw):
        self.sent.append(raw)
        raise ValueError("already known")


class TestTheBurnTransaction(TestBase):
    """opening_burn.outcome, on the finalized block only: landed or reverted from its receipt; replaced only on positive
    proof (the block in which the owner's nonce passed it holds another transaction with that nonce); pending
    otherwise, however the node fails or lags."""

    BURN = {"tx_hash": OURS, "raw_tx": "0x01", "nonce": 41, "amount_rao": 5_000_000_000, "signed_block": 50}

    def _read(self, eth, burn=None):
        return opening_burn.outcome(None, burn or self.BURN, OWNER, web3=SimpleNamespace(eth=eth))

    def test_a_receipt_settles_it_once_its_block_is_final_and_canonical(self):
        def receipt(block, status, block_hash=None):
            return {"blockNumber": block, "status": status, "blockHash": block_hash or f"0xblock{block}"}
        self.assertEqual(self._read(FakeEth(receipt=receipt(97, 1))), opening_burn.LANDED)
        self.assertEqual(self._read(FakeEth(receipt=receipt(98, 1))), opening_burn.PENDING)
        self.assertEqual(self._read(FakeEth(receipt=receipt(97, 0))), opening_burn.REVERTED)
        self.assertEqual(self._read(FakeEth(receipt=receipt(98, 0))), opening_burn.PENDING)
        self.assertEqual(self._read(FakeEth(receipt=receipt(97, 1, "0xfork"))), opening_burn.PENDING)
        # A node that does not serve the finalized block settles nothing
        self.assertEqual(self._read(FakeEth(receipt=receipt(10, 1), finalized_served=False)), opening_burn.PENDING)

    def _replacing(self, tx_from=OWNER, tx_hash=THEIRS, tx_nonce=41, used_from=60):
        """The owner's nonce passes 41 at block used_from, which holds the given transaction."""
        return FakeEth(nonce_at=lambda block: 42 if block >= used_from else 41,
                       blocks={used_from: [{"from": tx_from, "nonce": tx_nonce, "hash": HexBytes(tx_hash)}]})

    def test_replaced_only_on_proof_from_the_block_that_used_its_nonce(self):
        eth = self._replacing()
        self.assertEqual(self._read(eth), opening_burn.REPLACED)
        self.assertEqual(eth.read_blocks[-1], 60)
        # The block holds this burn (its receipt not served: a lagging index or a pruned receipt): not replaced
        self.assertEqual(self._read(self._replacing(tx_hash=OURS)), opening_burn.PENDING)
        # No transaction from the owner with that nonce found there: not shown
        self.assertEqual(self._read(self._replacing(tx_from="0x" + "11" * 20)), opening_burn.PENDING)
        self.assertEqual(self._read(self._replacing(tx_nonce=40)), opening_burn.PENDING)
        # The nonce not used yet by the finalized block
        self.assertEqual(self._read(FakeEth(nonce_at=lambda block: 41)), opening_burn.PENDING)
        # Too long after its signing to read the state on a pruned node, or no signing block: left for an operator
        late = {**self.BURN, "signed_block": 97 - ValiConfig.STANDARD_MINER_BURN_PROOF_WINDOW_BLOCKS - 1}
        self.assertEqual(self._read(self._replacing(), burn=late), opening_burn.PENDING)
        unknown = {key: value for key, value in self.BURN.items() if key != "signed_block"}
        self.assertEqual(self._read(self._replacing(), burn=unknown), opening_burn.PENDING)
        # Already used at its signing block (cannot be): not shown
        self.assertEqual(self._read(self._replacing(used_from=40)), opening_burn.PENDING)

    def test_a_node_error_is_pending(self):
        self.assertEqual(self._read(FakeEth(receipt=ConnectionError("429"))), opening_burn.PENDING)
        eth = self._replacing()
        eth.get_block = MagicMock(side_effect=ConnectionError("429"))
        self.assertEqual(self._read(eth), opening_burn.PENDING)

    def test_sending_again_is_harmless_and_signing_sends_nothing(self):
        eth = FakeEth()
        opening_burn.send(None, self.BURN, web3=SimpleNamespace(eth=eth))
        self.assertEqual(eth.sent, [bytes.fromhex("01")])
        built, order = {}, []

        def build_transaction(fields):
            built.update(fields)
            return {"tx": "slash"}
        slash_contract = MagicMock()
        slash_contract.functions.slash.return_value.build_transaction.side_effect = build_transaction

        class Eth:
            contract = MagicMock(return_value=slash_contract)
            account = SimpleNamespace(sign_transaction=MagicMock(return_value=SimpleNamespace(
                hash=bytes.fromhex("ab" * 32), raw_transaction=bytes.fromhex("cd"))))
            send_raw_transaction = MagicMock()

            @property
            def block_number(self):
                order.append("block")
                return 50

            def get_transaction_count(self, address, block_identifier):
                order.append(("nonce", address, block_identifier))
                return 41

            def get_block(self, block):
                order.append(("block", block))
                return {"baseFeePerGas": 10_000_000_000}

            max_priority_fee = 1_000_000
        eth = Eth()
        manager = SimpleNamespace(program_address="0xprogram", abi=[], network=SimpleNamespace(evm_chain_id=964))
        hotkey = Keypair.create_from_uri("//Bob").ss58_address
        burn = opening_burn.sign_slash(manager, hotkey, 5_000_000_000, OWNER, "key", web3=SimpleNamespace(eth=eth))
        self.assertEqual(burn, {"tx_hash": OURS, "raw_tx": "0xcd", "nonce": 41, "amount_rao": 5_000_000_000,
                                "signed_block": 50})
        # Never re-priced, so its fee cap leaves room for the base fee to rise (only the base fee and tip are paid)
        self.assertEqual(built, {"chainId": 964, "from": OWNER, "nonce": 41, "maxPriorityFeePerGas": 1_000_000,
                                 "maxFeePerGas": 1_000_000 + 10_000_000_000
                                 * ValiConfig.STANDARD_MINER_BURN_BASE_FEE_HEADROOM})
        self.assertEqual(order, ["block", ("nonce", OWNER, "pending"), ("block", "latest")])
        Eth.send_raw_transaction.assert_not_called()
        # A chain without a base fee leaves the pricing to web3
        built.clear()
        Eth.get_block = lambda self, block: {}
        opening_burn.sign_slash(manager, hotkey, 5_000_000_000, OWNER, "key", web3=SimpleNamespace(eth=eth))
        self.assertEqual(built, {"chainId": 964, "from": OWNER, "nonce": 41})
        self.assertEqual(opening_burn.theta_to_rao(LOCKED), 5_000_000_000)
        self.assertEqual(opening_burn.theta_to_rao(0.1 + 0.2), 300_000_000)


class TestEntityRegistrationWhileABurnIsPending(TestBase):
    """A hotkey whose account opening's burn is not settled cannot register as an entity."""

    def test_refused(self):
        manager = object.__new__(EntityManager)
        manager.running_unit_tests = True
        manager.is_mothership = True
        manager._entities_lock = threading.RLock()
        manager.entities = {}
        manager._registrations_in_progress = set()
        manager._position_client = MagicMock()
        manager._position_client.get_positions_for_one_hotkey.return_value = []
        manager._miner_account_client = MagicMock()
        manager._miner_account_client.get_standard_account.return_value = None
        manager._contract_client = MagicMock()
        manager._contract_client.has_pending_burn.return_value = True
        registered, message = manager.register_entity(HOTKEY)
        self.assertFalse(registered)
        self.assertIn("opening a trading account", message)
        manager._contract_client.slash_miner_collateral.assert_not_called()
        self.assertEqual(manager._registrations_in_progress, set())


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

    def test_the_close_takes_effect_when_the_account_was_seen_flat(self):
        # The positions are read at the check; the row's time is no later, so a position an order opens after the
        # check (the order gate takes no lock) is opened at or after the close and counts only against the refund
        checked = []

        def positions(hotkey):
            checked.append(TimeUtil.now_in_millis())
            return []
        self.m._position_client.get_positions_for_one_hotkey.side_effect = positions
        self.assertTrue(self.m.close_standard_miner_account(HOTKEY, 8)[0])
        self.assertLessEqual(self.m._elimination_client.append_elimination_row.call_args.kwargs["elimination_time_ms"],
                             checked[0])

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

    def test_a_peer_leaves_the_pending_decisions_to_the_mothership(self):
        # A peer takes the decision from the mothership's broadcast instead of recomputing it from every position
        self.m._miner_account_client.is_mothership.return_value = False
        self.m._miner_account_client.get_standard_accounts.return_value = {HOTKEY: burned(closed_at_ms=NOW_MS)}
        self.m.eliminations[HOTKEY] = SimpleNamespace(reason=ACCOUNT_CLOSED.value)
        self.m._position_client.get_positions_for_one_hotkey.reset_mock()
        self.m._decide_pending_refunds()
        self.m._miner_account_client.get_standard_accounts.assert_not_called()
        self.m._position_client.get_positions_for_one_hotkey.assert_not_called()
        self.m._miner_account_client.set_standard_refund.assert_not_called()

    def test_the_refund_counts_a_position_opened_after_the_close_only_as_a_loss(self):
        self.m._miner_account_client.get_standard_account.side_effect = lambda hotkey: burned(
            closed_at_ms=FUNDED_MS + 30 * DAY_MS, closed_reason=ACCOUNT_CLOSED.value)
        self.positions = [position(FUNDED_MS, realized=COST + 100.0, uuid="before"),
                          position(FUNDED_MS + 30 * DAY_MS, realized=-200.0, uuid="slipped_in")]
        self.m._decide_standard_refund(HOTKEY, ACCOUNT_CLOSED)
        self.m._miner_account_client.set_standard_refund.assert_called_once_with(HOTKEY, 0.0)
        self.m._miner_account_client.set_standard_refund.reset_mock()
        self.positions = [position(FUNDED_MS, realized=COST - 100.0, uuid="before"),
                          position(FUNDED_MS + 30 * DAY_MS, realized=1_000.0, uuid="slipped_in")]
        self.m._decide_standard_refund(HOTKEY, ACCOUNT_CLOSED)
        self.m._miner_account_client.set_standard_refund.assert_called_once_with(HOTKEY, 0.0)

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
        c._results_lock = threading.Lock()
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
