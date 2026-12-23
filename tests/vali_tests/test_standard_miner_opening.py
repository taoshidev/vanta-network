"""
Opening a standard miner's account: the size and locked theta from the collateral at today's price, the record,
the opening tier and SUBACCOUNT_CHALLENGE with the standard miner limits; orders rejected before the opening;
a size that collateral never changes; the challenge period's first sight of a real hotkey; and the transport of
an opening from the mothership to its peers.
"""
import contextlib
import dataclasses
import pickle
import threading
from types import SimpleNamespace
from unittest import mock
from unittest.mock import MagicMock, Mock, patch

import template.protocol
from shared_objects.rpc.rpc_client_base import RPCClientBase
from shared_objects.rpc.server_orchestrator import ServerOrchestrator, ServerMode
from shared_objects.rpc.server_registry import ServerRegistry
from tests.vali_tests.base_objects.test_base import TestBase
from vali_objects.challenge_period.challengeperiod_manager import ChallengePeriodManager
from vali_objects.contract.contract_client import ContractClient
from vali_objects.contract.contract_server import ContractServer
from vali_objects.contract.validator_contract_manager import ValidatorContractManager
from vali_objects.enums.drawdown_criteria_enum import DrawdownCriteria
from vali_objects.enums.elimination_reason_enum import EliminationReason
from vali_objects.enums.execution_type_enum import ExecutionType
from vali_objects.enums.miner_asset_class_enum import MinerAssetClass
from vali_objects.enums.miner_bucket_enum import MinerBucket
from vali_objects.enums.order_type_enum import OrderType
from vali_objects.miner_account.account_size_lock import AccountSizeLock
from vali_objects.miner_account.miner_account_client import MinerAccountClient
from vali_objects.miner_account.miner_account_manager import MinerAccount
from vali_objects.miner_account.miner_account_server import MinerAccountServer
from vali_objects.miner_account.standard_miner import (StandardMinerAccount, OpeningRejected, UPGRADE_MESSAGE,
                                                       check_confirmed_collateral_pct, highest_quoted_collateral_pct,
                                                       open_account)
from vali_objects.utils.order_processor import OrderProcessor
from vali_objects.utils.vali_utils import ValiUtils
from vali_objects.vali_config import RPCConnectionMode, TradePair, ValiConfig
from time_util.time_util import TimeUtil

CUTOFF = 5_000
NEW = "miner_registered_after_cutoff"
LEGACY = "miner_registered_at_cutoff"
VALIDATOR = "validator_registered_after_cutoff"
ENTITY = "entity_registered_after_cutoff"
HOTKEYS = [NEW, LEGACY, VALIDATOR, ENTITY]
BLOCKS = [CUTOFF + 1, CUTOFF, CUTOFF + 1, CUTOFF + 1]
STAKE_WEIGHTS = [0.0, 0.0, ValiConfig.STAKE_MIN, 0.0]
PRICE = 100.0  # set_hotkeys publishes equal reserves and a $100 TAO price, so one theta is worth $100
RAO = 10 ** 9
TIER = 2
PCT = ValiConfig.STANDARD_MINER_COLLATERAL_PCT_BY_TIER[TIER]
MIN_SIZE = ValiConfig.STANDARD_MINER_MIN_ACCOUNT_SIZE
MAX_SIZE = ValiConfig.STANDARD_MINER_MAX_ACCOUNT_SIZE
NOW_MS = 1_700_000_000_000
MOTHERSHIP = "mothership_hotkey"
PEER = "peer_validator_hotkey"
REAL_TESTNET_MOTHERSHIP = ValiConfig.MOTHERSHIP_HOTKEY_TESTNET  # what the test servers, in their own processes, verify against
CLIENT_PATHS = [
    "vali_objects.challenge_period.challengeperiod_manager." + name for name in (
        "PerfLedgerClient", "PositionManagerClient", "EliminationClient", "PlagiarismClient", "MinerAccountClient",
        "CommonDataClient", "AssetSelectionClient", "DebtLedgerClient", "LimitOrderClient", "EntityClient")
]


def record(**overrides) -> StandardMinerAccount:
    values = dict(opened_at_ms=NOW_MS, opening_leverage_tier=TIER, asset_class="crypto", account_size=50_000.0,
                  locked_theta=5.5, opening_price_usd=PRICE)
    values.update(overrides)
    return StandardMinerAccount(**values)


class TestOpenAccount(TestBase):
    """The pure sizing: collateral USD value over the tier's collateral percentage, within the size bounds."""

    def test_size_follows_the_collateral_at_the_tier_percentage(self):
        opened = open_account(5.5, PRICE, TIER, "crypto", NOW_MS)
        self.assertAlmostEqual(opened.account_size, 50_000.0)
        self.assertAlmostEqual(opened.locked_theta, 5.5)
        self.assertEqual((opened.opening_leverage_tier, opened.asset_class, opened.opening_price_usd, opened.opened_at_ms),
                         (TIER, "crypto", PRICE, NOW_MS))
        for tier, pct in ValiConfig.STANDARD_MINER_COLLATERAL_PCT_BY_TIER.items():
            with self.subTest(tier=tier):
                opened = open_account(5.0, PRICE, tier, "forex", NOW_MS)
                self.assertAlmostEqual(opened.account_size, 5.0 * PRICE / pct)
                self.assertAlmostEqual(opened.locked_theta * PRICE, opened.account_size * pct)
                self.assertLessEqual(opened.locked_theta, 5.0)

    def test_size_is_capped_and_the_collateral_beyond_the_locked_theta_stays_free(self):
        opened = open_account(50.0, PRICE, TIER, "crypto", NOW_MS)
        self.assertEqual(opened.account_size, MAX_SIZE)
        self.assertAlmostEqual(opened.locked_theta, MAX_SIZE * PCT / PRICE)
        self.assertLess(opened.locked_theta, 50.0)
        at_minimum = open_account(MIN_SIZE * PCT / PRICE, PRICE, TIER, "crypto", NOW_MS)
        self.assertAlmostEqual(at_minimum.account_size, MIN_SIZE)

    def test_rejections(self):
        for collateral, price, tier in ((0.5, PRICE, TIER), (5.5, 0.0, TIER), (5.5, None, TIER), (5.5, PRICE, 4),
                                        (5.5, PRICE, True), (5.5, PRICE, 2.0), (5.5, PRICE, [2]), (0.0, PRICE, TIER),
                                        (None, PRICE, TIER)):
            with self.subTest(collateral=collateral, price=price, tier=tier), self.assertRaises(OpeningRejected):
                open_account(collateral, price, tier, "crypto", NOW_MS)

    def test_a_given_size_locks_its_percentage_and_the_rest_stays_free(self):
        opened = open_account(10.0, PRICE, TIER, "all_markets", NOW_MS, drawdown_tier="medium", percentage=0.014,
                              account_size=50_000, miner_share=0.8)
        self.assertEqual((opened.account_size, opened.drawdown_tier, opened.miner_share), (50_000.0, "medium", 0.8))
        self.assertAlmostEqual(opened.locked_theta, 6.79)  # $679 of the $1,000: 3% less than the $700 deposit
        # Collateral worth exactly what the size needs opens and locks all of it
        exact = open_account(2.425, PRICE, TIER, "all_markets", NOW_MS, percentage=0.01, account_size=25_000)
        self.assertAlmostEqual(exact.locked_theta, 2.425)
        with self.assertRaises(OpeningRejected) as rejected:
            open_account(3.0, PRICE, TIER, "all_markets", NOW_MS, percentage=0.014, account_size=25_000)
        self.assertEqual(str(rejected.exception),
                         "The collateral is worth $300.00; a $25,000 account needs $350.00 at 1.40% collateral")
        # Without them: the leverage tier's percentage, a size from the collateral, the standard tier, paid in full
        older = open_account(5.5, PRICE, TIER, "crypto", NOW_MS)
        self.assertEqual((older.drawdown_tier, older.miner_share), ("standard", 1.0))

    def test_an_opening_needs_and_locks_3_percent_less_than_the_quoted_deposit(self):
        # In dollars for $25K, $50K and $100K, written out so that no price changes by accident
        full = {"standard": (242.50, 485.00, 970.00), "medium": (339.50, 679.00, 1_358.00),
                "high": (460.75, 921.50, 1_843.00)}
        with_the_launch_discount = {"standard": (194.00, 388.00, 776.00), "medium": (271.60, 543.20, 1_086.40),
                                    "high": (368.60, 737.20, 1_474.40)}
        for discount, prices in ((0.0, full), (0.2, with_the_launch_discount)):
            for tier, needed_usd in prices.items():
                pct = ValiConfig.STANDARD_MINER_COLLATERAL_PCT_BY_DRAWDOWN_TIER[tier] * (1 - discount)
                for account_size, needed in zip((25_000, 50_000, 100_000), needed_usd):
                    with self.subTest(discount=discount, tier=tier, account_size=account_size):
                        opened = open_account(needed / PRICE, PRICE, 3, "all_markets", NOW_MS, percentage=pct,
                                              account_size=account_size)
                        self.assertAlmostEqual(opened.locked_theta * PRICE, needed)
                        # A cent less is refused, and the refusal asks for the full deposit
                        with self.assertRaises(OpeningRejected) as rejected:
                            open_account((needed - 0.01) / PRICE, PRICE, 3, "all_markets", NOW_MS, percentage=pct,
                                         account_size=account_size)
                        self.assertIn(f"needs ${account_size * pct:,.2f} at", str(rejected.exception))

    def test_the_confirmed_percentage_check(self):
        check_confirmed_collateral_pct(0.014, 0.014)
        check_confirmed_collateral_pct(0.019, 0.014)  # a price that fell since the quote
        with self.assertRaises(OpeningRejected) as rose:
            check_confirmed_collateral_pct(0.010, 0.014)
        self.assertEqual(str(rose.exception), "The collateral percentage is now 1.40%, above the 1.00% you confirmed; "
                                              "run the command again to see the new price")
        # Above the highest quotable price, as a percentage sent as a whole number (1.0 for 1%) is, it is refused
        self.assertEqual(highest_quoted_collateral_pct(), 0.019)
        for bad in (0, -0.01, 0.02, 0.5, 1.0, 1, 1.5, float("nan"), float("inf"), True, "0.014", None):
            with self.subTest(bad=bad), self.assertRaises(OpeningRejected):
                check_confirmed_collateral_pct(bad, 0.014)

    def test_every_drawdown_tier_has_a_collateral_percentage_below_the_account_size(self):
        pct = ValiConfig.STANDARD_MINER_COLLATERAL_PCT_BY_DRAWDOWN_TIER
        self.assertEqual(set(pct), set(ValiConfig.STANDARD_MINER_DRAWDOWN_TIERS))
        self.assertTrue(all(0 < value < 1 for value in pct.values()))

    def test_the_account_size_comes_from_the_record_whatever_the_bucket(self):
        for bucket in (None, MinerBucket.SUBACCOUNT_CHALLENGE, MinerBucket.PRO_FUNDED, MinerBucket.ELIMINATED):
            with self.subTest(bucket=bucket):
                opened = MinerAccount(miner_hotkey=NEW, miner_bucket=bucket, standard_account=record())
                self.assertEqual(opened.get_account_size(), 50_000.0)
                self.assertEqual(opened.get_account_size(timestamp_ms=NOW_MS), 50_000.0)
                grown = MinerAccount(miner_hotkey=NEW, miner_bucket=bucket,
                                     standard_account=record(trading_account_size=250_000.0, pro_account_size=250_000.0))
                self.assertEqual(grown.get_account_size(), 250_000.0)
                self.assertEqual(grown.balance, 250_000.0)


class TestOpening(TestBase):
    """The opening through the contract manager, with the chain and the price mocked by the test servers."""

    @classmethod
    def setUpClass(cls):
        cls.orchestrator = ServerOrchestrator.get_instance()
        secrets = ValiUtils.get_secrets(running_unit_tests=True)
        cls.orchestrator.start_all_servers(mode=ServerMode.TESTING, secrets=secrets)
        cls.contract_client = cls.orchestrator.get_client('contract')
        cls.account_client = cls.orchestrator.get_client('miner_account')
        cls.metagraph_client = cls.orchestrator.get_client('metagraph')
        cls.challenge_period_client = cls.orchestrator.get_client('challenge_period')
        cls.entity_client = cls.orchestrator.get_client('entity')
        cls.elimination_client = cls.orchestrator.get_client('elimination')
        cls.asset_selection_client = cls.orchestrator.get_client('asset_selection')

    def setUp(self):
        super().setUp()
        self.orchestrator.clear_all_test_data()
        self.contract_client.clear_test_collateral_balances()
        # These openings carry no drawdown tier terms, which only the rules before the start take, and burn nothing
        self.contract_client.set_test_tiers_start_ms(None)
        self.contract_client.set_test_burn_start_ms(None)
        self.metagraph_client.set_hotkeys(HOTKEYS, block_at_registration=BLOCKS, stake_weight=STAKE_WEIGHTS,
                                          standard_miner_cutoff_block=CUTOFF)
        self.account_client.update_asset_selection(NEW, MinerAssetClass.CRYPTO)
        self.contract_client.set_test_collateral_balance(NEW, int(5.5 * RAO))

    def tearDown(self):
        self.contract_client.set_test_tiers_start_ms(None, use_config=True)
        self.contract_client.set_test_burn_start_ms(None, use_config=True)
        self.contract_client.clear_test_collateral_balances()
        self.orchestrator.clear_all_test_data()
        super().tearDown()

    def _open(self, hotkey=NEW, tier=TIER):
        return self.contract_client.open_standard_miner_account(hotkey, tier)

    def _rejection(self, hotkey=NEW, tier=TIER):
        opened, message, record_dict = self._open(hotkey, tier)
        self.assertFalse(opened, message)
        self.assertIsNone(record_dict)
        return message

    def test_an_opening_records_its_referral_once_checked(self):
        referral, entity_miner = "pem_referral", "entity_miner_only"
        self.assertTrue(self.entity_client.register_entity(entity_hotkey=referral, role="permissionless_entity_miner",
                                                           pem_take=0.2)[0])
        self.assertTrue(self.entity_client.register_entity(entity_hotkey=entity_miner, role="entity_miner")[0])
        for bad, refusal in ((NEW, "its own referral"), ("unknown_hotkey", "not a registered permissionless"),
                             (entity_miner, "not a registered permissionless")):
            with self.subTest(referral=bad):
                opened, message, record_dict = self.contract_client.open_standard_miner_account(NEW, TIER, referral_hotkey=
                                                                                                bad)
                self.assertFalse(opened)
                self.assertIn(refusal, message)
                self.assertIn("nothing more is taken", message)
                self.assertIsNone(self.account_client.get_standard_account(NEW))
        self.elimination_client.append_elimination_row(referral, EliminationReason.MAX_TOTAL_DRAWDOWN)
        opened, message, _ = self.contract_client.open_standard_miner_account(NEW, TIER, referral_hotkey=referral)
        self.assertFalse(opened)
        self.assertIn("has been eliminated", message)
        self.elimination_client.clear_eliminations()
        self.assertTrue(self.entity_client.set_pem_blacklisted(referral, True)[0])
        opened, message, _ = self.contract_client.open_standard_miner_account(NEW, TIER, referral_hotkey=referral)
        self.assertFalse(opened)
        self.assertIn("closed or been blacklisted", message)
        self.assertTrue(self.entity_client.set_pem_blacklisted(referral, False)[0])
        opened, message, record_dict = self.contract_client.open_standard_miner_account(NEW, TIER, referral_hotkey=referral)
        self.assertTrue(opened, message)
        self.assertEqual(record_dict["referral_hotkey"], referral)
        self.assertEqual(self.account_client.get_standard_account(NEW).referral_hotkey, referral)
        # An open account keeps the referral it opened with: a repeated request naming another changes nothing
        opened, message, again = self.contract_client.open_standard_miner_account(NEW, TIER, referral_hotkey="unknown_hotkey")
        self.assertTrue(opened, message)
        self.assertEqual(again["referral_hotkey"], referral)

    def test_an_opening_without_a_referral_records_none(self):
        opened, message, record_dict = self._open()
        self.assertTrue(opened, message)
        self.assertIsNone(record_dict["referral_hotkey"])

    def test_opening_fixes_the_size_and_starts_the_challenge(self):
        opened, message, record_dict = self._open()
        self.assertTrue(opened, message)
        opened_record = StandardMinerAccount.from_dict(record_dict)
        self.assertAlmostEqual(opened_record.account_size, 50_000.0)
        self.assertAlmostEqual(opened_record.locked_theta, 5.5)
        self.assertEqual(opened_record.opening_price_usd, PRICE)
        self.assertEqual(self.account_client.get_standard_account(NEW), opened_record)
        account = self.account_client.get_account(NEW)
        self.assertEqual((account.leverage_tier, account.miner_bucket), (TIER, MinerBucket.SUBACCOUNT_CHALLENGE))
        self.assertAlmostEqual(self.account_client.get_miner_account_size(NEW), 50_000.0)
        self.assertEqual(self.challenge_period_client.get_miner_bucket(NEW), MinerBucket.SUBACCOUNT_CHALLENGE)
        self.assertEqual(self.challenge_period_client.get_miner_start_time(NEW), opened_record.opened_at_ms)
        state = self.challenge_period_client.to_checkpoint_dict()[NEW]
        self.assertEqual(state["drawdown_criteria"], DrawdownCriteria.STATIC.value)
        self.assertEqual((state["intraday_drawdown_threshold_override"], state["static_drawdown_threshold_override"]),
                         ValiConfig.STANDARD_MINER_DRAWDOWN_TIERS["standard"])
        self.assertEqual((state["grow_intraday_drawdown_threshold_override"], state["eod_hwm_threshold_override"]),
                         (ValiConfig.STANDARD_MINER_INTRADAY_DRAWDOWN_THRESHOLD, ValiConfig.STANDARD_MINER_EOD_HWM_THRESHOLD))

        # Deposits afterwards are recorded at the fixed size, once per balance
        self.contract_client.set_test_collateral_balance(NEW, int(40 * RAO))
        self.assertTrue(self.contract_client.refresh_miner_account_size(NEW))
        self.assertTrue(self.contract_client.refresh_miner_account_size(NEW))
        self.assertAlmostEqual(self.account_client.get_miner_account_size(NEW), 50_000.0)
        records = self.account_client.get_account(NEW).collateral_records
        self.assertEqual((records[-1].account_size, records[-1].account_size_theta), (50_000.0, 40.0))
        self.assertEqual(len(records), 1)

        # A second request changes nothing and reports the account already opened
        opened, message, record_dict = self._open(tier=3)
        self.assertTrue(opened)
        self.assertIn("already opened", message)
        self.assertEqual(StandardMinerAccount.from_dict(record_dict), opened_record)
        self.assertEqual(self.account_client.get_account(NEW).leverage_tier, TIER)

    def test_a_request_for_an_opened_account_puts_a_missing_state_back(self):
        # As an opening interrupted before its challenge period state leaves the account
        self.account_client.set_standard_account(NEW, record())
        self.assertIsNone(self.challenge_period_client.get_miner_bucket(NEW))
        opened, message, _ = self._open()
        self.assertTrue(opened, message)
        self.assertEqual(self.challenge_period_client.get_miner_bucket(NEW), MinerBucket.SUBACCOUNT_CHALLENGE)
        self.assertEqual(self.challenge_period_client.get_miner_start_time(NEW), NOW_MS)
        self.assertEqual(self.account_client.get_account(NEW).leverage_tier, TIER)

    def test_a_quote_through_the_contract_server(self):
        # Before the tiers' start: the standard tier only, at the leverage tier's percentage (5.5 theta at $100 / 1.1%)
        quote = self.contract_client.quote_standard_miner_opening(NEW, TIER)
        self.assertEqual((quote["can_open"], quote["rules_active"], list(quote["tiers"])), (True, False, ["standard"]))
        self.assertEqual(quote["tiers"]["standard"]["collateral_pct"], PCT)
        self.assertAlmostEqual(quote["tiers"]["standard"]["account_size"], 50_000.0)
        self.assertIsNone(self.account_client.get_standard_account(NEW))

    def test_who_cannot_open(self):
        self.assertIn("existing rules", self._rejection(LEGACY))
        self.assertIn("not in the last metagraph sync", self._rejection("unregistered_hotkey"))
        self.assertIn("validator", self._rejection(VALIDATOR))
        registered, message = self.entity_client.register_entity(entity_hotkey=ENTITY)
        self.assertTrue(registered, message)
        self.assertIn("entity", self._rejection(ENTITY))
        self.assertIn("leverage tier", self._rejection(tier=7))
        self.contract_client.set_test_collateral_balance(NEW, int(0.5 * RAO))
        self.assertIn("needs", self._rejection())
        self.contract_client.set_test_collateral_balance(NEW, int(5.5 * RAO))
        self.metagraph_client.update_metagraph(tao_to_usd_rate=0.0)
        self.assertIn("price", self._rejection())
        self.assertIsNone(self.account_client.get_standard_account(NEW))
        self.assertIsNone(self.challenge_period_client.get_miner_bucket(NEW))

    def test_the_account_trades_all_markets_whatever_was_selected(self):
        # No selection, the Hyperliquid class or a single class picked before: the opening moves it onto all markets
        for selected in (None, MinerAssetClass.HL_ALL, MinerAssetClass.CRYPTO):
            with self.subTest(selected=selected):
                self.orchestrator.clear_all_test_data()
                self.metagraph_client.set_hotkeys(HOTKEYS, block_at_registration=BLOCKS, stake_weight=STAKE_WEIGHTS,
                                                  standard_miner_cutoff_block=CUTOFF)
                self.contract_client.set_test_collateral_balance(NEW, int(5.5 * RAO))
                if selected is not None:
                    self.asset_selection_client.process_asset_selection_request(selected.value, NEW)
                opened, message, record_dict = self._open()
                self.assertTrue(opened, message)
                self.assertEqual(record_dict["asset_class"], MinerAssetClass.ALL_MARKETS.value)
                self.assertEqual(self.asset_selection_client.get_asset_selection(NEW), MinerAssetClass.ALL_MARKETS)
                self.assertEqual(self.account_client.get_account(NEW).asset_class, MinerAssetClass.ALL_MARKETS)
        # A rejected opening leaves the selection alone
        self.asset_selection_client.process_asset_selection_request(MinerAssetClass.CRYPTO.value, LEGACY)
        self.assertIn("existing rules", self._rejection(LEGACY))
        self.assertEqual(self.asset_selection_client.get_asset_selection(LEGACY), MinerAssetClass.CRYPTO)

    def test_a_closed_eliminated_or_already_trading_hotkey_cannot_open(self):
        self.account_client.set_standard_account(NEW, record(closed_at_ms=NOW_MS))
        self.assertIn("closed", self._rejection())
        self.account_client.sync_miner_account_sizes_data({})
        self.account_client.update_asset_selection(NEW, MinerAssetClass.CRYPTO)
        self.challenge_period_client.set_miner_bucket(NEW, MinerBucket.CHALLENGE, NOW_MS)
        self.assertIn("existing rules", self._rejection())
        self.orchestrator.clear_all_test_data()
        self.metagraph_client.set_hotkeys(HOTKEYS, block_at_registration=BLOCKS, stake_weight=STAKE_WEIGHTS,
                                          standard_miner_cutoff_block=CUTOFF)
        self.account_client.update_asset_selection(NEW, MinerAssetClass.CRYPTO)
        self.elimination_client.append_elimination_row(NEW, EliminationReason.INACTIVE)
        self.assertIn("eliminated", self._rejection())

    def test_an_opened_miner_cannot_register_as_an_entity(self):
        opened, message, _ = self._open()
        self.assertTrue(opened, message)
        registered, message = self.entity_client.register_entity(entity_hotkey=NEW)
        self.assertFalse(registered)
        self.assertIn("already used as a miner", message)

    def test_an_eliminated_hotkey_cannot_reopen_or_complete_its_account(self):
        opened, message, _ = self._open()
        self.assertTrue(opened, message)
        self.elimination_client.append_elimination_row(NEW, EliminationReason.INACTIVE)
        self.assertIn("eliminated", self._rejection())

    def test_an_opened_account_is_kept_when_the_hotkey_later_counts_as_a_validator(self):
        opened, message, record_dict = self._open()
        self.assertTrue(opened, message)
        self.metagraph_client.set_hotkeys(HOTKEYS, block_at_registration=BLOCKS, standard_miner_cutoff_block=CUTOFF,
                                          stake_weight=[ValiConfig.STAKE_MIN, 0.0, ValiConfig.STAKE_MIN, 0.0])
        opened, message, again = self._open(tier=3)
        self.assertTrue(opened, message)
        self.assertIn("already opened", message)
        self.assertEqual(again, record_dict)
        self.assertAlmostEqual(self.account_client.get_miner_account_size(NEW), 50_000.0)


class TestAssetSelectionEndpoint(TestBase):
    """POST /asset-selection: a hotkey on the standard account track selects nothing, before or after its opening."""

    def setUp(self):
        super().setUp()
        from bittensor_wallet import Keypair
        from flask import Flask
        from vanta_api.validator_rest_server import ValidatorRestServer
        self.coldkey, self.hotkey = Keypair.create_from_uri("//Alice"), Keypair.create_from_uri("//Bob")
        server = object.__new__(ValidatorRestServer)
        server._asset_selection_client = MagicMock()
        server._asset_selection_client.process_asset_selection_request.return_value = {"successfully_processed": True}
        server._miner_account_client = MagicMock()
        server._miner_account_client.get_standard_account.return_value = None
        server._miner_account_client.get_account.return_value = None
        server._miner_account_client.is_registered_after_cutoff.return_value = False
        server._verify_coldkey_owns_hotkey = MagicMock(return_value=True)
        server.check_vanta_cli_version = MagicMock(return_value=None)
        from vanta_api.nonce_manager import NonceManager
        server.nonce_manager = NonceManager()
        app = Flask(__name__)
        app.config["TESTING"] = True
        app.route("/asset-selection", methods=["POST"])(server.asset_selection)
        self.server, self.client = server, app.test_client()

    def _select(self, asset_class="commodities"):
        import json
        import time
        import uuid
        fields = {"asset_selection": asset_class, "miner_coldkey": self.coldkey.ss58_address,
                  "miner_hotkey": self.hotkey.ss58_address, "nonce": uuid.uuid4().hex,
                  "timestamp": int(time.time() * 1000)}
        signature = self.coldkey.sign(json.dumps({**fields, "action": "asset_selection"},
                                                 sort_keys=True).encode("utf-8")).hex()
        response = self.client.post("/asset-selection", json={**fields, "signature": signature,
                                                               "version": ValiConfig.VANTA_CLI_MINIMUM_VERSION})
        self.assertEqual(response.status_code, 200)
        return response.get_json()

    def test_only_a_hotkey_on_the_existing_rules_selects(self):
        self.assertTrue(self._select()["successfully_processed"])
        self.server._asset_selection_client.process_asset_selection_request.assert_called_once()
        accounts = self.server._miner_account_client
        for after_cutoff, standard_account, refusal in ((True, None, "standard account track"),
                                                         (None, None, "not known yet"),
                                                         (False, record(), "all markets")):
            with self.subTest(after_cutoff=after_cutoff, opened=standard_account is not None):
                accounts.is_registered_after_cutoff.return_value = after_cutoff
                accounts.get_standard_account.return_value = standard_account
                answer = self._select()
                self.assertFalse(answer["successfully_processed"])
                self.assertIn(refusal, answer["error_message"])
        self.server._asset_selection_client.process_asset_selection_request.assert_called_once()
        # A post-cutoff hotkey already on the existing rules selects as any other miner there
        accounts.is_registered_after_cutoff.return_value = True
        accounts.get_standard_account.return_value = None
        accounts.get_account.return_value = MinerAccount(miner_hotkey="h", miner_bucket=MinerBucket.CHALLENGE)
        self.assertTrue(self._select()["successfully_processed"])


class TestOrdersBeforeAndAfterTheOpening(TestBase):
    """The order gate and the size floor, on an in-process account server whose cutoff can be set."""

    def setUp(self):
        super().setUp()
        with mock.patch.object(ServerRegistry, "register"):
            self.server = MinerAccountServer(running_unit_tests=True, start_server=False, connection_mode=RPCConnectionMode.LOCAL)
        self.client = MinerAccountClient(connection_mode=RPCConnectionMode.LOCAL, running_unit_tests=True)
        self.client.set_direct_server(self.server)
        self.manager = self.server._manager
        self.manager.sync_miner_account_sizes_data({})
        self.addCleanup(self.manager.sync_miner_account_sizes_data, {})
        self.addCleanup(self.manager.set_registered_after_cutoff, None, {})
        self.processor = OrderProcessor(limit_order_client=Mock(), market_order_client=Mock(), miner_account_client=self.client)
        cutoff = mock.patch.object(ValiConfig, "STANDARD_MINER_CUTOFF_BLOCK_TESTNET", CUTOFF)
        cutoff.start()
        self.addCleanup(cutoff.stop)
        self.manager.set_registered_after_cutoff(CUTOFF, {NEW: True, LEGACY: False})

    def _validate(self, hotkey, execution_type=ExecutionType.MARKET, order_type=OrderType.LONG):
        trade_pair = None if execution_type in (ExecutionType.FLAT_ALL, ExecutionType.LIMIT_CANCEL) else TradePair.BTCUSDC
        return self.processor.validate(hotkey, execution_type, trade_pair, order_type)

    def test_orders_wait_for_the_opening(self):
        ok, message, _ = self._validate(NEW)
        self.assertFalse(ok)
        self.assertIn("open an account", message)
        ok, message, _ = self._validate("unregistered_hotkey")
        self.assertFalse(ok)
        self.assertIn("not known yet", message)
        for hotkey in (LEGACY, f"{ENTITY}_1"):
            ok, message, _ = self._validate(hotkey)
            self.assertFalse(ok)
            self.assertIn("not yet initialized", message)  # the existing path: no account yet, not the gate

        self.manager.update_asset_selection(NEW, MinerAssetClass.CRYPTO)
        self.manager.set_standard_account(NEW, record())
        ok, message, _ = self._validate(NEW)
        self.assertTrue(ok, message)

        self.manager.set_standard_account(NEW, record(closed_at_ms=NOW_MS))
        ok, message, _ = self._validate(NEW)
        self.assertFalse(ok)
        self.assertIn("closed", message)
        # A closed account can still close what it holds
        for execution_type, order_type in ((ExecutionType.FLAT_ALL, None), (ExecutionType.MARKET, OrderType.FLAT),
                                           (ExecutionType.LIMIT_CANCEL, None)):
            ok, message, _ = self._validate(NEW, execution_type, order_type)
            self.assertNotIn("closed", message)

    def test_a_hotkey_already_on_the_existing_rules_keeps_trading(self):
        # A state from before its validator knew the cutoff, or a registration answer lost to a cutoff change
        self.manager.update_asset_selection(NEW, MinerAssetClass.CRYPTO)
        self.assertIsNone(self.manager.get_miner_account_size(NEW))
        self.manager.accounts[NEW].miner_bucket = MinerBucket.CHALLENGE
        ok, message, _ = self._validate(NEW)
        self.assertNotIn("open an account", message)
        self.assertEqual(self.manager.get_miner_account_size(NEW), ValiConfig.MIN_CAPITAL)
        self.manager.set_registered_after_cutoff(CUTOFF, {})
        ok, message, _ = self._validate(NEW)
        self.assertNotIn("not known yet", message)

    def test_a_closed_fixed_size_account_only_closes_what_it_holds(self):
        self.manager.update_asset_selection(LEGACY, MinerAssetClass.CRYPTO)
        self.manager.accounts[LEGACY].size_lock = AccountSizeLock(NOW_MS, 150_000.0, 300.0)
        ok, message, _ = self._validate(LEGACY)
        self.assertTrue(ok, message)
        self.manager.accounts[LEGACY].size_lock = AccountSizeLock(NOW_MS, 150_000.0, 300.0, closed_at_ms=NOW_MS)
        ok, message, _ = self._validate(LEGACY)
        self.assertFalse(ok)
        self.assertIn("closed", message)
        for execution_type, order_type in ((ExecutionType.FLAT_ALL, None), (ExecutionType.MARKET, OrderType.FLAT),
                                           (ExecutionType.LIMIT_CANCEL, None)):
            ok, message, _ = self._validate(LEGACY, execution_type, order_type)
            self.assertNotIn("closed", message)

    def test_closing_orders_pass_while_the_answer_is_pending_or_the_account_unopened(self):
        self.manager.update_asset_selection(LEGACY, MinerAssetClass.CRYPTO)
        for hotkey in (NEW, "unregistered_hotkey", LEGACY):
            with self.subTest(hotkey=hotkey):
                ok, message, _ = self._validate(hotkey, ExecutionType.FLAT_ALL, None)
                self.assertNotIn("open an account", message)
                self.assertNotIn("not known yet", message)
                ok, message, _ = self._validate(hotkey, ExecutionType.MARKET, OrderType.FLAT)
                self.assertNotIn("open an account", message)
                self.assertNotIn("not known yet", message)
        ok, message, _ = self._validate(LEGACY)
        self.assertTrue(ok, message)

    def test_no_account_and_no_floor_before_the_opening(self):
        self.manager.get_or_create(NEW)  # as a collateral deposit does
        self.assertIsNone(self.manager.get_miner_account_size(NEW, use_account_floor=True))
        self.assertNotIn(NEW, self.manager.get_all_miner_account_sizes())
        self.assertEqual(self.manager.get_miner_account_size(LEGACY, use_account_floor=True), ValiConfig.MIN_CAPITAL)
        self.manager.set_standard_account(NEW, record())
        self.assertEqual(self.manager.get_miner_account_size(NEW), 50_000.0)
        self.assertEqual(self.manager.get_all_miner_account_sizes()[NEW], 50_000.0)

    def test_opening_on_the_account_is_one_step_and_idempotent(self):
        stored = self.manager.open_standard_account(NEW, record())
        account = self.manager.get_account(NEW)
        self.assertEqual((stored, account.standard_account, account.leverage_tier, account.miner_bucket),
                         (record(), record(), TIER, MinerBucket.SUBACCOUNT_CHALLENGE))
        again = self.manager.open_standard_account(NEW, record(opening_leverage_tier=3, account_size=70_000.0))
        self.assertEqual(again, record())
        self.assertEqual(self.manager.get_account(NEW).leverage_tier, TIER)
        self.manager.set_leverage_tier(NEW, None)
        self.manager.open_standard_account(NEW, record())
        self.assertEqual(self.manager.get_account(NEW).leverage_tier, TIER)
        with self.assertRaises(ValueError):
            self.manager.open_standard_account(f"{ENTITY}_1", record())
        self.assertIsNone(self.manager.get_account(f"{ENTITY}_1"))


class TestFirstSight(TestBase):
    """A real hotkey with positions but no challenge period state."""

    def setUp(self):
        super().setUp()
        stack = contextlib.ExitStack()
        for path in CLIENT_PATHS:
            stack.enter_context(patch(path))
        self.addCleanup(stack.close)
        self.manager = ChallengePeriodManager(is_backtesting=True)
        self.accounts = self.manager._miner_account_client
        self.accounts.get_standard_account.return_value = None

    def _first_sight(self, hotkey, after_cutoff, opened_record=None, leverage_tier=TIER):
        self.accounts.is_registered_after_cutoff.return_value = after_cutoff
        self.accounts.get_standard_account.return_value = opened_record
        self.accounts.get_account.return_value = MinerAccount(miner_hotkey=hotkey, leverage_tier=leverage_tier)
        return self.manager._sync_positions([hotkey], [], {hotkey: NOW_MS + 1}, NOW_MS)

    def test_a_legacy_hotkey_starts_in_challenge(self):
        self.assertTrue(self._first_sight(LEGACY, False))
        state = self.manager.miner_states[LEGACY]
        self.assertEqual((state.current_bucket, state.current_bucket_start_ms), (MinerBucket.CHALLENGE, NOW_MS + 1))

    def test_an_opened_hotkey_starts_in_the_standard_challenge_from_its_record(self):
        self.assertTrue(self._first_sight(NEW, None, record(), leverage_tier=None))  # the record decides, not the registration
        state = self.manager.miner_states[NEW]
        self.assertEqual((state.current_bucket, state.current_bucket_start_ms), (MinerBucket.SUBACCOUNT_CHALLENGE, NOW_MS))
        self.assertEqual(state.drawdown_criteria, DrawdownCriteria.STATIC)
        self.assertEqual((state.intraday_drawdown_threshold_override, state.static_drawdown_threshold_override),
                         ValiConfig.STANDARD_MINER_DRAWDOWN_TIERS["standard"])
        self.assertEqual((state.grow_intraday_drawdown_threshold_override, state.eod_hwm_threshold_override),
                         (ValiConfig.STANDARD_MINER_INTRADAY_DRAWDOWN_THRESHOLD, ValiConfig.STANDARD_MINER_EOD_HWM_THRESHOLD))
        self.accounts.set_leverage_tier.assert_called_once_with(NEW, TIER)

    def test_an_opened_hotkey_gets_its_drawdown_tiers_limits(self):
        self.assertTrue(self._first_sight(NEW, None, record(drawdown_tier="medium")))
        state = self.manager.miner_states[NEW]
        self.assertEqual((state.intraday_drawdown_threshold, state.static_drawdown_threshold), (0.04, 0.07))
        state.add_bucket_entry(MinerBucket.PRO_CHALLENGE_FROM_STANDARD, NOW_MS + 2)
        self.assertEqual((state.intraday_drawdown_threshold, state.eod_drawdown_threshold), (0.03, 0.05))

    def test_nothing_before_the_opening_or_while_the_registration_is_unknown(self):
        self.assertFalse(self._first_sight(NEW, True, None))
        self.assertFalse(self._first_sight(NEW, True, record(closed_at_ms=NOW_MS)))
        self.assertFalse(self._first_sight(NEW, None))
        self.assertNotIn(NEW, self.manager.miner_states)


class TestOpeningTransport(TestBase):
    """The mothership's broadcast of an opening and a peer's application of it, on in-process contract managers
    whose clients reach the test servers, and the synapse handler through the test contract server."""

    @classmethod
    def setUpClass(cls):
        cls.orchestrator = ServerOrchestrator.get_instance()
        secrets = ValiUtils.get_secrets(running_unit_tests=True)
        cls.orchestrator.start_all_servers(mode=ServerMode.TESTING, secrets=secrets)
        cls.contract_client = cls.orchestrator.get_client('contract')
        cls.account_client = cls.orchestrator.get_client('miner_account')
        cls.metagraph_client = cls.orchestrator.get_client('metagraph')
        cls.challenge_period_client = cls.orchestrator.get_client('challenge_period')
        cls.elimination_client = cls.orchestrator.get_client('elimination')

    def setUp(self):
        super().setUp()
        self.orchestrator.clear_all_test_data()
        self.metagraph_client.set_hotkeys(HOTKEYS, block_at_registration=BLOCKS, stake_weight=STAKE_WEIGHTS,
                                          standard_miner_cutoff_block=CUTOFF)
        self.account_client.update_asset_selection(NEW, MinerAssetClass.CRYPTO)
        mothership_hotkey = patch.object(ValiConfig, "MOTHERSHIP_HOTKEY_TESTNET", MOTHERSHIP)
        mothership_hotkey.start()
        self.addCleanup(mothership_hotkey.stop)
        # The transport is tested on openings without the drawdown tier terms, which only the rules before the start take
        tiers_start = patch.object(ValiConfig, "STANDARD_MINER_TIERS_START_MS_TESTNET", None)
        tiers_start.start()
        self.addCleanup(tiers_start.stop)
        # and burn nothing (test_standard_miner_burned_collateral covers the burn)
        burn_start = patch.object(ValiConfig, "STANDARD_MINER_BURN_START_MS_TESTNET", None)
        burn_start.start()
        self.addCleanup(burn_start.stop)
        self.mothership = self._manager(MOTHERSHIP, is_mothership=True)
        self.mothership.set_test_collateral_balance(NEW, int(5.5 * RAO))
        self.mothership._broadcast_to_validators = Mock()
        self.peer = self._manager(PEER, is_mothership=False)

    def tearDown(self):
        self.orchestrator.clear_all_test_data()
        super().tearDown()

    @staticmethod
    def _manager(hotkey, is_mothership):
        config = SimpleNamespace(netuid=116, wallet=SimpleNamespace(hotkey=hotkey),
                                 subtensor=SimpleNamespace(network="test"))
        manager = ValidatorContractManager(config=config, running_unit_tests=True)
        manager.is_mothership = is_mothership
        return manager

    def _broadcast(self) -> dict:
        """What the mothership broadcast: the payload of the synapse its one broadcast builds."""
        self.mothership._broadcast_to_validators.assert_called_once()
        kwargs = self.mothership._broadcast_to_validators.call_args.kwargs
        self.assertEqual(kwargs["broadcast_name"], "StandardMinerOpening")
        synapse = kwargs["synapse_factory"]()
        self.assertIsInstance(synapse, template.protocol.StandardMinerOpening)
        return pickle.loads(pickle.dumps(synapse)).opening

    def _receive(self, opening, sender=MOTHERSHIP) -> bool:
        return self.peer.receive_standard_miner_opening_update(opening, sender_hotkey=sender)

    def test_a_fresh_opening_is_broadcast_once_with_its_record(self):
        opened, message, record_dict = self.mothership.open_standard_miner_account(NEW, TIER)
        self.assertTrue(opened, message)
        self.assertEqual(self._broadcast(), {"hotkey": NEW, "record": record_dict})
        self.assertEqual(StandardMinerAccount.from_dict(record_dict), self.account_client.get_standard_account(NEW))
        # A repeated request is answered from the record, not broadcast again
        opened, message, again = self.mothership.open_standard_miner_account(NEW, 3)
        self.assertTrue(opened)
        self.assertIn("already opened", message)
        self.assertEqual(again, record_dict)
        self.mothership._broadcast_to_validators.assert_called_once()
        # Nor is an eliminated hotkey's
        self.elimination_client.append_elimination_row(NEW, EliminationReason.INACTIVE)
        opened, message, _ = self.mothership.open_standard_miner_account(NEW, TIER)
        self.assertFalse(opened)
        self.assertIn("eliminated", message)
        self.mothership._broadcast_to_validators.assert_called_once()

    def test_a_failure_after_the_record_is_written_still_broadcasts_it(self):
        self.mothership._challenge_period_client = Mock()
        self.mothership._challenge_period_client.has_miner.return_value = False
        self.mothership._challenge_period_client.set_miner_bucket.side_effect = RuntimeError("challenge period server unavailable")
        with self.assertRaises(RuntimeError):
            self.mothership.open_standard_miner_account(NEW, TIER)
        self.assertEqual(self._broadcast()["hotkey"], NEW)
        self.assertIsNotNone(self.account_client.get_standard_account(NEW))
        self.assertIsNone(self.challenge_period_client.get_miner_bucket(NEW))

    def test_an_opening_interrupted_before_its_state_is_completed_and_broadcast_on_retry(self):
        self.account_client.set_standard_account(NEW, record())
        opened, message, record_dict = self.mothership.open_standard_miner_account(NEW, TIER)
        self.assertTrue(opened, message)
        self.assertIn("Opened", message)
        self.assertEqual(self._broadcast(), {"hotkey": NEW, "record": record().to_dict()})
        self.assertEqual(self.challenge_period_client.get_miner_bucket(NEW), MinerBucket.SUBACCOUNT_CHALLENGE)
        opened, message, _ = self.mothership.open_standard_miner_account(NEW, TIER)
        self.assertIn("already opened", message)
        self.mothership._broadcast_to_validators.assert_called_once()

    def test_only_the_mothership_opens_accounts(self):
        # The guard is skipped under unit tests, where no server is the mothership
        self.peer.running_unit_tests = False
        try:
            opened, message, record_dict = self.peer.open_standard_miner_account(NEW, TIER)
        finally:
            self.peer.running_unit_tests = True
        self.assertFalse(opened)
        self.assertIn("mothership", message)
        self.assertIsNone(record_dict)
        self.assertIsNone(self.account_client.get_standard_account(NEW))
        self.assertIsNone(self.challenge_period_client.get_miner_bucket(NEW))

    def test_a_peer_applies_the_broadcast_record_as_it_is(self):
        # The peer has no collateral balance for the hotkey and does not need one: nothing is recomputed
        self.assertTrue(self._receive({"hotkey": NEW, "record": record().to_dict()}))
        self.assertEqual(self.account_client.get_standard_account(NEW), record())
        account = self.account_client.get_account(NEW)
        self.assertEqual((account.leverage_tier, account.miner_bucket), (TIER, MinerBucket.SUBACCOUNT_CHALLENGE))
        self.assertEqual(account.asset_class, MinerAssetClass.ALL_MARKETS)
        self.assertAlmostEqual(self.account_client.get_miner_account_size(NEW), 50_000.0)
        self.assertEqual(self.challenge_period_client.get_miner_bucket(NEW), MinerBucket.SUBACCOUNT_CHALLENGE)
        self.assertEqual(self.challenge_period_client.get_miner_start_time(NEW), NOW_MS)
        state = self.challenge_period_client.to_checkpoint_dict()[NEW]
        self.assertEqual(state["drawdown_criteria"], DrawdownCriteria.STATIC.value)
        self.assertEqual((state["intraday_drawdown_threshold_override"], state["static_drawdown_threshold_override"]),
                         ValiConfig.STANDARD_MINER_DRAWDOWN_TIERS["standard"])
        self.assertEqual((state["grow_intraday_drawdown_threshold_override"], state["eod_hwm_threshold_override"]),
                         (ValiConfig.STANDARD_MINER_INTRADAY_DRAWDOWN_THRESHOLD, ValiConfig.STANDARD_MINER_EOD_HWM_THRESHOLD))
        # A repeat, even with other values, changes nothing
        self.assertTrue(self._receive({"hotkey": NEW, "record": record(opening_leverage_tier=3, opened_at_ms=NOW_MS + 1).to_dict()}))
        self.assertEqual(self.account_client.get_standard_account(NEW), record())
        self.assertEqual(self.account_client.get_account(NEW).leverage_tier, TIER)
        self.assertEqual(self.challenge_period_client.get_miner_start_time(NEW), NOW_MS)

    def test_a_peer_gives_a_medium_account_its_tiers_limits(self):
        self.assertTrue(self._receive({"hotkey": NEW, "record": record(drawdown_tier="medium").to_dict()}))
        self.assertEqual(self.account_client.get_standard_account(NEW).drawdown_tier, "medium")
        state = self.challenge_period_client.to_checkpoint_dict()[NEW]
        self.assertEqual((state["intraday_drawdown_threshold_override"], state["static_drawdown_threshold_override"],
                          state["grow_intraday_drawdown_threshold_override"], state["eod_hwm_threshold_override"]),
                         (0.04, 0.07, 0.03, 0.05))

    def test_a_peer_keeps_a_record_further_along(self):
        self.account_client.set_standard_account(NEW, record(pro_account_size=250_000.0))
        self.assertTrue(self._receive({"hotkey": NEW, "record": record().to_dict()}))
        self.assertEqual(self.account_client.get_standard_account(NEW), record(pro_account_size=250_000.0))

    def test_a_closed_account_gets_no_challenge_period_state_on_a_peer(self):
        self.account_client.set_standard_account(NEW, record(closed_at_ms=NOW_MS))
        self.assertTrue(self._receive({"hotkey": NEW, "record": record().to_dict()}))
        self.assertEqual(self.account_client.get_standard_account(NEW), record(closed_at_ms=NOW_MS))
        self.assertIsNone(self.challenge_period_client.get_miner_bucket(NEW))

    def test_the_axon_handler_keeps_the_ordinary_call_timeout(self):
        client = ContractClient(running_unit_tests=True)
        client._invoke_rpc = Mock(return_value="answered")
        synapse = template.protocol.StandardMinerOpening(opening={"hotkey": NEW})
        self.assertEqual(client.receive_standard_miner_opening(synapse), "answered")
        client._invoke_rpc.assert_called_once_with("receive_standard_miner_opening_rpc", args=(synapse,),
                                                   timeout_s=RPCClientBase.RPC_CALL_TIMEOUT_S)
        self.assertGreater(ContractClient.RPC_CALL_TIMEOUT_S, RPCClientBase.RPC_CALL_TIMEOUT_S)

    def test_an_opening_request_reaches_the_manager_with_every_field_in_order(self):
        # hotkey, leverage tier, drawdown tier, confirmed %, account size, signing coldkey, burn consent, netuid,
        # referral, EVM burn transactions, substrate burn extrinsics, the blocks the burns landed in
        fields = (NEW, 3, "medium", 0.014, 50_000, "coldkey", True, 116, "referral", ["0xevm"], ["0xext"],
                  {"0xext": "0xblock"})
        client = ContractClient(running_unit_tests=True)
        client._invoke_rpc = Mock(return_value=(False, "refused", None))
        client.open_standard_miner_account(*fields)
        client._invoke_rpc.assert_called_once_with("open_standard_miner_account_rpc", args=fields, retry=False,
                                                   timeout_s=ValiConfig.STANDARD_MINER_OPENING_RPC_TIMEOUT_S)
        server = object.__new__(ContractServer)
        server._manager = Mock()
        server.open_standard_miner_account_rpc(*fields)
        server._manager.open_standard_miner_account.assert_called_once_with(*fields)

    def test_what_a_peer_refuses(self):
        for opening, sender in (
            ({"hotkey": NEW, "record": record().to_dict()}, PEER),  # not the mothership
            ({"hotkey": NEW, "record": record().to_dict()}, None),
            ({"record": record().to_dict()}, MOTHERSHIP),
            ({"hotkey": NEW, "record": "not a record"}, MOTHERSHIP),
            ({"hotkey": NEW, "record": {"opened_at_ms": NOW_MS}}, MOTHERSHIP),  # fields missing
            ({"hotkey": NEW, "record": {**record().to_dict(), "account_size": -1.0}}, MOTHERSHIP),
            ({"hotkey": NEW, "record": {**record().to_dict(), "drawdown_tier": "extreme"}}, MOTHERSHIP),  # unknown tier
            ({"hotkey": f"{ENTITY}_1", "record": record().to_dict()}, MOTHERSHIP),  # a subaccount
        ):
            with self.subTest(opening=opening, sender=sender):
                self.assertFalse(self._receive(opening, sender))
        self.assertIsNone(self.account_client.get_standard_account(NEW))
        self.assertIsNone(self.account_client.get_account(f"{ENTITY}_1"))
        self.assertIsNone(self.challenge_period_client.get_miner_bucket(NEW))
        # The mothership ignores its own broadcast
        self.assertFalse(self.mothership.receive_standard_miner_opening_update(
            {"hotkey": NEW, "record": record().to_dict()}, sender_hotkey=MOTHERSHIP))
        self.assertIsNone(self.account_client.get_standard_account(NEW))

    def test_the_synapse_handler_applies_the_opening_and_reports_the_outcome(self):
        synapse = template.protocol.StandardMinerOpening(opening={"hotkey": NEW, "record": record().to_dict()})
        synapse.dendrite.hotkey = PEER
        answered = self.contract_client.receive_standard_miner_opening(synapse)
        self.assertFalse(answered.successfully_processed)
        self.assertTrue(answered.error_message)
        self.assertIsNone(self.account_client.get_standard_account(NEW))
        # The test contract server verifies the sender in its own process, against the configured testnet mothership
        synapse.dendrite.hotkey = REAL_TESTNET_MOTHERSHIP
        answered = self.contract_client.receive_standard_miner_opening(synapse)
        self.assertTrue(answered.successfully_processed, answered.error_message)
        self.assertEqual(answered.error_message, "")
        self.assertEqual(self.account_client.get_standard_account(NEW), record())
        self.assertEqual(self.challenge_period_client.get_miner_bucket(NEW), MinerBucket.SUBACCOUNT_CHALLENGE)


TIER_MINERS = {tier: f"{tier}_tier_miner" for tier in ValiConfig.STANDARD_MINER_DRAWDOWN_TIERS}
SECOND = "second_miner_registered_after_cutoff"
TIERED_PCT = ValiConfig.STANDARD_MINER_COLLATERAL_PCT_BY_DRAWDOWN_TIER
TAKEN = 0.97  # the share of the quoted deposit an opening needs and locks
BOOST_II = ValiConfig.STANDARD_MINER_LEVERAGE_TIER
PROMO_END_MS = 4_102_444_800_000  # 2100-01-01 00:00:00 UTC: the launch promotion runs through every test that keeps it


class TestTieredOpening(TestBase):
    """Openings on the mothership once the drawdown tiers have started: Boost II only, the fixed sizes at each tier's
    price, the three fields a request must carry, the price check, the slot cap and the launch promotion, which runs
    unless a test moves it. The contract manager runs in this process, so the switch, the cap and the promotion can be
    patched; its clients reach the test servers."""

    @classmethod
    def setUpClass(cls):
        cls.orchestrator = ServerOrchestrator.get_instance()
        secrets = ValiUtils.get_secrets(running_unit_tests=True)
        cls.orchestrator.start_all_servers(mode=ServerMode.TESTING, secrets=secrets)
        cls.account_client = cls.orchestrator.get_client('miner_account')
        cls.metagraph_client = cls.orchestrator.get_client('metagraph')
        cls.challenge_period_client = cls.orchestrator.get_client('challenge_period')
        cls.elimination_client = cls.orchestrator.get_client('elimination')
        cls.asset_selection_client = cls.orchestrator.get_client('asset_selection')

    def setUp(self):
        super().setUp()
        self.orchestrator.clear_all_test_data()
        miners = [SECOND, *TIER_MINERS.values()]
        self.metagraph_client.set_hotkeys(HOTKEYS + miners, block_at_registration=BLOCKS + [CUTOFF + 1] * len(miners),
                                          stake_weight=STAKE_WEIGHTS + [0.0] * len(miners),
                                          standard_miner_cutoff_block=CUTOFF)
        # The tiers' rules, without the opening burn (test_standard_miner_burned_collateral covers it)
        for name, value in (("STANDARD_MINER_TIERS_START_MS_TESTNET", 1), ("STANDARD_MINER_BURN_START_MS_TESTNET", None),
                            ("MOTHERSHIP_HOTKEY_TESTNET", MOTHERSHIP),
                            ("STANDARD_MINER_PROMO_START_MS_TESTNET", 1),
                            ("STANDARD_MINER_PROMO_END_MS_TESTNET", PROMO_END_MS)):
            patcher = patch.object(ValiConfig, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        config = SimpleNamespace(netuid=116, wallet=SimpleNamespace(hotkey=MOTHERSHIP),
                                 subtensor=SimpleNamespace(network="test"))
        self.mothership = ValidatorContractManager(config=config, running_unit_tests=True)
        self.mothership.is_mothership = True
        self.mothership._broadcast_to_validators = Mock()
        for hotkey in (NEW, *miners):
            self.mothership.set_test_collateral_balance(hotkey, int(10 * RAO))  # $1,000 at $100 per theta

    def tearDown(self):
        self.orchestrator.clear_all_test_data()
        super().tearDown()

    def _open(self, hotkey=NEW, drawdown_tier="standard", confirmed_pct=TIERED_PCT["standard"], leverage_tier=BOOST_II,
              account_size=50_000, coldkey=None):
        return self.mothership.open_standard_miner_account(hotkey, leverage_tier, drawdown_tier, confirmed_pct,
                                                           account_size, coldkey)

    def test_each_tier_opens_at_its_own_percentage_with_its_limits(self):
        for tier, hotkey in TIER_MINERS.items():
            with self.subTest(tier=tier):
                opened, message, record_dict = self._open(hotkey, tier, TIERED_PCT[tier])
                self.assertTrue(opened, message)
                self.assertIn(f"drawdown tier {tier}", message)
                opened_record = StandardMinerAccount.from_dict(record_dict)
                self.assertEqual(opened_record.drawdown_tier, tier)
                self.assertEqual(opened_record.miner_share, ValiConfig.STANDARD_MINER_MINER_SHARE)
                self.assertEqual(opened_record.account_size, 50_000)
                # The size's deposit less 3% is locked; the rest of the $1,000 is free
                self.assertAlmostEqual(opened_record.locked_theta, 50_000 * TIERED_PCT[tier] * TAKEN / PRICE)
                stats = self.challenge_period_client.get_drawdown_stats(hotkey)
                self.assertEqual((stats["intraday_drawdown_threshold"], stats["static_drawdown_threshold"]),
                                 ValiConfig.STANDARD_MINER_DRAWDOWN_TIERS[tier])
                self.assertEqual(opened_record.opening_leverage_tier, BOOST_II)

    def test_a_new_account_opens_on_boost_ii_only(self):
        refused = "New accounts open on leverage tier 3 (Boost II) only"
        for leverage_tier in (1, 2):
            with self.subTest(leverage_tier=leverage_tier):
                self.assertEqual(self._open(NEW, "medium", TIERED_PCT["medium"], leverage_tier), (False, refused, None))
                quote = self.mothership.quote_standard_miner_opening(NEW, leverage_tier)
                self.assertFalse(quote["can_open"])
                self.assertEqual({terms["reason"] for terms in quote["tiers"].values()}, {refused})
        self.assertIsNone(self.account_client.get_standard_account(NEW))
        self.mothership._broadcast_to_validators.assert_not_called()
        opened, message, record_dict = self._open(NEW, "medium", TIERED_PCT["medium"])
        self.assertTrue(opened, message)
        self.assertEqual(StandardMinerAccount.from_dict(record_dict).opening_leverage_tier, BOOST_II)

    def test_a_size_opens_only_when_the_collateral_covers_its_deposit(self):
        # $1,000 of collateral: a $100K Medium account needs $1,400, a $100K Standard one exactly $1,000
        self.assertEqual(self._open(SECOND, "medium", TIERED_PCT["medium"], account_size=100_000)[:2],
                         (False, "The collateral is worth $1,000.00; a $100,000 account needs $1,400.00 at 1.40% "
                                 "collateral"))
        self.assertIsNone(self.account_client.get_standard_account(SECOND))
        opened, message, record_dict = self._open(NEW, "standard", TIERED_PCT["standard"], account_size=100_000)
        self.assertTrue(opened, message)
        opened_record = StandardMinerAccount.from_dict(record_dict)
        self.assertEqual(opened_record.account_size, 100_000)
        self.assertAlmostEqual(opened_record.locked_theta, 9.7)

    def test_a_theta_price_drop_of_up_to_3_percent_since_the_quote_still_opens(self):
        def quoted_50k_medium():
            sizes = self.mothership.quote_standard_miner_opening(NEW, BOOST_II)["tiers"]["medium"]["sizes"]
            return next(size for size in sizes if size["account_size"] == 50_000)

        self.mothership.set_test_collateral_balance(NEW, int(7 * RAO))  # exactly the $700 quoted at $100 per theta
        size = quoted_50k_medium()
        self.assertEqual((size["deposit_usd"], size["burn_theta"], size["locked_theta"], size["can_open"]),
                         (700.0, 7.0, 7.0, True))
        # Down 3.1%: refused by the quote and the opening, which both ask for the full deposit
        self.mothership._theta_price = Mock(return_value=96.9)
        short = "The collateral is worth $678.30; a $50,000 account needs $700.00 at 1.40% collateral"
        size = quoted_50k_medium()
        self.assertEqual((size["deposit_usd"], size["can_open"], size["reason"]), (700.0, False, short))
        self.assertEqual(self._open(NEW, "medium", TIERED_PCT["medium"]), (False, short, None))
        # Down 3%: the quote still asks for the full deposit, says the size opens, and it does
        self.mothership._theta_price.return_value = 97.0
        size = quoted_50k_medium()
        self.assertEqual((size["deposit_usd"], size["locked_theta"], size["can_open"]), (700.0, 7.0, True))
        self.assertAlmostEqual(size["burn_theta"], 700 / 97)
        opened, message, record_dict = self._open(NEW, "medium", TIERED_PCT["medium"])
        self.assertTrue(opened, message)
        self.assertAlmostEqual(StandardMinerAccount.from_dict(record_dict).locked_theta, 7.0)

    def test_the_size_is_one_of_the_fixed_sizes(self):
        for account_size in (5_000, 30_000, 200_000, 50_000.0, True):
            with self.subTest(account_size=account_size):
                self.assertEqual(self._open(account_size=account_size),
                                 (False, "The account size must be one of [25000, 50000, 100000]", None))
        self.assertIsNone(self.account_client.get_standard_account(NEW))

    def test_a_request_needs_all_three_fields(self):
        complete = dict(drawdown_tier="standard", account_size=50_000, confirmed_pct=TIERED_PCT["standard"])
        for missing in complete:
            with self.subTest(missing=missing):
                self.assertEqual(self._open(NEW, **{**complete, missing: None}), (False, UPGRADE_MESSAGE, None))
        self.assertEqual(self._open(NEW, "extreme", 0.05)[:2], (False, "The drawdown tier must be one of "
                                                                       "['standard', 'medium', 'high']"))
        self.assertIsNone(self.account_client.get_standard_account(NEW))

    def test_before_the_start_only_the_standard_tier_opens_at_the_leverage_tiers_price(self):
        # The slot cap is set to nothing: it applies only from the start
        with patch.object(ValiConfig, "STANDARD_MINER_TIERS_START_MS_TESTNET", None), \
                patch.object(ValiConfig, "STANDARD_MINER_SLOT_CAP", 0):
            self.assertEqual(self._open(NEW, "medium", TIERED_PCT["medium"])[:2],
                             (False, "Only the standard drawdown tier is open for now"))
            self.assertEqual(self._open(NEW, "standard", PCT, leverage_tier=TIER)[:2],
                             (False, "The account size cannot be chosen yet; it follows the collateral"))
            # A newer vanta-cli confirms the leverage tier's percentage; an older one sends neither field. Any leverage
            # tier opens, not only Boost II, and the size follows the collateral.
            opened, message, newer = self._open(NEW, "standard", PCT, leverage_tier=TIER, account_size=None,
                                                coldkey="coldkey_a")
            self.assertTrue(opened, message)
            opened, message, older = self.mothership.open_standard_miner_account(SECOND, TIER)
            self.assertTrue(opened, message)
        for record_dict in (newer, older):
            opened_record = StandardMinerAccount.from_dict(record_dict)
            self.assertEqual(
                (opened_record.drawdown_tier, opened_record.opening_leverage_tier, opened_record.miner_share,
                 opened_record.promo_discount), ("standard", TIER, 1.0, 0.0))  # no launch discount before the start
            self.assertAlmostEqual(opened_record.account_size, 10 * PRICE / PCT)
        # The signing coldkey is recorded whenever it is known
        self.assertEqual([StandardMinerAccount.from_dict(record_dict).opening_coldkey
                          for record_dict in (newer, older)], ["coldkey_a", None])

    def test_a_price_above_the_confirmed_one_opens_nothing(self):
        self.asset_selection_client.process_asset_selection_request(MinerAssetClass.CRYPTO.value, NEW)
        self.assertEqual(self._open(NEW, "high", 0.015)[:2],
                         (False, "The collateral percentage is now 1.90%, above the 1.50% you confirmed; run the "
                                 "command again to see the new price"))
        self.assertIsNone(self.account_client.get_standard_account(NEW))
        self.assertEqual(self.asset_selection_client.get_asset_selection(NEW), MinerAssetClass.CRYPTO)
        self.mothership._broadcast_to_validators.assert_not_called()
        # At the confirmed price it opens; a repeat request is answered from the record, whatever it confirms
        self.assertTrue(self._open(NEW, "high", TIERED_PCT["high"])[0])
        opened, message, record_dict = self._open(NEW, "standard", 0.001)
        self.assertTrue(opened)
        self.assertIn("already opened", message)
        self.assertEqual(record_dict["drawdown_tier"], "high")

    def test_an_opening_whose_burn_is_pending_holds_its_slot_and_its_discount(self):
        # Its record is written once the burn lands, so the count and the promotion read the burn's intent until then
        self.account_client.set_standard_account("first_open_miner", record())
        pending = record(promo_discount=0.2, opening_coldkey="coldkey_pending")
        self.mothership._burn_intents["pending_burn_miner"] = {"record": pending.to_dict(), "landed": False}
        self.assertEqual(self.mothership._open_standard_account_count(), 2)
        self.assertEqual(self.mothership._promo_usage(), frozenset({"coldkey_pending"}))
        with patch.object(ValiConfig, "STANDARD_MINER_SLOT_CAP", 2):
            self.assertEqual(self._open(NEW),
                             (False, "All 2 standard account slots are taken; try again once an account closes", None))
        # Once the record is written the intent no longer counts on its own
        self.account_client.set_standard_account("pending_burn_miner", pending)
        self.assertEqual(self.mothership._open_standard_account_count(), 2)
        self.assertEqual(self.mothership._promo_usage(), frozenset({"coldkey_pending"}))

    def test_past_the_slot_cap_an_opening_is_refused_until_one_closes(self):
        for hotkey in ("first_open_miner", "second_open_miner"):
            self.account_client.set_standard_account(hotkey, record())
        # Neither a closed account nor an eliminated hotkey holds a slot
        self.account_client.set_standard_account("closed", record(closed_at_ms=NOW_MS))
        self.elimination_client.append_elimination_row("eliminated", EliminationReason.INACTIVE)
        self.account_client.set_standard_account("eliminated", record())
        self.assertEqual(self.mothership._open_standard_account_count(), 2)
        refused = (False, "All 3 standard account slots are taken; try again once an account closes", None)
        with patch.object(ValiConfig, "STANDARD_MINER_SLOT_CAP", 3):
            self.assertTrue(self._open(NEW)[0])  # the last slot
            self.asset_selection_client.process_asset_selection_request(MinerAssetClass.CRYPTO.value, SECOND)
            self.mothership._broadcast_to_validators.reset_mock()
            # Refused whatever tier or size it asks for, and nothing is written or broadcast
            self.assertEqual(self._open(SECOND), refused)
            self.assertEqual(self._open(SECOND, "high", TIERED_PCT["high"], account_size=25_000), refused)
            self.assertIsNone(self.account_client.get_standard_account(SECOND))
            self.assertEqual(self.asset_selection_client.get_asset_selection(SECOND), MinerAssetClass.CRYPTO)
            self.mothership._broadcast_to_validators.assert_not_called()
            # Once an account closes its slot is free again, at the usual price
            self.account_client.set_standard_account("first_open_miner", record(closed_at_ms=NOW_MS))
            opened, message, record_dict = self._open(SECOND)
            self.assertTrue(opened, message)
        self.assertAlmostEqual(StandardMinerAccount.from_dict(record_dict).locked_theta,
                               50_000 * TIERED_PCT["standard"] * TAKEN / PRICE)

    def test_two_openings_for_the_last_slot(self):
        self.account_client.set_standard_account("first_open_miner", record())
        results = {}
        barrier = threading.Barrier(2)

        def open_for(hotkey):
            barrier.wait()
            results[hotkey] = self._open(hotkey)

        with patch.object(ValiConfig, "STANDARD_MINER_SLOT_CAP", 2):
            threads = [threading.Thread(target=open_for, args=(hotkey,)) for hotkey in (NEW, SECOND)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        outcomes = sorted((opened, message) for opened, message, _ in results.values())
        self.assertTrue(outcomes[1][0], outcomes[1][1])
        self.assertEqual(outcomes[0], (False, "All 2 standard account slots are taken; try again once an account "
                                              "closes"))

    # ── The launch promotion ──────────────────────────────────────────────────

    def test_the_launch_discount_goes_once_to_each_coldkey(self):
        promo_pct = TIERED_PCT["medium"] * (1 - ValiConfig.STANDARD_MINER_PROMO_DISCOUNT)
        # A coldkey's first account opens at the discount: $543.20 (3% less than $560) of the $1,000 is locked
        opened, message, first = self._open(NEW, "medium", promo_pct, coldkey="coldkey_a")
        self.assertTrue(opened, message)
        self.assertTrue(message.endswith(", with the 20% launch discount"), message)
        first = StandardMinerAccount.from_dict(first)
        self.assertEqual((first.promo_discount, first.opening_coldkey), (0.2, "coldkey_a"))
        self.assertAlmostEqual(first.locked_theta, 50_000 * promo_pct * TAKEN / PRICE)
        # Its next account pays the full percentage, so the discounted one it confirmed is refused
        self.assertEqual(self._open(SECOND, "medium", promo_pct, coldkey="coldkey_a")[:2],
                         (False, "The collateral percentage is now 1.40%, above the 1.12% you confirmed; run the "
                                 "command again to see the new price"))
        opened, message, second = self._open(SECOND, "medium", TIERED_PCT["medium"], coldkey="coldkey_a")
        self.assertTrue(opened, message)
        self.assertNotIn("launch discount", message)
        second = StandardMinerAccount.from_dict(second)
        self.assertEqual((second.promo_discount, second.opening_coldkey), (0.0, "coldkey_a"))
        self.assertAlmostEqual(second.locked_theta, 50_000 * TIERED_PCT["medium"] * TAKEN / PRICE)
        # An opening with no coldkey has nobody to give the discount to
        opened, message, unsigned = self._open(TIER_MINERS["medium"])
        self.assertEqual(StandardMinerAccount.from_dict(unsigned).promo_discount, 0.0)
        # No count limits it: every other coldkey gets its own
        self.assertEqual(self.mothership._promo_usage(), frozenset({"coldkey_a"}))
        for hotkey, tier, coldkey in ((TIER_MINERS["standard"], "standard", "coldkey_b"),
                                      (TIER_MINERS["high"], "high", "coldkey_c")):
            opened, message, record_dict = self._open(hotkey, tier, TIERED_PCT[tier], coldkey=coldkey)
            self.assertTrue(opened, message)
            self.assertEqual(StandardMinerAccount.from_dict(record_dict).promo_discount, 0.2)
        self.assertEqual(self.mothership._promo_usage(), frozenset({"coldkey_a", "coldkey_b", "coldkey_c"}))

    def test_a_discount_stays_used_whatever_happens_to_its_account_and_a_refused_opening_uses_none(self):
        # Two coldkeys had the discount: one account has since closed, the other hotkey was eliminated
        self.account_client.set_standard_account("closed", record(closed_at_ms=NOW_MS, opening_coldkey="coldkey_a",
                                                                  promo_discount=0.2))
        self.elimination_client.append_elimination_row("eliminated", EliminationReason.INACTIVE)
        self.account_client.set_standard_account("eliminated", record(opening_coldkey="coldkey_b", promo_discount=0.2))
        self.assertEqual(self.mothership._promo_usage(), frozenset({"coldkey_a", "coldkey_b"}))
        # Neither coldkey gets a second discount
        for hotkey, coldkey in ((SECOND, "coldkey_a"), (TIER_MINERS["medium"], "coldkey_b")):
            opened, message, again = self._open(hotkey, coldkey=coldkey)
            self.assertTrue(opened, message)
            self.assertEqual(StandardMinerAccount.from_dict(again).promo_discount, 0.0)
        # A refused opening uses up nothing: $1,000 does not cover a $100K High account even at the discount ($1,520)
        self.assertFalse(self._open(NEW, "high", TIERED_PCT["high"], account_size=100_000, coldkey="coldkey_c")[0])
        self.assertNotIn("coldkey_c", self.mothership._promo_usage())
        opened, message, last = self._open(NEW, coldkey="coldkey_c")
        self.assertTrue(opened, message)
        self.assertEqual(StandardMinerAccount.from_dict(last).promo_discount, 0.2)

    def test_two_openings_at_once_by_one_coldkey_take_one_discount(self):
        results = {}
        barrier = threading.Barrier(2)

        def open_for(hotkey):
            barrier.wait()
            results[hotkey] = self._open(hotkey, coldkey="coldkey_a")

        threads = [threading.Thread(target=open_for, args=(hotkey,)) for hotkey in (NEW, SECOND)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        # Both open, at the full percentage they confirmed or below it, and exactly one at the discount
        self.assertTrue(all(opened for opened, _, _ in results.values()), results)
        self.assertEqual(sorted(record_dict["promo_discount"] for _, _, record_dict in results.values()), [0.0, 0.2])

    def test_the_launch_discount_runs_from_its_start_up_to_its_end(self):
        promo_pct = TIERED_PCT["medium"] * (1 - ValiConfig.STANDARD_MINER_PROMO_DISCOUNT)
        start, end = NOW_MS, NOW_MS + 7 * 24 * 60 * 60 * 1000
        self.mothership._owner_coldkey = Mock(return_value="coldkey_a")

        def quote_at(now_ms, hotkey=NEW):
            with patch.object(TimeUtil, "now_in_millis", return_value=now_ms):
                return self.mothership.quote_standard_miner_opening(hotkey, BOOST_II)

        def open_at(now_ms, confirmed_pct):
            with patch.object(TimeUtil, "now_in_millis", return_value=now_ms):
                return self._open(NEW, "medium", confirmed_pct, coldkey="coldkey_a")

        # A None for either time is no promotion
        for start_ms, end_ms in ((None, PROMO_END_MS), (1, None)):
            with self.subTest(start=start_ms, end=end_ms), \
                    patch.object(ValiConfig, "STANDARD_MINER_PROMO_START_MS_TESTNET", start_ms), \
                    patch.object(ValiConfig, "STANDARD_MINER_PROMO_END_MS_TESTNET", end_ms):
                quote = quote_at(NOW_MS)
                self.assertEqual((quote["promo_discount"], quote["promo_ends_ms"], quote["promo_openings_left"]),
                                 (0.0, None, 0))
        with patch.object(ValiConfig, "STANDARD_MINER_PROMO_START_MS_TESTNET", start), \
                patch.object(ValiConfig, "STANDARD_MINER_PROMO_END_MS_TESTNET", end):
            # The quote gives the discount, the promotion's end and every free slot as the openings it can still
            # discount from the start up to, not including, the end; outside it no discount, no end and 0
            for now_ms, ends_ms in ((start - 1, None), (start, end), (end - 1, end), (end, None)):
                with self.subTest(now_ms=now_ms):
                    quote = quote_at(now_ms)
                    running = ends_ms is not None
                    self.assertEqual((quote["promo_discount"], quote["promo_ends_ms"], quote["promo_openings_left"],
                                      quote["promo_coldkey_used"]),
                                     (0.2 if running else 0.0, ends_ms,
                                      ValiConfig.STANDARD_MINER_SLOT_CAP if running else 0, False))
                    self.assertAlmostEqual(quote["tiers"]["medium"]["collateral_pct"],
                                           promo_pct if running else TIERED_PCT["medium"])
            # An opening before the start or at the end pays the full percentage, so the discount it confirmed is
            # refused
            for now_ms in (start - 1, end):
                with self.subTest(opening_at=now_ms):
                    self.assertEqual(open_at(now_ms, promo_pct)[:2],
                                     (False, "The collateral percentage is now 1.40%, above the 1.12% you confirmed; "
                                             "run the command again to see the new price"))
            # A later end carries the promotion on, and the quote gives the new end
            with patch.object(ValiConfig, "STANDARD_MINER_PROMO_END_MS_TESTNET", end + 1):
                self.assertEqual(quote_at(end)["promo_ends_ms"], end + 1)
                opened, message, record_dict = open_at(end, promo_pct)
                self.assertTrue(opened, message)
                self.assertEqual(record_dict["promo_discount"], 0.2)
            # Once it ends, a coldkey that had its discount is still told so, on its next hotkey
            after = quote_at(end, SECOND)
            self.assertEqual((after["promo_discount"], after["promo_ends_ms"], after["promo_openings_left"],
                              after["promo_coldkey_used"]), (0.0, None, 0, True))

    def test_a_coldkey_that_paid_in_full_before_the_promotion_gets_its_discount_in_it(self):
        promo_pct = TIERED_PCT["medium"] * (1 - ValiConfig.STANDARD_MINER_PROMO_DISCOUNT)
        self.mothership._owner_coldkey = Mock(return_value="coldkey_a")
        with patch.object(ValiConfig, "STANDARD_MINER_PROMO_START_MS_TESTNET", NOW_MS):
            # Just before the promotion, coldkey_a opens an account at the full percentage
            with patch.object(TimeUtil, "now_in_millis", return_value=NOW_MS - 1):
                opened, message, before = self._open(NEW, "medium", TIERED_PCT["medium"], coldkey="coldkey_a")
            self.assertTrue(opened, message)
            self.assertEqual((before["promo_discount"], before["opening_coldkey"]), (0.0, "coldkey_a"))
            # That account used up no discount: in the promotion its next hotkey is quoted and opened at the discount
            self.assertEqual(self.mothership._promo_usage(), frozenset())
            with patch.object(TimeUtil, "now_in_millis", return_value=NOW_MS):
                quote = self.mothership.quote_standard_miner_opening(SECOND, BOOST_II)
                self.assertEqual((quote["promo_discount"], quote["promo_coldkey_used"]), (0.2, False))
                opened, message, during = self._open(SECOND, "medium", promo_pct, coldkey="coldkey_a")
            self.assertTrue(opened, message)
            self.assertEqual(during["promo_discount"], 0.2)
            self.assertEqual(self.mothership._promo_usage(), frozenset({"coldkey_a"}))

    def test_each_network_reads_its_own_promotion(self):
        with patch.object(ValiConfig, "STANDARD_MINER_PROMO_START_MS", 10), \
                patch.object(ValiConfig, "STANDARD_MINER_PROMO_END_MS", 20), \
                patch.object(ValiConfig, "STANDARD_MINER_PROMO_START_MS_TESTNET", 30), \
                patch.object(ValiConfig, "STANDARD_MINER_PROMO_END_MS_TESTNET", 40):
            self.assertEqual(ValiConfig.standard_miner_promo_window_ms(), (10, 20))
            self.assertEqual(ValiConfig.standard_miner_promo_window_ms(is_testnet=True), (30, 40))

    def test_a_discount_survives_a_reload_and_a_sync(self):
        opened, message, _ = self._open(NEW, coldkey="coldkey_a")
        self.assertTrue(opened, message)
        usage = self.mothership._promo_usage()
        self.assertEqual(usage, frozenset({"coldkey_a"}))
        checkpoint = self.account_client.accounts_dict()
        self.account_client.re_init_account_sizes()  # read back from disk
        self.assertEqual(self.mothership._promo_usage(), usage)
        self.account_client.sync_miner_account_sizes_data(checkpoint)  # the snapshot auto-sync hands a validator
        self.assertEqual(self.mothership._promo_usage(), usage)

    def test_the_quote_takes_off_the_launch_discount_of_the_hotkeys_coldkey(self):
        owners = {NEW: "coldkey_a", SECOND: "coldkey_a", TIER_MINERS["medium"]: "coldkey_b"}
        self.mothership._owner_coldkey = Mock(side_effect=owners.get)
        with patch.object(TimeUtil, "now_in_millis", return_value=NOW_MS):
            quote = self.mothership.quote_standard_miner_opening(NEW, BOOST_II)
        # Every free slot is an opening the promotion can still discount
        slots = ValiConfig.STANDARD_MINER_SLOT_CAP
        self.assertEqual((quote["promo_discount"], quote["promo_ends_ms"], quote["promo_openings_left"],
                          quote["promo_coldkey_used"]), (0.2, PROMO_END_MS, slots, False))
        for tier, terms in quote["tiers"].items():
            with self.subTest(tier=tier):
                pct = TIERED_PCT[tier] * (1 - ValiConfig.STANDARD_MINER_PROMO_DISCOUNT)
                self.assertAlmostEqual(terms["collateral_pct"], pct)
                self.assertEqual([size["deposit_usd"] for size in terms["sizes"]],
                                 [round(account_size * pct, 2) for account_size in (25_000, 50_000, 100_000)])
        # The quoted percentage is what the opening accepts
        opened, message, _ = self._open(NEW, "medium", quote["tiers"]["medium"]["collateral_pct"], coldkey="coldkey_a")
        self.assertTrue(opened, message)
        # The opening makes quotes count again at once, inside the ten seconds they otherwise reuse their counts: the
        # same coldkey's next hotkey is quoted the full price, another coldkey's the discount, and a hotkey whose
        # coldkey is not known none
        with patch.object(TimeUtil, "now_in_millis", return_value=NOW_MS):
            same = self.mothership.quote_standard_miner_opening(SECOND, BOOST_II)
            other = self.mothership.quote_standard_miner_opening(TIER_MINERS["medium"], BOOST_II)
            unknown = self.mothership.quote_standard_miner_opening(TIER_MINERS["high"], BOOST_II)
        self.assertEqual((same["promo_discount"], same["promo_coldkey_used"], same["open_accounts"]), (0.0, True, 1))
        self.assertAlmostEqual(same["tiers"]["medium"]["collateral_pct"], TIERED_PCT["medium"])
        self.assertEqual((other["promo_discount"], other["promo_openings_left"], other["promo_coldkey_used"]),
                         (0.2, slots - 1, False))
        self.assertEqual((unknown["promo_discount"], unknown["promo_openings_left"], unknown["promo_coldkey_used"]),
                         (0.0, slots - 1, False))

    def test_a_count_a_quote_took_while_an_opening_landed_is_not_reused(self):
        self.mothership._owner_coldkey = Mock(side_effect={SECOND: "coldkey_a"}.get)
        promo_pct = TIERED_PCT["medium"] * (1 - ValiConfig.STANDARD_MINER_PROMO_DISCOUNT)
        real_usage, counted = self.mothership._promo_usage, []

        def usage_while_an_opening_lands():
            usage = real_usage()
            if not counted:  # the quote's count: coldkey_a's first account opens before the quote stores it
                counted.append(usage)
                self.assertTrue(self._open(NEW, "medium", promo_pct, coldkey="coldkey_a")[0])
            return usage

        with patch.object(self.mothership, "_promo_usage", side_effect=usage_while_an_opening_lands), \
                patch.object(TimeUtil, "now_in_millis", return_value=NOW_MS):
            racing = self.mothership.quote_standard_miner_opening(SECOND, BOOST_II)
            after = self.mothership.quote_standard_miner_opening(SECOND, BOOST_II)
        # The racing quote priced on its count from before the opening (an opening at that price is refused); the next
        # one, inside the same ten seconds, counts again
        self.assertEqual(racing["promo_discount"], 0.2)
        self.assertEqual((after["promo_discount"], after["promo_coldkey_used"], after["open_accounts"]), (0.0, True, 1))

    def test_the_owner_coldkey_comes_from_the_metagraph(self):
        neurons = [None, SimpleNamespace(hotkey=SECOND, coldkey="coldkey_b"),
                   SimpleNamespace(hotkey=NEW, coldkey="coldkey_a")]
        with patch.object(self.mothership._metagraph_client, "get_neurons", return_value=neurons):
            self.assertEqual(self.mothership._owner_coldkey(NEW), "coldkey_a")
            self.assertIsNone(self.mothership._owner_coldkey(TIER_MINERS["high"]))

    # ── The quote ─────────────────────────────────────────────────────────────

    def test_the_quote_gives_each_tiers_terms_and_writes_nothing(self):
        self.asset_selection_client.process_asset_selection_request(MinerAssetClass.CRYPTO.value, NEW)
        quote = self.mothership.quote_standard_miner_opening(NEW, BOOST_II)
        self.assertEqual({key: quote[key] for key in ("can_open", "rules_active", "theta_price_usd", "collateral_theta",
                                                      "open_accounts", "slot_cap", "over_cap")},
                         {"can_open": True, "rules_active": True, "theta_price_usd": PRICE, "collateral_theta": 10.0,
                          "open_accounts": 0, "slot_cap": ValiConfig.STANDARD_MINER_SLOT_CAP, "over_cap": False})
        self.assertEqual(quote["miner_share"], ValiConfig.STANDARD_MINER_MINER_SHARE)
        for tier, (daily, static) in ValiConfig.STANDARD_MINER_DRAWDOWN_TIERS.items():
            with self.subTest(tier=tier):
                terms = quote["tiers"][tier]
                self.assertEqual((terms["daily_loss_limit"], terms["drawdown_limit"], terms["grow_daily_loss_limit"],
                                  terms["grow_eod_drawdown_limit"]), (daily, static, 0.03, 0.05))
                self.assertEqual((terms["collateral_pct"], terms["can_open"], terms["reason"], terms["account_size"],
                                  terms["locked_theta"]), (TIERED_PCT[tier], True, None, None, None))
                # $1,000 of collateral covers every size's deposit but $100K Medium's and High's
                sizes = {size["account_size"]: size for size in terms["sizes"]}
                self.assertEqual(list(sizes), [25_000, 50_000, 100_000])
                for account_size, size in sizes.items():
                    deposit = account_size * TIERED_PCT[tier]
                    self.assertAlmostEqual(size["deposit_usd"], deposit)
                    if account_size < 100_000 or tier == "standard":
                        self.assertEqual((size["can_open"], size["reason"]), (True, None))
                        self.assertAlmostEqual(size["locked_theta"], deposit / PRICE)
                    else:
                        self.assertEqual((size["can_open"], size["locked_theta"]), (False, None))
                        self.assertEqual(size["reason"], f"The collateral is worth $1,000.00; a $100,000 account needs "
                                                         f"${deposit:,.2f} at {TIERED_PCT[tier]:.2%} collateral")
        self.assertIsNone(self.account_client.get_standard_account(NEW))
        self.assertEqual(self.asset_selection_client.get_asset_selection(NEW), MinerAssetClass.CRYPTO)
        self.assertIsNone(self.challenge_period_client.get_miner_bucket(NEW))
        # The quoted percentage is what the opening accepts
        self.assertTrue(self._open(NEW, "medium", quote["tiers"]["medium"]["collateral_pct"])[0])

    def test_the_quote_past_the_slot_cap(self):
        for hotkey in ("first_open_miner", "second_open_miner"):
            self.account_client.set_standard_account(hotkey, record())
        with patch.object(ValiConfig, "STANDARD_MINER_SLOT_CAP", 2):
            quote = self.mothership.quote_standard_miner_opening(NEW, BOOST_II)
        self.assertEqual((quote["open_accounts"], quote["over_cap"], quote["can_open"]), (2, True, False))
        # Every tier is refused for the cap, however much collateral there is
        for tier, terms in quote["tiers"].items():
            with self.subTest(tier=tier):
                self.assertEqual((terms["can_open"], terms["sizes"], terms["reason"]),
                                 (False, None, "All 2 standard account slots are taken; try again once an account "
                                               "closes"))

    def test_the_quote_when_the_collateral_covers_no_size(self):
        self.mothership.set_test_collateral_balance(NEW, int(2 * RAO))  # $200
        quote = self.mothership.quote_standard_miner_opening(NEW, BOOST_II)
        self.assertEqual((quote["over_cap"], quote["can_open"]), (False, False))
        # Each tier gives what even its smallest size needs
        for tier, terms in quote["tiers"].items():
            with self.subTest(tier=tier):
                self.assertEqual([size["can_open"] for size in terms["sizes"]], [False, False, False])
                deposit = 25_000 * TIERED_PCT[tier]
                self.assertEqual(terms["reason"], f"The collateral is worth $200.00; a $25,000 account needs "
                                                  f"${deposit:,.2f} at {TIERED_PCT[tier]:.2%} collateral")

    def test_before_the_start_the_quote_offers_the_standard_tier_at_the_leverage_tiers_price(self):
        with patch.object(ValiConfig, "STANDARD_MINER_TIERS_START_MS_TESTNET", None), \
                patch.object(ValiConfig, "STANDARD_MINER_SLOT_CAP", 0):  # the cap applies only from the start
            quote = self.mothership.quote_standard_miner_opening(NEW, TIER)
        self.assertEqual((quote["rules_active"], quote["over_cap"], list(quote["tiers"])), (False, False, ["standard"]))
        standard = quote["tiers"]["standard"]
        self.assertEqual((standard["collateral_pct"], standard["sizes"], quote["miner_share"]), (PCT, None, 1.0))
        self.assertEqual((quote["promo_discount"], quote["promo_ends_ms"], quote["promo_openings_left"],
                          quote["promo_coldkey_used"]), (0.0, None, None, False))
        self.assertAlmostEqual(standard["account_size"], 10 * PRICE / PCT)  # sized from the collateral

    def test_the_quote_for_an_opened_or_a_refused_hotkey(self):
        self.assertTrue(self._open(NEW, "high", TIERED_PCT["high"])[0])
        self.assertEqual(self.mothership.quote_standard_miner_opening(NEW, BOOST_II),
                         {"already_opened": True, "drawdown_tier": "high", "needs_completion": False})
        refused = self.mothership.quote_standard_miner_opening(LEGACY, BOOST_II)
        self.assertEqual(set(refused), {"can_open", "reason"})
        self.assertFalse(refused["can_open"])
        self.assertIn("existing rules", refused["reason"])

    def test_an_opening_that_did_not_finish_is_quoted_as_such_and_finished_by_a_request_without_terms(self):
        with patch.object(self.mothership._challenge_period_client, "set_miner_bucket",
                          side_effect=RuntimeError("challenge period server unavailable")):
            with self.assertRaises(RuntimeError):
                self._open(NEW, "high", TIERED_PCT["high"])
        self.assertEqual(self.mothership.quote_standard_miner_opening(NEW, BOOST_II),
                         {"already_opened": True, "drawdown_tier": "high", "needs_completion": True})
        # What vanta-cli sends to finish it: no terms, which the opened account does not need
        opened, message, record_dict = self.mothership.open_standard_miner_account(NEW, BOOST_II)
        self.assertTrue(opened, message)
        self.assertEqual(record_dict["drawdown_tier"], "high")
        self.assertEqual(self.mothership.quote_standard_miner_opening(NEW, BOOST_II)["needs_completion"], False)
        stats = self.challenge_period_client.get_drawdown_stats(NEW)
        self.assertEqual((stats["intraday_drawdown_threshold"], stats["static_drawdown_threshold"]),
                         ValiConfig.STANDARD_MINER_DRAWDOWN_TIERS["high"])

    def test_quotes_reuse_the_open_account_count_for_ten_seconds(self):
        with patch.object(TimeUtil, "now_in_millis", return_value=NOW_MS):
            self.assertEqual(self.mothership.quote_standard_miner_opening(NEW, BOOST_II)["open_accounts"], 0)
            self.account_client.set_standard_account("first_open_miner", record())
            self.assertEqual(self.mothership.quote_standard_miner_opening(NEW, BOOST_II)["open_accounts"], 0)
        with patch.object(TimeUtil, "now_in_millis", return_value=NOW_MS + 10_000):
            self.assertEqual(self.mothership.quote_standard_miner_opening(NEW, BOOST_II)["open_accounts"], 1)

    def test_quotes_reuse_the_collateral_balance_for_ten_seconds_and_read_it_once(self):
        with patch.object(self.mothership, "get_miner_collateral_balance", return_value=10.0) as read:
            with patch.object(TimeUtil, "now_in_millis", return_value=NOW_MS):
                self.assertEqual(self.mothership.quote_standard_miner_opening(NEW, BOOST_II)["collateral_theta"], 10.0)
                read.return_value = 20.0
                self.assertEqual(self.mothership.quote_standard_miner_opening(NEW, BOOST_II)["collateral_theta"], 10.0)
            read.assert_called_once_with(NEW, max_retries=1)
            with patch.object(TimeUtil, "now_in_millis", return_value=NOW_MS + 10_000):
                self.assertEqual(self.mothership.quote_standard_miner_opening(NEW, BOOST_II)["collateral_theta"], 20.0)
            self.assertEqual(read.call_count, 2)

    def test_a_failed_balance_read_is_not_reused_by_quotes(self):
        with patch.object(self.mothership, "get_miner_collateral_balance", side_effect=[None, 10.0]) as read, \
                patch.object(TimeUtil, "now_in_millis", return_value=NOW_MS):
            self.assertIn("could not be read", self.mothership.quote_standard_miner_opening(NEW, BOOST_II)["reason"])
            self.assertEqual(self.mothership.quote_standard_miner_opening(NEW, BOOST_II)["collateral_theta"], 10.0)
            self.assertEqual(read.call_count, 2)

    def test_an_opening_reads_the_collateral_balance_again_with_retries(self):
        self.mothership.quote_standard_miner_opening(NEW, BOOST_II)  # caches the $1,000 balance
        with patch.object(self.mothership, "get_miner_collateral_balance", return_value=1.0) as read:
            opened, message, _ = self._open()
        read.assert_called_once_with(NEW)
        self.assertFalse(opened)
        self.assertIn("collateral is worth $100.00", message)

    def test_only_the_mothership_quotes(self):
        self.mothership.running_unit_tests, self.mothership.is_mothership = False, False
        self.assertIn("error", self.mothership.quote_standard_miner_opening(NEW, BOOST_II))
