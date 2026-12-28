# developer: jbonilla
# Copyright (c) 2024 Taoshi Inc
"""
Integration tests for ValidatorContractManager using server/client architecture.
Tests end-to-end contract management scenarios with real server infrastructure.

Data injection pattern (polygon_data_service.py): Tests inject collateral balances via
set_test_collateral_balance() instead of mocking CollateralManager. This avoids network
calls to the blockchain while maintaining proper multiprocess isolation.
"""
import time

from shared_objects.rpc.server_orchestrator import ServerOrchestrator, ServerMode
from tests.vali_tests.base_objects.test_base import TestBase
from vali_objects.miner_account.miner_account_manager import CollateralRecord
from vali_objects.utils.vali_utils import ValiUtils
from vali_objects.vali_config import ValiConfig


class TestValidatorContractManager(TestBase):
    """
    Integration tests for ValidatorContractManager using ServerOrchestrator.

    Servers start once (via singleton orchestrator) and are shared across:
    - All test methods in this class
    - All test classes that use ServerOrchestrator

    This eliminates redundant server spawning and dramatically reduces test startup time.
    Per-test isolation is achieved by clearing data state (not restarting servers).
    """

    # Class-level references (set in setUpClass via ServerOrchestrator)
    orchestrator = None
    metagraph_client = None
    position_client = None
    perf_ledger_client = None
    contract_client = None
    miner_account_client = None

    # Test constants
    MINER_1 = "5C4hrfjw9DjXZTzV3MwzrrAr9P1MJhSrvWGWqi1eSuyUpnhM"
    MINER_2 = "5FHneW46xGXgs5mUiveU4sbTyGBzmstUspZC92UhjJM694ty"
    DAY_MS = 1000 * 60 * 60 * 24

    @classmethod
    def setUpClass(cls):
        """One-time setup: Start all servers using ServerOrchestrator (shared across all test classes)."""
        # Get the singleton orchestrator and start all required servers
        cls.orchestrator = ServerOrchestrator.get_instance()

        # Start all servers in TESTING mode (idempotent - safe if already started by another test class)
        secrets = ValiUtils.get_secrets(running_unit_tests=True)
        cls.orchestrator.start_all_servers(
            mode=ServerMode.TESTING,
            secrets=secrets
        )

        # Get clients from orchestrator (servers guaranteed ready, no connection delays)
        cls.metagraph_client = cls.orchestrator.get_client('metagraph')
        cls.position_client = cls.orchestrator.get_client('position_manager')
        cls.perf_ledger_client = cls.orchestrator.get_client('perf_ledger')
        cls.contract_client = cls.orchestrator.get_client('contract')
        cls.miner_account_client = cls.orchestrator.get_client('miner_account')

    @classmethod
    def tearDownClass(cls):
        """
        One-time teardown: No cleanup needed.

        Note: Servers and clients are managed by ServerOrchestrator singleton and shared
        across all test classes. They will be shut down automatically at process exit.
        """
        pass

    def setUp(self):
        """Per-test setup: Reset data state (fast - no server restarts)."""
        # Clear all test data (includes contract-specific cleanup as of orchestrator update)
        self.orchestrator.clear_all_test_data()

        # Inject default test balances using data injection pattern (like polygon_data_service.py)
        self.contract_client.set_test_collateral_balance(self.MINER_1, 1000000)  # 1M rao
        self.contract_client.set_test_collateral_balance(self.MINER_2, 500000)   # 500K rao

    def tearDown(self):
        """Per-test teardown: Clear data for next test."""
        # Clear all test data (includes contract-specific cleanup)
        self.orchestrator.clear_all_test_data()

    def test_collateral_record_creation(self):
        """Test CollateralRecord creation and properties"""
        timestamp_ms = int(time.time() * 1000)
        account_size = 10000.0
        account_size_theta = 10000.0 / ValiConfig.COST_PER_THETA

        record = CollateralRecord(account_size, account_size_theta, timestamp_ms)

        self.assertEqual(record.account_size, account_size)
        self.assertEqual(record.update_time_ms, timestamp_ms)
        self.assertIsInstance(record.valid_date_timestamp, int)
        self.assertIsInstance(record.valid_date_str, str)

        # Test date string format
        self.assertRegex(record.valid_date_str, r'^\d{4}-\d{2}-\d{2}$')

    def test_set_and_get_miner_account_size(self):
        """Test setting and getting miner account sizes"""
        current_time = int(time.time() * 1000)

        # Initially should return None for non-existent miner
        self.assertIsNone(self.miner_account_client.get_miner_account_size(self.MINER_1))

        # Set account size via MinerAccountClient (pass collateral balance in theta directly)
        # 1M rao = 0.001 theta
        collateral_theta_1 = 1000000 / 10**9
        self.miner_account_client.set_miner_account_size(self.MINER_1, collateral_theta_1, current_time)

        # First record should be available SAME day!
        account_size = self.miner_account_client.get_miner_account_size(self.MINER_1, current_time)
        self.assertIsNotNone(account_size)

        # Set for second miner (500K rao = 0.0005 theta)
        collateral_theta_2 = 500000 / 10**9
        self.miner_account_client.set_miner_account_size(self.MINER_2, collateral_theta_2, current_time)
        account_size_2 = self.miner_account_client.get_miner_account_size(self.MINER_2, current_time)
        self.assertIsNotNone(account_size_2)

    def test_account_size_persistence(self):
        """Test that account sizes are saved to and loaded from disk"""
        current_time = int(time.time() * 1000)

        # Set account size via MinerAccountClient (1M rao = 0.001 theta)
        collateral_theta = 1000000 / 10**9
        self.miner_account_client.set_miner_account_size(self.MINER_1, collateral_theta, current_time)

        # Verify it was set (first record should be available same day)
        account_size = self.miner_account_client.get_miner_account_size(self.MINER_1, current_time)
        self.assertIsNotNone(account_size)

        # Test the disk persistence by checking via accounts_dict
        # accounts_dict returns [collateral_records..., account_summary_dict]
        account_sizes_dict = self.miner_account_client.accounts_dict()
        self.assertIn(self.MINER_1, account_sizes_dict)
        self.assertEqual(len(account_sizes_dict[self.MINER_1]), 2)  # 1 collateral record + 1 account summary

    def test_multiple_account_size_records(self):
        """Test that multiple records are stored and sorted correctly"""
        base_time = int(time.time() * 1000)

        # Set different collateral balances directly via MinerAccountClient
        collateral_theta_1 = 1_000_000 / 10**9  # 0.001 theta
        self.miner_account_client.set_miner_account_size(self.MINER_1, collateral_theta_1, base_time)

        collateral_theta_2 = 2_000_000 / 10**9  # 0.002 theta
        self.miner_account_client.set_miner_account_size(self.MINER_1, collateral_theta_2, base_time + 1000)

        collateral_theta_3 = 3_000_000 / 10**9  # 0.003 theta
        self.miner_account_client.set_miner_account_size(self.MINER_1, collateral_theta_3, base_time + 2000)

        # Verify records are stored
        # accounts_dict returns [collateral_records..., account_summary_dict]
        account_sizes_dict = self.miner_account_client.accounts_dict()
        records = account_sizes_dict[self.MINER_1]
        self.assertEqual(len(records), 4)  # 3 collateral records + 1 account summary

        # Verify collateral records are sorted by update_time_ms (exclude account summary at end)
        collateral_records = records[:-1]
        for i in range(1, len(collateral_records)):
            self.assertGreaterEqual(collateral_records[i]['update_time_ms'], collateral_records[i-1]['update_time_ms'])

    def test_no_duplicate_account_size_records(self):
        """Test that duplicate records are ignored"""
        base_time = int(time.time() * 1000)

        # Use same balance for all calls (1M rao = 0.001 theta)
        # Add multiple records with different timestamps but same balance
        collateral_theta = 1_000_000 / 10**9
        self.miner_account_client.set_miner_account_size(self.MINER_1, collateral_theta, base_time)
        self.miner_account_client.set_miner_account_size(self.MINER_1, collateral_theta, base_time + 1000)
        self.miner_account_client.set_miner_account_size(self.MINER_1, collateral_theta, base_time + 2000)

        # Verify only one record is stored (duplicates are skipped)
        # accounts_dict returns [collateral_records..., account_summary_dict]
        account_sizes_dict = self.miner_account_client.accounts_dict()
        records = account_sizes_dict[self.MINER_1]
        self.assertEqual(len(records), 2)  # 1 collateral record + 1 account summary

    def test_sync_miner_account_sizes_data(self):
        """Test syncing miner account sizes from external data"""
        # Create test data in the format expected by sync method
        test_data = {
            self.MINER_1: [
                {
                    "account_size": 15000.0,
                    "account_size_theta": 1000.0,
                    "update_time_ms": int(time.time() * 1000) - 1000,
                    "valid_date_timestamp": CollateralRecord.valid_from_ms(int(time.time() * 1000) - 1000)
                }
            ],
            self.MINER_2: [
                {
                    "account_size": 25000.0,
                    "account_size_theta": 2000.0,
                    "update_time_ms": int(time.time() * 1000),
                    "valid_date_timestamp": CollateralRecord.valid_from_ms(int(time.time() * 1000))
                }
            ]
        }

        # Sync the data via MinerAccountClient
        self.miner_account_client.sync_miner_account_sizes_data(test_data)

        # Verify data was synced correctly
        account_sizes_dict = self.miner_account_client.accounts_dict()
        self.assertIn(self.MINER_1, account_sizes_dict)
        self.assertIn(self.MINER_2, account_sizes_dict)

        # Check the records
        # accounts_dict returns [collateral_records..., account_summary_dict]
        miner1_records = account_sizes_dict[self.MINER_1]
        miner2_records = account_sizes_dict[self.MINER_2]

        self.assertEqual(len(miner1_records), 2)  # 1 collateral record + 1 account summary
        self.assertEqual(len(miner2_records), 2)  # 1 collateral record + 1 account summary
        self.assertEqual(miner1_records[0]['account_size'], 15000.0)
        self.assertEqual(miner2_records[0]['account_size'], 25000.0)

    def test_to_checkpoint_dict(self):
        """Test converting account sizes to checkpoint dictionary format"""
        current_time = int(time.time() * 1000)

        # Set account sizes via MinerAccountClient
        collateral_theta_1 = 1000000 / 10**9  # 0.001 theta
        collateral_theta_2 = 500000 / 10**9   # 0.0005 theta
        self.miner_account_client.set_miner_account_size(self.MINER_1, collateral_theta_1, current_time)
        self.miner_account_client.set_miner_account_size(self.MINER_2, collateral_theta_2, current_time)

        # Get checkpoint dict
        checkpoint_dict = self.miner_account_client.accounts_dict()

        # Verify structure
        self.assertIsInstance(checkpoint_dict, dict)
        self.assertIn(self.MINER_1, checkpoint_dict)
        self.assertIn(self.MINER_2, checkpoint_dict)

        # Verify record structure
        # accounts_dict returns [collateral_records..., account_summary_dict]
        # Only collateral records have update_time_ms, account summary (last item) doesn't
        for hotkey, records in checkpoint_dict.items():
            self.assertIsInstance(records, list)
            # Check collateral records (all but last)
            for record in records[:-1]:
                self.assertIn('account_size', record)
                self.assertIn('update_time_ms', record)
                self.assertIn('valid_date_timestamp', record)
            # Check account summary (last record)
            account_summary = records[-1]
            self.assertIn('account_size', account_summary)
            self.assertIn('miner_hotkey', account_summary)

    def test_collateral_balance_retrieval(self):
        """Test getting collateral balance for miners"""
        # Inject test balance
        self.contract_client.set_test_collateral_balance(self.MINER_1, 1500000)  # 1.5M rao

        # Get balance (should return test balance via data injection)
        balance = self.contract_client.get_miner_collateral_balance(self.MINER_1)
        self.assertIsNotNone(balance)

        # Verify conversion to theta (1.5M rao = 0.0015 theta)
        expected_theta = 0.0015
        self.assertAlmostEqual(balance, expected_theta, places=4)

    def test_query_withdrawal_request_slash_formula_accuracy(self):
        """
        Test the drawdown -> slash formula exposed by query_withdrawal_request across a range
        of drawdowns. This is the only production path that turns an equity drawdown into a
        slashed_amount without mutating state (no chain calls, no elimination triggered), so it's
        the right surface to pin the formula against -- there is no standalone
        ContractClient.compute_slash_amount() method.

        With no collateral records, MinerAccount.account_size is fixed at ValiConfig.MIN_CAPITAL,
        so crediting a known realized loss via process_order_sell produces an exact,
        reproducible current_return = 1 - drawdown_pct/100 (max_return stays at the 1.0 default
        since only update_unrealized_pnl advances the high-water mark). With no bucket and no
        elimination on file, query_withdrawal_request falls back to a drawdown_threshold of
        (1 - ValiConfig.MAX_TOTAL_DRAWDOWN) == 0.10, matching the 10%-drawdown-> 100%-slash cases
        below.
        """
        balance_theta = 1000.0
        balance_rao = int(balance_theta * 10 ** 9)
        self.contract_client.set_test_collateral_balance(self.MINER_1, balance_rao)
        account_size = ValiConfig.MIN_CAPITAL

        # Test cases: (drawdown_pct, expected_slash_proportion)
        test_cases = [
            (0.0, 0.0),    # 0% drawdown -> 0% slash
            (1.0, 0.1),    # 1% drawdown -> 10% slash
            (2.0, 0.2),    # 2% drawdown -> 20% slash
            (3.0, 0.3),    # 3% drawdown -> 30% slash
            (4.0, 0.4),    # 4% drawdown -> 40% slash
            (5.0, 0.5),    # 5% drawdown -> 50% slash
            (6.0, 0.6),    # 6% drawdown -> 60% slash
            (7.0, 0.7),    # 7% drawdown -> 70% slash
            (8.0, 0.8),    # 8% drawdown -> 80% slash
            (9.0, 0.9),    # 9% drawdown -> 90% slash
            (10.0, 1.0),   # 10% drawdown -> 100% slash (elimination threshold)
        ]

        for dd_pct, expected_proportion in test_cases:
            with self.subTest(drawdown_pct=dd_pct):
                self.miner_account_client.reset_account(self.MINER_1)
                loss = (dd_pct / 100.0) * account_size
                if loss > 0:
                    self.miner_account_client.process_order_sell(
                        self.MINER_1, entry_value_usd=0, realized_pnl=-loss, loan_repaid=0)

                result = self.contract_client.query_withdrawal_request(balance_theta, self.MINER_1)
                self.assertTrue(result["successfully_processed"], result.get("error_message"))

                expected_slash = balance_theta * expected_proportion
                self.assertAlmostEqual(result["drawdown"] * 100, dd_pct, places=4)
                self.assertAlmostEqual(result["slashed_amount"], expected_slash, places=1,
                                       msg=f"{dd_pct}% drawdown should slash {expected_proportion*100}% of balance. "
                                           f"Expected {expected_slash}, got {result['slashed_amount']}")

    def test_get_all_miner_account_sizes(self):
        """Test getting all miner account sizes at a specific timestamp"""
        current_time = int(time.time() * 1000)

        # Set account sizes for multiple miners via MinerAccountClient
        collateral_theta_1 = 1000000 / 10**9  # 0.001 theta
        collateral_theta_2 = 500000 / 10**9   # 0.0005 theta
        self.miner_account_client.set_miner_account_size(self.MINER_1, collateral_theta_1, current_time)
        self.miner_account_client.set_miner_account_size(self.MINER_2, collateral_theta_2, current_time)

        # Get all account sizes (first records should be available same day)
        all_sizes = self.miner_account_client.get_all_miner_account_sizes(timestamp_ms=current_time)

        # Verify both miners are present
        self.assertIn(self.MINER_1, all_sizes)
        self.assertIn(self.MINER_2, all_sizes)
        self.assertIsNotNone(all_sizes[self.MINER_1])
        self.assertIsNotNone(all_sizes[self.MINER_2])


class TestBoundedOwnershipQuery(TestBase):
    """verify_coldkey_owns_hotkey must never pin its caller on a hung chain
    endpoint: the subtensor fallback runs on a bounded executor with a timeout,
    and failures enter a cooldown so a down chain can't stack threads."""

    def _make_manager(self, query_side_effect):
        import threading
        from concurrent.futures import ThreadPoolExecutor
        from unittest.mock import MagicMock
        from vali_objects.contract.validator_contract_manager import ValidatorContractManager

        m = object.__new__(ValidatorContractManager)
        m._coldkey_hotkey_cache_lock = threading.Lock()
        m._coldkey_hotkey_cache = {}
        m._ownership_failure_ts = {}
        m._ownership_query_executor = ThreadPoolExecutor(max_workers=2)
        m.OWNERSHIP_QUERY_TIMEOUT_S = 0.2
        m.OWNERSHIP_FAILURE_COOLDOWN_S = 30.0
        m._metagraph_client = MagicMock()
        m._metagraph_client.get_neurons.return_value = []  # force the chain fallback
        m.collateral_manager = MagicMock()
        # The ownership lookup opens a connection of its own (never the SDK's signing websocket)
        m._ownership_api = MagicMock()
        m._open_ownership_subtensor = lambda: m._ownership_api
        m._ownership_api.queries.query_subtensor.side_effect = query_side_effect
        return m

    def test_hung_chain_query_returns_false_within_timeout(self):
        import time as _time

        def hang(*a, **k):
            _time.sleep(5)
            return "5ColdKey"

        m = self._make_manager(hang)
        start = _time.monotonic()
        result = m.verify_coldkey_owns_hotkey("5ColdKey", "5HotKey")
        elapsed = _time.monotonic() - start
        self.assertFalse(result)
        self.assertLess(elapsed, 2.0, f"caller was pinned for {elapsed:.1f}s")
        self.assertIn(("5ColdKey", "5HotKey"), m._ownership_failure_ts)

    def test_failure_cooldown_short_circuits_chain(self):
        m = self._make_manager(RuntimeError("chain down"))
        self.assertFalse(m.verify_coldkey_owns_hotkey("5CK", "5HK"))
        calls_after_first = m._ownership_api.queries.query_subtensor.call_count
        # Within the cooldown the chain must NOT be queried again.
        self.assertFalse(m.verify_coldkey_owns_hotkey("5CK", "5HK"))
        self.assertEqual(
            m._ownership_api.queries.query_subtensor.call_count,
            calls_after_first,
        )
        # Once the cooldown lapses the query is attempted again.
        m.OWNERSHIP_FAILURE_COOLDOWN_S = 0.0
        self.assertFalse(m.verify_coldkey_owns_hotkey("5CK", "5HK"))
        self.assertGreater(
            m._ownership_api.queries.query_subtensor.call_count,
            calls_after_first,
        )

    def test_successful_query_caches_and_clears_failure(self):
        m = self._make_manager(lambda *a, **k: "5Owner")
        m._ownership_failure_ts[("5Owner", "5HK")] = 0.0  # stale failure entry
        self.assertTrue(m.verify_coldkey_owns_hotkey("5Owner", "5HK"))
        self.assertEqual(m._coldkey_hotkey_cache[("5Owner", "5HK")], True)
        self.assertNotIn(("5Owner", "5HK"), m._ownership_failure_ts)
        # Cached: no further chain calls.
        calls = m._ownership_api.queries.query_subtensor.call_count
        self.assertTrue(m.verify_coldkey_owns_hotkey("5Owner", "5HK"))
        self.assertEqual(m._ownership_api.queries.query_subtensor.call_count, calls)

    def test_owner_query_passes_hotkey_as_params(self):
        # Same signature as bittensor's query_subtensor(name, params=None, block=None).
        # Passing the hotkey list as `block` raises "unhashable type: 'list'" on the
        # real SDK, so every deregistered hotkey failed the ownership check.
        seen = {}

        def query_subtensor(name, params=None, block=None):
            seen.update(name=name, params=params, block=block)
            if block is not None:
                raise TypeError("unhashable type: 'list'")
            return "5Owner"

        m = self._make_manager(query_subtensor)
        self.assertTrue(m.verify_coldkey_owns_hotkey("5Owner", "5HK"))
        self.assertEqual(seen, {"name": "Owner", "params": ["5HK"], "block": None})

    def test_a_negative_is_held_for_the_cooldown_only(self):
        # The hotkey may be registered a moment later (an opening posted while its registration lands)
        owner = ["5SomeoneElse"]
        m = self._make_manager(lambda *a, **k: owner[0])
        self.assertFalse(m.verify_coldkey_owns_hotkey("5CK", "5HK"))
        self.assertNotIn(("5CK", "5HK"), m._coldkey_hotkey_cache)
        owner[0] = "5CK"
        self.assertFalse(m.verify_coldkey_owns_hotkey("5CK", "5HK"))  # within the cooldown, not asked again
        m._ownership_failure_ts[("5CK", "5HK")] -= m.OWNERSHIP_FAILURE_COOLDOWN_S
        self.assertTrue(m.verify_coldkey_owns_hotkey("5CK", "5HK"))
        self.assertTrue(m._coldkey_hotkey_cache[("5CK", "5HK")])

    def test_an_owner_is_cached_for_a_while_then_checked_again(self):
        # A coldkey swap moves the hotkey to another coldkey
        owner = ["5CK"]
        m = self._make_manager(lambda *a, **k: owner[0])
        self.assertTrue(m.verify_coldkey_owns_hotkey("5CK", "5HK"))
        owner[0] = "5NewCK"
        self.assertTrue(m.verify_coldkey_owns_hotkey("5CK", "5HK"))  # cached
        m._coldkey_hotkey_cache_ts[("5CK", "5HK")] -= m.OWNERSHIP_CACHE_TTL_S
        self.assertFalse(m.verify_coldkey_owns_hotkey("5CK", "5HK"))
        self.assertNotIn(("5CK", "5HK"), m._coldkey_hotkey_cache)


class TestSlashBurnProportion(TestBase):
    """slash_miner_collateral debits the full slash from the miner but burns only
    SLASH_BURN_PROPORTION of it from the vault stake."""

    def _make_manager(self, balance_theta):
        from unittest.mock import MagicMock
        from vali_objects.contract.validator_contract_manager import ValidatorContractManager

        m = object.__new__(ValidatorContractManager)
        m._burn_intents = {}
        m.is_mothership = True
        m.is_testnet = False
        m.wallet = MagicMock()
        m.collateral_manager = MagicMock()
        m.get_miner_collateral_balance = MagicMock(return_value=balance_theta)
        return m

    def test_burns_proportion_of_slash(self):
        from unittest.mock import patch

        m = self._make_manager(500.0)
        with patch.object(ValiUtils, "get_secret", return_value="secret"):
            self.assertTrue(m.slash_miner_collateral("5HK", 100.0))

        slash_rao = int(100.0 * 10 ** 9)
        self.assertEqual(m.collateral_manager.slash.call_args.kwargs["amount"], slash_rao)
        self.assertEqual(
            m.collateral_manager.burn.call_args.kwargs["amount"],
            int(slash_rao * ValiConfig.SLASH_BURN_PROPORTION),
        )

    def test_in_full_takes_the_whole_amount_or_nothing(self):
        from unittest.mock import patch

        max_theta = ValiConfig.MAX_COLLATERAL_BALANCE_THETA
        cases = (
            # balance, amount, in_full, slashed (None: refused)
            (99.0, 100.0, False, 99.0), (99.0, 100.0, True, None),
            (100.0 - 1e-7, 100.0, True, 100.0 - 1e-7), (100.0, 100.0, True, 100.0),
            (5 * max_theta, 2 * max_theta, False, max_theta), (5 * max_theta, 2 * max_theta, True, 2 * max_theta),
        )
        for balance, amount, in_full, slashed in cases:
            with self.subTest(balance=balance, amount=amount, in_full=in_full), \
                    patch.object(ValiUtils, "get_secret", return_value="secret"):
                m = self._make_manager(balance)
                self.assertEqual(m.slash_miner_collateral("5HK", amount, in_full=in_full), slashed is not None)
                if slashed is None:
                    m.collateral_manager.slash.assert_not_called()
                    m.collateral_manager.burn.assert_not_called()
                else:
                    self.assertEqual(m.collateral_manager.slash.call_args.kwargs["amount"], int(slashed * 10 ** 9))

    def test_the_outcome_of_a_slash_is_kept_for_a_caller_whose_call_raised(self):
        import json, os, tempfile, uuid
        from unittest.mock import patch

        with patch.object(ValiUtils, "get_secret", return_value="secret"):
            landed, refused = uuid.uuid4().hex, uuid.uuid4().hex
            self.assertTrue(self._make_manager(500.0).slash_miner_collateral("5HK", 100.0, op_id=landed))
            self.assertFalse(self._make_manager(50.0).slash_miner_collateral("5HK", 100.0, in_full=True, op_id=refused))

            def raises_before_sending(*_):
                raise RuntimeError("node down")
            before = uuid.uuid4().hex
            m = self._make_manager(500.0)
            m.get_miner_collateral_balance = raises_before_sending
            with self.assertRaises(RuntimeError):
                m.slash_miner_collateral("5HK", 100.0, op_id=before)

            after = uuid.uuid4().hex
            m = self._make_manager(500.0)
            m._slash_landed = raises_before_sending  # raises once the slash was sent
            m.collateral_manager.slash.side_effect = RuntimeError("receipt lost")
            with self.assertRaises(RuntimeError):
                m.slash_miner_collateral("5HK", 100.0, op_id=after)

            running = uuid.uuid4().hex
            m = self._make_manager(500.0)
            seen = []
            m.collateral_manager.slash.side_effect = lambda **_: seen.append(m.get_slash_outcome(running))
            m.slash_miner_collateral("5HK", 100.0, op_id=running)

        self.assertEqual([m.get_slash_outcome(op) for op in (landed, refused, before, after)],
                         ["landed", "not_landed", "not_landed", "unknown"])
        self.assertEqual(seen, ["in_progress"])

        # After a restart, from the journal: no record of it means nothing was sent
        with tempfile.TemporaryDirectory() as directory:
            m._journal_path = os.path.join(directory, m.JOURNAL_FILE_NAME)
            ops = {event: uuid.uuid4().hex for event in ("succeeded", "failed", "abandoned")}
            with open(f"{m._journal_path}.1", "w") as f:
                for event, op in ops.items():
                    f.write(json.dumps({"op_id": op, "operation": "slash", "event": "started"}) + "\n")
                    f.write(json.dumps({"op_id": op, "operation": "slash", "event": event}) + "\n")
            self.assertEqual([m.get_slash_outcome(op) for op in ops.values()], ["landed", "not_landed", "unknown"])
            self.assertEqual(m.get_slash_outcome(uuid.uuid4().hex), "not_landed")
            m._journal_path = None
            self.assertEqual(m.get_slash_outcome(uuid.uuid4().hex), "unknown")

    def test_burn_failure_still_reports_slash_success(self):
        from unittest.mock import patch

        m = self._make_manager(500.0)
        m.collateral_manager.burn.side_effect = RuntimeError("burn failed")
        with patch.object(ValiUtils, "get_secret", return_value="secret"):
            self.assertTrue(m.slash_miner_collateral("5HK", 100.0))
        m.collateral_manager.slash.assert_called_once()

    def test_a_slash_can_leave_its_burn_to_the_caller(self):
        from unittest.mock import patch

        m = self._make_manager(500.0)
        with patch.object(ValiUtils, "get_secret", return_value="secret"):
            self.assertTrue(m.slash_miner_collateral("5HK", 100.0, burn=False))
            m.collateral_manager.slash.assert_called_once()
            m.collateral_manager.burn.assert_not_called()

            m.is_mothership = False
            m._burn_slash("5HK", 100.0, "slash_op")
            m.collateral_manager.burn.assert_not_called()
            m.is_mothership = True
            m._burn_slash("5HK", 100.0, "slash_op")
        self.assertEqual(m.collateral_manager.burn.call_args.kwargs["amount"],
                         int(100 * 10 ** 9 * ValiConfig.SLASH_BURN_PROPORTION))

    def test_slash_that_raises_but_landed_reports_success(self):
        """A slash whose confirmation failed but that was mined must not be retried."""
        from unittest.mock import MagicMock, patch

        m = self._make_manager(500.0)
        m.SLASH_CONFIRM_INTERVAL_S = 0
        m.get_miner_collateral_balance = MagicMock(side_effect=[500.0, 500.0, 400.0])
        m.collateral_manager.slash.side_effect = RuntimeError("429 Too Many Requests")
        with patch.object(ValiUtils, "get_secret", return_value="secret"):
            self.assertTrue(m.slash_miner_collateral("5HK", 100.0))
        m.collateral_manager.slash.assert_called_once()
        m.collateral_manager.burn.assert_called_once()

    def test_slash_that_raises_and_did_not_land_reports_failure(self):
        from unittest.mock import patch

        m = self._make_manager(500.0)
        m.SLASH_CONFIRM_INTERVAL_S = 0
        m.collateral_manager.slash.side_effect = RuntimeError("execution reverted")
        with patch.object(ValiUtils, "get_secret", return_value="secret"):
            self.assertFalse(m.slash_miner_collateral("5HK", 100.0))
        m.collateral_manager.burn.assert_not_called()
        self.assertEqual(m.get_miner_collateral_balance.call_count, 1 + m.SLASH_CONFIRM_ATTEMPTS)

    def test_non_mothership_slash_is_dry_run(self):
        m = self._make_manager(500.0)
        m.is_mothership = False
        self.assertTrue(m.slash_miner_collateral("5HK", 100.0))
        # The mothership may have taken it already, so a balance that does not cover it is no refusal here
        self.assertTrue(m.slash_miner_collateral("5HK", 600.0, in_full=True))
        self.assertTrue(m.slash_miner_collateral_proportion("5HK", 0.5))
        m.collateral_manager.slash.assert_not_called()
        m.collateral_manager.burn.assert_not_called()

    def test_non_mothership_slash_still_validates(self):
        m = self._make_manager(0.0)
        m.is_mothership = False
        self.assertFalse(m.slash_miner_collateral("5HK", 100.0))
        self.assertFalse(m.slash_miner_collateral("5HK", -1.0))
        self.assertFalse(m.slash_miner_collateral_proportion("5HK", 1.5))
        m.collateral_manager.slash.assert_not_called()


class TestCollateralEndpoints(TestBase):
    """--collateral.chain_endpoint routes collateral traffic (substrate and EVM) through a self-hosted
    node while it is healthy; everything else, and collateral whenever the node is unhealthy, stays on
    the public endpoints."""

    NODE = "ws://10.0.0.5:9944"

    def _make_manager(self, network="finney", collateral_endpoint=None, subtensor_endpoint=None,
                      problem=None, node_constructor_error=None):
        from types import SimpleNamespace
        from unittest.mock import MagicMock, patch
        from shared_objects.rpc.test_mock_factory import TestMockFactory
        from vali_objects.vali_config import RPCConnectionMode
        import vali_objects.contract.validator_contract_manager as vcm

        config = TestMockFactory.create_mock_config(netuid=8, network=network)
        if subtensor_endpoint is not None:
            config.subtensor.chain_endpoint = subtensor_endpoint
        if collateral_endpoint is not None:
            config.collateral = SimpleNamespace(chain_endpoint=collateral_endpoint)

        def build(network, **kwargs):
            if kwargs.get("evm_endpoint") and node_constructor_error:
                raise node_constructor_error
            return MagicMock(name="node" if kwargs.get("evm_endpoint") else "public")

        slack = MagicMock()
        with patch.object(vcm, "CollateralManager", side_effect=build) as collateral_manager_cls, \
                patch.object(vcm.ValidatorContractManager, "_collateral_node_problem", return_value=problem):
            m = vcm.ValidatorContractManager(config=config, running_unit_tests=True,
                                             connection_mode=RPCConnectionMode.LOCAL, slack_notifier=slack)
        return m, collateral_manager_cls, slack

    def test_no_flag_uses_public_endpoints_only(self):
        from collateral_sdk import Network

        m, cls, slack = self._make_manager()
        self.assertEqual([c.args for c in cls.call_args_list], [(Network.MAINNET,)])
        self.assertEqual(cls.call_args.kwargs, {})
        self.assertIs(m.collateral_manager, m._public_collateral_manager)
        slack.send_message.assert_not_called()

    def test_subtensor_chain_endpoint_does_not_route_collateral(self):
        m, cls, _ = self._make_manager(subtensor_endpoint="ws://127.0.0.1:9944")
        self.assertEqual(cls.call_count, 1)
        self.assertEqual(cls.call_args.kwargs, {})
        self.assertIs(m.collateral_manager, m._public_collateral_manager)

    def test_healthy_node_carries_collateral(self):
        from collateral_sdk import Network

        m, cls, slack = self._make_manager(collateral_endpoint=self.NODE)
        self.assertEqual(cls.call_args.args, (Network.MAINNET,))
        self.assertEqual(cls.call_args.kwargs, {"evm_endpoint": "http://10.0.0.5:9944", "subtensor_endpoint": self.NODE})
        self.assertIs(m.collateral_manager, m._node_collateral_manager)
        slack.send_message.assert_not_called()

    def test_wss_endpoint_maps_to_https(self):
        _, cls, _ = self._make_manager(collateral_endpoint="wss://node.example.com:443")
        self.assertEqual(cls.call_args.kwargs["evm_endpoint"], "https://node.example.com:443")
        self.assertEqual(cls.call_args.kwargs["subtensor_endpoint"], "wss://node.example.com:443")

    def test_testnet_keeps_testnet(self):
        from collateral_sdk import Network

        m, cls, _ = self._make_manager(network="test", collateral_endpoint="ws://127.0.0.1:9945")
        self.assertTrue(all(c.args == (Network.TESTNET,) for c in cls.call_args_list))
        self.assertIs(m.collateral_manager, m._node_collateral_manager)

    def test_unhealthy_node_at_startup_falls_back_and_alerts(self):
        m, cls, slack = self._make_manager(collateral_endpoint=self.NODE, problem="unreachable: refused")
        self.assertEqual(cls.call_count, 1)  # only the public manager
        self.assertIsNone(m._node_collateral_manager)
        self.assertIs(m.collateral_manager, m._public_collateral_manager)
        self.assertIn("unreachable", slack.send_message.call_args.args[0])

    def test_node_constructor_failure_falls_back(self):
        m, _, slack = self._make_manager(collateral_endpoint=self.NODE,
                                         node_constructor_error=ValueError("serves chain id 945, expected 964"))
        self.assertIs(m.collateral_manager, m._public_collateral_manager)
        self.assertIn("945", slack.send_message.call_args.args[0])

    def test_non_websocket_endpoint_uses_public_endpoints(self):
        m, cls, _ = self._make_manager(collateral_endpoint="http://10.0.0.5:9944")
        self.assertEqual(cls.call_count, 1)
        self.assertIs(m.collateral_manager, m._public_collateral_manager)

    def _run_monitor(self, m, problems):
        """Run the monitor for len(problems) checks, the probe returning each in turn; returns the
        max_lag_blocks the probe was called with."""
        from unittest.mock import MagicMock, patch
        import vali_objects.contract.validator_contract_manager as vcm
        from shared_objects.rpc.shutdown_coordinator import ShutdownCoordinator

        with patch.object(vcm.time, "sleep"), \
                patch.object(ShutdownCoordinator, "is_shutdown", side_effect=[False] * len(problems) + [True]), \
                patch.object(vcm, "CollateralManager", return_value=MagicMock(name="rebuilt node")), \
                patch.object(m, "_collateral_node_problem", side_effect=problems) as probe:
            m._monitor_collateral_endpoint()
        return [c.args[0] for c in probe.call_args_list]

    def test_monitor_fails_over_and_recovers(self):
        m, _, slack = self._make_manager(collateral_endpoint=self.NODE)
        node = m._node_collateral_manager
        stale = "stale: block 1, public endpoint at 100"

        # One failed check is not enough to leave; the second is
        lags = self._run_monitor(m, [stale])
        self.assertIs(m.collateral_manager, node)
        self.assertEqual(lags, [m.COLLATERAL_ENDPOINT_MAX_LAG_BLOCKS])
        lags = self._run_monitor(m, [stale, stale])
        self.assertIs(m.collateral_manager, m._public_collateral_manager)
        self.assertIn("moved to the public endpoints", slack.send_message.call_args.args[0])
        self.assertTrue(slack.send_message.call_args.kwargs["bypass_cooldown"])

        # Returning needs three passes in a row, each at the stricter lag
        lags = self._run_monitor(m, [None, None, stale, None, None, None])
        self.assertEqual(lags, [m.COLLATERAL_ENDPOINT_RETURN_LAG_BLOCKS] * 6)
        self.assertIs(m.collateral_manager, node)
        self.assertIn("moved back", slack.send_message.call_args.args[0])
        self.assertTrue(slack.send_message.call_args.kwargs["bypass_cooldown"])

    def test_monitor_does_not_flap_on_alternating_results(self):
        m, _, slack = self._make_manager(collateral_endpoint=self.NODE)
        self._run_monitor(m, ["stale: x", None] * 5)
        self.assertIs(m.collateral_manager, m._node_collateral_manager)
        slack.send_message.assert_not_called()

    def test_monitor_ignores_unmeasurable_lag(self):
        m, _, slack = self._make_manager(collateral_endpoint=self.NODE)
        unknown = m.COLLATERAL_NODE_LAG_UNKNOWN
        # Unknown neither counts as a failure nor breaks a failing streak
        self._run_monitor(m, ["stale: x", unknown, unknown])
        self.assertIs(m.collateral_manager, m._node_collateral_manager)
        self._run_monitor(m, ["stale: x", unknown, "stale: x"])
        self.assertIs(m.collateral_manager, m._public_collateral_manager)

        # On the public endpoints an unknown lag never moves collateral back to the node
        self._run_monitor(m, [unknown] * 5)
        self.assertIs(m.collateral_manager, m._public_collateral_manager)

    def test_monitor_builds_node_manager_when_startup_failed(self):
        m, _, _ = self._make_manager(collateral_endpoint=self.NODE, problem="unreachable: refused")
        self._run_monitor(m, [None] * m.COLLATERAL_ENDPOINT_PASSES_TO_RETURN)
        self.assertIsNotNone(m._node_collateral_manager)
        self.assertIs(m.collateral_manager, m._node_collateral_manager)

    def test_monitor_without_change_does_not_alert(self):
        m, _, slack = self._make_manager(collateral_endpoint=self.NODE)
        self._run_monitor(m, [None] * 3)
        self.assertIs(m.collateral_manager, m._node_collateral_manager)
        slack.send_message.assert_not_called()

    def test_startup_uses_node_when_only_lag_is_unknown(self):
        from types import SimpleNamespace
        import vali_objects.contract.validator_contract_manager as vcm

        m, _, slack = self._make_manager(collateral_endpoint=self.NODE,
                                         problem=vcm.ValidatorContractManager.COLLATERAL_NODE_LAG_UNKNOWN)
        self.assertIs(m.collateral_manager, m._node_collateral_manager)
        slack.send_message.assert_not_called()

    def test_startup_alert_bypasses_slack_cooldown(self):
        _, _, slack = self._make_manager(collateral_endpoint=self.NODE, problem="no peers")
        self.assertTrue(slack.send_message.call_args.kwargs["bypass_cooldown"])


class TestCollateralNodeProblem(TestBase):
    """The health probe behind collateral failover."""

    def _probe(self, node, public_block=1000, max_lag_blocks=20):
        from unittest.mock import MagicMock, patch
        from collateral_sdk import Network
        import vali_objects.contract.validator_contract_manager as vcm

        m = object.__new__(vcm.ValidatorContractManager)
        m._collateral_network = Network.MAINNET
        m._collateral_evm_endpoint = "http://10.0.0.5:9944"
        m._public_collateral_manager = MagicMock(evm_endpoint="https://lite.chain.opentensor.ai")

        def post(url, json, timeout):
            if url == m._collateral_evm_endpoint:
                if isinstance(node, Exception):
                    raise node
                result = node[json["method"]]
            elif public_block is None:
                raise ConnectionError("public down")
            else:
                result = {"number": hex(public_block)}
            return MagicMock(json=MagicMock(return_value={"result": result}), raise_for_status=MagicMock())

        with patch.object(vcm.requests, "post", side_effect=post):
            return m._collateral_node_problem(max_lag_blocks)

    def _node(self, **overrides):
        from collateral_sdk import Network
        import vali_objects.contract.validator_contract_manager as vcm

        node = {
            "chain_getBlockHash": vcm.ValidatorContractManager.GENESIS_HASHES[Network.MAINNET],
            "eth_chainId": hex(964),
            "system_health": {"isSyncing": False, "peers": 10},
            "chain_getHeader": {"number": hex(995)},
        }
        node.update(overrides)
        return node

    def test_healthy(self):
        self.assertIsNone(self._probe(self._node()))

    def test_wrong_genesis(self):
        from collateral_sdk import Network
        import vali_objects.contract.validator_contract_manager as vcm

        problem = self._probe(self._node(chain_getBlockHash=vcm.ValidatorContractManager.GENESIS_HASHES[Network.TESTNET]))
        self.assertIn("wrong chain", problem)

    def test_wrong_evm_chain_id(self):
        self.assertIn("EVM chain id 945", self._probe(self._node(eth_chainId=hex(945))))

    def test_syncing(self):
        self.assertEqual(self._probe(self._node(system_health={"isSyncing": True, "peers": 3})), "still syncing")

    def test_stale(self):
        self.assertIn("stale", self._probe(self._node(chain_getHeader={"number": hex(900)})))

    def test_unreachable(self):
        self.assertIn("unreachable", self._probe(ConnectionError("refused")))

    def test_public_endpoint_down_leaves_lag_unknown(self):
        import vali_objects.contract.validator_contract_manager as vcm

        self.assertEqual(self._probe(self._node(), public_block=None),
                         vcm.ValidatorContractManager.COLLATERAL_NODE_LAG_UNKNOWN)

    def test_public_endpoint_down_still_reports_node_problems(self):
        problem = self._probe(self._node(system_health={"isSyncing": False, "peers": 0, "shouldHavePeers": True}),
                              public_block=None)
        self.assertEqual(problem, "no peers")

    def test_no_peers(self):
        self.assertEqual(self._probe(self._node(system_health={"isSyncing": False, "peers": 0, "shouldHavePeers": True})),
                         "no peers")

    def test_lag_threshold_is_the_callers(self):
        # 5 blocks behind: fine to stay on (20), not yet to return to (2)
        self.assertIsNone(self._probe(self._node(), max_lag_blocks=20))
        self.assertIn("stale", self._probe(self._node(), max_lag_blocks=2))


class TestCollateralTransactionSafety(TestBase):
    """Collateral transactions share one pair of signing keys and one chain connection, so they run one
    at a time; each is journaled so a restart cannot lose track of one; and a transaction that is on
    chain is reported as a success whatever happens to the validator's own records afterwards."""

    HOTKEY = "5HK"

    def setUp(self):
        import tempfile
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.addCleanup(self._reset_write_state)
        self._reset_write_state()

    @staticmethod
    def _reset_write_state():
        from vali_objects.contract.validator_contract_manager import ValidatorContractManager
        ValidatorContractManager._chain_write_active = None

    def _make_manager(self, balance_theta=500.0):
        import os
        import threading
        from unittest.mock import MagicMock
        from vali_objects.contract.validator_contract_manager import ValidatorContractManager

        m = object.__new__(ValidatorContractManager)
        m.is_mothership = True
        m.is_testnet = False
        m.running_unit_tests = True
        m.wallet = MagicMock()
        m.collateral_manager = MagicMock()
        m._collateral_network = MagicMock()
        m._slack_notifier = MagicMock()
        m._entity_collateral_client = MagicMock()
        m._set_miner_account_size = MagicMock(return_value=True)
        m.get_miner_collateral_balance = MagicMock(return_value=balance_theta)
        m._journal_path = os.path.join(self._tmp.name, "collateral_operations.jsonl")
        m._chain_read_lock = threading.Lock()
        m._chain_read_failures = {}
        return m

    def _journal_events(self, m):
        import json
        import os
        if not os.path.exists(m._journal_path):
            return []
        with open(m._journal_path, encoding="utf-8") as f:
            return [json.loads(line) for line in f]

    def _stub_deposit(self, m, deposited_rao=5 * 10 ** 9):
        from unittest.mock import MagicMock
        extrinsic = MagicMock()
        extrinsic.value = {"address": "5COLD", "call": {"call_args": [
            {"name": "hotkey", "value": self.HOTKEY}, {"name": "alpha_amount", "value": deposited_rao}]}}
        extrinsic.extrinsic_hash = b"\x01\x02"
        m.collateral_manager.decode_extrinsic.return_value = extrinsic
        m.collateral_manager.deposit.return_value = MagicMock(rao=deposited_rao)

    def test_transactions_never_overlap(self):
        """A slash, a force deposit and a second slash from three threads reach the SDK one at a time."""
        import threading
        from unittest.mock import patch

        m = self._make_manager()
        in_flight, peak, guard = [0], [0], threading.Lock()

        def sdk_call(*args, **kwargs):
            with guard:
                in_flight[0] += 1
                peak[0] = max(peak[0], in_flight[0])
            time.sleep(0.05)
            with guard:
                in_flight[0] -= 1

        m.collateral_manager.slash.side_effect = sdk_call
        m.collateral_manager.burn.side_effect = sdk_call
        m.collateral_manager.force_deposit.side_effect = sdk_call
        with patch.object(ValiUtils, "get_secret", return_value="secret"):
            threads = [threading.Thread(target=m.slash_miner_collateral, args=(self.HOTKEY, 10.0)),
                       threading.Thread(target=m.force_deposit, args=(5.0, self.HOTKEY)),
                       threading.Thread(target=m.slash_miner_collateral, args=("5OTHER", 10.0))]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=10)
        self.assertEqual(m.collateral_manager.slash.call_count, 2)
        self.assertEqual(m.collateral_manager.force_deposit.call_count, 1)
        self.assertEqual(peak[0], 1)

    def test_busy_signer_fails_before_anything_is_sent(self):
        """When the transaction ahead does not finish in time, the next one gives up having sent nothing."""
        import threading
        from unittest.mock import patch
        from vali_objects.contract.validator_contract_manager import ValidatorContractManager

        m = self._make_manager()
        m.CHAIN_WRITE_LOCK_TIMEOUT_S = 0.05
        holding, release = threading.Event(), threading.Event()

        def hold():
            with m._chain_write("withdraw", "5BUSY"):
                holding.set()
                release.wait(timeout=10)

        holder = threading.Thread(target=hold)
        holder.start()
        try:
            self.assertTrue(holding.wait(timeout=5))
            with patch.object(ValiUtils, "get_secret", return_value="secret"):
                self.assertFalse(m.slash_miner_collateral(self.HOTKEY, 10.0))
                self._stub_deposit(m)
                result = m.process_deposit_request("00")
            self.assertFalse(result["successfully_processed"])
            self.assertIn("still in progress", result["error_message"])
        finally:
            release.set()
            holder.join(timeout=5)
        m.collateral_manager.slash.assert_not_called()
        m.collateral_manager.deposit.assert_not_called()
        m.get_miner_collateral_balance.assert_not_called()
        self.assertEqual(self._journal_events(m), [])
        self.assertIsNone(ValidatorContractManager._chain_write_active)

    def test_slash_reads_balance_under_the_signing_lock(self):
        """Every balance read of a mothership slash, the one it caps against and the ones confirming it, happens
        while it holds the signing lock."""
        from unittest.mock import MagicMock, patch
        from vali_objects.contract.validator_contract_manager import ValidatorContractManager

        m = self._make_manager()
        m.SLASH_CONFIRM_INTERVAL_S = 0
        under_lock = []

        def balance(_hotkey):
            under_lock.append(ValidatorContractManager._chain_write_active is not None)
            return 500.0

        m.get_miner_collateral_balance = MagicMock(side_effect=balance)
        m.collateral_manager.slash.side_effect = RuntimeError("execution reverted")
        with patch.object(ValiUtils, "get_secret", return_value="secret"):
            self.assertFalse(m.slash_miner_collateral(self.HOTKEY, 10.0))
        self.assertEqual(len(under_lock), 1 + m.SLASH_CONFIRM_ATTEMPTS)
        self.assertTrue(all(under_lock))

    def test_failure_returned_from_inside_the_lock_is_not_a_chain_success(self):
        """A deposit whose extrinsic does not decode and a slash that did not land both return from inside
        _chain_write; neither may advance the health check's last chain success."""
        from unittest.mock import MagicMock, patch
        from vali_objects.contract.validator_contract_manager import ValidatorContractManager

        self.addCleanup(setattr, ValidatorContractManager, "_last_chain_success_ms", None)
        ValidatorContractManager._last_chain_success_ms = 1
        m = self._make_manager()
        m.SLASH_CONFIRM_INTERVAL_S = 0
        m.collateral_manager.decode_extrinsic.side_effect = ValueError("bad extrinsic")
        m.get_miner_collateral_balance = MagicMock(side_effect=[500.0] + [None] * m.SLASH_CONFIRM_ATTEMPTS)
        m.collateral_manager.slash.side_effect = RuntimeError("execution reverted")
        with patch.object(ValiUtils, "get_secret", return_value="secret"):
            self.assertFalse(m.process_deposit_request("00")["successfully_processed"])
            self.assertFalse(m.slash_miner_collateral(self.HOTKEY, 10.0))
        self.assertEqual(ValidatorContractManager._last_chain_success_ms, 1)
        self.assertEqual(m.health_check()["last_chain_success_ms"], 1)

    def test_landed_slash_is_a_chain_success(self):
        from unittest.mock import patch
        from vali_objects.contract.validator_contract_manager import ValidatorContractManager

        self.addCleanup(setattr, ValidatorContractManager, "_last_chain_success_ms", None)
        ValidatorContractManager._last_chain_success_ms = 1
        m = self._make_manager()
        with patch.object(ValiUtils, "get_secret", return_value="secret"):
            self.assertTrue(m.slash_miner_collateral(self.HOTKEY, 10.0))
        self.assertGreater(ValidatorContractManager._last_chain_success_ms, 1)

    def _slash_behind_held_lock(self, m, balance, change_while_waiting, slash_amount):
        """Run a slash while another transaction holds the signing lock, apply change_while_waiting to the
        balance once the slash is waiting, then release the lock. Returns the slash's result."""
        import threading
        from unittest.mock import patch

        holding, release, result = threading.Event(), threading.Event(), []

        def hold():
            with m._chain_write("withdraw", "5OTHER"):
                holding.set()
                release.wait(timeout=10)

        holder = threading.Thread(target=hold)
        holder.start()
        self.assertTrue(holding.wait(timeout=5))
        with patch.object(ValiUtils, "get_secret", return_value="secret"):
            slasher = threading.Thread(
                target=lambda: result.append(m.slash_miner_collateral(self.HOTKEY, slash_amount)))
            slasher.start()
            time.sleep(0.2)  # the slash is now waiting for the lock
            change_while_waiting(balance)
            release.set()
            holder.join(timeout=5)
            slasher.join(timeout=10)
        self.assertEqual(len(result), 1)
        return result[0]

    def test_withdrawal_during_lock_wait_does_not_make_a_failed_slash_look_landed(self):
        """A withdrawal that lands while the slash waits drops the balance; a slash that then fails must report
        failure (and be retried), not read the withdrawal as the slash having landed."""
        from unittest.mock import MagicMock

        m = self._make_manager()
        m.SLASH_CONFIRM_INTERVAL_S = 0
        balance = [100.0]
        m.get_miner_collateral_balance = MagicMock(side_effect=lambda _hk: balance[0])
        m.collateral_manager.slash.side_effect = RuntimeError("execution reverted")

        def withdrawal_lands(b):
            b[0] = 50.0

        self.assertFalse(self._slash_behind_held_lock(m, balance, withdrawal_lands, 30.0))
        self.assertEqual(m.collateral_manager.slash.call_args.kwargs["amount"], int(30.0 * 10 ** 9))
        m.collateral_manager.burn.assert_not_called()
        self.assertEqual([e["event"] for e in self._journal_events(m)], ["started", "failed"])

    def test_deposit_during_lock_wait_does_not_make_a_landed_slash_look_failed(self):
        """A deposit that lands while the slash waits raises the balance; a slash that is mined but whose receipt
        fails must still report success, so it is not charged a second time."""
        from unittest.mock import MagicMock

        m = self._make_manager()
        m.SLASH_CONFIRM_INTERVAL_S = 0
        balance = [100.0]
        m.get_miner_collateral_balance = MagicMock(side_effect=lambda _hk: balance[0])

        def slash_mined_receipt_lost(**kwargs):
            balance[0] -= kwargs["amount"] / 10 ** 9
            raise RuntimeError("429 Too Many Requests")

        m.collateral_manager.slash.side_effect = slash_mined_receipt_lost

        def deposit_lands(b):
            b[0] = 150.0

        self.assertTrue(self._slash_behind_held_lock(m, balance, deposit_lands, 30.0))
        self.assertAlmostEqual(balance[0], 120.0)
        m.collateral_manager.slash.assert_called_once()
        m.collateral_manager.burn.assert_called_once()
        self.assertEqual([e["event"] for e in self._journal_events(m)],
                         ["started", "succeeded", "started", "succeeded"])

    def test_deposit_on_chain_is_a_success_when_bookkeeping_fails(self):
        """The account size refresh and the entity cache run after the deposit landed: their failure is logged,
        not handed to the miner as a failed deposit to retry."""
        from unittest.mock import patch

        m = self._make_manager()
        self._stub_deposit(m)
        m._set_miner_account_size.side_effect = RuntimeError("MinerAccountServer timed out")
        m._entity_collateral_client.offset_collateral_cache.side_effect = RuntimeError("EntityCollateralServer down")
        with patch.object(ValiUtils, "get_secret", return_value="secret"):
            result = m.process_deposit_request("00")
        self.assertTrue(result["successfully_processed"], result)
        events = self._journal_events(m)
        self.assertEqual([e["event"] for e in events], ["started", "succeeded"])
        self.assertEqual(events[0]["hotkey"], self.HOTKEY)
        self.assertEqual(events[0]["extrinsic_hash"], "0x0102")

    def test_failed_deposit_is_journaled_and_reported(self):
        from unittest.mock import patch

        m = self._make_manager()
        self._stub_deposit(m)
        m.collateral_manager.deposit.side_effect = RuntimeError("Failed to deposit into the EVM contract")
        with patch.object(ValiUtils, "get_secret", return_value="secret"):
            result = m.process_deposit_request("00")
        self.assertFalse(result["successfully_processed"])
        self.assertEqual([e["event"] for e in self._journal_events(m)], ["started", "failed"])
        m._slack_notifier.send_message.assert_not_called()

    def test_critical_error_alerts_an_operator(self):
        """A CriticalError means the SDK could neither finish nor revert: funds may be in limbo."""
        from unittest.mock import patch
        from collateral_sdk.errors import CriticalError

        m = self._make_manager()
        self._stub_deposit(m)
        m.collateral_manager.deposit.side_effect = CriticalError("Failed to revert the stake transfer")
        with patch.object(ValiUtils, "get_secret", return_value="secret"):
            result = m.process_deposit_request("00")
        self.assertFalse(result["successfully_processed"])
        self.assertEqual([e["event"] for e in self._journal_events(m)], ["started", "critical"])
        m._slack_notifier.send_message.assert_called_once()
        self.assertIn("manual reconciliation", m._slack_notifier.send_message.call_args.args[0])

    def test_transaction_cut_short_by_a_restart_is_reported_once(self):
        m = self._make_manager()
        m._journal("op-done", "deposit", "started", self.HOTKEY, amount_theta=5.0)
        m._journal("op-done", "deposit", "succeeded", self.HOTKEY, amount_theta=5.0)
        m._journal("op-cut", "withdraw", "started", "5CUT", amount_theta=7.0, coldkey="5COLD")

        self.assertEqual([r["op_id"] for r in m._unfinished_operations()], ["op-cut"])
        m._report_unfinished_operations()
        m._slack_notifier.send_message.assert_called_once()
        message = m._slack_notifier.send_message.call_args.args[0]
        self.assertIn("5CUT", message)
        self.assertIn("op-cut", message)
        self.assertNotIn("op-done", message)

        # The next startup has nothing left to report
        m._report_unfinished_operations()
        m._slack_notifier.send_message.assert_called_once()

    def test_large_journal_rotates_after_its_unfinished_transactions_are_reported(self):
        import os
        m = self._make_manager()
        m.JOURNAL_ROTATE_BYTES = 1
        m._journal("op-cut", "withdraw", "started", "5CUT", amount_theta=7.0)

        self.assertTrue(m._report_unfinished_operations())
        m._rotate_journal()
        self.assertIn("op-cut", m._slack_notifier.send_message.call_args.args[0])
        self.assertFalse(os.path.exists(m._journal_path))
        self.assertTrue(os.path.exists(m._journal_path + ".1"))

        # Older files shift down and the oldest beyond the limit is dropped
        for i in range(m.JOURNAL_KEEP_ROTATED + 1):
            m._journal(f"op-{i}", "deposit", "succeeded", self.HOTKEY)
            m._rotate_journal()
        rotated = sorted(p for p in os.listdir(self._tmp.name) if p.startswith("collateral_operations.jsonl."))
        self.assertEqual(len(rotated), m.JOURNAL_KEEP_ROTATED)
        with open(m._journal_path + ".1", encoding="utf-8") as f:
            self.assertIn(f"op-{m.JOURNAL_KEEP_ROTATED}", f.read())

    def test_small_journal_is_not_rotated(self):
        import os
        m = self._make_manager()
        m._journal("op", "deposit", "succeeded", self.HOTKEY)
        m._rotate_journal()
        self.assertTrue(os.path.exists(m._journal_path))
        self.assertFalse(os.path.exists(m._journal_path + ".1"))

    def test_journal_that_cannot_be_checked_is_reported_as_such(self):
        from unittest.mock import patch
        m = self._make_manager()
        with patch.object(m, "_unfinished_operations", side_effect=OSError("disk")):
            self.assertFalse(m._report_unfinished_operations())

    def test_stuck_alert_goes_out_before_waiters_give_up(self):
        from vali_objects.contract.validator_contract_manager import ValidatorContractManager as V
        self.assertLessEqual(V.CHAIN_WRITE_STUCK_S + V.CHAIN_WRITE_MONITOR_INTERVAL_S, V.CHAIN_WRITE_LOCK_TIMEOUT_S)

    def test_no_journal_in_unit_test_mode_without_a_path(self):
        m = self._make_manager()
        m._journal_path = None
        m._journal("op", "deposit", "started", self.HOTKEY)
        self.assertEqual(m._unfinished_operations(), [])

    def test_balance_read_retries_any_transient_error(self):
        """A timeout or dropped connection is retried like a 429; a bad address is not."""
        from unittest.mock import patch
        from vali_objects.contract.validator_contract_manager import ValidatorContractManager

        m = self._make_manager()
        del m.get_miner_collateral_balance  # use the real method
        m.running_unit_tests = False
        m.collateral_manager.balance_of.side_effect = [ConnectionError("connection reset"),
                                                       TimeoutError("read timed out"), 5 * 10 ** 9]
        with patch("vali_objects.contract.validator_contract_manager.time.sleep") as sleep:
            self.assertEqual(ValidatorContractManager.get_miner_collateral_balance(m, self.HOTKEY), 5.0)
        self.assertEqual(sleep.call_count, 2)

        m.collateral_manager.balance_of.reset_mock()
        m.collateral_manager.balance_of.side_effect = ValueError("Invalid SS58 address: nope")
        with patch("vali_objects.contract.validator_contract_manager.time.sleep") as sleep:
            self.assertIsNone(ValidatorContractManager.get_miner_collateral_balance(m, "nope"))
        self.assertEqual(m.collateral_manager.balance_of.call_count, 1)
        sleep.assert_not_called()

    def test_health_check_reports_a_stuck_transaction(self):
        from vali_objects.contract.validator_contract_manager import ValidatorContractManager

        m = self._make_manager()
        self.assertEqual(m.health_check()["status"], "ok")
        self.assertIsNone(m.health_check()["chain_write_in_flight"])

        ValidatorContractManager._chain_write_active = {
            "operation": "deposit", "hotkey": self.HOTKEY, "alerted": False,
            "started_s": time.time() - m.CHAIN_WRITE_STUCK_S - 5}
        health = m.health_check()
        self.assertEqual(health["status"], "degraded")
        self.assertEqual(health["chain_write_in_flight"], "deposit")
        self.assertEqual(health["chain_write_hotkey"], self.HOTKEY)

    def test_ownership_query_uses_its_own_connection(self):
        """The ownership lookup never touches the SDK's websocket, which belongs to the signing lock."""
        from unittest.mock import MagicMock

        m = self._make_manager()
        api = MagicMock()
        api.queries.query_subtensor.return_value = "5COLD"
        m._open_ownership_subtensor = MagicMock(return_value=api)
        self.assertEqual(m._query_owner_on_chain(self.HOTKEY), "5COLD")
        api.close.assert_called_once()
        m.collateral_manager.subtensor_api.queries.query_subtensor.assert_not_called()
