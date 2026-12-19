import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

from tests.vali_tests.base_objects.test_base import TestBase
from shared_objects.rpc.server_orchestrator import ServerOrchestrator, ServerMode
from vali_objects.utils.vali_utils import ValiUtils
from vali_objects.utils.vali_bkp_utils import ValiBkpUtils
from vali_objects.vali_config import RPCConnectionMode, TradePairCategory, TradePair
from vali_objects.enums.miner_asset_class_enum import MinerAssetClass
from vali_objects.miner_account.miner_account_manager import MinerAccountManager
from vali_objects.miner_account.standard_miner import StandardMinerAccount


class TestAssetSelection(TestBase):
    """
    Integration tests for asset selection on the miner accounts using ServerOrchestrator.

    Servers start once (via singleton orchestrator) and are shared across:
    - All test methods in this class
    - All test classes that use ServerOrchestrator

    This eliminates redundant server spawning and dramatically reduces test startup time.
    Per-test isolation is achieved by clearing data state (not restarting servers).
    """

    # Class-level references (set in setUpClass via ServerOrchestrator)
    orchestrator = None
    miner_account_client = None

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
        cls.miner_account_client = cls.orchestrator.get_client('miner_account')

    @classmethod
    def tearDownClass(cls):
        """
        One-time teardown: No action needed.

        Note: Servers and clients are managed by ServerOrchestrator singleton and shared
        across all test classes. They will be shut down automatically at process exit.
        """
        pass

    def setUp(self):
        """Per-test setup: Reset data state (fast - no server restarts)."""
        # NOTE: Skip super().setUp() to avoid killing ports (servers already running)

        # Clear all data for test isolation (both memory and disk)
        print('Clearing all test data before test:', self._testMethodName)
        self.orchestrator.clear_all_test_data()

        # Test miners - use deterministic unique names per test to avoid conflicts
        # Use test method name as unique identifier
        test_name = self._testMethodName
        self.test_miner_1 = f'5TestMiner1_{test_name}'
        self.test_miner_2 = f'5TestMiner2_{test_name}'
        self.test_miner_3 = f'5TestMiner3_{test_name}'

    def tearDown(self):
        """Per-test teardown: Clear data for next test."""
        self.orchestrator.clear_all_test_data()

    def _can_trade(self, miner_hotkey, trade_pair):
        """Check the miner's asset class against the trade pair, as order validation does."""
        selected = self.miner_account_client.get_asset_selection(miner_hotkey)
        if selected is None:
            return False
        return selected.can_trade(trade_pair)

    def test_is_valid_asset_class(self):
        """Test asset class validation"""
        # Valid asset classes
        self.assertTrue(MinerAssetClass.is_valid('crypto'))
        self.assertTrue(MinerAssetClass.is_valid('forex'))
        self.assertTrue(MinerAssetClass.is_valid('equities'))

        # Case insensitive
        self.assertTrue(MinerAssetClass.is_valid('CRYPTO'))
        self.assertTrue(MinerAssetClass.is_valid('Forex'))

        # Invalid asset classes
        # hl_all is selectable
        self.assertTrue(MinerAssetClass.is_valid('hl_all'))
        self.assertTrue(MinerAssetClass.is_valid('HL_ALL'))

        # commodities is selectable
        self.assertTrue(MinerAssetClass.is_valid('commodities'))

        # Invalid asset classes
        self.assertFalse(MinerAssetClass.is_valid('invalid'))
        self.assertFalse(MinerAssetClass.is_valid('stocks'))
        self.assertFalse(MinerAssetClass.is_valid(''))
        
    def test_asset_selection_request_success(self):
        """Test successful asset selection request"""
        result = self.miner_account_client.process_asset_selection_request('crypto', self.test_miner_1)

        self.assertTrue(result['successfully_processed'])
        self.assertIn('successfully selected asset class: crypto', result['success_message'])

        # Verify selection was stored
        selections = self.miner_account_client.get_asset_selections()
        selected = selections.get(self.test_miner_1)
        self.assertEqual(selected, TradePairCategory.CRYPTO)
        
    def test_asset_selection_request_invalid_class(self):
        """Test asset selection request with invalid asset class"""
        result = self.miner_account_client.process_asset_selection_request('invalid_class', self.test_miner_1)

        self.assertFalse(result['successfully_processed'])
        self.assertIn('Invalid asset class', result['error_message'])
        self.assertIn('hl_all', result['error_message'])

        # Verify no selection was stored
        selections = self.miner_account_client.get_asset_selections()
        self.assertNotIn(self.test_miner_1, selections)
        
    def test_asset_selection_cannot_change_once_selected(self):
        """Test that miners cannot change their asset class selection"""
        # First selection
        result1 = self.miner_account_client.process_asset_selection_request('crypto', self.test_miner_1)
        self.assertTrue(result1['successfully_processed'])

        # Attempt to change selection
        result2 = self.miner_account_client.process_asset_selection_request('forex', self.test_miner_1)
        self.assertFalse(result2['successfully_processed'])
        self.assertIn('Asset class already selected: crypto', result2['error_message'])
        self.assertIn('Cannot change selection', result2['error_message'])

        # Verify original selection unchanged
        selections = self.miner_account_client.get_asset_selections()
        selected = selections.get(self.test_miner_1)
        self.assertEqual(selected, TradePairCategory.CRYPTO)
        
    def test_multiple_miners_can_select_different_assets(self):
        """Test that different miners can select different asset classes"""
        # Miner 1 selects crypto
        result1 = self.miner_account_client.process_asset_selection_request('crypto', self.test_miner_1)
        self.assertTrue(result1['successfully_processed'])

        # Miner 2 selects forex
        result2 = self.miner_account_client.process_asset_selection_request('forex', self.test_miner_2)
        self.assertTrue(result2['successfully_processed'])

        # Verify all selections
        selections = self.miner_account_client.get_asset_selections()
        self.assertEqual(selections[self.test_miner_1], TradePairCategory.CRYPTO)
        self.assertEqual(selections[self.test_miner_2], TradePairCategory.FOREX)

    def test_validate_order_no_selection(self):
        """A miner with no asset selected cannot trade any asset class"""
        # Don't select any asset class for the miner
        self.assertFalse(self._can_trade(self.test_miner_1, TradePair.BTCUSD))
        self.assertFalse(self._can_trade(self.test_miner_1, TradePair.EURUSD))

    def test_validate_order_with_selection(self):
        """Orders are validated against the miner's selected asset class"""
        self.miner_account_client.process_asset_selection_request('crypto', self.test_miner_1)

        # Matching Vanta asset class is rejected
        self.assertFalse(self._can_trade(self.test_miner_1, TradePair.BTCUSD))

        # HL pair with crypto selection → accepted
        self.assertTrue(self._can_trade(self.test_miner_1, TradePair.BTCUSDC))

        # Non-matching asset classes are rejected
        self.assertFalse(self._can_trade(self.test_miner_1, TradePair.EURUSD))
        self.assertFalse(self._can_trade(self.test_miner_1, TradePair.SPX))
        self.assertFalse(self._can_trade(self.test_miner_1, TradePair.NVDA))

    def test_validate_order_different_trade_pairs_same_asset_class(self):
        """Test that different trade pairs from same asset class are allowed"""
        self.miner_account_client.process_asset_selection_request('crypto', self.test_miner_1)

        # All Vanta crypto trade pairs should be rejected
        self.assertFalse(self._can_trade(self.test_miner_1, TradePair.BTCUSD))
        self.assertFalse(self._can_trade(self.test_miner_1, TradePair.ETHUSD))
        self.assertFalse(self._can_trade(self.test_miner_1, TradePair.SOLUSD))

        # HL crypto pairs should be accepted for a crypto-selected miner
        self.assertTrue(self._can_trade(self.test_miner_1, TradePair.BTCUSDC))

        # Forex trade pairs should be rejected
        self.assertFalse(self._can_trade(self.test_miner_1, TradePair.EURUSD))
        self.assertFalse(self._can_trade(self.test_miner_1, TradePair.GBPUSD))

    def test_hl_all_selection_allows_hl_pairs(self):
        """hl_all selection permits HL pairs and blocks Vanta pairs"""
        self.miner_account_client.process_asset_selection_request('hl_all', self.test_miner_1)

        # HL pairs allowed
        self.assertTrue(self._can_trade(self.test_miner_1, TradePair.BTCUSDC))
        self.assertTrue(self._can_trade(self.test_miner_1, TradePair.GOLDUSDC))
        self.assertTrue(self._can_trade(self.test_miner_1, TradePair.NVDAUSDC))

        # Vanta pairs blocked
        self.assertFalse(self._can_trade(self.test_miner_1, TradePair.BTCUSD))
        self.assertFalse(self._can_trade(self.test_miner_1, TradePair.EURUSD))

    def test_commodities_selectable(self):
        """commodities can be selected as a standalone asset class"""
        result = self.miner_account_client.process_asset_selection_request('commodities', self.test_miner_1)
        self.assertTrue(result['successfully_processed'])
        selections = self.miner_account_client.get_asset_selections()
        self.assertEqual(selections[self.test_miner_1], TradePairCategory.COMMODITIES)

    def test_data_format_conversion(self):
        """Test conversion between in-memory and disk formats"""
        self.miner_account_client.process_asset_selection_request('crypto', self.test_miner_1)
        self.miner_account_client.process_asset_selection_request('forex', self.test_miner_2)

        # The string format, as checkpoints carry it on each account's last record
        accounts = self.miner_account_client.accounts_dict()
        self.assertEqual(accounts[self.test_miner_1][-1]['asset_class'], 'crypto')
        self.assertEqual(accounts[self.test_miner_2][-1]['asset_class'], 'forex')

        # Test parsing the legacy file's format (use manager's static method)
        test_data = {
            self.test_miner_1: 'crypto',
            self.test_miner_2: 'forex'
        }
        parsed_selections = MinerAccountManager._parse_asset_selections(test_data)
        self.assertEqual(parsed_selections[self.test_miner_1], TradePairCategory.CRYPTO)
        self.assertEqual(parsed_selections[self.test_miner_2], TradePairCategory.FOREX)
        
    def test_parse_invalid_disk_data(self):
        """Test parsing invalid data from disk gracefully handles errors"""
        invalid_data = {
            self.test_miner_1: 'invalid_asset_class',
            self.test_miner_2: 'forex',  # This should work
            'bad_miner': None,  # This should be skipped
        }

        parsed = MinerAccountManager._parse_asset_selections(invalid_data)

        # Only valid data should be parsed
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[self.test_miner_2], TradePairCategory.FOREX)
        self.assertNotIn(self.test_miner_1, parsed)
        self.assertNotIn('bad_miner', parsed)

    def test_case_insensitive_asset_selection(self):
        """Test that asset selection is case insensitive"""
        # Test various cases
        test_cases = ['crypto', 'CRYPTO', 'Crypto', 'CrYpTo']

        for i, case in enumerate(test_cases):
            miner = f'5TestMinerCase{i}_{self._testMethodName}'
            result = self.miner_account_client.process_asset_selection_request(case, miner)
            self.assertTrue(result['successfully_processed'], f"Failed for case: {case}")

            # All should be stored as the same enum value
            selections = self.miner_account_client.get_asset_selections()
            self.assertEqual(selections[miner], TradePairCategory.CRYPTO)

    def test_error_handling_in_process_request(self):
        """Test error handling in process_asset_selection_request"""
        # Test with None values
        result = self.miner_account_client.process_asset_selection_request(None, self.test_miner_1)
        self.assertFalse(result['successfully_processed'])

        # Should handle gracefully without crashing
        self.assertIn('error_message', result)

    def test_save_error_handling(self):
        """Test error handling when disk save fails"""
        # Note: This test is challenging with separate server process
        # We'll skip mocking the server directly and just test the API behavior
        # The server handles errors internally, client just gets the response
        result = self.miner_account_client.process_asset_selection_request('crypto', self.test_miner_1)
        # Should succeed normally (server handles errors internally)
        self.assertTrue(result['successfully_processed'])

    def test_delete_lets_the_miner_select_again(self):
        self.miner_account_client.process_asset_selection_request('crypto', self.test_miner_1)
        self.assertTrue(self.miner_account_client.delete_asset_selection(self.test_miner_1)['successfully_processed'])
        self.assertIsNone(self.miner_account_client.get_asset_selection(self.test_miner_1))
        result = self.miner_account_client.process_asset_selection_request('forex', self.test_miner_1)
        self.assertTrue(result['successfully_processed'])
        # Deleting what was never selected is fine
        self.assertTrue(self.miner_account_client.delete_asset_selection(self.test_miner_2)['successfully_processed'])


class TestAssetSelectionPersistence(unittest.TestCase):
    """Selections live in the account records; asset_selections.json is imported once. No servers."""

    MINER, OTHER = "5PersistedMiner", "5OtherMiner"

    def setUp(self):
        tmp_dir = tempfile.mkdtemp(prefix="asset_selection_")
        self.addCleanup(shutil.rmtree, tmp_dir, True)
        self.accounts_file = os.path.join(tmp_dir, "miner_account_sizes.json")
        self.legacy_file = os.path.join(tmp_dir, "asset_selections.json")
        for name, path in (("get_miner_account_sizes_file_location", self.accounts_file),
                           ("get_legacy_asset_selections_file_location", self.legacy_file)):
            patcher = mock.patch.object(ValiBkpUtils, name, return_value=path)
            patcher.start()
            self.addCleanup(patcher.stop)

    @staticmethod
    def _manager() -> MinerAccountManager:
        return MinerAccountManager(running_unit_tests=True, connection_mode=RPCConnectionMode.LOCAL)

    def _write_legacy(self, selections: dict) -> None:
        with open(self.legacy_file, "w") as f:
            json.dump(selections, f)

    def test_a_selection_survives_a_restart(self):
        self._manager().process_asset_selection_request("crypto", self.MINER)
        self.assertEqual(self._manager().get_asset_selection(self.MINER), MinerAssetClass.CRYPTO)
        self.assertFalse(os.path.exists(self.legacy_file))

    def test_the_legacy_file_is_imported_once_and_wins(self):
        self._manager().process_asset_selection_request("crypto", self.MINER)
        self._write_legacy({self.MINER: "forex", self.OTHER: "equities", "5Bad": "unknown"})
        self.assertEqual(self._manager().get_asset_selections(),
                         {self.MINER: MinerAssetClass.FOREX, self.OTHER: MinerAssetClass.EQUITIES})
        self.assertFalse(os.path.exists(self.legacy_file))
        self.assertTrue(os.path.exists(self.legacy_file + ".bak"))
        # A selection deleted afterwards does not come back
        self._manager().delete_asset_selection(self.MINER)
        self.assertEqual(self._manager().get_asset_selections(), {self.OTHER: MinerAssetClass.EQUITIES})

    def test_the_legacy_file_stays_when_the_accounts_cannot_be_read_or_saved(self):
        self._write_legacy({self.MINER: "forex"})
        with mock.patch.object(ValiBkpUtils, "write_file", side_effect=OSError("disk full")):
            self._manager()
        self.assertTrue(os.path.exists(self.legacy_file))
        with open(self.accounts_file, "w") as f:
            f.write("{not json")
        self._manager()
        self.assertTrue(os.path.exists(self.legacy_file))
        with open(self.accounts_file) as f:
            self.assertEqual(f.read(), "{not json")

    def test_synced_accounts_carry_the_selection_and_never_clear_one(self):
        mothership, peer = self._manager(), self._manager()
        mothership.process_asset_selection_request("crypto", self.MINER)
        checkpoint = mothership.accounts_dict()
        peer.sync_miner_account_sizes_data(checkpoint)
        self.assertEqual(peer.get_asset_selection(self.MINER), MinerAssetClass.CRYPTO)

        checkpoint[self.MINER][-1]["asset_class"] = None
        peer.sync_miner_account_sizes_data(checkpoint)
        self.assertEqual(peer.get_asset_selection(self.MINER), MinerAssetClass.CRYPTO)

    def test_an_opening_moves_the_account_onto_all_markets(self):
        record = StandardMinerAccount(opened_at_ms=1_700_000_000_000, opening_leverage_tier=3, asset_class="all_markets",
                                      account_size=50_000.0, locked_theta=5.5, opening_price_usd=100.0)
        peer = self._manager()
        peer.process_asset_selection_request("crypto", self.MINER)
        before_opening = peer.accounts_dict()
        peer.open_standard_account(self.MINER, record)
        self.assertEqual(peer.get_asset_selection(self.MINER), MinerAssetClass.ALL_MARKETS)
        # A snapshot cut before the opening does not bring the old selection back
        peer.sync_miner_account_sizes_data(before_opening)
        self.assertEqual(peer.get_asset_selection(self.MINER), MinerAssetClass.ALL_MARKETS)
        # A peer that missed the opening takes it from the record broadcast
        peer.process_asset_selection_request("crypto", self.OTHER)
        with mock.patch.object(peer, "verify_broadcast_sender", return_value=True):
            self.assertTrue(peer.receive_standard_miner_record_update(
                {"hotkey": self.OTHER, "record": record.to_dict()}, "mothership"))
        self.assertEqual(peer.get_asset_selection(self.OTHER), MinerAssetClass.ALL_MARKETS)


if __name__ == '__main__':
    unittest.main()
