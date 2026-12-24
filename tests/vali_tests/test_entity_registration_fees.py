"""
The registration fee on the mothership path (running_unit_tests=False), which the other entity tests skip: the fee
each role slashes, the whitelist waiver (no balance read, no slash), and a registered entity adding a role, whose
fee must come out of the collateral its subaccounts do not require and is taken off the collateral cache at once.
The contract client and the entity collateral client are mocked.
"""
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from entity_management.entity_manager import EntityManager, EntityData
from shared_objects.rpc.server_orchestrator import ServerOrchestrator, ServerMode
from tests.vali_tests.base_objects.test_base import TestBase
from time_util.time_util import TimeUtil
from vali_objects.enums.entity_role_enum import EntityRole
from vali_objects.utils.vali_utils import ValiUtils
from vali_objects.vali_config import ValiConfig

EM = EntityRole.ENTITY_MINER.value
PEM = EntityRole.PERMISSIONLESS_ENTITY_MINER.value
ENTITY = "entity_fees"
# Distinct fees, so a test can tell which one was slashed
EM_FEE = 1000
PEM_FEE = 750


class TestEntityRegistrationFees(TestBase):

    @classmethod
    def setUpClass(cls):
        cls.orchestrator = ServerOrchestrator.get_instance()
        cls.orchestrator.start_all_servers(mode=ServerMode.TESTING, secrets=ValiUtils.get_secrets(running_unit_tests=True))

    def setUp(self):
        config = SimpleNamespace(netuid=116, wallet=SimpleNamespace(hotkey="test_mothership_hotkey"),
                                 subtensor=SimpleNamespace(network="test"))
        m = EntityManager(running_unit_tests=True, config=config, is_backtesting=True)
        m.is_mothership = True
        m.running_unit_tests = False
        m._contract_client = MagicMock()
        m._contract_client.get_miner_collateral_balance.return_value = 5_000.0
        m._contract_client.slash_miner_collateral.return_value = True
        m._entity_collateral_client = MagicMock()
        m._entity_collateral_client.get_entity_collateral_headroom.return_value = 5_000.0
        m._position_client = MagicMock()
        m._position_client.get_positions_for_one_hotkey.return_value = []
        m._miner_account_client = MagicMock()
        m._miner_account_client.get_standard_account.return_value = None
        m._challenge_period_client = MagicMock()
        m.broadcast_entity_registration = MagicMock()
        self.m = m
        self.contract = m._contract_client
        self.collateral = m._entity_collateral_client
        self.fees = patch.multiple(ValiConfig, ENTITY_REGISTRATION_FEE=EM_FEE,
                                   PERMISSIONLESS_ENTITY_MINER_REGISTRATION_FEE=PEM_FEE)
        self.fees.start()

    def tearDown(self):
        self.fees.stop()

    def _registered_entity(self, role=EM):
        self.m.entities[ENTITY] = EntityData(entity_hotkey=ENTITY, registered_at_ms=TimeUtil.now_in_millis(), roles=[role])

    # ==================== The fee each role slashes ====================

    def test_each_role_slashes_its_own_fee(self):
        for role, take, fee in ((EM, None, EM_FEE), (PEM, 0.2, PEM_FEE)):
            with self.subTest(role=role):
                self.m.entities.clear()
                self.contract.reset_mock()
                self.collateral.reset_mock()
                success, message = self.m.register_entity(ENTITY, role=role, pem_take=take)
                self.assertTrue(success, message)
                self.contract.slash_miner_collateral.assert_called_once_with(ENTITY, fee, in_full=True)
                # Reserved from the balance just read, which creates the cache entry for an entity not cached yet
                self.collateral.offset_collateral_cache.assert_called_once_with(ENTITY, -fee, balance_if_missing=5_000.0)
                # A new entity has no subaccounts, so only the on-chain balance is read
                self.collateral.get_entity_collateral_headroom.assert_not_called()
                self.assertIn(f"{fee} theta registration fee slashed", message)

    def test_too_little_on_chain_collateral_is_refused_without_a_slash(self):
        self.contract.get_miner_collateral_balance.return_value = PEM_FEE - 1
        success, message = self.m.register_entity(ENTITY, role=PEM, pem_take=0.2)
        self.assertFalse(success)
        self.assertIn("Insufficient collateral", message)
        self.contract.slash_miner_collateral.assert_not_called()
        self.assertNotIn(ENTITY, self.m.entities)

    def test_an_unreadable_balance_is_refused_without_a_slash(self):
        self.contract.get_miner_collateral_balance.return_value = None
        success, message = self.m.register_entity(ENTITY, role=PEM, pem_take=0.2)
        self.assertFalse(success)
        self.assertIn("Unable to verify", message)
        self.contract.slash_miner_collateral.assert_not_called()

    # ==================== The whitelist waiver ====================

    def test_a_whitelisted_role_reads_no_balance_and_slashes_nothing(self):
        self.m.entity_whitelist[ENTITY] = {"roles": [PEM], "note": None, "added_at_ms": 1}
        self.contract.get_miner_collateral_balance.return_value = 0.0
        success, message = self.m.register_entity(ENTITY, role=PEM, pem_take=0.2)
        self.assertTrue(success, message)
        self.assertIn("waived", message)
        self.contract.get_miner_collateral_balance.assert_not_called()
        self.contract.slash_miner_collateral.assert_not_called()
        self.collateral.offset_collateral_cache.assert_not_called()
        self.assertEqual(self.m.entities[ENTITY].fee_waived_roles, [PEM])

    def test_a_role_not_on_the_whitelist_entry_pays(self):
        self.m.entity_whitelist[ENTITY] = {"roles": [PEM], "note": None, "added_at_ms": 1}
        success, message = self.m.register_entity(ENTITY, role=EM)
        self.assertTrue(success, message)
        self.contract.slash_miner_collateral.assert_called_once_with(ENTITY, EM_FEE, in_full=True)
        self.assertEqual(self.m.entities[ENTITY].fee_waived_roles, [])

    # ==================== A registered entity adding a role ====================

    def test_adding_a_role_is_paid_from_collateral_the_subaccounts_do_not_require(self):
        self._registered_entity()
        self.collateral.get_entity_collateral_headroom.return_value = PEM_FEE
        success, message = self.m.register_entity(ENTITY, role=PEM, pem_take=0.2)
        self.assertTrue(success, message)
        self.collateral.get_entity_collateral_headroom.assert_called_once_with(ENTITY)
        self.contract.slash_miner_collateral.assert_called_once_with(ENTITY, PEM_FEE, in_full=True)
        self.collateral.offset_collateral_cache.assert_called_once_with(ENTITY, -PEM_FEE, balance_if_missing=5_000.0)
        self.assertEqual(self.m.entities[ENTITY].roles, [EM, PEM])

    def test_collateral_the_subaccounts_require_cannot_pay_the_fee(self):
        # 5,000 theta on chain, but only 400 beyond what the subaccounts require
        self._registered_entity()
        self.collateral.get_entity_collateral_headroom.return_value = 400.0
        success, message = self.m.register_entity(ENTITY, role=PEM, pem_take=0.2)
        self.assertFalse(success)
        self.assertIn("beyond what your subaccounts require", message)
        self.contract.slash_miner_collateral.assert_not_called()
        self.collateral.offset_collateral_cache.assert_not_called()
        self.assertEqual(self.m.entities[ENTITY].roles, [EM])

    def test_an_uncached_entity_is_measured_from_its_on_chain_balance(self):
        # Registered since the last cache refresh: no cache entry, so the balance just read less the subaccounts'
        # requirement decides, instead of refusing until the refresh
        self._registered_entity()
        self.collateral.get_entity_collateral_headroom.return_value = None
        self.collateral.compute_entity_required_collateral.return_value = 5_000.0 - PEM_FEE + 1
        success, message = self.m.register_entity(ENTITY, role=PEM, pem_take=0.2)
        self.assertFalse(success)
        self.assertIn("beyond what your subaccounts require", message)
        self.contract.slash_miner_collateral.assert_not_called()

        self.collateral.compute_entity_required_collateral.return_value = 5_000.0 - PEM_FEE
        success, message = self.m.register_entity(ENTITY, role=PEM, pem_take=0.2)
        self.assertTrue(success, message)

    def test_the_fee_is_reserved_before_the_slash(self):
        calls = []
        self.collateral.offset_collateral_cache.side_effect = lambda *a, **k: calls.append(("reserve", a, k))
        self.contract.slash_miner_collateral.side_effect = lambda *a, **k: calls.append(("slash", a, k)) or True
        self.assertTrue(self.m.register_entity(ENTITY, role=PEM, pem_take=0.2)[0])
        self.assertEqual([c[0] for c in calls], ["reserve", "slash"])

    def test_a_failed_slash_refunds_the_reservation(self):
        for failure in (False, ConnectionError("chain down")):
            with self.subTest(failure=failure):
                self.m.entities.clear()
                self.collateral.reset_mock()
                if isinstance(failure, Exception):
                    self.contract.slash_miner_collateral.side_effect = failure
                else:
                    self.contract.slash_miner_collateral.side_effect = None
                    self.contract.slash_miner_collateral.return_value = failure
                success, _ = self.m.register_entity(ENTITY, role=PEM, pem_take=0.2)
                self.assertFalse(success)
                self.assertEqual(self.collateral.offset_collateral_cache.call_args_list[-1].args, (ENTITY, PEM_FEE))
                self.assertNotIn(ENTITY, self.m.entities)

    def test_a_whitelisted_role_added_to_a_registered_entity_reads_no_headroom(self):
        self._registered_entity()
        self.m.entity_whitelist[ENTITY] = {"roles": [PEM], "note": None, "added_at_ms": 1}
        success, message = self.m.register_entity(ENTITY, role=PEM, pem_take=0.2)
        self.assertTrue(success, message)
        self.collateral.get_entity_collateral_headroom.assert_not_called()
        self.contract.slash_miner_collateral.assert_not_called()

    def test_a_failed_reservation_does_not_fail_a_paid_registration(self):
        self.collateral.offset_collateral_cache.side_effect = ConnectionError("collateral server down")
        success, message = self.m.register_entity(ENTITY, role=PEM, pem_take=0.2)
        self.assertTrue(success, message)
        self.contract.slash_miner_collateral.assert_called_once()
        self.assertEqual(self.m.entities[ENTITY].roles, [PEM])

    # ==================== An eliminated hotkey ====================

    def _eliminated(self, row=None, error=None):
        self.m._elimination_client = MagicMock()
        if error is not None:
            self.m._elimination_client.get_elimination.side_effect = error
        else:
            self.m._elimination_client.get_elimination.return_value = row

    def test_an_eliminated_hotkey_is_not_sold_the_pem_role(self):
        # Validators refuse the orders an eliminated relay sends, so the fee would buy nothing. Waived or not, new
        # entity or a registered one adding the role, whatever the reason
        cases = (("new", None, "DEREGISTERED"), ("whitelisted", None, "PLAGIARISM"), ("adding the role", EM, "ZOMBIE"))
        for name, existing_role, reason in cases:
            with self.subTest(case=name):
                self.m.entities.clear()
                self.m.entity_whitelist.clear()
                self.contract.reset_mock()
                self.collateral.reset_mock()
                if existing_role:
                    self._registered_entity(existing_role)
                if name == "whitelisted":
                    self.m.entity_whitelist[ENTITY] = {"roles": [PEM], "note": None, "added_at_ms": 1}
                self._eliminated({"hotkey": ENTITY, "reason": reason})
                success, message = self.m.register_entity(ENTITY, role=PEM, pem_take=0.2)
                self.assertFalse(success)
                # Names the reason and the remedies that exist: another hotkey, or the team for a revert
                self.assertIn(f"{ENTITY} has been eliminated ({reason})", message)
                self.assertIn("a hotkey that has not been eliminated", message)
                self.assertIn("contact the team if you believe the elimination is in error", message)
                self.m._elimination_client.get_elimination.assert_called_once_with(ENTITY)
                self.contract.get_miner_collateral_balance.assert_not_called()
                self.contract.slash_miner_collateral.assert_not_called()
                self.collateral.offset_collateral_cache.assert_not_called()
                if existing_role:
                    self.assertEqual(self.m.entities[ENTITY].roles, [existing_role])
                else:
                    self.assertNotIn(ENTITY, self.m.entities)
                self.assertNotIn(ENTITY, self.m._registrations_in_progress)

    def test_unreadable_eliminations_refuse_the_pem_role_without_a_slash(self):
        for error in (ConnectionRefusedError("elimination server down"), TimeoutError("rpc timed out")):
            with self.subTest(error=type(error).__name__):
                self.contract.reset_mock()
                self.collateral.reset_mock()
                self._eliminated(error=error)
                success, message = self.m.register_entity(ENTITY, role=PEM, pem_take=0.2)
                self.assertFalse(success)
                self.assertIn("Unable to check whether the hotkey has been eliminated", message)
                self.contract.get_miner_collateral_balance.assert_not_called()
                self.contract.slash_miner_collateral.assert_not_called()
                self.collateral.offset_collateral_cache.assert_not_called()
                self.assertNotIn(ENTITY, self.m.entities)
                self.assertNotIn(ENTITY, self.m._registrations_in_progress)

    def test_a_hotkey_that_is_not_eliminated_registers_the_pem_role(self):
        self._eliminated(None)
        # Read before the hotkey is reserved, so a slow lookup holds no registration slot
        reserved_during_lookup = []

        def not_eliminated(hotkey):
            reserved_during_lookup.append(hotkey in self.m._registrations_in_progress)
            return None

        self.m._elimination_client.get_elimination.side_effect = not_eliminated
        success, message = self.m.register_entity(ENTITY, role=PEM, pem_take=0.2)
        self.assertTrue(success, message)
        self.m._elimination_client.get_elimination.assert_called_once_with(ENTITY)
        self.assertEqual(reserved_during_lookup, [False])
        self.contract.slash_miner_collateral.assert_called_once_with(ENTITY, PEM_FEE, in_full=True)

    def test_a_retry_of_a_pem_registration_that_went_through_says_already_registered(self):
        # Even with the eliminations unreadable: the entity already holds the role, so they are not read
        self._registered_entity(PEM)
        self._eliminated(error=ConnectionRefusedError("elimination server down"))
        success, message = self.m.register_entity(ENTITY, role=PEM, pem_take=0.2)
        self.assertFalse(success)
        self.assertIn(f"already registered as {PEM}", message)
        self.m._elimination_client.get_elimination.assert_not_called()
        self.contract.slash_miner_collateral.assert_not_called()

    def test_the_entity_miner_role_does_not_read_the_eliminations(self):
        # Only a relay's orders are refused for its own elimination
        self._eliminated({"hotkey": ENTITY, "reason": "DEREGISTERED"})
        success, message = self.m.register_entity(ENTITY, role=EM)
        self.assertTrue(success, message)
        self.m._elimination_client.get_elimination.assert_not_called()


if __name__ == "__main__":
    unittest.main()
