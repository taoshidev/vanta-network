"""
A permissionless entity miner's status: closed at its own request (for good) or blacklisted by an admin (until lifted).
Either way it keeps its role but is no longer active: it frees its entity slot if it holds no other role, and the
change reaches the other validators through the EntityRegistration broadcast and the checkpoint sync, a lifted
blacklist included. The relay refusal and the referral refusal are tested with the order routing and the opening.
"""
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from entity_management.entity_manager import EntityManager
from shared_objects.rpc.server_orchestrator import ServerOrchestrator, ServerMode
from tests.vali_tests.base_objects.test_base import TestBase
from vali_objects.enums.entity_role_enum import EntityRole
from vali_objects.utils.vali_utils import ValiUtils
from vali_objects.vali_config import ValiConfig

EM = EntityRole.ENTITY_MINER.value
PEM = EntityRole.PERMISSIONLESS_ENTITY_MINER.value
PEM_HOTKEY = "pem_status"
OTHER = "entity_other"
NEWCOMER = "entity_newcomer"


def _manager(is_mothership: bool, hotkey: str) -> EntityManager:
    config = SimpleNamespace(netuid=116, wallet=SimpleNamespace(hotkey=hotkey), subtensor=SimpleNamespace(network="test"))
    manager = EntityManager(running_unit_tests=True, config=config, is_backtesting=True)
    manager.is_mothership = is_mothership
    return manager


class TestPemStatus(TestBase):

    @classmethod
    def setUpClass(cls):
        cls.orchestrator = ServerOrchestrator.get_instance()
        cls.orchestrator.start_all_servers(mode=ServerMode.TESTING, secrets=ValiUtils.get_secrets(running_unit_tests=True))

    def setUp(self):
        self.mothership = _manager(True, "test_mothership_hotkey")
        self.peer = _manager(False, "test_non_mothership_hotkey")
        self.peer._challenge_period_client = MagicMock()
        self.sent = []
        self.mothership._broadcast_to_validators = (
            lambda synapse_factory, broadcast_name, context: self.sent.append(synapse_factory()))
        self.assertTrue(self.mothership.register_entity(PEM_HOTKEY, role=PEM, pem_take=0.2)[0])

    def _deliver(self):
        return self.peer.receive_entity_registration_update(self.sent[-1].entity_data,
                                                            sender_hotkey=ValiConfig.MOTHERSHIP_HOTKEY_TESTNET)

    def _entity(self, manager=None):
        return (manager or self.mothership).get_entity_data(PEM_HOTKEY)

    def test_a_blacklist_keeps_the_role_but_not_the_activity_until_lifted(self):
        self.assertTrue(self.mothership.is_permissionless_entity_miner(PEM_HOTKEY, active_only=True))
        self.assertEqual(self.mothership.get_active_pem_takes(), {PEM_HOTKEY: 0.2})
        success, message = self.mothership.set_pem_blacklisted(PEM_HOTKEY, True)
        self.assertTrue(success, message)
        self.assertTrue(self.mothership.is_permissionless_entity_miner(PEM_HOTKEY))
        self.assertFalse(self.mothership.is_permissionless_entity_miner(PEM_HOTKEY, active_only=True))
        self.assertEqual(self.mothership.get_active_pem_takes(), {})  # paid no shares while blacklisted
        self.assertEqual(set(self.mothership.get_pem_blacklist()), {PEM_HOTKEY})
        self.assertFalse(self.mothership.set_pem_blacklisted(PEM_HOTKEY, True)[0])
        success, message = self.mothership.set_pem_blacklisted(PEM_HOTKEY, False)
        self.assertTrue(success, message)
        self.assertTrue(self.mothership.is_permissionless_entity_miner(PEM_HOTKEY, active_only=True))
        self.assertEqual(self.mothership.get_active_pem_takes(), {PEM_HOTKEY: 0.2})
        self.assertEqual(self.mothership.get_pem_blacklist(), {})
        success, message = self.mothership.set_pem_blacklisted(PEM_HOTKEY, False)
        self.assertFalse(success)
        self.assertIn("not blacklisted", message)

    def test_a_close_is_for_good(self):
        success, message = self.mothership.close_permissionless_entity_miner(PEM_HOTKEY)
        self.assertTrue(success, message)
        self.assertIsNotNone(self._entity().pem_closed_at_ms)
        self.assertEqual(self._entity().roles, [PEM])
        self.assertFalse(self.mothership.is_permissionless_entity_miner(PEM_HOTKEY, active_only=True))
        self.assertEqual(self.mothership.get_active_pem_takes(), {})
        self.assertFalse(self.mothership.close_permissionless_entity_miner(PEM_HOTKEY)[0])
        # Blacklisting and lifting it never reopens it
        self.assertTrue(self.mothership.set_pem_blacklisted(PEM_HOTKEY, True)[0])
        self.assertTrue(self.mothership.set_pem_blacklisted(PEM_HOTKEY, False)[0])
        self.assertFalse(self.mothership.is_permissionless_entity_miner(PEM_HOTKEY, active_only=True))

    def test_only_a_permissionless_entity_miner_is_closed_or_blacklisted(self):
        self.assertTrue(self.mothership.register_entity(OTHER, role=EM)[0])
        for hotkey in (OTHER, "unknown_hotkey"):
            with self.subTest(hotkey=hotkey):
                self.assertFalse(self.mothership.set_pem_blacklisted(hotkey, True)[0])
                self.assertFalse(self.mothership.close_permissionless_entity_miner(hotkey)[0])

    def test_only_the_mothership_changes_the_status(self):
        self.peer.running_unit_tests = False
        self.peer.entities[PEM_HOTKEY] = self._entity().model_copy(deep=True)
        for change in (lambda: self.peer.set_pem_blacklisted(PEM_HOTKEY, True),
                       lambda: self.peer.close_permissionless_entity_miner(PEM_HOTKEY)):
            success, message = change()
            self.assertFalse(success)
            self.assertIn("mothership", message)
        self.assertTrue(self.peer.is_permissionless_entity_miner(PEM_HOTKEY, active_only=True))

    def test_a_deactivated_pem_with_no_other_role_frees_its_slot(self):
        with patch.object(ValiConfig, "MAX_REGISTERED_ENTITIES", 1):
            self.assertFalse(self.mothership.register_entity(NEWCOMER, role=EM)[0])
            self.mothership.set_pem_blacklisted(PEM_HOTKEY, True)
            success, message = self.mothership.register_entity(NEWCOMER, role=EM)
            self.assertTrue(success, message)
            # Lifting the blacklist would take a slot again, and none is free
            success, message = self.mothership.set_pem_blacklisted(PEM_HOTKEY, False)
            self.assertFalse(success)
            self.assertIn("slot", message)
            # Nor may it take one back by adding a role
            self.assertFalse(self.mothership.register_entity(PEM_HOTKEY, role=EM)[0])

    def test_a_pem_that_is_also_an_entity_miner_keeps_its_slot(self):
        self.assertTrue(self.mothership.register_entity(PEM_HOTKEY, role=EM)[0])
        self.mothership.close_permissionless_entity_miner(PEM_HOTKEY)
        self.assertTrue(self._entity().occupies_entity_slot)
        with patch.object(ValiConfig, "MAX_REGISTERED_ENTITIES", 1):
            self.assertFalse(self.mothership.register_entity(NEWCOMER, role=EM)[0])

    def test_each_change_reaches_the_peer_a_lifted_blacklist_included(self):
        self._deliver()
        self.mothership.set_pem_blacklisted(PEM_HOTKEY, True)
        self.assertTrue(self._deliver())
        self.assertFalse(self.peer.is_permissionless_entity_miner(PEM_HOTKEY, active_only=True))
        blacklisted = self.sent[-1].entity_data
        self.mothership.set_pem_blacklisted(PEM_HOTKEY, False)
        self.assertTrue(self._deliver())
        self.assertTrue(self.peer.is_permissionless_entity_miner(PEM_HOTKEY, active_only=True))
        # A broadcast older than the status held changes nothing
        self.peer.receive_entity_registration_update(blacklisted, sender_hotkey=ValiConfig.MOTHERSHIP_HOTKEY_TESTNET)
        self.assertTrue(self.peer.is_permissionless_entity_miner(PEM_HOTKEY, active_only=True))
        self.mothership.close_permissionless_entity_miner(PEM_HOTKEY)
        self.assertTrue(self._deliver())
        self.assertEqual(self._entity(self.peer).pem_closed_at_ms, self._entity().pem_closed_at_ms)

    def test_a_close_survives_a_later_status_without_it(self):
        self.mothership.close_permissionless_entity_miner(PEM_HOTKEY)
        self._deliver()
        later = dict(self.sent[-1].entity_data, pem_closed_at_ms=None,
                     pem_status_updated_ms=self.sent[-1].entity_data["pem_status_updated_ms"] + 1)
        self.assertTrue(self.peer.receive_entity_registration_update(later, ValiConfig.MOTHERSHIP_HOTKEY_TESTNET))
        self.assertIsNotNone(self._entity(self.peer).pem_closed_at_ms)

    def test_an_invalid_status_in_a_broadcast_is_refused(self):
        self._deliver()
        for field, value in (("pem_blacklisted_at_ms", "yesterday"), ("pem_status_updated_ms", True)):
            with self.subTest(field=field):
                data = dict(self.sent[-1].entity_data, **{field: value})
                self.assertFalse(self.peer.receive_entity_registration_update(data, ValiConfig.MOTHERSHIP_HOTKEY_TESTNET))
        self.assertTrue(self.peer.is_permissionless_entity_miner(PEM_HOTKEY, active_only=True))

    def test_a_take_out_of_range_in_a_broadcast_is_refused(self):
        for take in (0.1, 1.01, float("nan"), True, "0.3"):
            with self.subTest(take=take):
                data = dict(self.sent[-1].entity_data, pem_take=take)
                self.assertFalse(self.peer.receive_entity_registration_update(data, ValiConfig.MOTHERSHIP_HOTKEY_TESTNET))
        self.assertIsNone(self._entity(self.peer))
        self.assertTrue(self.peer.receive_entity_registration_update(
            dict(self.sent[-1].entity_data, pem_take=1.0), ValiConfig.MOTHERSHIP_HOTKEY_TESTNET))
        self.assertEqual(self._entity(self.peer).pem_take, 1.0)

    def test_a_take_out_of_range_in_a_checkpoint_is_not_taken(self):
        checkpoint = self.mothership.to_checkpoint_dict()
        checkpoint[PEM_HOTKEY]["pem_take"] = 1.5
        self.peer.sync_entity_data(checkpoint)
        self.assertIsNone(self._entity(self.peer).pem_take)
        self.assertNotIn(PEM_HOTKEY, self.peer.get_active_pem_takes())

    def test_the_checkpoint_sync_takes_the_later_status(self):
        self._deliver()
        self.mothership.set_pem_blacklisted(PEM_HOTKEY, True)
        self.peer.sync_entity_data(self.mothership.to_checkpoint_dict())
        self.assertFalse(self.peer.is_permissionless_entity_miner(PEM_HOTKEY, active_only=True))
        stale = self.mothership.to_checkpoint_dict()
        self.mothership.set_pem_blacklisted(PEM_HOTKEY, False)
        self.peer.sync_entity_data(self.mothership.to_checkpoint_dict())
        self.assertTrue(self.peer.is_permissionless_entity_miner(PEM_HOTKEY, active_only=True))
        self.peer.sync_entity_data(stale)
        self.assertTrue(self.peer.is_permissionless_entity_miner(PEM_HOTKEY, active_only=True))
