"""
Entity registration under concurrency, and the EntityRegistration broadcast.

register_entity checks and reserves the hotkey under the master lock, slashes the fee on chain with no lock held,
then records the role under the master lock again. These tests run it on the mothership path
(running_unit_tests=False, a mocked contract client whose slash is slow) against an elimination of one of the
entity's subaccounts, a second registration of the same hotkey, and the entity cap. The broadcast tests carry a
registration from a mothership manager to a peer.
"""
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from entity_management.entity_manager import EntityManager, SubaccountInfo, EntityData
from shared_objects.rpc.server_orchestrator import ServerOrchestrator, ServerMode
from tests.vali_tests.base_objects.test_base import TestBase
from time_util.time_util import TimeUtil
from vali_objects.enums.entity_role_enum import EntityRole
from vali_objects.enums.miner_bucket_enum import MinerBucket
from vali_objects.utils.vali_utils import ValiUtils
from vali_objects.vali_config import ValiConfig

EM = EntityRole.ENTITY_MINER.value
PEM = EntityRole.PERMISSIONLESS_ENTITY_MINER.value
ENTITY = "entity_concurrency"
SLASH_SECONDS = 0.4


def _manager(is_mothership: bool, hotkey: str) -> EntityManager:
    config = SimpleNamespace(netuid=116, wallet=SimpleNamespace(hotkey=hotkey), subtensor=SimpleNamespace(network="test"))
    manager = EntityManager(running_unit_tests=True, config=config, is_backtesting=True)
    manager.is_mothership = is_mothership
    return manager


class TestEntityRegistrationConcurrency(TestBase):

    @classmethod
    def setUpClass(cls):
        cls.orchestrator = ServerOrchestrator.get_instance()
        cls.orchestrator.start_all_servers(mode=ServerMode.TESTING, secrets=ValiUtils.get_secrets(running_unit_tests=True))

    def setUp(self):
        self.manager = _manager(True, "test_mothership_hotkey")
        # The mothership path, with the chain and the other services mocked
        self.manager.running_unit_tests = False
        self.manager._contract_client = MagicMock()
        self.manager._contract_client.get_miner_collateral_balance.return_value = 5_000.0
        self.manager._contract_client.slash_miner_collateral.side_effect = self._slow_slash
        self.manager._position_client = MagicMock()
        self.manager._position_client.get_positions_for_one_hotkey.return_value = []
        self.manager._miner_account_client = MagicMock()
        self.manager._miner_account_client.get_standard_account.return_value = None
        self.manager._challenge_period_client = MagicMock()
        self.manager._entity_collateral_client = MagicMock()
        self.manager._entity_collateral_client.get_entity_collateral_headroom.return_value = 5_000.0
        self.manager.broadcast_entity_registration = MagicMock()
        self.slash_started = threading.Event()

    def _slow_slash(self, hotkey, amount, in_full):
        self.slash_started.set()
        time.sleep(SLASH_SECONDS)
        return True

    def _add_entity_with_subaccount(self):
        now_ms = TimeUtil.now_in_millis()
        self.manager.entities[ENTITY] = EntityData(
            entity_hotkey=ENTITY, registered_at_ms=now_ms, next_subaccount_id=1,
            # An HL-linked subaccount: eliminating it takes the master lock inside the entity lock (to clear the HL
            # index), the order that deadlocked against a registration holding the master lock across its slash
            subaccounts={0: SubaccountInfo(subaccount_id=0, subaccount_uuid="sub-0", synthetic_hotkey=f"{ENTITY}_0",
                                           created_at_ms=now_ms, account_size=10_000.0, asset_class="hl_all",
                                           hl_address="0x" + "ab" * 20)})
        self.manager._entity_locks[ENTITY] = threading.RLock()

    def _run(self, *targets, timeout=10):
        results = [None] * len(targets)

        def runner(i, target):
            results[i] = target()

        threads = [threading.Thread(target=runner, args=(i, t), daemon=True) for i, t in enumerate(targets)]
        for thread in threads:
            thread.start()
            # Let the registration reach its slash before the next target starts
            if thread is threads[0]:
                self.assertTrue(self.slash_started.wait(timeout), "the registration never reached its slash")
        for thread in threads:
            thread.join(timeout)
        self.assertFalse(any(thread.is_alive() for thread in threads), "deadlocked")
        return results

    def test_adding_a_role_while_a_subaccount_is_eliminated_does_not_deadlock(self):
        self._add_entity_with_subaccount()
        registered, eliminated = self._run(
            lambda: self.manager.register_entity(ENTITY, role=PEM, pem_take=0.2),
            lambda: self.manager.eliminate_subaccount(ENTITY, 0, reason="test"))
        self.assertTrue(registered[0], registered)
        self.assertTrue(eliminated[0], eliminated)
        entity = self.manager.entities[ENTITY]
        self.assertEqual(entity.roles, [EM, PEM])
        self.assertEqual(entity.subaccounts[0].status, "eliminated")

    def test_entity_operations_are_not_blocked_by_a_slash(self):
        self._add_entity_with_subaccount()
        started = []

        def read_during_slash():
            t0 = time.time()
            self.manager.get_entity_data(ENTITY)
            self.manager.to_checkpoint_dict()
            started.append(time.time() - t0)
            return True

        self._run(lambda: self.manager.register_entity(ENTITY, role=PEM, pem_take=0.2), read_during_slash)
        self.assertLess(started[0], SLASH_SECONDS / 2, "a read waited for the chain slash")

    def test_a_concurrent_registration_of_the_same_hotkey_is_refused_and_slashes_once(self):
        first, second = self._run(
            lambda: self.manager.register_entity(ENTITY, role=PEM, pem_take=0.2),
            lambda: self.manager.register_entity(ENTITY, role=PEM, pem_take=0.2))
        self.assertTrue(first[0], first)
        self.assertFalse(second[0])
        self.assertIn("already in progress", second[1])
        self.assertEqual(self.manager._contract_client.slash_miner_collateral.call_count, 1)
        self.assertEqual(self.manager.entities[ENTITY].roles, [PEM])
        self.assertEqual(self.manager._registrations_in_progress, set())

    def test_the_cap_counts_registrations_in_progress(self):
        with patch.object(ValiConfig, "MAX_REGISTERED_ENTITIES", 1):
            first, second = self._run(
                lambda: self.manager.register_entity(ENTITY, role=PEM, pem_take=0.2),
                lambda: self.manager.register_entity("entity_other", role=EM))
        self.assertTrue(first[0], first)
        self.assertFalse(second[0])
        self.assertIn("Maximum number of entities", second[1])
        self.assertEqual(list(self.manager.entities), [ENTITY])

    def test_a_failed_slash_records_nothing_and_releases_the_hotkey(self):
        self.manager._contract_client.slash_miner_collateral.side_effect = None
        self.manager._contract_client.slash_miner_collateral.return_value = False
        success, message = self.manager.register_entity(ENTITY, role=PEM, pem_take=0.2)
        self.assertFalse(success)
        self.assertIn("Failed to slash", message)
        self.assertNotIn(ENTITY, self.manager.entities)
        self.assertEqual(self.manager._registrations_in_progress, set())
        self.manager.broadcast_entity_registration.assert_not_called()

        self.manager._contract_client.slash_miner_collateral.return_value = True
        self.assertTrue(self.manager.register_entity(ENTITY, role=PEM, pem_take=0.2)[0])

    def test_a_registration_and_a_role_added_are_broadcast(self):
        self.manager._contract_client.slash_miner_collateral.side_effect = None
        self.manager._contract_client.slash_miner_collateral.return_value = True
        self.assertTrue(self.manager.register_entity(ENTITY, role=EM)[0])
        self.assertTrue(self.manager.register_entity(ENTITY, role=PEM, pem_take=0.2)[0])
        self.assertEqual([c.args[0] for c in self.manager.broadcast_entity_registration.call_args_list], [ENTITY, ENTITY])
        # The ENTITY bucket is set once, for the new entity
        self.manager._challenge_period_client.set_miner_bucket.assert_called_once()


class TestEntityRegistrationBroadcast(TestBase):

    MOTHERSHIP_HOTKEY = "test_mothership_hotkey"
    PEER_HOTKEY = "test_non_mothership_hotkey"

    @classmethod
    def setUpClass(cls):
        cls.orchestrator = ServerOrchestrator.get_instance()
        cls.orchestrator.start_all_servers(mode=ServerMode.TESTING, secrets=ValiUtils.get_secrets(running_unit_tests=True))

    def setUp(self):
        self.mothership = _manager(True, self.MOTHERSHIP_HOTKEY)
        self.peer = _manager(False, self.PEER_HOTKEY)
        self.peer._challenge_period_client = MagicMock()
        self.sent = []

        def capture(synapse_factory, broadcast_name, context):
            self.sent.append(synapse_factory())

        self.mothership._broadcast_to_validators = capture

    def _deliver(self, sender=None):
        synapse = self.sent[-1]
        return self.peer.receive_entity_registration_update(
            synapse.entity_data, sender_hotkey=sender or ValiConfig.MOTHERSHIP_HOTKEY_TESTNET)

    def test_a_peer_learns_the_entity_and_its_roles(self):
        self.assertTrue(self.mothership.register_entity(ENTITY, role=PEM, pem_take=0.25)[0])
        self.assertEqual(self.sent[-1].entity_data["roles"], [PEM])
        self.assertNotIn("subaccounts", self.sent[-1].entity_data)

        self.assertTrue(self._deliver())
        self.assertTrue(self.peer.is_permissionless_entity_miner(ENTITY))
        entity = self.peer.get_entity_data(ENTITY)
        self.assertEqual(entity.pem_take, 0.25)
        self.peer._challenge_period_client.set_miner_bucket.assert_called_once()
        self.assertEqual(self.peer._challenge_period_client.set_miner_bucket.call_args.args[1], MinerBucket.ENTITY)

    def test_a_role_added_later_reaches_the_peer(self):
        self.mothership.register_entity(ENTITY, role=EM)
        self._deliver()
        self.assertFalse(self.peer.is_permissionless_entity_miner(ENTITY))
        self.mothership.register_entity(ENTITY, role=PEM, pem_take=0.3)
        self.assertTrue(self._deliver())
        self.assertEqual(self.peer.get_entity_data(ENTITY).roles, [EM, PEM])
        self.assertTrue(self.peer.is_permissionless_entity_miner(ENTITY))

    def test_a_repeated_broadcast_changes_nothing(self):
        self.mothership.register_entity(ENTITY, role=PEM, pem_take=0.2)
        self._deliver()
        self.assertTrue(self._deliver())
        self.assertEqual(self.peer.get_entity_data(ENTITY).roles, [PEM])
        self.peer._challenge_period_client.set_miner_bucket.assert_called_once()

    def test_a_broadcast_never_removes_a_role_or_keeps_subaccounts_out(self):
        self.mothership.register_entity(ENTITY, role=PEM, pem_take=0.2)
        self._deliver()
        now_ms = TimeUtil.now_in_millis()
        self.peer.entities[ENTITY].subaccounts[0] = SubaccountInfo(
            subaccount_id=0, subaccount_uuid="sub-0", synthetic_hotkey=f"{ENTITY}_0", created_at_ms=now_ms,
            account_size=10_000.0, asset_class="crypto")
        stale = dict(self.sent[-1].entity_data, roles=[EM])
        self.assertTrue(self.peer.receive_entity_registration_update(stale, ValiConfig.MOTHERSHIP_HOTKEY_TESTNET))
        entity = self.peer.get_entity_data(ENTITY)
        self.assertEqual(entity.roles, [PEM, EM])
        self.assertIn(0, entity.subaccounts)

    def test_only_the_mothership_is_heard(self):
        self.mothership.register_entity(ENTITY, role=PEM, pem_take=0.2)
        self.assertFalse(self._deliver(sender=self.PEER_HOTKEY))
        self.assertIsNone(self.peer.get_entity_data(ENTITY))

    def test_an_invalid_broadcast_is_refused(self):
        for data in ({"entity_hotkey": ENTITY, "roles": []},
                     {"entity_hotkey": ENTITY, "roles": ["pem"]},
                     {"entity_hotkey": f"{ENTITY}_0", "roles": [PEM]},
                     {"roles": [PEM]}):
            with self.subTest(data=data):
                self.assertFalse(self.peer.receive_entity_registration_update(data, ValiConfig.MOTHERSHIP_HOTKEY_TESTNET))
        self.assertEqual(self.peer.entities, {})


if __name__ == "__main__":
    unittest.main()
