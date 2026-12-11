"""
A speed bump holds every request of a miner or subaccount before it is processed. The mothership turns it on or off and
broadcasts it, every validator keeps the latest record, and dashboards show only whether it is on.
"""
import pickle
from unittest.mock import MagicMock, patch

from flask import Flask

import template.protocol
from shared_objects.rpc.server_registry import ServerRegistry
from tests.vali_tests.base_objects.test_base import TestBase
from vali_objects.enums.miner_bucket_enum import MinerBucket
from vali_objects.miner_account.miner_account_manager import MinerAccountManager
from vali_objects.miner_account.miner_account_server import MinerAccountServer
from vali_objects.miner_account.speed_bump import SpeedBump
from vali_objects.statistics.miner_statistics_manager import MinerStatisticsManager
from vali_objects.vali_config import RPCConnectionMode, ValiConfig
from vanta_api.validator_rest_server import ValidatorRestServer

MINER = "miner_hotkey"
SUBACCOUNT = "entity_hotkey_1"
HL_SUBACCOUNT = "entity_hotkey_2"
DAY = ValiConfig.DAILY_MS
HOUR = 60 * 60 * 1000
T = 1_700_000_000_000


class TestSpeedBumpRecord(TestBase):

    def test_the_record(self):
        bump = SpeedBump(True, T, "markout")
        self.assertEqual(SpeedBump.from_dict({**bump.to_dict(), "unknown": 1}), bump)
        self.assertTrue(bump.supersedes(None))
        self.assertTrue(SpeedBump(False, T + 1, "admin").supersedes(bump))
        # At the same time the one held stays
        self.assertFalse(SpeedBump(False, T, "admin").supersedes(bump))
        for bad in (dict(on="yes", changed_ms=T, source="admin"), dict(on=True, changed_ms=0, source="admin"),
                    dict(on=True, changed_ms=True, source="admin"), dict(on=True, changed_ms=T, source="someone")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                SpeedBump.from_dict(bad)


class TestSpeedBumpThroughTheManager(TestBase):

    def setUp(self):
        super().setUp()
        self.manager = MinerAccountManager(running_unit_tests=True, connection_mode=RPCConnectionMode.LOCAL)
        self.manager.sync_miner_account_sizes_data({})
        self.manager.set_miner_account_size(MINER, 300.0, T - DAY)
        self.manager.set_miner_account_size(SUBACCOUNT, 300.0, T - DAY)
        self.manager.get_or_create(HL_SUBACCOUNT).hl_address = "0xabc"
        self.manager.is_mothership = True
        self.manager._broadcast_to_validators = MagicMock()

    def sent(self) -> dict:
        """The speed bumps of the last broadcast, by hotkey."""
        kwargs = self.manager._broadcast_to_validators.call_args.kwargs
        self.assertEqual(kwargs["broadcast_name"], "SpeedBumps")
        return kwargs["synapse_factory"]().speed_bumps

    def test_an_admin_turns_it_on_and_off(self):
        done, _, bump = self.manager.set_speed_bump(MINER, True, "admin", now_ms=T)
        self.assertEqual((done, bump), (True, SpeedBump(True, T, "admin")))
        self.assertEqual(self.manager.accounts[MINER].speed_bump, bump)
        self.assertEqual(self.sent(), {MINER: bump.to_dict()})
        self.assertIs(self.manager.get_dashboard(MINER)["speed_bump"], True)
        # Asking for the state held changes nothing and sends nothing
        self.manager._broadcast_to_validators.reset_mock()
        self.assertEqual(self.manager.set_speed_bump(MINER, True, "markout", now_ms=T + HOUR), (
            True, f"The speed bump of {MINER} is already on", bump))
        self.manager._broadcast_to_validators.assert_not_called()
        # An admin asking again sends it again, for a validator that missed it, and changes nothing
        self.assertEqual(self.manager.set_speed_bump(MINER, True, "admin", now_ms=T + HOUR), (
            True, f"The speed bump of {MINER} is already on; sent it to the validators again", bump))
        self.assertEqual(self.sent(), {MINER: bump.to_dict()})
        self.assertEqual(self.manager.accounts[MINER].speed_bump, bump)

        done, _, off = self.manager.set_speed_bump(MINER, False, "admin", now_ms=T + DAY)
        self.assertEqual((done, off), (True, SpeedBump(False, T + DAY, "admin")))
        self.assertEqual(self.sent(), {MINER: off.to_dict()})
        self.assertIs(self.manager.get_dashboard(MINER)["speed_bump"], False)
        self.manager._broadcast_to_validators.reset_mock()
        self.assertEqual(self.manager.set_speed_bump(MINER, False, "admin", now_ms=T + 2 * DAY)[2], off)
        self.assertEqual(self.sent(), {MINER: off.to_dict()})
        # An account that never had one has nothing to send
        self.manager._broadcast_to_validators.reset_mock()
        self.assertEqual(self.manager.set_speed_bump(SUBACCOUNT, False, "admin", now_ms=T), (
            True, f"The speed bump of {SUBACCOUNT} is already off", None))
        self.manager._broadcast_to_validators.assert_not_called()

    def test_a_change_lands_after_the_one_held_whatever_the_clock(self):
        self.manager.set_speed_bump(MINER, True, "markout", now_ms=T)
        self.assertEqual(self.manager.set_speed_bump(MINER, False, "admin", now_ms=T - HOUR)[2].changed_ms, T + 1)

    def test_only_the_mothership_sets_it(self):
        self.manager.is_mothership = False
        self.assertEqual(self.manager.set_speed_bump(MINER, True, "admin", now_ms=T),
                         (False, "Speed bumps are set on the mothership", None))
        self.assertIsNone(self.manager.accounts[MINER].speed_bump)
        self.manager._broadcast_to_validators.assert_not_called()

    def test_unknown_and_hl_linked_accounts_are_refused(self):
        self.assertFalse(self.manager.set_speed_bump("unknown_hotkey", True, "admin", now_ms=T)[0])
        self.assertNotIn("unknown_hotkey", self.manager.accounts)
        done, message, _ = self.manager.set_speed_bump(HL_SUBACCOUNT, True, "admin", now_ms=T)
        self.assertFalse(done)
        self.assertIn("HL-linked", message)
        self.assertIsNone(self.manager.accounts[HL_SUBACCOUNT].speed_bump)
        self.manager._broadcast_to_validators.assert_not_called()

    def test_an_entity_hotkey_is_refused(self):
        # Each request of an entity is held by its subaccount's speed bump, so the entity's own would hold nothing
        self.manager.get_or_create("entity_hotkey").miner_bucket = MinerBucket.ENTITY
        done, message, _ = self.manager.set_speed_bump("entity_hotkey", True, "admin", now_ms=T)
        self.assertFalse(done)
        self.assertIn("entity_hotkey_<subaccount_id>", message)
        self.assertIsNone(self.manager.accounts["entity_hotkey"].speed_bump)
        self.manager._broadcast_to_validators.assert_not_called()

    def test_each_subaccount_has_its_own(self):
        self.manager.set_speed_bump(SUBACCOUNT, True, "markout", now_ms=T)
        self.assertTrue(self.manager.accounts[SUBACCOUNT].speed_bump_on)
        self.assertFalse(self.manager.accounts[MINER].speed_bump_on)

    def test_it_lists_the_accounts_whose_speed_bump_is_on(self):
        self.manager.set_speed_bump(MINER, True, "admin", now_ms=T)
        self.manager.set_speed_bump(SUBACCOUNT, True, "markout", now_ms=T)
        self.manager.set_speed_bump(SUBACCOUNT, False, "admin", now_ms=T + 1)
        self.assertEqual(self.manager.get_speed_bumped_hotkeys(), [MINER])

    def test_it_rides_the_disk_the_checkpoint_and_a_reset(self):
        bump = self.manager.set_speed_bump(MINER, True, "markout", now_ms=T)[2]
        self.manager.re_init_account_sizes()
        self.assertEqual(self.manager.accounts[MINER].speed_bump, bump)
        snapshot = self.manager.accounts_dict()
        self.assertEqual(MinerAccountManager._parse_accounts_dict(snapshot)[MINER].speed_bump, bump)
        self.manager.reset_account(MINER, MinerBucket.MAINCOMP)
        self.assertEqual(self.manager.accounts[MINER].speed_bump, bump)
        # An unreadable record loses the speed bump, not the account
        snapshot[MINER][-1]["speed_bump"] = {"on": "yes", "changed_ms": T, "source": "markout"}
        parsed = MinerAccountManager._parse_accounts_dict(snapshot)
        self.assertIn(MINER, parsed)
        self.assertIsNone(parsed[MINER].speed_bump)

    def test_a_snapshot_never_undoes_a_later_change(self):
        self.manager.set_speed_bump(MINER, True, "markout", now_ms=T)
        snapshot = self.manager.accounts_dict()
        off = self.manager.set_speed_bump(MINER, False, "admin", now_ms=T + DAY)[2]
        # Cut before the admin turned it off
        self.manager.sync_miner_account_sizes_data(snapshot)
        self.assertEqual(self.manager.accounts[MINER].speed_bump, off)
        snapshot[MINER][-1].pop("speed_bump")
        self.manager.sync_miner_account_sizes_data(snapshot)
        self.assertEqual(self.manager.accounts[MINER].speed_bump, off)
        later = SpeedBump(True, T + 2 * DAY, "admin")
        snapshot[MINER][-1]["speed_bump"] = later.to_dict()
        self.manager.sync_miner_account_sizes_data(snapshot)
        self.assertEqual(self.manager.accounts[MINER].speed_bump, later)

    def test_a_peer_takes_the_mothership_record_unless_it_holds_a_later_one(self):
        on, off = SpeedBump(True, T, "markout"), SpeedBump(False, T + DAY, "admin")
        peer = MinerAccountManager(running_unit_tests=True, connection_mode=RPCConnectionMode.LOCAL)
        peer.sync_miner_account_sizes_data({})
        with patch.object(peer, "verify_broadcast_sender", return_value=True):
            self.assertTrue(peer.receive_speed_bumps_update({MINER: on.to_dict()}, sender_hotkey="mothership"))
            self.assertEqual(peer.accounts[MINER].speed_bump, on)
            self.assertTrue(peer.receive_speed_bumps_update({MINER: off.to_dict()}, sender_hotkey="mothership"))
            self.assertEqual(peer.accounts[MINER].speed_bump, off)
            # A late copy of the earlier record changes nothing
            self.assertTrue(peer.receive_speed_bumps_update({MINER: on.to_dict()}, sender_hotkey="mothership"))
            self.assertEqual(peer.accounts[MINER].speed_bump, off)
            self.assertFalse(peer.receive_speed_bumps_update({SUBACCOUNT: {"on": True}}, sender_hotkey="mothership"))
        with patch.object(peer, "verify_broadcast_sender", return_value=False):
            self.assertFalse(peer.receive_speed_bumps_update({SUBACCOUNT: on.to_dict()}, sender_hotkey="someone"))
        self.assertNotIn(SUBACCOUNT, peer.accounts)

    def test_the_synapse_reaches_the_manager_and_pickles(self):
        with patch.object(ServerRegistry, "register"):
            server = MinerAccountServer(running_unit_tests=True, start_server=False,
                                        connection_mode=RPCConnectionMode.LOCAL)
        server._manager.sync_miner_account_sizes_data({})
        bump = SpeedBump(True, T, "markout")
        synapse = pickle.loads(pickle.dumps(template.protocol.SpeedBumps(speed_bumps={MINER: bump.to_dict()})))
        synapse.dendrite.hotkey = "mothership"
        with patch.object(server._manager, "verify_broadcast_sender", return_value=True) as verify:
            answered = server.receive_speed_bumps_rpc(synapse)
        self.assertTrue(answered.successfully_processed, answered.error_message)
        self.assertEqual(verify.call_args.args[0], "mothership")
        self.assertEqual(server._manager.accounts[MINER].speed_bump, bump)


class TestSpeedBumpEndpoint(TestBase):

    def setUp(self):
        super().setUp()
        server = object.__new__(ValidatorRestServer)
        server._get_api_key_safe = MagicMock(return_value="key")
        server.is_valid_api_key = MagicMock(return_value=True)
        server.can_access_tier = MagicMock(return_value=True)
        server._miner_account_client = MagicMock()
        server._miner_account_client.set_speed_bump.return_value = (
            True, f"Turned the speed bump of {MINER} on", SpeedBump(True, T, "admin"))
        app = Flask(__name__)
        app.config["TESTING"] = True
        app.route("/admin/speed-bump/<hotkey>", methods=["POST"])(server.set_speed_bump)
        self.server, self.client = server, app.test_client()

    def post(self, body):
        return self.client.post("/admin/speed-bump/" + MINER, json=body)

    def test_an_admin_turns_it_on(self):
        response = self.post({"on": True})
        self.assertEqual(response.status_code, 200, response.get_json())
        self.server._miner_account_client.set_speed_bump.assert_called_once_with(MINER, True, "admin")
        self.assertEqual(response.get_json()["speed_bump"], SpeedBump(True, T, "admin").to_dict())

    def test_it_takes_tier_500_and_a_true_or_false(self):
        self.server.can_access_tier.return_value = False
        self.assertEqual(self.post({"on": True}).status_code, 403)
        self.server.can_access_tier.return_value = True
        self.server.is_valid_api_key.return_value = False
        self.assertEqual(self.post({"on": True}).status_code, 401)
        self.server.is_valid_api_key.return_value = True
        for body in ({}, {"on": "true"}, {"on": 1}, None, [1], "on"):
            with self.subTest(body=body):
                self.assertEqual(self.post(body).status_code, 400)
        self.server._miner_account_client.set_speed_bump.assert_not_called()

    def test_a_refusal_comes_back_with_its_reason(self):
        self.server._miner_account_client.set_speed_bump.return_value = (
            False, "Speed bumps are set on the mothership", None)
        response = self.post({"on": False})
        self.assertEqual((response.status_code, response.get_json()["error"]),
                         (400, "Speed bumps are set on the mothership"))


class TestSpeedBumpInCollateralData(TestBase):

    def test_the_collateral_data_carries_the_full_record(self):
        # As the checkpoint does: when it was turned on or off, and by the score or an admin
        server = object.__new__(ValidatorRestServer)
        server._get_api_key_safe = MagicMock(return_value="key")
        server.is_valid_api_key = MagicMock(return_value=True)
        server._contract_client = MagicMock()
        server._miner_account_client = MagicMock()
        server._miner_account_client.accounts_dict.return_value = {
            MINER: [{"account_size": 300.0}, {"buying_power": 1.0, "speed_bump": SpeedBump(True, T, "markout").to_dict()}],
            SUBACCOUNT: [{"buying_power": 1.0, "speed_bump": None}]}
        app = Flask(__name__)
        app.config["TESTING"] = True
        app.route("/collateral/", methods=["GET"])(server.get_all_collateral_data)
        data = app.test_client().get("/collateral/").get_json()["data"]
        self.assertEqual(data, {MINER: [{"account_size": 300.0},
                                        {"buying_power": 1.0,
                                         "speed_bump": {"on": True, "changed_ms": T, "source": "markout"}}],
                                SUBACCOUNT: [{"buying_power": 1.0, "speed_bump": None}]})


class TestSpeedBumpInStatistics(TestBase):

    def test_statistics_show_only_whether_it_is_on(self):
        stats = object.__new__(MinerStatisticsManager)
        stats._miner_account_client = MagicMock()
        stats._miner_account_client.get_miner_account_size.return_value = 300.0
        record = {"account_size": 300.0}
        for bump, shown in ((SpeedBump(True, T, "markout").to_dict(), True),
                            (SpeedBump(False, T, "admin").to_dict(), False), (None, False)):
            with self.subTest(bump=bump):
                stats._miner_account_client.accounts_dict.return_value = {
                    MINER: [record, {"buying_power": 1.0, "speed_bump": bump}]}
                info = stats.prepare_account_sizes({MINER: None}, T)[MINER]["account_size_statistics"]
                self.assertIs(info["speed_bump"], shown)
                self.assertEqual(info["account_sizes"], [record, {"buying_power": 1.0, "speed_bump": shown}])
