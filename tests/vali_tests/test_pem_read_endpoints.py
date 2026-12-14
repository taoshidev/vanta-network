"""
GET /entity/<pem>/traders and GET /entity/<pem>/splits on the validator REST server, against the real Flask handlers
with the clients mocked: read as /entity/<pem> is (the PEM's own key or signature, or an admin key), only for a
hotkey holding the role, the traders being the accounts that named it as their referral and the splits the shares
the latest weight setting computed.
"""
import unittest
from vali_objects.vali_config import ValiConfig
from types import SimpleNamespace
from unittest.mock import MagicMock

from bittensor_wallet import Keypair
from flask import Flask

from time_util.time_util import TimeUtil
from vali_objects.enums.miner_bucket_enum import MinerBucket
from vanta_api.validator_rest_server import ValidatorRestServer

PEM = Keypair.create_from_uri("//Pem")
OTHER_PEM = Keypair.create_from_uri("//OtherPem")
KEYS = {"admin": 500, "pem_key": 200, "other_pem_key": 200, "reader": 200}


def account(opened_at_ms, referral, closed_at_ms=None, closed_reason=None):
    return SimpleNamespace(opened_at_ms=opened_at_ms, account_size=10_000.0, referral_hotkey=referral,
                           closed_at_ms=closed_at_ms, closed_reason=closed_reason, is_closed=closed_at_ms is not None)


class TestPemReads(unittest.TestCase):

    def setUp(self):
        server = object.__new__(ValidatorRestServer)
        server._entity_client = MagicMock()
        server._entity_client.get_entity_data.side_effect = lambda hotkey: (
            {"entity_hotkey": hotkey} if hotkey in (PEM.ss58_address, OTHER_PEM.ss58_address) else None)
        server._entity_client.is_permissionless_entity_miner.side_effect = (
            lambda hotkey, active_only=False: hotkey in (PEM.ss58_address, OTHER_PEM.ss58_address))
        server._miner_account_client = MagicMock()
        server._miner_account_client.get_standard_accounts.return_value = {
            "trader_old": account(1, PEM.ss58_address, closed_at_ms=5, closed_reason="ACCOUNT_CLOSED"),
            "trader_new": account(2, PEM.ss58_address),
            "someone_elses": account(3, OTHER_PEM.ss58_address),
            "no_referral": account(4, None)}
        server._challenge_period_client = MagicMock()
        server._challenge_period_client.get_miner_bucket.side_effect = lambda hotkey: (
            None if hotkey == "trader_old" else MinerBucket.SUBACCOUNT_FUNDED)
        server._weight_calculator_client = MagicMock()
        server._weight_calculator_client.get_pem_splits.return_value = {"computed_ms": 9, "weeks": []}
        server.api_key_to_alias = {"pem_key": PEM.ss58_address, "other_pem_key": OTHER_PEM.ss58_address,
                                   "reader": "operator"}
        server.is_valid_api_key = lambda key: key in KEYS
        server.can_access_tier = lambda key, tier: key in KEYS and KEYS[key] >= tier
        app = Flask(__name__)
        app.config['TESTING'] = True
        app.route("/entity/<entity_hotkey>/traders", methods=["GET"])(server.get_pem_traders)
        app.route("/entity/<entity_hotkey>/splits", methods=["GET"])(server.get_pem_splits)
        self.server, self.client = server, app.test_client()

    def _get(self, path, key=None, headers=None):
        response = self.client.get(path, headers={**({"Authorization": f"Bearer {key}"} if key else {}),
                                                  **(headers or {})})
        return response.status_code, response.get_json()

    def test_the_traders_are_the_accounts_that_named_the_pem_newest_first(self):
        status, reply = self._get(f"/entity/{PEM.ss58_address}/traders", "pem_key")
        self.assertEqual(status, 200, reply)
        self.assertEqual([trader["hotkey"] for trader in reply["traders"]], ["trader_new", "trader_old"])
        self.assertEqual(reply["traders"][0]["bucket"], MinerBucket.SUBACCOUNT_FUNDED.value)
        self.assertIsNone(reply["traders"][0]["closed_at_ms"])
        self.assertEqual((reply["traders"][1]["closed_at_ms"], reply["traders"][1]["closed_reason"]),
                         (5, "ACCOUNT_CLOSED"))

    def test_the_splits_are_the_weight_calculators_with_the_weeks_asked_for(self):
        status, reply = self._get(f"/entity/{PEM.ss58_address}/splits?from_week=100&to_week=200", "pem_key")
        self.assertEqual(status, 200, reply)
        self.assertEqual((reply["computed_ms"], reply["weeks"]), (9, []))
        self.server._weight_calculator_client.get_pem_splits.assert_called_once_with(PEM.ss58_address, 100, 200,
                                                                                     by_day=False)
        self._get(f"/entity/{PEM.ss58_address}/splits", "pem_key")
        self.server._weight_calculator_client.get_pem_splits.assert_called_with(PEM.ss58_address, None, None,
                                                                                by_day=False)
        status, reply = self._get(f"/entity/{PEM.ss58_address}/splits?from_week=monday", "pem_key")
        self.assertEqual(status, 400)
        self.assertIn("from_week", reply["error"])

    def test_the_daily_read_takes_a_range_of_day_starts(self):
        day = 24 * 60 * 60 * 1000
        first = 20_000 * day
        path = f"/entity/{PEM.ss58_address}/splits?by=day"
        status, reply = self._get(f"{path}&from_day={first}&to_day={first + 6 * day}", "pem_key")
        self.assertEqual(status, 200, reply)
        self.server._weight_calculator_client.get_pem_splits.assert_called_with(
            PEM.ss58_address, first, first + 6 * day, by_day=True)
        # to_day defaults to the longest range
        self.assertEqual(self._get(f"{path}&from_day={first}", "pem_key")[0], 200)
        max_days = ValiConfig.PEM_DAILY_SPLITS_MAX_DAYS
        self.server._weight_calculator_client.get_pem_splits.assert_called_with(
            PEM.ss58_address, first, first + (max_days - 1) * day, by_day=True)
        for query in ("", f"&from_day={first + 1}", f"&from_day={first}&to_day={first + max_days * day}",
                      f"&from_day={first}&to_day={first - day}", f"&from_day=today", f"&from_week={first}"):
            with self.subTest(query=query):
                self.assertEqual(self._get(f"{path}{query}", "pem_key")[0], 400)
        for query in (f"?by=month", f"?from_day={first}"):
            with self.subTest(query=query):
                self.assertEqual(self._get(f"/entity/{PEM.ss58_address}/splits{query}", "pem_key")[0], 400)

    def test_read_as_the_entity_is_another_pems_key_refused_an_admin_and_a_signature_let_in(self):
        for path in (f"/entity/{PEM.ss58_address}/traders", f"/entity/{PEM.ss58_address}/splits"):
            with self.subTest(path=path):
                self.assertEqual(self._get(path)[0], 401)
                self.assertEqual(self._get(path, "other_pem_key")[0], 403)
                self.assertEqual(self._get(path, "admin")[0], 200)
                timestamp = TimeUtil.now_in_millis()
                signature = PEM.sign(f"GET|{path}|{timestamp}".encode()).hex()
                self.assertEqual(self._get(path, headers={"Vanta-Hotkey": PEM.ss58_address,
                                                          "Vanta-Timestamp": str(timestamp),
                                                          "Vanta-Signature": signature})[0], 200)

    def test_only_a_permissionless_entity_miner_has_traders_or_splits(self):
        for path in ("/entity/not_a_pem/traders", "/entity/not_a_pem/splits"):
            with self.subTest(path=path):
                self.assertEqual(self._get(path, "admin")[0], 404)
