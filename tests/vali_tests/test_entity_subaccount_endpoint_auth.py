"""
POST /entity/subaccount/eliminate and POST /entity/subaccount/payout on the validator REST server, against the real
Flask handlers with the entity client mocked: only the entity's own API key (issued under its hotkey by
/request-api-key) or an admin key may eliminate a subaccount or read its payout. Every entity key is tier 200, so a
tier check alone let one entity eliminate another's subaccounts.
"""
import unittest
from unittest.mock import MagicMock

from flask import Flask

from vali_objects.vali_config import ValiConfig
from vanta_api.validator_rest_server import ValidatorRestServer

ENTITY = "5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY"
OTHER_ENTITY = "5FHneW46xGXgs5mUiveU4sbTyGBzmstUspZC92UhjJM694ty"
KEYS = {
    "own": (ENTITY, 200),                  # the entity's own key, stored under its hotkey
    "other": (OTHER_ENTITY, 200),          # another entity's key
    "operator": ("dashboard", 200),        # a tier-200 operator key
    "admin": ("ops", ValiConfig.ADMIN_API_TIER),
}


def _client():
    server = object.__new__(ValidatorRestServer)
    server._entity_client = MagicMock()
    server._entity_client.eliminate_subaccount.return_value = (True, "eliminated")
    server._entity_client.calculate_subaccount_payout.return_value = {
        "hotkey": f"{ENTITY}_0", "total_checkpoints": 1, "checkpoints": [], "payout": 12.5}
    server.api_key_to_alias = {key: alias for key, (alias, _) in KEYS.items()}
    server.is_valid_api_key = lambda key: key in KEYS
    server.can_access_tier = lambda key, tier: key in KEYS and KEYS[key][1] >= tier
    server.running_unit_tests = True
    app = Flask(__name__)
    app.config['TESTING'] = True
    app.route("/entity/subaccount/eliminate", methods=["POST"])(server.eliminate_subaccount)
    app.route("/entity/subaccount/payout", methods=["POST"])(server.calculate_subaccount_payout)
    return server, app.test_client()


class TestSubaccountEndpointAuth(unittest.TestCase):

    def setUp(self):
        self.server, self.client = _client()

    def _post(self, path, key, body):
        response = self.client.post(path, json=body, headers={"Authorization": f"Bearer {key}"})
        return response.status_code, response.get_json()

    def _eliminate(self, key):
        return self._post("/entity/subaccount/eliminate", key, {"entity_hotkey": ENTITY, "subaccount_id": 0})

    def _payout(self, key):
        return self._post("/entity/subaccount/payout", key, {"subaccount_uuid": "uuid-0", "start_time_ms": 0})

    def test_only_the_entitys_own_key_or_an_admin_key_eliminates_its_subaccount(self):
        for key in ("other", "operator"):
            with self.subTest(key=key):
                status, reply = self._eliminate(key)
                self.assertEqual(status, 403)
                self.assertIn("its own entity", reply["error"])
        self.server._entity_client.eliminate_subaccount.assert_not_called()
        for key in ("own", "admin"):
            with self.subTest(key=key):
                status, reply = self._eliminate(key)
                self.assertEqual(status, 200, reply)
        self.assertEqual(self.server._entity_client.eliminate_subaccount.call_count, 2)

    def test_only_the_entitys_own_key_or_an_admin_key_reads_its_subaccounts_payout(self):
        for key in ("other", "operator"):
            with self.subTest(key=key):
                status, reply = self._payout(key)
                self.assertEqual(status, 403)
                self.assertNotIn("data", reply)
        for key in ("own", "admin"):
            with self.subTest(key=key):
                status, reply = self._payout(key)
                self.assertEqual(status, 200, reply)
                self.assertEqual(reply["data"]["payout"], 12.5)

    def test_unknown_keys_are_refused_as_before(self):
        self.assertEqual(self._eliminate("nope")[0], 401)
        self.assertEqual(self._payout("nope")[0], 401)


if __name__ == "__main__":
    unittest.main()
