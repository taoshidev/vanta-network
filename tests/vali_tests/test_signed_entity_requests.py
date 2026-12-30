"""
Signed entity and miner requests on the validator REST server carry an action, a nonce and a timestamp in
the signed message, each nonce accepted once; subaccount elimination takes the owning entity's key or an
admin key; payout and /entities results for an entity key cover its own entity; the account rebuild takes
an admin key and typed parameters.

The real handlers run; only the RPC clients behind them are mocked.
"""
import json
import time
import unittest
import uuid
from unittest.mock import MagicMock

from bittensor_wallet import Keypair
from flask import Flask

from vali_objects.vali_config import ValiConfig
from vanta_cli.src.config import VANTA_CLI_VERSION
from vanta_api.nonce_manager import NonceManager
from vanta_api.validator_rest_server import ValidatorRestServer

COLDKEY = Keypair.create_from_uri("//Alice")
ENTITY = Keypair.create_from_uri("//Bob")
OTHER_ENTITY = Keypair.create_from_uri("//Charlie")

# key -> (alias, tier)
KEYS = {
    "entity-key": (ENTITY.ss58_address, 200),
    "other-entity-key": (OTHER_ENTITY.ss58_address, 200),
    "operator-200": ("taoshi-dashboard", 200),
    "admin": ("taoshi-admin", ValiConfig.ADMIN_API_TIER),
}


def _server():
    server = object.__new__(ValidatorRestServer)
    server.accessible_api_keys = list(KEYS)
    server.api_keys_data = {key: {"tier": tier} for key, (_, tier) in KEYS.items()}
    server.api_key_to_alias = {key: alias for key, (alias, _) in KEYS.items()}
    server.nonce_manager = NonceManager()
    server.network = "finney"
    server.check_vanta_cli_version = MagicMock(return_value=None)
    server._verify_coldkey_owns_hotkey = MagicMock(return_value=True)

    registered = {ENTITY.ss58_address: {"subaccounts": {}}, OTHER_ENTITY.ss58_address: {"subaccounts": {}}}
    server._entity_client = MagicMock()
    server._entity_client.get_entity_data.side_effect = registered.get
    server._entity_client.get_all_entities.return_value = dict(registered)
    server._entity_client.register_entity.return_value = (True, "registered")
    server._entity_client.set_endpoint_url.return_value = (True, "set")
    server._entity_client.eliminate_subaccount.return_value = (True, "eliminated")
    server._entity_client.calculate_subaccount_payout.return_value = {"hotkey": f"{ENTITY.ss58_address}_0"}

    server._miner_account_client = MagicMock()
    server._position_client = MagicMock()
    server._position_client.get_positions_for_one_hotkey.return_value = []
    return server


def _signed(action, fields):
    """A body with a fresh nonce and timestamp, signed by COLDKEY over the fields and the action, and by ENTITY, whose
    signature only a registration needs."""
    body = {**fields, "nonce": uuid.uuid4().hex, "timestamp": int(time.time() * 1000)}
    message = json.dumps({**body, "action": action}, sort_keys=True).encode("utf-8")
    return {**body, "signature": COLDKEY.sign(message).hex(), "hotkey_signature": ENTITY.sign(message).hex()}


class TestSignedEntityRequests(unittest.TestCase):

    def setUp(self):
        self.server = _server()
        app = Flask(__name__)
        app.config["TESTING"] = True
        s = self.server
        app.route("/entity/register", methods=["POST"])(s.register_entity)
        app.route("/entity/set-endpoint", methods=["POST"])(s.set_entity_endpoint)
        app.route("/entity/subaccount/eliminate", methods=["POST"])(s.eliminate_subaccount)
        app.route("/entity/subaccount/payout", methods=["POST"])(s.calculate_subaccount_payout)
        app.route("/entities", methods=["GET"])(s.get_all_entities)
        app.route("/admin/rebuild-account/<hotkey>", methods=["POST"])(s.rebuild_miner_account)
        self.client = app.test_client()
        self.keys = {"entity_coldkey": COLDKEY.ss58_address, "entity_hotkey": ENTITY.ss58_address}
        self.registration = {**self.keys, "role": "entity_miner", "network": "finney"}

    def _post(self, path, body, key=None):
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        return self.client.post(path, json=body, headers=headers)

    # ---------------------------------------------------------------- signed requests

    def test_register_accepts_a_signed_request_once(self):
        body = _signed("entity_register", self.registration)
        self.assertEqual(self._post("/entity/register", body).status_code, 200)
        self.assertEqual(self._post("/entity/register", body).status_code, 401)
        self.server._entity_client.register_entity.assert_called_once()

    def test_register_requires_nonce_timestamp_and_the_hotkeys_signature(self):
        for missing in ("nonce", "timestamp", "hotkey_signature"):
            with self.subTest(missing=missing):
                body = _signed("entity_register", self.registration)
                del body[missing]
                resp = self._post("/entity/register", body)
                self.assertEqual(resp.status_code, 400)
                self.assertIn(f"update vanta-cli to {VANTA_CLI_VERSION}", resp.get_json()["error"])

    def test_signature_is_bound_to_its_action(self):
        body = _signed("request_api_key", self.registration)
        self.assertEqual(self._post("/entity/register", body).status_code, 401)
        self.server._entity_client.register_entity.assert_not_called()

    def test_timestamp_outside_the_window_is_refused(self):
        body = {**self.registration, "nonce": uuid.uuid4().hex, "timestamp": int(time.time() * 1000) - 3_600_000}
        message = json.dumps({**body, "action": "entity_register"}, sort_keys=True).encode("utf-8")
        body.update(signature=COLDKEY.sign(message).hex(), hotkey_signature=ENTITY.sign(message).hex())
        self.assertEqual(self._post("/entity/register", body).status_code, 401)

    def test_malformed_keys_and_signature_are_400(self):
        for field, value in (("entity_coldkey", "not-ss58"), ("entity_hotkey", "not-ss58"),
                             ("signature", "zz"), ("timestamp", "soon")):
            with self.subTest(field=field):
                body = _signed("entity_register", self.registration)
                body[field] = value
                self.assertEqual(self._post("/entity/register", body).status_code, 400)

    def test_set_endpoint_signs_the_url(self):
        body = _signed("set_endpoint", {**self.keys, "endpoint_url": "https://gw.example.com"})
        self.assertEqual(self._post("/entity/set-endpoint", body).status_code, 200)
        self.server._entity_client.set_endpoint_url.assert_called_once_with(
            entity_hotkey=ENTITY.ss58_address, endpoint_url="https://gw.example.com")

        altered = _signed("set_endpoint", {**self.keys, "endpoint_url": "https://gw.example.com"})
        altered["endpoint_url"] = "https://other.example.com"
        self.assertEqual(self._post("/entity/set-endpoint", altered).status_code, 401)
        self.assertEqual(self._post("/entity/set-endpoint", body).status_code, 401)  # nonce used
        self.server._entity_client.set_endpoint_url.assert_called_once()

    # ---------------------------------------------------------------- subaccount elimination

    def test_eliminate_takes_the_owning_entity_key_or_an_admin_key(self):
        body = {"entity_hotkey": ENTITY.ss58_address, "subaccount_id": 0}
        for key, status in (("entity-key", 200), ("admin", 200), ("other-entity-key", 403), ("operator-200", 403)):
            with self.subTest(key=key):
                self.assertEqual(self._post("/entity/subaccount/eliminate", body, key).status_code, status)
        self.assertEqual(self.server._entity_client.eliminate_subaccount.call_count, 2)

    def test_eliminate_field_types(self):
        for field, value in (("subaccount_id", "0"), ("subaccount_id", -1), ("subaccount_id", True),
                             ("subaccount_id", 1.5), ("reason", 5), ("reason", "x" * 257), ("entity_hotkey", 7)):
            with self.subTest(field=field, value=value):
                body = {"entity_hotkey": ENTITY.ss58_address, "subaccount_id": 0, field: value}
                self.assertEqual(self._post("/entity/subaccount/eliminate", body, "admin").status_code, 400)
        self.server._entity_client.eliminate_subaccount.assert_not_called()

    # ---------------------------------------------------------------- payout and entity list

    def test_payout_for_an_entity_key_covers_its_own_subaccounts(self):
        body = {"subaccount_uuid": "u", "start_time_ms": 0}
        for key, status in (("entity-key", 200), ("admin", 200), ("operator-200", 403), ("other-entity-key", 403)):
            with self.subTest(key=key):
                self.assertEqual(self._post("/entity/subaccount/payout", body, key).status_code, status)

    def test_entities_for_an_entity_key_lists_its_own_entity(self):
        own = self.client.get("/entities", headers={"Authorization": "Bearer entity-key"}).get_json()
        self.assertEqual(list(own["entities"]), [ENTITY.ss58_address])
        for key in ("admin", "operator-200"):
            with self.subTest(key=key):
                listed = self.client.get("/entities", headers={"Authorization": f"Bearer {key}"}).get_json()
                self.assertEqual(listed["entity_count"], 2)

    # ---------------------------------------------------------------- account rebuild

    def test_rebuild_takes_an_admin_key_and_typed_parameters(self):
        self.server._miner_account_client.get_account.return_value = None  # 404 once past the checks
        path = f"/admin/rebuild-account/{ENTITY.ss58_address}"
        self.assertEqual(self._post(path, {"preview": True}, "operator-200").status_code, 403)
        self.assertEqual(self._post(path, {"preview": True}, "admin").status_code, 404)
        for body in ({"preview": "false"}, {"preview": 0}, {"open_ms_after": "1"}, {"open_ms_after": True},
                     {"open_ms_after": 1.5}, ["preview"]):
            with self.subTest(body=body):
                self.assertEqual(self._post(path, body, "admin").status_code, 400)
        self.server._miner_account_client.rebuild_account_state_from_positions.assert_not_called()


if __name__ == "__main__":
    unittest.main()
