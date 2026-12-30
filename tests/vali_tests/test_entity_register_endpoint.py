"""
POST /entity/register on the validator REST server, against the real Flask handler with the entity client
mocked: the requests the CLI signs for each role, role and take validation, that role, take, nonce and timestamp
are covered by the coldkey signature, that each request is single use and neither it nor a /request-api-key
request verifies on the other endpoint, and the entity API key a success returns (the same one POST
/request-api-key issues, created once even under concurrent requests).
"""
import json
import os
import shutil
import tempfile
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock, patch

from bittensor_wallet import Keypair
from flask import Flask

from time_util.time_util import TimeUtil
from vali_objects.enums.entity_role_enum import EntityRole
from vali_objects.vali_config import ValiConfig
from vanta_api.nonce_manager import NonceManager
from vanta_api.validator_rest_server import ValidatorRestServer
from vanta_cli.src.commands.entity import registration_request

EM = EntityRole.ENTITY_MINER.value
PEM = EntityRole.PERMISSIONLESS_ENTITY_MINER.value


def _client(api_keys_file):
    """Flask test client for the endpoints, with the entity client and the ownership check mocked, and the API
    keys in `api_keys_file`."""
    server = object.__new__(ValidatorRestServer)
    server._entity_client = MagicMock()
    server._entity_client.register_entity.return_value = (True, "registered")
    server._entity_client.get_entity_data.return_value = {"entity_hotkey": "registered"}
    server._verify_coldkey_owns_hotkey = MagicMock(return_value=True)
    server.api_keys_file = api_keys_file
    server.api_key_to_alias = {}
    server.nonce_manager = NonceManager()
    server.network = "finney"
    app = Flask(__name__)
    app.config['TESTING'] = True
    app.route("/entity/register", methods=["POST"])(server.register_entity)
    app.route("/request-api-key", methods=["POST"])(server.request_entity_api_key)
    return server, app.test_client()


class TestEntityRegisterEndpoint(unittest.TestCase):

    def setUp(self):
        self.coldkey = Keypair.create_from_uri("//Alice")
        self.hotkey = Keypair.create_from_uri("//Bob")
        self.tmp_dir = tempfile.mkdtemp()
        self.api_keys_file = os.path.join(self.tmp_dir, "api_keys.json")
        self.server, self.client = _client(self.api_keys_file)
        self.register = self.server._entity_client.register_entity

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def _stored_keys(self):
        with open(self.api_keys_file) as f:
            return json.load(f)

    def _signed(self, fields, action="entity_register", **tampered):
        """`fields` signed by the coldkey and the hotkey with the unsent action, then `tampered` applied after signing."""
        message = json.dumps({**fields, "action": action}, sort_keys=True).encode("utf-8")
        body = {**fields, "signature": self.coldkey.sign(message).hex(),
                "hotkey_signature": self.hotkey.sign(message).hex(), "version": ValiConfig.VANTA_CLI_MINIMUM_VERSION}
        body.update(tampered)
        return body

    def _keys(self):
        """The fields /request-api-key signs: the keys, plus a fresh nonce and timestamp."""
        return {"entity_coldkey": self.coldkey.ss58_address, "entity_hotkey": self.hotkey.ss58_address,
                "network": "finney", "nonce": uuid.uuid4().hex, "timestamp": TimeUtil.now_in_millis()}

    def _base(self, role=EM):
        """The fields a registration signs."""
        return {**self._keys(), "role": role}

    def _post(self, body):
        response = self.client.post("/entity/register", json=body)
        return response.status_code, response.get_json()

    def test_the_entity_miner_request_the_cli_signs_is_accepted(self):
        payload = {**registration_request(self.coldkey, self.hotkey, "finney"), "version": ValiConfig.VANTA_CLI_MINIMUM_VERSION}
        self.assertEqual(payload["role"], EM)
        self.assertNotIn("pem_take", payload)
        status, reply = self._post(payload)
        self.assertEqual(status, 200, reply)
        self.assertEqual(reply["role"], EM)
        self.register.assert_called_once_with(entity_hotkey=self.hotkey.ss58_address, role=EM, pem_take=None)

    def test_the_permissionless_request_the_cli_signs_is_accepted(self):
        payload = {**registration_request(self.coldkey, self.hotkey, "finney", PEM, 0.2),
                   "version": ValiConfig.VANTA_CLI_MINIMUM_VERSION}
        status, reply = self._post(payload)
        self.assertEqual(status, 200, reply)
        self.assertEqual(reply["role"], PEM)
        self.register.assert_called_once_with(entity_hotkey=self.hotkey.ss58_address, role=PEM, pem_take=0.2)

    def test_an_entity_miner_registration_is_accepted_when_signed(self):
        status, reply = self._post(self._signed(self._base()))
        self.assertEqual(status, 200, reply)
        self.register.assert_called_once_with(entity_hotkey=self.hotkey.ss58_address, role=EM, pem_take=None)

    def test_missing_fields_are_400(self):
        for field in ("entity_coldkey", "entity_hotkey", "role", "network", "nonce", "timestamp", "signature",
                      "hotkey_signature"):
            with self.subTest(field=field):
                body = self._signed(self._base())
                del body[field]
                status, reply = self._post(body)
                self.assertEqual(status, 400, reply)
                self.assertIn(field, reply["error"])
        self.register.assert_not_called()

    def test_a_request_is_single_use_and_fresh(self):
        body = self._signed(self._base())
        self.assertEqual(self._post(body)[0], 200)
        status, reply = self._post(body)
        self.assertEqual(status, 401, reply)
        self.assertIn("Nonce already used", reply["error"])
        stale = self._signed({**self._base(), "timestamp": TimeUtil.now_in_millis() - 10 * 60 * 1000})
        status, reply = self._post(stale)
        self.assertEqual(status, 401, reply)
        self.assertIn("expired", reply["error"])
        self.assertEqual(self.register.call_count, 1)

    def test_nonce_and_timestamp_are_signed(self):
        for field in ("nonce", "timestamp"):
            with self.subTest(tampered=field):
                fields = self._base()
                changed = "another-nonce" if field == "nonce" else fields["timestamp"] + 1
                status, reply = self._post(self._signed(fields, **{field: changed}))
                self.assertEqual(status, 401, reply)
        self.register.assert_not_called()

    def test_a_request_signed_for_another_network_is_refused(self):
        # A testnet body, signed by a coldkey that owns the hotkey on both networks, sent to mainnet
        testnet_registration = self._signed({**self._base(PEM), "pem_take": 0.2, "network": "test"})
        status, reply = self._post(testnet_registration)
        self.assertEqual(status, 400, reply)
        self.assertIn("network test", reply["error"])
        testnet_api_key = self._signed({**self._keys(), "network": "test"})
        del testnet_api_key["version"]
        response = self.client.post("/request-api-key", json=testnet_api_key)
        self.assertEqual(response.status_code, 400, response.get_json())
        self.register.assert_not_called()

    def test_network_is_signed(self):
        # Signed for testnet, relabelled as mainnet: the network check passes, the signature does not
        status, reply = self._post(self._signed({**self._base(), "network": "test"}, network="finney"))
        self.assertEqual(status, 401, reply)
        self.register.assert_not_called()

    def test_a_request_signed_before_the_server_started_is_refused(self):
        body = self._signed(self._base())
        self.server.nonce_manager = NonceManager()
        self.server.nonce_manager.started_ms = body["timestamp"] + 1
        status, reply = self._post(body)
        self.assertEqual(status, 401, reply)
        self.assertIn("before the server restarted", reply["error"])
        self.register.assert_not_called()

    def test_an_api_key_request_does_not_verify_as_a_registration(self):
        # A /request-api-key body signs no role. Sent to /entity/register with a role added, or without one
        api_key_body = {**self._api_key_request(), "hotkey_signature": "00" * 64}
        status, reply = self._post({**api_key_body, "role": EM, "version": ValiConfig.VANTA_CLI_MINIMUM_VERSION})
        self.assertEqual(status, 401, reply)
        status, reply = self._post({**api_key_body, "version": ValiConfig.VANTA_CLI_MINIMUM_VERSION})
        self.assertEqual(status, 400, reply)
        self.register.assert_not_called()

    def test_a_registration_does_not_verify_as_an_api_key_request(self):
        registration = self._signed(self._base())
        response = self.client.post("/request-api-key", json={k: v for k, v in registration.items() if k != "role"})
        self.assertEqual(response.status_code, 401, response.get_json())

    def test_role_and_take_must_be_signed(self):
        for body in (
            # Signed as an entity miner, sent as a permissionless entity miner
            self._signed(self._base(), role=PEM, pem_take=0.2),
            # Signed at one take, sent at another
            self._signed({**self._base(PEM), "pem_take": 0.5}, pem_take=0.2),
            # Signed as a permissionless entity miner, sent as an entity miner
            self._signed({**self._base(PEM), "pem_take": 0.2}, role=EM, pem_take=None),
        ):
            with self.subTest(body=body):
                if body.get("pem_take") is None:
                    body.pop("pem_take", None)
                status, reply = self._post(body)
                self.assertEqual(status, 401, reply)
        self.register.assert_not_called()

    def test_role_and_take_are_validated_before_the_signature(self):
        for fields in (
            {"role": "pem", "pem_take": 0.2},
            {"role": PEM},
            {"role": PEM, "pem_take": "0.2"},
            {"role": PEM, "pem_take": True},
            {"role": PEM, "pem_take": 0.1},
            {"role": PEM, "pem_take": 1.01},
            {"role": EM, "pem_take": 0.2},
        ):
            with self.subTest(fields=fields):
                status, reply = self._post(self._signed({**self._base(), **fields}))
                self.assertEqual(status, 400, reply)
        self.server._verify_coldkey_owns_hotkey.assert_not_called()
        self.register.assert_not_called()

    def test_a_coldkey_that_does_not_own_the_hotkey_is_refused(self):
        self.server._verify_coldkey_owns_hotkey.return_value = False
        status, reply = self._post(self._signed({**self._base(PEM), "pem_take": 0.2}))
        self.assertEqual(status, 403, reply)
        self.register.assert_not_called()

    def test_a_refusal_from_the_entity_manager_is_400(self):
        self.register.return_value = (False, "Maximum number of entities reached")
        status, reply = self._post(self._signed({**self._base(PEM), "pem_take": 1.0}))
        self.assertEqual(status, 400)
        self.assertIn("Maximum number of entities", reply["error"])
        self.register.assert_called_once()

    # ==================== The entity API key ====================

    def _api_key_request(self):
        fields = self._keys()
        message = json.dumps({**fields, "action": "request_api_key"}, sort_keys=True).encode("utf-8")
        return {**fields, "signature": self.coldkey.sign(message).hex()}

    def test_request_api_key_is_single_use_and_needs_a_nonce(self):
        body = self._api_key_request()
        self.assertEqual(self.client.post("/request-api-key", json=body).status_code, 200)
        response = self.client.post("/request-api-key", json=body)
        self.assertEqual(response.status_code, 401, response.get_json())
        self.assertIn("Nonce already used", response.get_json()["error"])
        for field in ("nonce", "timestamp"):
            with self.subTest(missing=field):
                body = self._api_key_request()
                del body[field]
                response = self.client.post("/request-api-key", json=body)
                self.assertEqual(response.status_code, 400)
                self.assertIn(field, response.get_json()["error"])

    def test_a_success_returns_the_entity_api_key(self):
        code, reply = self._post(self._signed({**self._base(PEM), "pem_take": 0.2}))
        self.assertEqual(code, 200, reply)
        self.assertTrue(reply["api_key"])
        stored = self._stored_keys()[self.hotkey.ss58_address]
        self.assertEqual(stored["key"], reply["api_key"])
        self.assertEqual(stored["tier"], ValiConfig.SUBACCOUNT_SUBSCRIPTION_TIER)

    def test_every_registration_and_request_api_key_return_the_same_key(self):
        first = self._post(self._signed({**self._base(PEM), "pem_take": 0.2}))[1]["api_key"]
        # Adding the other role, before the alias map has reloaded the file
        second = self._post(self._signed(self._base()))[1]["api_key"]
        response = self.client.post("/request-api-key", json=self._api_key_request())
        self.assertEqual(response.status_code, 200, response.get_json())
        self.assertEqual({first, second, response.get_json()["api_key"]}, {first})
        self.assertEqual(len(self._stored_keys()), 1)

    def test_a_key_already_issued_is_returned(self):
        self.server.api_key_to_alias = {"an-existing-key": self.hotkey.ss58_address}
        code, reply = self._post(self._signed(self._base()))
        self.assertEqual(code, 200, reply)
        self.assertEqual(reply["api_key"], "an-existing-key")
        self.assertFalse(os.path.exists(self.api_keys_file))

    def test_a_key_that_cannot_be_issued_leaves_the_registration_standing(self):
        with patch("vanta_api.validator_rest_server.ValiBkpUtils.write_file", side_effect=OSError("disk full")):
            code, reply = self._post(self._signed({**self._base(PEM), "pem_take": 0.2}))
        self.assertEqual(code, 200, reply)
        self.assertEqual(reply["status"], "success")
        self.assertIsNone(reply["api_key"])
        self.assertIn("/request-api-key", reply["api_key_error"])

    def test_a_failed_registration_returns_no_key(self):
        self.register.return_value = (False, "Insufficient collateral")
        code, reply = self._post(self._signed(self._base()))
        self.assertEqual(code, 400)
        self.assertNotIn("api_key", reply)
        self.assertFalse(os.path.exists(self.api_keys_file))

    def test_concurrent_requests_create_one_key(self):
        bodies = [self._signed(self._base()) if i % 2 else self._api_key_request() for i in range(16)]

        def send(i_body):
            i, body = i_body
            path = "/request-api-key" if i % 2 == 0 else "/entity/register"
            response = self.server_app_client().post(path, json=body)
            return response.get_json()["api_key"]

        with ThreadPoolExecutor(max_workers=8) as pool:
            keys = set(pool.map(send, enumerate(bodies)))
        self.assertEqual(len(keys), 1)
        self.assertEqual(self._stored_keys()[self.hotkey.ss58_address]["key"], keys.pop())

    def server_app_client(self):
        # One test client per request: Flask test clients are not shared across threads
        app = Flask(__name__)
        app.config['TESTING'] = True
        app.route("/entity/register", methods=["POST"])(self.server.register_entity)
        app.route("/request-api-key", methods=["POST"])(self.server.request_entity_api_key)
        return app.test_client()


if __name__ == "__main__":
    unittest.main()
