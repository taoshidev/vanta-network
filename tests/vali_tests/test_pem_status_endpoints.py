"""
POST /entity/close and the admin blacklist endpoints on the validator REST server, against the real Flask handlers
with the entity client mocked: the close is signed by the entity's coldkey for this network, single use, and its
signature verifies on no other endpoint; the blacklist endpoints need a tier-500 key.
"""
import json
import unittest
import uuid
from unittest.mock import MagicMock

from bittensor_wallet import Keypair
from flask import Flask

from time_util.time_util import TimeUtil
from vali_objects.vali_config import ValiConfig
from vanta_api.nonce_manager import NonceManager
from vanta_api.validator_rest_server import ValidatorRestServer
from vanta_cli.src.commands.entity import close_request

KEYS = {"admin": 500, "entity": 200}


def _client():
    server = object.__new__(ValidatorRestServer)
    server._entity_client = MagicMock()
    server._entity_client.close_permissionless_entity_miner.return_value = (True, "closed")
    server._entity_client.set_pem_blacklisted.return_value = (True, "done")
    server._entity_client.get_pem_blacklist.return_value = {"5Gpem": {"blacklisted_at_ms": 1}}
    server._verify_coldkey_owns_hotkey = MagicMock(return_value=True)
    server.nonce_manager = NonceManager()
    server.network = "finney"
    server.api_key_to_alias = {}
    server.is_valid_api_key = lambda key: key in KEYS
    server.can_access_tier = lambda key, tier: key in KEYS and KEYS[key] >= tier
    app = Flask(__name__)
    app.config['TESTING'] = True
    app.route("/entity/close", methods=["POST"])(server.close_permissionless_entity_miner)
    app.route("/request-api-key", methods=["POST"])(server.request_entity_api_key)
    app.route("/admin/entity-blacklist", methods=["GET"])(server.get_pem_blacklist)
    app.route("/admin/entity-blacklist", methods=["POST"])(server.set_pem_blacklisted)
    app.route("/admin/entity-blacklist/<hotkey>", methods=["DELETE"])(server.remove_pem_blacklisted)
    return server, app.test_client()


class TestCloseEndpoint(unittest.TestCase):

    def setUp(self):
        self.coldkey = Keypair.create_from_uri("//Alice")
        self.hotkey = Keypair.create_from_uri("//Bob")
        self.server, self.client = _client()
        self.close = self.server._entity_client.close_permissionless_entity_miner

    def _signed(self, close_pem=True, **overrides):
        fields = {"entity_coldkey": self.coldkey.ss58_address, "entity_hotkey": self.hotkey.ss58_address,
                  "network": "finney", "nonce": uuid.uuid4().hex, "timestamp": TimeUtil.now_in_millis()}
        fields.update(overrides)
        signed = {**fields, "close_pem": True} if close_pem else fields
        return {**fields, "signature": self.coldkey.sign(json.dumps(signed, sort_keys=True).encode()).hex()}

    def _post(self, path, body):
        response = self.client.post(path, json=body)
        return response.status_code, response.get_json()

    def test_the_request_the_cli_signs_closes_the_pem(self):
        status, reply = self._post("/entity/close", close_request(self.coldkey, self.hotkey.ss58_address, "finney"))
        self.assertEqual(status, 200, reply)
        self.close.assert_called_once_with(self.hotkey.ss58_address)

    def test_a_request_is_single_use(self):
        body = self._signed()
        self.assertEqual(self._post("/entity/close", body)[0], 200)
        status, reply = self._post("/entity/close", body)
        self.assertEqual(status, 401)
        self.close.assert_called_once()

    def test_another_network_or_a_tampered_request_is_refused(self):
        self.assertEqual(self._post("/entity/close", close_request(self.coldkey, self.hotkey.ss58_address, "test"))[0], 400)
        body = self._signed()
        body["entity_hotkey"] = Keypair.create_from_uri("//Charlie").ss58_address
        self.assertEqual(self._post("/entity/close", body)[0], 401)
        self.close.assert_not_called()

    def test_no_other_endpoints_signature_closes_and_a_close_opens_no_api_key(self):
        # The same fields without close_pem are what /request-api-key signs
        status, _ = self._post("/entity/close", self._signed(close_pem=False))
        self.assertEqual(status, 401)
        self.close.assert_not_called()
        status, _ = self._post("/request-api-key", self._signed())
        self.assertEqual(status, 401)

    def test_a_refusal_is_400(self):
        self.close.return_value = (False, "is already closed")
        status, reply = self._post("/entity/close", self._signed())
        self.assertEqual(status, 400)
        self.assertIn("already closed", reply["error"])


class TestBlacklistEndpoints(unittest.TestCase):

    def setUp(self):
        self.server, self.client = _client()
        self.set_blacklisted = self.server._entity_client.set_pem_blacklisted

    def _call(self, method, path, key, body=None):
        response = getattr(self.client, method)(path, json=body, headers={"Authorization": f"Bearer {key}"})
        return response.status_code, response.get_json()

    def test_only_an_admin_key_reads_or_changes_the_blacklist(self):
        for method, path, body in (("get", "/admin/entity-blacklist", None),
                                   ("post", "/admin/entity-blacklist", {"hotkey": "5Gpem"}),
                                   ("delete", "/admin/entity-blacklist/5Gpem", None)):
            with self.subTest(method=method):
                self.assertEqual(self._call(method, path, "entity", body)[0], 403)
                self.assertEqual(self._call(method, path, "unknown", body)[0], 401)
        self.set_blacklisted.assert_not_called()

    def test_an_admin_blacklists_lifts_and_lists(self):
        status, reply = self._call("post", "/admin/entity-blacklist", "admin", {"hotkey": "5Gpem"})
        self.assertEqual(status, 200, reply)
        self.set_blacklisted.assert_called_with("5Gpem", True)
        status, reply = self._call("delete", "/admin/entity-blacklist/5Gpem", "admin")
        self.assertEqual(status, 200, reply)
        self.set_blacklisted.assert_called_with("5Gpem", False)
        status, reply = self._call("get", "/admin/entity-blacklist", "admin")
        self.assertEqual(reply["blacklist"], {"5Gpem": {"blacklisted_at_ms": 1}})

    def test_a_missing_hotkey_is_400_and_lifting_one_not_blacklisted_is_404(self):
        self.assertEqual(self._call("post", "/admin/entity-blacklist", "admin", {})[0], 400)
        self.set_blacklisted.return_value = (False, "5Gpem is not blacklisted")
        self.assertEqual(self._call("delete", "/admin/entity-blacklist/5Gpem", "admin")[0], 404)


if __name__ == "__main__":
    unittest.main()
