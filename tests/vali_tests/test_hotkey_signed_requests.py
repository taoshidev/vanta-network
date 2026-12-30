"""
POST /collateral/withdraw, /entity/register and /account/open carry the hotkey's signature of the message its coldkey
signs. The validator REST server's real handlers run, with the clients behind them mocked and the coldkey owning every
hotkey on chain: a request without that signature, with another one, for a hotkey nobody holds the key of, or naming
the hotkey in another SS58 form reaches no service. An opening that names the miner's own burns needs the coldkey's
signature alone.
"""
import json
import threading
import unittest
import uuid
from unittest.mock import MagicMock, create_autospec, patch

from bittensor_wallet import Keypair
from flask import Flask
from scalecodec.utils.ss58 import ss58_encode
from typer.testing import CliRunner

from time_util.time_util import TimeUtil
from vali_objects.contract.contract_client import ContractClient
from vali_objects.vali_config import ValiConfig
from vanta_api.nonce_manager import NonceManager
from vanta_api.validator_rest_server import ValidatorRestServer
from vanta_cli import main
from vanta_cli.src.commands import collateral
from vanta_cli.src.config import VANTA_CLI_VERSION

COLDKEY, HOTKEY, OTHER = (Keypair.create_from_uri(uri) for uri in ("//Alice", "//Bob", "//Charlie"))
# HOTKEY's address with another network's prefix, and with the standard prefix written in two bytes
OTHER_FORMS = ("14E5nqKAp3oAJcmzgZhUD2RcptBeUBScxKHgJKU4HPNcKVf3", "Zp4NXc3YagtBH48MLnfiTuWa115VmDWPUXAwn256NyTrKoYfP")
WITHDRAW, REGISTER, OPEN = "/collateral/withdraw", "/entity/register", "/account/open"


def _request(path, hotkey=HOTKEY.ss58_address, signer=HOTKEY, **signed):
    """A request for `hotkey` that COLDKEY signed, carrying `signer`'s signature as the hotkey's."""
    keys = {"miner_coldkey": COLDKEY.ss58_address, "miner_hotkey": hotkey}
    fields, action = {
        WITHDRAW: ({**keys, "amount": 1.0}, {}),
        REGISTER: ({"entity_coldkey": COLDKEY.ss58_address, "entity_hotkey": hotkey, "role": "entity_miner",
                    "network": "finney"}, {"action": "entity_register"}),
        OPEN: ({**keys, "leverage_tier": 3}, {"action": "account_open"}),
    }[path]
    fields = {**fields, "nonce": uuid.uuid4().hex, "timestamp": TimeUtil.now_in_millis(), **signed}
    message = json.dumps({**fields, **action}, sort_keys=True).encode("utf-8")
    return {**fields, "signature": COLDKEY.sign(message).hex(), "hotkey_signature": signer.sign(message).hex(),
            "version": ValiConfig.VANTA_CLI_MINIMUM_VERSION}


class TestHotkeySignedRequests(unittest.TestCase):

    def setUp(self):
        server = object.__new__(ValidatorRestServer)
        server._contract_client = create_autospec(ContractClient, instance=True)
        server._contract_client.process_withdrawal_request.return_value = {"successfully_processed": True}
        server._contract_client.open_standard_miner_account.return_value = (True, "opened", {})
        server._entity_client = MagicMock()
        server._entity_client.register_entity.return_value = (True, "registered")
        server._verify_coldkey_owns_hotkey = MagicMock(return_value=True)
        server.api_key_to_alias = {"key": HOTKEY.ss58_address}
        server.network = "finney"
        server.nonce_manager = NonceManager()
        server.burn_open_nonce_manager = NonceManager(ttl_ms=ValiConfig.STANDARD_MINER_BURN_OPEN_TTL_MS,
                                                      refuse_signed_before_start=False)
        server._burn_open_newest, server._burn_open_newest_lock = {}, threading.Lock()
        app = Flask(__name__)
        app.config["TESTING"] = True
        app.route(WITHDRAW, methods=["POST"])(server.withdraw_collateral)
        app.route(REGISTER, methods=["POST"])(server.register_entity)
        app.route(OPEN, methods=["POST"])(server.open_account)
        self.client = app.test_client()
        self.services = {WITHDRAW: server._contract_client.process_withdrawal_request,
                         REGISTER: server._entity_client.register_entity,
                         OPEN: server._contract_client.open_standard_miner_account}

    def _accepted(self, path, body):
        response = self.client.post(path, json=body)
        self.assertEqual(response.status_code, 200, response.get_json())
        self.services[path].assert_called_once()
        self.services[path].reset_mock()

    def _refused(self, path, status, body):
        response = self.client.post(path, json=body)
        self.assertEqual(response.status_code, status, response.get_json())
        self.services[path].assert_not_called()
        return response.get_json()["error"]

    def test_a_request_both_keys_signed_is_accepted(self):
        for path in self.services:
            with self.subTest(path=path):
                self._accepted(path, _request(path))
                body = _request(path)
                self._accepted(path, {**body, "hotkey_signature": "0x" + body["hotkey_signature"]})

    def test_without_the_hotkeys_signature_the_refusal_says_how_to_update(self):
        for path in self.services:
            with self.subTest(path=path):
                body = _request(path)
                del body["hotkey_signature"]
                error = self._refused(path, 400, body)
                self.assertIn("hotkey_signature", error)
                self.assertIn(f"update vanta-cli to {VANTA_CLI_VERSION}", error)

    def test_any_other_signature_is_refused(self):
        for path in self.services:
            body = _request(path)
            for name, signature in (("the coldkey's", body["signature"]),
                                    ("another key's", _request(path, signer=OTHER)["hotkey_signature"]),
                                    ("the hotkey's of another request", _request(path)["hotkey_signature"]),
                                    ("cut short", body["hotkey_signature"][:-2]), ("not hex", "zz"), ("empty", ""),
                                    ("null", None), ("a number", 5)):
                with self.subTest(path=path, signature=name):
                    error = self._refused(path, 401, {**body, "hotkey_signature": signature})
                    self.assertIn("Invalid hotkey signature", error)

    def test_a_hotkey_nobody_holds_the_key_of_is_refused_though_the_coldkey_owns_it(self):
        made_up = ss58_encode(bytes(range(32)), 42)
        for path in self.services:
            for signer in (COLDKEY, HOTKEY):
                with self.subTest(path=path, signer=signer.ss58_address):
                    self._refused(path, 401, _request(path, made_up, signer))

    def test_the_hotkey_is_named_in_its_standard_form(self):
        # Records are kept under the standard form: open positions, a drawdown or a fee owed are not found under another
        for form in OTHER_FORMS:
            self.assertEqual(Keypair(ss58_address=form).public_key, HOTKEY.public_key)
            for path in self.services:
                with self.subTest(path=path, form=form):
                    self._refused(path, 401, _request(path, form))

    def test_an_opening_on_the_miners_own_burns_needs_the_coldkey_alone(self):
        for field in ("burn_extrinsics", "burn_tx_hashes"):
            with self.subTest(field=field):
                body = _request(OPEN, **{field: ["0x" + "ab" * 32], "netuid": 8})
                del body["hotkey_signature"]
                self._accepted(OPEN, body)

    def test_the_withdrawal_the_cli_sends_is_accepted(self):
        sent = {}

        def api(endpoint, payload=None, **_):
            sent[endpoint] = payload
            return {"successfully_processed": True, "withdrawal_amount": 1.0, "returned_amount": 1.0}

        wallet = MagicMock(hotkey=HOTKEY)
        wallet.get_coldkey.return_value = COLDKEY
        with patch.object(collateral, "wallet_ask", return_value=wallet), \
                patch.object(collateral.getpass, "getpass", return_value="password"), \
                patch.object(collateral, "make_api_request", side_effect=api):
            result = CliRunner().invoke(main.app, ["collateral", "withdraw", "--amount", "1"], input="y\n")
        self.assertIn("Withdrew 1.0 Theta", result.output)
        self._accepted(WITHDRAW, {**sent[WITHDRAW], "version": VANTA_CLI_VERSION})


if __name__ == "__main__":
    unittest.main()
