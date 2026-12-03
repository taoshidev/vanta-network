"""
The permissionless entity miner's relay (docs/pem_envelope.md): POST /api/pem/submit-order on the entity miner
REST server, against the real Flask handler with the order placer mocked, and PropNetOrderPlacer putting the
envelope on the SendSignal it sends to validators.
"""
import json
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from bittensor_wallet import Keypair
from flask import Flask

from miner_objects.prop_net_order_placer import PropNetOrderPlacer
from shared_objects.pem_envelope import build_payload, sign_payload
from time_util.time_util import TimeUtil
from vali_objects.enums.execution_type_enum import ExecutionType
from vali_objects.vali_config import ValiConfig, TradePair
from vali_objects.vali_dataclasses.order_signal import Signal
from vanta_api.entity_miner_rest_server import EntityMinerRestServer
from vanta_api.miner_rest_server import MinerRestServer

TRADER = Keypair.create_from_uri("//Alice")
PEM = Keypair.create_from_uri("//Bob")
OTHER_PEM = Keypair.create_from_uri("//Charlie")
MARKET = {"execution_type": "MARKET", "trade_pair": "BTCUSDC", "order_type": "LONG", "leverage": 0.1}
API_KEY = "a-key"
RELAYED = {"success": True, "order_uuid": "order-1", "order_json": "{}", "error_message": "",
           "processing_time": 0.1, "message": "Order successfully processed by Vanta Network"}


def _client(order_placer):
    gw = object.__new__(EntityMinerRestServer)
    gw.order_placer = order_placer
    gw.is_valid_api_key = lambda key: key == API_KEY
    app = Flask(__name__)
    app.config['TESTING'] = True
    app.route("/api/pem/submit-order", methods=["POST"])(gw.pem_submit_order_endpoint)
    return app.test_client()


class TestPemSubmitOrderEndpoint(unittest.TestCase):

    def setUp(self):
        self.placer = MagicMock()
        self.placer.wallet.hotkey.ss58_address = PEM.ss58_address
        self.placer.config.netuid = 8
        self.placer.process_a_signal_for_rest.return_value = dict(RELAYED)
        self.client = _client(self.placer)
        self.relay = self.placer.process_a_signal_for_rest

    def _envelope(self, signal=MARKET, relay=PEM, netuid=8, order_uuid="order-1", timestamp_ms=None):
        payload = build_payload(TRADER.ss58_address, relay.ss58_address, signal, netuid, order_uuid, timestamp_ms)
        return {"origin_payload": payload, "origin_signature": sign_payload(payload, TRADER)}

    def _post(self, body, api_key=API_KEY):
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        response = self.client.post("/api/pem/submit-order", json=body, headers=headers)
        return response.status_code, response.get_json()

    def assertRefused(self, body, reason, status=400):
        code, reply = self._post(body)
        self.assertEqual(code, status, reply)
        self.assertFalse(reply.get("success", False))
        self.assertIn(reason, reply["error"])
        self.relay.assert_not_called()

    def test_a_valid_envelope_is_relayed_unchanged(self):
        body = self._envelope()
        code, reply = self._post(body)
        self.assertEqual(code, 200, reply)
        self.assertTrue(reply["success"])
        self.assertEqual(reply["origin_hotkey"], TRADER.ss58_address)
        self.assertEqual(reply["relay_hotkey"], PEM.ss58_address)

        kwargs = self.relay.call_args.kwargs
        self.assertEqual(kwargs["origin_payload"], body["origin_payload"])
        self.assertEqual(kwargs["origin_signature"], body["origin_signature"])
        self.assertEqual(kwargs["order_uuid"], "order-1")
        self.assertEqual(kwargs["signal"].trade_pair, TradePair.BTCUSDC)
        self.assertEqual(kwargs["signal"].execution_type, ExecutionType.MARKET)
        self.assertNotIn("subaccount_id", kwargs)

    def test_a_validator_rejection_is_400_with_the_validators_reply(self):
        self.relay.return_value = {**RELAYED, "success": False, "error_message": "Miner has been eliminated"}
        code, reply = self._post(self._envelope())
        self.assertEqual(code, 400)
        self.assertEqual(reply["error_message"], "Miner has been eliminated")

    def test_an_order_that_could_not_be_confirmed_is_503(self):
        self.relay.return_value = {**RELAYED, "success": False, "retryable": True,
                                   "error_message": "Failed to connect to Vanta Network, please try again soon"}
        code, reply = self._post(self._envelope())
        self.assertEqual(code, 503)
        self.assertTrue(reply["retryable"])

    def test_an_error_while_relaying_is_500(self):
        self.relay.side_effect = RuntimeError("no validators")
        code, reply = self._post(self._envelope())
        self.assertEqual(code, 500)
        self.assertIn("no validators", reply["error"])

    def test_without_a_valid_api_key(self):
        for key in (None, "wrong"):
            with self.subTest(key=key):
                code, _ = self._post(self._envelope(), api_key=key)
                self.assertEqual(code, 401)
        self.relay.assert_not_called()

    def test_without_an_order_placer(self):
        code, _ = _client(None).post("/api/pem/submit-order", json=self._envelope(),
                                     headers={"Authorization": API_KEY}).status_code, None
        self.assertEqual(code, 503)

    def test_a_body_that_is_not_an_object(self):
        for body in ([1, 2], "text", 42):
            with self.subTest(body=body):
                self.assertRefused(body, "JSON object")

    def test_a_bad_envelope(self):
        body = self._envelope()
        other = self._envelope(order_uuid="another")
        for bad in ({"origin_payload": body["origin_payload"]},
                    {"origin_signature": body["origin_signature"]},
                    {"origin_payload": body["origin_payload"], "origin_signature": other["origin_signature"]},
                    {"origin_payload": body["origin_payload"], "origin_signature": sign_payload(body["origin_payload"], PEM)}):
            with self.subTest(body=bad):
                self.assertRefused(bad, "Invalid order envelope")

    def test_an_envelope_for_another_relay(self):
        self.assertRefused(self._envelope(relay=OTHER_PEM), "not this miner's")

    def test_an_envelope_for_another_netuid(self):
        self.assertRefused(self._envelope(netuid=116), "netuid 116")

    def test_a_stale_or_future_envelope(self):
        now = TimeUtil.now_in_millis()
        for ts in (now - ValiConfig.PEM_ENVELOPE_MAX_AGE_MS - 5_000, now + ValiConfig.PEM_ENVELOPE_MAX_FUTURE_MS + 5_000):
            with self.subTest(timestamp_ms=ts):
                self.assertRefused(self._envelope(timestamp_ms=ts), "window")

    def test_an_invalid_signal(self):
        self.assertRefused(self._envelope(signal={"execution_type": "MARKET", "trade_pair": "BTCUSDC",
                                                  "order_type": "LONG", "leverage": 0.1, "value": 100.0}),
                           "Invalid signal data")


class TestOrderPlacerCarriesTheEnvelope(unittest.TestCase):

    def setUp(self):
        wallet = SimpleNamespace(hotkey=SimpleNamespace(ss58_address=PEM.ss58_address))
        config = SimpleNamespace(netuid=8, write_failed_signal_logs=False)
        self.placer = PropNetOrderPlacer(wallet, MagicMock(), config, is_testnet=False, running_unit_tests=True)
        self.sent = []

        async def send(synapse, mothership_axon, other_axons):
            self.sent.append(synapse)
            return {"success": True, "order_json": "{}", "error_message": ""}

        self.patches = [patch.object(self.placer, "_get_mothership_and_other_axons", return_value=(None, [])),
                        patch.object(self.placer, "_send_order", side_effect=send),
                        patch.object(self.placer, "write_signal_to_processed_directory"),
                        patch.object(self.placer, "write_signal_to_failure_directory")]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.placer.executor.shutdown(wait=False)

    def test_the_envelope_rides_on_send_signal_with_an_empty_signal(self):
        payload = build_payload(TRADER.ss58_address, PEM.ss58_address, MARKET, 8, "order-1")
        signature = sign_payload(payload, TRADER)
        result = self.placer.process_a_signal_for_rest("order-1", Signal(**MARKET), origin_payload=payload,
                                                       origin_signature=signature)
        self.assertTrue(result["success"], result)
        synapse = self.sent[0]
        self.assertEqual(synapse.origin_payload, payload)
        self.assertEqual(synapse.origin_signature, signature)
        self.assertEqual(synapse.signal, {})
        self.assertEqual(synapse.miner_order_uuid, "order-1")
        self.assertIsNone(synapse.subaccount_id)

    def test_an_order_without_an_envelope_is_unchanged(self):
        result = self.placer.process_a_signal_for_rest("order-2", Signal(**MARKET))
        self.assertTrue(result["success"], result)
        synapse = self.sent[0]
        self.assertIsNone(synapse.origin_payload)
        self.assertIsNone(synapse.origin_signature)
        self.assertEqual(synapse.signal["order_type"], "LONG")

    def test_an_unreachable_network_is_retryable(self):
        async def unreachable(synapse, mothership_axon, other_axons):
            return {"success": False, "order_json": "", "error_message": "Failed to connect", "retryable": True}

        with patch.object(self.placer, "_send_order", side_effect=unreachable):
            result = self.placer.process_a_signal_for_rest("order-3", Signal(**MARKET))
        self.assertFalse(result["success"])
        self.assertTrue(result["retryable"])

    def test_a_rejection_is_not_retryable(self):
        async def rejected(synapse, mothership_axon, other_axons):
            return {"success": False, "order_json": "", "error_message": "Miner has been eliminated", "retryable": False}

        with patch.object(self.placer, "_send_order", side_effect=rejected):
            result = self.placer.process_a_signal_for_rest("order-4", Signal(**MARKET))
        self.assertFalse(result["retryable"])

    def test_a_failure_while_sending_is_retryable(self):
        with patch.object(self.placer, "_send_order", side_effect=RuntimeError("dendrite crashed")):
            result = self.placer.process_a_signal_for_rest("order-5", Signal(**MARKET))
        self.assertFalse(result["success"])
        self.assertTrue(result["retryable"])


class TestSubmitOrderStatus(unittest.TestCase):
    """/api/submit-order maps the placer's result to a status the same way."""

    def setUp(self):
        server = object.__new__(MinerRestServer)
        server.order_placer = MagicMock()
        server.is_valid_api_key = lambda key: key == API_KEY
        app = Flask(__name__)
        app.config['TESTING'] = True
        app.route("/api/submit-order", methods=["POST"])(server.submit_order_endpoint)
        self.server, self.client = server, app.test_client()

    def _status(self, result):
        self.server.order_placer.process_a_signal_for_rest.return_value = result
        body = {"execution_type": "MARKET", "trade_pair": "BTCUSDC", "order_type": "LONG", "leverage": 0.1}
        return self.client.post("/api/submit-order", json=body, headers={"Authorization": API_KEY}).status_code

    def test_success_rejection_and_unconfirmed(self):
        self.assertEqual(self._status({**RELAYED}), 200)
        self.assertEqual(self._status({**RELAYED, "success": False, "retryable": False}), 400)
        self.assertEqual(self._status({**RELAYED, "success": False, "retryable": True}), 503)
        self.assertEqual(self._status({**RELAYED, "success": False}), 400)


class TestUnconfirmedStatus(unittest.TestCase):
    """A send whose outcome is unknown is filed as unconfirmed, and /api/order-status reports it so."""

    def setUp(self):
        wallet = SimpleNamespace(hotkey=SimpleNamespace(ss58_address=PEM.ss58_address))
        config = SimpleNamespace(netuid=8, write_failed_signal_logs=True)
        self.placer = PropNetOrderPlacer(wallet, MagicMock(), config, is_testnet=False, running_unit_tests=True)
        self.failures = []
        self.patches = [patch.object(self.placer, "_get_mothership_and_other_axons", return_value=(None, [])),
                        patch.object(self.placer, "write_signal_to_processed_directory")]
        for p in self.patches:
            p.start()
        self.placer.write_signal_to_failure_directory = lambda *a, **k: self.failures.append((a, k))

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.placer.executor.shutdown(wait=False)

    def _send(self, result):
        async def send(synapse, mothership_axon, other_axons):
            return result
        with patch.object(self.placer, "_send_order", side_effect=send):
            return self.placer.process_a_signal_for_rest("order-x", Signal(**MARKET))

    def test_a_refusal_is_filed_as_failed(self):
        self._send({"success": False, "order_json": "", "error_message": "Rate limited.", "retryable": False})
        self.assertFalse(self.failures[-1][1].get("unconfirmed"))

    def test_an_unconfirmed_send_is_filed_as_unconfirmed(self):
        self._send({"success": False, "order_json": "", "error_message": "Failed to connect", "retryable": True})
        self.assertTrue(self.failures[-1][1].get("unconfirmed"))

    def test_a_failure_while_sending_is_filed_as_unconfirmed(self):
        with patch.object(self.placer, "_send_order", side_effect=RuntimeError("dendrite crashed")):
            self.placer.process_a_signal_for_rest("order-y", Signal(**MARKET))
        self.assertTrue(self.failures[-1][1].get("unconfirmed"))

    def test_order_status_reports_unconfirmed(self):
        import os
        import tempfile
        from miner_config import MinerConfig
        tmp = tempfile.mkdtemp()
        failed_dir, processed_dir = os.path.join(tmp, "failed"), os.path.join(tmp, "processed")
        os.makedirs(failed_dir)
        os.makedirs(processed_dir)
        with open(os.path.join(failed_dir, "maybe-live"), "w") as f:
            json.dump({"original_signal": MARKET, "error_message": "Failed to connect", "unconfirmed": True}, f)
        with open(os.path.join(failed_dir, "refused"), "w") as f:
            json.dump({"original_signal": MARKET, "error_message": "Rate limited."}, f)
        server = object.__new__(MinerRestServer)
        server.is_valid_api_key = lambda key: key == API_KEY
        app = Flask(__name__)
        app.route("/api/order-status/<order_uuid>", methods=["GET"])(server.order_status_endpoint)
        client = app.test_client()
        with patch.object(MinerConfig, "get_miner_failed_signals_dir", return_value=failed_dir), \
                patch.object(MinerConfig, "get_miner_processed_signals_dir", return_value=processed_dir):
            unconfirmed = client.get("/api/order-status/maybe-live", headers={"Authorization": API_KEY}).get_json()
            refused = client.get("/api/order-status/refused", headers={"Authorization": API_KEY}).get_json()
        self.assertEqual(unconfirmed["status"], "unconfirmed")
        self.assertEqual(refused["status"], "failed")


class TestRefusalCodes(unittest.TestCase):
    """The gateway's own refusal codes, and the validators' codes passed through the placer."""

    def setUp(self):
        self.placer = MagicMock()
        self.placer.wallet.hotkey.ss58_address = PEM.ss58_address
        self.placer.config.netuid = 8
        self.placer.process_a_signal_for_rest.return_value = dict(RELAYED)
        self.client = _client(self.placer)

    def _post(self, body):
        response = self.client.post("/api/pem/submit-order", json=body, headers={"Authorization": API_KEY})
        return response.status_code, response.get_json()

    def _envelope(self, **kwargs):
        args = dict(signal=MARKET, relay=PEM, netuid=8, order_uuid="order-1", timestamp_ms=None)
        args.update(kwargs)
        payload = build_payload(TRADER.ss58_address, args["relay"].ss58_address, args["signal"], args["netuid"],
                                args["order_uuid"], args["timestamp_ms"])
        return {"origin_payload": payload, "origin_signature": sign_payload(payload, TRADER)}

    def test_the_gateways_own_refusals(self):
        now = TimeUtil.now_in_millis()
        body = self._envelope()
        cases = [
            ([1, 2], "invalid_request"),
            ({**body, "origin_signature": sign_payload(body["origin_payload"], PEM)}, "invalid_envelope"),
            (self._envelope(relay=OTHER_PEM), "relay_mismatch"),
            (self._envelope(netuid=116), "wrong_netuid"),
            (self._envelope(timestamp_ms=now - ValiConfig.PEM_ENVELOPE_MAX_AGE_MS - 5_000), "envelope_expired"),
            (self._envelope(signal={**MARKET, "value": 100.0}), "invalid_signal"),
        ]
        for request_body, code in cases:
            with self.subTest(code=code):
                status, reply = self._post(request_body)
                self.assertEqual(status, 400, reply)
                self.assertEqual(reply["error_code"], code)

    def test_a_validator_code_is_passed_through(self):
        self.placer.process_a_signal_for_rest.return_value = {
            **RELAYED, "success": False, "retryable": False, "error_code": "relay_rate_limited",
            "error_message": "Relay rate limited. Please wait 12 seconds before relaying another order."}
        status, reply = self._post(self._envelope())
        self.assertEqual(status, 400)
        self.assertEqual(reply["error_code"], "relay_rate_limited")
        self.assertIn("12 seconds", reply["error_message"])

    def test_no_order_placer_is_unavailable(self):
        response = _client(None).post("/api/pem/submit-order", json=self._envelope(), headers={"Authorization": API_KEY})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.get_json()["error_code"], "unavailable")


class TestPlacerCodes(unittest.TestCase):
    """The placer keeps the validator's code, and codes its own outcomes."""

    def setUp(self):
        wallet = SimpleNamespace(hotkey=SimpleNamespace(ss58_address=PEM.ss58_address))
        config = SimpleNamespace(netuid=8, write_failed_signal_logs=False)
        self.placer = PropNetOrderPlacer(wallet, MagicMock(), config, is_testnet=False, running_unit_tests=True)
        self.patches = [patch.object(self.placer, "_get_mothership_and_other_axons", return_value=(None, [])),
                        patch.object(self.placer, "write_signal_to_processed_directory"),
                        patch.object(self.placer, "write_signal_to_failure_directory")]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.placer.executor.shutdown(wait=False)

    def _send(self, result):
        async def send(synapse, mothership_axon, other_axons):
            return result
        with patch.object(self.placer, "_send_order", side_effect=send):
            return self.placer.process_a_signal_for_rest("order-x", Signal(**MARKET))

    def test_a_validator_refusal_keeps_its_code(self):
        result = self._send({"success": False, "order_json": "", "error_message": "Rate limited.", "retryable": False,
                             "error_code": "rate_limited"})
        self.assertEqual(result["error_code"], "rate_limited")

    def test_an_unconfirmed_send_is_coded(self):
        result = self._send({"success": False, "order_json": "", "error_message": "Failed to connect", "retryable": True,
                             "error_code": "unconfirmed"})
        self.assertEqual(result["error_code"], "unconfirmed")

    def test_a_failure_while_sending_is_coded_unconfirmed(self):
        with patch.object(self.placer, "_send_order", side_effect=RuntimeError("dendrite crashed")):
            result = self.placer.process_a_signal_for_rest("order-z", Signal(**MARKET))
        self.assertEqual(result["error_code"], "unconfirmed")

    def test_a_duplicate_uuid_is_coded(self):
        self._send({"success": True, "order_json": "{}", "error_message": ""})
        self.assertEqual(self._send({"success": True, "order_json": "{}", "error_message": ""})["error_code"], "duplicate")


if __name__ == "__main__":
    unittest.main()
