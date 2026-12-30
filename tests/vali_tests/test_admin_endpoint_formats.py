"""
Field formats on the validator REST server's admin and collateral endpoints: the editable order fields and
their value types on PATCH /admin/<hotkey>/positions/<uuid>, the wipe flags and UUID lists, finite positive
collateral amounts, and finite settled-segment payouts. Each malformed request is a 400 (or 422 for a field
that is not editable) and reaches no service.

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
from vanta_api.nonce_manager import NonceManager
from vanta_api.validator_rest_server import ValidatorRestServer

COLDKEY = Keypair.create_from_uri("//Alice")
MINER = Keypair.create_from_uri("//Bob")
ADMIN = {"Authorization": "Bearer admin"}


def _server():
    server = object.__new__(ValidatorRestServer)
    server.accessible_api_keys = ["admin"]
    server.api_keys_data = {"admin": {"tier": ValiConfig.ADMIN_API_TIER}}
    server.api_key_to_alias = {"admin": "taoshi-admin"}
    server.nonce_manager = NonceManager()
    server.is_mainnet = False
    server.check_vanta_cli_version = MagicMock(return_value=None)
    server._verify_coldkey_owns_hotkey = MagicMock(return_value=True)
    server._position_client = MagicMock()
    server._position_client.get_position.return_value = None  # 404 once past the format checks
    server._position_client.wipe_hotkey.return_value = {}
    server._contract_client = MagicMock()
    server._contract_client.get_miner_collateral_balance.return_value = 100.0
    server._miner_account_client = MagicMock()
    server._debt_ledger_client = MagicMock()
    server._debt_ledger_client.amend_settled_segment.return_value = True
    server._contract_client.query_withdrawal_request.return_value = {"ok": True}
    server._contract_client.process_withdrawal_request.return_value = {"ok": True}
    return server


class TestAdminEndpointFormats(unittest.TestCase):

    def setUp(self):
        self.server = s = _server()
        app = Flask(__name__)
        app.config["TESTING"] = True
        app.route("/admin/<hotkey>/positions/<position_uuid>", methods=["PATCH"])(s.patch_position)
        app.route("/wipe/<hotkey>", methods=["POST"])(s.wipe_hotkey)
        app.route("/admin/force-deposit/<hotkey>", methods=["POST"])(s.force_deposit)
        app.route("/admin/settled-segment/<hotkey>", methods=["POST"])(s.correct_settled_segment)
        app.route("/collateral/query-withdraw", methods=["POST"])(s.query_withdraw_collateral)
        app.route("/collateral/withdraw", methods=["POST"])(s.withdraw_collateral)
        self.client = app.test_client()

    def _patch(self, body):
        return self.client.patch(f"/admin/{MINER.ss58_address}/positions/p1", headers=ADMIN,
                                 data=json.dumps(body, allow_nan=True), content_type="application/json")

    # ---------------------------------------------------------------- PATCH position

    def test_patch_accepts_the_editable_fields(self):
        edits = {"price": 1.5, "quantity": -2, "processed_ms": 1, "is_hl_taker": None, "stop_loss": None,
                 "order_type": "LONG"}
        resp = self._patch({"orders": [{"order_uuid": "o1", "edits": edits}],
                            "fee_history": [{"time_ms": 1, "fee_type": "carry", "amount": 0}]})
        self.assertEqual(resp.status_code, 404)  # past the format checks, to the position lookup
        self.server._position_client.get_position.assert_called_once()

    def test_patch_refuses_fields_outside_the_list(self):
        for field in ("order_uuid", "trade_pair", "src", "price_sources", "execution_type", "bracket_orders"):
            with self.subTest(field=field):
                resp = self._patch({"orders": [{"order_uuid": "o1", "edits": {field: "x"}}]})
                self.assertEqual(resp.status_code, 422)
        self.server._position_client.get_position.assert_not_called()

    def test_patch_value_types(self):
        cases = [("price", "1.5"), ("price", True), ("price", float("nan")), ("price", float("inf")),
                 ("price", None), ("stop_loss", "1"), ("processed_ms", -1), ("processed_ms", 1.5),
                 ("processed_ms", True), ("is_hl_taker", "yes")]
        for field, value in cases:
            with self.subTest(field=field, value=value):
                resp = self._patch({"orders": [{"order_uuid": "o1", "edits": {field: value}}]})
                self.assertEqual(resp.status_code, 400)
        for entry in ("o1", {"order_uuid": 1, "edits": {"price": 1}}, {"order_uuid": "o1", "edits": []},
                      {"order_uuid": "o1", "edits": {}}):
            with self.subTest(entry=entry):
                self.assertEqual(self._patch({"orders": [entry]}).status_code, 400)
        for fee in ("f", {"time_ms": "1", "fee_type": "carry", "amount": 0},
                    {"time_ms": 1, "fee_type": "carry", "amount": float("nan")},
                    {"time_ms": 1, "fee_type": "carry", "amount": "0"}):
            with self.subTest(fee=fee):
                self.assertEqual(self._patch({"fee_history": [fee]}).status_code, 400)
        self.server._position_client.get_position.assert_not_called()

    # ---------------------------------------------------------------- wipe

    def test_wipe_field_types(self):
        path = f"/wipe/{MINER.ss58_address}"
        for body in ({"position_uuids_to_delete": "abc"}, {"position_uuids_to_archive": [1]},
                     {"wipe_positions": "true"}, {"reopen_force_closed_orders": 1}, ["x"]):
            with self.subTest(body=body):
                self.assertEqual(self.client.post(path, json=body, headers=ADMIN).status_code, 400)
        self.server._position_client.wipe_hotkey.assert_not_called()
        self.assertEqual(self.client.post(path, json={"position_uuids_to_delete": ["a"]},
                                          headers=ADMIN).status_code, 200)

    # ---------------------------------------------------------------- collateral amounts

    def test_force_deposit_amount_and_hotkey(self):
        for hotkey, amount in ((MINER.ss58_address, "100"), (MINER.ss58_address, 0), (MINER.ss58_address, -1),
                               (MINER.ss58_address, True), (MINER.ss58_address, float("inf")),
                               ("not-ss58", 100)):
            with self.subTest(hotkey=hotkey, amount=amount):
                resp = self.client.post(f"/admin/force-deposit/{hotkey}", headers=ADMIN,
                                        data=json.dumps({"amount": amount}, allow_nan=True),
                                        content_type="application/json")
                self.assertEqual(resp.status_code, 400)
        self.server._contract_client.force_deposit.assert_not_called()
        resp = self.client.post(f"/admin/force-deposit/{MINER.ss58_address}", headers=ADMIN, json={"amount": 100})
        self.assertEqual(resp.status_code, 200)

    def test_query_withdraw_amount_is_finite(self):
        for amount in ("inf", "nan", float("inf"), "1e999"):
            with self.subTest(amount=amount):
                resp = self.client.post("/collateral/query-withdraw", content_type="application/json",
                                        data=json.dumps({"amount": amount, "miner_hotkey": MINER.ss58_address},
                                                        allow_nan=True))
                self.assertEqual(resp.status_code, 400)
        self.server._contract_client.query_withdrawal_request.assert_not_called()

    def _withdraw_body(self, amount):
        body = {"amount": amount, "miner_coldkey": COLDKEY.ss58_address, "miner_hotkey": MINER.ss58_address,
                "nonce": uuid.uuid4().hex, "timestamp": int(time.time() * 1000)}
        message = json.dumps(body, sort_keys=True, allow_nan=True).encode("utf-8")
        return {**body, "signature": COLDKEY.sign(message).hex(), "hotkey_signature": MINER.sign(message).hex()}

    def test_withdraw_amount_is_finite(self):
        for amount in ("inf", "nan", "1e999"):
            with self.subTest(amount=amount):
                resp = self.client.post("/collateral/withdraw", json=self._withdraw_body(amount))
                self.assertEqual(resp.status_code, 400)
        self.server._contract_client.process_withdrawal_request.assert_not_called()
        self.assertEqual(self.client.post("/collateral/withdraw", json=self._withdraw_body(1.0)).status_code, 200)

    def test_withdraw_malformed_keys_signature_or_timestamp_are_400(self):
        for field, value in (("miner_coldkey", "not-ss58"), ("miner_hotkey", "not-ss58"), ("signature", "zz"),
                             ("timestamp", "soon")):
            with self.subTest(field=field):
                body = self._withdraw_body(1.0)
                body[field] = value
                self.assertEqual(self.client.post("/collateral/withdraw", json=body).status_code, 400)

    # ---------------------------------------------------------------- settled segment

    def test_settled_segment_payout_is_finite(self):
        path = f"/admin/settled-segment/{MINER.ss58_address}"
        for payout in ("nan", "inf", "-1"):
            with self.subTest(payout=payout):
                resp = self.client.post(f"{path}?segment_end_ms=1&payout_usd={payout}", headers=ADMIN)
                self.assertEqual(resp.status_code, 400)
        self.server._debt_ledger_client.amend_settled_segment.assert_not_called()
        self.assertEqual(self.client.post(f"{path}?segment_end_ms=1&payout_usd=5", headers=ADMIN).status_code, 200)


if __name__ == "__main__":
    unittest.main()
