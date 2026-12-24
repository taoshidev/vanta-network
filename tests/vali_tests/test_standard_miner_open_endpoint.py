"""
POST /account/open on the validator REST server, against the real Flask handler with the contract client mocked:
the request the CLI signs, the tier validation, signature binding, ownership, replay protection, and how an
opening, a rejection and a validator service that did not answer are reported.
"""
import json
import threading
import unittest
import uuid
from unittest.mock import MagicMock, create_autospec

from bittensor_wallet import Keypair
from flask import Flask

from time_util.time_util import TimeUtil
from vali_objects.contract.contract_client import ContractClient
from vali_objects.vali_config import ValiConfig
from vanta_api.nonce_manager import NonceManager
from vanta_api.validator_rest_server import ValidatorRestServer
from vanta_cli.src.commands.account import opening_request

# What the server requires, and what vanta-cli 3.4.0 signs on top of it (plus account_size once the drawdown tiers
# start)
REQUIRED_FIELDS = ("leverage_tier", "miner_coldkey", "miner_hotkey", "nonce", "timestamp")
SIGNED_FIELDS = REQUIRED_FIELDS + ("drawdown_tier", "confirmed_collateral_pct")
RECORD = {"opened_at_ms": 1_700_000_000_000, "opening_leverage_tier": 2, "asset_class": "crypto",
          "account_size": 50_000.0, "locked_theta": 5.5, "opening_price_usd": 100.0, "trading_account_size": None,
          "pro_account_size": None, "payout_scale": None, "closed_at_ms": None}
OPENED = (True, "Opened a $50,000.00 account at tier 2, locking 5.5000 theta at $100.0000 per theta", RECORD)
CHOSEN_TERMS = {"drawdown_tier": "medium", "account_size": 50_000, "confirmed_collateral_pct": 0.014}
# What the endpoint passes on for a request without burn consent, a subnet or a referral
NO_BURN_NO_REFERRAL = {"burn_consent": False, "netuid": None, "referral_hotkey": None}


def _client():
    """Flask test client for the endpoint, with the contract client and the ownership check mocked."""
    server = object.__new__(ValidatorRestServer)
    server._contract_client = create_autospec(ContractClient, instance=True)  # calls must match the real signatures
    server._contract_client.open_standard_miner_account.return_value = OPENED
    server._verify_coldkey_owns_hotkey = MagicMock(return_value=True)
    server.nonce_manager = NonceManager()
    server._burn_open_newest, server._burn_open_newest_lock = {}, threading.Lock()
    server.burn_open_nonce_manager = NonceManager(ttl_ms=ValiConfig.STANDARD_MINER_BURN_OPEN_TTL_MS,
                                                  refuse_signed_before_start=False)
    app = Flask(__name__)
    app.config['TESTING'] = True
    app.route("/account/open", methods=["POST"])(server.open_account)
    return server, app.test_client()


class TestOpenAccountEndpoint(unittest.TestCase):

    def setUp(self):
        self.coldkey = Keypair.create_from_uri("//Alice")
        self.hotkey = Keypair.create_from_uri("//Bob")
        self.server, self.client = _client()
        self.opening = self.server._contract_client.open_standard_miner_account

    def _body(self, signed=None, drop=(), action="account_open", **after_signing):
        """A request correctly signed by the coldkey and the hotkey. `signed` overrides fields before signing, `drop`
        removes them before signing, `action` is signed but not sent (None signs without one, as vanta-cli before
        3.4.0), `after_signing` overrides fields after signing."""
        fields = {
            "leverage_tier": 2,
            "miner_coldkey": self.coldkey.ss58_address,
            "miner_hotkey": self.hotkey.ss58_address,
            "nonce": uuid.uuid4().hex,
            "timestamp": TimeUtil.now_in_millis(),
        }
        fields.update(signed or {})
        for field in drop:
            fields.pop(field, None)
        message = json.dumps({**fields, "action": action} if action else fields, sort_keys=True).encode("utf-8")
        body = {**fields, "signature": self.coldkey.sign(message).hex(),
                "hotkey_signature": self.hotkey.sign(message).hex(), "version": ValiConfig.VANTA_CLI_MINIMUM_VERSION}
        body.update(after_signing)
        return body

    def _post(self, body):
        response = self.client.post("/account/open", json=body)
        return response.status_code, response.get_json()

    def test_a_valid_request_opens_the_account(self):
        status, reply = self._post(self._body())
        self.assertEqual(status, 200, reply)
        self.assertTrue(reply["successfully_processed"])
        self.assertEqual(reply["success_message"], OPENED[1])
        self.assertEqual(reply["account"], RECORD)
        self.opening.assert_called_once_with(self.hotkey.ss58_address, 2, coldkey=self.coldkey.ss58_address,
                                             **NO_BURN_NO_REFERRAL)

    def test_the_request_the_cli_signs_is_accepted(self):
        payload = {**opening_request(self.coldkey, self.hotkey, 3, "medium", 0.014, 50_000),
                   "version": ValiConfig.VANTA_CLI_MINIMUM_VERSION}
        self.assertEqual(set(payload), set(SIGNED_FIELDS) | {"account_size", "signature", "hotkey_signature", "version"})
        status, reply = self._post(payload)
        self.assertEqual(status, 200, reply)
        self.opening.assert_called_once_with(self.hotkey.ss58_address, 3, coldkey=self.coldkey.ss58_address,
                                             drawdown_tier="medium", account_size=50_000,
                                             confirmed_collateral_pct=0.014, **NO_BURN_NO_REFERRAL)
        # Before the drawdown tiers start the CLI sends no size
        self.opening.reset_mock()
        payload = {**opening_request(self.coldkey, self.hotkey, 2, "standard", 0.011),
                   "version": ValiConfig.VANTA_CLI_MINIMUM_VERSION}
        self.assertEqual(set(payload), set(SIGNED_FIELDS) | {"signature", "hotkey_signature", "version"})
        self.assertEqual(self._post(payload)[0], 200)
        self.opening.assert_called_once_with(self.hotkey.ss58_address, 2, coldkey=self.coldkey.ss58_address,
                                             drawdown_tier="standard", confirmed_collateral_pct=0.011,
                                             **NO_BURN_NO_REFERRAL)

    def test_the_request_the_cli_sends_to_finish_an_opening_is_accepted(self):
        payload = {**opening_request(self.coldkey, self.hotkey, 3),
                   "version": ValiConfig.VANTA_CLI_MINIMUM_VERSION}
        self.assertEqual(set(payload), set(REQUIRED_FIELDS) | {"signature", "hotkey_signature", "version"})
        status, reply = self._post(payload)
        self.assertEqual(status, 200, reply)
        self.opening.assert_called_once_with(self.hotkey.ss58_address, 3, coldkey=self.coldkey.ss58_address,
                                             **NO_BURN_NO_REFERRAL)

    def test_the_signature_covers_the_action(self):
        # A request with the chosen terms is signed with the action
        self.assertEqual(self._post(self._body(signed=CHOSEN_TERMS, action=None))[0], 401)
        self.assertEqual(self._post(self._body(signed=CHOSEN_TERMS, action="asset_selection"))[0], 401)
        self.assertEqual(self._post(self._body(signed=CHOSEN_TERMS))[0], 200)
        # One without them (vanta-cli before 3.4.0) may be signed without it, but not with another action
        self.assertEqual(self._post(self._body(action=None))[0], 200)
        self.assertEqual(self._post(self._body(action="asset_selection"))[0], 401)
        self.assertEqual(self.opening.call_count, 2)

    def test_the_burn_consent_and_the_subnet_are_signed(self):
        # Sent but not signed, or signed differently: the signature does not verify
        for tampered in ({"burn_collateral": True}, {"netuid": 8}):
            with self.subTest(tampered=tampered):
                status, _ = self._post(self._body(**tampered))
                self.assertEqual(status, 401)
        status, _ = self._post(self._body(signed={"burn_collateral": True, "netuid": 116}, netuid=8))
        self.assertEqual(status, 401)
        # Signed without the action: refused once any of the optional fields is sent
        status, _ = self._post(self._body(signed={"burn_collateral": True, "netuid": 116}, action=None))
        self.assertEqual(status, 401)
        for netuid in ("8", True, 8.0):
            with self.subTest(netuid=netuid):
                status, reply = self._post(self._body(signed={"netuid": netuid}))
                self.assertEqual(status, 400)
                self.assertIn("netuid", reply["error"])
        self.opening.assert_not_called()
        status, reply = self._post(self._body(signed={"burn_collateral": True, "netuid": 116}))
        self.assertEqual(status, 200, reply)
        self.opening.assert_called_once_with(self.hotkey.ss58_address, 2, coldkey=self.coldkey.ss58_address,
                                             burn_consent=True, netuid=116, referral_hotkey=None)

    def test_the_request_the_cli_signs_with_the_burn_consent_is_accepted(self):
        payload = {**opening_request(self.coldkey, self.hotkey, 3, "medium", 0.014, 50_000, netuid=8,
                                     burn_collateral=True),
                   "version": ValiConfig.VANTA_CLI_MINIMUM_VERSION}
        self.assertEqual(set(payload), set(SIGNED_FIELDS) | {"account_size", "burn_collateral", "netuid", "signature",
                                                              "hotkey_signature", "version"})
        status, reply = self._post(payload)
        self.assertEqual(status, 200, reply)
        self.opening.assert_called_once_with(self.hotkey.ss58_address, 3, coldkey=self.coldkey.ss58_address,
                                             drawdown_tier="medium", account_size=50_000,
                                             confirmed_collateral_pct=0.014, burn_consent=True, netuid=8,
                                             referral_hotkey=None)

    def test_the_tier_is_checked_before_the_signature_and_ownership(self):
        for tier in (0, 4, "2", 2.0, True, None):
            with self.subTest(tier=tier):
                status, reply = self._post(self._body(signed={"leverage_tier": tier}))
                self.assertEqual(status, 400)
                self.assertIn("leverage_tier", reply["error"])
        self.server._verify_coldkey_owns_hotkey.assert_not_called()
        self.opening.assert_not_called()

    def test_a_body_that_is_not_a_json_object_is_400(self):
        for body in ("[1, 2]", "42", "not json", ""):
            with self.subTest(body=body):
                response = self.client.post("/account/open", data=body, content_type="application/json")
                self.assertEqual(response.status_code, 400)
                self.assertIn("error", response.get_json())
        self.opening.assert_not_called()

    def test_missing_fields_are_400(self):
        for field in REQUIRED_FIELDS + ("signature", "hotkey_signature"):
            with self.subTest(field=field):
                body = self._body()
                del body[field]
                status, reply = self._post(body)
                self.assertEqual(status, 400)
                self.assertIn(field, reply["error"])
        self.opening.assert_not_called()

    def test_malformed_keys_signature_or_timestamp_are_400(self):
        for body in (self._body(signed={"miner_coldkey": "not an address"}),
                     self._body(signed={"miner_hotkey": "not an address"}),
                     self._body(signature="not hex"),
                     self._body(signed={"timestamp": "soon"})):
            with self.subTest(body=body):
                status, reply = self._post(body)
                self.assertEqual(status, 400)
                self.assertIn("error", reply)
        self.opening.assert_not_called()

    def test_a_bad_signature_is_401_and_covers_every_signed_field(self):
        for signature in ("00" * 64, "00" * 10):  # wrong, and of the wrong length
            status, reply = self._post(self._body(signature=signature))
            self.assertEqual(status, 401)
            self.assertIn("signature", reply["error"].lower())
        other_hotkey = Keypair.create_from_uri("//Charlie").ss58_address
        for field, value in (("leverage_tier", 3), ("miner_coldkey", other_hotkey), ("miner_hotkey", other_hotkey),
                             ("nonce", "another"), ("timestamp", TimeUtil.now_in_millis() + 30_000)):
            with self.subTest(field=field):
                status, reply = self._post(self._body(**{field: value}))
                self.assertEqual(status, 401)
        self.opening.assert_not_called()

    def test_a_coldkey_not_owning_the_hotkey_is_403(self):
        self.server._verify_coldkey_owns_hotkey.return_value = False
        status, reply = self._post(self._body())
        self.assertEqual(status, 403)
        self.opening.assert_not_called()

    def test_a_replayed_or_expired_request_is_401(self):
        body = self._body()
        self.assertEqual(self._post(body)[0], 200)
        status, reply = self._post(body)
        self.assertEqual(status, 401)
        self.assertIn("Nonce", reply["error"])
        status, reply = self._post(self._body(signed={"timestamp": TimeUtil.now_in_millis() - 6 * 60 * 1000}))
        self.assertEqual(status, 401)
        self.assertIn("expired", reply["error"])
        self.opening.assert_called_once()

    def test_the_nonce_is_consumed_only_after_the_signature_and_ownership_pass(self):
        nonce = uuid.uuid4().hex
        self.assertEqual(self._post(self._body(signed={"nonce": nonce}, signature="00" * 64))[0], 401)
        self.server._verify_coldkey_owns_hotkey.return_value = False
        self.assertEqual(self._post(self._body(signed={"nonce": nonce}))[0], 403)
        self.server._verify_coldkey_owns_hotkey.return_value = True
        self.assertEqual(self._post(self._body(signed={"nonce": nonce}))[0], 200)

    def test_a_rejection_is_400_with_the_reason(self):
        self.opening.return_value = (False, "Select an asset class before opening the account", None)
        status, reply = self._post(self._body())
        self.assertEqual(status, 400)
        self.assertEqual(reply, {"successfully_processed": False,
                                 "error_message": "Select an asset class before opening the account"})

    def test_a_validator_service_that_did_not_answer_is_503(self):
        self.opening.side_effect = RuntimeError("contract server unavailable")
        status, reply = self._post(self._body())
        self.assertEqual(status, 503)
        self.assertFalse(reply["successfully_processed"])
        self.assertIn("try again", reply["error_message"])

    def test_an_outdated_cli_is_400(self):
        status, reply = self._post(self._body(version="1.0.0"))
        self.assertEqual(status, 400)
        self.assertIn("outdated", reply["error"])
        self.opening.assert_not_called()

    # ── The terms the miner chose: drawdown_tier, account_size and confirmed_collateral_pct ──

    def test_the_chosen_terms_are_passed_on_as_sent(self):
        status, reply = self._post(self._body(signed=CHOSEN_TERMS))
        self.assertEqual(status, 200, reply)
        self.opening.assert_called_once_with(self.hotkey.ss58_address, 2, coldkey=self.coldkey.ss58_address,
                                             drawdown_tier="medium", account_size=50_000,
                                             confirmed_collateral_pct=0.014, **NO_BURN_NO_REFERRAL)
        # One field alone goes on too; the mothership decides whether that is enough
        self.opening.reset_mock()
        self.assertEqual(self._post(self._body(signed={"drawdown_tier": "high"}))[0], 200)
        self.opening.assert_called_once_with(self.hotkey.ss58_address, 2, coldkey=self.coldkey.ss58_address,
                                             drawdown_tier="high", **NO_BURN_NO_REFERRAL)
        # Every percentage the quote can serve goes through the signature as it is
        for pct in (*ValiConfig.STANDARD_MINER_COLLATERAL_PCT_BY_TIER.values(),
                    *ValiConfig.STANDARD_MINER_COLLATERAL_PCT_BY_DRAWDOWN_TIER.values(),
                    *(pct * (1 - ValiConfig.STANDARD_MINER_PROMO_DISCOUNT)
                      for pct in ValiConfig.STANDARD_MINER_COLLATERAL_PCT_BY_DRAWDOWN_TIER.values())):
            with self.subTest(pct=pct):
                self.opening.reset_mock()
                fields = {"drawdown_tier": "medium", "confirmed_collateral_pct": pct}
                self.assertEqual(self._post(self._body(signed=fields))[0], 200)
                self.opening.assert_called_once_with(self.hotkey.ss58_address, 2, coldkey=self.coldkey.ss58_address,
                                                     **NO_BURN_NO_REFERRAL, **fields)

    def test_the_chosen_terms_are_bound_by_the_signature(self):
        for tampered in ({"drawdown_tier": "high"}, {"account_size": 100_000}, {"confirmed_collateral_pct": 0.019}):
            with self.subTest(tampered=tampered):
                self.assertEqual(self._post(self._body(signed=CHOSEN_TERMS, **tampered))[0], 401)
        # Added after signing a request without them
        self.assertEqual(self._post(self._body(**CHOSEN_TERMS))[0], 401)
        # Dropped after signing, which would skip the price check or the size
        for field in CHOSEN_TERMS:
            with self.subTest(dropped=field):
                body = self._body(signed=CHOSEN_TERMS)
                del body[field]
                self.assertEqual(self._post(body)[0], 401)
        self.opening.assert_not_called()

    def test_invalid_chosen_terms_are_400_before_the_signature_and_ownership(self):
        for invalid in ({"drawdown_tier": "extreme"}, {"drawdown_tier": 2}, {"drawdown_tier": None},
                        {"drawdown_tier": ["medium"]}, {"account_size": 30_000}, {"account_size": -25_000},
                        {"account_size": "50000"}, {"account_size": 50_000.0}, {"account_size": True},
                        {"account_size": None}, {"confirmed_collateral_pct": 0},
                        {"confirmed_collateral_pct": 1.5}, {"confirmed_collateral_pct": 1.0},
                        {"confirmed_collateral_pct": 0.5}, {"confirmed_collateral_pct": 10 ** 400},
                        {"confirmed_collateral_pct": "0.014"}, {"confirmed_collateral_pct": True},
                        {"confirmed_collateral_pct": None}):
            for signed in (True, False):
                with self.subTest(invalid=invalid, signed=signed):
                    status, reply = self._post(self._body(signed=invalid) if signed else self._body(**invalid))
                    self.assertEqual(status, 400, reply)
        self.server._verify_coldkey_owns_hotkey.assert_not_called()
        self.opening.assert_not_called()


QUOTE = {"can_open": True, "rules_active": True, "theta_price_usd": 5.0, "collateral_theta": 300.0, "open_accounts": 1840,
         "slot_cap": 2300, "over_cap": False, "tiers": {"standard": {"collateral_pct": 0.014, "can_open": True}}}


def _quote_client(quote=QUOTE):
    """Flask test client for GET /account/quote/<hotkey>, with the contract client mocked."""
    server = object.__new__(ValidatorRestServer)
    server._contract_client = create_autospec(ContractClient, instance=True)
    server._contract_client.quote_standard_miner_opening.return_value = quote
    app = Flask(__name__)
    app.config['TESTING'] = True
    app.route("/account/quote/<hotkey>", methods=["GET"])(server.quote_account_opening)
    return server, app.test_client()


class TestQuoteEndpoint(unittest.TestCase):

    def test_the_mothership_quote_is_returned_as_given(self):
        server, client = _quote_client()
        response = client.get("/account/quote/5Hotkey?leverage_tier=2")
        self.assertEqual((response.status_code, response.get_json()), (200, QUOTE))
        server._contract_client.quote_standard_miner_opening.assert_called_once_with("5Hotkey", 2)

    def test_a_missing_or_invalid_leverage_tier_is_a_400(self):
        server, client = _quote_client()
        for query in ("", "?leverage_tier=4", "?leverage_tier=abc", "?leverage_tier=2.0", "?leverage_tier=0"):
            with self.subTest(query=query):
                self.assertEqual(client.get(f"/account/quote/5Hotkey{query}").status_code, 400)
        server._contract_client.quote_standard_miner_opening.assert_not_called()

    def test_off_the_mothership_or_without_an_answer_is_a_503(self):
        server, client = _quote_client({"error": "Opening quotes are only given by the mothership validator"})
        self.assertEqual(client.get("/account/quote/5Hotkey?leverage_tier=2").status_code, 503)
        server._contract_client.quote_standard_miner_opening.side_effect = RuntimeError("timed out")
        self.assertEqual(client.get("/account/quote/5Hotkey?leverage_tier=2").status_code, 503)
        server._contract_client = None
        self.assertEqual(client.get("/account/quote/5Hotkey?leverage_tier=2").status_code, 503)


if __name__ == '__main__':
    unittest.main()
