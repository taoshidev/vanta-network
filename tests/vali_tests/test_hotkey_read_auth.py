"""
Who may read one hotkey's data on the validator REST server (ValidatorRestServer._authorize_hotkey_read):
an API key (entity keys scoped to their own entity and subaccounts, other keys by tier) or a signature from
the hotkey or its entity in the Vanta-Hotkey / Vanta-Timestamp / Vanta-Signature headers.

The real handlers and the real key tier logic run; only the RPC clients behind them are mocked.
"""
import json
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from bittensor_wallet import Keypair
from flask import Flask

from time_util.time_util import TimeUtil
from vali_objects.vali_config import ValiConfig
from vanta_api.validator_rest_server import ValidatorRestServer

ENTITY = Keypair.create_from_uri("//Alice")
OTHER_ENTITY = Keypair.create_from_uri("//Charlie")
MINER = Keypair.create_from_uri("//Bob")
EVE = Keypair.create_from_uri("//Eve")
NOT_AN_ENTITY = Keypair.create_from_uri("//Ferdie")

ENTITY_SUB = f"{ENTITY.ss58_address}_0"
OTHER_ENTITY_SUB = f"{OTHER_ENTITY.ss58_address}_0"

# key -> (alias, tier)
KEYS = {
    "entity-key": (ENTITY.ss58_address, 200),
    "other-entity-key": (OTHER_ENTITY.ss58_address, 200),
    "admin-entity-alias": (ENTITY.ss58_address, 500),
    "admin": ("taoshi-admin", 500),
    "operator-200": ("taoshi-dashboard", 200),
    "ss58-not-entity-200": (NOT_AN_ENTITY.ss58_address, 200),
    "tier-100": ("pro-user", 100),
    "tier-0": ("basic-user", 0),
}

LIVE = {"positions": ["live"]}
DELAYED = {"positions": ["delayed"]}


def _server():
    server = object.__new__(ValidatorRestServer)
    server.accessible_api_keys = list(KEYS)
    server.api_keys_data = {key: {"tier": tier} for key, (_, tier) in KEYS.items()}
    server.api_key_to_alias = {key: alias for key, (alias, _) in KEYS.items()}

    registered = {ENTITY.ss58_address: {"subaccounts": {}}, OTHER_ENTITY.ss58_address: {"subaccounts": {}}}
    server._entity_client = MagicMock()
    server._entity_client.get_entity_data.side_effect = registered.get
    server._entity_client.get_subaccount_dashboard.return_value = {"account_type": "standard"}
    server._entity_client.is_permissionless_entity_miner.return_value = False

    server._position_client = MagicMock()
    server._position_client.get_positions_for_one_hotkey.return_value = ["position"]
    server._position_client.positions_to_dashboard_dict.return_value = LIVE
    server._position_client.get_miner_hotkeys_with_at_least_one_position.return_value = [MINER.ss58_address]
    server._get_file = MagicMock(side_effect=lambda f, *a, **kw: {
        h: DELAYED for h in (MINER.ss58_address, ENTITY_SUB, OTHER_ENTITY_SUB)})

    server._perf_ledger_client = MagicMock()
    server._perf_ledger_client.get_perf_ledger_for_hotkey.return_value = {"ledger": "perf"}
    server._debt_ledger_client = MagicMock()
    server._debt_ledger_client.get_compressed_summaries_rpc.return_value = b"summaries"
    for name in ("_challenge_period_client", "_elimination_client", "_miner_account_client",
                 "_limit_order_client", "_statistics_client"):
        setattr(server, name, MagicMock())
    server._miner_account_client.get_standard_account.return_value = None
    return server


class TestHotkeyReadAuth(unittest.TestCase):

    def setUp(self):
        dashboard_patch = patch("vanta_api.validator_rest_server.create_subaccount_dashboard",
                                return_value={"section": "data"})
        dashboard_patch.start()
        self.addCleanup(dashboard_patch.stop)

        self.server = _server()
        app = Flask(__name__)
        app.config["TESTING"] = True
        s = self.server
        app.route("/miner-positions/<minerid>", methods=["GET"])(s.get_miner_positions_single)
        app.route("/miner/<hotkey>", methods=["GET"])(s.get_miner_dashboard)
        app.route("/perf-ledger/<minerid>", methods=["GET"])(s.get_perf_ledger)
        app.route("/entity/<entity_hotkey>", methods=["GET"])(s.get_entity)
        app.route("/v2/entity/subaccount/<synthetic_hotkey>", methods=["GET"])(s.v2_get_subaccount_dashboard)
        app.route("/miner-hotkeys", methods=["GET"])(s.get_miner_hotkeys)
        app.route("/debt-ledger", methods=["GET"])(s.get_debt_ledger)
        self.client = app.test_client()

    # ---------------------------------------------------------------- helpers

    @staticmethod
    def _signed(keypair, path, timestamp=None, signed_path=None):
        """Headers for a GET of `path` signed by `keypair` (over `signed_path` if given)."""
        timestamp = TimeUtil.now_in_millis() if timestamp is None else timestamp
        message = f"GET|{signed_path or path}|{timestamp}".encode("utf-8")
        return {
            "Vanta-Hotkey": keypair.ss58_address,
            "Vanta-Timestamp": str(timestamp),
            "Vanta-Signature": keypair.sign(message).hex(),
        }

    def _get(self, path, key=None, headers=None):
        headers = dict(headers or {})
        if key is not None:
            headers["Authorization"] = f"Bearer {key}"
        resp = self.client.get(path, headers=headers)
        try:
            body = json.loads(resp.data)
        except (json.JSONDecodeError, UnicodeDecodeError):
            body = resp.data
        return resp.status_code, body

    # ---------------------------------------------------------------- signatures

    def test_the_owner_reads_its_own_live_positions(self):
        path = f"/miner-positions/{MINER.ss58_address}"
        self.assertEqual(self._get(path, headers=self._signed(MINER, path)), (200, LIVE))

    def test_the_owner_reads_its_own_dashboard_and_ledger(self):
        for path in (f"/miner/{MINER.ss58_address}", f"/perf-ledger/{MINER.ss58_address}"):
            with self.subTest(path=path):
                status, _ = self._get(path, headers=self._signed(MINER, path))
                self.assertEqual(status, 200)

    def test_another_hotkeys_signature_is_403(self):
        path = f"/miner-positions/{MINER.ss58_address}"
        status, body = self._get(path, headers=self._signed(EVE, path))
        self.assertEqual(status, 403)
        self.assertEqual(body["error"], "The signer may only read its own data")

    def test_an_entity_signs_for_itself_and_its_own_subaccounts(self):
        for path in (f"/entity/{ENTITY.ss58_address}", f"/v2/entity/subaccount/{ENTITY_SUB}",
                     f"/miner-positions/{ENTITY_SUB}"):
            with self.subTest(path=path):
                status, _ = self._get(path, headers=self._signed(ENTITY, path))
                self.assertEqual(status, 200)

    def test_an_entity_cannot_sign_for_another_entitys_subaccount(self):
        path = f"/v2/entity/subaccount/{OTHER_ENTITY_SUB}"
        status, _ = self._get(path, headers=self._signed(ENTITY, path))
        self.assertEqual(status, 403)

    def test_a_subaccount_cannot_be_read_by_a_signature_over_it_alone(self):
        # Only the owning entity's hotkey signs for a subaccount; nobody holds a key for the synthetic hotkey
        path = f"/miner-positions/{ENTITY_SUB}"
        status, _ = self._get(path, headers=self._signed(MINER, path))
        self.assertEqual(status, 403)

    def test_the_signature_is_bound_to_the_path(self):
        path = f"/perf-ledger/{MINER.ss58_address}"
        headers = self._signed(MINER, path, signed_path=f"/miner/{MINER.ss58_address}")
        status, body = self._get(path, headers=headers)
        self.assertEqual((status, body["error"]), (401, "Invalid signature"))

    def test_the_signature_is_bound_to_the_timestamp(self):
        path = f"/miner/{MINER.ss58_address}"
        headers = self._signed(MINER, path)
        headers["Vanta-Timestamp"] = str(int(headers["Vanta-Timestamp"]) + 1)
        self.assertEqual(self._get(path, headers=headers)[0], 401)

    def test_a_timestamp_outside_the_window_is_401(self):
        path = f"/miner/{MINER.ss58_address}"
        window = ValiConfig.HOTKEY_READ_SIGNATURE_WINDOW_MS
        now = TimeUtil.now_in_millis()
        for timestamp in (now - window - 5_000, now + window + 5_000):
            with self.subTest(offset=timestamp - now):
                status, body = self._get(path, headers=self._signed(MINER, path, timestamp=timestamp))
                self.assertEqual((status, body["error"]), (401, "Signature timestamp is outside the accepted window"))

    def test_a_timestamp_inside_the_window_is_accepted(self):
        path = f"/miner/{MINER.ss58_address}"
        timestamp = TimeUtil.now_in_millis() - ValiConfig.HOTKEY_READ_SIGNATURE_WINDOW_MS + 5_000
        self.assertEqual(self._get(path, headers=self._signed(MINER, path, timestamp=timestamp))[0], 200)

    def test_a_0x_prefixed_signature_is_accepted(self):
        path = f"/miner/{MINER.ss58_address}"
        headers = self._signed(MINER, path)
        headers["Vanta-Signature"] = "0x" + headers["Vanta-Signature"]
        self.assertEqual(self._get(path, headers=headers)[0], 200)

    def test_missing_and_malformed_headers_are_401(self):
        path = f"/miner/{MINER.ss58_address}"
        good = self._signed(MINER, path)
        cases = {
            "missing signature": {k: v for k, v in good.items() if k != "Vanta-Signature"},
            "missing timestamp": {k: v for k, v in good.items() if k != "Vanta-Timestamp"},
            "missing hotkey": {k: v for k, v in good.items() if k != "Vanta-Hotkey"},
            "timestamp not an integer": {**good, "Vanta-Timestamp": "soon"},
            "signature not hex": {**good, "Vanta-Signature": "zz" * 64},
            "signature wrong length": {**good, "Vanta-Signature": good["Vanta-Signature"][:-4]},
            "signer not ss58": {**good, "Vanta-Hotkey": "not-an-address"},
        }
        for name, headers in cases.items():
            with self.subTest(name):
                self.assertEqual(self._get(path, headers=headers)[0], 401)

    # ---------------------------------------------------------------- entity keys

    def test_an_entity_key_reads_its_own_entity_and_subaccounts_live(self):
        self.assertEqual(self._get(f"/entity/{ENTITY.ss58_address}", key="entity-key")[0], 200)
        self.assertEqual(self._get(f"/v2/entity/subaccount/{ENTITY_SUB}", key="entity-key")[0], 200)
        self.assertEqual(self._get(f"/miner-positions/{ENTITY_SUB}", key="entity-key"), (200, LIVE))
        self.assertEqual(self._get(f"/miner/{ENTITY_SUB}", key="entity-key")[0], 200)

    def test_an_entity_key_cannot_read_another_entity_or_a_regular_miner(self):
        for path in (f"/entity/{OTHER_ENTITY.ss58_address}", f"/v2/entity/subaccount/{OTHER_ENTITY_SUB}",
                     f"/miner/{MINER.ss58_address}", f"/miner-positions/{MINER.ss58_address}",
                     f"/perf-ledger/{MINER.ss58_address}"):
            with self.subTest(path=path):
                status, body = self._get(path, key="entity-key")
                self.assertEqual(status, 403)
                self.assertEqual(body["error"], "This API key may only read its own entity and subaccounts")

    def test_an_entity_key_still_reads_the_bulk_endpoints(self):
        self.assertEqual(self._get("/miner-hotkeys", key="entity-key"), (200, [MINER.ss58_address]))
        self.assertEqual(self._get("/debt-ledger", key="entity-key")[0], 200)

    def test_an_entity_key_fails_closed_when_entity_management_is_down(self):
        self.server._entity_client.get_entity_data.side_effect = ConnectionError("down")
        self.assertEqual(self._get(f"/miner/{MINER.ss58_address}", key="entity-key")[0], 503)

    def test_an_entity_keys_403_yields_to_the_owners_signature(self):
        path = f"/miner/{MINER.ss58_address}"
        status, _ = self._get(path, key="entity-key", headers=self._signed(MINER, path))
        self.assertEqual(status, 200)

    # ---------------------------------------------------------------- permissionless entity miners

    def _as_pem_of_miner(self, referral=None, live_relay=None, archived_relay=None):
        """ENTITY holds the PEM role; MINER's account names `referral` and its positions hold orders relayed by
        `live_relay` (live) and `archived_relay` (archived)."""
        self.server._entity_client.is_permissionless_entity_miner.side_effect = (
            lambda hotkey, active_only=False: hotkey in (ENTITY.ss58_address, OTHER_ENTITY.ss58_address))
        self.server._miner_account_client.get_standard_account.side_effect = lambda hotkey: (
            SimpleNamespace(referral_hotkey=referral) if hotkey == MINER.ss58_address else None)
        self.server._position_client.get_positions_for_one_hotkey.side_effect = (
            lambda hotkey, archived_positions=False, **kwargs: [SimpleNamespace(orders=[
                SimpleNamespace(relay_hotkey=archived_relay if archived_positions else live_relay),
                SimpleNamespace(relay_hotkey=None)])])

    def test_a_pem_reads_the_traders_that_named_it_as_their_referral(self):
        self._as_pem_of_miner(referral=ENTITY.ss58_address)
        for path in (f"/miner/{MINER.ss58_address}", f"/miner-positions/{MINER.ss58_address}",
                     f"/perf-ledger/{MINER.ss58_address}"):
            with self.subTest(path=path):
                self.assertEqual(self._get(path, key="entity-key")[0], 200)
                self.assertEqual(self._get(path, headers=self._signed(ENTITY, path))[0], 200)
                # Another PEM, by key or signature, does not
                self.assertEqual(self._get(path, key="other-entity-key")[0], 403)
                self.assertEqual(self._get(path, headers=self._signed(OTHER_ENTITY, path))[0], 403)

    def test_a_pem_reads_the_traders_whose_orders_it_relayed_live_or_archived(self):
        path = f"/miner/{MINER.ss58_address}"
        self._as_pem_of_miner(live_relay=ENTITY.ss58_address)
        self.assertEqual(self._get(path, key="entity-key")[0], 200)
        self._as_pem_of_miner(archived_relay=ENTITY.ss58_address)
        self.assertEqual(self._get(path, key="entity-key")[0], 200)
        self._as_pem_of_miner(live_relay=OTHER_ENTITY.ss58_address)
        self.assertEqual(self._get(path, key="entity-key")[0], 403)
        self.assertEqual(self._get(path, key="other-entity-key")[0], 200)

    def test_only_a_pem_reads_its_traders_and_never_a_subaccount(self):
        self._as_pem_of_miner(referral=ENTITY.ss58_address, live_relay=ENTITY.ss58_address)
        self.server._entity_client.is_permissionless_entity_miner.side_effect = None
        self.server._entity_client.is_permissionless_entity_miner.return_value = False
        self.assertEqual(self._get(f"/miner/{MINER.ss58_address}", key="entity-key")[0], 403)
        self._as_pem_of_miner(referral=ENTITY.ss58_address, live_relay=ENTITY.ss58_address)
        self.assertEqual(self._get(f"/v2/entity/subaccount/{OTHER_ENTITY_SUB}", key="entity-key")[0], 403)

    def test_the_trader_check_fails_closed(self):
        self._as_pem_of_miner()
        self.server._miner_account_client.get_standard_account.side_effect = ConnectionError("down")
        path = f"/miner/{MINER.ss58_address}"
        self.assertEqual(self._get(path, key="entity-key")[0], 403)
        self.assertEqual(self._get(path, headers=self._signed(ENTITY, path))[0], 403)

    # ---------------------------------------------------------------- admin keys

    def test_an_admin_key_reads_everything_live_even_under_an_entity_alias(self):
        for key in ("admin", "admin-entity-alias"):
            for path in (f"/entity/{OTHER_ENTITY.ss58_address}", f"/v2/entity/subaccount/{OTHER_ENTITY_SUB}",
                         f"/miner/{MINER.ss58_address}", f"/perf-ledger/{MINER.ss58_address}"):
                with self.subTest(key=key, path=path):
                    self.assertEqual(self._get(path, key=key)[0], 200)
            with self.subTest(key=key, path="positions"):
                self.assertEqual(self._get(f"/miner-positions/{MINER.ss58_address}", key=key), (200, LIVE))

    def test_an_admin_key_never_looks_up_an_entity(self):
        self.server._entity_client.get_entity_data.side_effect = ConnectionError("down")
        self.assertEqual(self._get(f"/miner/{MINER.ss58_address}", key="admin-entity-alias")[0], 200)

    # ---------------------------------------------------------------- other keys

    def test_an_operator_key_is_not_scoped(self):
        # Its alias is a name, so it never reaches the entity lookup
        self.assertEqual(self._get(f"/v2/entity/subaccount/{OTHER_ENTITY_SUB}", key="operator-200")[0], 200)
        self.assertEqual(self._get(f"/miner-positions/{MINER.ss58_address}", key="operator-200"), (200, LIVE))
        self.server._entity_client.get_entity_data.assert_not_called()

    def test_an_ss58_alias_that_is_not_a_registered_entity_is_not_scoped(self):
        self.assertEqual(self._get(f"/miner/{MINER.ss58_address}", key="ss58-not-entity-200")[0], 200)

    def test_a_tier_100_key_reads_every_miner_live_but_not_entity_data(self):
        self.assertEqual(self._get(f"/miner/{MINER.ss58_address}", key="tier-100")[0], 200)
        self.assertEqual(self._get(f"/miner-positions/{MINER.ss58_address}", key="tier-100"), (200, LIVE))
        status, body = self._get(f"/entity/{ENTITY.ss58_address}", key="tier-100")
        self.assertEqual((status, body["error"]), (403, "Your API key does not have access to tier 200 data"))

    def test_a_tier_0_key_keeps_its_old_reach(self):
        self.assertEqual(self._get(f"/perf-ledger/{MINER.ss58_address}", key="tier-0")[0], 200)
        self.assertEqual(self._get(f"/miner-positions/{MINER.ss58_address}", key="tier-0"), (200, DELAYED))
        status, body = self._get(f"/miner/{MINER.ss58_address}", key="tier-0")
        self.assertEqual((status, body["error"]), (403, "Your API key does not have access to tier 100 data"))

    def test_no_credentials_or_an_unknown_key_is_401(self):
        path = f"/miner-positions/{MINER.ss58_address}"
        self.assertEqual(self._get(path), (401, {"error": "Unauthorized access"}))
        self.assertEqual(self._get(path, key="not-a-key"), (401, {"error": "Unauthorized access"}))

    def test_an_unknown_key_falls_back_to_a_valid_signature(self):
        path = f"/miner-positions/{MINER.ss58_address}"
        self.assertEqual(self._get(path, key="not-a-key", headers=self._signed(MINER, path)), (200, LIVE))


if __name__ == "__main__":
    unittest.main()
