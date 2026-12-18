"""
GET /challenge-period/<hotkey> on the validator REST server, against the real Flask handler and the real key tier
logic with the RPC clients mocked.

Without ?account=true every answer is the one it has always been, byte for byte, and the handler makes no account
record lookup of its own. With it, the answer also says whether this validator holds a standard account record for the
hotkey, open or closed, on the 404 too, so a client can tell a hotkey with no account record from one whose account
exists without a stage.
"""
import unittest
from dataclasses import replace
from unittest.mock import MagicMock, patch

from bittensor_wallet import Keypair
from flask import Flask

from time_util.time_util import TimeUtil
from vali_objects.enums.miner_bucket_enum import BucketEntry, MinerBucket
from vali_objects.miner_account.standard_miner import END_FIELDS, StandardMinerAccount
from vanta_api.validator_rest_server import ValidatorRestServer

MINER = Keypair.create_from_uri("//Bob")
EVE = Keypair.create_from_uri("//Eve")
ENTITY = Keypair.create_from_uri("//Alice")
HOTKEY = MINER.ss58_address

NOW_MS = 1_765_000_000_000
OPENED_MS = 1_764_000_000_000
CLOSED_MS = 1_764_500_000_000

# key -> (alias, tier)
KEYS = {
    "tier-0": ("basic-user", 0),
    "tier-100": ("pro-user", 100),
    "entity-key": (ENTITY.ss58_address, 200),
}

# What the challenge period client answers: BucketEntry.to_dict()
STAGE = BucketEntry(MinerBucket.SUBACCOUNT_CHALLENGE, OPENED_MS).to_dict()
HISTORY = [BucketEntry(MinerBucket.SUBACCOUNT_CHALLENGE, OPENED_MS).to_dict(),
           BucketEntry(MinerBucket.ELIMINATED, CLOSED_MS).to_dict()]


def entry_json(bucket, start_time_ms, reason=None):
    """The bytes of one bucket entry as the route writes it."""
    extra = f',"reason":"{reason}"' if reason else ''
    return (f'{{"bucket":"{bucket}","start_time_ms":{start_time_ms},"bucket_start_time":{start_time_ms},'
            f'"reverted_ms":null{extra}}}')


def record(**overrides) -> StandardMinerAccount:
    fields = dict(opened_at_ms=OPENED_MS, opening_leverage_tier=2, asset_class="all_markets", account_size=25_000.0,
                  locked_theta=12.5, opening_price_usd=400.0, burned_theta=12.5,
                  referral_hotkey=ENTITY.ss58_address)
    fields.update(overrides)
    return StandardMinerAccount(**fields)


def _server():
    server = object.__new__(ValidatorRestServer)
    server.accessible_api_keys = list(KEYS)
    server.api_keys_data = {key: {"tier": tier} for key, (_, tier) in KEYS.items()}
    server.api_key_to_alias = {key: alias for key, (alias, _) in KEYS.items()}
    server._entity_client = MagicMock()
    server._entity_client.get_entity_data.side_effect = {ENTITY.ss58_address: {"subaccounts": {}}}.get
    server._entity_client.is_permissionless_entity_miner.return_value = False
    server._position_client = MagicMock()
    server._position_client.get_positions_for_one_hotkey.return_value = []
    server._challenge_period_client = MagicMock()
    server._challenge_period_client.get_dashboard.return_value = dict(STAGE)
    server._challenge_period_client.get_bucket_history.return_value = [dict(entry) for entry in HISTORY]
    server._elimination_client = MagicMock()
    server._elimination_client.get_elimination.return_value = {"reason": "ACCOUNT_CLOSED"}
    server._miner_account_client = MagicMock()
    server._miner_account_client.get_standard_account.return_value = None
    return server


class TestChallengePeriodEndpoint(unittest.TestCase):

    def setUp(self):
        clock = patch.object(TimeUtil, "now_in_millis", return_value=NOW_MS)
        clock.start()
        self.addCleanup(clock.stop)
        self.server = _server()
        self.app = Flask(__name__)
        self.app.config["TESTING"] = True
        self.app.json.sort_keys = False  # as the REST server runs (BaseRestServer), so the key order is pinned too
        self.app.route("/challenge-period/<minerid>", methods=["GET"])(self.server.get_challenge_period)
        self.client = self.app.test_client()

    def _get(self, path, key="tier-0", headers=None):
        headers = dict(headers or {})
        if key is not None:
            headers["Authorization"] = f"Bearer {key}"
        return self.client.get(path, headers=headers)

    def _no_stage(self):
        self.server._challenge_period_client.get_dashboard.return_value = None
        self.server._challenge_period_client.get_bucket_history.return_value = None

    # ---------------------------------------------------------------- unchanged without ?account=true

    def test_the_current_stage_is_answered_as_before(self):
        resp = self._get(f"/challenge-period/{HOTKEY}")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.data, (
            f'{{"status":"success","hotkey":"{HOTKEY}","timestamp":{NOW_MS},'
            f'"challenge_period":{entry_json("SUBACCOUNT_CHALLENGE", OPENED_MS)}}}\n').encode())
        self.server._miner_account_client.get_standard_account.assert_not_called()

    def test_the_history_is_answered_as_before_with_the_elimination_reason(self):
        resp = self._get(f"/challenge-period/{HOTKEY}?history=true")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.data, (
            f'{{"status":"success","hotkey":"{HOTKEY}","timestamp":{NOW_MS},'
            f'"history":[{entry_json("SUBACCOUNT_CHALLENGE", OPENED_MS)},'
            f'{entry_json("ELIMINATED", CLOSED_MS, "ACCOUNT_CLOSED")}]}}\n').encode())
        self.server._miner_account_client.get_standard_account.assert_not_called()

    def test_an_elimination_reason_that_cannot_be_read_is_left_out_as_before(self):
        self.server._elimination_client.get_elimination.side_effect = ConnectionError("down")
        resp = self._get(f"/challenge-period/{HOTKEY}?history=true")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.get_json()["history"], HISTORY)

    def test_a_stage_that_cannot_be_read_is_a_500_as_before_and_no_record_is_looked_up(self):
        self.server._challenge_period_client.get_dashboard.side_effect = ConnectionError("down")
        self.server._challenge_period_client.get_bucket_history.side_effect = ConnectionError("down")
        for query in ("", "?account=true", "?history=true&account=true"):
            with self.subTest(query=query):
                resp = self._get(f"/challenge-period/{HOTKEY}{query}")
                self.assertEqual(resp.status_code, 500)
                self.assertEqual(resp.data, b'{"error":"Internal server error retrieving challenge period data"}\n')
        self.server._miner_account_client.get_standard_account.assert_not_called()

    def test_a_hotkey_without_a_stage_is_404_as_before_even_with_an_account(self):
        self._no_stage()
        self.server._miner_account_client.get_standard_account.return_value = record()
        for path in (f"/challenge-period/{HOTKEY}", f"/challenge-period/{HOTKEY}?history=true",
                     f"/challenge-period/{HOTKEY}?account=false"):
            with self.subTest(path=path):
                resp = self._get(path)
                self.assertEqual(resp.status_code, 404)
                self.assertEqual(resp.data, f'{{"error":"Miner ID {HOTKEY} not found"}}\n'.encode())
        self.server._miner_account_client.get_standard_account.assert_not_called()

    # ---------------------------------------------------------------- the account record with ?account=true

    def test_a_stage_and_an_open_account(self):
        self.server._miner_account_client.get_standard_account.return_value = record()
        resp = self._get(f"/challenge-period/{HOTKEY}?account=true")
        self.assertEqual(resp.status_code, 200)
        # The answer without the parameter, with the record added last
        self.assertEqual(resp.data, (
            f'{{"status":"success","hotkey":"{HOTKEY}","timestamp":{NOW_MS},'
            f'"challenge_period":{entry_json("SUBACCOUNT_CHALLENGE", OPENED_MS)},'
            f'"standard_account":{{"exists":true,"opened_at_ms":{OPENED_MS},"closed_at_ms":null,'
            f'"closed_reason":null}}}}\n').encode())
        self.server._miner_account_client.get_standard_account.assert_called_once_with(HOTKEY)

    def test_a_stage_and_no_account_record(self):
        # A miner on the existing rules, or an entity subaccount: it has a stage but no standard account record
        resp = self._get(f"/challenge-period/{HOTKEY}?account=true")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.get_json()["challenge_period"], STAGE)
        self.assertEqual(resp.get_json()["standard_account"], {"exists": False})

    def test_an_account_without_a_stage_is_still_404_and_says_the_account_exists(self):
        self._no_stage()
        self.server._miner_account_client.get_standard_account.return_value = record()
        resp = self._get(f"/challenge-period/{HOTKEY}?account=true")
        self.assertEqual(resp.status_code, 404)
        self.assertEqual(resp.get_json(), {
            "error": f"Miner ID {HOTKEY} not found",
            "standard_account": {"exists": True, "opened_at_ms": OPENED_MS, "closed_at_ms": None,
                                 "closed_reason": None}})

    def test_a_closed_account_without_a_stage_says_when_and_why_it_closed(self):
        self._no_stage()
        self.server._miner_account_client.get_standard_account.return_value = record(
            closed_at_ms=CLOSED_MS, closed_reason="ACCOUNT_CLOSED")
        resp = self._get(f"/challenge-period/{HOTKEY}?account=true")
        self.assertEqual(resp.status_code, 404)
        self.assertEqual(resp.get_json()["standard_account"], {
            "exists": True, "opened_at_ms": OPENED_MS, "closed_at_ms": CLOSED_MS, "closed_reason": "ACCOUNT_CLOSED"})

    def test_a_hotkey_that_never_opened_an_account(self):
        self._no_stage()
        resp = self._get(f"/challenge-period/{HOTKEY}?account=true")
        self.assertEqual(resp.status_code, 404)
        self.assertEqual(resp.get_json(), {"error": f"Miner ID {HOTKEY} not found",
                                           "standard_account": {"exists": False}})

    def test_the_history_404_carries_the_account_record_too(self):
        self._no_stage()
        self.server._miner_account_client.get_standard_account.return_value = record()
        resp = self._get(f"/challenge-period/{HOTKEY}?history=true&account=true")
        self.assertEqual(resp.status_code, 404)
        self.assertEqual(resp.get_json(), {
            "error": f"Miner ID {HOTKEY} not found",
            "standard_account": {"exists": True, "opened_at_ms": OPENED_MS, "closed_at_ms": None,
                                 "closed_reason": None}})

    def test_a_close_recorded_without_a_reason_answers_a_null_reason(self):
        # Accounts closed before the reason was recorded: closed_at_ms says it closed
        self._no_stage()
        self.server._miner_account_client.get_standard_account.return_value = record(closed_at_ms=CLOSED_MS)
        account = self._get(f"/challenge-period/{HOTKEY}?account=true").get_json()["standard_account"]
        self.assertEqual((account["closed_at_ms"], account["closed_reason"]), (CLOSED_MS, None))

    def test_the_history_carries_the_account_record_too(self):
        self.server._miner_account_client.get_standard_account.return_value = record(
            closed_at_ms=CLOSED_MS, closed_reason="ACCOUNT_CLOSED")
        resp = self._get(f"/challenge-period/{HOTKEY}?history=true&account=TRUE")
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertEqual(body["history"], [HISTORY[0], {**HISTORY[1], "reason": "ACCOUNT_CLOSED"}])
        self.assertEqual(body["standard_account"]["closed_at_ms"], CLOSED_MS)

    def test_only_the_existence_fields_are_answered(self):
        # The route is open to every key tier: the account's size, collateral, burn, refund and referral are not
        self.server._miner_account_client.get_standard_account.return_value = record(
            refund_usd=10.0, closed_at_ms=CLOSED_MS, closed_reason="INACTIVE", pro_account_size=100_000.0)
        account = self._get(f"/challenge-period/{HOTKEY}?account=true").get_json()["standard_account"]
        self.assertEqual(set(account), {"exists", "opened_at_ms", "closed_at_ms", "closed_reason"})

    def test_a_reopened_account_reads_as_open(self):
        # As MinerAccountManager.reopen_standard_account leaves it: the close and its refund cleared
        closed = record(closed_at_ms=CLOSED_MS, closed_reason="ACCOUNT_CLOSED", refund_usd=0.0)
        reopened = replace(closed, reopened_at_ms=CLOSED_MS + 1, **{name: None for name in END_FIELDS})
        self.server._miner_account_client.get_standard_account.return_value = reopened
        account = self._get(f"/challenge-period/{HOTKEY}?account=true").get_json()["standard_account"]
        self.assertEqual((account["exists"], account["closed_at_ms"], account["closed_reason"]), (True, None, None))

    def test_a_failed_record_read_is_an_error_never_no_account(self):
        # The client unreachable, or an answer that is neither a record nor None
        lookup = self.server._miner_account_client.get_standard_account
        for failure in ({"side_effect": ConnectionError("down")}, {"return_value": {"opened_at_ms": OPENED_MS}}):
            for stage in (STAGE, None):
                with self.subTest(failure=failure, stage=stage):
                    lookup.reset_mock(return_value=True, side_effect=True)
                    lookup.configure_mock(**failure)
                    self.server._challenge_period_client.get_dashboard.return_value = stage
                    resp = self._get(f"/challenge-period/{HOTKEY}?account=true")
                    self.assertEqual(resp.status_code, 500)
                    self.assertEqual(resp.get_json(), {"error": "Internal server error retrieving the account record"})

    def test_the_record_is_read_after_the_stage(self):
        # An opening writes the record before the stage: read the other way round, an opening landing between the
        # two reads would answer a stage with no account
        calls = MagicMock()
        calls.attach_mock(self.server._challenge_period_client.get_dashboard, "get_dashboard")
        calls.attach_mock(self.server._miner_account_client.get_standard_account, "get_standard_account")
        self._get(f"/challenge-period/{HOTKEY}?account=true")
        self.assertEqual([name for name, _, _ in calls.mock_calls], ["get_dashboard", "get_standard_account"])

    # ---------------------------------------------------------------- read as before

    def test_the_account_record_is_read_as_the_stage_is(self):
        self.server._miner_account_client.get_standard_account.return_value = record()
        path = f"/challenge-period/{HOTKEY}"
        self.assertEqual(self._get(f"{path}?account=true", key=None).status_code, 401)
        self.assertEqual(self._get(f"{path}?account=true", key="entity-key").status_code, 403)
        # A signature covers the path without its query, as for ?history=true
        for signer, expected in ((MINER, 200), (EVE, 403)):
            with self.subTest(signer=signer.ss58_address):
                headers = {"Vanta-Hotkey": signer.ss58_address, "Vanta-Timestamp": str(NOW_MS),
                           "Vanta-Signature": signer.sign(f"GET|{path}|{NOW_MS}".encode()).hex()}
                resp = self._get(f"{path}?account=true", key=None, headers=headers)
                self.assertEqual(resp.status_code, expected)
        # Only the read let in looked the record up
        self.server._miner_account_client.get_standard_account.assert_called_once_with(HOTKEY)

    def test_the_parameter_adds_one_lookup_to_the_one_a_pems_read_already_makes(self):
        # A permissionless entity miner reading its referred trader is let in on the trader's record: the parameter
        # looks it up once more, and only then
        lookup = self.server._miner_account_client.get_standard_account
        self.server._entity_client.is_permissionless_entity_miner.side_effect = (
            lambda hotkey, active_only=False: hotkey == ENTITY.ss58_address)
        lookup.return_value = record()
        self.assertEqual(self._get(f"/challenge-period/{HOTKEY}", key="entity-key").status_code, 200)
        self.assertEqual(lookup.call_count, 1)
        lookup.reset_mock()
        resp = self._get(f"/challenge-period/{HOTKEY}?account=true", key="entity-key")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.get_json()["standard_account"]["opened_at_ms"], OPENED_MS)
        self.assertEqual(lookup.call_count, 2)


if __name__ == "__main__":
    unittest.main()
