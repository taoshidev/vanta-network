"""
How the validator takes in an order a trader signed and a permissionless entity miner relayed
(Validator._receive_signal_sync with an envelope, docs/pem_envelope.md): the checks on the envelope, the relay
and the trader, that the order is processed as the trader with the relay recorded, the one-use-per-payload
replay guard, and that orders without an envelope are unchanged. The order processor is mocked; the uuid tracker
is the validator's own.
"""
import contextlib
import hashlib
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import bittensor as bt
from bittensor_wallet import Keypair

from neurons.validator import Validator
from shared_objects.pem_envelope import build_payload, sign_payload
from shared_objects.rate_limiter import RateLimiter
from template.protocol import SendSignal
from time_util.time_util import TimeUtil
from vali_objects.enums.execution_type_enum import ExecutionType
from vali_objects.uuid_tracker import UUIDTracker
from vali_objects.vali_config import ValiConfig, TradePair

TRADER = Keypair.create_from_uri("//Alice")
OTHER_TRADER = Keypair.create_from_uri("//Dave")
PEM = Keypair.create_from_uri("//Bob")
OTHER_PEM = Keypair.create_from_uri("//Charlie")
MARKET = {"execution_type": "MARKET", "trade_pair": "BTCUSDC", "order_type": "LONG", "leverage": 0.1}
NETUID = 8


class TestPemOrderRouting(unittest.TestCase):

    def setUp(self):
        self.registered = {TRADER.ss58_address, OTHER_TRADER.ss58_address, PEM.ss58_address, OTHER_PEM.ss58_address}
        self.pems = {PEM.ss58_address}
        # PEMs that closed or were blacklisted: they keep the role
        self.deactivated = set()
        # The elimination client's local cache, {hotkey: elimination row}: None until its first refresh lands
        self.eliminations = {}

        v = object.__new__(Validator)
        v.wallet = SimpleNamespace(hotkey=SimpleNamespace(ss58_address="validator_hotkey"))
        v.config = SimpleNamespace(netuid=NETUID)
        v.subtensor_ops_manager = Mock()
        v.subtensor_ops_manager.is_hotkey_registered_cached.side_effect = lambda hk: hk in self.registered
        v.entity_client = Mock()
        v.entity_client.is_permissionless_entity_miner.side_effect = (
            lambda hk, active_only=False: hk in self.pems and not (active_only and hk in self.deactivated))
        v.elimination_client = Mock()
        v.elimination_client.get_from_local_cache.side_effect = self._from_elimination_cache
        v.order_rate_limiter = RateLimiter()
        v.is_mothership = False
        v.order_sender_rate_limiter = RateLimiter(max_requests_per_window=ValiConfig.ORDER_SENDER_RATE_LIMIT_PER_MINUTE,
                                                  rate_limit_window_duration_seconds=60)
        v.position_inspector_rate_limiter = RateLimiter()
        v.relay_rate_limiter = RateLimiter(max_requests_per_window=ValiConfig.PEM_RELAY_RATE_LIMIT_PER_MINUTE,
                                           rate_limit_window_duration_seconds=60)
        v.order_sync = Mock()
        v.order_sync.is_sync_waiting.return_value = False
        v.order_sync.begin_order.side_effect = lambda: contextlib.nullcontext(SimpleNamespace(rejected=False))
        v.uuid_tracker = UUIDTracker()
        v.order_processor = Mock()
        v.order_processor.validate.return_value = (True, "", None)
        v.order_processor.process_vanta_signal.return_value = Mock(
            get_response_json=Mock(return_value="{}"), should_track_uuid=True, order_for_logging=None)
        self.validator = v
        self.process = v.order_processor.process_vanta_signal

    def _from_elimination_cache(self, key, default=None):
        # As RPCClientBase.get_from_local_cache: the cache is {} until its first refresh lands
        cache = {} if self.eliminations is None else {"eliminations": self.eliminations}
        return cache.get(key, default)

    def _eliminate(self, hotkey, reason="MAX_TOTAL_DRAWDOWN"):
        self.eliminations[hotkey] = {"hotkey": hotkey, "reason": reason, "elimination_initiated_time_ms": 1}

    def _envelope(self, signal=MARKET, trader=TRADER, relay=PEM, netuid=NETUID, order_uuid=None, timestamp_ms=None):
        payload = build_payload(trader.ss58_address, relay.ss58_address, signal, netuid, order_uuid, timestamp_ms)
        return payload, sign_payload(payload, trader)

    def _send(self, payload=None, signature=None, sender=PEM, signal=None, subaccount_id=None, miner_order_uuid=""):
        synapse = SendSignal(signal=signal or {}, origin_payload=payload, origin_signature=signature,
                             subaccount_id=subaccount_id, miner_order_uuid=miner_order_uuid)
        synapse.dendrite = bt.TerminalInfo(hotkey=sender.ss58_address if isinstance(sender, Keypair) else sender)
        return self.validator._receive_signal_sync(synapse)

    def assertRejected(self, synapse, reason):
        self.assertFalse(synapse.successfully_processed)
        self.assertIn(reason, synapse.error_message)
        self.assertFalse(synapse.should_retry)
        self.process.assert_not_called()

    # ==================== Accepted ====================

    def test_a_relayed_order_is_processed_as_the_trader_with_the_relay_recorded(self):
        payload, signature = self._envelope(order_uuid="order-1")
        synapse = self._send(payload, signature)
        self.assertTrue(synapse.successfully_processed, synapse.error_message)

        self.validator.order_processor.validate.assert_called_once()
        self.assertEqual(self.validator.order_processor.validate.call_args.kwargs["hotkey"], TRADER.ss58_address)
        kwargs = self.process.call_args.kwargs
        self.assertEqual(kwargs["hotkey"], TRADER.ss58_address)
        self.assertEqual(kwargs["relay_hotkey"], PEM.ss58_address)
        self.assertEqual(kwargs["order_uuid"], "order-1")
        self.assertEqual(kwargs["signal"].trade_pair, TradePair.BTCUSDC)
        self.assertEqual(kwargs["signal"].execution_type, ExecutionType.MARKET)

    def test_the_synapse_signal_may_repeat_the_envelopes(self):
        payload, signature = self._envelope()
        self.assertTrue(self._send(payload, signature, signal=dict(MARKET)).successfully_processed)

    def test_an_order_without_an_envelope_is_unchanged(self):
        synapse = self._send(signal=MARKET, sender=TRADER, miner_order_uuid="direct-1")
        self.assertTrue(synapse.successfully_processed, synapse.error_message)
        kwargs = self.process.call_args.kwargs
        self.assertEqual(kwargs["hotkey"], TRADER.ss58_address)
        self.assertIsNone(kwargs["relay_hotkey"])
        self.validator.entity_client.is_permissionless_entity_miner.assert_not_called()

    def test_a_subaccount_order_is_unchanged(self):
        synapse = self._send(signal=MARKET, sender=OTHER_PEM, subaccount_id=3, miner_order_uuid="sub-1")
        self.assertTrue(synapse.successfully_processed, synapse.error_message)
        kwargs = self.process.call_args.kwargs
        self.assertEqual(kwargs["hotkey"], f"{OTHER_PEM.ss58_address}_3")
        self.assertIsNone(kwargs["relay_hotkey"])

    # ==================== The envelope ====================

    def test_an_envelope_with_a_subaccount_id_is_refused(self):
        payload, signature = self._envelope()
        self.assertRejected(self._send(payload, signature, subaccount_id=0), "subaccount_id")

    def test_a_bad_or_missing_signature_is_refused(self):
        payload, signature = self._envelope()
        other_payload, _ = self._envelope(order_uuid="another")
        for p, s in ((payload, sign_payload(payload, PEM)), (other_payload, signature), (payload, None),
                     (None, signature), (payload, "zz")):
            with self.subTest(payload=p, signature=s):
                self.assertRejected(self._send(p, s), "Invalid order envelope")

    def test_the_sender_must_be_the_signed_relay(self):
        payload, signature = self._envelope(relay=PEM)
        self.pems.add(OTHER_PEM.ss58_address)
        self.assertRejected(self._send(payload, signature, sender=OTHER_PEM), "is not the sender")

    def test_the_netuid_must_match(self):
        payload, signature = self._envelope(netuid=116)
        self.assertRejected(self._send(payload, signature), "netuid 116")

    def test_a_stale_or_future_timestamp_is_refused(self):
        now = TimeUtil.now_in_millis()
        for ts in (now - ValiConfig.PEM_ENVELOPE_MAX_AGE_MS - 5_000, now + ValiConfig.PEM_ENVELOPE_MAX_FUTURE_MS + 5_000):
            with self.subTest(timestamp_ms=ts):
                payload, signature = self._envelope(timestamp_ms=ts)
                self.assertRejected(self._send(payload, signature), "window")

    def test_a_synapse_signal_that_differs_is_refused(self):
        payload, signature = self._envelope()
        self.assertRejected(self._send(payload, signature, signal={**MARKET, "leverage": 0.5}), "differs")

    # ==================== The relay and the trader ====================

    def test_the_relay_must_be_a_permissionless_entity_miner(self):
        payload, signature = self._envelope(relay=OTHER_PEM)
        self.assertRejected(self._send(payload, signature, sender=OTHER_PEM), "not registered as a permissionless_entity_miner")

    def test_a_closed_or_blacklisted_relay_is_refused(self):
        self.deactivated.add(PEM.ss58_address)
        payload, signature = self._envelope()
        synapse = self._send(payload, signature)
        self.assertRejected(synapse, f"The relay {PEM.ss58_address} has closed or been blacklisted")
        self.assertEqual(synapse.error_code, "relay_deactivated")
        self.assertFalse(synapse.should_retry)
        self.validator.order_processor.validate.assert_not_called()
        # Refused before the payload is claimed, so the same payload goes through once a blacklist is lifted
        self.deactivated.clear()
        self.assertTrue(self._send(payload, signature).successfully_processed)

    def test_an_eliminated_relay_is_refused(self):
        # An elimination leaves the entity's role in place, so the role check alone would let it keep relaying
        self._eliminate(PEM.ss58_address, "DEREGISTERED")
        payload, signature = self._envelope()
        synapse = self._send(payload, signature)
        # The refusal names the elimination's reason, so the relay's operator can tell what to ask about
        self.assertRejected(synapse, f"The relay {PEM.ss58_address} has been eliminated (DEREGISTERED)")
        self.assertEqual(synapse.error_code, "relay_eliminated")
        self.validator.order_processor.validate.assert_not_called()
        # Refused before the payload is claimed, so the same payload goes through once the elimination is reverted
        del self.eliminations[PEM.ss58_address]
        self.assertTrue(self._send(payload, signature).successfully_processed)

    def test_an_eliminated_relay_is_refused_before_the_traders_limit_and_the_replay_checks(self):
        used_payload, used_signature = self._envelope(order_uuid="used")
        self.assertTrue(self._send(used_payload, used_signature).successfully_processed)
        traders_count = self.validator.order_rate_limiter.requests_history[TRADER.ss58_address][1]

        self._eliminate(PEM.ss58_address)
        self.validator.uuid_tracker.exists = Mock(wraps=self.validator.uuid_tracker.exists)
        # More refusals than the trader's limit allows orders
        for i in range(self.validator.order_rate_limiter.max_requests_per_window + 5):
            payload, signature = self._envelope(order_uuid=f"refused-{i}")
            self.assertEqual(self._send(payload, signature).error_code, "relay_eliminated")
        # A used payload is refused as the relay's, not as a duplicate
        self.assertEqual(self._send(used_payload, used_signature).error_code, "relay_eliminated")

        self.validator.uuid_tracker.exists.assert_not_called()
        self.assertEqual(self.validator.order_rate_limiter.requests_history[TRADER.ss58_address][1], traders_count)
        self.validator.order_processor.validate.assert_called_once()

    def test_a_relay_that_is_not_eliminated_is_accepted(self):
        self._eliminate(OTHER_PEM.ss58_address)
        synapse = self._send(*self._envelope())
        self.assertTrue(synapse.successfully_processed, synapse.error_message)
        self.validator.elimination_client.get_from_local_cache.assert_called_once_with("eliminations")

    def test_an_eliminated_trader_is_still_left_to_the_account_rules(self):
        # The relay check reads the relay only. The trader's elimination is refused when the order is validated
        self._eliminate(TRADER.ss58_address)
        self.validator.order_processor.validate.return_value = (False, "Miner has been eliminated", None)
        synapse = self._send(*self._envelope())
        self.assertFalse(synapse.successfully_processed)
        self.assertEqual(synapse.error_code, "rejected")
        self.assertEqual(self.validator.order_processor.validate.call_args.kwargs["hotkey"], TRADER.ss58_address)
        self.validator.elimination_client.get_from_local_cache.assert_called_once_with("eliminations")
        # A direct order does not read it at all
        self.validator.elimination_client.get_from_local_cache.reset_mock()
        direct = self._send(signal=MARKET, sender=TRADER, miner_order_uuid="direct-eliminated")
        self.assertEqual(direct.error_code, "rejected")
        self.validator.elimination_client.get_from_local_cache.assert_not_called()

    def test_a_relay_is_refused_for_a_retry_until_the_elimination_cache_has_loaded(self):
        # Before the cache's first refresh lands (just after a restart, or while the elimination server is down),
        # nothing says whether the relay is eliminated, so it is not let through
        self.eliminations = None
        payload, signature = self._envelope()
        synapse = self._send(payload, signature)
        self.assertFalse(synapse.successfully_processed)
        self.assertEqual(synapse.error_code, "relay_check_unavailable")
        self.assertTrue(synapse.should_retry)
        self.assertIn("try again shortly", synapse.error_message)
        self.validator.order_processor.validate.assert_not_called()
        self.process.assert_not_called()
        # A sender without the role is still refused for good
        other_payload, other_signature = self._envelope(relay=OTHER_PEM)
        refused = self._send(other_payload, other_signature, sender=OTHER_PEM)
        self.assertRejected(refused, "not registered as a permissionless_entity_miner")
        self.assertEqual(refused.error_code, "not_permissionless_entity_miner")
        # Nothing was claimed, so the same payload goes through once the cache has loaded
        self.eliminations = {}
        self.assertTrue(self._send(payload, signature).successfully_processed)

    def test_a_failed_elimination_lookup_is_a_clean_refusal(self):
        # Refused like a failed role check: retried only for a transient failure, and never an unhandled exception
        for error, retry in ((ConnectionRefusedError("elimination cache"), True), (RuntimeError("bad cache"), False)):
            with self.subTest(error=type(error).__name__):
                self.validator.elimination_client.get_from_local_cache.side_effect = error
                synapse = self._send(*self._envelope())
                self.assertFalse(synapse.successfully_processed)
                self.assertEqual(synapse.error_code, "relay_check_unavailable")
                self.assertEqual(synapse.should_retry, retry)
                self.validator.order_processor.validate.assert_not_called()
                self.process.assert_not_called()

    def test_the_trader_must_be_registered(self):
        self.registered.discard(TRADER.ss58_address)
        payload, signature = self._envelope()
        self.assertRejected(self._send(payload, signature), "is not registered on netuid")

    def test_a_failed_relay_lookup_asks_for_a_retry(self):
        self.validator.entity_client.is_permissionless_entity_miner.side_effect = ConnectionRefusedError("core down")
        payload, signature = self._envelope()
        synapse = self._send(payload, signature)
        self.assertFalse(synapse.successfully_processed)
        self.assertTrue(synapse.should_retry)
        self.process.assert_not_called()

    def test_the_traders_account_rules_apply(self):
        self.validator.order_processor.validate.return_value = (False, "Miner has been eliminated", None)
        payload, signature = self._envelope()
        synapse = self._send(payload, signature)
        self.assertFalse(synapse.successfully_processed)
        self.assertIn("eliminated", synapse.error_message)
        self.assertEqual(self.validator.order_processor.validate.call_args.kwargs["hotkey"], TRADER.ss58_address)

    # ==================== Rate limit ====================

    def test_refused_envelopes_do_not_spend_the_traders_rate_limit(self):
        payload, signature = self._envelope()
        bad = sign_payload(payload, PEM)
        for _ in range(self.validator.order_rate_limiter.max_requests_per_window + 5):
            self.assertFalse(self._send(payload, bad).successfully_processed)
        self.assertTrue(self._send(payload, signature).successfully_processed)

    def test_the_rate_limit_is_the_traders_not_the_relays(self):
        for i in range(self.validator.order_rate_limiter.max_requests_per_window):
            payload, signature = self._envelope(order_uuid=f"a-{i}")
            self.assertTrue(self._send(payload, signature).successfully_processed)
        payload, signature = self._envelope(order_uuid="a-over")
        limited = self._send(payload, signature)
        self.assertIn("Rate limited", limited.error_message)
        self.assertEqual(limited.error_code, "rate_limited")
        self.assertFalse(limited.should_retry)
        # The same relay still sends for another trader
        payload, signature = self._envelope(trader=OTHER_TRADER, order_uuid="b-0")
        self.assertTrue(self._send(payload, signature).successfully_processed)

    # ==================== Replay ====================

    def test_a_signed_payload_is_accepted_once(self):
        for signal in (MARKET, {"execution_type": "FLAT_ALL"},
                       {"execution_type": "LIMIT_CANCEL", "trade_pair": "BTCUSDC"}):
            with self.subTest(execution_type=signal["execution_type"]):
                order_uuid = "ALL" if signal["execution_type"] != "MARKET" else None
                payload, signature = self._envelope(signal=signal, order_uuid=order_uuid)
                self.assertTrue(self._send(payload, signature).successfully_processed)
                calls = self.process.call_count
                # Re-sent as is, and with a fresh signature over the same payload
                for s in (signature, sign_payload(payload, TRADER)):
                    synapse = self._send(payload, s)
                    self.assertFalse(synapse.successfully_processed)
                    self.assertIn("already been received", synapse.error_message)
                self.assertEqual(self.process.call_count, calls)

    def test_a_duplicate_is_not_reported_as_signed_before_a_restart(self):
        payload, signature = self._envelope(signal={"execution_type": "FLAT_ALL"}, order_uuid="ALL")
        self.assertTrue(self._send(payload, signature).successfully_processed)
        # Past the pre-check, so the claim itself refuses it
        self.validator.uuid_tracker.exists = lambda uuid: False
        synapse = self._send(payload, signature)
        self.assertIn("already been received", synapse.error_message)
        self.assertNotIn("restarted", synapse.error_message)
        self.assertEqual(synapse.error_code, "duplicate")

    def test_a_new_flat_all_of_all_is_a_new_payload(self):
        now = TimeUtil.now_in_millis()
        first = self._envelope(signal={"execution_type": "FLAT_ALL"}, order_uuid="ALL", timestamp_ms=now)
        second = self._envelope(signal={"execution_type": "FLAT_ALL"}, order_uuid="ALL", timestamp_ms=now + 1)
        self.assertTrue(self._send(*first).successfully_processed)
        self.assertTrue(self._send(*second).successfully_processed)
        self.assertEqual(self.process.call_count, 2)

    def test_a_failed_apply_releases_the_payload_for_a_retry(self):
        self.process.side_effect = [ConnectionRefusedError("market order server bouncing"), self.process.return_value]
        payload, signature = self._envelope()
        failed = self._send(payload, signature)
        self.assertFalse(failed.successfully_processed)
        self.assertTrue(failed.should_retry)
        retried = self._send(payload, signature)
        self.assertTrue(retried.successfully_processed, retried.error_message)

    def test_a_used_order_uuid_is_refused_and_frees_the_payload(self):
        first, signature = self._envelope(order_uuid="dup")
        self.assertTrue(self._send(first, signature).successfully_processed)
        second, signature = self._envelope(order_uuid="dup", timestamp_ms=TimeUtil.now_in_millis() + 1)
        synapse = self._send(second, signature)
        self.assertFalse(synapse.successfully_processed)
        self.assertIn("already been received", synapse.error_message)
        self.assertFalse(self.validator.uuid_tracker.exists("envelope:" + hashlib.sha256(second.encode()).hexdigest()))


    def test_resending_a_used_envelope_does_not_spend_the_traders_rate_limit(self):
        payload, signature = self._envelope(order_uuid="once")
        self.assertTrue(self._send(payload, signature).successfully_processed)
        for _ in range(self.validator.order_rate_limiter.max_requests_per_window + 5):
            synapse = self._send(payload, signature)
            self.assertIn("already been received", synapse.error_message)
        # The trader's own direct order, and a new order through the relay, still go through
        self.assertTrue(self._send(signal=MARKET, sender=TRADER, miner_order_uuid="direct").successfully_processed)
        payload, signature = self._envelope(order_uuid="next")
        self.assertTrue(self._send(payload, signature).successfully_processed)

    def test_a_used_order_uuid_does_not_spend_the_traders_rate_limit(self):
        payload, signature = self._envelope(order_uuid="taken")
        self.assertTrue(self._send(payload, signature).successfully_processed)
        for i in range(self.validator.order_rate_limiter.max_requests_per_window + 5):
            payload, signature = self._envelope(order_uuid="taken", timestamp_ms=TimeUtil.now_in_millis() + i + 1)
            self.assertIn("already been received", self._send(payload, signature).error_message)
        payload, signature = self._envelope(order_uuid="fresh")
        self.assertTrue(self._send(payload, signature).successfully_processed)

    # ==================== The claim fails closed ====================

    def test_an_unreachable_claim_store_asks_for_a_retry(self):
        real_check_and_add = self.validator.uuid_tracker.check_and_add

        def check_and_add(uuid, fail_open=True, not_before_ms=None):
            if not fail_open:
                raise ConnectionRefusedError("dedup server down")
            return real_check_and_add(uuid)

        self.validator.uuid_tracker.check_and_add = check_and_add
        payload, signature = self._envelope()
        synapse = self._send(payload, signature)
        self.assertFalse(synapse.successfully_processed)
        self.assertTrue(synapse.should_retry)
        self.assertIn("try again", synapse.error_message)
        self.process.assert_not_called()

    def test_an_envelope_signed_before_a_restart_is_refused(self):
        payload, signature = self._envelope(signal={"execution_type": "FLAT_ALL"}, order_uuid="ALL")
        # The claim store started after the trader signed, so a claim made before the restart could be lost
        self.validator.uuid_tracker.claims_since_ms = TimeUtil.now_in_millis() + 1_000
        synapse = self._send(payload, signature)
        self.assertFalse(synapse.successfully_processed)
        self.assertFalse(synapse.should_retry)
        self.assertIn("signed before the validator restarted", synapse.error_message)
        self.assertEqual(synapse.error_code, "signed_before_restart")
        self.process.assert_not_called()


    # ==================== Bracket uuids are the same on every validator ====================

    def _brackets_processed(self, payload, signature):
        self.process.reset_mock()
        self.assertTrue(self._send(payload, signature).successfully_processed)
        return [b["order_uuid"] for b in self.process.call_args.kwargs["signal"].bracket_orders]

    def test_a_relayed_brackets_missing_uuid_is_derived_from_the_payload(self):
        # Another validator, started before the trader signs, receives the same envelope
        other = TestPemOrderRouting(methodName="setUp")
        other.setUp()
        edit = {"execution_type": "LIMIT_EDIT", "trade_pair": "BTCUSDC", "leverage": 0.1,
                "bracket_orders": [{"stop_loss": 90000.0}, {"order_uuid": "signed-uuid", "take_profit": 99000.0}]}
        payload, signature = self._envelope(signal=edit, order_uuid="the-edited-order")
        first = self._brackets_processed(payload, signature)
        payload_hash = hashlib.sha256(payload.encode()).hexdigest()
        self.assertEqual(first, [f"{payload_hash[:16]}-bracket-0", "signed-uuid"])
        self.assertEqual(other._brackets_processed(payload, signature), first)

    def test_a_new_edit_gets_new_bracket_uuids(self):
        edit = {"execution_type": "LIMIT_EDIT", "trade_pair": "BTCUSDC", "leverage": 0.1,
                "bracket_orders": [{"stop_loss": 90000.0}]}
        now = TimeUtil.now_in_millis()
        first = self._brackets_processed(*self._envelope(signal=edit, order_uuid="the-edited-order", timestamp_ms=now))
        second = self._brackets_processed(*self._envelope(signal=edit, order_uuid="the-edited-order", timestamp_ms=now + 1))
        self.assertNotEqual(first, second)

    def test_a_top_level_stop_loss_gets_a_derived_uuid(self):
        market = {**MARKET, "stop_loss": 90000.0}
        payload, signature = self._envelope(signal=market)
        payload_hash = hashlib.sha256(payload.encode()).hexdigest()
        self.assertEqual(self._brackets_processed(payload, signature), [f"{payload_hash[:16]}-bracket-0"])

    def test_a_miners_own_order_keeps_its_bracket_uuids(self):
        synapse = self._send(signal={**MARKET, "bracket_orders": [{"order_uuid": "mine", "stop_loss": 90000.0}]},
                             sender=TRADER, miner_order_uuid="direct-bracket")
        self.assertTrue(synapse.successfully_processed, synapse.error_message)
        self.assertEqual([b["order_uuid"] for b in self.process.call_args.kwargs["signal"].bracket_orders], ["mine"])

    # ==================== The sender's own budget ====================

    def test_a_role_that_arrives_later_is_honoured_at_once(self):
        # No cache of refusals: once the registration broadcast reaches this validator, the next relay is accepted
        payload, signature = self._envelope(relay=OTHER_PEM)
        synapse = self._send(payload, signature, sender=OTHER_PEM)
        self.assertIn("not registered as a permissionless_entity_miner", synapse.error_message)
        self.assertEqual(synapse.error_code, "not_permissionless_entity_miner")
        self.pems.add(OTHER_PEM.ss58_address)
        payload, signature = self._envelope(relay=OTHER_PEM)
        self.assertTrue(self._send(payload, signature, sender=OTHER_PEM).successfully_processed)

    def test_relayed_orders_are_limited_per_sender_before_verification(self):
        self.validator.relay_rate_limiter = RateLimiter(max_requests_per_window=3, rate_limit_window_duration_seconds=60)
        payload, signature = self._envelope()
        bad = sign_payload(payload, PEM)
        for _ in range(3):
            self.assertIn("Invalid order envelope", self._send(payload, bad).error_message)
        synapse = self._send(payload, signature)
        self.assertFalse(synapse.successfully_processed)
        self.assertIn("Relay rate limited", synapse.error_message)
        self.assertEqual(synapse.error_code, "relay_rate_limited")
        self.assertFalse(synapse.should_retry, "a retry inside the window is refused again")
        self.process.assert_not_called()
        # Another relay has its own budget
        self.pems.add(OTHER_PEM.ss58_address)
        payload, signature = self._envelope(relay=OTHER_PEM)
        self.assertTrue(self._send(payload, signature, sender=OTHER_PEM).successfully_processed)

    def test_the_default_relay_budget_matches_the_sender_limit(self):
        self.assertEqual(ValiConfig.PEM_RELAY_RATE_LIMIT_PER_MINUTE, ValiConfig.ORDER_SENDER_RATE_LIMIT_PER_MINUTE)
        self.assertEqual(self.validator.relay_rate_limiter.max_requests_per_window, 1200)

    # ==================== Refusal codes ====================

    def test_refusals_carry_a_code(self):
        now = TimeUtil.now_in_millis()
        cases = [
            (self._envelope(netuid=116), {}, "wrong_netuid"),
            (self._envelope(timestamp_ms=now - ValiConfig.PEM_ENVELOPE_MAX_AGE_MS - 5_000), {}, "envelope_expired"),
            (self._envelope(), {"signal": {**MARKET, "leverage": 0.5}}, "signal_mismatch"),
            (self._envelope(), {"subaccount_id": 0}, "invalid_request"),
        ]
        payload, _ = self._envelope()
        cases.append(((payload, sign_payload(payload, PEM)), {}, "invalid_envelope"))
        for (payload, signature), extra, code in cases:
            with self.subTest(code=code):
                synapse = self._send(payload, signature, **extra)
                self.assertFalse(synapse.successfully_processed)
                self.assertEqual(synapse.error_code, code)
        self.registered.discard(TRADER.ss58_address)
        self.assertEqual(self._send(*self._envelope()).error_code, "trader_not_registered")

    def test_a_duplicate_carries_its_code(self):
        payload, signature = self._envelope(signal={"execution_type": "FLAT_ALL"}, order_uuid="ALL")
        self.assertTrue(self._send(payload, signature).successfully_processed)
        self.assertEqual(self._send(payload, signature).error_code, "duplicate")

    def test_an_account_rule_refusal_is_rejected(self):
        self.validator.order_processor.validate.return_value = (False, "Miner has been eliminated", None)
        self.assertEqual(self._send(*self._envelope()).error_code, "rejected")

    def test_an_accepted_order_has_no_code(self):
        synapse = self._send(*self._envelope())
        self.assertTrue(synapse.successfully_processed)
        self.assertEqual(synapse.error_code, "")


if __name__ == "__main__":
    unittest.main()
