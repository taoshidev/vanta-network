# developer: Taoshi Inc
# Copyright (c) 2024 Taoshi Inc
"""
Unit tests for the authoritative order-UUID dedup (spec R2.6):
  - CommonDataServer check_and_add / release / exists / seed RPC methods (+ capacity eviction)
  - OrderUuidDedupClient wrapper (local read-cache + server-authoritative claim)

Covers the two scenarios the whole feature exists for:
  - MULTI-INSTANCE overlap: two clients on one server, only one claim wins.
  - RETRY safety (R4.1): claim -> apply fails -> release -> retry re-claims successfully.

LOCAL mode + set_direct_server routes client calls straight to an in-process server object.
"""
import unittest
from types import SimpleNamespace

from shared_objects.rpc.common_data_server import CommonDataServer
from shared_objects.rpc.common_data_client import CommonDataClient
from shared_objects.rpc.server_registry import ServerRegistry
from vali_objects.order_uuid_dedup_client import OrderUuidDedupClient
from vali_objects.vali_config import RPCConnectionMode


def _pos(order_uuids):
    """Minimal position-like object: has .orders, each with .order_uuid."""
    return SimpleNamespace(orders=[SimpleNamespace(order_uuid=u) for u in order_uuids])


class TestOrderUuidDedup(unittest.TestCase):

    def setUp(self):
        self.server = CommonDataServer(
            start_server=False,
            connection_mode=RPCConnectionMode.LOCAL,
            running_unit_tests=True,
        )
        self.dedup = self._new_client()

    def tearDown(self):
        ServerRegistry.unregister(self.server)

    def _new_client(self) -> OrderUuidDedupClient:
        """A fresh dedup client (own local cache) wired to the shared server — models one instance."""
        cdc = CommonDataClient(connection_mode=RPCConnectionMode.LOCAL, running_unit_tests=True)
        cdc.set_direct_server(self.server)
        return OrderUuidDedupClient(common_data_client=cdc)

    # ==================== Core claim semantics ====================

    def test_check_and_add_claims_once(self):
        self.assertTrue(self.dedup.check_and_add("uuid-1"), "first claim succeeds")
        self.assertFalse(self.dedup.check_and_add("uuid-1"), "second claim is a duplicate")

    def test_exists_reflects_claim(self):
        self.assertFalse(self.dedup.exists("uuid-x"))
        self.dedup.check_and_add("uuid-x")
        self.assertTrue(self.dedup.exists("uuid-x"))

    def test_falsy_uuid_not_dedup_able(self):
        """None/empty uuid can't be claimed or deduped -> always 'proceed', never recorded."""
        self.assertTrue(self.dedup.check_and_add(None))
        self.assertTrue(self.dedup.check_and_add(""))
        self.assertFalse(self.dedup.exists(None))
        self.assertEqual(self.server.order_uuid_count_rpc(), 0)

    def test_release_allows_reclaim(self):
        self.assertTrue(self.dedup.check_and_add("uuid-r"))
        self.assertFalse(self.dedup.check_and_add("uuid-r"), "still claimed")
        self.dedup.release("uuid-r")
        self.assertFalse(self.dedup.exists("uuid-r"), "released locally")
        self.assertTrue(self.dedup.check_and_add("uuid-r"), "re-claim after release succeeds")

    # ==================== Seeding from position history ====================

    def test_add_initial_uuids_seeds_server_and_local(self):
        hk_to_positions = {
            "hk1": [_pos(["a", "b"]), _pos(["c"])],
            "hk2": [_pos(["d"])],
        }
        self.dedup.add_initial_uuids(hk_to_positions)
        for u in ["a", "b", "c", "d"]:
            self.assertTrue(self.server.order_uuid_exists_rpc(u), f"{u} seeded on server")
            self.assertTrue(self.dedup.exists(u), f"{u} warmed in local cache")
        # A seeded uuid is treated as a duplicate (already applied historically).
        self.assertFalse(self.dedup.check_and_add("a"))

    # ==================== Capacity eviction ====================

    def test_capacity_eviction_fifo(self):
        # Capacity applies to CONFIRMED (committed) uuids; claims are provisional until confirmed.
        self.server._order_uuid_capacity = 3
        for u in ["u1", "u2", "u3"]:
            self.dedup.check_and_add(u)
            self.dedup.confirm(u)
        self.assertEqual(self.server.order_uuid_count_rpc(), 3)
        self.dedup.check_and_add("u4")
        self.dedup.confirm("u4")  # evicts u1 (oldest)
        self.assertEqual(self.server.order_uuid_count_rpc(), 3)
        self.assertFalse(self.server.order_uuid_exists_rpc("u1"), "oldest evicted")
        self.assertTrue(self.server.order_uuid_exists_rpc("u4"))

    # ==================== Two-phase claims (provisional -> confirm/release/TTL) ====================

    def test_provisional_claim_rejects_duplicates_until_ttl(self):
        """A live provisional claim rejects duplicates; an expired one (claimant hard-killed
        mid-apply, release never ran) lets the miner's retry re-claim."""
        self.assertTrue(self.dedup.check_and_add("crash-uuid"))
        other = self._new_client()
        self.assertFalse(other.check_and_add("crash-uuid"), "live claim rejects the duplicate")
        # Simulate claim expiry (hard-killed claimant never confirmed or released).
        self.server._order_uuid_provisional["crash-uuid"] -= (self.server._order_uuid_claim_ttl_ms + 1)
        self.assertTrue(other.check_and_add("crash-uuid"),
                        "expired provisional claim is reclaimable — the order never committed")

    def test_confirmed_claim_never_expires_via_ttl(self):
        """confirm() promotes the claim to the permanent set: even with an expired TTL, a
        duplicate of a COMMITTED order is still rejected."""
        self.assertTrue(self.dedup.check_and_add("committed-uuid"))
        self.dedup.confirm("committed-uuid")
        self.server._order_uuid_claim_ttl_ms = 0
        other = self._new_client()
        self.assertFalse(other.check_and_add("committed-uuid"),
                         "confirmed uuid is permanent (FIFO-evicted only)")

    # ==================== The two scenarios this feature exists for ====================

    def test_multi_instance_overlap_single_winner(self):
        """Two vanta-orders instances race the same order uuid — exactly one claim wins."""
        instance_a = self.dedup
        instance_b = self._new_client()  # separate local cache, same server
        self.assertTrue(instance_a.check_and_add("dup-order"))
        self.assertFalse(instance_b.check_and_add("dup-order"),
                         "the second instance must see the duplicate via the server, not its empty local cache")

    def test_retry_after_transient_failure(self):
        """R4.1: claim -> apply fails -> release -> the placer's retry re-claims and succeeds."""
        uuid = "order-retry"
        self.assertTrue(self.dedup.check_and_add(uuid), "attempt 1 claims")
        # simulate apply raising a transient error -> release
        self.dedup.release(uuid)
        self.assertTrue(self.dedup.check_and_add(uuid), "retry re-claims after release")

    def test_retry_after_success_is_deduped(self):
        """If attempt 1 succeeded (claim kept), a retry (lost ack) is correctly rejected."""
        uuid = "order-committed"
        self.assertTrue(self.dedup.check_and_add(uuid))
        # attempt 1 applied successfully -> NO release
        self.assertFalse(self.dedup.check_and_add(uuid), "retry after success must be deduped")

    def test_clear_test_state_resets_dedup(self):
        self.dedup.check_and_add("x")
        self.server.clear_test_state_rpc()
        self.assertEqual(self.server.order_uuid_count_rpc(), 0)

    # ==================== Envelope claims: fail closed, and none from before a restart ====================

    def test_a_key_signed_before_the_server_started_is_refused(self):
        started_ms = self.server._order_uuid_claims_since_ms
        # None, not False: whether a key signed before the restart was used is unknown, unlike a duplicate
        self.assertIsNone(self.dedup.check_and_add("envelope:old", not_before_ms=started_ms - 1))
        self.assertIsNone(self.dedup.check_and_add("envelope:old", not_before_ms=started_ms - 1))
        self.assertIs(self.dedup.check_and_add("envelope:new", not_before_ms=started_ms), True)
        self.assertIs(self.dedup.check_and_add("envelope:new", not_before_ms=started_ms), False, "claimed once")
        # Without not_before_ms nothing changes for order uuids
        self.assertTrue(self.dedup.check_and_add("uuid-plain"))

    def test_fail_closed_raises_when_the_server_is_unreachable(self):
        broken = CommonDataClient(connection_mode=RPCConnectionMode.LOCAL, running_unit_tests=True)
        broken.check_and_add_order_uuid = lambda uuid, not_before_ms=None: (_ for _ in ()).throw(ConnectionError("down"))
        dedup = OrderUuidDedupClient(common_data_client=broken)
        with self.assertRaises(ConnectionError):
            dedup.check_and_add("envelope:x", fail_open=False)
        self.assertFalse(dedup.exists("envelope:x"), "nothing recorded when the claim failed")
        self.assertTrue(dedup.check_and_add("uuid-open"), "order uuids still fail open")


class TestUUIDTrackerEnvelopeClaims(unittest.TestCase):

    def test_a_key_signed_before_the_process_started_is_refused(self):
        from vali_objects.uuid_tracker import UUIDTracker
        tracker = UUIDTracker()
        self.assertIsNone(tracker.check_and_add("envelope:old", fail_open=False, not_before_ms=tracker.claims_since_ms - 1))
        self.assertFalse(tracker.exists("envelope:old"))
        self.assertTrue(tracker.check_and_add("envelope:new", fail_open=False, not_before_ms=tracker.claims_since_ms))
        self.assertIs(tracker.check_and_add("envelope:new", fail_open=False, not_before_ms=tracker.claims_since_ms), False)


if __name__ == '__main__':
    unittest.main()
