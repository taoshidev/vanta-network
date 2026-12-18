from collections import deque
import threading

from time_util.time_util import TimeUtil

class UUIDTracker:
    def __init__(self, capacity=100000):
        self.capacity = capacity
        self.uuids = deque()
        self.uuid_set = set()
        self.lock = threading.Lock()
        # Claims live in this process only, so none from before it started survive (see check_and_add not_before_ms)
        self.claims_since_ms = TimeUtil.now_in_millis()

    def add_initial_uuids(self, hk_to_positions):
        try:
            n_orders_added = 0
            for hk, positions in hk_to_positions.items():
                for p in positions:
                    n_orders_added += len(p.orders)
                    for o in p.orders:
                        self.add(o.order_uuid)
            print(f"Loaded {n_orders_added} order uuids into uuid_tracker")
        except Exception as e:
            print(f"Error adding initial UUIDs: {e}. Continuing with empty UUID tracker.")

    def add(self, uuid):
        with self.lock:  # Ensure exclusive access within this block
            if uuid in self.uuid_set:
                return  # Avoid adding duplicates
            if len(self.uuids) >= self.capacity:
                old_uuid = self.uuids.popleft()  # Remove the oldest UUID
                self.uuid_set.remove(old_uuid)
            self.uuids.append(uuid)
            self.uuid_set.add(uuid)

    def remove(self, uuid):
        with self.lock:  # Ensure exclusive access within this block
            if uuid in self.uuid_set:
                self.uuids = deque(u for u in self.uuids if u != uuid)
                self.uuid_set.remove(uuid)

    def check_and_add(self, uuid, fail_open: bool = True, not_before_ms=None) -> bool:
        """
        Atomic claim: True if `uuid` was NOT already present (now claimed — apply the order), False
        if it was (duplicate — reject). Falsy uuid is not dedup-able -> True. Mirrors
        OrderUuidDedupClient.check_and_add so the order handler is identical across the monolith
        (this in-memory tracker) and the orders app (server-backed dedup client). fail_open is accepted
        for that mirror; an in-process claim cannot fail. not_before_ms earlier than this process's start
        is refused with None, as claims from before it were lost and whether the key was used is unknown.
        """
        if not uuid:
            return True
        if not_before_ms is not None and not_before_ms < self.claims_since_ms:
            return None
        with self.lock:
            if uuid in self.uuid_set:
                return False
            if len(self.uuids) >= self.capacity:
                old_uuid = self.uuids.popleft()
                self.uuid_set.remove(old_uuid)
            self.uuids.append(uuid)
            self.uuid_set.add(uuid)
            return True

    def release(self, uuid) -> None:
        """Undo a claim after an apply failure so a retry can re-claim. Mirrors
        OrderUuidDedupClient.release."""
        self.remove(uuid)

    def confirm(self, uuid) -> None:
        """No-op API mirror of OrderUuidDedupClient.confirm: in-process claims are already
        permanent (check_and_add records directly), and process death loses the whole tracker
        anyway (rebuilt from on-disk positions at boot)."""
        pass

    def exists(self, uuid):
        with self.lock:  # Ensure exclusive access within this block
            return uuid in self.uuid_set