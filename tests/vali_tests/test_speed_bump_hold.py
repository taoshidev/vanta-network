"""
The speed bump's hold: receive_signal holds each request of an account whose speed bump is on until
ValiConfig.SPEED_BUMP_MS after it arrived, then processes it as if it arrived then. The accounts come from a local
cache of the account server's list, and a limit order placed by a held request is checked on no older price.
"""
import asyncio
import contextlib
import signal as os_signal
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from neurons.validator_base import ValidatorBase
from bittensor_wallet import Keypair
from shared_objects.pem_envelope import build_payload
from time_util.time_util import TimeUtil
from vali_objects.enums.execution_type_enum import ExecutionType
from vali_objects.enums.miner_bucket_enum import MinerBucket
from vali_objects.enums.order_source_enum import OrderSource
from vali_objects.enums.order_type_enum import OrderType
from vali_objects.miner_account.miner_account_client import MinerAccountClient
from vali_objects.utils.limit_order.limit_order_manager import LimitOrderManager
from vali_objects.vali_config import RPCConnectionMode, TradePair, ValiConfig
from vali_objects.vali_dataclasses.order import Order

HELD = "held_miner"
ENTITY = "entity_hotkey"


class TestTheHold(unittest.TestCase):
    HOLD_MS = 300  # SPEED_BUMP_MS, shortened for the test

    def setUp(self):
        hold = patch.object(ValiConfig, "SPEED_BUMP_MS", self.HOLD_MS)
        hold.start()
        self.addCleanup(hold.stop)
        self.validator = ValidatorBase.__new__(ValidatorBase)
        # One worker: a request waiting in the pool would hold up every other
        self.validator._thread_pool = ThreadPoolExecutor(max_workers=1)
        self.addCleanup(self.validator._thread_pool.shutdown)
        self.speed_bumped = {HELD, f"{ENTITY}_3"}
        self.validator._miner_account_client = MagicMock()
        self.validator._miner_account_client.has_speed_bump_local_cache.side_effect = (
            lambda hotkey: hotkey in self.speed_bumped)
        self.processed = []
        self.validator._receive_signal_sync = self.process

    def process(self, synapse, received_ms, speed_bumped):
        self.processed.append(SimpleNamespace(name=synapse.name, received_ms=received_ms, speed_bumped=speed_bumped,
                                              at_ms=TimeUtil.now_in_millis()))
        return synapse

    @staticmethod
    def request(hotkey, subaccount_id=None, name=None):
        return SimpleNamespace(dendrite=SimpleNamespace(hotkey=hotkey), subaccount_id=subaccount_id,
                               name=name or hotkey)

    def send(self, *requests, gap_ms=0):
        """Send the requests gap_ms apart, all at once when 0, and wait for every answer."""
        async def send_all():
            tasks = []
            for request in requests:
                tasks.append(asyncio.create_task(self.validator.receive_signal(request)))
                await asyncio.sleep(gap_ms / 1000)
            return await asyncio.gather(*tasks)
        return asyncio.run(send_all())

    def test_a_request_without_a_speed_bump_goes_straight_on(self):
        before_ms = TimeUtil.now_in_millis()
        self.send(self.request("miner"))
        [done] = self.processed
        self.assertFalse(done.speed_bumped)
        self.assertGreaterEqual(done.received_ms, before_ms)
        self.assertLess(done.at_ms - done.received_ms, self.HOLD_MS / 2)

    def test_a_held_request_is_processed_after_the_hold_as_arriving_then(self):
        before_ms = TimeUtil.now_in_millis()
        self.send(self.request(HELD))
        [done] = self.processed
        self.assertTrue(done.speed_bumped)
        # received_ms is when it arrived, not when it was processed
        self.assertLess(done.received_ms - before_ms, self.HOLD_MS / 2)
        self.assertGreaterEqual(done.at_ms - done.received_ms, self.HOLD_MS)

    def test_a_subaccount_has_its_own_speed_bump(self):
        self.send(self.request(ENTITY, 3, "subaccount 3"), self.request(ENTITY, 4, "subaccount 4"),
                  self.request(ENTITY, None, "entity"))
        self.assertEqual({done.name: done.speed_bumped for done in self.processed},
                         {"subaccount 3": True, "subaccount 4": False, "entity": False})

    def test_a_relayed_order_is_held_on_its_traders_speed_bump(self):
        trader, relay = Keypair.create_from_uri("//Alice").ss58_address, Keypair.create_from_uri("//Bob").ss58_address
        payload = build_payload(trader, relay, {"execution_type": "MARKET"}, 116)
        relayed = SimpleNamespace(dendrite=SimpleNamespace(hotkey=relay), subaccount_id=None, origin_payload=payload,
                                  name="relayed")
        self.send(relayed)
        self.assertFalse(self.processed[-1].speed_bumped)
        self.speed_bumped.add(trader)
        self.send(relayed)
        self.assertTrue(self.processed[-1].speed_bumped)
        # The relay's own speed bump does not hold its traders' orders
        self.speed_bumped = {relay}
        self.send(relayed)
        self.assertFalse(self.processed[-1].speed_bumped)

    def test_a_held_request_takes_no_worker_while_it_waits(self):
        self.send(self.request(HELD), self.request("miner"))
        self.assertEqual([done.name for done in self.processed], ["miner", HELD])
        miner = self.processed[0]
        self.assertLess(miner.at_ms - miner.received_ms, self.HOLD_MS / 2)

    def test_an_account_s_requests_leave_the_hold_in_the_order_they_came(self):
        self.send(*(self.request(HELD, name=f"request {i}") for i in range(3)), gap_ms=20)
        self.assertEqual([done.name for done in self.processed], ["request 0", "request 1", "request 2"])
        for done in self.processed:
            self.assertGreaterEqual(done.at_ms - done.received_ms, self.HOLD_MS)

    def test_a_failed_speed_bump_read_holds_nothing(self):
        self.validator._miner_account_client.has_speed_bump_local_cache.side_effect = RuntimeError("down")
        self.send(self.request(HELD))
        [done] = self.processed
        self.assertFalse(done.speed_bumped)


class TestTheCache(unittest.TestCase):
    """The validator reads the speed bumps from a local cache of the account server's list, without an RPC."""

    def test_the_cache_holds_the_accounts_whose_speed_bump_is_on(self):
        client = MinerAccountClient(connection_mode=RPCConnectionMode.LOCAL)
        client.set_direct_server(MagicMock(get_speed_bumped_hotkeys=MagicMock(return_value=[HELD, f"{ENTITY}_3"])))
        # Empty until it is filled: nothing is held
        self.assertFalse(client.has_speed_bump_local_cache(HELD))

        client.refresh_local_cache()
        self.assertTrue(client.has_speed_bump_local_cache(HELD))
        self.assertTrue(client.has_speed_bump_local_cache(f"{ENTITY}_3"))
        self.assertFalse(client.has_speed_bump_local_cache(ENTITY))
        self.assertFalse(client.has_speed_bump_local_cache("miner"))


class TestHeldLimitOrders(unittest.TestCase):
    """A limit order placed by a held request fills on arrival only on a price no older than the hold."""

    CLIENT_PATHS = [
        "vali_objects.utils.market_order.market_order_client.MarketOrderClient",
        "vali_objects.price_fetcher.live_price_client.LivePriceFetcherClient",
        "vali_objects.position_management.position_manager_client.PositionManagerClient",
        "vali_objects.miner_account.miner_account_client.MinerAccountClient",
    ]

    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        for path in self.CLIENT_PATHS:
            stack.enter_context(patch(path))
        stack.enter_context(patch.object(LimitOrderManager, "_read_limit_orders_from_disk"))
        stack.enter_context(patch.object(LimitOrderManager, "_write_to_disk"))
        self.manager = LimitOrderManager(running_unit_tests=True, serve=False)
        self.manager._miner_account_client.get_account.return_value = MagicMock(miner_bucket=MinerBucket.MAINCOMP)
        self.manager._position_client.get_open_position_for_trade_pair.return_value = None
        self.prices = self.manager._live_price_client.get_sorted_price_sources_for_trade_pair
        # No price young enough, and none from REST
        self.prices.return_value = None

    @staticmethod
    def limit_order(order_uuid):
        return Order(trade_pair=TradePair.BTCUSDC, order_uuid=order_uuid, processed_ms=TimeUtil.now_in_millis(),
                     price=0.0, order_type=OrderType.LONG, leverage=0.1, execution_type=ExecutionType.LIMIT,
                     limit_price=50_000.0, src=OrderSource.LIMIT_UNFILLED)

    def test_the_check_on_arrival_takes_the_age_it_is_given(self):
        for i, max_price_age_ms in enumerate((ValiConfig.SPEED_BUMP_MS, None)):
            self.manager.process_limit_order(HELD, self.limit_order(f"order_{i}"), max_price_age_ms=max_price_age_ms)
            self.assertEqual(self.prices.call_args.kwargs["max_price_age_ms"], max_price_age_ms)

    def test_with_no_price_young_enough_the_order_rests(self):
        self.manager.process_limit_order(HELD, self.limit_order("order_1"), max_price_age_ms=ValiConfig.SPEED_BUMP_MS)
        self.manager._market_order_client.execute_order.assert_not_called()
        self.assertEqual([o.order_uuid for o in self.manager._limit_orders[TradePair.BTCUSDC][HELD]], ["order_1"])


class TestTheHandler(unittest.TestCase):
    """Validator._receive_signal_sync hands the order processor when the request arrived and whether it was held."""

    @classmethod
    def setUpClass(cls):
        # neurons.validator sets the process's signal handlers as it is imported: the test runner keeps its own
        handlers = {s: os_signal.getsignal(s) for s in (os_signal.SIGINT, os_signal.SIGTERM, os_signal.SIGALRM)}
        try:
            from neurons.validator import Validator
        finally:
            for s, handler in handlers.items():
                os_signal.signal(s, handler)
        cls.validator = Validator.__new__(Validator)

    def setUp(self):
        validator = self.validator
        validator.wallet = SimpleNamespace(hotkey=SimpleNamespace(ss58_address="validator_hotkey"))
        validator.is_mothership = False
        validator.should_reject_synapse = MagicMock(return_value=False)
        validator.order_sender_rate_limiter = MagicMock()
        validator.order_sender_rate_limiter.is_allowed.return_value = (True, 0)
        validator.order_sync = MagicMock()
        validator.order_sync.is_sync_waiting.return_value = False
        validator.order_sync.begin_order.return_value.__enter__.return_value = SimpleNamespace(rejected=False)
        validator.uuid_tracker = MagicMock()
        validator.uuid_tracker.exists.return_value = False
        validator.uuid_tracker.check_and_add.return_value = True
        validator.order_processor = MagicMock()
        validator.order_processor.validate.return_value = (True, "", None)
        self.process = validator.order_processor.process_vanta_signal
        self.process.return_value.get_response_json.return_value = "{}"

    def test_the_arrival_and_the_hold_reach_the_order_processor(self):
        for speed_bumped in (True, False):
            synapse = SimpleNamespace(dendrite=SimpleNamespace(hotkey=HELD), subaccount_id=None, origin_payload=None, origin_signature=None, repo_version="test",
                                      miner_order_uuid=f"order_{speed_bumped}",
                                      signal={"trade_pair": "BTCUSDC", "order_type": "LONG", "leverage": 0.1,
                                              "execution_type": "MARKET"})
            self.validator._receive_signal_sync(synapse, received_ms=1_000, speed_bumped=speed_bumped)
            self.assertTrue(synapse.successfully_processed, synapse.error_message)
            kwargs = self.process.call_args.kwargs
            self.assertEqual((kwargs["received_ms"], kwargs["speed_bumped"]), (1_000, speed_bumped))

    def test_the_mothership_notes_the_ip_of_a_request_the_rate_limit_lets_through(self):
        self.validator.is_mothership = True
        with patch.object(self.validator, "_note_request_ip") as note:
            for rejected in (True, False):
                note.reset_mock()
                self.validator.should_reject_synapse.return_value = rejected
                synapse = SimpleNamespace(dendrite=SimpleNamespace(hotkey=HELD), subaccount_id=None, origin_payload=None, origin_signature=None,
                                          repo_version="test", miner_order_uuid=f"order_ip_{rejected}",
                                          error_message="",
                                          signal={"trade_pair": "BTCUSDC", "order_type": "LONG", "leverage": 0.1,
                                                  "execution_type": "MARKET"})
                self.validator._receive_signal_sync(synapse, received_ms=1_000)
                self.assertEqual(note.call_count, 0 if rejected else 1)


if __name__ == '__main__':
    unittest.main()
