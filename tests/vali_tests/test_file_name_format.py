# developer: Taoshidev
# Copyright (c) 2026 Taoshi Inc
"""
File name format enforced on position and limit order files (ValiBkpUtils.check_path_component / join_file).
"""
import os
import unittest

from shared_objects.rpc.server_orchestrator import ServerOrchestrator, ServerMode
from tests.vali_tests.base_objects.test_base import TestBase
from time_util.time_util import TimeUtil
from vali_objects.enums.execution_type_enum import ExecutionType
from vali_objects.enums.order_source_enum import OrderSource
from vali_objects.enums.order_type_enum import OrderType
from vali_objects.enums.misc import OrderStatus
from vali_objects.utils.vali_bkp_utils import ValiBkpUtils
from vali_objects.utils.vali_utils import ValiUtils
from vali_objects.vali_config import TradePair
from vali_objects.vali_dataclasses.order import Order
from vali_objects.vali_dataclasses.position import Position


class TestPathComponent(unittest.TestCase):

    def test_accepts_single_components(self):
        for name in ("f47ac10b-58cc-4372-a567-0e02b2c3d479", "x-bracket-0", "5FHneW46xGXgs5mUiveU4sbTyGBzmstUspZC92UhjJM694ty",
                     "5FHneW46xGXgs5mUiveU4sbTyGBzmstUspZC92UhjJM694ty_3", "BTCUSDC", "..a", "a.."):
            self.assertEqual(ValiBkpUtils.check_path_component(name), name)
        self.assertEqual(ValiBkpUtils.join_file("/d/", "a"), "/d/a")

    def test_refuses_other_names(self):
        for name in ("", ".", "..", "a/b", "/a", "a\\b", "a\x00b", None, 5):
            with self.assertRaises(ValueError, msg=repr(name)):
                ValiBkpUtils.check_path_component(name)
            with self.assertRaises(ValueError, msg=repr(name)):
                ValiBkpUtils.join_file("/d/", name)

    def test_dir_builders_check_their_components(self):
        with self.assertRaises(ValueError):
            ValiBkpUtils.get_miner_all_positions_dir("a/b", running_unit_tests=True)
        with self.assertRaises(ValueError):
            ValiBkpUtils.get_partitioned_miner_positions_dir("hk", "a/b", OrderStatus.OPEN, running_unit_tests=True)
        with self.assertRaises(ValueError):
            ValiBkpUtils.get_limit_orders_dir("hk", "BTCUSDC", "..", running_unit_tests=True)
        with self.assertRaises(ValueError):
            ValiBkpUtils.get_miner_snapshot_path("..", running_unit_tests=True)


class TestStoredRecordsWithOtherNames(TestBase):
    """A stored order or position whose uuid is not a single component is kept in memory but never
    written or removed on disk."""

    orchestrator = None
    HOTKEY = "test_miner"
    TP = TradePair.BTCUSDC

    @classmethod
    def setUpClass(cls):
        cls.orchestrator = ServerOrchestrator.get_instance()
        cls.orchestrator.start_all_servers(mode=ServerMode.TESTING, secrets=ValiUtils.get_secrets(running_unit_tests=True))
        cls.metagraph_client = cls.orchestrator.get_client('metagraph')
        cls.position_client = cls.orchestrator.get_client('position_manager')
        cls.limit_order_client = cls.orchestrator.get_client('limit_order')

    def setUp(self):
        self.orchestrator.clear_all_test_data()
        self.metagraph_client.set_hotkeys([self.HOTKEY])
        self.sentinels = []

    def tearDown(self):
        for p in self.sentinels:
            if os.path.exists(p):
                os.remove(p)
        self.orchestrator.clear_all_test_data()

    def _sentinel(self, directory, name):
        os.makedirs(directory, exist_ok=True)
        path = os.path.normpath(os.path.join(directory, "..", name))
        with open(path, "w") as f:
            f.write("keep")
        self.sentinels.append(path)
        return path

    def _assert_kept(self, path):
        self.assertTrue(os.path.exists(path), path)
        with open(path) as f:
            self.assertEqual(f.read(), "keep")

    def test_limit_order(self):
        unfilled_dir = ValiBkpUtils.get_limit_orders_dir(self.HOTKEY, self.TP.trade_pair_id, "unfilled", running_unit_tests=True)
        sentinel = self._sentinel(unfilled_dir, "sentinel_limit")
        order = Order(
            trade_pair=self.TP, order_uuid="../sentinel_limit", processed_ms=TimeUtil.now_in_millis(), price=0.0,
            order_type=OrderType.LONG, leverage=0.1, execution_type=ExecutionType.LIMIT, limit_price=1000.0,
            src=OrderSource.LIMIT_UNFILLED,
        )
        try:
            self.limit_order_client.process_limit_order(self.HOTKEY, order)
        except Exception:
            pass
        self._assert_kept(sentinel)
        try:
            self.limit_order_client.cancel_limit_order(self.HOTKEY, self.TP.trade_pair_id, "../sentinel_limit", TimeUtil.now_in_millis())
        except Exception:
            pass
        self._assert_kept(sentinel)
        self.limit_order_client.delete_all_limit_orders_for_hotkey(self.HOTKEY)
        self._assert_kept(sentinel)

    def test_position(self):
        open_dir = ValiBkpUtils.get_partitioned_miner_positions_dir(self.HOTKEY, self.TP.trade_pair_id, OrderStatus.OPEN, running_unit_tests=True)
        sentinel = self._sentinel(open_dir, "sentinel_position")
        position = Position(
            miner_hotkey=self.HOTKEY, position_uuid="../sentinel_position", open_ms=TimeUtil.now_in_millis(),
            trade_pair=self.TP, position_type=OrderType.LONG, account_size=100_000,
        )
        self.position_client.save_miner_position(position)
        self._assert_kept(sentinel)
        self.position_client.delete_position(self.HOTKEY, "../sentinel_position")
        self._assert_kept(sentinel)


if __name__ == "__main__":
    unittest.main()
