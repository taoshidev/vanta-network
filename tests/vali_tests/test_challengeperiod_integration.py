# developer: trdougherty, jbonilla
# Copyright (c) 2024 Taoshi Inc
"""
Integration tests for ChallengePeriodManager.

Organised into two tiers:

  Tier 1 — RPC round-trips (Sections 1-2)
    Uses the real spawned server via ChallengePeriodClient.
    Verifies that the RPC layer correctly serialises/deserialises all client calls
    and that checkpoint persistence round-trips survive the process boundary.

  Tier 2 — Manager logic (Sections 3-6)
    Creates a ChallengePeriodManager in-process with mocked sub-clients
    (the same pattern as the unit tests but with more elaborate scenarios).
    Focuses on multi-step state flows that would be tedious to exercise with
    only the exported RPC surface.

The two tiers are complementary:
  - Unit tests check individual static methods.
  - Tier-2 integration tests check multi-method flows (sync → refresh → eliminate).
  - Tier-1 integration tests check the RPC boundary and cross-process state.
"""
import contextlib
from unittest.mock import patch

from shared_objects.rpc.server_orchestrator import ServerOrchestrator, ServerMode
from tests.vali_tests.base_objects.test_base import TestBase
from time_util.time_util import TimeUtil, MS_IN_24_HOURS
from vali_objects.enums.elimination_reason_enum import EliminationReason
from vali_objects.enums.miner_asset_class_enum import MinerAssetClass
from vali_objects.enums.miner_bucket_enum import BucketEntry, MinerBucket
from vali_objects.enums.order_type_enum import OrderType
from vali_objects.challenge_period.challengeperiod_manager import (
    ChallengePeriodManager,
    DrawdownStats,
    MinerBucketState,
    ProStats,
)
from vali_objects.miner_account.miner_account_manager import CollateralRecord, MinerAccount
from vali_objects.utils.vali_utils import ValiUtils
from vali_objects.vali_config import TradePair, TradePairCategory, ValiConfig
from vali_objects.vali_dataclasses.ledger.perf.perf_ledger import PerfLedger, PerfCheckpoint
from vali_objects.vali_dataclasses.position import Position

# ── Constants ─────────────────────────────────────────────────────────────────

DAILY_MS = ValiConfig.DAILY_MS
THRESHOLD = ValiConfig.SUBACCOUNT_CHALLENGE_RETURNS_THRESHOLD_DEFAULT
INTRADAY_DD_PCT = ValiConfig.CHALLENGE_INTRADAY_DRAWDOWN_THRESHOLD * 100
EOD_DD_PCT = ValiConfig.CHALLENGE_EOD_DRAWDOWN_THRESHOLD * 100

# Canonical DrawdownStats initialization: set the underlying fields (current_equity,
# current_balance, eod_hwm, last_eod_equity); every *_drawdown_pct is a computed
# @property, never a constructor argument.

_CLIENT_PATHS = [
    "vali_objects.challenge_period.challengeperiod_manager.PerfLedgerClient",
    "vali_objects.challenge_period.challengeperiod_manager.PositionManagerClient",
    "vali_objects.challenge_period.challengeperiod_manager.EliminationClient",
    "vali_objects.challenge_period.challengeperiod_manager.PlagiarismClient",
    "vali_objects.challenge_period.challengeperiod_manager.MinerAccountClient",
    "vali_objects.challenge_period.challengeperiod_manager.CommonDataClient",
    "vali_objects.challenge_period.challengeperiod_manager.AssetSelectionClient",
    "vali_objects.challenge_period.challengeperiod_manager.DebtLedgerClient",
]


def _make_state(hotkey: str, bucket: MinerBucket, start_ms: int) -> MinerBucketState:
    return MinerBucketState(hotkey, [BucketEntry(bucket, start_ms)])


def _make_account(hotkey: str, account_size: float, balance: float, now_ms: int) -> MinerAccount:
    """Build a MinerAccount whose account_size and balance properties resolve to the given values."""
    theta = account_size / ValiConfig.COST_PER_THETA
    record = CollateralRecord(account_size=account_size, account_size_theta=theta,
                               update_time_ms=now_ms, is_first_record=True)
    account = MinerAccount(miner_hotkey=hotkey, collateral_records=[record])
    account.total_realized_pnl = balance - account.get_account_size()
    return account


def _make_position(hotkey: str, open_ms: int) -> Position:
    """A minimal open position, just to make positions[hotkey] non-empty."""
    return Position(
        miner_hotkey=hotkey,
        position_uuid=f"pos_{hotkey}",
        open_ms=open_ms,
        trade_pair=TradePair.BTCUSD,
        position_type=OrderType.LONG,
    )


def _local_manager() -> ChallengePeriodManager:
    """Create an in-process manager with all RPC sub-clients mocked."""
    stack = contextlib.ExitStack()
    for path in _CLIENT_PATHS:
        stack.enter_context(patch(path))
    mgr = ChallengePeriodManager(is_backtesting=True)
    return mgr, stack


def _wire_refresh_clients(mgr, hk: str, now: int, elapsed_ms: int = 0):
    """Minimal stub wiring so refresh() doesn't crash on missing client calls."""
    mgr._position_client.get_first_order_times.return_value = {hk: now - elapsed_ms}
    mgr._position_client.filtered_positions_for_scoring.return_value = ({hk: []}, {hk: now - elapsed_ms})
    mgr._position_client.get_all_hotkeys.return_value = [hk]
    mgr._elimination_client.get_eliminated_hotkeys.return_value = []
    mgr._plagiarism_client.get_plagiarism_miners.return_value = []
    mgr._miner_account_client.get_accounts.return_value = {}
    mgr._perf_ledger_client.filtered_ledger_for_scoring.return_value = {}
    mgr._asset_selection_client.get_asset_selections.return_value = {
        hk: TradePairCategory.CRYPTO
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Tier 1 — RPC round-trips
# ═══════════════════════════════════════════════════════════════════════════════

class TestChallengePeriodRPC(TestBase):
    """
    RPC round-trip tests — all assertions go through the client → server boundary.

    These tests start the full server infrastructure once (shared with other test
    classes via the ServerOrchestrator singleton) and use clear_all_test_data()
    for per-test isolation.
    """

    orchestrator = None
    challenge_period_client = None

    @classmethod
    def setUpClass(cls):
        cls.orchestrator = ServerOrchestrator.get_instance()
        secrets = ValiUtils.get_secrets(running_unit_tests=True)
        cls.orchestrator.start_all_servers(mode=ServerMode.TESTING, secrets=secrets)
        cls.challenge_period_client = cls.orchestrator.get_client('challenge_period')

    @classmethod
    def tearDownClass(cls):
        pass

    def setUp(self):
        self.orchestrator.clear_all_test_data()

    def tearDown(self):
        self.orchestrator.clear_all_test_data()

    # ── Section 1: Bucket CRUD ────────────────────────────────────────────────

    def test_rpc_set_and_get_miner_bucket(self):
        """set_miner_bucket → get_miner_bucket serialises correctly over RPC."""
        now = TimeUtil.now_in_millis()
        self.challenge_period_client.set_miner_bucket("hk1", MinerBucket.CHALLENGE, now)

        self.assertTrue(self.challenge_period_client.has_miner("hk1"))
        self.assertEqual(self.challenge_period_client.get_miner_bucket("hk1"), MinerBucket.CHALLENGE)
        self.assertEqual(self.challenge_period_client.get_miner_start_time("hk1"), now)

    def test_rpc_has_miner_absent(self):
        self.assertFalse(self.challenge_period_client.has_miner("nonexistent"))

    def test_rpc_get_hotkeys_by_bucket_filters_correctly(self):
        now = TimeUtil.now_in_millis()
        self.challenge_period_client.set_miner_bucket("hk_challenge", MinerBucket.CHALLENGE, now)
        self.challenge_period_client.set_miner_bucket("hk_maincomp", MinerBucket.MAINCOMP, now)
        self.challenge_period_client.set_miner_bucket("hk_probation", MinerBucket.PROBATION, now)

        challenge_hks = self.challenge_period_client.get_hotkeys_by_bucket(MinerBucket.CHALLENGE)
        self.assertIn("hk_challenge", challenge_hks)
        self.assertNotIn("hk_maincomp", challenge_hks)

        maincomp_hks = self.challenge_period_client.get_hotkeys_by_bucket(MinerBucket.MAINCOMP)
        self.assertIn("hk_maincomp", maincomp_hks)
        self.assertNotIn("hk_challenge", maincomp_hks)

    def test_rpc_get_testing_miners(self):
        now = TimeUtil.now_in_millis()
        self.challenge_period_client.set_miner_bucket("hk_c", MinerBucket.CHALLENGE, now)
        self.challenge_period_client.set_miner_bucket("hk_m", MinerBucket.MAINCOMP, now)

        testing = self.challenge_period_client.get_testing_miners()
        self.assertIn("hk_c", testing)
        self.assertNotIn("hk_m", testing)

    def test_rpc_get_success_miners(self):
        now = TimeUtil.now_in_millis()
        self.challenge_period_client.set_miner_bucket("hk_m", MinerBucket.MAINCOMP, now)
        self.challenge_period_client.set_miner_bucket("hk_c", MinerBucket.CHALLENGE, now)

        success = self.challenge_period_client.get_success_miners()
        self.assertIn("hk_m", success)
        self.assertNotIn("hk_c", success)

    def test_rpc_remove_miners(self):
        now = TimeUtil.now_in_millis()
        self.challenge_period_client.set_miner_bucket("hk1", MinerBucket.CHALLENGE, now)
        self.challenge_period_client.set_miner_bucket("hk2", MinerBucket.MAINCOMP, now)

        result = self.challenge_period_client.remove_miners(["hk1", "hk2"])
        self.assertTrue(result)
        self.assertFalse(self.challenge_period_client.has_miner("hk1"))
        self.assertFalse(self.challenge_period_client.has_miner("hk2"))

    def test_rpc_get_all_miner_hotkeys(self):
        now = TimeUtil.now_in_millis()
        for hk in ["a", "b", "c"]:
            self.challenge_period_client.set_miner_bucket(hk, MinerBucket.CHALLENGE, now)

        all_hks = self.challenge_period_client.get_all_miner_hotkeys()
        for hk in ["a", "b", "c"]:
            self.assertIn(hk, all_hks)

    def test_rpc_get_dashboard_returns_bucket_entry(self):
        now = TimeUtil.now_in_millis()
        self.challenge_period_client.set_miner_bucket("hk_dash", MinerBucket.CHALLENGE, now)

        dashboard = self.challenge_period_client.get_dashboard("hk_dash")
        self.assertIsNotNone(dashboard)
        self.assertEqual(dashboard["bucket"], MinerBucket.CHALLENGE.value)

    def test_rpc_get_dashboard_missing_returns_none(self):
        self.assertIsNone(self.challenge_period_client.get_dashboard("no_such_miner"))

    # ── Section 2: Checkpoint persistence ────────────────────────────────────

    def test_sync_challenge_period_data_round_trip(self):
        """sync_challenge_period_data → get_miner_bucket preserves bucket and start time."""
        now = TimeUtil.now_in_millis()
        states = {
            "hk_a": MinerBucketState("hk_a", [BucketEntry(MinerBucket.CHALLENGE, now)]).to_checkpoint_dict(),
            "hk_b": MinerBucketState("hk_b", [BucketEntry(MinerBucket.MAINCOMP, now - DAILY_MS)]).to_checkpoint_dict(),
        }
        self.challenge_period_client.sync_challenge_period_data(states)

        self.assertEqual(self.challenge_period_client.get_miner_bucket("hk_a"), MinerBucket.CHALLENGE)
        self.assertEqual(self.challenge_period_client.get_miner_bucket("hk_b"), MinerBucket.MAINCOMP)
        self.assertEqual(self.challenge_period_client.get_miner_start_time("hk_a"), now)

    def test_to_checkpoint_dict_captures_all_miners(self):
        """to_checkpoint_dict serialises every tracked miner and can be parsed back."""
        now = TimeUtil.now_in_millis()
        for hk, bucket in [("c1", MinerBucket.CHALLENGE), ("m1", MinerBucket.MAINCOMP), ("p1", MinerBucket.PROBATION)]:
            self.challenge_period_client.set_miner_bucket(hk, bucket, now)

        checkpoint = self.challenge_period_client.to_checkpoint_dict()
        parsed = ChallengePeriodManager.parse_checkpoint_dict(checkpoint)

        self.assertEqual(parsed["c1"].current_bucket, MinerBucket.CHALLENGE)
        self.assertEqual(parsed["m1"].current_bucket, MinerBucket.MAINCOMP)
        self.assertEqual(parsed["p1"].current_bucket, MinerBucket.PROBATION)

    def test_checkpoint_preserves_multi_entry_bucket_history(self):
        """Multi-entry bucket history survives the RPC boundary and parse round-trip."""
        now = TimeUtil.now_in_millis()
        state = MinerBucketState("hk_hist", [
            BucketEntry(MinerBucket.CHALLENGE, now - DAILY_MS * 70),
            BucketEntry(MinerBucket.MAINCOMP, now - DAILY_MS * 5),
        ])
        self.challenge_period_client.sync_challenge_period_data({"hk_hist": state.to_checkpoint_dict()})

        checkpoint = self.challenge_period_client.to_checkpoint_dict()
        parsed = ChallengePeriodManager.parse_checkpoint_dict(checkpoint)

        self.assertEqual(len(parsed["hk_hist"].entries), 2)
        self.assertEqual(parsed["hk_hist"].entries[0].bucket, MinerBucket.CHALLENGE)
        self.assertEqual(parsed["hk_hist"].entries[1].bucket, MinerBucket.MAINCOMP)

    def test_clear_test_state_removes_all_miners(self):
        """clear_test_state wipes all miner state so tests don't leak into each other."""
        now = TimeUtil.now_in_millis()
        for hk in ["hk1", "hk2", "hk3"]:
            self.challenge_period_client.set_miner_bucket(hk, MinerBucket.CHALLENGE, now)

        self.challenge_period_client.clear_test_state()

        for hk in ["hk1", "hk2", "hk3"]:
            self.assertFalse(self.challenge_period_client.has_miner(hk))

    def test_orchestrator_clear_all_test_data_resets_challenge_period(self):
        """orchestrator.clear_all_test_data() resets the challenge period server."""
        now = TimeUtil.now_in_millis()
        self.challenge_period_client.set_miner_bucket("hk_orphan", MinerBucket.MAINCOMP, now)
        self.assertTrue(self.challenge_period_client.has_miner("hk_orphan"))

        self.orchestrator.clear_all_test_data()
        self.assertFalse(self.challenge_period_client.has_miner("hk_orphan"))


# ═══════════════════════════════════════════════════════════════════════════════
# Tier 2 — Manager logic (in-process, mocked sub-clients)
# ═══════════════════════════════════════════════════════════════════════════════

class TestChallengePeriodManagerLogic(TestBase):
    """
    In-process integration tests for ChallengePeriodManager multi-step flows.

    A fresh manager with mocked RPC sub-clients is created per test.
    This tier covers scenarios that require calling multiple manager methods
    in sequence (e.g., sync → refresh → check state) and that cannot be
    driven through the exported RPC surface alone.
    """

    # No server infrastructure needed for these tests
    @classmethod
    def setUpClass(cls):
        pass

    @classmethod
    def tearDownClass(cls):
        pass

    def _make_manager(self):
        stack = contextlib.ExitStack()
        for path in _CLIENT_PATHS:
            stack.enter_context(patch(path))
        mgr = ChallengePeriodManager(is_backtesting=True)
        return mgr, stack

    # ── Section 3: Sync method flows ─────────────────────────────────────────

    def test_sync_plagiarism_miners_adds_and_removes_bucket(self):
        """PLAGIARISM bucket is pushed on match and popped when cleared."""
        now = TimeUtil.now_in_millis()
        mgr, stack = self._make_manager()
        with stack:
            mgr.set_miner_bucket("hk_plag", MinerBucket.CHALLENGE, now)

            mgr.sync_plagiarism_miners(["hk_plag"], now)
            self.assertEqual(mgr.get_miner_bucket("hk_plag"), MinerBucket.PLAGIARISM)

            # Cleared from plagiarism list → pops PLAGIARISM, back to CHALLENGE
            mgr.sync_plagiarism_miners([], now)
            self.assertEqual(mgr.get_miner_bucket("hk_plag"), MinerBucket.CHALLENGE)

    def test_sync_plagiarism_miners_only_affects_known_miners(self):
        """Unknown hotkeys in the plagiarism list are silently ignored."""
        now = TimeUtil.now_in_millis()
        mgr, stack = self._make_manager()
        with stack:
            changed = mgr.sync_plagiarism_miners(["unknown_hk"], now)
            self.assertFalse(changed)

    def test_sync_elimination_miners_removes_targeted_hotkey(self):
        """Eliminated miners are moved to the ELIMINATED bucket (retained in state); unaffected miners remain."""
        now = TimeUtil.now_in_millis()
        mgr, stack = self._make_manager()
        with stack:
            mgr.set_miner_bucket("hk_elim", MinerBucket.CHALLENGE, now)
            mgr.set_miner_bucket("hk_safe", MinerBucket.MAINCOMP, now)

            changed = mgr.sync_elimination_miners(["hk_elim"], now)
            self.assertTrue(changed)
            self.assertTrue(mgr.has_miner("hk_elim"))
            self.assertEqual(mgr.get_miner_bucket("hk_elim"), MinerBucket.ELIMINATED)
            self.assertTrue(mgr.has_miner("hk_safe"))

    def test_sync_elimination_miners_empty_list_is_noop(self):
        now = TimeUtil.now_in_millis()
        mgr, stack = self._make_manager()
        with stack:
            mgr.set_miner_bucket("hk1", MinerBucket.CHALLENGE, now)
            changed = mgr.sync_elimination_miners([], now)
            self.assertFalse(changed)
            self.assertTrue(mgr.has_miner("hk1"))

    def test_prune_hotkeys_no_positions_removes_challenge_only(self):
        """Miners absent from position data are pruned unless in ENTITY/SUBACCOUNT_FUNDED."""
        now = TimeUtil.now_in_millis()
        mgr, stack = self._make_manager()
        with stack:
            mgr.set_miner_bucket("hk_gone", MinerBucket.CHALLENGE, now)
            mgr.set_miner_bucket("hk_entity", MinerBucket.ENTITY, now)
            mgr.set_miner_bucket("hk_funded", MinerBucket.SUBACCOUNT_FUNDED, now)
            mgr._position_client.get_all_hotkeys.return_value = []

            changed = mgr._prune_hotkeys_no_positions()
            self.assertTrue(changed)
            self.assertFalse(mgr.has_miner("hk_gone"))
            self.assertTrue(mgr.has_miner("hk_entity"))
            self.assertTrue(mgr.has_miner("hk_funded"))

    # ── Section 4: Refresh flows ──────────────────────────────────────────────

    def _refresh(self, mgr, now):
        """Run refresh with the caches and disk patched out; returns the account-sync mock."""
        with (
            patch.object(mgr, '_refresh_drawdown_cache'),
            patch.object(mgr, '_refresh_rank_cache'),
            patch.object(mgr, '_save_to_disk'),
            patch.object(mgr, '_sync_buckets_to_accounts') as mock_sync,
        ):
            mgr.refresh(current_time_ms=now)
        return mock_sync

    def test_refresh_promotes_challenge_miner_on_returns_alone(self):
        """A CHALLENGE miner above the returns target is promoted once it holds: no minimum time, no rank."""
        now = TimeUtil.now_in_millis()
        hk = "hk_promote"
        mgr, stack = self._make_manager()
        with stack:
            mgr.set_miner_bucket(hk, MinerBucket.CHALLENGE, now - DAILY_MS)  # only 1 day old
            mgr.miner_states[hk].drawdown = DrawdownStats(
                current_equity=1.0 + THRESHOLD + 0.05,
                current_balance=1.0 + THRESHOLD + 0.05,
            )
            mgr.miner_states[hk].rank = 500
            _wire_refresh_clients(mgr, hk, now, elapsed_ms=DAILY_MS)
            self._refresh(mgr, now)
            self.assertEqual(mgr.get_miner_bucket(hk), MinerBucket.CHALLENGE)
            self._refresh(mgr, now + ChallengePeriodManager.PROMOTION_HOLD_MS)

        self.assertEqual(mgr.get_miner_bucket(hk), MinerBucket.MAINCOMP)

    def test_refresh_keeps_challenge_miner_below_returns_target(self):
        """A CHALLENGE miner below the returns target stays, however long it has been there."""
        now = TimeUtil.now_in_millis()
        hk = "hk_waiting"
        mgr, stack = self._make_manager()
        with stack:
            mgr.set_miner_bucket(hk, MinerBucket.CHALLENGE, now - DAILY_MS * 500)
            mgr.miner_states[hk].drawdown = DrawdownStats(
                current_equity=1.0 + THRESHOLD - 0.01,
                current_balance=1.0 + THRESHOLD - 0.01,
            )
            mgr.miner_states[hk].rank = 1
            _wire_refresh_clients(mgr, hk, now, elapsed_ms=DAILY_MS * 500)
            self._refresh(mgr, now)

        self.assertEqual(mgr.get_miner_bucket(hk), MinerBucket.CHALLENGE)
        self.assertFalse(mgr.miner_states[hk].is_eliminated)

    def test_refresh_keeps_maincomp_miner_whatever_the_rank(self):
        """There is no demotion: a MAINCOMP miner ranked last stays in MAINCOMP."""
        now = TimeUtil.now_in_millis()
        hk = "hk_last"
        mgr, stack = self._make_manager()
        with stack:
            mgr.set_miner_bucket(hk, MinerBucket.MAINCOMP, now - DAILY_MS * 30)
            mgr.miner_states[hk].drawdown = DrawdownStats(current_equity=1.5, current_balance=1.5)
            mgr.miner_states[hk].rank = 500
            _wire_refresh_clients(mgr, hk, now)
            self._refresh(mgr, now)

        self.assertEqual(mgr.get_miner_bucket(hk), MinerBucket.MAINCOMP)
        self.assertEqual(len(mgr.miner_states[hk].entries), 1)

    def test_refresh_moves_probation_miner_to_maincomp(self):
        """A miner still in PROBATION rejoins MAINCOMP on the next refresh, whatever its returns or rank."""
        now = TimeUtil.now_in_millis()
        hk = "hk_probation"
        mgr, stack = self._make_manager()
        with stack:
            mgr.set_miner_bucket(hk, MinerBucket.MAINCOMP, now - DAILY_MS * 30)
            mgr.set_miner_bucket(hk, MinerBucket.PROBATION, now - DAILY_MS * 5)
            mgr.miner_states[hk].drawdown = DrawdownStats(current_equity=0.98, current_balance=0.98)
            mgr.miner_states[hk].rank = 500
            _wire_refresh_clients(mgr, hk, now)
            mock_sync = self._refresh(mgr, now)

            self.assertEqual(mgr.get_miner_bucket(hk), MinerBucket.MAINCOMP)
            self.assertEqual(len(mgr.miner_states[hk].entries), 3)  # MAINCOMP → PROBATION → MAINCOMP
            mock_sync.assert_called_once_with(hotkeys=[hk])
            # The account carries over: nothing is closed or reset
            mgr._position_client.close_all_positions.assert_not_called()
            mgr._miner_account_client.reset_account.assert_not_called()

    def test_refresh_eliminates_intraday_drawdown(self):
        """Miner whose intraday drawdown exceeds the threshold is eliminated during refresh."""
        now = ChallengePeriodManager.DRAWDOWN_ACTIVATION_MS + DAILY_MS  # after activation so the legacy intraday rule fires for a regular miner
        hk = "hk_intraday"
        mgr, stack = self._make_manager()
        with stack:
            mgr.set_miner_bucket(hk, MinerBucket.CHALLENGE, now - DAILY_MS * 3)
            mgr.miner_states[hk].drawdown = DrawdownStats(
                current_equity=1.0 - (INTRADAY_DD_PCT + 1.0) / 100,
                current_balance=1.0,
                daily_open_equity=1.0,
            )
            _wire_refresh_clients(mgr, hk, now, elapsed_ms=DAILY_MS * 3)
            mgr.DRAWDOWN_ACTIVATION_MS = 0

            with (
                patch.object(mgr, '_refresh_drawdown_cache'),
                patch.object(mgr, '_refresh_rank_cache'),
                patch.object(mgr, '_save_to_disk'),
                patch.object(mgr, '_sync_buckets_to_accounts'),
            ):
                mgr.refresh(current_time_ms=now)

        self.assertTrue(mgr.has_miner(hk))
        self.assertTrue(mgr.miner_states[hk].is_eliminated)

    def test_refresh_eliminates_eod_drawdown(self):
        """Miner whose EOD trailing drawdown exceeds the threshold is eliminated during refresh."""
        now = ChallengePeriodManager.DRAWDOWN_ACTIVATION_MS + DAILY_MS  # after activation so the legacy EOD rule fires for a regular miner
        hk = "hk_eod"
        mgr, stack = self._make_manager()
        with stack:
            mgr.set_miner_bucket(hk, MinerBucket.CHALLENGE, now - DAILY_MS * 5)
            # current_equity/daily_open_equity stay at their 1.0 defaults so the intraday rule
            # (checked first) reads 0% and the EOD rule under test is the one that fires.
            mgr.miner_states[hk].drawdown = DrawdownStats(
                eod_hwm=1.1,
                last_eod_equity=1.1 * (1 - (EOD_DD_PCT + 1.0) / 100),
            )
            _wire_refresh_clients(mgr, hk, now, elapsed_ms=DAILY_MS * 5)
            mgr.DRAWDOWN_ACTIVATION_MS = 0

            with (
                patch.object(mgr, '_refresh_drawdown_cache'),
                patch.object(mgr, '_refresh_rank_cache'),
                patch.object(mgr, '_save_to_disk'),
                patch.object(mgr, '_sync_buckets_to_accounts'),
            ):
                mgr.refresh(current_time_ms=now)

        self.assertTrue(mgr.has_miner(hk))
        self.assertTrue(mgr.miner_states[hk].is_eliminated)

    def test_refresh_healthy_miner_unchanged_disk_write(self):
        """Brand-new miner with no issues triggers no bucket change and no account sync.

        Note: refresh() persists to disk unconditionally at the end of every cycle
        (ChallengePeriodManager.refresh -> _save_to_disk), so unlike the pre-#866
        behavior this test asserts the save IS called; "no state change" is still
        enforced via the untouched bucket and the absence of an account sync."""
        now = TimeUtil.now_in_millis()
        hk = "hk_healthy"
        mgr, stack = self._make_manager()
        with stack:
            mgr.set_miner_bucket(hk, MinerBucket.CHALLENGE, now - DAILY_MS)
            mgr.miner_states[hk].drawdown = DrawdownStats()
            mgr.miner_states[hk].rank = 1
            _wire_refresh_clients(mgr, hk, now, elapsed_ms=DAILY_MS)

            with (
                patch.object(mgr, '_refresh_drawdown_cache'),
                patch.object(mgr, '_refresh_rank_cache'),
                patch.object(mgr, '_save_to_disk') as mock_save,
                patch.object(mgr, '_sync_buckets_to_accounts') as mock_sync,
            ):
                mgr.refresh(current_time_ms=now)

            self.assertEqual(mgr.get_miner_bucket(hk), MinerBucket.CHALLENGE)
            mock_save.assert_called()     # refresh() always persists at end of cycle
            mock_sync.assert_not_called()  # no bucket change → no account sync


    # ── Section 5: Drawdown cache computation ────────────────────────────────

    def test_refresh_drawdown_cache_intraday_drop(self):
        """_refresh_drawdown_cache correctly computes intraday drawdown from account and ledger."""
        now = TimeUtil.now_in_millis()
        hk = "hk_dd_cache"
        account_size = 100_000.0

        today_midnight_ms = (now // 86400000) * 86400000
        yesterday_midnight_ms = today_midnight_ms - 86400000

        ledger = PerfLedger(cps=[
            PerfCheckpoint(last_update_ms=yesterday_midnight_ms, prev_portfolio_ret=1.0,
                           accum_ms=DAILY_MS, equity_ret=1.0, gain=0.0, loss=0.0, mdd=1.0),
            PerfCheckpoint(last_update_ms=today_midnight_ms, prev_portfolio_ret=1.0,
                           accum_ms=DAILY_MS, equity_ret=1.0, gain=0.0, loss=0.0, mdd=1.0),
        ])

        intraday_drop = 0.07
        # Live equity 7% below account size; a non-empty position list is required for the cache
        # to update (production skips hotkeys with no open positions).
        accounts = {hk: _make_account(hk, account_size, account_size * (1 - intraday_drop), now)}
        hotkeys_with_positions = {hk}

        mgr, stack = self._make_manager()
        with stack:
            mgr.set_miner_bucket(hk, MinerBucket.CHALLENGE, now - DAILY_MS * 5)
            # First refresh locks today's EOD/open snapshot from the ledger; the second updates the
            # live intraday equity (the two-phase cadence a real per-day refresh loop follows).
            mgr._refresh_drawdown_cache([hk], accounts, {hk: ledger}, hotkeys_with_positions, now)
            mgr._refresh_drawdown_cache([hk], accounts, {hk: ledger}, hotkeys_with_positions, now)

            dd = mgr.miner_states[hk].drawdown
            self.assertAlmostEqual(dd.intraday_drawdown_pct, intraday_drop * 100, delta=0.1)

    def test_refresh_drawdown_cache_eod_drop_from_hwm(self):
        """_refresh_drawdown_cache correctly computes EOD trailing drawdown from highest-ever EOD."""
        now = TimeUtil.now_in_millis()
        hk = "hk_eod_cache"
        account_size = 100_000.0

        today_midnight_ms = (now // 86400000) * 86400000
        # HWM was 1.10 five days ago, last EOD at 1.04 → expected EOD dd ≈ 5.45 %
        ledger = PerfLedger(cps=[
            PerfCheckpoint(last_update_ms=today_midnight_ms - 5 * 86400000, prev_portfolio_ret=1.0,
                           accum_ms=DAILY_MS, equity_ret=1.10, gain=0.1, loss=0.0, mdd=1.0),
            PerfCheckpoint(last_update_ms=today_midnight_ms - 86400000, prev_portfolio_ret=1.0,
                           accum_ms=DAILY_MS, equity_ret=1.04, gain=0.0, loss=-0.06, mdd=0.95),
            PerfCheckpoint(last_update_ms=today_midnight_ms, prev_portfolio_ret=1.0,
                           accum_ms=DAILY_MS, equity_ret=1.04, gain=0.0, loss=0.0, mdd=1.0),
        ])

        accounts = {hk: _make_account(hk, account_size, account_size * 1.04, now)}
        hotkeys_with_positions = {hk}

        mgr, stack = self._make_manager()
        with stack:
            mgr.set_miner_bucket(hk, MinerBucket.CHALLENGE, now - DAILY_MS * 10)
            # EOD fields (last_eod_equity / eod_hwm) are locked on the first refresh of the day.
            mgr._refresh_drawdown_cache([hk], accounts, {hk: ledger}, hotkeys_with_positions, now)

            dd = mgr.miner_states[hk].drawdown
            expected_eod_dd_pct = (1.0 - 1.04 / 1.10) * 100
            self.assertAlmostEqual(dd.eod_drawdown_pct, expected_eod_dd_pct, delta=0.1)

    def test_a_refresh_that_read_the_account_before_a_reset_leaves_the_reset_drawdown_alone(self):
        """An admin reset landing while a refresh runs: the refresh read the account and the ledger from before the
        reset (EOD high-water mark 1.10), so it must not write them back and lock them in for the day. The next
        refresh measures the account again."""
        now = TimeUtil.now_in_millis()
        hk = "hk_reset_mid_refresh"
        account_size = 100_000.0
        today_midnight_ms = (now // 86400000) * 86400000
        ledger = PerfLedger(cps=[
            PerfCheckpoint(last_update_ms=today_midnight_ms - 86400000, prev_portfolio_ret=1.0,
                           accum_ms=DAILY_MS, equity_ret=1.10, gain=0.1, loss=0.0, mdd=1.0),
            PerfCheckpoint(last_update_ms=today_midnight_ms, prev_portfolio_ret=1.0,
                           accum_ms=DAILY_MS, equity_ret=1.10, gain=0.0, loss=0.0, mdd=1.0),
        ])
        stale_accounts = {hk: _make_account(hk, account_size, account_size * 1.10, now)}

        mgr, stack = self._make_manager()
        with stack:
            mgr.set_miner_bucket(hk, MinerBucket.CHALLENGE, now - DAILY_MS * 10)
            resets_at_start = dict(mgr._drawdown_resets)  # the refresh notes the resets, then reads its inputs
            mgr._fast_track_since_ms[hk] = now - 60_000
            self.assertTrue(mgr.reset_drawdown(hk))  # the admin reset lands mid-refresh
            self.assertNotIn(hk, mgr._fast_track_since_ms)
            mgr._refresh_drawdown_cache([hk], stale_accounts, {hk: ledger}, {hk}, now, resets_at_start)
            mgr._refresh_pro_stats([hk], {hk: ledger}, stale_accounts, resets_at_start)
            self.assertEqual(mgr.miner_states[hk].drawdown, DrawdownStats())
            self.assertEqual(mgr.miner_states[hk].pro_stats, ProStats())

            # The next refresh notes the reset before reading: it measures the account as it is now
            fresh_accounts = {hk: _make_account(hk, account_size, account_size, now)}
            fresh_ledger = PerfLedger(cps=[
                PerfCheckpoint(last_update_ms=today_midnight_ms, prev_portfolio_ret=1.0,
                               accum_ms=DAILY_MS, equity_ret=1.0, gain=0.0, loss=0.0, mdd=1.0),
            ])
            mgr._refresh_drawdown_cache([hk], fresh_accounts, {hk: fresh_ledger}, {hk}, now, dict(mgr._drawdown_resets))
            drawdown = mgr.miner_states[hk].drawdown
            self.assertEqual((drawdown.eod_hwm, drawdown.daily_open_equity, drawdown.current_equity), (1.0, 1.0, 1.0))

    def test_refresh_drawdown_cache_skips_missing_ledger(self):
        """Miner with no ledger is silently skipped; drawdown remains at default."""
        now = TimeUtil.now_in_millis()
        hk = "hk_no_ledger"
        account_size = 100_000.0
        accounts = {hk: _make_account(hk, account_size, account_size, now)}

        mgr, stack = self._make_manager()
        with stack:
            mgr.set_miner_bucket(hk, MinerBucket.CHALLENGE, now - DAILY_MS * 3)
            default_dd = DrawdownStats()
            # Non-empty positions so evaluation reaches the ledger lookup, which is missing → skipped.
            mgr._refresh_drawdown_cache([hk], accounts, {}, {hk}, now)

            dd = mgr.miner_states[hk].drawdown
            self.assertEqual(dd.intraday_drawdown_pct, default_dd.intraday_drawdown_pct)
            self.assertEqual(dd.eod_drawdown_pct, default_dd.eod_drawdown_pct)

