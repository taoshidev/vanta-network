"""
The two account limits the standard miner drawdown tiers add to MinerBucketState:
- static_drawdown_threshold_override: the drawdown limit from the starting balance, checked under the static rules
  (before the pro buckets)
- grow_intraday_drawdown_threshold_override: Grow's own daily loss limit, used only in PRO_CHALLENGE_FROM_STANDARD
Without them an account keeps today's limits.
"""
import pytest

from tests.vali_tests.test_challengeperiod_pro import (  # noqa: F401 - manager is a pytest fixture
    DAILY_MS,
    HOTKEY,
    MIDNIGHT_MS,
    NOW_MS,
    _elimination_kwargs,
    _run_refresh,
    manager,
)
from vali_objects.challenge_period.challengeperiod_client import ChallengePeriodClient
from vali_objects.challenge_period.challengeperiod_manager import (ChallengePeriodManager, DrawdownStats,
                                                                    MinerBucketState)
from vali_objects.challenge_period.challengeperiod_server import ChallengePeriodServer
from vali_objects.enums.drawdown_criteria_enum import DrawdownCriteria
from vali_objects.enums.elimination_reason_enum import EliminationReason
from vali_objects.enums.miner_bucket_enum import BucketEntry, MinerBucket
from vali_objects.miner_account.standard_miner import closing_slash_proportion
from vali_objects.vali_config import RPCConnectionMode, ValiConfig

GROW = MinerBucket.PRO_CHALLENGE_FROM_STANDARD
FUNDED = MinerBucket.SUBACCOUNT_FUNDED
STATIC_BUCKETS = (MinerBucket.SUBACCOUNT_CHALLENGE, FUNDED, MinerBucket.PRO_CHALLENGE_TRANSITION)
# An account on limits unlike today's: 4% daily and 7% from the starting balance before Grow, 3% daily and 5% from
# the EOD high-water mark in Grow
LIMITS = dict(drawdown_criteria=DrawdownCriteria.STATIC, intraday_drawdown_threshold=0.04, eod_hwm_threshold=0.05,
              static_drawdown_threshold=0.07, grow_intraday_drawdown_threshold=0.03)


def _state(bucket: MinerBucket, **fields) -> MinerBucketState:
    return MinerBucketState(HOTKEY, [BucketEntry(bucket, NOW_MS - DAILY_MS)], drawdown_criteria=DrawdownCriteria.STATIC,
                            **fields)


def _open(manager, bucket: MinerBucket, drawdown: DrawdownStats | None = None) -> MinerBucketState:
    manager.set_miner_bucket(HOTKEY, bucket, NOW_MS - DAILY_MS, **LIMITS)
    state = manager.miner_states[HOTKEY]
    if drawdown is not None:
        state.drawdown = drawdown
    return state


def _stats(equity: float, day_open: float | None = None) -> DrawdownStats:
    """Live equity `equity` of the starting balance (1.0), with the day's open at `equity` unless given and no
    drawdown from the EOD high-water mark."""
    day_open = equity if day_open is None else day_open
    return DrawdownStats(current_equity=equity, current_balance=equity, daily_open_equity=day_open,
                         eod_hwm=max(1.0, day_open), last_eod_equity=max(1.0, day_open),
                         last_eod_checked_ms=MIDNIGHT_MS)


# ── Which limit applies ───────────────────────────────────────────────────────

def test_the_static_limit_is_the_accounts_own_else_5pct():
    assert _state(FUNDED, static_drawdown_threshold_override=0.07).static_drawdown_threshold == 0.07
    assert _state(FUNDED).static_drawdown_threshold == ValiConfig.SUBACCOUNT_STATIC_DRAWDOWN_THRESHOLD == 0.05


@pytest.mark.parametrize("bucket, expected", [
    *((bucket, 0.04) for bucket in STATIC_BUCKETS),
    (GROW, 0.03),
    (MinerBucket.PRO_CHALLENGE_DIRECT, 0.04),
    (MinerBucket.PRO_FUNDED, ValiConfig.PRO_FUNDED_INTRADAY_DRAWDOWN_THRESHOLD),
])
def test_the_grow_daily_limit_replaces_the_daily_limit_in_grow_only(bucket, expected):
    state = _state(bucket, intraday_drawdown_threshold_override=0.04, grow_intraday_drawdown_threshold_override=0.03)
    assert state.intraday_drawdown_threshold == expected


def test_without_a_grow_daily_limit_the_daily_limit_carries_into_grow():
    assert _state(GROW, intraday_drawdown_threshold_override=0.03).intraday_drawdown_threshold == 0.03


@pytest.mark.parametrize("bucket, expected", [(GROW, 0.03), (FUNDED, 0.04)])
def test_an_eliminated_account_keeps_the_daily_limit_of_the_bucket_it_left(bucket, expected):
    state = _state(bucket, intraday_drawdown_threshold_override=0.04, grow_intraday_drawdown_threshold_override=0.03)
    state.add_bucket_entry(MinerBucket.ELIMINATED, NOW_MS)
    assert state.intraday_drawdown_threshold == expected


# ── Writing and loading ───────────────────────────────────────────────────────

def test_the_limits_are_written_once(manager):
    _open(manager, MinerBucket.SUBACCOUNT_CHALLENGE)
    manager.set_miner_bucket(HOTKEY, FUNDED, NOW_MS, static_drawdown_threshold=0.08,
                             grow_intraday_drawdown_threshold=0.05)
    state = manager.miner_states[HOTKEY]
    assert state.current_bucket == FUNDED
    assert (state.static_drawdown_threshold_override, state.grow_intraday_drawdown_threshold_override) == (0.07, 0.03)


def test_the_limits_pass_through_the_client_and_server(manager):
    server = object.__new__(ChallengePeriodServer)
    server._manager = manager
    client = ChallengePeriodClient(connection_mode=RPCConnectionMode.LOCAL, running_unit_tests=True)
    client.set_direct_server(server)
    client.set_miner_bucket(HOTKEY, MinerBucket.SUBACCOUNT_CHALLENGE, NOW_MS, **LIMITS)
    state = manager.miner_states[HOTKEY]
    assert (state.intraday_drawdown_threshold_override, state.eod_hwm_threshold_override,
            state.static_drawdown_threshold_override, state.grow_intraday_drawdown_threshold_override) == \
        (0.04, 0.05, 0.07, 0.03)


def test_the_limits_round_trip_through_the_checkpoint():
    state = _state(GROW, static_drawdown_threshold_override=0.07, grow_intraday_drawdown_threshold_override=0.03)
    restored = ChallengePeriodManager.parse_checkpoint_dict({HOTKEY: state.to_checkpoint_dict()})[HOTKEY]
    assert (restored.static_drawdown_threshold_override, restored.grow_intraday_drawdown_threshold_override) == \
        (0.07, 0.03)


def test_a_checkpoint_from_before_the_limits_loads_with_todays_limits():
    data = _state(GROW, intraday_drawdown_threshold_override=0.03).to_checkpoint_dict()
    del data["static_drawdown_threshold_override"], data["grow_intraday_drawdown_threshold_override"]
    restored = MinerBucketState.from_checkpoint_dict(HOTKEY, data)
    assert restored.static_drawdown_threshold == ValiConfig.SUBACCOUNT_STATIC_DRAWDOWN_THRESHOLD
    assert restored.intraday_drawdown_threshold == 0.03


# ── Elimination ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("bucket, reason", [
    (MinerBucket.SUBACCOUNT_CHALLENGE, EliminationReason.FAILED_CHALLENGE_PERIOD_STATIC_DRAWDOWN),
    (FUNDED, EliminationReason.FAILED_FUNDED_PERIOD_STATIC_DRAWDOWN),
])
def test_equity_just_past_the_static_limit_eliminates(manager, bucket, reason):
    _open(manager, bucket, _stats(1 - 0.07 - 0.001))
    _run_refresh(manager, HOTKEY)
    assert _elimination_kwargs(manager)["reason"] == reason


@pytest.mark.parametrize("bucket", (MinerBucket.SUBACCOUNT_CHALLENGE, FUNDED))
def test_equity_past_5pct_but_inside_the_static_limit_survives(manager, bucket):
    _open(manager, bucket, _stats(1 - 0.07 + 0.001))
    _run_refresh(manager, HOTKEY)
    assert manager.get_miner_bucket(HOTKEY) == bucket


@pytest.mark.parametrize("bucket, limit, reason", [
    (FUNDED, 0.04, EliminationReason.FAILED_FUNDED_PERIOD_INTRADAY_DRAWDOWN),
    (GROW, 0.03, EliminationReason.FAILED_PRO_CHALLENGE_PERIOD_INTRADAY_DRAWDOWN),
])
def test_a_loss_just_past_the_stages_daily_limit_eliminates(manager, bucket, limit, reason):
    _open(manager, bucket, _stats(1 - limit - 0.001, day_open=1.0))
    _run_refresh(manager, HOTKEY)
    assert _elimination_kwargs(manager)["reason"] == reason


@pytest.mark.parametrize("bucket, limit", [(FUNDED, 0.04), (GROW, 0.03)])
def test_a_loss_just_inside_the_stages_daily_limit_survives(manager, bucket, limit):
    _open(manager, bucket, _stats(1 - limit + 0.001, day_open=1.0))
    _run_refresh(manager, HOTKEY)
    assert manager.get_miner_bucket(HOTKEY) == bucket


# ── Readers of the limits ─────────────────────────────────────────────────────

def test_the_drawdown_stats_give_the_stages_limits(manager):
    state = _open(manager, FUNDED)
    stats = manager.get_drawdown_stats(HOTKEY)
    assert (stats["intraday_drawdown_threshold"], stats["static_drawdown_threshold"]) == (0.04, 0.07)
    state.add_bucket_entry(GROW, NOW_MS)
    stats = manager.get_drawdown_stats(HOTKEY)
    assert (stats["intraday_drawdown_threshold"], stats["eod_drawdown_threshold"]) == (0.03, 0.05)


def test_the_closing_slash_reads_the_static_limit(manager):
    _open(manager, FUNDED, _stats(0.965))  # 3.5% below the starting balance against 7%, nothing lost today
    assert closing_slash_proportion(manager.get_drawdown_stats(HOTKEY)) == pytest.approx(0.5)


@pytest.mark.parametrize("static_limit, equity, allowed", [
    (0.03, 0.975, True), (0.03, 0.965, False),  # the account's own 3%
    (None, 0.955, True), (None, 0.945, False),  # the default 5%
])
def test_the_admin_guard_holds_the_static_drawdown_to_the_accounts_limit(manager, static_limit, equity, allowed):
    manager.set_miner_bucket(HOTKEY, FUNDED, NOW_MS - DAILY_MS, drawdown_criteria=DrawdownCriteria.STATIC,
                             static_drawdown_threshold=static_limit)
    manager.miner_states[HOTKEY].drawdown = _stats(1.0)
    # Held since the day's open, so only the drawdown from the starting balance moves
    updates = {"current_equity": equity, "daily_open_equity": equity}
    success, message, _ = manager.set_miner_drawdown_stats(HOTKEY, updates, now_ms=NOW_MS)
    assert success is allowed, message
    if not allowed:
        assert message.startswith("static drawdown")
        success, _, _ = manager.set_miner_drawdown_stats(HOTKEY, updates, force=True, now_ms=NOW_MS)
        assert success is True


def test_the_admin_guard_skips_the_static_rule_outside_the_static_rules(manager):
    # A trailing account 6% below its starting balance and high-water mark: inside the funded 8% EOD limit
    manager.set_miner_bucket(HOTKEY, FUNDED, NOW_MS - DAILY_MS, drawdown_criteria=DrawdownCriteria.TRAILING,
                             static_drawdown_threshold=0.03)
    manager.miner_states[HOTKEY].drawdown = _stats(1.0)
    success, message, _ = manager.set_miner_drawdown_stats(
        HOTKEY, {"current_equity": 0.94, "daily_open_equity": 0.94}, now_ms=NOW_MS)
    assert success, message
