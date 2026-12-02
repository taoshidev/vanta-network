"""
A standard miner's drawdown rules, set when its account opens (standard_miner.opening_drawdown_rules) from its drawdown
tier: until the pro buckets, the static rules on the tier's limits (a 3%, 4% or 5% daily loss limit, and equity at most
5%, 7% or 8% below the starting balance); in Grow, a 3% daily loss limit and 5% from the EOD high-water mark for every
tier; and the pro funded defaults (5% and 8%) in PRO_FUNDED.
"""
from unittest.mock import MagicMock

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
from vali_objects.challenge_period.challengeperiod_manager import DrawdownStats
from vali_objects.contract.validator_contract_manager import ValidatorContractManager
from vali_objects.enums.drawdown_criteria_enum import DrawdownCriteria
from vali_objects.enums.elimination_reason_enum import EliminationReason
from vali_objects.enums.miner_bucket_enum import MinerBucket
from vali_objects.miner_account.standard_miner import (StandardMinerAccount, closing_slash_proportion,
                                                       elimination_slash_proportion, opening_drawdown_rules)
from vali_objects.vali_config import ValiConfig

TIERS = ValiConfig.STANDARD_MINER_DRAWDOWN_TIERS  # tier: (daily loss limit, drawdown limit from the starting balance)
GROW_DAILY = ValiConfig.STANDARD_MINER_INTRADAY_DRAWDOWN_THRESHOLD
GROW_EOD = ValiConfig.STANDARD_MINER_EOD_HWM_THRESHOLD
# The buckets the static rules cover, with the period their breaches are named after
STATIC_BUCKETS = {
    MinerBucket.SUBACCOUNT_CHALLENGE: "CHALLENGE_PERIOD",
    MinerBucket.SUBACCOUNT_FUNDED: "FUNDED_PERIOD",
    MinerBucket.PRO_CHALLENGE_TRANSITION: "FUNDED_PERIOD",
}
FUNDED = MinerBucket.SUBACCOUNT_FUNDED
GROW = MinerBucket.PRO_CHALLENGE_FROM_STANDARD
# The transition lasts PRO_TRANSITION_DURATION_MS (1ms), so an account that survives a refresh in it moves on to Grow
AFTER_SURVIVING = {bucket: bucket for bucket in STATIC_BUCKETS} | {MinerBucket.PRO_CHALLENGE_TRANSITION: GROW}


def _open(manager, bucket: MinerBucket, drawdown: DrawdownStats | None = None, tier: str = "standard"):
    manager.set_miner_bucket(HOTKEY, bucket, NOW_MS - DAILY_MS, **opening_drawdown_rules(tier))
    state = manager.miner_states[HOTKEY]
    if drawdown is not None:
        state.drawdown = drawdown
    return state


def _stats(equity: float, day_open: float | None = None, eod_hwm: float | None = None) -> DrawdownStats:
    """Live and latched EOD equity `equity` of the starting balance (1.0), with the day's open at `equity` and the
    high-water mark at the highest of 1.0, `equity` and the day's open unless given."""
    day_open = equity if day_open is None else day_open
    eod_hwm = max(1.0, equity, day_open) if eod_hwm is None else eod_hwm
    return DrawdownStats(current_equity=equity, current_balance=equity, daily_open_equity=day_open,
                         eod_hwm=eod_hwm, last_eod_equity=equity, last_eod_checked_ms=MIDNIGHT_MS)


def _refresh(manager, bucket: MinerBucket, drawdown: DrawdownStats, tier: str = "standard") -> MinerBucket:
    _open(manager, bucket, drawdown, tier)
    _run_refresh(manager, HOTKEY)
    return manager.get_miner_bucket(HOTKEY)


# ── The rules ─────────────────────────────────────────────────────────────────

def test_the_tiers():
    assert TIERS == {"standard": (0.03, 0.05), "medium": (0.04, 0.07), "high": (0.05, 0.08)}
    assert (GROW_DAILY, GROW_EOD) == (0.03, 0.05)
    assert opening_drawdown_rules() == opening_drawdown_rules("standard")


@pytest.mark.parametrize("tier", TIERS)
def test_the_opening_rules(tier):
    daily, static = TIERS[tier]
    assert opening_drawdown_rules(tier) == {
        "drawdown_criteria": DrawdownCriteria.STATIC,
        "intraday_drawdown_threshold": daily,
        "static_drawdown_threshold": static,
        "grow_intraday_drawdown_threshold": GROW_DAILY,
        "eod_hwm_threshold": GROW_EOD,
    }


@pytest.mark.parametrize("tier", TIERS)
def test_the_limits_by_stage(manager, tier):
    daily, static = TIERS[tier]
    state = _open(manager, MinerBucket.SUBACCOUNT_CHALLENGE, tier=tier)
    for offset, bucket in enumerate(STATIC_BUCKETS):
        state.add_bucket_entry(bucket, NOW_MS + offset)
        stats = manager.get_drawdown_stats(HOTKEY)
        assert (stats["intraday_drawdown_threshold"], stats["static_drawdown_threshold"]) == (daily, static)
    state.add_bucket_entry(GROW, NOW_MS + 10)
    stats = manager.get_drawdown_stats(HOTKEY)
    assert (stats["intraday_drawdown_threshold"], stats["eod_drawdown_threshold"]) == (GROW_DAILY, GROW_EOD)
    state.add_bucket_entry(MinerBucket.PRO_FUNDED, NOW_MS + 11)
    stats = manager.get_drawdown_stats(HOTKEY)
    assert (stats["intraday_drawdown_threshold"], stats["eod_drawdown_threshold"]) == (
        ValiConfig.PRO_FUNDED_INTRADAY_DRAWDOWN_THRESHOLD, ValiConfig.PRO_FUNDED_EOD_DRAWDOWN_THRESHOLD)


@pytest.mark.parametrize("bucket", STATIC_BUCKETS)
def test_the_static_rules_apply_until_the_pro_buckets(manager, bucket):
    state = _open(manager, bucket)
    assert state.static_rules_apply
    assert manager.get_drawdown_stats(HOTKEY)["static_rules_apply"] is True
    # Once eliminated, the bucket it was eliminated in decides
    state.add_bucket_entry(MinerBucket.ELIMINATED, NOW_MS)
    assert state.static_rules_apply


@pytest.mark.parametrize("bucket", (GROW, MinerBucket.PRO_FUNDED))
def test_the_pro_buckets_run_the_pro_rules(manager, bucket):
    state = _open(manager, bucket)
    assert not state.static_rules_apply
    assert manager.get_drawdown_stats(HOTKEY)["static_rules_apply"] is False
    state.add_bucket_entry(MinerBucket.ELIMINATED, NOW_MS)
    assert not state.static_rules_apply


# ── Until the pro buckets: the tier's limits ──────────────────────────────────

@pytest.mark.parametrize("tier", TIERS)
@pytest.mark.parametrize("bucket, period", STATIC_BUCKETS.items())
def test_equity_just_past_the_tiers_static_limit_eliminates(manager, bucket, period, tier):
    static = TIERS[tier][1]
    assert _refresh(manager, bucket, _stats(1 - static - 0.001), tier) == MinerBucket.ELIMINATED
    kwargs = _elimination_kwargs(manager)
    assert kwargs["reason"] == EliminationReason[f"FAILED_{period}_STATIC_DRAWDOWN"]
    # The row keeps the drawdown from the starting balance where an EOD drawdown would go
    assert kwargs["elimination_drawdown_pct"] == pytest.approx((static + 0.001) * 100)
    assert kwargs["eod_drawdown_pct"] == pytest.approx((static + 0.001) * 100)


@pytest.mark.parametrize("tier", TIERS)
@pytest.mark.parametrize("bucket", STATIC_BUCKETS)
def test_just_inside_the_tiers_static_limit_survives(manager, bucket, tier):
    static = TIERS[tier][1]
    assert _refresh(manager, bucket, _stats(1 - static + 0.001), tier) == AFTER_SURVIVING[bucket]
    manager._elimination_client.append_elimination_row.assert_not_called()


@pytest.mark.parametrize("tier", TIERS)
@pytest.mark.parametrize("bucket", STATIC_BUCKETS)
def test_a_fall_from_a_high_that_stays_above_the_starting_balance_survives(manager, bucket, tier):
    # 6% below a 1.10 high-water mark, which a 5% EOD limit would eliminate, but 3.4% above the starting balance
    assert _refresh(manager, bucket, _stats(1.034, eod_hwm=1.10), tier) == AFTER_SURVIVING[bucket]
    manager._elimination_client.append_elimination_row.assert_not_called()


@pytest.mark.parametrize("tier", TIERS)
@pytest.mark.parametrize("bucket, period", STATIC_BUCKETS.items())
def test_a_loss_just_past_the_tiers_daily_limit_eliminates(manager, bucket, period, tier):
    daily = TIERS[tier][0]
    _refresh(manager, bucket, _stats(1.10 * (1 - daily - 0.001), day_open=1.10, eod_hwm=1.10), tier)
    assert _elimination_kwargs(manager)["reason"] == EliminationReason[f"FAILED_{period}_INTRADAY_DRAWDOWN"]


@pytest.mark.parametrize("tier", TIERS)
@pytest.mark.parametrize("bucket", STATIC_BUCKETS)
def test_a_loss_just_inside_the_tiers_daily_limit_survives(manager, bucket, tier):
    daily = TIERS[tier][0]
    drawdown = _stats(1.10 * (1 - daily + 0.001), day_open=1.10, eod_hwm=1.10)
    assert _refresh(manager, bucket, drawdown, tier) == AFTER_SURVIVING[bucket]
    manager._elimination_client.append_elimination_row.assert_not_called()


# ── Grow: the same limits for every tier ──────────────────────────────────────

@pytest.mark.parametrize("tier", TIERS)
def test_grow_ignores_the_starting_balance(manager, tier):
    # 1% past the tier's static limit, but only about 2% below the high-water mark
    static = TIERS[tier][1]
    assert _refresh(manager, GROW, _stats(1 - static - 0.01, eod_hwm=1 - static + 0.01), tier) == GROW
    manager._elimination_client.append_elimination_row.assert_not_called()


@pytest.mark.parametrize("tier", TIERS)
def test_grow_eliminates_past_5pct_from_the_high_water_mark(manager, tier):
    # 5.5% below the high-water mark: within a subaccount's 8% in the pro challenge
    _refresh(manager, GROW, _stats(1.0395, eod_hwm=1.10), tier)
    assert _elimination_kwargs(manager)["reason"] == EliminationReason.FAILED_PRO_CHALLENGE_PERIOD_EOD_DRAWDOWN


@pytest.mark.parametrize("tier", TIERS)
def test_grow_eliminates_past_3pct_lost_today(manager, tier):
    # 3.1% lost today: within a Medium or High account's daily loss limit before Grow
    _refresh(manager, GROW, _stats(1.10 * 0.969, day_open=1.10, eod_hwm=1.10), tier)
    assert _elimination_kwargs(manager)["reason"] == EliminationReason.FAILED_PRO_CHALLENGE_PERIOD_INTRADAY_DRAWDOWN


@pytest.mark.parametrize("tier", TIERS)
def test_grow_allows_just_under_3pct_lost_today(manager, tier):
    assert _refresh(manager, GROW, _stats(1.10 * 0.971, day_open=1.10, eod_hwm=1.10), tier) == GROW
    manager._elimination_client.append_elimination_row.assert_not_called()


@pytest.mark.parametrize("tier", TIERS)
@pytest.mark.parametrize("drawdown", (_stats(1.0395, eod_hwm=1.10), _stats(1.10 * 0.969, day_open=1.10, eod_hwm=1.10)),
                         ids=("5.5% below the high-water mark", "3.1% down today"))
def test_pro_funded_allows_what_grow_does_not(manager, drawdown, tier):
    # Within PRO_FUNDED's 8% EOD and 5% daily loss limits
    assert _refresh(manager, MinerBucket.PRO_FUNDED, drawdown, tier) == MinerBucket.PRO_FUNDED
    manager._elimination_client.append_elimination_row.assert_not_called()


# ── The admin guard holds hand edits to the limits the refresh enforces ──────

def _edit(manager, equity: float):
    """An admin edit of the live equity, held since the day's open."""
    return manager.set_miner_drawdown_stats(HOTKEY, {"current_equity": equity, "daily_open_equity": equity},
                                            now_ms=NOW_MS)


@pytest.mark.parametrize("tier", TIERS)
def test_the_admin_guard_reads_the_tiers_static_limit_before_grow(manager, tier):
    static = TIERS[tier][1]
    _open(manager, FUNDED, _stats(1.0), tier=tier)
    # Just inside the tier's limit, though past Grow's 5% for Medium and High
    success, message, _ = _edit(manager, 1 - static + 0.005)
    assert success, message
    success, message, _ = _edit(manager, 1 - static - 0.005)
    assert not success and message.startswith("static drawdown")


@pytest.mark.parametrize("tier", TIERS)
def test_the_admin_guard_reads_the_tiers_daily_limit_before_grow(manager, tier):
    daily = TIERS[tier][0]
    _open(manager, FUNDED, _stats(1.0), tier=tier)
    success, message, _ = manager.set_miner_drawdown_stats(HOTKEY, {"current_equity": 1 - daily - 0.002}, now_ms=NOW_MS)
    assert not success and message.startswith("intraday drawdown")
    success, message, _ = manager.set_miner_drawdown_stats(HOTKEY, {"current_equity": 1 - daily + 0.002}, now_ms=NOW_MS)
    assert success, message


@pytest.mark.parametrize("tier", TIERS)
def test_the_admin_guard_reads_grows_eod_limit_in_grow(manager, tier):
    _open(manager, GROW, _stats(1.0), tier=tier)
    success, message, _ = _edit(manager, 0.94)  # 6% below the high-water mark against Grow's 5%
    assert not success and message.startswith("trailing drawdown")


# ── A Medium account's slashes read its own limits ───────────────────────────

def _medium_stats(manager, bucket: MinerBucket, drawdown: DrawdownStats) -> dict:
    _open(manager, bucket, drawdown, tier="medium")
    return manager.get_drawdown_stats(HOTKEY)


@pytest.mark.parametrize("lost_today, expected", [(0.02, 0.5), (0.03, 0.75)])
def test_a_medium_accounts_closing_slash_before_grow(manager, lost_today, expected):
    # 3.5% below the starting balance against its 7% is half; today's loss counts against its 4%
    stats = _medium_stats(manager, FUNDED, _stats(0.965, day_open=0.965 / (1 - lost_today)))
    assert closing_slash_proportion(stats) == pytest.approx(expected)


def test_a_medium_accounts_closing_slash_in_grow(manager):
    # 2.7% lost today against Grow's 3% (0.675 against its own 4%), and 2.7% below the high-water mark against 5%
    stats = _medium_stats(manager, GROW, _stats(0.99, day_open=0.99 / 0.973))
    assert closing_slash_proportion(stats) == pytest.approx(0.9)


def test_a_medium_accounts_inactivity_slash(manager):
    # 3.5% below the starting balance against its 7%, nothing lost today: half, where a Standard account gives 70%
    stats = _medium_stats(manager, FUNDED, _stats(0.965))
    assert elimination_slash_proportion(EliminationReason.INACTIVE, None, stats) == pytest.approx(0.5)


def test_a_medium_accounts_owed_slash(manager):
    # Eliminated for inactivity in funded and its slash failed: the row's 3.5% from the starting balance against its 7%
    _open(manager, FUNDED, tier="medium")
    manager.miner_states[HOTKEY].add_bucket_entry(MinerBucket.ELIMINATED, NOW_MS)
    contract = object.__new__(ValidatorContractManager)
    contract._challenge_period_client = manager
    contract._position_client = MagicMock()
    contract._position_client.get_positions_for_one_hotkey.return_value = []
    record = StandardMinerAccount(opened_at_ms=NOW_MS, opening_leverage_tier=2, asset_class="all_markets",
                                  account_size=50_000.0, locked_theta=10.0, opening_price_usd=100.0,
                                  drawdown_tier="medium")
    row = {"reason": EliminationReason.INACTIVE.value, "intraday_dd": 0.0, "eod_dd": 3.5,
           "elimination_drawdown_pct": 3.5}
    result = contract._query_owed_slash_withdrawal(HOTKEY, record, 20.0, row)
    assert (result["slash_proportion"], result["slashed_amount"]) == pytest.approx((0.5, 5.0))
