"""
A standard miner's drawdown rules, set when its account opens (standard_miner.opening_drawdown_rules): a standard
subaccount's static rules until the pro buckets (equity at most 5% below the starting balance, with the 3% daily loss
limit), then a 5% EOD high-water mark limit with the 3% daily loss limit in the pro challenge, and the pro funded
defaults (8% and 5%) in PRO_FUNDED.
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
from vali_objects.challenge_period.challengeperiod_manager import DrawdownStats
from vali_objects.enums.drawdown_criteria_enum import DrawdownCriteria
from vali_objects.enums.elimination_reason_enum import EliminationReason
from vali_objects.enums.miner_bucket_enum import MinerBucket
from vali_objects.miner_account.standard_miner import opening_drawdown_rules
from vali_objects.vali_config import ValiConfig

# The buckets the static rules cover, with the period their breaches are named after
STATIC_BUCKETS = {
    MinerBucket.SUBACCOUNT_CHALLENGE: "CHALLENGE_PERIOD",
    MinerBucket.SUBACCOUNT_FUNDED: "FUNDED_PERIOD",
    MinerBucket.PRO_CHALLENGE_TRANSITION: "FUNDED_PERIOD",
}
GROW = MinerBucket.PRO_CHALLENGE_FROM_STANDARD
# The transition lasts PRO_TRANSITION_DURATION_MS (1ms), so an account that survives a refresh in it moves on to Grow
AFTER_SURVIVING = {bucket: bucket for bucket in STATIC_BUCKETS} | {MinerBucket.PRO_CHALLENGE_TRANSITION: GROW}


def _open(manager, bucket: MinerBucket, drawdown: DrawdownStats | None = None):
    manager.set_miner_bucket(HOTKEY, bucket, NOW_MS - DAILY_MS, **opening_drawdown_rules())
    state = manager.miner_states[HOTKEY]
    if drawdown is not None:
        state.drawdown = drawdown
    return state


def _stats(equity: float, day_open: float | None = None, eod_hwm: float | None = None) -> DrawdownStats:
    """Live and latched EOD equity `equity` of the starting balance (1.0), with the day's open and the high-water
    mark at `equity` unless given."""
    day_open = equity if day_open is None else day_open
    eod_hwm = max(1.0, equity, day_open) if eod_hwm is None else eod_hwm
    return DrawdownStats(current_equity=equity, current_balance=equity, daily_open_equity=day_open,
                         eod_hwm=eod_hwm, last_eod_equity=equity, last_eod_checked_ms=MIDNIGHT_MS)


def _refresh(manager, bucket: MinerBucket, drawdown: DrawdownStats) -> MinerBucket:
    _open(manager, bucket, drawdown)
    _run_refresh(manager, HOTKEY)
    return manager.get_miner_bucket(HOTKEY)


def test_the_opening_rules():
    assert opening_drawdown_rules() == {
        "drawdown_criteria": DrawdownCriteria.STATIC,
        "intraday_drawdown_threshold": ValiConfig.STANDARD_MINER_INTRADAY_DRAWDOWN_THRESHOLD,
        "eod_hwm_threshold": ValiConfig.STANDARD_MINER_EOD_HWM_THRESHOLD,
    }
    assert (ValiConfig.SUBACCOUNT_STATIC_DRAWDOWN_THRESHOLD, ValiConfig.STANDARD_MINER_INTRADAY_DRAWDOWN_THRESHOLD,
            ValiConfig.STANDARD_MINER_EOD_HWM_THRESHOLD) == (0.05, 0.03, 0.05)


@pytest.mark.parametrize("bucket", (*STATIC_BUCKETS, GROW))
def test_the_daily_loss_limit_is_the_standard_one_until_pro_funded(manager, bucket):
    assert _open(manager, bucket).intraday_drawdown_threshold == ValiConfig.STANDARD_MINER_INTRADAY_DRAWDOWN_THRESHOLD


def test_grow_has_the_standard_eod_limit_and_pro_funded_the_pro_defaults(manager):
    state = _open(manager, GROW)
    assert state.eod_drawdown_threshold == ValiConfig.STANDARD_MINER_EOD_HWM_THRESHOLD
    state.add_bucket_entry(MinerBucket.PRO_FUNDED, NOW_MS)
    assert (state.intraday_drawdown_threshold, state.eod_drawdown_threshold) == (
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


@pytest.mark.parametrize("bucket, period", STATIC_BUCKETS.items())
def test_equity_more_than_5pct_below_the_starting_balance_eliminates(manager, bucket, period):
    assert _refresh(manager, bucket, _stats(0.949)) == MinerBucket.ELIMINATED
    kwargs = _elimination_kwargs(manager)
    assert kwargs["reason"] == EliminationReason[f"FAILED_{period}_STATIC_DRAWDOWN"]
    # The row keeps the drawdown from the starting balance where an EOD drawdown would go
    assert kwargs["elimination_drawdown_pct"] == pytest.approx(5.1)
    assert kwargs["eod_drawdown_pct"] == pytest.approx(5.1)


@pytest.mark.parametrize("bucket", STATIC_BUCKETS)
def test_just_inside_the_static_limit_survives(manager, bucket):
    assert _refresh(manager, bucket, _stats(0.951)) == AFTER_SURVIVING[bucket]
    manager._elimination_client.append_elimination_row.assert_not_called()


@pytest.mark.parametrize("bucket", STATIC_BUCKETS)
def test_a_fall_from_a_high_that_stays_above_the_starting_balance_survives(manager, bucket):
    # 6% below a 1.10 high-water mark, which a 5% EOD limit would eliminate, but 3.4% above the starting balance
    assert _refresh(manager, bucket, _stats(1.034, eod_hwm=1.10)) == AFTER_SURVIVING[bucket]
    manager._elimination_client.append_elimination_row.assert_not_called()


@pytest.mark.parametrize("bucket, period", STATIC_BUCKETS.items())
def test_the_daily_loss_limit_binds_with_the_static_rules(manager, bucket, period):
    _refresh(manager, bucket, _stats(1.10 * 0.969, day_open=1.10, eod_hwm=1.10))
    assert _elimination_kwargs(manager)["reason"] == EliminationReason[f"FAILED_{period}_INTRADAY_DRAWDOWN"]


def test_grow_ignores_the_starting_balance(manager):
    # 5.2% below the starting balance, but only 2.3% below the high-water mark
    assert _refresh(manager, GROW, _stats(0.948, eod_hwm=0.97)) == GROW
    manager._elimination_client.append_elimination_row.assert_not_called()


def test_grow_eliminates_past_5pct_from_the_high_water_mark(manager):
    # 5.5% below the high-water mark: within a subaccount's 8% in the pro challenge, past a standard miner's 5%
    _refresh(manager, GROW, _stats(1.0395, eod_hwm=1.10))
    assert _elimination_kwargs(manager)["reason"] == EliminationReason.FAILED_PRO_CHALLENGE_PERIOD_EOD_DRAWDOWN


def test_grow_eliminates_past_the_standard_daily_loss_limit(manager):
    _refresh(manager, GROW, _stats(1.10 * 0.969, day_open=1.10, eod_hwm=1.10))
    assert _elimination_kwargs(manager)["reason"] == EliminationReason.FAILED_PRO_CHALLENGE_PERIOD_INTRADAY_DRAWDOWN


@pytest.mark.parametrize("drawdown", (_stats(1.0395, eod_hwm=1.10), _stats(1.10 * 0.969, day_open=1.10, eod_hwm=1.10)),
                         ids=("5.5% below the high-water mark", "3.1% down today"))
def test_pro_funded_allows_what_grow_does_not(manager, drawdown):
    # Within PRO_FUNDED's 8% EOD and 5% daily loss limits
    assert _refresh(manager, MinerBucket.PRO_FUNDED, drawdown) == MinerBucket.PRO_FUNDED
    manager._elimination_client.append_elimination_row.assert_not_called()
