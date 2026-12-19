import functools
import json

from vali_objects.enums.miner_bucket_enum import MinerBucket
from vali_objects.enums.miner_asset_class_enum import MinerAssetClass
from vali_objects.enums.order_type_enum import OrderType
from vali_objects.miner_account.miner_account_manager import MinerAccount
from vali_objects.vali_config import ValiConfig
from vali_objects.trade_pair import ExposureGroup, StandardLeverageGroup, TradePair, TradePairCategory
from vali_objects.vali_dataclasses.position import Position
from shared_objects.log import logger


def get_order_leverage_bounds() -> tuple[float, float]:
    return ValiConfig.ORDER_MIN_LEVERAGE, ValiConfig.ORDER_MAX_LEVERAGE


def get_position_leverage_bounds(trade_pair: TradePair) -> tuple[float, float]:
    return trade_pair.min_leverage, trade_pair.max_leverage


def get_legacy_leverage_tier(miner_bucket, account_size: float) -> int:
    """Return legacy leverage tier (1-4) for HL-linked subaccounts and regular miners.

    Pro accounts do not use this: their table is flat (see get_pro_positional_leverage).

      Tier 1: any subaccount challenge bucket (any size)
      Tier 2: account_size < $200K
      Tier 3: $200K <= account_size < $1M
      Tier 4: account_size >= $1M
    """
    if miner_bucket and miner_bucket.is_subaccount_challenge:
        return 1
    if account_size >= ValiConfig.LEVERAGE_TIER4_MIN_ACCOUNT_SIZE:
        return 4
    if account_size >= ValiConfig.LEVERAGE_TIER3_MIN_ACCOUNT_SIZE:
        return 3
    return 2


def get_legacy_portfolio_caps(
    subaccount_asset_class: MinerAssetClass,
    miner_bucket: MinerBucket,
    account_size: float,
    trade_pair_category: TradePairCategory,
) -> tuple[float, float]:
    """Return (per_class_cap_multiplier, overall_cap_multiplier) for the legacy subaccount tier curve.

    For multi-class subaccounts (HL_ALL, ALL_MARKETS), the two
    values differ:
      - per_class_cap_multiplier limits exposure within `trade_pair_category`
      - overall_cap_multiplier limits total subaccount exposure across all classes; this
        is designed to be strictly tighter than the sum of per-class caps

    For single-class subaccounts, both return values equal the same per-class multiplier so
    the caller's overall-cap check is a no-op (it can apply the same two-gate logic blindly).

    Multipliers are returned, not USD amounts; the caller multiplies by balance to get the cap.
    Takes primitives (not a MinerAccount object) so it can be called from the order-entry path
    where the account is materialized as an RPC dict, not the live MinerAccount.
    """
    tier = get_legacy_leverage_tier(miner_bucket, account_size)
    per_class_cap = ValiConfig.LEGACY_TIER_PORTFOLIO_LEVERAGE_BY_CATEGORY[tier].get(trade_pair_category, 1.0)
    overall_cap = ValiConfig.LEGACY_TIER_PORTFOLIO_LEVERAGE_BY_ASSET_CLASS[tier].get(subaccount_asset_class, 1.0)
    return per_class_cap, overall_cap


def get_standard_leverage_group(trade_pair: TradePair) -> StandardLeverageGroup:
    """Row of the standard subaccount leverage tables this pair belongs to."""
    category = trade_pair.trade_pair_category
    if category == TradePairCategory.CRYPTO:
        if trade_pair.base in ValiConfig.STANDARD_CRYPTO_MAJOR_COINS:
            return StandardLeverageGroup.CRYPTO_MAJORS
        if trade_pair.base in ValiConfig.STANDARD_CRYPTO_SOL_XRP_DOGE_COINS:
            return StandardLeverageGroup.CRYPTO_SOL_XRP_DOGE
        return StandardLeverageGroup.CRYPTO_OTHER
    if category == TradePairCategory.FOREX:
        if trade_pair.trade_pair_id in ValiConfig.STANDARD_FX_TOP_IDS:
            return StandardLeverageGroup.FX_TOP
        if trade_pair.trade_pair_id in ValiConfig.STANDARD_FX_NZD_CROSS_IDS:
            return StandardLeverageGroup.FX_NZD_CROSSES
        return StandardLeverageGroup.FX
    if category == TradePairCategory.INDICES:
        if trade_pair.trade_pair_id in ValiConfig.STANDARD_INDEX_OTHER_IDS:
            return StandardLeverageGroup.INDICES_OTHER
        return StandardLeverageGroup.INDICES_US
    if category == TradePairCategory.COMMODITIES:
        if trade_pair.trade_pair_id in ValiConfig.STANDARD_COMMODITY_OTHER_IDS:
            return StandardLeverageGroup.COMMODITIES_OTHER
        return StandardLeverageGroup.COMMODITIES
    if category == TradePairCategory.EQUITIES:
        return StandardLeverageGroup.EQUITIES
    raise ValueError(f"No standard leverage group for {trade_pair.trade_pair_id}")


@functools.lru_cache(maxsize=1)
def _risk_weights() -> dict[str, float]:
    # A bad file must never fail a fill: every pair then weighs 0
    try:
        with open(ValiConfig.RISK_WEIGHTS_FILE) as f:
            return {pair_id: float(weight) for pair_id, weight in json.load(f).items()}
    except Exception as e:
        logger.error(f"Unreadable risk weights file {ValiConfig.RISK_WEIGHTS_FILE}, every risk weight is 0: {e}")
        return {}


def get_risk_weight(trade_pair: TradePair) -> float:
    """Share of a position's value in this pair that counts in the account's risk score."""
    return _risk_weights().get(trade_pair.trade_pair_id, 0.0)


def get_standard_positional_leverage(tier: int, trade_pair: TradePair) -> float:
    """Per-pair positional leverage for a standard subaccount at `tier` (1 to 3). Tier 0 has no
    row: see get_standard_account_positional_leverage."""
    group = get_standard_leverage_group(trade_pair)
    return ValiConfig.STANDARD_POSITIONAL_LEVERAGE_BY_TIER[tier][group]


def get_standard_class_leverage(tier: int, trade_pair_category: TradePairCategory) -> float:
    """Per-asset-class exposure cap for a standard subaccount at `tier`."""
    return ValiConfig.STANDARD_CLASS_LEVERAGE_BY_TIER[tier][trade_pair_category]


def get_standard_portfolio_leverage(tier: int, asset_class: MinerAssetClass) -> float:
    """Overall portfolio cap for a standard subaccount at `tier`, keyed by its own asset_class.
    An asset class with no row falls back to 1.0, like the legacy table."""
    return ValiConfig.STANDARD_PORTFOLIO_LEVERAGE_BY_TIER[tier].get(asset_class, 1.0)


# Tier 0: a standard subaccount created before tiers existed. Every limit is the higher of the
# legacy curve value it already had (at its own legacy tier) and Base, so the rollout lowers nothing.

def get_grandfathered_positional_leverage(legacy_tier: int, trade_pair: TradePair) -> float:
    return max(get_legacy_tier_positional_leverage(legacy_tier, trade_pair),
               get_standard_positional_leverage(ValiConfig.STANDARD_LEVERAGE_TIER_BASE, trade_pair))


def get_grandfathered_class_leverage(legacy_tier: int, trade_pair_category: TradePairCategory) -> float:
    return max(ValiConfig.LEGACY_TIER_PORTFOLIO_LEVERAGE_BY_CATEGORY[legacy_tier].get(trade_pair_category, 1.0),
               get_standard_class_leverage(ValiConfig.STANDARD_LEVERAGE_TIER_BASE, trade_pair_category))


def get_grandfathered_portfolio_leverage(legacy_tier: int, asset_class: MinerAssetClass) -> float:
    return max(ValiConfig.LEGACY_TIER_PORTFOLIO_LEVERAGE_BY_ASSET_CLASS[legacy_tier].get(asset_class, 1.0),
               get_standard_portfolio_leverage(ValiConfig.STANDARD_LEVERAGE_TIER_BASE, asset_class))


def get_pro_positional_leverage(trade_pair: TradePair) -> float:
    """Per-pair positional leverage for a pro account, as a multiple of balance.

    Pro accounts have no tier dimension: the table is flat. A pro-tradable pair the tables do
    not name falls back to PRO_DEFAULT_POSITIONAL_LEVERAGE.
    """
    category = trade_pair.trade_pair_category
    default = ValiConfig.PRO_DEFAULT_POSITIONAL_LEVERAGE
    if category == TradePairCategory.CRYPTO:
        return ValiConfig.PRO_CRYPTO_POSITIONAL_LEVERAGE.get(trade_pair.base, default)
    if category == TradePairCategory.FOREX:
        if trade_pair.trade_pair_id in ValiConfig.STANDARD_FX_TOP_IDS:
            return ValiConfig.PRO_FX_TOP_POSITIONAL_LEVERAGE
        if trade_pair.trade_pair_id in ValiConfig.STANDARD_FX_NZD_CROSS_IDS:
            return ValiConfig.PRO_FX_NZD_CROSS_POSITIONAL_LEVERAGE
        return ValiConfig.PRO_FX_POSITIONAL_LEVERAGE
    if category == TradePairCategory.EQUITIES:
        return ValiConfig.PRO_EQUITIES_POSITIONAL_LEVERAGE
    if category == TradePairCategory.COMMODITIES:
        return ValiConfig.PRO_COMMODITY_POSITIONAL_LEVERAGE.get(trade_pair.trade_pair_id, default)
    if category == TradePairCategory.INDICES:
        return ValiConfig.PRO_INDEX_POSITIONAL_LEVERAGE.get(trade_pair.trade_pair_id, default)
    return default


def get_pro_class_leverage(trade_pair_category: TradePairCategory) -> float:
    """Per-asset-class exposure cap for a pro account. Falls back to 1.0, like the legacy table."""
    return ValiConfig.PRO_CLASS_LEVERAGE.get(trade_pair_category, 1.0)


def is_pro_leveraged(account: MinerAccount) -> bool:
    """True when the account's limits come from the flat pro tables.

    PRO_CHALLENGE_TRANSITION is excluded (it is not is_pro): it still trades the standard
    account, so it keeps the standard curve.
    """
    return bool(account.miner_bucket and account.miner_bucket.is_pro)


def is_standard_tiered(account: MinerAccount) -> bool:
    """True when the account's limits come from the standard tier tables: any non-HL, non-pro
    subaccount. Pro accounts use the flat pro tables; HL-linked subaccounts and regular miners
    use the legacy curve.
    A subaccount whose leverage_tier is still None trades tier 0 (see get_grandfathered_*)."""
    if account.is_hl_linked:
        return False
    if account.miner_bucket and account.miner_bucket.is_pro:
        return False
    if account.leverage_tier is not None:
        return True
    return bool(account.miner_bucket and account.miner_bucket.is_subaccount)


def get_effective_leverage_tier(account: MinerAccount) -> int:
    """The standard tier the order path applies: the stored leverage_tier, or tier 0 for a
    subaccount created before tiers existed."""
    if account.leverage_tier is None:
        return ValiConfig.STANDARD_LEVERAGE_TIER_GRANDFATHERED
    return account.leverage_tier


def _legacy_tier_of(account: MinerAccount) -> int:
    return get_legacy_leverage_tier(account.miner_bucket, account.account_size)


def get_standard_account_positional_leverage(account: MinerAccount, trade_pair: TradePair) -> float:
    """Per-pair leverage for a standard-tiered account at its effective tier, tier 0 included."""
    tier = get_effective_leverage_tier(account)
    if tier == ValiConfig.STANDARD_LEVERAGE_TIER_GRANDFATHERED:
        return get_grandfathered_positional_leverage(_legacy_tier_of(account), trade_pair)
    return get_standard_positional_leverage(tier, trade_pair)


def get_standard_account_class_leverage(account: MinerAccount, trade_pair_category: TradePairCategory) -> float:
    tier = get_effective_leverage_tier(account)
    if tier == ValiConfig.STANDARD_LEVERAGE_TIER_GRANDFATHERED:
        return get_grandfathered_class_leverage(_legacy_tier_of(account), trade_pair_category)
    return get_standard_class_leverage(tier, trade_pair_category)


def get_standard_account_portfolio_leverage(account: MinerAccount) -> float:
    tier = get_effective_leverage_tier(account)
    if tier == ValiConfig.STANDARD_LEVERAGE_TIER_GRANDFATHERED:
        return get_grandfathered_portfolio_leverage(_legacy_tier_of(account), account.asset_class)
    return get_standard_portfolio_leverage(tier, account.asset_class)


def get_grandfathered_tier_key(legacy_tier: int) -> int:
    """Wire form of the tier 0 floor at one legacy tier: -1 to -4. Negative so it never collides
    with a stored tier; /trade-pairs publishes the floor rows under these keys, so a client keys
    them with the `tier` it already reads from /subaccounts/<hk>/limits."""
    return -legacy_tier


def get_standard_account_tier_key(account: MinerAccount) -> int:
    """The `tier` a standard-tiered account reports: its stored tier, or the negative key of its
    tier 0 floor."""
    tier = get_effective_leverage_tier(account)
    if tier == ValiConfig.STANDARD_LEVERAGE_TIER_GRANDFATHERED:
        return get_grandfathered_tier_key(_legacy_tier_of(account))
    return tier


def get_max_position_leverage(account: MinerAccount, trade_pair: TradePair) -> float:
    """Per-pair positional leverage cap the order path applies to this account, on whichever
    curve it is on. Regular miners are bound by the pair's own max_leverage."""
    if is_pro_leveraged(account):
        return get_pro_positional_leverage(trade_pair)
    if is_standard_tiered(account):
        return get_standard_account_positional_leverage(account, trade_pair)
    if account.miner_bucket and account.miner_bucket.is_subaccount:
        return get_legacy_tier_positional_leverage(_legacy_tier_of(account), trade_pair)
    return trade_pair.max_leverage


def get_per_class_leverage_cap(account: MinerAccount, trade_pair_category: TradePairCategory) -> float:
    """Per-asset-class exposure cap for a subaccount, on whichever curve it is on."""
    if is_pro_leveraged(account):
        return get_pro_class_leverage(trade_pair_category)
    if is_standard_tiered(account):
        return get_standard_account_class_leverage(account, trade_pair_category)
    per_class_cap, _ = get_legacy_portfolio_caps(
        account.asset_class, account.miner_bucket, account.account_size, trade_pair_category,
    )
    return per_class_cap


def tier_change_lowers_a_limit(account: MinerAccount, new_tier: int) -> bool:
    """True when moving this subaccount to standard tier `new_tier` would lower any per-pair, class
    or portfolio limit the order path applies to it now. Only pairs its asset class can trade count."""
    pairs = [tp for tp in TradePair if account.asset_class.can_trade(tp)]
    if any(get_standard_positional_leverage(new_tier, tp) < get_max_position_leverage(account, tp) for tp in pairs):
        return True
    categories = {tp.trade_pair_category for tp in pairs}
    if any(get_standard_class_leverage(new_tier, cat) < get_per_class_leverage_cap(account, cat) for cat in categories):
        return True
    return get_standard_portfolio_leverage(new_tier, account.asset_class) < account.multiplier


# Correlation group key prefixes. Groups span trade pair categories (the US index group holds both
# INDICES perps and EQUITIES ETFs), so keys are namespaced strings rather than a single enum.
_CURRENCY_GROUP_PREFIX = "currency"
_SECTOR_GROUP_PREFIX = "sector"
_US_INDEX_GROUP = "index:us"


def get_correlation_legs(trade_pair: TradePair) -> tuple[tuple[str, float], ...]:
    """Return the (group_key, direction) legs a LONG position in `trade_pair` contributes to.

    A long EURUSD is long EUR and short USD, so it returns both legs with opposite directions.
    Equities contribute a single sector leg, index pairs and broad US ETFs a single index leg.
    Pairs in no group return an empty tuple.
    """
    if trade_pair.trade_pair_id in ValiConfig.PRO_US_INDEX_TRADE_PAIR_IDS:
        return ((_US_INDEX_GROUP, 1.0),)

    if trade_pair.is_forex:
        legs = []
        for currency, direction in ((trade_pair.base, 1.0), (trade_pair.quote, -1.0)):
            if currency in ValiConfig.PRO_CURRENCY_EXPOSURE_LIMITS:
                legs.append((f"{_CURRENCY_GROUP_PREFIX}:{currency}", direction))
        return tuple(legs)

    exposure_group = trade_pair.exposure_group
    if exposure_group is not None:
        return ((f"{_SECTOR_GROUP_PREFIX}:{exposure_group.value}", 1.0),)

    return ()


def get_correlation_group_limit(group_key: str) -> float:
    """Per-side (gross long or gross short) exposure limit for a group, as a multiple of balance."""
    prefix, _, name = group_key.partition(":")
    if prefix == _CURRENCY_GROUP_PREFIX:
        return ValiConfig.PRO_CURRENCY_EXPOSURE_LIMITS[name]
    if prefix == _SECTOR_GROUP_PREFIX:
        return ValiConfig.PRO_SECTOR_EXPOSURE_LIMIT
    return ValiConfig.PRO_US_INDEX_EXPOSURE_LIMIT


def get_all_correlation_group_limits() -> dict[str, float]:
    """Every correlation group key `get_correlation_legs` can emit, with its per-side limit.

    Published so a client can render headroom for a group the account has no exposure in yet.
    """
    keys = [f"{_CURRENCY_GROUP_PREFIX}:{currency}" for currency in ValiConfig.PRO_CURRENCY_EXPOSURE_LIMITS]
    keys += [f"{_SECTOR_GROUP_PREFIX}:{group.value}" for group in ExposureGroup]
    keys.append(_US_INDEX_GROUP)
    return {key: get_correlation_group_limit(key) for key in keys}


def build_correlated_exposure_report(
    exposures: dict[str, tuple[float, float]], balance: float
) -> dict:
    """Published view of correlated exposure: per group, the limit, both gross sides, and room.

    Room matches what `get_max_correlated_order_size` allows, so the number a client renders is
    the number the order path enforces. Only groups carrying exposure appear; the rest are at
    full room, which a client fills from `get_all_correlation_group_limits`.
    """
    groups = {}
    for group_key, (longs, shorts) in exposures.items():
        limit = get_correlation_group_limit(group_key)
        limit_usd = limit * balance
        groups[group_key] = {
            "limit_multiplier": limit,
            "limit_usd": limit_usd,
            "gross_long_usd": longs,
            "gross_short_usd": shorts,
            "long_room_usd": max(0.0, limit_usd - longs),
            "short_room_usd": max(0.0, limit_usd - shorts),
        }
    return {
        "basis": "gross_per_side",
        "denominator": "balance",
        "balance": balance,
        "groups": groups,
    }


def compute_correlated_exposures(open_positions: list[Position]) -> dict[str, tuple[float, float]]:
    """Gross (long, short) USD exposure per correlation group across all open positions.

    Both sides are accumulated separately, as positive magnitudes, rather than netted against each
    other, so an offsetting position never frees up room for more of the opposite side.
    """
    exposures: dict[str, list[float]] = {}
    for position in open_positions:
        for group_key, direction in get_correlation_legs(position.trade_pair):
            contribution = direction * position.net_value
            sides = exposures.setdefault(group_key, [0.0, 0.0])
            if contribution >= 0:
                sides[0] += contribution
            else:
                sides[1] -= contribution
    return {group_key: (longs, shorts) for group_key, (longs, shorts) in exposures.items()}


def get_max_correlated_order_size(
    trade_pair: TradePair,
    exposures: dict[str, tuple[float, float]],
    balance: float,
    position_type: OrderType,
) -> tuple[float, str | None]:
    """Return (max_usd_value, binding_group_label) allowed by correlated-exposure limits.
    Assumes order is an open or increase.

    `exposures` is gross (long, short) per group, as tracked on the account or returned by
    compute_correlated_exposures. Every group caps its gross long and gross short exposure
    separately, so a group may carry up to `limit x balance` in each direction at once and
    filling one side never frees room on the other.
    """

    side_sign = 1.0 if position_type ==OrderType.LONG else -1.0
    legs = get_correlation_legs(trade_pair)
    if not legs:
        return float("inf"), None

    max_value, binding_group = float("inf"), None
    for group_key, direction in legs:
        limit = get_correlation_group_limit(group_key)
        longs, shorts = exposures.get(group_key, (0.0, 0.0))
        used = longs if direction * side_sign > 0 else shorts
        room = limit * balance - used
        if room < max_value:
            max_value, binding_group = room, f"{group_key} exposure cap {limit}x"

    return max(0.0, max_value), binding_group


def get_max_order_size(
    account: MinerAccount,
    position: Position,
) -> tuple[float, str]:
    """Return (max_usd_value, binding_cap_label) for this position.

    Computes remaining room as min across all applicable caps:
      - per_pair_room:   max position size for this pair minus current exposure  (buys only)
      - per_class_room:  per-asset-class portfolio cap minus class exposure  (subaccounts, buys)
      - overall_room:    overall portfolio cap minus total exposure           (subaccounts, buys)
      - correlated_room: per-side gross exposure cap across correlated pairs  (pro accounts, buys)

    Every room is measured against state stored on the account, so the number returned here is
    the number a client sees published on the same fields.

    Pro accounts take per-pair and per-class caps from the flat pro tables (see
    is_pro_leveraged); standard subaccounts from the standard tier tables (see
    is_standard_tiered); HL-linked and regular accounts use the legacy curve.
    """
    trade_pair = position.trade_pair
    pro_leveraged = is_pro_leveraged(account)
    max_position_leverage = get_max_position_leverage(account, trade_pair)

    per_pair_room = account.balance * max_position_leverage - abs(position.net_value)
    portfolio_room = account.buying_power
    limits = [
        (per_pair_room,  f"per pair cap {max_position_leverage}x"),
        (portfolio_room, f"overall portfolio cap {account.multiplier}x"),
    ]

    if account.miner_bucket and account.miner_bucket.is_subaccount:
        if not account.asset_class:
            raise ValueError("asset_class must be selected for trading")
        per_class_cap = get_per_class_leverage_cap(account, trade_pair.trade_pair_category)
        per_class_used = account.capital_used_by_class.get(trade_pair.trade_pair_category, 0.0)
        per_class_room = account.balance * per_class_cap - per_class_used
        limits.append((per_class_room, f"per class cap {trade_pair.trade_pair_category.value} {per_class_cap}x"))

    if pro_leveraged:
        exposures = {k: (v[0], v[1]) for k, v in account.correlated_exposure_by_group.items()}
        correlated_room, correlated_label = get_max_correlated_order_size(
            trade_pair, exposures, account.balance, position.position_type
        )
        if correlated_label:
            limits.append((correlated_room, correlated_label))

    max_value, binding_cap = min(limits, key=lambda x: x[0])


    transaction_fee_rate = trade_pair.transaction_fee_rate()
    if max_value * (1 + transaction_fee_rate * account.multiplier) > account.buying_power:
        max_value = max_value / (1 + transaction_fee_rate * account.multiplier)

    return max(0.0, max_value), binding_cap


def get_legacy_tier_positional_leverage(tier: int, trade_pair: TradePair) -> float:
    """Per-pair positional leverage for the legacy subaccount tier curve.

    Linear scaling: pair.subaccount_tier_base_leverage * tier (tier ∈ {1, 2, 3, 4} maps to 1x-4x base).
    """
    return trade_pair.subaccount_tier_base_leverage * tier
