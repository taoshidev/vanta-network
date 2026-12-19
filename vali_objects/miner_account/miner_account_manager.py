"""
MinerAccountManager - Manages per-miner account state and account size tracking.

This manager is the source of truth for miner account state including:
- Account size (via CollateralRecord tracking)
- Asset class selection (MinerAccount.asset_class)
- balance-based buying power model (balance = account_size + total_realized_pnl,
  buying_power = balance * multiplier - capital_used)
- Margin loans (equities only)
- Disk persistence of account sizes

This module contains ALL account size functionality, previously split across
ValidatorContractManager. The contract manager now delegates to this module.
"""
import os
import threading
import time
from dataclasses import dataclass, field, replace
from datetime import timezone, datetime, timedelta
from typing import Dict, Optional, List, Any, Tuple

import template.protocol
from entity_management.entity_utils import is_synthetic_hotkey, parse_synthetic_hotkey
from time_util.time_util import TimeUtil
from vali_objects.vali_config import TradePairCategory, ValiConfig, RPCConnectionMode
from vali_objects.enums.miner_asset_class_enum import MinerAssetClass
from vali_objects.miner_account.account_size_lock import AccountSizeLock
from vali_objects.miner_account.account_snapshot import AccountSnapshot
from vali_objects.miner_account.markout import (MARKOUT_ALERT_NAMES, MARKOUT_ALERT_RETRIES, MARKOUT_ALERT_RETRY_S,
                                                MARKOUT_INTERVAL_S, MARKOUT_SAVE_INTERVAL_MS, MID_LOOKBACKS_MS,
                                                MarkoutTracker, last_mid)
from vali_objects.miner_account.speed_bump import SpeedBump
from vali_objects.miner_account.standard_miner import END_FIELDS, StandardMinerAccount
from vali_objects.utils.vali_bkp_utils import ValiBkpUtils
from vali_objects.utils.vali_utils import ValiUtils
from vali_objects.exceptions.signal_exception import SignalException
from vali_objects.enums.miner_bucket_enum import EXISTING_RULES_BUCKETS, MinerBucket
from vali_objects.enums.order_type_enum import OrderType
from vali_objects.vali_dataclasses.position import Position
from vali_objects.validator_broadcast_base import ValidatorBroadcastBase
from shared_objects.log import logger


# ==================== Data Classes ====================


class CollateralRecord:
    """Record of a collateral/account size update at a specific timestamp."""

    def __init__(self, account_size: float, account_size_theta: float, update_time_ms: int, is_first_record: bool = False):
        self.account_size = account_size
        self.account_size_theta = account_size_theta
        self.update_time_ms = update_time_ms
        self.valid_date_timestamp = CollateralRecord.valid_from_ms(update_time_ms, is_first_record)

    @staticmethod
    def valid_from_ms(update_time_ms: int, is_first_record: bool = False) -> int:
        """Returns timestamp of start of next day (00:00:00 UTC) when this record is valid"""
        dt = datetime.fromtimestamp(update_time_ms / 1000, tz=timezone.utc)
        start_of_day = dt.replace(hour=0, minute=0, second=0, microsecond=0)
        if is_first_record:
            # First record: valid immediately from start of current day
            return int(start_of_day.timestamp() * 1000)
        else:
            # Subsequent records: valid from start of next day
            start_of_next_day = start_of_day + timedelta(days=1)
            return int(start_of_next_day.timestamp() * 1000)

    @property
    def valid_date_str(self) -> str:
        """Returns YYYY-MM-DD format for easy reading"""
        return TimeUtil.millis_to_short_date_str(self.valid_date_timestamp)

    def __repr__(self):
        """String representation"""
        return str(vars(self))



@dataclass
class MinerAccount:
    """Per-miner account state. Unified source of truth for account data."""
    miner_hotkey: str
    total_realized_pnl: float = 0.0     # Cumulative realized PNL from closed trades
    capital_used: float = 0.0            # Total leveraged USD value of open positions
    total_borrowed_amount: float = 0.0   # Total margin loans outstanding (equities only)
    total_fees_paid: float = 0.0         # Cumulative fees paid (transaction, funding, interest, ...)
    total_dividend_income: float = 0.0   # Net dividend income
    asset_class: Optional[MinerAssetClass] = None  # CRYPTO, FOREX, EQUITIES, COMMODITIES, HL_ALL
    collateral_records: List[CollateralRecord] = None  # Historical CollateralRecords (List[CollateralRecord])
    miner_bucket: Optional[MinerBucket] = None  # Pushed by ChallengePeriodManager
    hl_address: Optional[str] = None            # Set for HS subaccounts; None for VT
    leverage_tier: Optional[int] = None         # Standard subaccount tier 1 to 3; None = tier 0 (pre-tier floor) for standard subaccounts, unused by HL and pro
    max_return: float = 1.0  # High water mark for portfolio return
    unrealized_pnl: float = 0.0  # Current unrealized PNL from open positions
    # Per-asset-class breakdown of capital_used. Required by multi-class subaccounts
    # (HL_ALL) for per-class portfolio cap enforcement. Empty for older checkpoints;
    # lazy-backfilled on next rebuild_account_state_from_positions call.
    capital_used_by_class: Dict[TradePairCategory, float] = field(default_factory=dict)
    correlated_exposure_by_group: Dict[str, List[float]] = field(default_factory=dict)
    risk_capital_used: float = 0.0  # open entry value, each pair at its risk weight
    daily_open_snapshot: Optional[AccountSnapshot] = None
    standard_account: Optional[StandardMinerAccount] = None
    size_lock: Optional[AccountSizeLock] = None  # a miner on the existing rules, from the lock start on
    peak_leverage_use: float = 0.0  # the highest leverage_use() after a fill or a fee since the account was last reset
    peak_risk_leverage: float = 0.0  # the highest risk_leverage() after an opening fill since the account was last reset
    speed_bump: Optional[SpeedBump] = None  # while on, every request is held before it is processed; None = never set
    display_name: Optional[str] = None  # shown on the dashboard in place of the hotkey; None = never set or cleared

    def __post_init__(self):
        """Initialize collateral_records to empty list if None."""
        if self.collateral_records is None:
            self.collateral_records = []

    @property
    def balance(self) -> float:
        """Current balance = account_size + total_realized_pnl + total_dividend_income - total_fees_paid."""
        return self.get_account_size() + self.total_realized_pnl + self.total_dividend_income - self.total_fees_paid

    @property
    def equity(self) -> float:
        """Current equity = balance + unrealized_pnl"""
        return self.balance + self.unrealized_pnl

    @property
    def speed_bump_on(self) -> bool:
        return self.speed_bump is not None and self.speed_bump.on

    @property
    def is_hl_linked(self) -> bool:
        # HL_ALL is only ever assigned to HL-linked subaccounts; it guards accounts that predate hl_address
        return bool(self.hl_address) or self.asset_class == MinerAssetClass.HL_ALL

    @property
    def buying_power(self) -> float:
        """Available buying power"""
        if self.asset_class == MinerAssetClass.EQUITIES:
            # balance - cash used
            return (self.balance - (self.capital_used - self.total_borrowed_amount)) * self.multiplier
        else:
            return self.balance * self.multiplier - self.capital_used

    @property
    def multiplier(self) -> float:
        """Subaccount-wide portfolio cap multiplier used by `buying_power`.

        Pro accounts read the flat PRO_PORTFOLIO_LEVERAGE; standard subaccounts read
        STANDARD_PORTFOLIO_LEVERAGE_BY_TIER at their effective tier (tier 0, a pre-tier account,
        is max(legacy, Base)); everyone else reads
        LEGACY_TIER_PORTFOLIO_LEVERAGE_BY_ASSET_CLASS[tier][asset_class]. For multi-class
        subaccounts (HL_ALL, ALL_MARKETS) this is the cross-class overall ceiling; per-class
        sub-caps are enforced separately at order entry.
        """
        if not self.asset_class:
            return 1

        from vali_objects.utils.leverage_utils import (
            get_legacy_leverage_tier,
            get_standard_account_portfolio_leverage,
            is_pro_leveraged,
            is_standard_tiered,
        )
        if is_pro_leveraged(self):
            return ValiConfig.PRO_PORTFOLIO_LEVERAGE
        if is_standard_tiered(self):
            return get_standard_account_portfolio_leverage(self)
        tier = get_legacy_leverage_tier(self.miner_bucket, self.get_account_size())
        return ValiConfig.LEGACY_TIER_PORTFOLIO_LEVERAGE_BY_ASSET_CLASS[tier].get(self.asset_class, 1.0)

    def leverage_use(self) -> float:
        """The share of its leverage limits the account uses: the larger of its open positions' entry value over the
        portfolio cap and its highest asset class's over that class's cap, each as a multiple of the balance."""
        from vali_objects.utils.leverage_utils import get_per_class_leverage_cap
        balance = self.balance
        if balance <= 0:
            return 0.0
        uses = [self.capital_used / (balance * self.multiplier)] if self.multiplier > 0 else []
        for category, used in self.capital_used_by_class.items():
            cap = get_per_class_leverage_cap(self, category)
            if cap > 0:
                uses.append(used / (balance * cap))
        return max(uses, default=0.0)

    def risk_leverage(self) -> float:
        """Its open positions' entry value, each at its pair's risk weight, as a multiple of the balance.
        Long and short both count."""
        balance = self.balance
        if balance <= 0:
            return 0.0
        return self.risk_capital_used / balance

    def leverage_limits(self) -> dict:
        """Which leverage curve this account trades on, and where it sits on it.

        `leverage_tier` alone is not enough for a client to size an order: it is the standard
        tier and is None for every account off the standard curve (pro, HL-linked, regular
        miners). This resolves the curve and the effective tier the order path actually applies,
        so a client can pick the matching table out of /trade-pairs.

        `tier` is None on the pro curve, which is flat and has no tier dimension. It is negative
        (-1 to -4, minus the legacy tier) for a standard subaccount with no stored leverage_tier:
        its caps are max(legacy, Base) and /trade-pairs publishes those rows under the same key.
        """
        from vali_objects.utils.leverage_utils import (
            get_legacy_leverage_tier,
            get_standard_account_tier_key,
            is_pro_leveraged,
            is_standard_tiered,
        )
        pro = is_pro_leveraged(self)
        standard = is_standard_tiered(self)
        if pro:
            tier_curve, tier = "pro", None
        elif standard:
            tier_curve, tier = "standard", get_standard_account_tier_key(self)
        else:
            tier_curve, tier = "legacy", get_legacy_leverage_tier(self.miner_bucket, self.get_account_size())
        return {
            "is_pro": pro,
            "tier_curve": tier_curve,
            "tier": tier,
            "portfolio_multiplier": self.multiplier,
        }

    @property
    def account_size(self) -> float:
        return self.get_account_size()

    def add_collateral_record(self, record: 'CollateralRecord'):
        """Add a new collateral record. Account size flows through balance property."""
        self.collateral_records.append(record)

    def get_account_size(self, timestamp_ms: Optional[int] = None) -> float:
        """The account size: a standard miner's from its record, a locked one's from its lock (from the lock time on),
        otherwise from the collateral record valid at the timestamp (the latest when None; MIN_CAPITAL without one)."""
        if self.standard_account is not None:
            return self.standard_account.size_traded
        if self.size_lock is not None and (timestamp_ms is None or timestamp_ms >= self.size_lock.locked_ms):
            return self.size_lock.account_size
        return self.collateral_account_size(timestamp_ms)

    def size_lock_now(self, now_ms: int) -> AccountSizeLock:
        """The lock of the size in force now: the latest collateral record's, as orders are sized."""
        theta = self.collateral_records[-1].account_size_theta if self.collateral_records else 0.0
        return AccountSizeLock.from_collateral(theta, now_ms)

    def collateral_account_size(self, timestamp_ms: Optional[int] = None) -> float:
        """The size the collateral alone gives, lock or not: what the minimum collateral rule measures."""
        if not self.collateral_records:
            return ValiConfig.MIN_CAPITAL

        if is_synthetic_hotkey(self.miner_hotkey):
            return self.collateral_records[-1].account_size

        if timestamp_ms is None:
            theta = min(self.collateral_records[-1].account_size_theta, ValiConfig.MAX_COLLATERAL_BALANCE_THETA)
            return max(theta * ValiConfig.COST_PER_THETA, ValiConfig.MIN_CAPITAL)

        # Get start of the requested day
        start_of_day_ms = int(
            datetime.fromtimestamp(timestamp_ms / 1000, tz=timezone.utc)
            .replace(hour=0, minute=0, second=0, microsecond=0)
            .timestamp() * 1000
        )

        # Iterate in reversed order, return first record valid for or before the requested day
        for record in reversed(self.collateral_records):
            if record.valid_date_timestamp <= start_of_day_ms:
                theta = min(record.account_size_theta, ValiConfig.MAX_COLLATERAL_BALANCE_THETA)
                return max(theta * ValiConfig.COST_PER_THETA, ValiConfig.MIN_CAPITAL)

        # No valid record for the timestamp, return MIN_CAPITAL
        return ValiConfig.MIN_CAPITAL

    def reset_account_fields(self):
        self.total_realized_pnl = 0
        self.capital_used = 0
        self.total_borrowed_amount = 0
        self.total_fees_paid = 0
        self.total_dividend_income = 0
        self.unrealized_pnl = 0.0
        self.capital_used_by_class = {}
        self.correlated_exposure_by_group = {}
        self.risk_capital_used = 0.0

    def to_dict(self, include_collateral_records: bool = False) -> dict:
        """
        Convert MinerAccount to dictionary representation.

        Args:
            include_collateral_records: If True, include full collateral records history

        Returns:
            dict with account data
        """
        result = {
            'miner_hotkey': self.miner_hotkey,
            'account_size': self.get_account_size(),
            'total_realized_pnl': self.total_realized_pnl,
            'capital_used': self.capital_used,
            'balance': self.balance,
            'buying_power': self.buying_power,
            'asset_class': self.asset_class.value if self.asset_class else None,
            'total_borrowed_amount': self.total_borrowed_amount,
            'total_fees_paid': self.total_fees_paid,
            'total_dividend_income': self.total_dividend_income,
            'miner_bucket': self.miner_bucket.value if self.miner_bucket else None,
            'hl_address': self.hl_address,
            'leverage_tier': self.leverage_tier,
            'max_return': self.max_return,
            'peak_leverage_use': self.peak_leverage_use,
            'peak_risk_leverage': self.peak_risk_leverage,
            'unrealized_pnl': self.unrealized_pnl,
            'equity': self.equity,
            # JSON keys must be str; convert TradePairCategory enum to its .value
            'capital_used_by_class': {cat.value: amt for cat, amt in self.capital_used_by_class.items()},
            'correlated_exposure_by_group': {k: list(v) for k, v in self.correlated_exposure_by_group.items()},
            'risk_capital_used': self.risk_capital_used,
            'daily_open_snapshot': self.daily_open_snapshot.to_dict() if self.daily_open_snapshot else None,
            'standard_account': self.standard_account.to_dict() if self.standard_account else None,
            'size_lock': self.size_lock.to_dict() if self.size_lock else None,
            'speed_bump': self.speed_bump.to_dict() if self.speed_bump else None,
            'display_name': self.display_name,
        }

        if include_collateral_records:
            result['collateral_records'] = [vars(record) for record in self.collateral_records]

        return result

    def to_dashboard(self) -> dict:
        return {
            'account_size': self.get_account_size(),
            'total_realized_pnl': self.total_realized_pnl,
            'capital_used': self.capital_used,
            'balance': self.balance,
            'total_borrowed_amount': self.total_borrowed_amount,
            'total_fees_paid': self.total_fees_paid,
            'buying_power': self.buying_power,
            'max_return': self.max_return,
            'peak_leverage_use': self.peak_leverage_use,
            'peak_risk_leverage': self.peak_risk_leverage,
            'unrealized_pnl': self.unrealized_pnl,
            'equity': self.equity,
            'capital_used_by_class': {cat.value: amt for cat, amt in self.capital_used_by_class.items()},
            'correlated_exposure_by_group': {k: list(v) for k, v in self.correlated_exposure_by_group.items()},
            'leverage_tier': self.leverage_tier,
            'standard_account': self.standard_account.to_dict() if self.standard_account else None,
            'size_lock': self.size_lock.to_dict() if self.size_lock else None,
            'speed_bump': self.speed_bump_on,
            'display_name': self.display_name,
            **self.leverage_limits(),
        }


# ==================== Manager Implementation ====================


class MinerAccountManager(ValidatorBroadcastBase):
    """
    Manages all miner accounts and account size tracking.

    This is the unified source of truth for:
    - Account sizes (via CollateralRecord history in MinerAccount)
    - balance and buying power (derived from account_size + total_realized_pnl)
    - Capital used (leveraged value of open positions)
    - Margin loans (total_borrowed_amount, equities only)
    - Asset class selections (asset_class)
    - Disk persistence of account data

    The ValidatorContractManager delegates all account size operations here.
    """

    def __init__(
        self,
        running_unit_tests: bool = False,
        collateral_balance_getter=None,
        connection_mode: RPCConnectionMode = RPCConnectionMode.RPC,
        config=None,
        is_testnet: bool = False,
        validator_hotkey: str = None
    ):
        """
        Initialize the manager.

        Args:
            running_unit_tests: Whether running in test mode
            collateral_balance_getter: Callable to get collateral balance for a hotkey.
                                       Signature: (hotkey: str) -> Optional[float]
                                       Returns balance in theta tokens, or None.
            connection_mode: RPC or LOCAL mode for the broadcast base's clients
            config: Bittensor config (for ValidatorBroadcastBase)
            is_testnet: Whether running on testnet (for ValidatorBroadcastBase)
            validator_hotkey: Optional hotkey ss58 string for the wallet-less path (vanta-state).
                When set, ValidatorBroadcastBase uses it instead of loading a wallet.
        """
        # Initialize ValidatorBroadcastBase first
        super().__init__(
            running_unit_tests=running_unit_tests,
            is_testnet=is_testnet,
            config=config,
            connection_mode=connection_mode,
            validator_hotkey=validator_hotkey
        )

        self.running_unit_tests = running_unit_tests
        self.connection_mode = connection_mode

        # Unified MinerAccount storage - single source of truth
        self.accounts: Dict[str, MinerAccount] = {}
        # (cutoff block, hotkey -> registered after it), pushed by core after each metagraph sync
        self._registered_after_cutoff: tuple = (None, {})

        # Locking strategy - EAGER initialization (not lazy!)
        # Lock order: _accounts_lock, then _disk_lock. Never take _accounts_lock while holding
        # _disk_lock: the hourly snapshot once did (via accounts_dict) while process_fees held
        # _accounts_lock and waited for _disk_lock, and the deadlock froze every account RPC.
        # RLock allows same thread to acquire lock multiple times (needed for nested calls)
        self._accounts_lock = threading.RLock()
        # Serializes access to MINER_ACCOUNTS_FILE: the write in _save_accounts_to_disk and the
        # read-and-swap in _load_accounts_from_disk. Not re-entrant, and nothing run while holding
        # it may take _accounts_lock or save.
        self._disk_lock = threading.Lock()
        # _snapshot_seq numbers each snapshot cut for disk (guarded by _accounts_lock);
        # _persisted_seq is the number of the one on disk (guarded by _disk_lock)
        self._snapshot_seq = 0
        self._persisted_seq = 0

        # Initialize miner accounts file location
        self.MINER_ACCOUNTS_FILE = ValiBkpUtils.get_miner_account_sizes_file_location(
            running_unit_tests=running_unit_tests
        )
        self.LEGACY_ASSET_SELECTIONS_FILE = ValiBkpUtils.get_legacy_asset_selections_file_location(
            running_unit_tests=running_unit_tests
        )
        self.REGISTERED_AFTER_CUTOFF_FILE = ValiBkpUtils.get_registered_after_cutoff_file_location(
            running_unit_tests=running_unit_tests
        )
        self.MARKOUT_SCORES_FILE = ValiBkpUtils.get_markout_scores_file_location(running_unit_tests=running_unit_tests)
        self.MARKOUT_LOG_DIR = ValiBkpUtils.get_markout_log_dir(running_unit_tests=running_unit_tests)

        # The markout score (latency arbitrage), kept on the mothership alone between start_markouts and stop_markouts
        self._markouts: Optional[MarkoutTracker] = None
        self._markouts_stop: Optional[threading.Event] = None  # stops the scoring thread
        self._markout_slack = None  # where its alerts go
        self._live_price_client = None  # for the mid at a fill's horizon, made when first needed

        # Load from disk
        if self._load_accounts_from_disk():
            self._import_legacy_asset_selections()
        self._registered_after_cutoff = self._load_registered_after_cutoff()

    # ==================== Disk Persistence ====================

    def _load_accounts_from_disk(self) -> bool:
        """Load miner accounts from disk (at init and on re_init_account_sizes). Returns whether they were read; no
        file counts as read.

        Takes _accounts_lock then _disk_lock, the one lock order, and holds both from the read to
        the swap so no save can land in between.
        """
        try:
            with self._accounts_lock, self._disk_lock:
                accounts_data = ValiUtils.get_vali_json_file_dict(self.MINER_ACCOUNTS_FILE)
                accounts_data.pop("_cost_per_theta", None)  # ignore legacy field
                parsed_accounts = self._parse_accounts_dict(accounts_data)
                self.accounts.clear()
                self.accounts.update(parsed_accounts)
                # Memory matches the file again. A snapshot cut before this reload is older than
                # both and must not be written over them.
                self._persisted_seq = self._snapshot_seq

            logger.info(f"Loaded {len(self.accounts)} miner accounts from disk")
            return True
        except Exception as e:
            logger.warning(f"Failed to load miner accounts from disk: {e}")
            return False

    def _import_legacy_asset_selections(self) -> None:
        """One-time import of asset_selections.json, where the selections were kept before they moved onto the
        accounts. It wins over the accounts' own asset class, as it did then. Once the accounts are saved the file is
        renamed to *.bak, so it is never imported again; on any failure it stays, to be retried at the next start."""
        if not os.path.exists(self.LEGACY_ASSET_SELECTIONS_FILE):
            return
        try:
            selections = self._parse_asset_selections(
                ValiUtils.get_vali_json_file_dict(self.LEGACY_ASSET_SELECTIONS_FILE))
            with self._accounts_lock:
                for hotkey, asset_class in selections.items():
                    self.get_or_create(hotkey).asset_class = asset_class
                self._save_accounts_to_disk()
                saved = self._persisted_seq == self._snapshot_seq
            if not saved:
                logger.error("Imported the legacy asset selections but could not save the accounts; keeping the file")
                return
            os.replace(self.LEGACY_ASSET_SELECTIONS_FILE, f"{self.LEGACY_ASSET_SELECTIONS_FILE}.bak")
            logger.info(f"Imported {len(selections)} asset selections from {self.LEGACY_ASSET_SELECTIONS_FILE}")
        except Exception as e:
            logger.error(f"Failed to import the legacy asset selections: {e}")

    def re_init_account_sizes(self):
        """Public method to reload accounts from disk (useful for tests)"""
        self._load_accounts_from_disk()

    def _save_accounts_to_disk(self):
        """Write a snapshot of all accounts to MINER_ACCOUNTS_FILE.

        The snapshot is cut under _accounts_lock (in memory, no I/O) and written under _disk_lock
        alone, so nothing ever waits for _accounts_lock while holding _disk_lock. Most callers save
        from inside their own `with self._accounts_lock` block, which is the allowed order and only
        means the write runs with _accounts_lock still held; take_account_snapshot saves after
        leaving its block, so the hourly snapshot holds _accounts_lock for the cut alone.

        Savers can reach _disk_lock in the opposite order to the one they cut their snapshots in,
        so each snapshot is numbered and one older than the snapshot already on disk is dropped:
        the newer one was cut later and already holds its changes.
        """
        try:
            with self._accounts_lock:
                self._snapshot_seq += 1
                seq = self._snapshot_seq
                data_dict = self.accounts_dict()
            with self._disk_lock:
                if seq <= self._persisted_seq:
                    return
                ValiBkpUtils.write_file(self.MINER_ACCOUNTS_FILE, data_dict)
                self._persisted_seq = seq
        except Exception as e:
            logger.error(f"Failed to save miner accounts to disk: {e}")

    def accounts_dict(self, most_recent_only: bool = False) -> Dict[str, Any]:
        """Convert miner accounts to checkpoint format for backup/sync

        Args:
            most_recent_only: If True, only return the most recent collateral record for each miner

        Returns:
            Dictionary with hotkeys as keys and list of collateral records as values.
            Account-level fields are added to the last record in the list.
            If no collateral records exist, a single record with only account-level fields is saved.
        """
        with self._accounts_lock:
            json_dict = {}
            for hotkey, account in self.accounts.items():
                # Build list of collateral records
                if most_recent_only and account.collateral_records:
                    records = [account.collateral_records[-1]]
                else:
                    records = account.collateral_records

                records_list = [vars(record).copy() for record in records]
                records_list.append(account.to_dict(include_collateral_records=False))

                json_dict[hotkey] = records_list
            return json_dict

    @staticmethod
    def _parse_accounts_dict(data_dict: Dict[str, Any]) -> Dict[str, MinerAccount]:
        """Parse miner accounts from disk format back to MinerAccount objects.

        Format: {"hotkey": [list of CollateralRecord dicts]}
        Account-level fields (cash_balance, asset_class, total_borrowed_amount, total_fees_paid)
        are stored on the last record in the list.

        Args:
            data_dict: Dict of hotkey -> list of collateral record dicts
        """
        parsed_accounts = {}

        for hotkey, account_data in data_dict.items():
            try:
                if not isinstance(account_data, list):
                    continue

                records_list = account_data
                collateral_records = []

                # Extract account-level fields from the last record in the list
                if records_list and isinstance(records_list[-1], dict):
                    last_record = records_list[-1]
                    total_realized_pnl = last_record.get("total_realized_pnl")
                    capital_used = last_record.get("capital_used")
                    total_borrowed = last_record.get("total_borrowed_amount", 0.0)
                    total_fees_paid = last_record.get("total_fees_paid", 0.0)
                    total_dividend_income = last_record.get("total_dividend_income", 0.0)
                    asset_class_str = last_record.get("asset_class")
                    miner_bucket_str = last_record.get("miner_bucket")
                    hl_address = last_record.get("hl_address")
                    leverage_tier = last_record.get("leverage_tier")
                    max_return = last_record.get("max_return", 1.0)
                    peak_leverage_use = last_record.get("peak_leverage_use", 0.0)
                    peak_risk_leverage = last_record.get("peak_risk_leverage", 0.0)
                    risk_capital_used = last_record.get("risk_capital_used", 0.0)
                    unrealized_pnl = last_record.get("unrealized_pnl", 0.0)
                    capital_used_by_class_raw = last_record.get("capital_used_by_class", {})
                    correlated_exposure_raw = last_record.get("correlated_exposure_by_group", {})
                    daily_open_snapshot_raw = last_record.get("daily_open_snapshot")
                    standard_account_raw = last_record.get("standard_account")
                    size_lock_raw = last_record.get("size_lock")
                    speed_bump_raw = last_record.get("speed_bump")
                    display_name = last_record.get("display_name")
                else:
                    total_realized_pnl = None
                    capital_used = None
                    total_borrowed = 0.0
                    total_fees_paid = 0.0
                    total_dividend_income = 0.0
                    asset_class_str = None
                    miner_bucket_str = None
                    hl_address = None
                    leverage_tier = None
                    max_return = 1.0
                    peak_leverage_use = 0.0
                    peak_risk_leverage = 0.0
                    risk_capital_used = 0.0
                    unrealized_pnl = 0.0
                    capital_used_by_class_raw = {}
                    correlated_exposure_raw = {}
                    daily_open_snapshot_raw = None
                    standard_account_raw = None
                    size_lock_raw = None
                    speed_bump_raw = None
                    display_name = None

                # Deserialize capital_used_by_class: string keys → TradePairCategory enum.
                # Missing field (older checkpoint) → empty dict; will be lazy-backfilled by
                # the next rebuild_account_state_from_positions call.
                capital_used_by_class: Dict[TradePairCategory, float] = {}
                for cat_str, amount in (capital_used_by_class_raw or {}).items():
                    try:
                        capital_used_by_class[TradePairCategory(cat_str)] = float(amount)
                    except ValueError:
                        logger.warning(f"Unknown asset_class '{cat_str}' in capital_used_by_class for {hotkey}; skipping")

                # Same treatment for correlated exposure: group key → [gross_long, gross_short].
                correlated_exposure_by_group: Dict[str, List[float]] = {}
                for group_key, sides in (correlated_exposure_raw or {}).items():
                    try:
                        longs, shorts = sides
                        correlated_exposure_by_group[group_key] = [float(longs), float(shorts)]
                    except (TypeError, ValueError):
                        logger.warning(f"Malformed correlated exposure for group '{group_key}' on {hotkey}; skipping")

                # Parse collateral records
                for record_data in records_list:
                    if isinstance(record_data, dict) and "account_size" in record_data and "update_time_ms" in record_data:
                        record = CollateralRecord(
                            record_data["account_size"],
                            record_data.get("account_size_theta", 0),
                            record_data["update_time_ms"]
                        )
                        collateral_records.append(record)

                # Get account_size from collateral records, or fall back to cash_balance, or MIN_CAPITAL
                if collateral_records:
                    account_size = collateral_records[-1].account_size
                else:
                    account_size = ValiConfig.MIN_CAPITAL

                asset_class = None
                if asset_class_str:
                    try:
                        asset_class = MinerAssetClass(asset_class_str)
                    except ValueError:
                        logger.warning(f"Unknown asset_class '{asset_class_str}' for {hotkey}")

                # Parse miner_bucket from disk (None for legacy data, filled on first CP refresh)
                miner_bucket = None
                if miner_bucket_str:
                    try:
                        miner_bucket = MinerBucket(miner_bucket_str)
                    except ValueError:
                        logger.warning(f"Unknown miner_bucket '{miner_bucket_str}' for {hotkey}")

                daily_open_snapshot = None
                if daily_open_snapshot_raw:
                    try:
                        daily_open_snapshot = AccountSnapshot.from_dict(daily_open_snapshot_raw)
                    except Exception:
                        pass

                standard_account = None
                if standard_account_raw:
                    try:
                        standard_account = StandardMinerAccount.from_dict(standard_account_raw)
                    except Exception as e:
                        logger.error(f"Unreadable standard miner record for {hotkey}, loading the account without it: {e}")

                size_lock = None
                if size_lock_raw:
                    try:
                        size_lock = AccountSizeLock.from_dict(size_lock_raw)
                    except Exception as e:
                        logger.error(f"Unreadable account size lock for {hotkey}, loading the account without it: {e}")

                speed_bump = None
                if speed_bump_raw:
                    try:
                        speed_bump = SpeedBump.from_dict(speed_bump_raw)
                    except Exception as e:
                        logger.error(f"Unreadable speed bump for {hotkey}, loading the account without it: {e}")

                parsed_accounts[hotkey] = MinerAccount(
                    miner_hotkey=hotkey,
                    total_realized_pnl=total_realized_pnl if total_realized_pnl is not None else 0.0,
                    capital_used=capital_used if capital_used is not None else 0.0,
                    total_borrowed_amount=total_borrowed,
                    total_fees_paid=total_fees_paid,
                    total_dividend_income=total_dividend_income,
                    asset_class=asset_class,
                    collateral_records=collateral_records,
                    miner_bucket=miner_bucket,
                    hl_address=hl_address,
                    leverage_tier=leverage_tier,
                    max_return=max_return,
                    peak_leverage_use=peak_leverage_use,
                    peak_risk_leverage=peak_risk_leverage,
                    unrealized_pnl=unrealized_pnl,
                    capital_used_by_class=capital_used_by_class,
                    correlated_exposure_by_group=correlated_exposure_by_group,
                    risk_capital_used=risk_capital_used,
                    daily_open_snapshot=daily_open_snapshot,
                    standard_account=standard_account,
                    size_lock=size_lock,
                    speed_bump=speed_bump,
                    display_name=display_name,
                )

            except Exception as e:
                logger.warning(f"Failed to parse account for {hotkey}: {e}")

        return parsed_accounts

    def sync_miner_account_sizes_data(self, account_sizes_data: Dict[str, Any]):
        """
        Sync miner account sizes data from external source (backup/sync).
        If empty dict is passed, clears all accounts (useful for tests).
        """
        try:
            with self._accounts_lock:
                if not account_sizes_data:
                    assert self.running_unit_tests, "Empty account sizes data can only be used in test mode"
                    logger.info("Clearing all miner accounts")
                    self.accounts.clear()
                    self._save_accounts_to_disk()
                    return

                parsed_accounts = self._parse_accounts_dict(account_sizes_data)
                self._keep_asset_classes_of(parsed_accounts)
                self._keep_standard_accounts_ahead_of(parsed_accounts)
                self._keep_account_size_locks_of(parsed_accounts)
                self._keep_speed_bumps_of(parsed_accounts)
                self.accounts.clear()
                self.accounts.update(parsed_accounts)

                self._save_accounts_to_disk()
                logger.info(f"Synced {len(self.accounts)} miner accounts")
        except Exception as e:
            logger.error(f"Failed to sync miner accounts data: {e}")

    def _keep_asset_classes_of(self, incoming: Dict[str, MinerAccount]) -> None:
        """A synced snapshot that carries no asset class for an account never clears the one selected here. Caller
        holds _accounts_lock."""
        for hotkey, account in incoming.items():
            local = self.accounts.get(hotkey)
            if account.asset_class is None and local is not None:
                account.asset_class = local.asset_class

    def _keep_standard_accounts_ahead_of(self, incoming: Dict[str, MinerAccount]) -> None:
        """A snapshot may predate an opening, pro sizing or close seen here: it fills a missing or older record and the
        opening's tier, bucket and asset class, but never undoes one unless reopened after it. Caller holds
        _accounts_lock."""
        for hotkey, local in self.accounts.items():
            record = local.standard_account
            if record is None:
                continue
            account = incoming.get(hotkey)
            if account is None:
                incoming[hotkey] = local
            elif account.standard_account is None or record.supersedes(account.standard_account):
                account.standard_account = record
                account.asset_class = local.asset_class
                if account.leverage_tier is None:
                    account.leverage_tier = local.leverage_tier
                if account.miner_bucket is None:
                    account.miner_bucket = local.miner_bucket

    def _keep_account_size_locks_of(self, incoming: Dict[str, MinerAccount]) -> None:
        """A synced snapshot never unlocks a miner's size nor reopens a closed account; otherwise a lock it carries
        replaces the one held, since it is the mothership's. Caller holds _accounts_lock."""
        for hotkey, local in self.accounts.items():
            account = incoming.get(hotkey)
            if local.size_lock is None or account is None:
                continue
            if account.size_lock is None or (local.size_lock.is_closed and not account.size_lock.is_closed):
                account.size_lock = local.size_lock

    def _keep_speed_bumps_of(self, incoming: Dict[str, MinerAccount]) -> None:
        """A synced snapshot may predate a speed bump change seen here: the later change is kept. Caller holds
        _accounts_lock."""
        for hotkey, local in self.accounts.items():
            account = incoming.get(hotkey)
            if local.speed_bump is not None and account is not None and local.speed_bump.supersedes(account.speed_bump):
                account.speed_bump = local.speed_bump

    # ==================== Account Size Methods ====================

    def set_miner_account_size(self, hotkey: str, collateral_balance_theta: float, timestamp_ms: Optional[int] = None, account_size: float = None) -> Optional[CollateralRecord]:
        """
        Set the account size for a miner. Saves to memory and disk.
        Records are kept in chronological order.

        Args:
            hotkey: Miner's hotkey (SS58 address)
            collateral_balance_theta: Collateral balance in theta tokens
            timestamp_ms: Timestamp for the record (defaults to now)
            account_size: Optional USD account size. If not provided, calculated from collateral balance

        Returns:
            CollateralRecord if successful, None otherwise
        """
        if collateral_balance_theta is None:
            logger.warning(f"Could not set account size for {hotkey}: collateral_balance is None")
            return None

        # CRITICAL SECTION: Acquire lock for timestamp + record creation + append + save
        # Timestamp MUST be generated inside lock to ensure chronological ordering
        with self._accounts_lock:
            # Generate timestamp inside lock if not provided
            # This ensures records are added in strictly chronological order
            if timestamp_ms is None:
                timestamp_ms = TimeUtil.now_in_millis()

            if account_size is None:
                account_size = min(ValiConfig.MAX_COLLATERAL_BALANCE_THETA, collateral_balance_theta) * ValiConfig.COST_PER_THETA

            # Check if this is the first record for this miner
            is_first_record = hotkey not in self.accounts or not self.accounts[hotkey].collateral_records
            collateral_record = CollateralRecord(account_size, collateral_balance_theta, timestamp_ms, is_first_record)

            # Get or create account
            account = self.get_or_create(hotkey)
            if account.standard_account is not None:
                # Collateral never resizes an opened account: the record tracks the balance at the fixed size
                collateral_record = CollateralRecord(account.get_account_size(), collateral_balance_theta, timestamp_ms,
                                                     is_first_record)

            # Skip if the new record matches the last existing record
            if account.collateral_records:
                last_record = account.collateral_records[-1]
                if (last_record.account_size == collateral_record.account_size and
                        last_record.account_size_theta == collateral_record.account_size_theta):
                    logger.info(f"Skipping save for {hotkey} - new record matches last record")
                    return collateral_record
            # Add the new record and update account size
            account.add_collateral_record(collateral_record)
            shrunk = self._fit_size_lock(account, collateral_balance_theta, timestamp_ms)

            if is_first_record:
                self.take_account_snapshot(hotkey=hotkey, timestamp_ms=timestamp_ms, reset_snapshot=True)

            # Save to disk
            self._save_accounts_to_disk()

        if shrunk is not None:
            self._broadcast_size_locks({hotkey: shrunk})
        logger.info(
            f"Updated account size for {hotkey}: ${collateral_record.account_size:,.2f} (valid from {collateral_record.valid_date_str})")

        return collateral_record

    @staticmethod
    def _fit_size_lock(account: MinerAccount, theta: Optional[float], record_ms: int) -> Optional[AccountSizeLock]:
        """An open lock never stands on more theta than a record made after it shows (a withdrawal still in flight when
        it was written, or a slash once a record follows): that balance shrinks it. Caller holds _accounts_lock."""
        lock = account.size_lock
        if (lock is None or lock.is_closed or theta is None or record_ms < lock.locked_ms
                or theta >= lock.locked_theta - 1e-9):
            return None
        account.size_lock = AccountSizeLock.from_collateral(theta, record_ms)
        logger.info(f"The account size lock of {account.miner_hotkey} shrank to the {theta} theta posted: {account.size_lock}")
        return account.size_lock

    def reset_account(self, hotkey: str, miner_bucket: MinerBucket | None = None) -> bool:
        with self._accounts_lock:
            account = self.accounts.get(hotkey)
            if not account:
                return False

            account.reset_account_fields()
            if miner_bucket:
                account.miner_bucket = miner_bucket

            self.take_account_snapshot(hotkey=hotkey, reset_snapshot=True)
            account.max_return = 1.0
            account.peak_leverage_use = 0.0
            account.peak_risk_leverage = 0.0

            self._save_accounts_to_disk()
        return True


    def delete_miner_account_size(self, hotkey: str) -> bool:
        """
        Delete the account size for a miner. Used for rollback when operations fail.

        Args:
            hotkey: Miner's hotkey (SS58 address)

        Returns:
            bool: True if deleted (or didn't exist), False on error
        """
        with self._accounts_lock:
            if hotkey in self.accounts:
                del self.accounts[hotkey]
                logger.info(f"Deleted account size for {hotkey}")

                # Save to disk
                self._save_accounts_to_disk()
                return True
            else:
                logger.debug(f"No account size to delete for {hotkey}")
                return True  # Return True - idempotent behavior

    def lock_account_sizes(self, hotkeys: List[str], now_ms: Optional[int] = None) -> Dict[str, AccountSizeLock]:
        """From this network's lock start on, fix each given miner's size at the size in force now; the mothership
        broadcasts the locks it writes. Returns them; an account already locked keeps its lock."""
        start_ms = ValiConfig.account_size_lock_start_ms(self.is_testnet)
        now_ms = TimeUtil.now_in_millis() if now_ms is None else now_ms
        if start_ms is None or now_ms < start_ms:
            return {}
        locks = {}
        with self._accounts_lock:
            for hotkey in hotkeys:
                account = self.accounts.get(hotkey)
                if (is_synthetic_hotkey(hotkey) or account is None or account.standard_account is not None
                        or account.size_lock is not None):
                    continue
                account.size_lock = account.size_lock_now(now_ms)
                locks[hotkey] = account.size_lock
            if locks:
                self._save_accounts_to_disk()
        if locks:
            logger.info(f"Locked the account size of {len(locks)} miners: {locks}")
            self._broadcast_size_locks(locks)
        return locks

    def close_locked_account(self, hotkey: str, closed_at_ms: int) -> bool:
        """Mark a locked account closed by its miner's withdrawal, and broadcast the close; returns whether the lock
        held is closed."""
        with self._accounts_lock:
            account = self.accounts.get(hotkey)
            if account is None or account.size_lock is None:
                return False
            if account.size_lock.is_closed:
                return True
            account.size_lock = account.size_lock.closed(closed_at_ms)
            lock = account.size_lock
            self._save_accounts_to_disk()
        self._broadcast_size_locks({hotkey: lock})
        return True

    def _broadcast_size_locks(self, locks: Dict[str, AccountSizeLock]) -> None:
        def create_synapse():
            return template.protocol.AccountSizeLocks(size_locks={hotkey: lock.to_dict() for hotkey, lock in locks.items()})

        self._broadcast_to_validators(synapse_factory=create_synapse, broadcast_name="AccountSizeLocks",
                                      context={"hotkeys": list(locks)})

    def receive_size_locks_update(self, locks_data: dict, sender_hotkey: str = None) -> bool:
        """Take the locks the mothership wrote or closed as they are, in place of any held (a close is never undone):
        every validator then trades the mothership's size and refuses a closed account."""
        def adopt(data: dict):
            locks = {hotkey: AccountSizeLock.from_dict(fields) for hotkey, fields in data.items()}
            if not locks:
                raise ValueError(f"Invalid account size lock data: {data}")
            with self._accounts_lock:
                for hotkey, lock in locks.items():
                    if is_synthetic_hotkey(hotkey):
                        continue
                    account = self.get_or_create(hotkey)
                    held = account.size_lock
                    if account.standard_account is None and not (held is not None and held.is_closed and not lock.is_closed):
                        account.size_lock = lock
                self._save_accounts_to_disk()

        return self._handle_incoming_broadcast(synapse_data=locks_data, sender_hotkey=sender_hotkey,
                                               broadcast_name="AccountSizeLocks", update_callback=adopt)

    # ==================== Speed Bump ====================

    def set_speed_bump(self, hotkey: str, on: bool, source: str, now_ms: Optional[int] = None,
                       refuse_if_off_after_ms: Optional[int] = None) -> Tuple[bool, str, Optional[SpeedBump]]:
        """Turn a miner's or subaccount's speed bump on or off, as the mothership alone does (the others take its
        broadcast). Returns whether it is now as asked, a message, and the record held. An admin asking for the state
        held sends the record again, for a validator that missed it, and changes nothing. An HL-linked subaccount is
        refused: its orders are never held. So is an entity hotkey: each of its requests is held by the speed bump of
        the subaccount it is for, so its own would hold nothing. refuse_if_off_after_ms is the markout score's: it counts fills from then,
        so a speed bump turned off after then is one an admin turned off since, which the score must restart for."""
        now_ms = TimeUtil.now_in_millis() if now_ms is None else now_ms
        if not self.is_mothership:
            return False, "Speed bumps are set on the mothership", None
        with self._accounts_lock:
            account = self.accounts.get(hotkey)
            if account is None:
                return False, f"No account for {hotkey}", None
            if account.is_hl_linked:
                return False, f"{hotkey} is HL-linked and never gets a speed bump", account.speed_bump
            if account.miner_bucket == MinerBucket.ENTITY:
                return False, (f"{hotkey} is an entity hotkey: set the speed bump of its subaccounts "
                               f"({hotkey}_<subaccount_id>) instead"), account.speed_bump
            held = account.speed_bump
            state = "on" if on else "off"
            if account.speed_bump_on == on:
                if source != "admin" or held is None:
                    return True, f"The speed bump of {hotkey} is already {state}", held
                # A validator that was restarting or not yet updated when it changed takes it now
                bump, message = held, f"The speed bump of {hotkey} is already {state}; sent it to the validators again"
            elif (on and held is not None and refuse_if_off_after_ms is not None
                    and held.changed_ms > refuse_if_off_after_ms):
                return False, f"The speed bump of {hotkey} was turned off after the fills asking to turn it on", held
            else:
                # A change always lands after the one held, so every validator takes it
                bump = SpeedBump(on, max(now_ms, held.changed_ms + 1) if held else now_ms, source)
                account.speed_bump = bump
                self._save_accounts_to_disk()
                message = f"Turned the speed bump of {hotkey} {state}"
        logger.info(f"{message} ({source})")
        self._broadcast_speed_bumps({hotkey: bump})
        return True, message, bump

    def _broadcast_speed_bumps(self, bumps: Dict[str, SpeedBump]) -> None:
        def create_synapse():
            return template.protocol.SpeedBumps(speed_bumps={hotkey: bump.to_dict() for hotkey, bump in bumps.items()})

        self._broadcast_to_validators(synapse_factory=create_synapse, broadcast_name="SpeedBumps",
                                      context={"hotkeys": list(bumps)})

    def receive_speed_bumps_update(self, bumps_data: dict, sender_hotkey: str = None) -> bool:
        """Take each speed bump the mothership sent unless a later one is held, so every validator holds the same
        accounts' requests."""
        def adopt(data: dict):
            bumps = {hotkey: SpeedBump.from_dict(fields) for hotkey, fields in data.items()}
            if not bumps:
                raise ValueError(f"Invalid speed bump data: {data}")
            with self._accounts_lock:
                for hotkey, bump in bumps.items():
                    account = self.get_or_create(hotkey)
                    if bump.supersedes(account.speed_bump):
                        account.speed_bump = bump
                self._save_accounts_to_disk()

        return self._handle_incoming_broadcast(synapse_data=bumps_data, sender_hotkey=sender_hotkey,
                                               broadcast_name="SpeedBumps", update_callback=adopt)

    # ==================== Display Name ====================

    def set_display_name(self, hotkey: str, display_name: Optional[str]) -> Tuple[bool, str]:
        """Set (or, with None, clear) the name an account shows on the dashboard, as the mothership alone does; the
        others take it from its checkpoint. The caller has checked that the signing coldkey owns the account and
        normalized the name (normalize_display_name). A name another account holds, in any case, is refused; the check is not
        under the lock, so two accounts taking one name at the same moment may both get it."""
        if not self.is_mothership:
            return False, "Display names are set on the mothership"
        if display_name is not None:
            taken = display_name.casefold()
            for other in list(self.accounts.values()):
                if other.miner_hotkey != hotkey and other.display_name and other.display_name.casefold() == taken:
                    return False, f"The display name {display_name} is taken"
        with self._accounts_lock:
            account = self.accounts.get(hotkey)
            if account is None:
                return False, f"No account for {hotkey}"
            account.display_name = display_name
            self._save_accounts_to_disk()
        message = f"Set the display name of {hotkey} to {display_name}" if display_name is not None \
            else f"Cleared the display name of {hotkey}"
        logger.info(message)
        return True, message

    def get_speed_bumped_hotkeys(self) -> List[str]:
        """The accounts whose speed bump is on, whose requests the validator holds (ValiConfig.SPEED_BUMP_MS)."""
        with self._accounts_lock:
            return [hotkey for hotkey, account in self.accounts.items() if account.speed_bump_on]

    # ==================== Markout Score ====================

    def start_markouts(self, mid_at=None, slack_notifier=None) -> bool:
        """On the mothership, start keeping the markout score from the one saved, scoring fills on a thread of its
        own (none in unit tests, which call process_markouts). The other validators keep none and take the
        mothership's speed bumps. mid_at(trade pair, ms) gives our mid at a time; by default the live feeds'.
        slack_notifier takes the alerts. Returns whether it started."""
        if not self.is_mothership or self._markouts is not None:
            return False
        tracker = MarkoutTracker(mid_at or self._live_mid_at, log_dir=self.MARKOUT_LOG_DIR)
        try:
            tracker.load(ValiUtils.get_vali_json_file_dict(self.MARKOUT_SCORES_FILE))
        except Exception as e:
            logger.error(f"[MARKOUT] Unreadable markout scores, starting from none: {e}")
        self._markout_slack = slack_notifier
        self._markouts = tracker
        if not self.running_unit_tests:
            self._markouts_stop = threading.Event()
            threading.Thread(target=self._markout_loop, args=(tracker, self._markouts_stop), daemon=True,
                             name="MarkoutScore").start()
        logger.info("[MARKOUT] Keeping the markout score")
        return True

    def stop_markouts(self, now_ms: Optional[int] = None) -> None:
        """Stop keeping the markout score, saving it first; start_markouts takes it up again."""
        tracker, self._markouts = self._markouts, None
        if tracker is None:
            return
        if self._markouts_stop is not None:
            self._markouts_stop.set()
        try:
            self._save_markouts(tracker, TimeUtil.now_in_millis() if now_ms is None else now_ms)
        except Exception as e:
            logger.error(f"[MARKOUT] Could not save the markout scores: {e}")

    def record_markout_fill(self, hotkey: str, trade_pair, fill_ms: int, side: int, ref_mid: float,
                            notional: float) -> None:
        """Take a trader's fill for the markout score: side 1 bought, -1 sold; ref_mid the mid of the quote it was
        priced on; notional in USD. Dropped where no score is kept (not the mothership) and for an HL-linked
        subaccount, which is never scored."""
        tracker = self._markouts
        if tracker is None:
            return
        account = self.accounts.get(hotkey)
        if account is not None and account.is_hl_linked:
            return
        tracker.record_fill(hotkey, trade_pair, fill_ms, side, ref_mid, notional)

    def note_request_ip(self, hotkey: str, ip: str, now_ms: Optional[int] = None) -> None:
        """Note the IP a request of the account came from, for the markout alerts. Kept where the score is (the
        mothership), and never broadcast or put in the checkpoint. Not for a hotkey with no account (one sent for a
        subaccount never created, whose order is refused), so requests cannot grow the IPs kept without end."""
        tracker = self._markouts
        if tracker is None or not ip or hotkey not in self.accounts:
            return
        tracker.note_request_ip(hotkey, ip, TimeUtil.now_in_millis() if now_ms is None else now_ms)

    def process_markouts(self, now_ms: Optional[int] = None,
                         tracker: Optional[MarkoutTracker] = None) -> List[str]:
        """Score the fills whose horizon has passed, and turn on the speed bump of every account whose score over
        either window has reached MARKOUT_SPEED_BUMP_Z, telling Slack; Slack also hears of every account whose score
        reaches MARKOUT_ALERT_Z. Returns the hotkeys turned on. tracker: the one to score, by default the one kept;
        the scoring thread passes its own, so that after a stop and a start it never scores the next one."""
        tracker = self._markouts if tracker is None else tracker
        if tracker is None:
            return []
        now_ms = TimeUtil.now_in_millis() if now_ms is None else now_ms
        turned_on = []
        for hotkey in tracker.process_due(now_ms, self._speed_bump_off_ms):
            account = self.accounts.get(hotkey)
            if account is None or account.speed_bump_on or account.is_hl_linked:
                continue
            score = tracker.highest_score(hotkey, now_ms)
            reached = tracker.reached_alert(hotkey, score.z)
            if score.z < ValiConfig.MARKOUT_SPEED_BUMP_Z:
                if reached:
                    logger.warning(f"[MARKOUT] {hotkey} scored {score.z:.2f} over {score.clusters} merged fills in "
                                   f"{score.window_ms // ValiConfig.DAILY_MS} days")
                    self._alert_markout(tracker, hotkey, account, now_ms, speed_bump_on=False)
                continue
            # An admin may have turned it off while this pass fetched its mids: the score restarts first
            done, message, _ = self.set_speed_bump(hotkey, True, "markout", now_ms=now_ms,
                                                   refuse_if_off_after_ms=tracker.reset_ms_of(hotkey))
            logger.warning(f"[MARKOUT] {hotkey} scored {score.z:.2f} over {score.clusters} merged fills in "
                           f"{score.window_ms // ValiConfig.DAILY_MS} days (markouts ${score.markout_usd:,.0f} on "
                           f"${score.notional_usd:,.0f}): {message}")
            if done:
                turned_on.append(hotkey)
                self._alert_markout(tracker, hotkey, account, now_ms, speed_bump_on=True)
        return turned_on

    def _alert_markout(self, tracker: MarkoutTracker, hotkey: str, account: MinerAccount, now_ms: int,
                       speed_bump_on: bool) -> None:
        """Tell Slack (the main channel) that the account's markout score reached MARKOUT_ALERT_Z, or turned its
        speed bump on."""
        notifier = self._markout_slack
        if notifier is None or not getattr(notifier, "enabled", True):  # no webhook: nothing would be sent
            return

        def send():
            # A send that failed (the webhook timed out or refused it) is tried again, so that the alert is not lost
            error = None
            for attempt in range(1 + MARKOUT_ALERT_RETRIES):
                if attempt:
                    time.sleep(MARKOUT_ALERT_RETRY_S)
                try:
                    text = self._markout_alert_text(tracker, hotkey, account, now_ms, speed_bump_on)
                    if notifier.send_message(text, level="info", bypass_cooldown=True):
                        return
                    error = "Slack did not take it"
                except Exception as e:
                    error = e
            logger.error(f"[MARKOUT] Could not send the Slack alert for {hotkey} in {1 + MARKOUT_ALERT_RETRIES} "
                         f"tries: {error}")

        if self.running_unit_tests:
            send()
        else:
            # Off the scoring thread, which a stalled metagraph read or webhook must not hold up: past a few minutes
            # the quotes its fills are marked to are gone
            threading.Thread(target=send, daemon=True, name="MarkoutAlert").start()

    def _markout_alert_text(self, tracker: MarkoutTracker, hotkey: str, account: MinerAccount, now_ms: int,
                            speed_bump_on: bool) -> str:
        """Who the account is, its score over each window, and the other accounts on its IPs and its coldkey."""
        entity = parse_synthetic_hotkey(hotkey)[0] if is_synthetic_hotkey(hotkey) else None
        if entity is not None:
            kind = f"subaccount of entity {entity}"
        elif account.standard_account is not None:
            kind = "standard miner"
        else:
            kind = "miner"
        bucket = account.miner_bucket.value if account.miner_bucket else "no bucket"
        lines = [
            f"Speed bump turned on: markout score reached {ValiConfig.MARKOUT_SPEED_BUMP_Z:g}" if speed_bump_on
            else f"Markout score reached {ValiConfig.MARKOUT_ALERT_Z:g}",
            f"Account: {hotkey} ({kind}, {bucket})",
        ]
        lines.append("Score: " + ", ".join(f"{tracker.score(hotkey, now_ms, window_ms).z:.2f} over "
                                           f"{window_ms // ValiConfig.DAILY_MS} days"
                                           for window_ms in ValiConfig.MARKOUT_WINDOWS_MS))

        shared = tracker.shared_ips(hotkey, now_ms - max(ValiConfig.MARKOUT_WINDOWS_MS))
        if not shared:
            lines.append("No IP noted for this account")
        for ip, others in sorted(shared.items()):
            # An entity's subaccounts all send from its own server: counted, not named
            siblings = [other for other in others
                        if entity is not None and is_synthetic_hotkey(other)
                        and parse_synthetic_hotkey(other)[0] == entity]
            named = [other for other in others if other not in siblings]
            text = ", ".join(named[:MARKOUT_ALERT_NAMES]) if named else "none"
            if len(named) > MARKOUT_ALERT_NAMES:
                text += f" and {len(named) - MARKOUT_ALERT_NAMES} more"
            if siblings:
                text += f"; plus {len(siblings)} subaccounts of the same entity"
            lines.append(f"Other accounts from IP {ip}: {text}")

        owner = entity or hotkey  # a subaccount's coldkey is its entity's
        whose = "the entity's coldkey" if entity is not None else "the same coldkey"
        try:
            neurons = [neuron for neuron in self._metagraph_client.get_neurons() or [] if neuron is not None]
            coldkey = next((neuron.coldkey for neuron in neurons if neuron.hotkey == owner), None)
            if coldkey is None:
                lines.append(f"Coldkey unknown: {owner} is not registered on the subnet")
            else:
                same = [neuron.hotkey for neuron in neurons if neuron.coldkey == coldkey and neuron.hotkey != owner]
                lines.append(f"Other hotkeys under {whose} ({coldkey}): {', '.join(same) if same else 'none'}")
        except Exception as e:
            lines.append(f"Could not read the coldkey from the metagraph: {e}")
        return "\n".join(lines)

    def _speed_bump_off_ms(self, hotkey: str) -> Optional[int]:
        """When the account's speed bump was turned off, if it is off (only an admin turns one off): its markout
        score restarts from then."""
        account = self.accounts.get(hotkey)
        bump = account.speed_bump if account is not None else None
        return bump.changed_ms if bump is not None and not bump.on else None

    def _live_mid_at(self, trade_pair, at_ms: int) -> Optional[float]:
        """Our own mid at at_ms: the last quote at or before it in the live feeds."""
        if self._live_price_client is None:
            from vali_objects.price_fetcher.live_price_client import LivePriceFetcherClient
            self._live_price_client = LivePriceFetcherClient(connection_mode=self.connection_mode,
                                                             running_unit_tests=self.running_unit_tests)
        for lookback_ms in MID_LOOKBACKS_MS:
            sources = self._live_price_client.get_ws_price_sources_in_window(trade_pair, at_ms - lookback_ms, at_ms)
            mid = last_mid(sources, at_ms)
            if mid is not None:
                return mid
        return None

    def _markout_loop(self, tracker: MarkoutTracker, stop: threading.Event) -> None:
        last_save_ms = 0
        while not stop.wait(MARKOUT_INTERVAL_S):
            try:
                self.process_markouts(tracker=tracker)
                now_ms = TimeUtil.now_in_millis()
                if now_ms - last_save_ms >= MARKOUT_SAVE_INTERVAL_MS:
                    last_save_ms = now_ms
                    self._save_markouts(tracker, now_ms)
            except Exception as e:
                logger.error(f"[MARKOUT] Scoring or saving failed: {e}")

    def _save_markouts(self, tracker: MarkoutTracker, now_ms: int) -> None:
        data = tracker.snapshot_if_changed(now_ms)
        if data is not None:
            try:
                ValiBkpUtils.write_file(self.MARKOUT_SCORES_FILE, data)
            except Exception:
                tracker.mark_unsaved()  # so that the next save writes it
                raise

    def _collateral_size(self, account: MinerAccount, timestamp_ms: Optional[int]) -> float:
        # The minimum collateral rule never binds a standard miner, which posts no minimum: it reads as meeting it
        if account.standard_account is not None:
            return max(account.get_account_size(timestamp_ms), ValiConfig.MIN_COLLATERAL_VALUE)
        return account.collateral_account_size(timestamp_ms)

    def get_collateral_account_size(self, hotkey: str, timestamp_ms: Optional[int] = None) -> Optional[float]:
        """The size the collateral alone gives, lock aside: what the minimum collateral rule measures. None without
        an account."""
        with self._accounts_lock:
            account = self.accounts.get(hotkey)
            return self._collateral_size(account, timestamp_ms) if account is not None else None

    def get_all_collateral_account_sizes(self, timestamp_ms: Optional[int] = None) -> dict[str, float]:
        """Every account's collateral size (get_collateral_account_size)."""
        with self._accounts_lock:
            return {hotkey: self._collateral_size(account, timestamp_ms) for hotkey, account in self.accounts.items()}

    def get_miner_account_size(self, hotkey: str, timestamp_ms: Optional[int] = None, most_recent: bool = False,
                               use_account_floor: bool = False) -> float | None:
        """
        Get the account size for a miner at a given timestamp.

        Args:
            hotkey: Miner's hotkey (SS58 address)
            timestamp_ms: Timestamp to query for. If None, returns most recent record.
            most_recent: If True, return most recent record regardless of timestamp
            use_account_floor: If True, return MIN_CAPITAL instead of None when no account exists

        Returns:
            Account size in USD. Returns MIN_CAPITAL for accounts without collateral records.
            Returns None if account doesn't exist (or MIN_CAPITAL if use_account_floor=True), and None, floor
            or not, for a hotkey registered after the standard miner cutoff block that has not opened its account.
        """
        with self._accounts_lock:
            account = self.accounts.get(hotkey)
            if ((account is None or account.standard_account is None)
                    and (account is None or account.miner_bucket not in EXISTING_RULES_BUCKETS)
                    and self.is_registered_after_cutoff(hotkey) is True):
                # Registered after the cutoff block: nothing to trade before the opening, and no $5K floor
                return None
            if not account:
                return ValiConfig.MIN_CAPITAL if use_account_floor else None

            # Return most recent record when no timestamp provided or most_recent=True
            if most_recent or timestamp_ms is None:
                return account.get_account_size()

            # Get account size at timestamp (returns MIN_CAPITAL if no applicable records)
            return account.get_account_size(timestamp_ms)

    def get_all_miner_account_sizes(self, timestamp_ms: Optional[int] = None) -> dict[str, float]:
        """
        Return a dict of all miner account sizes. If timestamp_ms is None, returns most recent sizes.
        """
        with self._accounts_lock:
            all_miner_account_sizes = {}
            for hotkey in self.accounts.keys():
                account_size = self.get_miner_account_size(hotkey, timestamp_ms=timestamp_ms)
                if account_size is not None:
                    all_miner_account_sizes[hotkey] = account_size
            return all_miner_account_sizes

    def receive_collateral_record_update(self, collateral_record_data: dict, sender_hotkey: str = None) -> bool:
        """
        Process an incoming CollateralRecord synapse and update accounts.

        Args:
            collateral_record_data: Dictionary containing hotkey, account_size, update_time_ms, valid_date_timestamp
            sender_hotkey: The hotkey of the validator that sent this broadcast

        Returns:
            bool: True if successful, False otherwise
        """
        try:
            # SECURITY: Verify sender using shared base class method
            if not self.verify_broadcast_sender(sender_hotkey, "CollateralRecord"):
                return False
            with self._accounts_lock:
                # Extract data from the synapse
                hotkey = collateral_record_data.get("hotkey")
                account_size = collateral_record_data.get("account_size")
                account_size_theta = collateral_record_data.get("account_size_theta")
                update_time_ms = collateral_record_data.get("update_time_ms")
                logger.info(f"Processing collateral record update for miner {hotkey}")

                if not all([hotkey, account_size is not None, update_time_ms]):
                    logger.warning(f"Invalid collateral record data received: {collateral_record_data}")
                    return False

                # Create a CollateralRecord object
                is_first_record = hotkey not in self.accounts or not self.accounts[hotkey].collateral_records
                collateral_record = CollateralRecord(account_size, account_size_theta, update_time_ms, is_first_record)

                # Get or create account
                account = self.get_or_create(hotkey)

                # Check if we already have this record (avoid duplicates)
                if account.collateral_records:
                    last_record = account.collateral_records[-1]
                    if last_record.account_size == account_size and last_record.account_size_theta == account_size_theta:
                        logger.debug(f"Most recent collateral record for {hotkey} already exists")
                        if self._fit_size_lock(account, account_size_theta, update_time_ms) is not None:
                            self._save_accounts_to_disk()
                        return True

                # Add the new record and update account size
                account.add_collateral_record(collateral_record)
                self._fit_size_lock(account, account_size_theta, update_time_ms)

                # Save to disk
                self._save_accounts_to_disk()

                logger.info(
                    f"Updated miner account size for {hotkey}: ${account_size} (valid from {collateral_record.valid_date_str})")
                return True

        except Exception as e:
            logger.error(f"Error processing collateral record update: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return False

    # ==================== MinerAccount Cache Methods ====================

    def get_or_create(self, hotkey: str) -> MinerAccount:
        """Get existing account or create new one with zero realized PNL and zero capital used."""
        if hotkey not in self.accounts:
            self.accounts[hotkey] = MinerAccount(
                miner_hotkey=hotkey,
                total_realized_pnl=0.0,
                capital_used=0.0,
            )
        return self.accounts[hotkey]

    def get_account(self, hotkey: str) -> Optional[MinerAccount]:
        """Get account if it exists, without creating."""
        return self.accounts.get(hotkey)

    def get_accounts(self, hotkeys: List[str]) -> Dict[str, MinerAccount]:
        """Get accounts for multiple hotkeys. Returns dict of hotkey -> MinerAccount for existing accounts."""
        with self._accounts_lock:
            return {hk: self.accounts[hk] for hk in hotkeys if hk in self.accounts}

    def get_dashboard(self, hotkey: str) -> dict | None:
        account = self.accounts.get(hotkey)
        if account is None:
            return None
        return account.to_dashboard()

    def update_unrealized_pnl(self, hotkey_to_unrealized_pnl: Dict[str, float]) -> None:
        """Batch update unrealized PNL for multiple hotkeys and advance max_return HWM."""
        with self._accounts_lock:
            for hotkey, unrealized_pnl in hotkey_to_unrealized_pnl.items():
                account = self.accounts.get(hotkey)
                if account is None:
                    continue

                account.unrealized_pnl = unrealized_pnl

                current_return = account.equity / account.get_account_size()
                account.max_return = max(account.max_return, current_return)

            self._save_accounts_to_disk()

    def set_miner_bucket(self, hotkey: str, bucket: Optional[MinerBucket]) -> None:
        """Set the miner bucket on an account. Called by ChallengePeriodManager via RPC."""
        with self._accounts_lock:
            account = self.get_or_create(hotkey)
            account.miner_bucket = bucket
            self._save_accounts_to_disk()

    def set_miner_buckets(self, hotkey_to_bucket: Dict[str, MinerBucket]) -> None:
        """Bulk update miner buckets across multiple accounts. Saves to disk once."""
        if not hotkey_to_bucket:
            return
        with self._accounts_lock:
            for hotkey, bucket in hotkey_to_bucket.items():
                account = self.get_or_create(hotkey)
                account.miner_bucket = bucket
            self._save_accounts_to_disk()

    def _load_registered_after_cutoff(self) -> tuple:
        """The pushed copy as last saved, so a restart keeps answering until core's next push."""
        try:
            data = ValiUtils.get_vali_json_file_dict(self.REGISTERED_AFTER_CUTOFF_FILE)
            return data.get("cutoff_block"), dict(data.get("registered_after") or {})
        except Exception as e:
            logger.warning(f"Could not load the registered-after-cutoff copy, starting without one: {e}")
            return None, {}

    def set_registered_after_cutoff(self, cutoff_block: Optional[int], registered_after: Dict[str, Optional[bool]]) -> None:
        """Replace the copy of MetagraphServer.get_registered_after_cutoff that core pushes after each sync, on disk too."""
        registered_after = dict(registered_after)
        self._registered_after_cutoff = (cutoff_block, registered_after)
        try:
            ValiBkpUtils.write_file(self.REGISTERED_AFTER_CUTOFF_FILE,
                                    {"cutoff_block": cutoff_block, "registered_after": registered_after})
        except Exception as e:
            logger.warning(f"Could not save the registered-after-cutoff copy: {e}")

    def get_registered_after_cutoff(self) -> tuple:
        """The pushed copy, as (cutoff block, hotkey -> registered after it)."""
        cutoff_block, registered_after = self._registered_after_cutoff
        return cutoff_block, dict(registered_after)

    def is_registered_after_cutoff(self, hotkey: str) -> Optional[bool]:
        """Whether a real hotkey registered after this network's cutoff block. False while the cutoff is unset and for
        synthetic hotkeys; None when the pushed copy is missing, from another cutoff or silent on it."""
        cutoff_block = ValiConfig.standard_miner_cutoff_block(self.is_testnet)
        if cutoff_block is None or is_synthetic_hotkey(hotkey):
            return False
        pushed_cutoff_block, registered_after = self._registered_after_cutoff
        if pushed_cutoff_block != cutoff_block:
            return None
        return registered_after.get(hotkey)

    @staticmethod
    def _check_standard_record(hotkey: str, record: StandardMinerAccount) -> None:
        if not isinstance(record, StandardMinerAccount):
            raise TypeError(f"A StandardMinerAccount is required, not {type(record).__name__}")
        if is_synthetic_hotkey(hotkey):
            raise ValueError(f"{hotkey} is a subaccount; a standard miner account needs a real hotkey")

    def open_standard_account(self, hotkey: str, record: StandardMinerAccount) -> StandardMinerAccount:
        """Open a standard miner's account in one step: the record, the opening tier, the SUBACCOUNT_CHALLENGE bucket
        and all markets (whatever the hotkey selected before), saved together. An account already opened is returned as
        it is, with a missing tier and all markets restored."""
        self._check_standard_record(hotkey, record)
        with self._accounts_lock:
            account = self.get_or_create(hotkey)
            existing = account.standard_account
            if existing is not None:
                if account.leverage_tier is None or account.asset_class != MinerAssetClass.ALL_MARKETS:
                    if account.leverage_tier is None:
                        account.leverage_tier = existing.opening_leverage_tier
                    account.asset_class = MinerAssetClass.ALL_MARKETS
                    self._save_accounts_to_disk()
                return existing
            account.standard_account = record
            account.leverage_tier = record.opening_leverage_tier
            account.miner_bucket = MinerBucket.SUBACCOUNT_CHALLENGE
            account.asset_class = MinerAssetClass.ALL_MARKETS
            self._save_accounts_to_disk()
            return record

    def set_standard_account(self, hotkey: str, record: StandardMinerAccount) -> None:
        """Attach or replace the record of the account a standard miner opened, and as the mothership tell the other
        validators; a copy read before a close or a reopening keeps that close or reopening. Saves to disk."""
        self._check_standard_record(hotkey, record)
        with self._accounts_lock:
            account = self.get_or_create(hotkey)
            held = account.standard_account
            if held is not None:
                reopened, held_reopened = record.reopened_at_ms or -1, held.reopened_at_ms or -1
                if (reopened < held_reopened or (reopened == held_reopened and held.is_closed
                                                 and held.stage[:3] > record.stage[:3])):
                    # A copy read before the close, its refund decision or its payment keeps them
                    record = record.with_end_of(held)
            account.standard_account = record
            self._save_accounts_to_disk()
        self._broadcast_standard_miner_record(hotkey, record)

    def close_standard_account(self, hotkey: str, closed_at_ms: int, reason: Optional[str] = None) -> bool:
        """Close a standard miner's account, as the mothership alone does (the others take its broadcast). Returns
        whether the record held is closed."""
        record = self.get_standard_account(hotkey)
        if record is None:
            return False
        if record.is_closed:
            return True
        if not self.is_mothership:
            logger.info(f"Standard miner account of {hotkey} closes when the mothership says so")
            return False
        self.set_standard_account(hotkey, replace(record, closed_at_ms=closed_at_ms, closed_reason=reason))
        logger.info(f"Closed the standard miner account of {hotkey} ({reason})")
        return True

    def set_standard_refund(self, hotkey: str, refund_usd: float) -> bool:
        """Record what a closed account that burned its collateral is refunded (0 for none), as the mothership alone
        does, once: a decision made stands. Returns whether the record held has its refund decided."""
        record = self.get_standard_account(hotkey)
        if record is None or not record.burns_collateral or not record.is_closed:
            return False
        if record.refund_usd is not None:
            return True
        if not self.is_mothership:
            logger.info(f"The refund of {hotkey} is decided by the mothership")
            return False
        # Counted from the first emissions ledger chunk that starts after the decision: the chunk the decision falls in
        # carries the account's own payouts from before it
        chunk_ms = ValiConfig.TARGET_CHECKPOINT_DURATION_MS
        refund_from_ms = -(-TimeUtil.now_in_millis() // chunk_ms) * chunk_ms
        self.set_standard_account(hotkey, replace(record, refund_usd=refund_usd, refund_from_ms=refund_from_ms))
        logger.info(f"Standard miner account of {hotkey}: refund of ${refund_usd:,.2f}")
        return True

    def set_standard_refund_done(self, hotkey: str, done_ms: int) -> bool:
        """Mark a refund fully paid, as the mothership alone does once its emissions ledger shows it received: it is never
        paid again, whatever a later ledger holds. Returns whether the record held has it marked."""
        record = self.get_standard_account(hotkey)
        if record is None or not record.refund_usd or not record.is_closed:
            return False
        if record.refund_done_ms is not None:
            return True
        if not self.is_mothership:
            return False
        self.set_standard_account(hotkey, replace(record, refund_done_ms=done_ms))
        logger.info(f"Standard miner account of {hotkey}: refund of ${record.refund_usd:,.2f} fully paid")
        return True

    def reopen_standard_account(self, hotkey: str, reopened_at_ms: int) -> bool:
        """Undo the close of a standard miner's account, as the mothership alone does when an admin reverts the
        elimination; the reopening outranks the close on every copy. Returns whether the record held is open."""
        record = self.get_standard_account(hotkey)
        if record is None:
            return False
        if not record.is_closed:
            return True
        if not self.is_mothership:
            logger.info(f"Standard miner account of {hotkey} reopens when the mothership says so")
            return False
        reopened_at_ms = max(reopened_at_ms, (record.reopened_at_ms or 0) + 1)
        # A reopened account is open again: its close and whatever refund it decided no longer stand (a refund granted
        # is never reopened: see ValidatorRestServer._closed_by_its_miner)
        self.set_standard_account(hotkey, replace(record, reopened_at_ms=reopened_at_ms,
                                                  **{name: None for name in END_FIELDS}))
        logger.info(f"Reopened the standard miner account of {hotkey}")
        return True

    def _broadcast_standard_miner_record(self, hotkey: str, record: StandardMinerAccount) -> None:
        def create_synapse():
            return template.protocol.StandardMinerRecord(record={"hotkey": hotkey, "record": record.to_dict()})

        self._broadcast_to_validators(synapse_factory=create_synapse, broadcast_name="StandardMinerRecord",
                                      context={"hotkey": hotkey})

    def receive_standard_miner_record_update(self, record_data: dict, sender_hotkey: str = None) -> bool:
        """The mothership's record always wins, except for the size traded, which each validator sets at its own bucket
        move (taking it early would read as a drawdown). An account not seen before gets the opening tier, bucket and
        all markets."""
        def adopt(data: dict):
            hotkey, fields = data.get("hotkey"), data.get("record")
            if not hotkey or not isinstance(fields, dict):
                raise ValueError(f"Invalid standard miner record data: {data}")
            record = StandardMinerAccount.from_dict(fields)
            self._check_standard_record(hotkey, record)
            with self._accounts_lock:
                account = self.get_or_create(hotkey)
                held = account.standard_account
                if held is not None and held.supersedes(record):
                    # A broadcast overtaken by a later one (each is sent on its own thread): the later stands
                    logger.info(f"Kept the later standard miner record of {hotkey} over an earlier broadcast")
                    return
                record = replace(record, trading_account_size=held.trading_account_size if held else None)
                account.standard_account = record
                if held is None:
                    account.asset_class = MinerAssetClass.ALL_MARKETS
                if account.leverage_tier is None:
                    account.leverage_tier = record.opening_leverage_tier
                if account.miner_bucket is None:
                    account.miner_bucket = MinerBucket.SUBACCOUNT_CHALLENGE
                self._save_accounts_to_disk()

        return self._handle_incoming_broadcast(synapse_data=record_data, sender_hotkey=sender_hotkey,
                                               broadcast_name="StandardMinerRecord", update_callback=adopt)

    def get_standard_account(self, hotkey: str) -> Optional[StandardMinerAccount]:
        """The record of the account a standard miner opened; None for every other hotkey."""
        with self._accounts_lock:
            account = self.accounts.get(hotkey)
            return account.standard_account if account else None

    def get_standard_accounts(self) -> Dict[str, StandardMinerAccount]:
        """The records of every standard miner, by hotkey."""
        with self._accounts_lock:
            return {hotkey: account.standard_account for hotkey, account in self.accounts.items()
                    if account.standard_account is not None}

    def get_hl_address(self, hotkey: str) -> Optional[str]:
        """Return the HL address for an account, or None if not an HS subaccount."""
        with self._accounts_lock:
            account = self.accounts.get(hotkey)
            return account.hl_address if account else None

    def set_hl_address(self, hotkey: str, hl_address: Optional[str]) -> None:
        """Set the HL address on an account. Called by EntityManager when an HL subaccount is created/synced."""
        with self._accounts_lock:
            account = self.get_or_create(hotkey)
            account.hl_address = hl_address
            self._save_accounts_to_disk()

    def set_leverage_tier(self, hotkey: str, leverage_tier: Optional[int]) -> None:
        """Set the standard leverage tier on an account. Called by EntityManager when a subaccount is created/synced."""
        with self._accounts_lock:
            account = self.get_or_create(hotkey)
            account.leverage_tier = leverage_tier
            self._save_accounts_to_disk()

    def get_all_hotkeys(self) -> list:
        """Get all hotkeys with accounts."""
        with self._accounts_lock:
            return list(self.accounts.keys())

    def health_check(self) -> dict:
        """Health check for monitoring."""
        with self._accounts_lock:
            total_collateral_records = sum(
                len(account.collateral_records) for account in self.accounts.values()
            )
        return {
            "status": "ok",
            "timestamp_ms": TimeUtil.now_in_millis(),
            "num_accounts": len(self.accounts),
            "num_collateral_records": total_collateral_records
        }

    # ==================== Margin/Cash Processing Methods ====================

    @staticmethod
    def _apply_correlated_exposure(account: MinerAccount, trade_pair, position_type, value_usd: float, opening: bool) -> None:
        """Move `value_usd` of this pair's correlated exposure onto (opening) or off (closing) the account.

        Mirrors the bucketing in leverage_utils.compute_correlated_exposures: each leg's signed
        contribution lands on the gross long or gross short side, and the two are never netted.
        No-op for pairs in no correlation group, or when the caller did not supply the pair.
        """
        if trade_pair is None or position_type is None:
            return
        from vali_objects.utils.leverage_utils import get_correlation_legs
        signed_value = abs(value_usd) if position_type == OrderType.LONG else -abs(value_usd)
        for group_key, direction in get_correlation_legs(trade_pair):
            contribution = direction * signed_value
            sides = account.correlated_exposure_by_group.setdefault(group_key, [0.0, 0.0])
            side = 0 if contribution >= 0 else 1
            magnitude = abs(contribution)
            sides[side] = sides[side] + magnitude if opening else max(0.0, sides[side] - magnitude)

    @staticmethod
    def _apply_risk_capital(account: MinerAccount, trade_pair, value_usd: float, opening: bool) -> None:
        """Move `value_usd` of this pair, at its risk weight, onto (opening) or off (closing) the account."""
        if trade_pair is None:
            return
        from vali_objects.utils.leverage_utils import get_risk_weight
        weighted = abs(value_usd) * get_risk_weight(trade_pair)
        account.risk_capital_used = (account.risk_capital_used + weighted if opening
                                     else max(0.0, account.risk_capital_used - weighted))

    def process_order_buy(self, hotkey: str, order_value_usd: float, borrowed_amount: float, fee_usd: float = 0, trade_pair_category: Optional[TradePairCategory] = None, trade_pair=None, position_type=None) -> None:
        """
        Process buy order. Check buying_power and track capital_used.

        Args:
            hotkey: Miner's hotkey
            order_value_usd: Order value in USD (full leveraged value)
            borrowed_amount: Amount borrowed (calculated by caller, equities only)
            fee_usd: Transaction fee in USD
            trade_pair_category: Asset class of the order's trade pair. Required to maintain
                capital_used_by_class. Optional for backward compat with callers that haven't
                been updated yet; if None, capital_used_by_class is not updated for this order.
            trade_pair: The order's trade pair, and position_type its direction. Required to
                maintain correlated_exposure_by_group; if either is None it is left untouched.

        Raises: SignalException if insufficient buying power
        """
        account = self.get_or_create(hotkey)
        order_value_usd = abs(order_value_usd)
        borrowed_amount = abs(borrowed_amount)

        with self._accounts_lock:
            tolerance = 0.001  # floating point errors
            if order_value_usd + fee_usd * account.multiplier > account.buying_power + tolerance:
                raise SignalException(
                    f"Insufficient buying power. Need ${order_value_usd + fee_usd * account.multiplier:.2f}, have ${account.buying_power:.2f}"
                )

            if account.asset_class == MinerAssetClass.EQUITIES and borrowed_amount > 0:
                account.total_borrowed_amount += borrowed_amount

            account.capital_used += order_value_usd
            account.total_fees_paid += fee_usd
            if trade_pair_category is not None:
                account.capital_used_by_class[trade_pair_category] = (
                    account.capital_used_by_class.get(trade_pair_category, 0.0) + order_value_usd
                )
            self._apply_correlated_exposure(account, trade_pair, position_type, order_value_usd, opening=True)
            self._apply_risk_capital(account, trade_pair, order_value_usd, opening=True)
            self._advance_peak_leverage_use(account)
            self._advance_peak_risk_leverage(account)

            self._save_accounts_to_disk()

            logger.info(
                f"[PROCESS ORDER BUY {hotkey}] ${order_value_usd:.2f}, capital_used: ${account.capital_used:.2f}, "
                f"buying_power: ${account.buying_power:.2f}, borrowed: ${borrowed_amount:.2f}"
            )

    @staticmethod
    def _advance_peak_leverage_use(account: MinerAccount) -> None:
        """Raise the account's peak leverage use to its use now, after a fill or a fee; never fails the caller."""
        try:
            account.peak_leverage_use = max(account.peak_leverage_use, account.leverage_use())
        except Exception as e:
            logger.error(f"[MINER_ACCOUNT] leverage use of {account.miner_hotkey} not measured: {e}")

    @staticmethod
    def _advance_peak_risk_leverage(account: MinerAccount) -> None:
        """Raise the account's peak risk leverage to what it is now, after an opening fill; never fails the caller."""
        try:
            account.peak_risk_leverage = max(account.peak_risk_leverage, account.risk_leverage())
        except Exception as e:
            logger.error(f"[MINER_ACCOUNT] risk leverage of {account.miner_hotkey} not measured: {e}")

    def process_order_sell(self, hotkey: str, entry_value_usd: float, realized_pnl: float, loan_repaid: float, fee_usd: float = 0, trade_pair_category: Optional[TradePairCategory] = None, unrealized_pnl_released: float = 0.0, trade_pair=None, position_type=None) -> None:
        """
        Process sell/close order. Free capital_used, compound realized PNL to balance.

        Args:
            hotkey: Miner's hotkey
            entry_value_usd: Original entry value of the position being closed (full leveraged value)
            realized_pnl: Realized PNL from this sale (raw, unmultiplied)
            loan_repaid: Amount of loan repaid (calculated by caller, equities only)
            fee_usd: Transaction fee in USD
            trade_pair_category: Asset class of the position being closed. Required to maintain
                capital_used_by_class. Optional for backward compat; if None, the per-class
                bookkeeping is not adjusted for this close.
            trade_pair: The closed position's trade pair, and position_type its direction.
                Required to release correlated_exposure_by_group; if either is None it is
                left untouched.
            unrealized_pnl_released: The portion of account.unrealized_pnl attributable to the
                closed quantity (prev position unrealized_pnl minus remaining after close).
        """
        account = self.get_or_create(hotkey)
        entry_value_usd = abs(entry_value_usd)
        loan_repaid = abs(loan_repaid)

        with self._accounts_lock:
            # All asset classes: free capital and compound realized PNL
            account.capital_used = max(0.0, account.capital_used - entry_value_usd)
            account.total_realized_pnl += realized_pnl
            account.total_fees_paid += fee_usd
            account.unrealized_pnl -= unrealized_pnl_released
            if trade_pair_category is not None:
                account.capital_used_by_class[trade_pair_category] = max(
                    0.0, account.capital_used_by_class.get(trade_pair_category, 0.0) - entry_value_usd
                )
            self._apply_correlated_exposure(account, trade_pair, position_type, entry_value_usd, opening=False)
            self._apply_risk_capital(account, trade_pair, entry_value_usd, opening=False)

            if account.asset_class == MinerAssetClass.EQUITIES and loan_repaid > 0:
                # Clamp to actual borrowed amount and repay
                loan_repaid = min(loan_repaid, account.total_borrowed_amount)
                account.total_borrowed_amount -= loan_repaid
            # A realized loss shrinks the balance the remaining positions are measured against
            self._advance_peak_leverage_use(account)

            self._save_accounts_to_disk()

            logger.info(
                f"[PROCESS ORDER SELL {hotkey}] entry_value=${entry_value_usd:.2f}, pnl=${realized_pnl:.2f}, "
                f"loan_repaid=${loan_repaid:.2f}, balance=${account.balance:.2f}, buying_power=${account.buying_power:.2f}"
            )

    def get_total_borrowed_amount(self, hotkey: str) -> float:
        """Get total borrowed amount for a miner."""
        account = self.get_account(hotkey)
        if not account:
            return 0.0
        return account.total_borrowed_amount

    def process_fees(self, hotkey_to_fee: Dict[str, float]) -> None:
        """Batch update total_fees_paid for multiple hotkeys. Saves to disk once at the end."""
        with self._accounts_lock:
            for hotkey, fee_usd in hotkey_to_fee.items():
                account = self.get_or_create(hotkey)
                account.total_fees_paid += fee_usd
                self._advance_peak_leverage_use(account)  # a fee shrinks the balance open positions are measured on
            self._save_accounts_to_disk()

    def process_dividend_income(self, hotkey_to_credit: Dict[str, float]) -> None:
        """Batch update total_dividend_income for multiple hotkeys. Saves to disk once."""
        with self._accounts_lock:
            for hotkey, credit_usd in hotkey_to_credit.items():
                account = self.get_or_create(hotkey)
                account.total_dividend_income += credit_usd
            self._save_accounts_to_disk()

    # ==================== Daily Open Snapshot ====================

    def take_account_snapshot(
        self,
        hotkey: Optional[str] = None,
        timestamp_ms: Optional[int] = None,
        reset_snapshot: bool = False,
        update_daily_open: bool = False,
    ) -> int:
        """Snapshot account state at the current (or given) UTC day open.

        Args:
            hotkey: If provided, snapshot only this account (returns 0 if it does not exist).
                    If None, snapshot all non-eliminated accounts.
            timestamp_ms: Timestamp used to derive day_open_ms. Defaults to now.
            reset_snapshot: If True, unconditionally overwrite daily_open_snapshot
                             (e.g. new/reset accounts).
            update_daily_open: If True, update daily_open_snapshot when a new day is detected.
                               Should only be passed True when firing at the top of the UTC day
                               (hour == 0) to avoid recording a mid-day value as the day open.

        Returns the number of snapshots recorded.
        """
        start_ms = TimeUtil.now_in_millis()
        if timestamp_ms is None:
            timestamp_ms = start_ms
        timestamp_ms = round(timestamp_ms / 1000) * 1000

        to_log: list[tuple[str, dict]] = []
        with self._accounts_lock:
            if hotkey is not None:
                account = self.accounts.get(hotkey)
                if account is None:
                    logger.warning(f"[MINER_ACCOUNT] take_account_snapshot: unknown hotkey {hotkey}, no snapshot taken")
                    return 0
                targets = [account]
            else:
                targets = [a for a in self.accounts.values() if a.miner_bucket != MinerBucket.ELIMINATED]
            for account in targets:
                snapshot = AccountSnapshot(
                    snapshot_ms=timestamp_ms,
                    account_size=account.get_account_size(),
                    balance=account.balance,
                    equity=account.equity,
                )
                stored = account.daily_open_snapshot
                stored_day_open_ms = TimeUtil.get_start_of_day_ms(stored.snapshot_ms) if stored else None
                current_day_open_ms = TimeUtil.get_start_of_day_ms(timestamp_ms)
                if reset_snapshot or (update_daily_open and (stored_day_open_ms is None or current_day_open_ms > stored_day_open_ms)):
                    account.daily_open_snapshot = snapshot
                to_log.append((account.miner_hotkey, snapshot.to_dict()))

        self._save_accounts_to_disk()

        for miner_hotkey, entry in to_log:
            ValiBkpUtils.log_snapshot(miner_hotkey, entry, self.running_unit_tests)

        count = len(to_log)
        elapsed_ms = TimeUtil.now_in_millis() - start_ms
        logger.info(f"Recorded snapshots for {count} miners at {timestamp_ms} in {elapsed_ms}ms")
        return count

    # ==================== Rebuild From Positions ====================

    @staticmethod
    def compute_account_state_from_positions(positions: list, hotkey: str = "") -> 'MinerAccount':
        """Compute position-derived account state from a list of positions.

        Returns a MinerAccount populated with realized PnL, fees, capital used,
        borrowed amount, per-class capital breakdown and correlated exposure. All other
        fields are left at their defaults (collateral_records, asset_class, etc. are not set).
        """
        from vali_objects.utils.leverage_utils import compute_correlated_exposures, get_risk_weight
        account = MinerAccount(miner_hotkey=hotkey)
        open_positions = []
        for position in positions:
            account.total_realized_pnl += position.realized_pnl
            account.unrealized_pnl += position.unrealized_pnl
            account.total_fees_paid += position.total_fees
            if not position.is_closed_position:
                open_positions.append(position)
                position_value = abs(position.net_value)
                account.capital_used += position_value
                account.total_borrowed_amount += position.margin_loan
                category = position.trade_pair.trade_pair_category
                account.capital_used_by_class[category] = account.capital_used_by_class.get(category, 0.0) + position_value
                account.risk_capital_used += position_value * get_risk_weight(position.trade_pair)
        account.correlated_exposure_by_group = {
            group_key: [longs, shorts]
            for group_key, (longs, shorts) in compute_correlated_exposures(open_positions).items()
        }
        return account

    def rebuild_account_state_from_positions(self, hotkey: str, positions: List['Position']) -> None:
        """Rebuild a miner's account state from their current positions.

        Resets all position-derived fields then recomputes them from positions.
        Preserves all non-computed fields (collateral_records, asset_class, hl_address,
        daily_open_snapshot, miner_bucket, max_return).
        """
        computed = self.compute_account_state_from_positions(positions, hotkey=hotkey)

        with self._accounts_lock:
            account = self.get_or_create(hotkey)
            account.reset_account_fields()
            account.total_realized_pnl = computed.total_realized_pnl
            account.unrealized_pnl = computed.unrealized_pnl
            account.total_fees_paid = computed.total_fees_paid
            account.capital_used = computed.capital_used
            account.total_borrowed_amount = computed.total_borrowed_amount
            account.capital_used_by_class = computed.capital_used_by_class
            account.correlated_exposure_by_group = computed.correlated_exposure_by_group
            account.risk_capital_used = computed.risk_capital_used
            self._save_accounts_to_disk()

        logger.info(
            f"[REBUILD {hotkey}] capital_used=${account.capital_used:.2f}, "
            f"realized_pnl=${account.total_realized_pnl:.2f}, "
            f"fees_paid=${account.total_fees_paid:.2f}, "
            f"balance=${account.balance:.2f}"
        )

    # ==================== Asset Selection ====================

    @staticmethod
    def _parse_asset_selections(data: Dict[str, str]) -> Dict[str, MinerAssetClass]:
        """Hotkey -> asset class string, as in the legacy file, to enums; unknown and empty values are skipped."""
        selections = {}
        for hotkey, asset_class_str in data.items():
            if not asset_class_str:
                continue
            try:
                selections[hotkey] = MinerAssetClass(asset_class_str)
            except ValueError:
                logger.warning(f"Unknown asset_class '{asset_class_str}' for {hotkey}; skipping")
        return selections

    def get_asset_selection(self, hotkey: str) -> Optional[MinerAssetClass]:
        """The asset class a miner selected, or None."""
        with self._accounts_lock:
            account = self.accounts.get(hotkey)
            return account.asset_class if account else None

    def get_asset_selections(self) -> Dict[str, MinerAssetClass]:
        """The asset class of every miner that selected one, by hotkey."""
        with self._accounts_lock:
            return {hotkey: account.asset_class for hotkey, account in self.accounts.items()
                    if account.asset_class is not None}

    def process_asset_selection_request(self, asset_selection: str, miner: str, overwrite: bool = False) -> Dict[str, Any]:
        """
        Select a miner's asset class. The other validators take it with the account from the mothership's checkpoint;
        a subaccount's also comes with its registration, and a standard account's with its opening.

        Args:
            asset_selection: The asset class to select (case insensitive)
            miner: The miner's hotkey
            overwrite: Replace an existing selection if True; otherwise a selection is immutable

        Returns:
            Dict with successfully_processed and a success_message or error_message
        """
        try:
            if not MinerAssetClass.is_valid(asset_selection):
                valid_classes = [c.value for c in MinerAssetClass]
                return {
                    'successfully_processed': False,
                    'error_message': f'Invalid asset class. Valid options are: {", ".join(valid_classes)}'
                }
            asset_class = MinerAssetClass(asset_selection.lower())

            with self._accounts_lock:
                current = self.get_asset_selection(miner)
                if current is not None and not overwrite:
                    return {
                        'successfully_processed': False,
                        'error_message': f'Asset class already selected: {current.value}. Cannot change selection.'
                    }
                account = self.get_or_create(miner)
                account.asset_class = asset_class
                self._save_accounts_to_disk()
                # The asset class sets the multiplier, so the buying power moves with it
                balance, buying_power = account.balance, account.buying_power

            if current is not None:
                message = f'Miner {miner} successfully updated asset class from {current.value} to {asset_selection}'
            else:
                message = f'Miner {miner} successfully selected asset class: {asset_selection}'
            logger.info(f"{message} (balance: ${balance:.2f}, buying_power: ${buying_power:.2f})")

            return {'successfully_processed': True, 'success_message': message}

        except Exception as e:
            logger.error(f"Error processing asset selection request for miner {miner}: {e}")
            return {
                'successfully_processed': False,
                'error_message': 'Internal server error processing asset selection request'
            }

    def delete_asset_selection(self, hotkey: str) -> Dict[str, Any]:
        """Clear a miner's asset class so it can select again, as when a subaccount creation is rolled back. The
        account itself stays; nothing selected counts as done."""
        try:
            with self._accounts_lock:
                if self.get_asset_selection(hotkey) is not None:
                    self.accounts[hotkey].asset_class = None
                    self._save_accounts_to_disk()
                    logger.info(f"Deleted the asset selection of {hotkey}")
            return {
                'successfully_processed': True,
                'success_message': f'Successfully deleted asset selection for miner {hotkey}'
            }
        except Exception as e:
            logger.error(f"Error deleting the asset selection of {hotkey}: {e}")
            return {
                'successfully_processed': False,
                'error_message': 'Internal server error deleting asset selection'
            }
