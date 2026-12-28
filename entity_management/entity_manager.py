# developer: jbonilla
# Copyright � 2024 Taoshi Inc
"""
EntityManager - Core business logic for entity miner management.

This manager handles all business logic for entity operations including:
- Entity registration and tracking
- Subaccount creation with monotonic IDs
- Subaccount status management (active/eliminated)
- Collateral verification (placeholder)
- Slot allowance checking
- Thread-safe operations with proper locking

Pattern follows ChallengePeriodManager:
- Manager holds all business logic
- Server wraps this and exposes via RPC
- Local dicts (NOT IPC) for performance
- Disk persistence via JSON
"""
import math
import re
import uuid
import time
import threading
from contextlib import contextmanager
from typing import Dict, Optional, Tuple, List, Set
from pydantic import BaseModel, Field

import template.protocol
from entity_management.entity_utils import (
    attach_correlated_exposure_report,
    is_instant_funded,
    is_on_promotion_rules,
    is_synthetic_hotkey,
    parse_synthetic_hotkey,
    pro_account_size_error,
    pro_payout_scale,
    registration_cpt,
    subaccount_creation_error,
)
from vali_objects.miner_account import MinerAccountClient
from vali_objects.miner_account.account_snapshot import read_all_snapshots, DEFAULT_TOLERANCE_MS
from vali_objects.miner_account.standard_miner import StandardMinerAccount
from vali_objects.utils.entity_collateral.entity_collateral_client import EntityCollateralClient
from vali_objects.utils.leverage_utils import tier_change_lowers_a_limit
from vali_objects.utils.vali_bkp_utils import ValiBkpUtils
from vali_objects.utils.vali_utils import ValiUtils
from datetime import datetime, timezone
from vali_objects.vali_config import ValiConfig, RPCConnectionMode
from vali_objects.enums.miner_asset_class_enum import MinerAssetClass
from vali_objects.vali_dataclasses.ledger.perf.perf_ledger_client import PerfLedgerClient
from vali_objects.validator_broadcast_base import ValidatorBroadcastBase
from vali_objects.utils.elimination.elimination_client import EliminationClient
from vali_objects.challenge_period.challengeperiod_client import ChallengePeriodClient
from vali_objects.enums.account_type_enum import AccountType
from vali_objects.enums.drawdown_criteria_enum import DrawdownCriteria
from vali_objects.enums.entity_role_enum import EntityRole
from vali_objects.statistics.miner_statistics_client import MinerStatisticsClient
from vali_objects.position_management.position_manager_client import PositionManagerClient
from vali_objects.vali_dataclasses.ledger.debt.debt_ledger import WeeklyPayoutContext, apply_deferral
from vali_objects.vali_dataclasses.ledger.debt.debt_ledger_client import DebtLedgerClient
from vali_objects.contract.contract_client import ContractClient
from vali_objects.utils.asset_selection.asset_selection_client import AssetSelectionClient
from vali_objects.utils.limit_order.limit_order_client import LimitOrderClient
from vali_objects.enums.miner_bucket_enum import MinerBucket
from time_util.time_util import MS_IN_24_HOURS, TimeUtil
from vanta_api.websocket_notifier import WebSocketNotifierClient
from shared_objects.log import logger

# Allowed characters for a client-supplied idempotency key. A prop_accounts
# uuid (hex + hyphens) is a strict subset of this.
_CLIENT_REF_RE = re.compile(r'^[a-z0-9_.:-]{1,64}\Z')


class SubaccountInfo(BaseModel):
    """Data structure for a single subaccount."""
    subaccount_id: int = Field(description="Monotonically increasing ID")
    subaccount_uuid: str = Field(description="Unique UUID for this subaccount")
    synthetic_hotkey: str = Field(description="Synthetic hotkey: {entity_hotkey}_{subaccount_id}")
    status: str = Field(default="active", description="Status: active, eliminated, or unknown")
    created_at_ms: int = Field(description="Timestamp when subaccount was created")
    eliminated_at_ms: Optional[int] = Field(default=None, description="Timestamp when subaccount was eliminated")
    account_size: float = Field(description="Live trading account size in USD")
    standard_account_size: Optional[float] = Field(default=None, description="Account size on the standard track, snapshotted at pro promotion")
    pro_account_size: Optional[float] = Field(default=None, description="Account size granted for the pro account, set at pro promotion")
    reg_fee_theta: float = Field(default=0.0, description="Cost of registration fee in theta")
    reg_fee_slashed_ms: Optional[float] = Field(default=None, description="Timestamp when registration fee was paid")
    pro_fee_theta: float = Field(default=0.0, description="Theta assessed so far for the pro account size granted above the standard size")
    pro_fee_theta_pending: float = Field(default=0.0, description="Portion of the pro promotion fee charged but not yet slashed on-chain")
    asset_class: str = Field(description="Asset class selection (immutable once set)")
    drawdown_criteria: str = Field(default="trailing", description="Drawdown rules: 'trailing' or 'static' (immutable once set)")
    intraday_drawdown_threshold: Optional[float] = Field(default=None, description="Chosen intraday drawdown threshold (daily loss limit) as a fraction, applied in every bucket (immutable once set). None keeps each bucket's default")
    eod_hwm_threshold: Optional[float] = Field(default=None, description="Chosen EOD high-water-mark drawdown threshold as a fraction (PRO_CHALLENGE_FROM_STANDARD creation only, immutable once set). None keeps each bucket's default")
    payout_scale: Optional[float] = Field(default=None, description="Payout multiplier for PRO_CHALLENGE_FROM_STANDARD, set to ValiConfig.GROW_DIRECT_CREATION_PAYOUT_MULTIPLIER on Instant Funded creation, or with the first pro size granted to a subaccount created from ValiConfig.SUBACCOUNT_PROMOTION_RULES_START_MS on (immutable once set). None uses ValiConfig.PRO_TRANSITION_PAYOUT_MULTIPLIER")
    initial_bucket: Optional[str] = Field(default=None, description="MinerBucket the subaccount was created into. None means SUBACCOUNT_CHALLENGE")
    account_type: str = Field(default="standard", description="Account tier: 'standard' or 'pro'. Set to 'pro' only by admin promotion")
    leverage_tier: Optional[int] = Field(default=None, description="Standard leverage tier 1 to 3 (Base, Boost I, Boost II). None for HL-linked subaccounts; a standard subaccount with None trades tier 0 (each limit is max of its legacy value and Base)")
    hl_address: Optional[str] = Field(default=None, description="Hyperliquid address for HL tracking subaccounts")
    payout_address: Optional[str] = Field(default=None, description="EVM address (0x + 40 hex) for USDC payouts")
    client_ref: Optional[str] = Field(default=None, description="Caller-supplied idempotency key, unique per (entity_hotkey, client_ref). Normalized lowercase, <=64 chars.")

    @property
    def instant_funded(self) -> bool:
        return is_instant_funded(self.initial_bucket)

    # Note: Challenge period tracking has been migrated to ChallengePeriodManager
    # Synthetic hotkeys are added to challenge period bucket and evaluated via inspect()


class EntityData(BaseModel):
    """Data structure for an entity."""
    entity_hotkey: str = Field(description="The VANTA_ENTITY_HOTKEY")
    subaccounts: Dict[int, SubaccountInfo] = Field(default_factory=dict, description="Map subaccount_id -> SubaccountInfo")
    next_subaccount_id: int = Field(default=0, description="Next subaccount ID to assign (monotonic)")
    registered_at_ms: int = Field(description="Timestamp when entity was registered")
    endpoint_url: Optional[str] = Field(default=None, description="Public-facing endpoint URL for this entity miner")
    roles: List[str] = Field(default_factory=lambda: [EntityRole.ENTITY_MINER.value], description="EntityRole values this entity registered for. Entities registered before roles existed are entity miners")
    pem_take: Optional[float] = Field(default=None, description="Profit share of a permissionless entity miner, set when it registers the role")
    pem_registered_at_ms: Optional[int] = Field(default=None, description="Timestamp when the permissionless_entity_miner role was registered")
    fee_waived_roles: List[str] = Field(default_factory=list, description="Roles registered without the registration fee because the hotkey was on the entity whitelist")
    pem_closed_at_ms: Optional[int] = Field(default=None, description="When the permissionless entity miner closed itself (POST /entity/close); never undone")
    pem_blacklisted_at_ms: Optional[int] = Field(default=None, description="When an admin blacklisted the permissionless entity miner; None when not blacklisted")
    pem_status_updated_ms: Optional[int] = Field(default=None, description="When the mothership last changed pem_closed_at_ms or pem_blacklisted_at_ms: a peer takes the status with the later time, so a cleared blacklist reaches it too")

    class Config:
        arbitrary_types_allowed = True

    def has_role(self, role: EntityRole) -> bool:
        """True if this entity registered for `role`."""
        return role.value in self.roles

    @property
    def pem_active(self) -> bool:
        """Holds the permissionless_entity_miner role and has neither closed nor been blacklisted: validators accept
        the orders it relays, traders may name it as their referral, and it is paid its referral and terminal shares."""
        return (self.has_role(EntityRole.PERMISSIONLESS_ENTITY_MINER) and self.pem_closed_at_ms is None
                and self.pem_blacklisted_at_ms is None)

    @property
    def occupies_entity_slot(self) -> bool:
        """Counts toward MAX_REGISTERED_ENTITIES: every entity except one holding only the permissionless entity miner
        role that has closed or been blacklisted, which frees its slot."""
        return self.has_role(EntityRole.ENTITY_MINER) or self.pem_active

    def get_active_subaccounts(self) -> List[SubaccountInfo]:
        """Get all active subaccounts."""
        return [sa for sa in self.subaccounts.values() if sa.status == "active"]

    def get_eliminated_subaccounts(self) -> List[SubaccountInfo]:
        """Get all eliminated subaccounts."""
        return [sa for sa in self.subaccounts.values() if sa.status == "eliminated"]

    def get_synthetic_hotkey(self, subaccount_id: int) -> Optional[str]:
        """Get synthetic hotkey for a subaccount ID."""
        sa = self.subaccounts.get(subaccount_id)
        return sa.synthetic_hotkey if sa else None


# A permissionless entity miner's closed and blacklisted status, and when the mothership last changed it
PEM_STATUS_FIELDS = ("pem_closed_at_ms", "pem_blacklisted_at_ms", "pem_status_updated_ms")


class EntityManager(ValidatorBroadcastBase):
    """
    Entity Manager - Contains all business logic for entity miner management.

    This manager is wrapped by EntityServer which exposes methods via RPC.
    All heavy logic resides here - server delegates to this manager.

    Pattern:
    - Server holds a `self._manager` instance
    - Server delegates all RPC methods to manager methods
    - Manager creates its own clients internally (forward compatibility)
    - Local dicts (NOT IPC) for fast access
    - Thread-safe operations with locks
    """

    def __init__(
        self,
        *,
        is_backtesting=False,
        running_unit_tests: bool = False,
        connection_mode: RPCConnectionMode = RPCConnectionMode.RPC,
        config=None
    ):
        """
        Initialize EntityManager.

        Args:
            is_backtesting: Whether running in backtesting mode
            running_unit_tests: Whether running in test mode
            connection_mode: RPCConnectionMode.LOCAL for tests, RPCConnectionMode.RPC for production
            config: Validator config (for netuid, wallet) - optional, used for broadcasting
        """
        self.is_backtesting = is_backtesting
        self.running_unit_tests = running_unit_tests
        self.connection_mode = connection_mode

        # Determine is_testnet before calling ValidatorBroadcastBase.__init__
        # This prevents wallet creation blocking in ValidatorBroadcastBase
        is_testnet = (config.netuid in (116, 171)) if (config and hasattr(config, 'netuid')) else False

        # ValidatorBroadcastBase derives is_mothership internally
        # CRITICAL: Pass running_unit_tests AND is_testnet to prevent blocking wallet creation
        super().__init__(
            running_unit_tests=running_unit_tests,
            is_testnet=is_testnet,
            connection_mode=connection_mode,
            config=config
        )

        # Local dicts (NOT IPC managerized) - much faster!
        self.entities: Dict[str, EntityData] = {}

        # Reverse index: UUID -> synthetic hotkey for O(1) lookups
        self._uuid_to_hotkey: Dict[str, str] = {}

        # Reverse index: HL address -> synthetic hotkey for O(1) lookups
        self._hl_address_to_synthetic: Dict[str, str] = {}

        # Per-entity locking strategy for better concurrency
        # Master lock protects the entities dict structure and the entity_locks dict
        # Use RLock (reentrant) to allow methods to call each other within locked contexts
        self._entities_lock = threading.RLock()
        self._entity_whitelist_lock = threading.Lock()
        # Hotkeys whose registration is between its checks and its commit (the chain slash runs outside any lock)
        self._registrations_in_progress: Set[str] = set()

        # Per-entity locks: only serialize operations on the same entity
        # Operations on different entities can run concurrently
        self._entity_locks: Dict[str, threading.RLock] = {}

        # Store testnet flag (redundant with ValidatorBroadcastBase but kept for clarity)
        self.is_testnet = is_testnet

        # Create DebtLedgerClient with connect_immediately=False to defer connection
        self._debt_ledger_client = DebtLedgerClient(
            connection_mode=connection_mode,
            connect_immediately=False,
            running_unit_tests=running_unit_tests
        )

        # Create PerfLedgerClient with connect_immediately=False to defer connection
        self._perf_ledger_client = PerfLedgerClient(
            connection_mode=connection_mode,
            connect_immediately=False,
            running_unit_tests=running_unit_tests
        )

        # Create EliminationClient with connect_immediately=False to defer connection
        self._elimination_client = EliminationClient(
            connection_mode=connection_mode,
            connect_immediately=False,
            running_unit_tests=running_unit_tests
        )

        # Create ChallengePeriodClient with connect_immediately=False to defer connection
        self._challenge_period_client = ChallengePeriodClient(
            connection_mode=connection_mode,
            running_unit_tests=running_unit_tests
        )

        # Create MinerStatisticsClient with connect_immediately=False to defer connection
        self._statistics_client = MinerStatisticsClient(
            connection_mode=connection_mode,
            connect_immediately=False,
            running_unit_tests=running_unit_tests
        )

        # Create PositionManagerClient with connect_immediately=False to defer connection
        self._position_client = PositionManagerClient(
            connection_mode=connection_mode,
            connect_immediately=False,
            running_unit_tests=running_unit_tests
        )

        # Create ContractClient for collateral verification and slashing
        self._contract_client = ContractClient(
            connection_mode=connection_mode,
            connect_immediately=False,
            running_unit_tests=running_unit_tests
        )

        self._entity_collateral_client = EntityCollateralClient(
            connection_mode=connection_mode,
            connect_immediately=False,
            running_unit_tests=running_unit_tests
        )

        # Create MinerAccountClient for setting subaccount miner account size
        self._miner_account_client = MinerAccountClient(
            connection_mode=connection_mode,
            connect_immediately=False
        )

        # Create AssetSelectionClient for asset class selection
        self._asset_selection_client = AssetSelectionClient(
            connection_mode=connection_mode,
            connect_immediately=False,
            running_unit_tests=running_unit_tests
        )

        # Create LimitOrderClient for unfilled limit orders
        self._limit_order_client = LimitOrderClient(
            connection_mode=connection_mode,
            connect_immediately=False,
            running_unit_tests=running_unit_tests
        )

        # Create WebSocketNotifierClient for real-time dashboard updates
        self._websocket_client = WebSocketNotifierClient(
            connection_mode=connection_mode,
            connect_immediately=False
        )

        self.ENTITY_FILE = ValiBkpUtils.get_entity_file_location(running_unit_tests=running_unit_tests)

        # Hotkeys whose registration fee is waived, per role: {hotkey: {"roles": [...], "note": str, "added_at_ms": int}}.
        # Kept on the mothership, the only validator that registers entities, and not broadcast.
        self.ENTITY_WHITELIST_FILE = ValiBkpUtils.get_entity_whitelist_file_location(running_unit_tests=running_unit_tests)
        self.entity_whitelist: Dict[str, dict] = {}
        if not self.is_backtesting:
            self.entity_whitelist = ValiUtils.get_vali_json_file_dict(self.ENTITY_WHITELIST_FILE)

        # Load initial entities from disk
        if not self.is_backtesting:
            disk_data = ValiUtils.get_vali_json_file_dict(self.ENTITY_FILE)
            self.entities = self.parse_checkpoint_dict(disk_data)

            # Build UUID -> hotkey and HL address -> synthetic reverse indices
            for entity_data in self.entities.values():
                for subaccount in entity_data.subaccounts.values():
                    self._uuid_to_hotkey[subaccount.subaccount_uuid] = subaccount.synthetic_hotkey
                    # TODO: remove after all validators have migrated
                    if subaccount.status == 'admin':
                        subaccount.status = 'active'
                        subaccount.reg_fee_theta = 0.0
                        if subaccount.reg_fee_slashed_ms is None:
                            subaccount.reg_fee_slashed_ms = float(subaccount.created_at_ms)
                    if subaccount.hl_address and subaccount.status in ('active', 'pending'):
                        normalized_hl = self._normalize_hl_address(subaccount.hl_address)
                        if normalized_hl:
                            self._hl_address_to_synthetic[normalized_hl] = subaccount.synthetic_hotkey

            # Recreate locks for all loaded entities
            for entity_hotkey in self.entities.keys():
                self._entity_locks[entity_hotkey] = threading.RLock()
            logger.info(f"[ENTITY_MANAGER] Loaded {len(self.entities)} entities from disk with per-entity locks")

        self._write_entities_from_memory_to_disk()

        logger.info("[ENTITY_MANAGER] EntityManager initialized")

    # ==================== Lock Management ====================

    @staticmethod
    def _normalize_hl_address(hl_address: Optional[str]) -> Optional[str]:
        """Canonical key form for HL address lookups/indexing."""
        if not isinstance(hl_address, str):
            return None
        return hl_address.lower()

    @staticmethod
    def _normalize_client_ref(client_ref: Optional[str]) -> Optional[str]:
        """Canonical key form for client_ref idempotency lookups.

        Returns None for anything not matching ^[a-z0-9_.:-]{1,64}$ after
        stripping and lowercasing, so a malformed/absent ref simply disables
        dedupe (fail-open to today's behavior) rather than claiming a slot.
        A prop_accounts uuid (36 chars) fits comfortably.
        """
        if not isinstance(client_ref, str):
            return None
        v = client_ref.strip().lower()
        if 1 <= len(v) <= 64 and _CLIENT_REF_RE.match(v):
            return v
        return None

    @staticmethod
    def _find_by_client_ref(entity_data, client_ref: str) -> Optional[SubaccountInfo]:
        """Linear scan for an existing subaccount with this (normalized) client_ref.

        Deliberately a scan over the entity's own subaccounts rather than a
        separate index: the data IS the index, so there is no rebuild-on-load
        path to forget and no elimination-pop that could wrongly release a
        claim. Matches ANY status (including eliminated) so a retry can never
        re-mint under a ref that was already consumed.
        """
        for sub in entity_data.subaccounts.values():
            if sub.client_ref is not None and sub.client_ref == client_ref:
                return sub
        return None

    def _get_entity_lock(self, entity_hotkey: str) -> threading.RLock:
        """
        Get or create a lock for a specific entity.

        This method is thread-safe and ensures each entity has its own lock.
        The master lock protects the entity_locks dict.

        Args:
            entity_hotkey: The entity hotkey

        Returns:
            RLock for this entity
        """
        entity_lock = self._entity_locks.get(entity_hotkey)
        if entity_lock is None:
            with self._entities_lock:
                entity_lock = self._entity_locks.get(entity_hotkey)
                if entity_lock is None:
                    entity_lock = threading.RLock()
                    self._entity_locks[entity_hotkey] = entity_lock
        return entity_lock

    # ==================== Core Business Logic ====================

    def register_entity(
        self,
        entity_hotkey: str,
        role: str = EntityRole.ENTITY_MINER.value,
        pem_take: Optional[float] = None
    ) -> Tuple[bool, str]:
        """
        Register a new entity, or add a role to a registered one.

        Each role is paid for on its own: the entity's collateral must cover the role's fee
        (ENTITY_REGISTRATION_FEE for entity_miner, PERMISSIONLESS_ENTITY_MINER_REGISTRATION_FEE for
        permissionless_entity_miner), which is slashed. A new entity counts toward
        MAX_REGISTERED_ENTITIES and must not already be a miner; adding a role to a registered entity
        does neither check.

        Args:
            entity_hotkey: The VANTA_ENTITY_HOTKEY
            role: EntityRole value to register
            pem_take: Profit share of a permissionless entity miner, from PEM_MIN_TAKE to PEM_MAX_TAKE inclusive.
                Required for permissionless_entity_miner, refused for entity_miner

        Returns:
            (success: bool, message: str)
        """
        if not EntityRole.is_valid(role):
            return False, f"Invalid role {role}. Must be one of {[r.value for r in EntityRole]}"
        is_pem = role == EntityRole.PERMISSIONLESS_ENTITY_MINER.value
        if is_pem:
            if (pem_take is None or isinstance(pem_take, bool) or not isinstance(pem_take, (int, float))
                    or not math.isfinite(pem_take) or not ValiConfig.PEM_MIN_TAKE <= pem_take <= ValiConfig.PEM_MAX_TAKE):
                return False, (f"pem_take must be from {ValiConfig.PEM_MIN_TAKE} to {ValiConfig.PEM_MAX_TAKE}, "
                               f"got {pem_take}")
            registration_fee = ValiConfig.PERMISSIONLESS_ENTITY_MINER_REGISTRATION_FEE
        else:
            if pem_take is not None:
                return False, f"pem_take only applies to the {EntityRole.PERMISSIONLESS_ENTITY_MINER.value} role"
            registration_fee = ValiConfig.ENTITY_REGISTRATION_FEE

        # Non-mothership slashes are dry runs, so registering here would skip the fee
        if not self.running_unit_tests and not self.is_mothership:
            return False, "Entity registration is only processed by the mothership validator"

        # Validators refuse the orders an eliminated relay sends (an elimination leaves the role in place), so the
        # role is not sold to one. Refused when the eliminations can't be read, before any fee is taken. An entity
        # that already holds the role skips it, so a retry of a registration that went through gets the "already
        # registered" refusal below rather than a lookup failure. Read without the master lock, as
        # is_permissionless_entity_miner does: roles are only ever added, so a stale read changes only which refusal
        # comes back, never whether a fee is taken
        known_entity = self.entities.get(entity_hotkey)
        if is_pem and not (known_entity is not None and known_entity.has_role(EntityRole.PERMISSIONLESS_ENTITY_MINER)):
            try:
                elimination = self._elimination_client.get_elimination(entity_hotkey)
            except Exception as e:
                logger.error(f"[ENTITY_MANAGER] Could not check whether {entity_hotkey} is eliminated: {e}")
                return False, "Unable to check whether the hotkey has been eliminated. Please try again shortly."
            if elimination is not None:
                return False, (f"{entity_hotkey} has been eliminated ({elimination['reason']}), so validators would "
                               f"refuse the orders it relays as a {role}. Register the role with a hotkey that has not "
                               f"been eliminated, or contact the team if you believe the elimination is in error.")

        # 1. Under the master lock: check, and reserve the hotkey so a concurrent registration of it is refused. The
        # chain slash below then runs with no lock held: holding the master lock across it stalled every entity
        # operation, and taking an entity lock inside it inverted the order eliminate_subaccount uses (entity, then
        # master), which could deadlock
        with self._entities_lock:
            if entity_hotkey in self._registrations_in_progress:
                return False, f"A registration of {entity_hotkey} is already in progress"
            existing_entity = self.entities.get(entity_hotkey)
            # Entities holding a slot (a permissionless entity miner that closed or was blacklisted frees its own),
            # counting new entities whose registration is in progress
            reserved = sum(1 for hk in self._registrations_in_progress if hk not in self.entities)
            slots_taken = sum(1 for entity in self.entities.values() if entity.occupies_entity_slot) + reserved
            if existing_entity is not None:
                if role in existing_entity.roles:
                    return False, f"Entity {entity_hotkey} already registered as {role}"
                # An entity that freed its slot takes one again by adding a role
                if not existing_entity.occupies_entity_slot and slots_taken >= ValiConfig.MAX_REGISTERED_ENTITIES:
                    return False, f"Maximum number of entities ({ValiConfig.MAX_REGISTERED_ENTITIES}) already registered. No new registrations allowed."
            else:
                if slots_taken >= ValiConfig.MAX_REGISTERED_ENTITIES:
                    return False, f"Maximum number of entities ({ValiConfig.MAX_REGISTERED_ENTITIES}) already registered. No new registrations allowed."

                positions = self._position_client.get_positions_for_one_hotkey(entity_hotkey)
                if positions and len(positions) > 0:
                    return False, f"Entity {entity_hotkey} is already used as a miner. Choose a new hotkey."

                # A standard miner's opened account makes the hotkey a miner before its first order
                if isinstance(self._miner_account_client.get_standard_account(entity_hotkey), StandardMinerAccount):
                    return False, f"Entity {entity_hotkey} is already used as a miner. Choose a new hotkey."
                # So does an account opening whose burn is not settled yet
                if self._contract_client.has_pending_burn(entity_hotkey) is True:
                    return False, f"Entity {entity_hotkey} is opening a trading account. Choose a new hotkey."

            # A whitelisted hotkey registers the role without the fee, and without holding collateral
            with self._entity_whitelist_lock:
                fee_waived = role in self.entity_whitelist.get(entity_hotkey, {}).get("roles", [])
            if fee_waived:
                registration_fee = 0
                logger.info(f"[ENTITY_MANAGER] {role} registration fee waived for whitelisted entity {entity_hotkey}")

            self._registrations_in_progress.add(entity_hotkey)

        try:
            # 2. No lock held: verify collateral and slash the fee on chain
            if not self.running_unit_tests and not fee_waived:
                try:
                    current_balance = self._contract_client.get_miner_collateral_balance(entity_hotkey)
                    if current_balance is None:
                        logger.warning(f"[ENTITY_MANAGER] Unable to verify collateral for {entity_hotkey} - balance check returned None")
                        return False, "Unable to verify collateral balance"

                    if current_balance < registration_fee:
                        logger.warning(
                            f"[ENTITY_MANAGER] Insufficient collateral for entity {entity_hotkey}: "
                            f"has {current_balance} theta, needs {registration_fee} theta"
                        )
                        return False, f"Insufficient collateral: has {current_balance} theta, needs {registration_fee} theta"

                    # A registered entity's collateral also backs its subaccounts: the fee must come out of what they
                    # do not require, read from the cache, which carries fees reserved but not yet slashed on chain.
                    # An entity registered since the last cache refresh has no entry yet: use the balance just read
                    if existing_entity is not None:
                        headroom = self._entity_collateral_client.get_entity_collateral_headroom(entity_hotkey)
                        if headroom is None:
                            headroom = max(0.0, current_balance - self._entity_collateral_client.compute_entity_required_collateral(entity_hotkey))
                        if headroom < registration_fee:
                            logger.warning(
                                f"[ENTITY_MANAGER] Insufficient collateral headroom for entity {entity_hotkey}: "
                                f"{headroom} theta beyond its subaccounts' requirement, needs {registration_fee} theta"
                            )
                            return False, (f"Insufficient collateral: {headroom:.4f} theta available beyond what your "
                                           f"subaccounts require, needs {registration_fee} theta")

                    # Reserve the fee in the collateral cache before slashing, as subaccount creation does, and
                    # refund it if the slash fails. Taking it off after the slash could take it twice: a cache refresh
                    # landing in between would already hold the post-slash balance. An entity not in the cache yet
                    # gets an entry, so adding another role right away can read it. A failed reservation is logged
                    # only: the refresh corrects the cache
                    reserved = False
                    try:
                        self._entity_collateral_client.offset_collateral_cache(
                            entity_hotkey, -registration_fee, balance_if_missing=current_balance)
                        reserved = True
                    except Exception as e:
                        logger.error(f"[ENTITY_MANAGER] Could not reserve the fee in the collateral cache for {entity_hotkey}: {e}")

                    # Slash registration fee
                    try:
                        slash_success = self._contract_client.slash_miner_collateral(
                            entity_hotkey, registration_fee, in_full=True)
                    except Exception:
                        slash_success = None
                        raise
                    finally:
                        if not slash_success and reserved:
                            try:
                                self._entity_collateral_client.offset_collateral_cache(entity_hotkey, registration_fee)
                            except Exception as e:
                                logger.error(f"[ENTITY_MANAGER] Could not refund the fee reservation for {entity_hotkey}: {e}")
                    if not slash_success:
                        logger.error(f"[ENTITY_MANAGER] Failed to slash registration fee for {entity_hotkey}")
                        return False, "Failed to slash registration fee"

                    logger.info(
                        f"[ENTITY_MANAGER] Slashed {registration_fee} theta {role} registration fee for entity {entity_hotkey}"
                    )

                except Exception as e:
                    logger.error(f"[ENTITY_MANAGER] Error verifying/slashing collateral for {entity_hotkey}: {e}")
                    return False, f"Error verifying collateral: {str(e)}"

            # 3. Under the master lock again: record the role. Role fields are only written under the master lock
            # (here, in sync_entity_data and in receive_entity_registration_update), so no entity lock is taken
            now_ms = TimeUtil.now_in_millis()
            with self._entities_lock:
                entity_data = self.entities.get(entity_hotkey)
                is_new = entity_data is None
                if is_new:
                    entity_data = EntityData(
                        entity_hotkey=entity_hotkey,
                        subaccounts={},
                        next_subaccount_id=0,
                        registered_at_ms=now_ms,
                        roles=[role],
                        pem_take=pem_take if is_pem else None,
                        pem_registered_at_ms=now_ms if is_pem else None,
                        fee_waived_roles=[role] if fee_waived else []
                    )
                    self.entities[entity_hotkey] = entity_data
                    # Create lock for this entity
                    self._entity_locks.setdefault(entity_hotkey, threading.RLock())
                else:
                    if role not in entity_data.roles:
                        entity_data.roles.append(role)
                    if fee_waived and role not in entity_data.fee_waived_roles:
                        entity_data.fee_waived_roles.append(role)
                    if is_pem:
                        entity_data.pem_take = pem_take
                        entity_data.pem_registered_at_ms = now_ms
                self._write_entities_from_memory_to_disk()
        finally:
            with self._entities_lock:
                self._registrations_in_progress.discard(entity_hotkey)

        if is_new:
            # Add entity hotkey to ENTITY bucket (4x dust weight)
            self._challenge_period_client.set_miner_bucket(
                entity_hotkey,
                MinerBucket.ENTITY,
                now_ms
            )

        # The other validators learn the entity and its roles from this broadcast; checkpoint sync is the backstop
        try:
            self.broadcast_entity_registration(entity_hotkey)
        except Exception as e:
            logger.error(f"[ENTITY_MANAGER] Failed to broadcast the registration of {entity_hotkey}: {e}")

        logger.info(
            f"[ENTITY_MANAGER] {'Registered entity' if is_new else 'Added role to entity'} {entity_hotkey} as {role}, "
            f"slashed {registration_fee} theta"
        )
        return True, (f"Entity registered successfully as {role} - "
                      + ("registration fee waived (whitelisted)" if fee_waived
                         else f"{registration_fee} theta registration fee slashed"))

    # ==================== Entity Whitelist ====================

    def get_entity_whitelist(self) -> Dict[str, dict]:
        """Hotkeys whose registration fee is waived: {hotkey: {"roles": [...], "note": str, "added_at_ms": int}}."""
        with self._entity_whitelist_lock:
            return {hotkey: dict(entry) for hotkey, entry in self.entity_whitelist.items()}

    def set_entity_whitelist_entry(self, hotkey: str, roles: List[str], note: Optional[str] = None) -> Tuple[bool, str]:
        """
        Add a hotkey to the entity whitelist, or replace its entry. register_entity waives the registration fee for
        each role listed. Removing or changing an entry later does not affect roles already registered.

        Mothership only: it is the only validator that registers entities, and the whitelist is not broadcast.
        """
        if not self.running_unit_tests and not self.is_mothership:
            return False, "The entity whitelist is only kept by the mothership validator"
        if not isinstance(hotkey, str) or not hotkey or is_synthetic_hotkey(hotkey):
            return False, f"Invalid hotkey {hotkey}"
        if (not isinstance(roles, list) or not roles
                or not all(EntityRole.is_valid(role) for role in roles)):
            return False, f"roles must be a non-empty list of {[r.value for r in EntityRole]}"
        if note is not None and (not isinstance(note, str) or len(note) > 256):
            return False, "note must be a string of at most 256 characters"

        entry = {"roles": sorted(set(roles)), "note": note, "added_at_ms": TimeUtil.now_in_millis()}
        with self._entity_whitelist_lock:
            self.entity_whitelist[hotkey] = entry
            if not self.is_backtesting:
                ValiBkpUtils.write_file(self.ENTITY_WHITELIST_FILE, self.entity_whitelist)
        logger.info(f"[ENTITY_MANAGER] Entity whitelist: {hotkey} -> {entry}")
        return True, f"{hotkey} whitelisted for {entry['roles']}"

    def remove_entity_whitelist_entry(self, hotkey: str) -> Tuple[bool, str]:
        """Remove a hotkey from the entity whitelist. Roles it already registered are kept. Mothership only."""
        if not self.running_unit_tests and not self.is_mothership:
            return False, "The entity whitelist is only kept by the mothership validator"
        with self._entity_whitelist_lock:
            if hotkey not in self.entity_whitelist:
                return False, f"{hotkey} is not on the entity whitelist"
            del self.entity_whitelist[hotkey]
            if not self.is_backtesting:
                ValiBkpUtils.write_file(self.ENTITY_WHITELIST_FILE, self.entity_whitelist)
        logger.info(f"[ENTITY_MANAGER] Entity whitelist: removed {hotkey}")
        return True, f"{hotkey} removed from the entity whitelist"

    # ==================== Permissionless entity miner status ====================

    def get_active_pem_takes(self) -> Dict[str, float]:
        """The take of each active permissionless entity miner (neither closed nor blacklisted): {hotkey: pem_take}.
        The weights pay referral and terminal shares to these only."""
        with self._entities_lock:
            return {hotkey: entity.pem_take for hotkey, entity in self.entities.items()
                    if entity.pem_active and entity.pem_take is not None}

    def get_pem_blacklist(self) -> Dict[str, dict]:
        """Blacklisted permissionless entity miners: {hotkey: {"blacklisted_at_ms": int}}."""
        with self._entities_lock:
            return {hotkey: {"blacklisted_at_ms": entity.pem_blacklisted_at_ms}
                    for hotkey, entity in self.entities.items() if entity.pem_blacklisted_at_ms is not None}

    def set_pem_blacklisted(self, hotkey: str, blacklisted: bool = True) -> Tuple[bool, str]:
        """
        Blacklist a permissionless entity miner, or with blacklisted=False lift its blacklist. While blacklisted,
        validators refuse the orders it relays, traders cannot name it as their referral, it is paid no referral or
        terminal share (those stay with the traders) and, if it holds no other role, its entity slot is free. Lifting
        it restores all of that, including the shares of the weeks it was blacklisted, which are then owed to it
        again. Mothership only; broadcast to the other validators.
        """
        if not self.running_unit_tests and not self.is_mothership:
            return False, "The blacklist is only changed on the mothership validator"
        with self._entities_lock:
            entity = self.entities.get(hotkey)
            if entity is None or not entity.has_role(EntityRole.PERMISSIONLESS_ENTITY_MINER):
                return False, f"{hotkey} is not a registered permissionless entity miner"
            if (entity.pem_blacklisted_at_ms is not None) == blacklisted:
                return False, f"{hotkey} is {'already' if blacklisted else 'not'} blacklisted"
            now_ms = TimeUtil.now_in_millis()
            if not blacklisted and not entity.occupies_entity_slot and entity.pem_closed_at_ms is None:
                slots_taken = sum(1 for e in self.entities.values() if e.occupies_entity_slot)
                if slots_taken >= ValiConfig.MAX_REGISTERED_ENTITIES:
                    return False, (f"Every entity slot ({ValiConfig.MAX_REGISTERED_ENTITIES}) is taken; lifting the "
                                   f"blacklist would take one more")
            entity.pem_blacklisted_at_ms = now_ms if blacklisted else None
            # Strictly later than the last change, so a peer takes it even when two land in the same millisecond
            entity.pem_status_updated_ms = max(now_ms, (entity.pem_status_updated_ms or 0) + 1)
            self._write_entities_from_memory_to_disk()
        logger.info(f"[ENTITY_MANAGER] Permissionless entity miner {hotkey} {'blacklisted' if blacklisted else 'removed from the blacklist'}")
        self.broadcast_entity_registration(hotkey)
        return True, f"{hotkey} {'blacklisted' if blacklisted else 'removed from the blacklist'}"

    def close_permissionless_entity_miner(self, hotkey: str) -> Tuple[bool, str]:
        """
        Close a permissionless entity miner at its own request, for good: validators refuse the orders it relays,
        traders cannot name it as their referral and it is paid no referral or terminal share from the next week on
        (those stay with the traders); if it holds no other role its entity slot is freed. Its role and its record stay.
        Mothership only; broadcast to the other validators.
        """
        if not self.running_unit_tests and not self.is_mothership:
            return False, "Permissionless entity miners are only closed on the mothership validator"
        with self._entities_lock:
            entity = self.entities.get(hotkey)
            if entity is None or not entity.has_role(EntityRole.PERMISSIONLESS_ENTITY_MINER):
                return False, f"{hotkey} is not a registered permissionless entity miner"
            if entity.pem_closed_at_ms is not None:
                return False, f"{hotkey} is already closed"
            now_ms = TimeUtil.now_in_millis()
            entity.pem_closed_at_ms = now_ms
            entity.pem_status_updated_ms = max(now_ms, (entity.pem_status_updated_ms or 0) + 1)
            self._write_entities_from_memory_to_disk()
        logger.info(f"[ENTITY_MANAGER] Permissionless entity miner {hotkey} closed")
        self.broadcast_entity_registration(hotkey)
        return True, f"Permissionless entity miner {hotkey} closed"

    def create_subaccount(
        self,
        entity_hotkey: str,
        account_size: float,
        asset_class: str,
        collateral_exempt: bool = False,
        hl_address: Optional[str] = None,
        payout_address: Optional[str] = None,
        drawdown_criteria: str = "trailing",
        client_ref: Optional[str] = None,
        leverage_tier: Optional[int] = None,
        intraday_drawdown_threshold: Optional[float] = None,
        bucket: Optional[str] = None,
        pro_account_size: Optional[float] = None,
        eod_hwm_threshold: Optional[float] = None,
    ) -> Tuple[bool, Optional[SubaccountInfo], str]:
        """Backward-compatible 3-tuple wrapper around create_subaccount_ex.

        Preserves the (success, info, message) contract that 25+ call sites and
        create_hl_subaccount already unpack. New callers that need the
        idempotency-duplicate flag should call create_subaccount_ex directly.
        """
        success, info, message, _duplicate = self.create_subaccount_ex(
            entity_hotkey, account_size, asset_class, collateral_exempt=collateral_exempt,
            hl_address=hl_address, payout_address=payout_address,
            drawdown_criteria=drawdown_criteria, client_ref=client_ref,
            leverage_tier=leverage_tier, intraday_drawdown_threshold=intraday_drawdown_threshold,
            bucket=bucket, pro_account_size=pro_account_size, eod_hwm_threshold=eod_hwm_threshold,
        )
        return success, info, message

    def create_subaccount_ex(
        self,
        entity_hotkey: str,
        account_size: float,
        asset_class: str,
        collateral_exempt: bool = False,
        hl_address: Optional[str] = None,
        payout_address: Optional[str] = None,
        drawdown_criteria: str = "trailing",
        client_ref: Optional[str] = None,
        leverage_tier: Optional[int] = None,
        intraday_drawdown_threshold: Optional[float] = None,
        bucket: Optional[str] = None,
        pro_account_size: Optional[float] = None,
        eod_hwm_threshold: Optional[float] = None,
    ) -> Tuple[bool, Optional[SubaccountInfo], str, bool]:
        """
        Create a new subaccount for an entity.

        Verifies entity has sufficient collateral for the requested account size
        and slashes the required amount as a subaccount registration fee.

        Returns a 4-tuple whose 4th element is `duplicate`: True when an existing
        subaccount was returned because `client_ref` matched a prior creation
        (no new subaccount, no slot, no theta consumed).

        Args:
            entity_hotkey: The VANTA_ENTITY_HOTKEY
            account_size: Starting account size in USD (max 100k; only a pro promotion changes it)
            asset_class: Asset class selection (immutable once set)
            collateral_exempt: If True, skip collateral slashing.
                   Exempt subaccounts are excluded from entity aggregation and payouts.
            leverage_tier: Standard leverage tier 1 to 3. Defaults to
                   ValiConfig.STANDARD_LEVERAGE_TIER_DEFAULT; not accepted for HL subaccounts.
            intraday_drawdown_threshold: One of ValiConfig.SUBACCOUNT_INTRADAY_DRAWDOWN_VALUES (e.g. 0.03).
                   None keeps each bucket's default. Instant Funded (SUBACCOUNT_FUNDED, PRO_CHALLENGE_FROM_STANDARD)
                   only accepts (and defaults to) ValiConfig.INSTANT_FUNDED_INTRADAY_DRAWDOWN_THRESHOLD.
            bucket: MinerBucket value from ValiConfig.SUBACCOUNT_CREATION_BUCKETS. None means SUBACCOUNT_CHALLENGE.
            pro_account_size: Required for pro buckets, rejected otherwise.
            eod_hwm_threshold: One of ValiConfig.SUBACCOUNT_EOD_DRAWDOWN_VALUES, Instant Funded only. None keeps the
                   bucket's default. A subaccount created into PRO_CHALLENGE_FROM_STANDARD is paid at
                   ValiConfig.GROW_DIRECT_CREATION_PAYOUT_MULTIPLIER.

        The registration fee is account_size / registration_cpt: the Instant Funded CPT for its EOD
        threshold when created into a funded bucket, else the standard CPT for its daily loss limit.

        Returns:
            (success: bool, subaccount_info: Optional[SubaccountInfo], message: str)
        """
        t_start = time.time()

        if isinstance(bucket, MinerBucket):
            bucket = bucket.value
        creation_error = subaccount_creation_error(bucket, account_size, pro_account_size,
                                                   eod_hwm_threshold, intraday_drawdown_threshold,
                                                   drawdown_criteria)
        if creation_error:
            return False, None, creation_error, False
        initial_bucket = MinerBucket(bucket) if bucket else MinerBucket.SUBACCOUNT_CHALLENGE

        if hl_address:
            if leverage_tier is not None:
                return False, None, "leverage_tier is not supported for Hyperliquid subaccounts", False
        else:
            if leverage_tier is None:
                leverage_tier = ValiConfig.STANDARD_LEVERAGE_TIER_DEFAULT
            if not ValiConfig.is_valid_standard_leverage_tier(leverage_tier):
                return False, None, f"Invalid leverage_tier: {leverage_tier}. Must be one of {list(ValiConfig.STANDARD_LEVERAGE_TIERS)}", False

        if intraday_drawdown_threshold is not None:
            if intraday_drawdown_threshold not in ValiConfig.SUBACCOUNT_INTRADAY_DRAWDOWN_VALUES:
                return False, None, (
                    f"Invalid intraday_drawdown_threshold: {intraday_drawdown_threshold}. "
                    f"Must be one of {ValiConfig.SUBACCOUNT_INTRADAY_DRAWDOWN_VALUES}"
                ), False

        if is_instant_funded(initial_bucket.value):
            # Only one value is accepted for now (see subaccount_creation_error); omitted means that value
            intraday_drawdown_threshold = ValiConfig.INSTANT_FUNDED_INTRADAY_DRAWDOWN_THRESHOLD
        payout_scale = (ValiConfig.GROW_DIRECT_CREATION_PAYOUT_MULTIPLIER
                        if initial_bucket == MinerBucket.PRO_CHALLENGE_FROM_STANDARD else None)

        # Validate account size (a finite positive number, at most MAX_SUBACCOUNT_ACCOUNT_SIZE)
        if (isinstance(account_size, bool) or not isinstance(account_size, (int, float))
                or not math.isfinite(account_size) or account_size <= 0):
            return False, None, f"Account size {account_size!r} must be a positive number", False
        if account_size > ValiConfig.MAX_SUBACCOUNT_ACCOUNT_SIZE:
            return False, None, (
                f"Account size ${account_size} exceeds maximum allowed "
                f"${ValiConfig.MAX_SUBACCOUNT_ACCOUNT_SIZE}"
            ), False

        required_min_theta = self._entity_collateral_client.compute_entity_required_collateral(entity_hotkey)

        # Map hl_all to all markets for non-hyperliquid TODO remove after migration
        if asset_class == "hl_all" and not hl_address:
            asset_class = "all_markets"

        normalized_client_ref = self._normalize_client_ref(client_ref)

        # Use per-entity lock: only operates on single entity
        entity_lock = self._get_entity_lock(entity_hotkey)
        with entity_lock, self._fee_holds(entity_hotkey) as hold_fee:
            entity_data = self.entities.get(entity_hotkey)
            if not entity_data:
                return False, None, f"Entity {entity_hotkey} not registered", False
            if not entity_data.has_role(EntityRole.ENTITY_MINER):
                return False, None, (f"Entity {entity_hotkey} is not registered as {EntityRole.ENTITY_MINER.value} "
                                     f"and cannot create subaccounts"), False

            # Idempotency: a repeat with the same (entity_hotkey, client_ref)
            # returns the already-created subaccount, charging nothing. Checked
            # under the same lock as id allocation below, and BEFORE the slot
            # check / collateral decrement / id allocation, so a duplicate
            # consumes no slot, no theta, and no id. No TOCTOU: the check and
            # the write at entity_data.subaccounts[...] = info happen inside the
            # one lock acquisition, unlike the HL index which checks and writes
            # under separate acquisitions.
            if normalized_client_ref is not None:
                existing = self._find_by_client_ref(entity_data, normalized_client_ref)
                if existing is not None:
                    return True, existing, (
                        f"Duplicate client_ref {normalized_client_ref}: returning existing "
                        f"subaccount {existing.subaccount_id} ({existing.synthetic_hotkey})"
                    ), True

            # Check slot allowance
            active_count = len(entity_data.get_active_subaccounts())
            if active_count >= ValiConfig.ENTITY_MAX_SUBACCOUNTS:
                return False, None, f"Entity {entity_hotkey} has reached maximum subaccounts ({ValiConfig.ENTITY_MAX_SUBACCOUNTS})", False

            # Registration fee: account_size / registration CPT (doubled for <=10k accounts)
            cpt = registration_cpt(account_size, initial_bucket.value, intraday_drawdown_threshold, eod_hwm_threshold)
            required_theta = account_size / cpt if not collateral_exempt else 0
            # A pro bucket is also charged the pro promotion fee (by apply_bucket_account_size below)
            pro_fee_theta = (ValiConfig.promotion_fee_theta(pro_account_size, account_size, intraday_drawdown_threshold)
                             if initial_bucket.is_pro and not collateral_exempt else 0)

            # Verify collateral balance, read under the lock so that two creations at once cannot spend the same theta,
            # and after the hold so that a withdrawal cannot spend it either
            hold_fee(required_theta + pro_fee_theta)
            current_balance = self._entity_collateral_client.get_cached_collateral(entity_hotkey)
            try:
                if not self.running_unit_tests:
                    t0 = time.time()

                    if current_balance is None:
                        logger.warning(f"[ENTITY_MANAGER] Unable to verify collateral for {entity_hotkey} - balance check returned None")
                        return False, None, "Unable to verify collateral balance", False

                    if current_balance < required_theta + pro_fee_theta:
                        logger.warning(
                            f"[ENTITY_MANAGER] Insufficient collateral for subaccount creation: "
                            f"entity {entity_hotkey} has {current_balance} theta, needs {required_theta + pro_fee_theta} theta "
                            f"to create new subaccount with ${account_size} account size"
                        )
                        return False, None, (
                            f"Insufficient collateral: has {current_balance} theta, needs {required_theta + pro_fee_theta} theta "
                            f"to create new subaccount with ${account_size} account size"
                        ), False

                    if current_balance - required_theta < required_min_theta:
                        logger.warning(
                            f"[ENTITY_MANAGER] {entity_hotkey} collateral after fee {current_balance - required_theta:.2f} < required {required_min_theta:.2f} theta (non-blocking)"
                        )

                # Reserve the fee in the collateral cache at creation; the daemon settles it on-chain
                if required_theta > 0:
                    self._entity_collateral_client.offset_collateral_cache(entity_hotkey, -required_theta)

                # Generate monotonic ID
                subaccount_id = entity_data.next_subaccount_id
                entity_data.next_subaccount_id += 1

                # Generate UUID and synthetic hotkey
                subaccount_uuid = str(uuid.uuid4())
                synthetic_hotkey = f"{entity_hotkey}_{subaccount_id}"

                # Process asset selection for synthetic hotkey
                t0 = time.time()
                asset_selection_result = self._asset_selection_client.process_asset_selection_request(
                    asset_selection=asset_class,
                    miner=synthetic_hotkey
                )

                if not asset_selection_result.get('successfully_processed', False):
                    logger.warning(
                        f"[ENTITY_MANAGER] Failed to process asset selection for {synthetic_hotkey}: "
                        f"{asset_selection_result.get('error_message', 'Unknown error')}"
                    )
                    entity_data.next_subaccount_id -= 1
                    self._asset_selection_client.delete_asset_selection(synthetic_hotkey)
                    return False, None, f"Failed to set asset selection {asset_class}", False
                logger.info(
                    f"[ENTITY_MANAGER] Asset selection '{asset_class}' set for {synthetic_hotkey}"
                )

                # Set account size for synthetic hotkey with explicit account_size parameter
                # This records the account size in the contract manager's miner_account_sizes
                t0 = time.time()
                set_size_success = self._miner_account_client.set_miner_account_size(
                    synthetic_hotkey,
                    collateral_balance_theta=account_size / cpt,
                    timestamp_ms=TimeUtil.now_in_millis(),
                    account_size=account_size,
                    bucket=initial_bucket
                )

                if not set_size_success:
                    logger.warning(
                        f"[ENTITY_MANAGER] Failed to set account size for {synthetic_hotkey}"
                    )
                    entity_data.next_subaccount_id -= 1
                    self._asset_selection_client.delete_asset_selection(synthetic_hotkey)
                    self._miner_account_client.delete_miner_account_size(synthetic_hotkey)
                    return False, None, "Failed to set account size for subaccount creation", False
                logger.info(
                    f"[ENTITY_MANAGER] Set account size {account_size} for {synthetic_hotkey}"
                )

                if leverage_tier is not None:
                    self._miner_account_client.set_leverage_tier(synthetic_hotkey, leverage_tier)

            except Exception as e:
                logger.error(f"[ENTITY_MANAGER] Error creating subaccount: {e}")
                # Rollback subaccount ID increment and clean up asset selection/account size
                entity_data.next_subaccount_id -= 1
                self._asset_selection_client.delete_asset_selection(synthetic_hotkey)
                self._miner_account_client.delete_miner_account_size(synthetic_hotkey)
                return False, None, f"Error creating subaccount: {str(e)}", False

            # Create subaccount info
            now_ms = TimeUtil.now_in_millis()
            subaccount_info = SubaccountInfo(
                subaccount_id=subaccount_id,
                subaccount_uuid=subaccount_uuid,
                synthetic_hotkey=synthetic_hotkey,
                status="active",
                created_at_ms=now_ms,
                account_size=account_size,
                reg_fee_theta=required_theta,
                reg_fee_slashed_ms=now_ms if collateral_exempt else None,
                asset_class=asset_class,
                drawdown_criteria=drawdown_criteria,
                intraday_drawdown_threshold=intraday_drawdown_threshold,
                eod_hwm_threshold=eod_hwm_threshold,
                payout_scale=payout_scale,
                initial_bucket=initial_bucket.value,
                leverage_tier=leverage_tier,
                hl_address=hl_address,
                payout_address=payout_address,
                client_ref=normalized_client_ref,
            )

            entity_data.subaccounts[subaccount_id] = subaccount_info

            # Update reverse index
            with self._entities_lock:
                self._uuid_to_hotkey[subaccount_uuid] = synthetic_hotkey

            self._write_entities_from_memory_to_disk()

            # Pro buckets start on the pro account: record the sizes, switch to the pro size, charge the fee.
            # Not broadcast here: peers hear about the subaccount once, below, after it is fully registered.
            if initial_bucket.is_pro_track:
                sized, size_message = self.apply_bucket_account_size(
                    synthetic_hotkey, initial_bucket, pro_account_size, broadcast=False
                )
                if not sized:
                    self._rollback_subaccount_creation(entity_data, subaccount_id, required_theta, size_message)
                    return False, None, size_message, False
                subaccount_info = entity_data.subaccounts[subaccount_id]

            # Register subaccount with challenge period. Without this state the subaccount would be
            # picked up later by _sync_positions as a trailing SUBACCOUNT_CHALLENGE with none of the
            # bucket, drawdown criteria or thresholds chosen here, so a failure undoes the creation.
            try:
                self._challenge_period_client.set_miner_bucket(
                    synthetic_hotkey, initial_bucket, now_ms,
                    drawdown_criteria=DrawdownCriteria(drawdown_criteria),
                    intraday_drawdown_threshold=intraday_drawdown_threshold,
                    eod_hwm_threshold=eod_hwm_threshold,
                )
            except Exception as e:
                message = f"Failed to register {synthetic_hotkey} with challenge period: {e}"
                logger.error(f"[ENTITY_MANAGER] {message}")
                self._rollback_subaccount_creation(entity_data, subaccount_id, required_theta, message)
                return False, None, message, False

            if not self.running_unit_tests:
                try:
                    self._websocket_client.notify_new_subaccount(entity_hotkey, synthetic_hotkey)
                except Exception as notify_err:
                    logger.debug(f"[ENTITY_MANAGER] New subaccount WS notification failed: {notify_err}")

                self.broadcast_subaccount_registration(entity_hotkey, subaccount_info)
                self.broadcast_subaccount_dashboard(synthetic_hotkey)

            total_ms = int((time.time() - t_start) * 1000)
            logger.info(
                f"[ENTITY_MANAGER] Created subaccount {subaccount_id} for entity {entity_hotkey}: "
                f"{synthetic_hotkey}, account_size=${subaccount_info.account_size}, asset_class={subaccount_info.asset_class}, "
                f"bucket={initial_bucket.value}, status=active ({total_ms} ms)"
            )
            charged_theta = required_theta + subaccount_info.pro_fee_theta
            remaining_theta = (current_balance - charged_theta) if current_balance else 0.0
            fee_note = (f" ({required_theta} registration + {subaccount_info.pro_fee_theta:.4f} pro fee)"
                        if subaccount_info.pro_fee_theta else "")
            return True, subaccount_info, (
                f"Slashing {charged_theta} theta{fee_note}, {remaining_theta:.2f} theta remaining"
            ), False

    def _rollback_subaccount_creation(
        self, entity_data, subaccount_id: int, required_theta: float, reason: str
    ) -> None:
        """Undo a subaccount stored by create_subaccount_ex whose sizing or challenge period
        registration then failed. Called under the entity lock, before anything is broadcast.
        """
        subaccount = entity_data.subaccounts.pop(subaccount_id)
        synthetic_hotkey = subaccount.synthetic_hotkey
        entity_hotkey, _ = parse_synthetic_hotkey(synthetic_hotkey)
        logger.warning(f"[ENTITY_MANAGER] Rolling back {synthetic_hotkey}: {reason}")

        entity_data.next_subaccount_id -= 1
        with self._entities_lock:
            self._uuid_to_hotkey.pop(subaccount.subaccount_uuid, None)
        self._asset_selection_client.delete_asset_selection(synthetic_hotkey)
        self._miner_account_client.delete_miner_account_size(synthetic_hotkey)
        try:
            self._challenge_period_client.remove_miners([synthetic_hotkey])
        except Exception as e:
            logger.error(f"[ENTITY_MANAGER] Could not clear challenge period state for {synthetic_hotkey}: {e}")

        refund_theta = (required_theta or 0.0) + max(0.0, subaccount.pro_fee_theta_pending)
        if refund_theta > 0:
            self._entity_collateral_client.offset_collateral_cache(entity_hotkey, refund_theta)
        self._write_entities_from_memory_to_disk()

    def _get_hl_max_addresses(self) -> int:
        """
        Return the max number of HL addresses we can track.

        If proxy ports are configured in secrets.json, returns PER_IP * num_ports.
        Otherwise returns PER_IP (10).
        """
        try:
            secrets = ValiUtils.get_secrets(running_unit_tests=self.running_unit_tests)
        except Exception:
            return ValiConfig.HL_MAX_TRACKED_ADDRESSES_PER_IP

        proxy_url = secrets.get(ValiConfig.HL_PROXY_SECRET_KEY)
        ports_str = secrets.get(ValiConfig.HL_PROXY_PORTS_SECRET_KEY)

        if not proxy_url or not ports_str:
            return ValiConfig.HL_MAX_TRACKED_ADDRESSES_PER_IP

        # Parse ports to count them
        from entity_management.hyperliquid_tracker import HyperliquidTracker
        ports = HyperliquidTracker._parse_ports(ports_str)
        num_ports = min(len(ports), ValiConfig.HL_MAX_PROXY_SHARDS)
        return num_ports * ValiConfig.HL_MAX_TRACKED_ADDRESSES_PER_IP

    def create_hl_subaccount(
        self,
        entity_hotkey: str,
        account_size: float,
        hl_address: str,
        asset_class: str = "hl_all",
        collateral_exempt: bool = False,
        payout_address: Optional[str] = None,
        client_ref: Optional[str] = None,
        intraday_drawdown_threshold: Optional[float] = None,
        bucket: Optional[str] = None,
        eod_hwm_threshold: Optional[float] = None,
    ) -> Tuple[bool, Optional[SubaccountInfo], str]:
        """Backward-compatible 3-tuple wrapper around create_hl_subaccount_ex."""
        success, info, message, _duplicate = self.create_hl_subaccount_ex(
            entity_hotkey, account_size, hl_address, asset_class=asset_class,
            collateral_exempt=collateral_exempt, payout_address=payout_address, client_ref=client_ref,
            intraday_drawdown_threshold=intraday_drawdown_threshold, bucket=bucket,
            eod_hwm_threshold=eod_hwm_threshold,
        )
        return success, info, message

    def create_hl_subaccount_ex(
        self,
        entity_hotkey: str,
        account_size: float,
        hl_address: str,
        asset_class: str = "hl_all",
        collateral_exempt: bool = False,
        payout_address: Optional[str] = None,
        client_ref: Optional[str] = None,
        intraday_drawdown_threshold: Optional[float] = None,
        bucket: Optional[str] = None,
        eod_hwm_threshold: Optional[float] = None,
    ) -> Tuple[bool, Optional[SubaccountInfo], str, bool]:
        """
        Create a new subaccount linked to a Hyperliquid address.

        Validates the HL address format, checks for duplicates and the max tracked
        addresses limit, then delegates to create_subaccount_ex() for standard
        validation.

        Args:
            entity_hotkey: The VANTA_ENTITY_HOTKEY
            account_size: Account size in USD
            hl_address: Hyperliquid address (0x-prefixed, 40 hex chars)
            asset_class: Asset class selection (default: "hl_all")
            collateral_exempt: If True, skip collateral slashing
            payout_address: Optional EVM address for payouts (0x-prefixed, 40 hex chars)
            client_ref: Optional idempotency key (see NOTE below).
            intraday_drawdown_threshold: Optional, one of ValiConfig.SUBACCOUNT_INTRADAY_DRAWDOWN_VALUES (see create_subaccount_ex).
            bucket: One of ValiConfig.HL_SUBACCOUNT_CREATION_BUCKETS; None means SUBACCOUNT_CHALLENGE.
            eod_hwm_threshold: Optional, one of ValiConfig.SUBACCOUNT_EOD_DRAWDOWN_VALUES, SUBACCOUNT_FUNDED (Instant
                   Funded) only. Priced like a standard subaccount (see create_subaccount_ex).

        NOTE on idempotency: without a client_ref, a repeat with the SAME hl_address
        is rejected by the duplicate-address guard below. With a client_ref that
        matches a prior subaccount, we return that subaccount (checked before the
        HL guards, so a retry isn't rejected as a duplicate address) and DO NOT
        rebind the HL reverse index — otherwise a reused ref with a new address
        would silently repoint an existing subaccount at a second address.

        Returns:
            (success, subaccount_info, message, duplicate) — duplicate is True when
            client_ref matched a prior creation.
        """
        if isinstance(bucket, MinerBucket):
            bucket = bucket.value
        if bucket is not None and bucket not in ValiConfig.HL_SUBACCOUNT_CREATION_BUCKETS:
            return False, None, f"bucket must be one of {ValiConfig.HL_SUBACCOUNT_CREATION_BUCKETS} for Hyperliquid subaccounts", False

        # Validate HL address format
        if not isinstance(hl_address, str) or not re.match(ValiConfig.HL_ADDRESS_REGEX, hl_address):
            return False, None, f"Invalid Hyperliquid address format: {hl_address}. Must be 0x followed by 40 hex characters.", False
        normalized_hl_address = self._normalize_hl_address(hl_address)

        # Validate payout_address format if provided
        if payout_address is not None:
            if not isinstance(payout_address, str) or not re.match(ValiConfig.HL_ADDRESS_REGEX, payout_address):
                return False, None, f"Invalid payout_address format: {payout_address}. Must be a valid EVM address (0x followed by 40 hex characters).", False

        # Idempotency first: a retry of a create that already succeeded carries the same client_ref
        # AND the same hl_address, so the duplicate-address / capacity guards below would reject it
        # instead of returning the existing subaccount. create_subaccount_ex re-checks under the
        # same lock, so this early return only short-circuits the HL guards.
        normalized_client_ref = self._normalize_client_ref(client_ref)
        if normalized_client_ref is not None:
            with self._get_entity_lock(entity_hotkey):
                entity_data = self.entities.get(entity_hotkey)
                existing_sub = self._find_by_client_ref(entity_data, normalized_client_ref) if entity_data else None
            if existing_sub is not None:
                return True, existing_sub, (
                    f"Duplicate client_ref {normalized_client_ref}: returning existing "
                    f"subaccount {existing_sub.subaccount_id} ({existing_sub.synthetic_hotkey})"
                ), True

        # Check for duplicate HL address across all entities
        with self._entities_lock:
            if normalized_hl_address in self._hl_address_to_synthetic:
                existing = self._hl_address_to_synthetic[normalized_hl_address]
                return False, None, f"Hyperliquid address {hl_address} is already registered to subaccount {existing}", False

            # Check total active HL subaccounts < max limit
            active_hl_count = len(self._hl_address_to_synthetic)
            max_addresses = self._get_hl_max_addresses()
            if active_hl_count >= max_addresses:
                return False, None, (
                    f"Maximum number of tracked Hyperliquid addresses ({max_addresses}) reached. "
                    f"Cannot register more HL subaccounts."
                ), False

        # Delegate to standard create_subaccount_ex for all existing validation.
        success, subaccount_info, message, duplicate = self.create_subaccount_ex(
            entity_hotkey, account_size, asset_class, collateral_exempt=collateral_exempt,
            hl_address=hl_address, payout_address=payout_address,
            drawdown_criteria="trailing", client_ref=client_ref,
            intraday_drawdown_threshold=intraday_drawdown_threshold, bucket=bucket,
            eod_hwm_threshold=eod_hwm_threshold,
        )

        if not success:
            return False, None, message, False

        if duplicate:
            # client_ref matched a pre-existing subaccount. Do NOT touch the HL
            # reverse index or MinerAccount.hl_address — rebinding would repoint
            # that existing subaccount at this new address (leaving the old
            # mapping dangling and diverging MinerAccount.hl_address from
            # SubaccountInfo.hl_address). Return the existing subaccount as-is.
            return True, subaccount_info, message, True

        # Fresh create: update HL reverse index and persist hl_address on MinerAccount
        with self._entities_lock:
            self._hl_address_to_synthetic[normalized_hl_address] = subaccount_info.synthetic_hotkey
        if self._miner_account_client:
            self._miner_account_client.set_hl_address(subaccount_info.synthetic_hotkey, hl_address)

        return True, subaccount_info, message, False

    def get_all_active_hl_subaccounts(self) -> List[Tuple[str, dict]]:
        """
        Get all active subaccounts with HL addresses.

        Returns:
            List of (hl_address, subaccount_info_dict) tuples
        """
        result = []
        with self._entities_lock:
            for entity_data in self.entities.values():
                for subaccount in entity_data.subaccounts.values():
                    if subaccount.hl_address and subaccount.status == 'active':
                        result.append((subaccount.hl_address, subaccount.model_dump()))
        return result

    def get_synthetic_hotkey_for_hl_address(self, hl_address: str) -> Optional[str]:
        """
        O(1) lookup of synthetic hotkey for a Hyperliquid address.

        Args:
            hl_address: The Hyperliquid address

        Returns:
            Synthetic hotkey if found, None otherwise
        """
        normalized_hl_address = self._normalize_hl_address(hl_address)
        if not normalized_hl_address:
            return None
        with self._entities_lock:
            return self._hl_address_to_synthetic.get(normalized_hl_address)

    def is_instant_funded(self, synthetic_hotkey: str) -> bool:
        info = self.get_subaccount_info_for_synthetic(synthetic_hotkey)
        return bool(info and info.instant_funded)

    def get_subaccount_info_for_synthetic(self, synthetic_hotkey: str) -> Optional[SubaccountInfo]:
        """
        Get SubaccountInfo for a synthetic hotkey.

        Args:
            synthetic_hotkey: The synthetic hotkey ({entity_hotkey}_{subaccount_id})

        Returns:
            SubaccountInfo if found, None otherwise
        """
        if not is_synthetic_hotkey(synthetic_hotkey):
            return None

        entity_hotkey, subaccount_id = parse_synthetic_hotkey(synthetic_hotkey)
        entity_lock = self._get_entity_lock(entity_hotkey)
        with entity_lock:
            entity_data = self.entities.get(entity_hotkey)
            if not entity_data:
                return None
            return entity_data.subaccounts.get(subaccount_id)

    def apply_bucket_account_size(
        self,
        synthetic_hotkey: str,
        target_bucket: MinerBucket,
        pro_account_size: Optional[float] = None,
        broadcast: bool = True,
        waive_promotion_fee: bool = False,
        payout_scale: Optional[float] = None,
    ) -> Tuple[bool, str]:
        """
        Point a subaccount at the account size its target bucket trades.

        Entering the pro track snapshots the standard size and records the granted pro size.
        PRO_CHALLENGE_TRANSITION keeps trading the standard account, so only the sizes are
        recorded; every other pro bucket switches the live account size to the pro size and, when that
        changes the account size, charges the promotion fee (ValiConfig.promotion_fee_theta at the
        subaccount's daily loss limit). Re-applying the size an account already trades charges nothing.
        Returning to a standard bucket restores the standard size.

        broadcast=False leaves telling the other validators to the caller: create_subaccount_ex
        broadcasts the new subaccount once, after it is registered with the challenge period.

        waive_promotion_fee grants the pro size without the promotion fee or its collateral check: the
        network, not the entity, promoted the subaccount (auto-promotion).

        On a subaccount created from ValiConfig.SUBACCOUNT_PROMOTION_RULES_START_MS on, the first explicit pro size
        fixes its payout_scale: the one given, else the lowest (ValiConfig.grow_payout_multiplier).

        There is no network default pro size. The entity picks it when it promotes the subaccount
        (POST /entity/subaccount/promote), and this is the last check before it is stored:
          * An explicit pro_account_size, for any target, must be an int or float (not a bool),
            finite, positive, at most ValiConfig.MAX_PRO_ACCOUNT_SIZE, and at least
            ValiConfig.PRO_ACCOUNT_SIZE_MIN_MULTIPLE times the subaccount's own standard account size.
            A recorded size is not re-checked, so a subaccount mid-journey is never stranded by it.
          * Entering the pro track from a subaccount whose account_type is not "pro" requires an
            explicit size. A size recorded on an earlier pro journey, which a move back to a standard
            bucket keeps, is never reused: a re-offer needs a size again.
          * A move within the pro track uses the explicit size when one is sent (the entity re-setting
            it, e.g. promoting out of PRO_CHALLENGE_TRANSITION), else the size recorded when the
            subaccount entered the track (the organic promotions send none). With neither, it is rejected.
          * A standard bucket never records a pro size; an explicit one is ignored.

        Nothing is stored until every step has succeeded, so a rejected or failed move leaves the
        subaccount exactly as it was: a standard account never picks up a pro size or the pro
        account type from a pro move that did not happen.

        Returns:
            (success, message)
        """
        subaccount = self.get_subaccount_info_for_synthetic(synthetic_hotkey)
        if subaccount is None:
            return False, f"{synthetic_hotkey} is not a known subaccount"

        entity_hotkey, subaccount_id = parse_synthetic_hotkey(synthetic_hotkey)

        # Work out the new sizes and the fee they cost without touching the stored subaccount
        standard_account_size = subaccount.standard_account_size
        # The standard account this subaccount trades, and so the floor for any pro size it is
        # granted: the size snapshotted when it entered the pro track, else the size it trades today.
        standard_size_floor = (standard_account_size if standard_account_size is not None
                               else subaccount.account_size)
        if pro_account_size is not None:
            size_error = pro_account_size_error(pro_account_size, standard_size_floor)
            if size_error:
                return False, size_error

        promotion_fee_theta = 0.0
        fee_hold = None
        # Where the pro size came from ("explicit" or "recorded"), for the log; None for standard buckets
        pro_size_source = None
        if target_bucket.is_pro_track:
            if pro_account_size is not None:
                pro_size_source = "explicit"
            elif subaccount.account_type == AccountType.PRO.value and subaccount.pro_account_size is not None:
                pro_account_size = subaccount.pro_account_size
                pro_size_source = "recorded"
                # A recorded size passed the range check when it was set, and is not re-checked against
                # today's range so a later range change cannot strand a pro account mid-journey. It must
                # still be a usable number: never trade a corrupt one.
                if (isinstance(pro_account_size, bool)
                        or not isinstance(pro_account_size, (int, float))
                        or (isinstance(pro_account_size, float) and not math.isfinite(pro_account_size))
                        or pro_account_size <= 0):
                    return False, (
                        f"Recorded pro_account_size {pro_account_size!r} for {synthetic_hotkey} is not a "
                        f"finite positive number; send an explicit pro_account_size"
                    )
            else:
                return False, "pro_account_size is required to enter the pro track"
            standard_account_size = standard_size_floor
            account_type = AccountType.PRO.value

            # TRANSITION winds down the standard account, so it keeps the standard size
            target_size = pro_account_size if target_bucket.is_pro else standard_account_size

            # The grant is charged when a pro size goes live, i.e. when the account size actually changes
            # (never in TRANSITION). Re-applying the size an account already trades, as an admin move within
            # the pro track does, charges nothing even if the fee formula has changed since it paid. Only
            # the increase over the fee already assessed is billed, and the charge floors at zero: a size
            # already paid for is free rather than crediting theta back. Collateral-exempt subaccounts
            # (reg_fee_theta == 0) stay exempt on the pro track.
            if (target_bucket.is_pro and subaccount.reg_fee_theta > 0 and target_size != subaccount.account_size
                    and not waive_promotion_fee):
                target_fee_theta = ValiConfig.promotion_fee_theta(pro_account_size, standard_account_size,
                                                                  subaccount.intraday_drawdown_threshold)
                promotion_fee_theta = max(0.0, target_fee_theta - subaccount.pro_fee_theta)
                # Held from before the check until the fee is recorded; if this raises in between, it lapses
                fee_hold = self._entity_collateral_client.hold_collateral(entity_hotkey, promotion_fee_theta)
                affordable, fee_error = self._verify_promotion_collateral(entity_hotkey, promotion_fee_theta)
                if not affordable:
                    self._release_fee_hold(fee_hold)
                    return False, fee_error
        else:
            # A standard bucket never records a pro size; keep whatever is already there
            pro_account_size = subaccount.pro_account_size
            account_type = AccountType.STANDARD.value
            target_size = standard_account_size or subaccount.account_size

        new_payout_scale = subaccount.payout_scale
        if (new_payout_scale is None and pro_size_source == "explicit" and subaccount.pro_account_size is None
                and is_on_promotion_rules(subaccount.created_at_ms, self.is_testnet)):
            new_payout_scale = payout_scale if payout_scale is not None else ValiConfig.grow_payout_multiplier()

        if target_size != subaccount.account_size:
            cpt = registration_cpt(target_size, subaccount.initial_bucket, subaccount.intraday_drawdown_threshold,
                                   subaccount.eod_hwm_threshold)
            record = self._miner_account_client.set_miner_account_size(
                synthetic_hotkey,
                collateral_balance_theta=target_size / cpt,
                timestamp_ms=TimeUtil.now_in_millis(),
                account_size=target_size,
            )
            if not record:
                self._release_fee_hold(fee_hold)
                return False, f"Failed to set account size for {synthetic_hotkey}"

        entity_lock = self._get_entity_lock(entity_hotkey)
        with entity_lock:
            subaccount = subaccount.model_copy()
            subaccount.standard_account_size = standard_account_size
            subaccount.pro_account_size = pro_account_size
            subaccount.account_type = account_type
            subaccount.account_size = target_size
            subaccount.payout_scale = new_payout_scale
            subaccount.pro_fee_theta += promotion_fee_theta
            subaccount.pro_fee_theta_pending += promotion_fee_theta
            entity_data = self.entities.get(entity_hotkey)
            if entity_data:
                entity_data.subaccounts[subaccount_id] = subaccount
        self._write_entities_from_memory_to_disk()

        if promotion_fee_theta > 0:
            # The daemon slashes the pending fee on-chain; hold the reservation against the cache
            # until it does, so the same theta cannot be spent twice in the meantime.
            self._entity_collateral_client.offset_collateral_cache(entity_hotkey, -promotion_fee_theta)
        self._release_fee_hold(fee_hold)

        # A live pro account trades the whole pro universe, so it moves to all_markets whatever it
        # was registered under.
        if target_bucket.is_pro:
            self._apply_pro_asset_class(synthetic_hotkey, target_bucket)

        # Hand the sizing to the other validators.
        if broadcast and not self.running_unit_tests:
            self.broadcast_subaccount_registration(entity_hotkey, subaccount)

        pro_size_note = f" (pro size source: {pro_size_source})" if pro_size_source else ""
        fee_note = (f", promotion_fee={promotion_fee_theta:.4f} theta "
                    f"(assessed {subaccount.pro_fee_theta:.4f} theta total)") if promotion_fee_theta else ""
        logger.info(
            f"[ENTITY_MANAGER] {synthetic_hotkey} -> {target_bucket.value}: account_size=${subaccount.account_size}, "
            f"standard=${subaccount.standard_account_size}, pro=${subaccount.pro_account_size}, "
            f"payout_scale={subaccount.payout_scale}{pro_size_note}{fee_note}"
        )
        return True, f"{synthetic_hotkey} account size set to ${subaccount.account_size}"

    def _apply_pro_asset_class(self, synthetic_hotkey: str, target_bucket: MinerBucket) -> None:
        """Move a subaccount onto all_markets as it starts trading a pro account.

        The pro universe spans every asset class (TradePair.is_pro covers crypto, forex, equities,
        commodities and indices), and only all_markets can reach all of them, so a subaccount
        registered under a single class would otherwise keep that class's restriction on the pro
        account. The caller broadcasts the result; the order path enforces the class on every
        validator, not just the one that ran the promotion.
        """
        target = MinerAssetClass.ALL_MARKETS.value
        subaccount = self.get_subaccount_info_for_synthetic(synthetic_hotkey)
        if subaccount is None or subaccount.asset_class == target:
            return

        previous = subaccount.asset_class
        success, message = self.update_subaccount_asset_selection(synthetic_hotkey, target)
        if not success:
            logger.error(
                f"[ENTITY_MANAGER] {synthetic_hotkey} promoted to {target_bucket.value} but the asset "
                f"class is still '{previous}': {message}. The pro account can only trade that class "
                f"until the selection is repaired."
            )
            return

        logger.info(
            f"[ENTITY_MANAGER] {synthetic_hotkey} asset class '{previous}' -> '{target}' for "
            f"{target_bucket.value}"
        )

    # Fields a pro promotion writes onto SubaccountInfo. They are only ever set by the validator
    # handling the promote request (apply_bucket_account_size / restore_bucket_account_size), never
    # derived locally, so a peer adopts the sender's values wholesale.
    _PRO_SIZING_FIELDS = ("account_size", "standard_account_size", "pro_account_size", "account_type", "payout_scale")

    @staticmethod
    def adopt_pro_sizing(local_sub: SubaccountInfo, incoming_sub: SubaccountInfo,
                         allow_clear: bool = False) -> bool:
        """Copy an incoming subaccount's pro sizing onto the local record. Returns True if anything
        changed.

        The fields move as one unit. account_size and account_type are never None, so copying
        field by field would let a stale record half-revert a promotion - account_type back to
        "standard" beside a live pro_account_size, which reads as "not on the pro track" to
        apply_bucket_account_size while still scaling the payout.

        `allow_clear` picks how much the sender is trusted, which differs by channel:
          * A broadcast is the validator that just made the change saying so, so it is authoritative
            and replaces the set outright - that is how a rolled back promotion reverts on the peers
            that already adopted it.
          * A checkpoint sync is a snapshot that may predate the promotion, so it only fills the gap
            on a peer that has not heard about the promotion at all. It never downgrades a pro
            subaccount back to standard, which a stale checkpoint would otherwise do.
            On a pro subaccount it only fills a missing payout_scale, which is fixed once.
        """
        if not allow_clear:
            on_pro_track = incoming_sub.account_type == AccountType.PRO.value
            if not on_pro_track:
                return False
            if local_sub.account_type == AccountType.PRO.value:
                if local_sub.payout_scale is None and incoming_sub.payout_scale is not None:
                    local_sub.payout_scale = incoming_sub.payout_scale
                    return True
                return False

        changed = False
        for field in EntityManager._PRO_SIZING_FIELDS:
            incoming = getattr(incoming_sub, field, None)
            if getattr(local_sub, field, None) != incoming:
                setattr(local_sub, field, incoming)
                changed = True
        return changed

    @contextmanager
    def _fee_holds(self, entity_hotkey: str):
        """Yields hold(theta): each fee held counts as owed by the entity, for a withdrawal, until the block ends."""
        tokens = []
        try:
            yield lambda theta: tokens.append(self._entity_collateral_client.hold_collateral(entity_hotkey, theta))
        finally:
            for token in tokens:
                self._release_fee_hold(token)

    def _release_fee_hold(self, token: Optional[str]) -> None:
        if token is None:
            return
        try:
            self._entity_collateral_client.release_collateral(token)
        except Exception as e:  # it lapses by itself
            logger.error(f"[ENTITY_MANAGER] Fee hold {token} was not released: {e}")

    def _verify_promotion_collateral(self, entity_hotkey: str, promotion_fee_theta: float) -> Tuple[bool, str]:
        """
        Check that an entity can cover a pro promotion fee before the size is granted.

        A subaccount whose pro size has already been paid for costs nothing to re-enter, so a
        zero fee always passes. An entity with no cached balance cannot be verified; that is
        fatal in production and tolerated in unit tests, matching create_subaccount.
        """
        if promotion_fee_theta <= 0:
            return True, ""

        balance = self._entity_collateral_client.get_cached_collateral(entity_hotkey)
        if balance is None:
            if self.running_unit_tests:
                return True, ""
            logger.warning(
                f"[ENTITY_MANAGER] Unable to verify collateral for {entity_hotkey} - balance check returned None"
            )
            return False, "Unable to verify collateral balance"

        if balance < promotion_fee_theta:
            logger.warning(
                f"[ENTITY_MANAGER] Insufficient collateral for pro promotion: entity {entity_hotkey} has "
                f"{balance:.4f} theta, needs {promotion_fee_theta:.4f} theta"
            )
            return False, (
                f"Insufficient collateral: has {balance:.4f} theta, needs {promotion_fee_theta:.4f} theta "
                f"to grant the pro account size"
            )

        return True, ""

    def snapshot_bucket_account_size(self, synthetic_hotkey: str) -> Optional[dict]:
        """
        The sizing fields apply_bucket_account_size writes, read before it runs.

        Take one before an apply and hand it to restore_bucket_account_size if the bucket move that
        follows then fails. A plain dict, so it crosses the EntityClient RPC hop unchanged. The two
        promotion-fee fields ride along so a rolled back promotion also gives the fee back, and
        asset_class so a rolled back promotion does not leave a standard account on all_markets.
        """
        subaccount = self.get_subaccount_info_for_synthetic(synthetic_hotkey)
        if subaccount is None:
            return None
        return {
            "account_size": subaccount.account_size,
            "standard_account_size": subaccount.standard_account_size,
            "pro_account_size": subaccount.pro_account_size,
            "account_type": subaccount.account_type,
            "payout_scale": subaccount.payout_scale,
            "asset_class": subaccount.asset_class,
            "pro_fee_theta": subaccount.pro_fee_theta,
            "pro_fee_theta_pending": subaccount.pro_fee_theta_pending,
        }

    def restore_bucket_account_size(self, synthetic_hotkey: str, snapshot: dict) -> Tuple[bool, str]:
        """
        Undo an apply_bucket_account_size whose bucket move then failed.

        apply_bucket_account_size commits: it resizes the live account and writes the record to disk
        before its caller moves the bucket. A failed move would otherwise leave a standard subaccount
        marked "pro" with a pro size on record, and the size-less branch of the next offer is gated on
        exactly that marking — so a re-offer with the size field blank would silently reuse the stale
        size instead of demanding one. Worse, an entry that trades the pro size (PRO_CHALLENGE_DIRECT,
        PRO_CHALLENGE_FROM_STANDARD) would leave the account live at that size in a bucket that never
        moved.

        `snapshot` is what snapshot_bucket_account_size returned before the apply. The live account size
        is put back first and the record is left untouched if that fails: a record restored behind a
        still-resized account is a silent divergence no later move heals (a move back to the recorded
        size finds nothing to do), whereas a subaccount left marked pro is loudly wrong and re-syncs on
        the next move back to a standard bucket.
        """
        subaccount = self.get_subaccount_info_for_synthetic(synthetic_hotkey)
        if subaccount is None:
            return False, f"{synthetic_hotkey} is not a known subaccount"
        if not snapshot or "account_size" not in snapshot:
            return False, f"No account size snapshot to restore for {synthetic_hotkey}"

        entity_hotkey, subaccount_id = parse_synthetic_hotkey(synthetic_hotkey)
        previous_account_size = snapshot["account_size"]

        if previous_account_size != subaccount.account_size:
            cpt = registration_cpt(previous_account_size, subaccount.initial_bucket,
                                   subaccount.intraday_drawdown_threshold, subaccount.eod_hwm_threshold)
            record = self._miner_account_client.set_miner_account_size(
                synthetic_hotkey,
                collateral_balance_theta=previous_account_size / cpt,
                timestamp_ms=TimeUtil.now_in_millis(),
                account_size=previous_account_size,
            )
            if not record:
                logger.error(
                    f"[ENTITY_MANAGER] {synthetic_hotkey} rollback FAILED: the live account is still "
                    f"${subaccount.account_size}, not ${previous_account_size}. Leaving the record as it "
                    f"is rather than diverging from the account; the subaccount stays marked "
                    f"{subaccount.account_type} outside the bucket that never moved"
                )
                return False, f"Failed to restore account size for {synthetic_hotkey}"

        # A promotion that never happened must not be paid for. Only the part still pending is
        # given back: once the daemon has slashed it on-chain the theta is gone, and the fee stays
        # assessed so the next attempt at the same size is not billed twice.
        refund_theta = max(
            0.0, subaccount.pro_fee_theta_pending - (snapshot.get("pro_fee_theta_pending") or 0.0)
        )

        entity_lock = self._get_entity_lock(entity_hotkey)
        with entity_lock:
            subaccount = subaccount.model_copy()
            subaccount.account_size = previous_account_size
            subaccount.standard_account_size = snapshot.get("standard_account_size")
            subaccount.pro_account_size = snapshot.get("pro_account_size")
            subaccount.account_type = snapshot.get("account_type", AccountType.STANDARD.value)
            subaccount.payout_scale = snapshot.get("payout_scale", subaccount.payout_scale)
            subaccount.pro_fee_theta_pending = max(0.0, subaccount.pro_fee_theta_pending - refund_theta)
            subaccount.pro_fee_theta = max(0.0, subaccount.pro_fee_theta - refund_theta)
            entity_data = self.entities.get(entity_hotkey)
            if entity_data:
                entity_data.subaccounts[subaccount_id] = subaccount
        self._write_entities_from_memory_to_disk()

        if refund_theta > 0:
            self._entity_collateral_client.offset_collateral_cache(entity_hotkey, refund_theta)

        # Put the registered asset class back: a promotion that did not happen must not leave a
        # standard account holding the pro account's all_markets access.
        previous_asset_class = snapshot.get("asset_class")
        if previous_asset_class and previous_asset_class != subaccount.asset_class:
            restored, message = self.update_subaccount_asset_selection(synthetic_hotkey, previous_asset_class)
            if not restored:
                logger.error(
                    f"[ENTITY_MANAGER] {synthetic_hotkey} asset class still "
                    f"'{subaccount.asset_class}', could not restore '{previous_asset_class}': {message}"
                )

        # apply_bucket_account_size already broadcast the promoted sizing, so the peers that
        # adopted it have to hear the rollback too.
        if not self.running_unit_tests:
            self.broadcast_subaccount_registration(entity_hotkey, subaccount)

        fee_note = f", promotion fee refunded={refund_theta:.4f} theta" if refund_theta else ""
        logger.info(
            f"[ENTITY_MANAGER] {synthetic_hotkey} sizing rolled back after a failed bucket move: "
            f"account_size=${subaccount.account_size}, standard=${subaccount.standard_account_size}, "
            f"pro=${subaccount.pro_account_size}, account_type={subaccount.account_type}{fee_note}"
        )
        return True, f"{synthetic_hotkey} account size restored to ${subaccount.account_size}"

    def get_payout_scale(self, synthetic_hotkey: str) -> float:
        """
        Multiplier applied to this subaccount's PnL when it is folded into the entity's payout.

        A miner completing the pro challenge after passing the standard challenge trades the
        larger pro account but is paid on the size of the standard account they came from,
        uplifted by the subaccount's payout_scale (else ValiConfig.PRO_TRANSITION_PAYOUT_MULTIPLIER). Returns 1.0 for every other
        subaccount, whose PnL is paid unscaled.

        Returns 0.0 when the subaccount cannot be found at all.
        """
        subaccount = self.get_subaccount_info_for_synthetic(synthetic_hotkey)
        if subaccount is None:
            logger.warning(
                f"[ENTITY_MANAGER] No subaccount info for {synthetic_hotkey}; payout scale "
                f"defaults to 0 rather than paying at an unknown ratio"
            )
            return 0.0
        return pro_payout_scale(subaccount.standard_account_size, subaccount.pro_account_size,
                                subaccount.payout_scale)

    def get_hl_subaccount_limits_data(self, hl_address: str) -> Optional[dict]:
        """
        Get lightweight limits data for an HL subaccount.

        Only fetches subaccount info (O(1) dict lookup) and challenge bucket
        (1 lightweight RPC call), avoiding the 7+ RPC calls of the full dashboard.

        Args:
            hl_address: The Hyperliquid address

        Returns:
            Dict with {account_size, asset_class, challenge_bucket} or None
        """
        synthetic_hotkey = self.get_synthetic_hotkey_for_hl_address(hl_address)
        if not synthetic_hotkey:
            return None

        subaccount_info = self.get_subaccount_info_for_synthetic(synthetic_hotkey)
        if not subaccount_info:
            return None

        # Get challenge bucket (1 lightweight RPC call)
        challenge_bucket = None
        if self._challenge_period_client.has_miner(synthetic_hotkey):
            bucket = self._challenge_period_client.get_miner_bucket(synthetic_hotkey)
            if bucket:
                challenge_bucket = bucket.value

        return {
            'account_size': subaccount_info.account_size,
            'asset_class': subaccount_info.asset_class,
            'challenge_bucket': challenge_bucket,
        }

    def eliminate_subaccount(
        self,
        entity_hotkey: str,
        subaccount_id: int,
        reason: str = "unknown"
    ) -> Tuple[bool, str]:
        """
        Eliminate a subaccount.

        Args:
            entity_hotkey: The VANTA_ENTITY_HOTKEY
            subaccount_id: The subaccount ID to eliminate
            reason: Elimination reason

        Returns:
            (success: bool, message: str)
        """
        # Use per-entity lock: only operates on single entity
        entity_lock = self._get_entity_lock(entity_hotkey)
        with entity_lock:
            entity_data = self.entities.get(entity_hotkey)
            if not entity_data:
                return False, f"Entity {entity_hotkey} not found"

            subaccount = entity_data.subaccounts.get(subaccount_id)
            if not subaccount:
                return False, f"Subaccount {subaccount_id} not found for entity {entity_hotkey}"

            if subaccount.status == "eliminated":
                return True, f"Subaccount {subaccount_id} already eliminated"

            subaccount.status = "eliminated"
            subaccount.eliminated_at_ms = TimeUtil.now_in_millis()

            # Remove HL address from reverse index so the wallet can be re-registered
            if subaccount.hl_address:
                normalized_hl = self._normalize_hl_address(subaccount.hl_address)
                if normalized_hl:
                    with self._entities_lock:
                        self._hl_address_to_synthetic.pop(normalized_hl, None)

            self._write_entities_from_memory_to_disk()

            logger.info(
                f"[ENTITY_MANAGER] Eliminated subaccount {subaccount_id} for entity {entity_hotkey}. Reason: {reason}"
            )
            return True, f"Subaccount {subaccount_id} eliminated successfully"

    def restore_subaccount(self, synthetic_hotkey: str) -> Tuple[bool, str]:
        """
        Restore an erroneously eliminated subaccount back to active status.

        Args:
            synthetic_hotkey: The synthetic hotkey ({entity_hotkey}_{subaccount_id})

        Returns:
            (success: bool, message: str)
        """
        if not is_synthetic_hotkey(synthetic_hotkey):
            return False, f"{synthetic_hotkey} is not a synthetic hotkey"

        entity_hotkey, subaccount_id = parse_synthetic_hotkey(synthetic_hotkey)

        entity_lock = self._get_entity_lock(entity_hotkey)
        with entity_lock:
            entity_data = self.entities.get(entity_hotkey)
            if not entity_data:
                return False, f"Entity {entity_hotkey} not found"

            subaccount = entity_data.subaccounts.get(subaccount_id)
            if not subaccount:
                return False, f"Subaccount {subaccount_id} not found for entity {entity_hotkey}"

            subaccount.status = "active"
            subaccount.eliminated_at_ms = None

            # Re-add HL address to reverse index
            if subaccount.hl_address:
                normalized_hl = self._normalize_hl_address(subaccount.hl_address)
                if normalized_hl:
                    with self._entities_lock:
                        self._hl_address_to_synthetic[normalized_hl] = subaccount.synthetic_hotkey

            self._write_entities_from_memory_to_disk()

        self.broadcast_subaccount_dashboard(synthetic_hotkey)

        logger.info(
            f"[ENTITY_MANAGER] Restored subaccount {synthetic_hotkey} to active status"
        )
        return True, f"Subaccount {synthetic_hotkey} restored to active"

    def update_subaccount_asset_selection(self, synthetic_hotkey: str, asset_class: str) -> Tuple[bool, str]:
        """
        Update the asset class selection for a subaccount.

        Updates both AssetSelectionManager and the SubaccountInfo stored in EntityManager.

        Args:
            synthetic_hotkey: The synthetic hotkey ({entity_hotkey}_{subaccount_id})
            asset_class: The new asset class string

        Returns:
            (success: bool, message: str)
        """
        if not is_synthetic_hotkey(synthetic_hotkey):
            return False, f"{synthetic_hotkey} is not a synthetic hotkey"

        entity_hotkey, subaccount_id = parse_synthetic_hotkey(synthetic_hotkey)

        result = self._asset_selection_client.process_asset_selection_request(
            asset_selection=asset_class,
            miner=synthetic_hotkey,
            overwrite=True
        )
        if not result.get('successfully_processed', False):
            return False, f"Failed to update asset selection: {result.get('error_message', 'Unknown error')}"

        entity_lock = self._get_entity_lock(entity_hotkey)
        with entity_lock:
            entity_data = self.entities.get(entity_hotkey)
            if not entity_data:
                return False, f"Entity {entity_hotkey} not found"

            subaccount = entity_data.subaccounts.get(subaccount_id)
            if not subaccount:
                return False, f"Subaccount {subaccount_id} not found for entity {entity_hotkey}"

            subaccount.asset_class = asset_class
            self._write_entities_from_memory_to_disk()

        logger.info(f"[ENTITY_MANAGER] Asset selection updated to '{asset_class}' for {synthetic_hotkey}")
        return True, f"Asset selection updated to '{asset_class}' for {synthetic_hotkey}"

    def update_subaccount_drawdown_criteria(self, synthetic_hotkey: str, criteria: str) -> Tuple[bool, str]:
        """Update drawdown_criteria for a subaccount in EntityManager."""
        if not is_synthetic_hotkey(synthetic_hotkey):
            return False, f"{synthetic_hotkey} is not a synthetic hotkey"

        entity_hotkey, subaccount_id = parse_synthetic_hotkey(synthetic_hotkey)
        entity_lock = self._get_entity_lock(entity_hotkey)
        with entity_lock:
            entity_data = self.entities.get(entity_hotkey)
            if not entity_data:
                return False, f"Entity {entity_hotkey} not found"
            subaccount = entity_data.subaccounts.get(subaccount_id)
            if not subaccount:
                return False, f"Subaccount {subaccount_id} not found for entity {entity_hotkey}"
            subaccount.drawdown_criteria = criteria
            self._write_entities_from_memory_to_disk()

        logger.info(f"[ENTITY_MANAGER] drawdown_criteria updated to '{criteria}' for {synthetic_hotkey}")
        return True, f"drawdown_criteria updated to '{criteria}' for {synthetic_hotkey}"

    def update_subaccount_account_size(self, synthetic_hotkey: str, account_size: float) -> Tuple[bool, str]:
        """
        Directly set a standard subaccount's live account size: pushes the new size to the
        MinerAccount (via miner_account_client) and mirrors it onto the stored SubaccountInfo, then
        broadcasts to other validators.

        Unlike apply_bucket_account_size, this does not move buckets, charge a promotion fee, or
        touch pro sizing -- it is the admin-repair path (e.g. after an admin reset) for pointing a
        subaccount at an explicit size out of band.
        """
        if not is_synthetic_hotkey(synthetic_hotkey):
            return False, f"{synthetic_hotkey} is not a synthetic hotkey"
        if (isinstance(account_size, bool) or not isinstance(account_size, (int, float))
                or not math.isfinite(account_size) or account_size <= 0):
            return False, f"account_size must be a finite positive number, got {account_size!r}"
        if account_size > ValiConfig.MAX_SUBACCOUNT_ACCOUNT_SIZE:
            return False, (
                f"account_size ${account_size} exceeds maximum allowed "
                f"${ValiConfig.MAX_SUBACCOUNT_ACCOUNT_SIZE}"
            )

        entity_hotkey, subaccount_id = parse_synthetic_hotkey(synthetic_hotkey)
        entity_lock = self._get_entity_lock(entity_hotkey)
        with entity_lock:
            entity_data = self.entities.get(entity_hotkey)
            if not entity_data:
                return False, f"Entity {entity_hotkey} not found"
            subaccount = entity_data.subaccounts.get(subaccount_id)
            if not subaccount:
                return False, f"Subaccount {subaccount_id} not found for entity {entity_hotkey}"
            if AccountType(subaccount.account_type) == AccountType.PRO:
                return False, "Pro accounts are resized via subaccount promotion, not this endpoint"

            cpt = registration_cpt(account_size, subaccount.initial_bucket, subaccount.intraday_drawdown_threshold,
                                   subaccount.eod_hwm_threshold)
            record = self._miner_account_client.set_miner_account_size(
                synthetic_hotkey,
                collateral_balance_theta=account_size / cpt,
                timestamp_ms=TimeUtil.now_in_millis(),
                account_size=account_size,
            )
            if not record:
                return False, f"Failed to set account size for {synthetic_hotkey}"

            subaccount.account_size = account_size
            subaccount.standard_account_size = account_size
            entity_data.subaccounts[subaccount_id] = subaccount
        self._write_entities_from_memory_to_disk()

        if not self.running_unit_tests:
            self.broadcast_subaccount_registration(entity_hotkey, subaccount)

        logger.info(f"[ENTITY_MANAGER] account_size updated to ${account_size} for {synthetic_hotkey}")
        return True, f"account_size updated to ${account_size} for {synthetic_hotkey}"

    def update_subaccount_leverage_tier(
        self, entity_hotkey: str, synthetic_hotkey: str, leverage_tier: int
    ) -> Tuple[bool, str]:
        """Change a standard subaccount's leverage tier and push it to the MinerAccount and other
        validators. A change that would lower any limit the subaccount trades under requires no open
        positions, because the new caps may sit below the current exposure. Raising a stored tier never
        lowers one; leaving tier 0 (no stored tier) is compared row by row against its floor."""
        if not ValiConfig.is_valid_standard_leverage_tier(leverage_tier):
            return False, f"Invalid leverage_tier: {leverage_tier}. Must be one of {list(ValiConfig.STANDARD_LEVERAGE_TIERS)}"
        if not is_synthetic_hotkey(synthetic_hotkey):
            return False, f"{synthetic_hotkey} is not a synthetic hotkey"
        parsed_entity_hotkey, subaccount_id = parse_synthetic_hotkey(synthetic_hotkey)
        if parsed_entity_hotkey != entity_hotkey:
            return False, f"Subaccount {synthetic_hotkey} does not belong to entity {entity_hotkey}"

        entity_lock = self._get_entity_lock(entity_hotkey)
        with entity_lock:
            entity_data = self.entities.get(entity_hotkey)
            if not entity_data:
                return False, f"Entity {entity_hotkey} not found"
            subaccount = entity_data.subaccounts.get(subaccount_id)
            if not subaccount:
                return False, f"Subaccount {subaccount_id} not found for entity {entity_hotkey}"
            if subaccount.hl_address:
                return False, "leverage_tier is not supported for Hyperliquid subaccounts"
            if subaccount.asset_class == MinerAssetClass.HL_ALL.value:
                # Pre-migration standard hl_all subaccounts stay on the legacy curve (is_standard_tiered)
                return False, "leverage_tier is not supported for hl_all subaccounts"
            if AccountType(subaccount.account_type) == AccountType.PRO:
                return False, "Pro accounts do not use standard leverage tiers"
            if subaccount.status != "active":
                return False, f"Subaccount {synthetic_hotkey} is {subaccount.status}, not active"

            same_tier = subaccount.leverage_tier == leverage_tier
            if not same_tier:
                if self._tier_change_lowers_a_limit(synthetic_hotkey, subaccount.leverage_tier, leverage_tier):
                    open_positions = self._position_client.get_positions_for_one_hotkey(
                        synthetic_hotkey, only_open_positions=True
                    )
                    if open_positions:
                        return False, (
                            f"Close all open positions on {synthetic_hotkey} before moving to leverage_tier "
                            f"{leverage_tier}, which lowers one of its current limits ({len(open_positions)} open)"
                        )
                previous_tier = subaccount.leverage_tier
                subaccount.leverage_tier = leverage_tier
                self._write_entities_from_memory_to_disk()

        # Push and broadcast even when the tier is unchanged: a same-tier call repairs a MinerAccount
        # that lost the field, here and on the validators that receive the broadcast
        if self._miner_account_client:
            self._miner_account_client.set_leverage_tier(synthetic_hotkey, leverage_tier)
        if not self.running_unit_tests:
            self.broadcast_subaccount_registration(entity_hotkey, subaccount)

        if same_tier:
            return True, f"Subaccount {synthetic_hotkey} is already at leverage_tier {leverage_tier}"
        logger.info(f"[ENTITY_MANAGER] leverage_tier {previous_tier} -> {leverage_tier} for {synthetic_hotkey}")
        return True, f"leverage_tier updated to {leverage_tier} for {synthetic_hotkey}"

    def _tier_change_lowers_a_limit(self, synthetic_hotkey: str, current_tier: Optional[int], new_tier: int) -> bool:
        """Judged on the live MinerAccount, i.e. the limits the order path applies now. Without one,
        falls back to the stored tiers and counts leaving tier 0 as lowering."""
        account = self._miner_account_client.get_account(synthetic_hotkey) if self._miner_account_client else None
        if account is None or not account.asset_class:
            return current_tier is None or new_tier < current_tier
        return tier_change_lowers_a_limit(account, new_tier)

    @staticmethod
    def _sanitize_leverage_tier(tier, synthetic_hotkey: str) -> Optional[int]:
        """Tier from a broadcast or checkpoint. Values outside STANDARD_LEVERAGE_TIERS are dropped so a
        bad record cannot make the order path fail on a table lookup."""
        if tier is None or ValiConfig.is_valid_standard_leverage_tier(tier):
            return tier
        logger.warning(f"[ENTITY_MANAGER] Ignoring invalid leverage_tier {tier!r} for {synthetic_hotkey}")
        return None

    def get_subaccount_status(self, synthetic_hotkey: str) -> Tuple[bool, Optional[str], str]:
        """
        Get the status of a subaccount by synthetic hotkey.

        Args:
            synthetic_hotkey: The synthetic hotkey ({entity_hotkey}_{subaccount_id})

        Returns:
            (found: bool, status: Optional[str], synthetic_hotkey: str)
        """
        if not is_synthetic_hotkey(synthetic_hotkey):
            return False, None, synthetic_hotkey

        entity_hotkey, subaccount_id = parse_synthetic_hotkey(synthetic_hotkey)

        # Use per-entity lock: only reads from single entity
        entity_lock = self._get_entity_lock(entity_hotkey)
        with entity_lock:
            entity_data = self.entities.get(entity_hotkey)
            if not entity_data:
                return False, None, synthetic_hotkey

            subaccount = entity_data.subaccounts.get(subaccount_id)
            if not subaccount:
                return False, None, synthetic_hotkey

            return True, subaccount.status, synthetic_hotkey

    def is_permissionless_entity_miner(self, hotkey: str, active_only: bool = False) -> bool:
        """True if `hotkey` is a registered entity with the permissionless_entity_miner role; with active_only, one that
        has also neither closed nor been blacklisted (EntityData.pem_active)."""
        entity_data = self.entities.get(hotkey)
        if entity_data is None:
            return False
        return entity_data.pem_active if active_only else entity_data.has_role(EntityRole.PERMISSIONLESS_ENTITY_MINER)

    def get_entity_data(self, entity_hotkey: str) -> Optional[EntityData]:
        """
        Get full entity data.

        Args:
            entity_hotkey: The VANTA_ENTITY_HOTKEY

        Returns:
            EntityData or None
        """
        # Use per-entity lock: only reads from single entity
        entity_lock = self._get_entity_lock(entity_hotkey)
        with entity_lock:
            return self.entities.get(entity_hotkey)

    def get_subaccount_dashboard(self, synthetic_hotkey: str) -> dict | None:
        entity_hotkey, subaccount_id = parse_synthetic_hotkey(synthetic_hotkey)
        if not entity_hotkey:
            return None

        entity_data = self.entities.get(entity_hotkey)

        if entity_data is None:
            return None

        subaccount = entity_data.subaccounts.get(subaccount_id)
        if subaccount is None:
            return None

        result = {
            "synthetic_hotkey": synthetic_hotkey,
            "subaccount_uuid": subaccount.subaccount_uuid,
            "subaccount_id": subaccount.subaccount_id,
            "asset_class": subaccount.asset_class,
            "account_size": subaccount.account_size,
            "standard_account_size": subaccount.standard_account_size,
            "pro_account_size": subaccount.pro_account_size,
            "payout_scale": subaccount.payout_scale,
            "account_type": subaccount.account_type,
            "status": subaccount.status,
            "created_at_ms": subaccount.created_at_ms,
            "eliminated_at_ms": subaccount.eliminated_at_ms,
        }
        if subaccount.hl_address:
            result["hl_address"] = subaccount.hl_address
        if subaccount.payout_address:
            result["payout_address"] = subaccount.payout_address
        return result

    def get_synthetic_hotkey_from_uuid(self, subaccount_uuid: str) -> Optional[str]:
        """
        Translate subaccount UUID to synthetic hotkey using O(1) reverse index.

        Args:
            subaccount_uuid: The subaccount UUID

        Returns:
            Synthetic hotkey if found, None otherwise
        """
        with self._entities_lock:
            return self._uuid_to_hotkey.get(subaccount_uuid)

    def calculate_subaccount_payout(
        self,
        subaccount_uuid: str,
        start_time_ms: int,
        end_time_ms: Optional[int]
    ) -> Optional[dict]:
        """
        Calculate payout for a subaccount based on debt ledger checkpoints in time range.

        Orchestrates:
        1. UUID -> hotkey translation
        2. Debt ledger retrieval
        3. Checkpoint filtering by time range
        4. Payout calculation via DebtBasedScoring.calculate_payout_from_checkpoints()

        Args:
            subaccount_uuid: The subaccount UUID
            start_time_ms: Start timestamp (inclusive)
            end_time_ms: End timestamp (inclusive); if None, uses current time

        Returns:
            Dict with {
                'hotkey': str,
                'total_checkpoints': int,
                'checkpoints': List[dict],
                'weekly_settlements': List[dict],  # each carries deferred / deferred_released /
                                                   # deferred_forfeited / deferred_balance, and
                                                   # settled_segment for one settled at an
                                                   # account switch rather than computed here
                'payout': float,
                'deferred_balance': float,    # escrow still held at end_time_ms
                'deferred_forfeited': float,  # cumulative escrow dropped by leaving the pro track
                'off_track': bool,            # current bucket does not hold deferred payouts - true for
                                              # every standard account, not a forfeiture signal (read
                                              # deferred_forfeited for that)
            } or None if subaccount not found
        """
        synthetic_hotkey = self.get_synthetic_hotkey_from_uuid(subaccount_uuid)
        if not synthetic_hotkey:
            return None
        return self._calculate_payout_for_hotkey(synthetic_hotkey, start_time_ms, end_time_ms)

    def _calculate_payout_for_hotkey(
        self,
        synthetic_hotkey: str,
        start_time_ms: int,
        end_time_ms: Optional[int],
        bucket_override: Optional[MinerBucket] = None,
    ) -> Optional[dict]:
        """Payout for one subaccount, keyed by synthetic hotkey. See calculate_subaccount_payout.
        """
        realtime = False
        if end_time_ms is None:
            end_time_ms = TimeUtil.now_in_millis()
            realtime = True

        entity_hotkey, subaccount_id = parse_synthetic_hotkey(synthetic_hotkey)
        if not entity_hotkey or subaccount_id is None:
            return None
        entity_data = self.get_entity_data(entity_hotkey)
        if not entity_data:
            return None
        subaccount = entity_data.subaccounts.get(subaccount_id)
        if not subaccount:
            return None

        try:
            # The debt ledger supplies the display fields (checkpoints/total_checkpoints)
            # and is needed to fetch segmented boundaries for promotions
            debt_ledger = self._debt_ledger_client.get_ledger(synthetic_hotkey)
            if debt_ledger is None:
                logger.warning(
                    f"[ENTITY_MANAGER] No debt ledger for {synthetic_hotkey}; payout falls back to "
                    f"unsegmented weeks priced at the current bucket"
                )

            miner_bucket = (
                bucket_override if bucket_override is not None
                else self._challenge_period_client.get_miner_bucket(synthetic_hotkey, end_time_ms)
            )
            # Escrow is only held while the bucket withholds on a soft breach; anywhere else it is forfeited
            off_track = miner_bucket is None or not miner_bucket.soft_breach_applies

            # Stretches settled early because an account switch was about to wipe the account they
            # were traded on. This is settled pnl
            settled_segments = [
                segment for segment in self._debt_ledger_client.get_settled_segments(synthetic_hotkey)
                if segment.segment_end_ms <= end_time_ms
            ]
            settled_settlements = [{
                'start_ms': segment.segment_start_ms,
                'end_ms': segment.segment_end_ms,
                'bucket': segment.bucket,
                'settled_segment': True,
                'eow_balance': 0.0,
                'eow_unrealized': 0.0,
                'gross_payout': segment.gross_payout_usd,
                'payout': segment.payout_usd,
                'deferred': 0.0,
                'deferred_released': 0.0,
                'deferred_forfeited': 0.0,
                'deferred_balance': 0.0,
                'weekly_penalty': segment.weekly_penalty,
                'payout_scale': segment.payout_scale,
                'orders': [],
            } for segment in settled_segments]

            def _finalize(computed_settlements, checkpoints, deferred_balance):
                """Assemble the response from the computed settlements plus any settled segments."""
                rows = sorted(computed_settlements + settled_settlements,
                              key=lambda w: (w['start_ms'], w['end_ms']))
                return {
                    'hotkey': synthetic_hotkey,
                    'total_checkpoints': len(checkpoints),
                    'checkpoints': checkpoints,
                    'weekly_settlements': rows,
                    # Only sum settlements that fall within the requested period.
                    'payout': sum(w['payout'] for w in rows if w['start_ms'] >= start_time_ms),
                    'deferred_balance': deferred_balance,
                    'deferred_forfeited': sum((w['deferred_forfeited'] for w in rows), 0.0),
                    'off_track': off_track,
                }

            checkpoints_dict = [cp.to_dict() for cp in debt_ledger.checkpoints] if debt_ledger else []

            _perf_ledger = self._perf_ledger_client.get_perf_ledger_for_hotkey(synthetic_hotkey)
            perf_ledger = _perf_ledger.get(synthetic_hotkey) if _perf_ledger else None
            if not perf_ledger:
                is_currently_eliminated = (
                    bucket_override == MinerBucket.ELIMINATED if bucket_override is not None
                    else self._challenge_period_client.get_miner_bucket(synthetic_hotkey) == MinerBucket.ELIMINATED
                )
                if is_currently_eliminated:
                    # Perf ledgers for eliminated funded/alpha subaccounts get moved to frozen storage.
                    frozen_ledgers = self._perf_ledger_client.get_frozen_ledgers()
                    perf_ledger = frozen_ledgers.get(synthetic_hotkey) if frozen_ledgers else None

            EMPTY_RESPONSE = {
                'hotkey': synthetic_hotkey,
                'total_checkpoints': 0,
                'checkpoints': {},
                'weekly_settlements': [],
                'payout': 0,
                'deferred_balance': 0.0,
                'deferred_forfeited': 0.0,
                'off_track': off_track,
            }
            if miner_bucket is None or not miner_bucket.is_subaccount_earning:
                # A subaccount that promoted into a non-earning bucket still reports the money
                # settled at the switch.
                if settled_settlements:
                    return _finalize([], checkpoints_dict, 0.0)
                return EMPTY_RESPONSE

            positions = self._position_client.get_positions_for_one_hotkey(synthetic_hotkey, sort_positions=True)
            orders = []
            fees = []
            realtime_unrealized = 0
            for position in positions:
                for order in position.orders:
                    if order.processed_ms < end_time_ms:
                        orders.append(order)
                for fee in position.fee_history:
                    if fee.time_ms < end_time_ms:
                        fees.append(fee)

                realtime_unrealized += position.unrealized_pnl

            orders.sort(key=lambda x: x.processed_ms)
            fees.sort(key=lambda x: x.time_ms)
            if not orders:
                return _finalize([], checkpoints_dict, 0.0)

            # Weekly-scope penalties, and the account-size scale that applied in each week. Weeks
            # that have already been settled come back exactly as they were settled, so rebuilding
            # the ledgers cannot move one between paid and withheld.
            sealed_weeks = self._debt_ledger_client.get_sealed_weeks(synthetic_hotkey)
            live_payout_scale = self.get_payout_scale(synthetic_hotkey)
            week_context = (
                debt_ledger.weekly_payout_context(live_payout_scale, sealed=sealed_weeks)
                if debt_ledger else {}
            )
            # A week the ledger says nothing about was never sealed, so it is priced at the
            # account's current ratio rather than at an unscaled 1.0.
            default_week = WeeklyPayoutContext(payout_scale=live_payout_scale)

            weekly_settlements = []
            deferred_balance = 0.0
            # The balance level above which payouts start. Rebased whenever the account moves from
            # a non-earning bucket into an earning one, so a standard challenge or a pro challenge
            # run directly on this account moves the balance but is never paid out.
            payout_hwm = 0.0

            def _record_segment(start_ms, end_ms, balance, eow_unrealized, segment_orders, bucket):
                nonlocal deferred_balance, payout_hwm
                week = week_context.get(TimeUtil.ms_at_start_of_week(start_ms), default_week)
                # Unrealized losses count against the payable balance, unrealized gains do not
                payable = min(balance, balance + eow_unrealized)

                if bucket is not None and not bucket.is_subaccount_earning:
                    # Nothing earned in a non-earning bucket is ever paid.
                    gross_payout = 0.0
                    scale = 1.0
                    if bucket != MinerBucket.ELIMINATED:
                        # A challenge phase: what was earned there must not become payable later
                        # either, so the basis restarts from wherever this segment ends.
                        payout_hwm = payable
                    # An eliminated span is a stop, not a phase before funding. It only appears
                    # here at all when the elimination was reverted, so the basis is held and the
                    # account resumes exactly where it left off rather than being re-based on the
                    # force-close.
                else:
                    # The high water mark advances on gross terms
                    gross_payout = max(0.0, payable - payout_hwm)
                    payout_hwm = max(payout_hwm, payable)
                    # Segments never straddle a bucket change, so one scale governs the whole of
                    # it. The ratio comes from the week, not from a live read of the account's
                    # sizes, so resizing the account cannot reprice a week that already settled.
                    scale = (week.payout_scale
                             if bucket is not None and bucket.payout_scale_applies else 1.0)

                penalty = (week.weekly_penalty
                           if bucket is not None and bucket.soft_breach_applies else 1.0)
                owed = gross_payout * scale
                earned = owed * penalty
                released, deferred_balance, forfeited = apply_deferral(
                    deferred_balance,
                    owed - earned,
                    track=week.track,
                    week_penalty=week.weekly_penalty,
                )
                weekly_settlements.append({
                    'start_ms': start_ms,
                    'end_ms': end_ms,
                    'bucket': bucket.value if bucket is not None else None,
                    'settled_segment': False,
                    'eow_balance': balance,
                    'eow_unrealized': eow_unrealized,
                    'gross_payout': gross_payout,
                    'payout': earned + released,
                    'deferred': owed - earned,
                    'deferred_released': released,
                    'deferred_forfeited': forfeited,
                    'deferred_balance': deferred_balance,
                    'weekly_penalty': penalty,
                    'payout_scale': scale,
                    'orders': [o.to_python_dict() for o in segment_orders],
                })

            running_balance = 0
            MS_IN_WEEK = MS_IN_24_HOURS * 7
            CP_DURATION = ValiConfig.TARGET_CHECKPOINT_DURATION_MS

            # Always start week_start at the Monday 00:00 UTC of the first order.
            first_day_index = orders[0].processed_ms // MS_IN_24_HOURS
            days_since_monday = (first_day_index + 3) % 7
            week_start = (first_day_index - days_since_monday) * MS_IN_24_HOURS
            week_end = week_start + MS_IN_WEEK

            # A settlement also closes wherever the bucket changes, so one never mixes a stretch of
            # challenge trading with funded trading or two different payout scales. A subaccount
            # that never changes bucket produces exactly the Monday-to-Monday weeks it did before.
            bucket_boundaries = debt_ledger.bucket_change_times() if debt_ledger else []

            # Read the snapshot history once; per-week lookups below scan this in-memory
            # list instead of re-reading the file on every iteration.
            snapshots = read_all_snapshots(synthetic_hotkey, running_unit_tests=self.running_unit_tests)

            idx_order, idx_fee, idx_snap = 0, 0, 0
            # Ensure no overlap for calculating segments
            segment_start = max(
                [week_start]
                + [s.segment_end_ms for s in settled_segments if week_start < s.segment_end_ms < week_end]
            )
            while segment_start < end_time_ms:
                next_boundary = next(
                    (b for b in bucket_boundaries if segment_start < b < week_end), None
                )
                segment_end = week_end if next_boundary is None else next_boundary
                end_time = min(segment_end, end_time_ms)
                # +1 because a checkpoint stamped at T closes the window *ending* at T: the segment
                # starting at T is governed by the next checkpoint, not the one that just closed.
                segment_bucket = debt_ledger.bucket_at(segment_start + 1) if debt_ledger else miner_bucket
                week_orders = []
                while idx_order < len(orders) and orders[idx_order].processed_ms < end_time:
                    running_balance += orders[idx_order].realized_pnl
                    if orders[idx_order].realized_pnl != 0:
                        week_orders.append(orders[idx_order])
                    idx_order += 1
                while idx_fee < len(fees) and fees[idx_fee].time_ms < end_time:
                    running_balance -= fees[idx_fee].amount
                    idx_fee += 1

                if realtime and end_time == end_time_ms:
                    unrealized_pnl = realtime_unrealized
                else:
                    # Prefer the end-of-week account snapshot (equity - balance) when available;
                    # fall back to the perf ledger checkpoint if no snapshot exists near end_time.
                    # end_time only increases week-over-week and the tolerance window (1 minute)
                    # is far smaller than a week, so idx_snap never needs to rewind.
                    snap_lo, snap_hi = end_time - DEFAULT_TOLERANCE_MS, end_time + DEFAULT_TOLERANCE_MS
                    while idx_snap < len(snapshots) and snapshots[idx_snap].snapshot_ms < snap_lo:
                        idx_snap += 1
                    snapshot = None
                    best_delta = DEFAULT_TOLERANCE_MS + 1
                    j = idx_snap
                    while j < len(snapshots) and snapshots[j].snapshot_ms <= snap_hi:
                        delta = abs(snapshots[j].snapshot_ms - end_time)
                        if delta < best_delta:
                            snapshot = snapshots[j]
                            best_delta = delta
                        j += 1
                    if snapshot is not None:
                        unrealized_pnl = snapshot.equity - snapshot.balance
                    else:
                        if not perf_ledger:
                            logger.warning(
                                f"[ENTITY_MANAGER] No account snapshot or perf ledger near "
                                f"end_time={end_time} for {synthetic_hotkey}; cannot determine unrealized PnL"
                            )
                            return None
                        cp = perf_ledger.get_checkpoint_at_time(end_time, CP_DURATION)
                        unrealized_pnl = cp.unrealized_pnl if cp else 0.0
                        logger.warning(
                            f"[ENTITY_MANAGER] No account snapshot found near end_time={end_time} for "
                            f"{synthetic_hotkey}; falling back to perf ledger checkpoint for unrealized PnL"
                        )
                _record_segment(
                    segment_start, end_time, running_balance, unrealized_pnl, week_orders, segment_bucket
                )
                segment_start = segment_end
                if segment_start >= week_end:
                    week_start, week_end = week_end, week_end + MS_IN_WEEK

            return _finalize(weekly_settlements, checkpoints_dict, deferred_balance)

        except Exception as e:
            logger.error(f"[ENTITY_MANAGER] Error calculating payout for {synthetic_hotkey}: {e}")
            return None

    def settle_wound_down_segment(
        self, synthetic_hotkey: str, from_bucket: str, promotion_ms: int
    ) -> bool:
        """Settle and pin what a subaccount earned this payout week, before its account is wiped.

        Called after the switch has force-closed the positions, so gains that were unrealized at
        the promotion are realized and paid.

        Never raises. A failure must not strand a miner mid-promotion, so it is logged and reported
        through the return value instead.

        Args:
            synthetic_hotkey: The subaccount being wound down
            from_bucket: MinerBucket value of the bucket it is leaving
            promotion_ms: The moment of the switch; identifies the record with the hotkey

        Returns:
            True if a new settled segment was recorded
        """
        try:
            bucket = MinerBucket(from_bucket)
            week_start_ms = TimeUtil.ms_at_start_of_week(promotion_ms)
            # end_time_ms=None takes the realtime branch, which reads unrealized PnL straight off
            # the (now closed) positions rather than hunting for an account snapshot at a timestamp
            # no snapshot was taken at.
            result = self._calculate_payout_for_hotkey(
                synthetic_hotkey, week_start_ms, None, bucket_override=bucket
            )
            if not result:
                logger.warning(
                    f"[ENTITY_MANAGER] Could not settle the wound-down segment for "
                    f"{synthetic_hotkey}: no payout could be calculated"
                )
                return False

            # Exclude segments settled at an earlier switch; re-settling one would pay it twice.
            segments = [
                w for w in result['weekly_settlements']
                if w['start_ms'] >= week_start_ms and not w.get('settled_segment')
            ]
            payout_usd = sum(w['payout'] for w in segments)
            if payout_usd <= 0:
                logger.info(
                    f"[ENTITY_MANAGER] Nothing to settle for {synthetic_hotkey} leaving "
                    f"{from_bucket}: this payout week earned {payout_usd}"
                )
                return False

            last = segments[-1]
            recorded = self._debt_ledger_client.record_settled_segment(
                synthetic_hotkey,
                week_start_ms,
                week_start_ms,
                promotion_ms,
                from_bucket,
                payout_usd,
                sum(w['gross_payout'] for w in segments),
                last['weekly_penalty'],
                last['payout_scale'],
            )
            if not recorded:
                logger.warning(
                    f"[ENTITY_MANAGER] Settled segment for {synthetic_hotkey} at {promotion_ms} "
                    f"was not written; a record for that switch already exists or the write failed"
                )
            return recorded
        except Exception as e:
            logger.error(
                f"[ENTITY_MANAGER] Error settling the wound-down segment for {synthetic_hotkey}: {e}"
            )
            return False

    def validate_hotkey_for_orders(self, hotkey: str) -> dict:
        """
        Validate a hotkey for order placement in a single check.

        This consolidates multiple checks into one RPC call:
        1. Is it a synthetic hotkey (subaccount)?
        2. If synthetic, is it active?
        3. If not synthetic, is it an entity hotkey (not allowed to trade)?

        Args:
            hotkey: The hotkey to validate

        Returns:
            dict with:
                - is_valid (bool): Whether hotkey can place orders
                - error_message (str): Error message if not valid, empty if valid
                - hotkey_type (str): 'synthetic', 'entity', or 'regular'
                - status (str|None): Status if synthetic hotkey, None otherwise
        """
        # Check if synthetic (no lock needed - just string parsing)
        if is_synthetic_hotkey(hotkey):
            # Synthetic hotkey - check if active
            found, status, _ = self.get_subaccount_status(hotkey)

            if not found:
                return {
                    'is_valid': False,
                    'error_message': (f"Synthetic hotkey {hotkey} not found. "
                                    f"Please ensure your subaccount is properly registered."),
                    'hotkey_type': 'synthetic',
                    'status': None
                }

            if status != 'active':
                return {
                    'is_valid': False,
                    'error_message': (f"Synthetic hotkey {hotkey} is not active (status: {status}). "
                                    f"Please ensure your subaccount is properly registered."),
                    'hotkey_type': 'synthetic',
                    'status': status
                }

            # Valid synthetic hotkey
            return {
                'is_valid': True,
                'error_message': '',
                'hotkey_type': 'synthetic',
                'status': status
            }

        # Not synthetic - check if it's an entity hotkey
        # Use per-entity lock: only reads from single entity
        entity_lock = self._get_entity_lock(hotkey)
        with entity_lock:
            entity_data = self.entities.get(hotkey)

        if entity_data:
            # Entity hotkey cannot place orders directly
            return {
                'is_valid': False,
                'error_message': (f"Entity hotkey {hotkey} cannot place orders directly. "
                                f"Please use a subaccount (synthetic hotkey) to place orders."),
                'hotkey_type': 'entity',
                'status': None
            }

        # Regular hotkey (not synthetic, not entity)
        return {
            'is_valid': True,
            'error_message': '',
            'hotkey_type': 'regular',
            'status': None
        }

    def get_subaccount_dashboard_data(self, synthetic_hotkey: str) -> Optional[dict]:
        """
        Get comprehensive dashboard data for a subaccount by aggregating data from multiple RPC services.

        This method pulls existing data from:
        - ChallengePeriodClient: Challenge period status and bucket
        - DebtLedgerClient: Debt ledger data
        - PositionManagerClient: Open positions and leverage
        - LimitOrderClient: Unfilled limit orders
        - MinerStatisticsClient: Cached statistics (metrics, scores, rankings, etc.)
        - EliminationClient: Elimination status

        Args:
            synthetic_hotkey: The synthetic hotkey ({entity_hotkey}_{subaccount_id})

        Returns:
            Dict with aggregated dashboard data, or None if subaccount not found
        """
        # 1. Validate subaccount exists
        entity_hotkey, subaccount_id = parse_synthetic_hotkey(synthetic_hotkey)
        if not entity_hotkey:
            return None

        entity_data = self.get_entity_data(entity_hotkey)
        if not entity_data:
            return None

        subaccount = entity_data.subaccounts.get(subaccount_id)
        if not subaccount:
            return None

        # 2. Query each client (with graceful degradation on errors)
        time_now_ms = TimeUtil.now_in_millis()

        # Challenge period data
        challenge_data = None
        try:
            if self._challenge_period_client.has_miner(synthetic_hotkey):
                bucket = self._challenge_period_client.get_miner_bucket(synthetic_hotkey)
                start_time = self._challenge_period_client.get_miner_start_time(synthetic_hotkey)
                challenge_data = {
                    'bucket': bucket.value if bucket else None,
                    'start_time_ms': start_time
                }
        except Exception as e:
            logger.debug(f"[ENTITY_MANAGER] Challenge period data unavailable for {synthetic_hotkey}: {e}")

        # Debt ledger data
        ledger_data = None
        try:
            ledger = self._debt_ledger_client.get_ledger(synthetic_hotkey)
            if ledger:
                ledger_data = ledger.to_dict()  # Convert DebtLedger to dict for JSON serialization
        except Exception as e:
            logger.error(f"[ENTITY_MANAGER] Ledger data unavailable for {synthetic_hotkey}: {e}")

        # Position data
        positions_data = None
        try:
            positions = self._position_client.get_positions_for_one_hotkey(synthetic_hotkey, sort_positions=True)
            if positions:
                positions_data = PositionManagerClient.positions_to_dashboard_dict(positions, time_now_ms)
                # Add total leverage
                leverage = self._position_client.calculate_net_portfolio_leverage(synthetic_hotkey)
                positions_data['total_leverage'] = leverage
        except Exception as e:
            logger.error(f"[ENTITY_MANAGER] Position data unavailable for {synthetic_hotkey}: {e}")

        # Limit orders data (unfilled orders)
        limit_orders_data = None
        try:
            limit_orders_data = self._limit_order_client.to_dashboard_dict(synthetic_hotkey)
        except Exception as e:
            logger.error(f"[ENTITY_MANAGER] Limit orders data unavailable for {synthetic_hotkey}: {e}")

        account_size_data = None
        try:
            account_obj = self._miner_account_client.get_account(synthetic_hotkey)
            account_size_data = account_obj.to_dict() if account_obj else None
            if account_size_data:
                # to_dict() is the on-disk shape; the derived leverage block lives only on the
                # wire, so v1 merges what to_dashboard() splices in for v2.
                account_size_data.update(account_obj.leverage_limits())
                # As on v2, a dashboard shows whether the speed bump is on, not its record
                account_size_data['speed_bump'] = account_obj.speed_bump_on
                attach_correlated_exposure_report(account_size_data)
        except Exception as e:
            logger.error(f"[ENTITY_MANAGER] Account size data unavailable for {synthetic_hotkey}: {e}")


        # Statistics data (from cached miner statistics - refreshed every 5 minutes)
        statistics_data = None
        try:
            statistics_data = self._statistics_client.get_miner_statistics_for_hotkey(synthetic_hotkey)
        except Exception as e:
            logger.error(f"[ENTITY_MANAGER] Statistics data unavailable for {synthetic_hotkey}: {e}")

        # Elimination data
        elimination_data = None
        try:
            elimination_data = self._elimination_client.get_elimination(synthetic_hotkey)
        except Exception as e:
            logger.error(f"[ENTITY_MANAGER] Elimination data unavailable for {synthetic_hotkey}: {e}")

        # Drawdown stats (synthetic hotkeys only)
        drawdown_data = None
        try:
            drawdown_data = self._challenge_period_client.get_drawdown_stats(synthetic_hotkey)
        except Exception as e:
            logger.debug(f"[ENTITY_MANAGER] Drawdown stats unavailable for {synthetic_hotkey}: {e}")

        # Auto-promotion progress (None unless the subaccount is an auto-promotion candidate)
        auto_promotion_data = None
        try:
            auto_promotion_data = self._challenge_period_client.get_auto_promotion(synthetic_hotkey)
        except Exception as e:
            logger.debug(f"[ENTITY_MANAGER] Auto-promotion progress unavailable for {synthetic_hotkey}: {e}")

        # 3. Build aggregated response
        subaccount_info_dict = {
            'synthetic_hotkey': synthetic_hotkey,
            'entity_hotkey': entity_hotkey,
            'subaccount_id': subaccount_id,
            'subaccount_uuid': subaccount.subaccount_uuid,
            'asset_class': subaccount.asset_class,
            'account_size': subaccount.account_size,
            'status': subaccount.status,
            'created_at_ms': subaccount.created_at_ms,
            'eliminated_at_ms': subaccount.eliminated_at_ms,
            'account_type': subaccount.account_type,
            'standard_account_size': subaccount.standard_account_size,
            'pro_account_size': subaccount.pro_account_size,
            'payout_scale': subaccount.payout_scale,
        }
        if subaccount.hl_address:
            subaccount_info_dict['hl_address'] = subaccount.hl_address
        if subaccount.payout_address:
            subaccount_info_dict['payout_address'] = subaccount.payout_address

        return {
            'subaccount_info': subaccount_info_dict,
            'challenge_period': challenge_data,
            'ledger': ledger_data,
            'positions': positions_data,
            'limit_orders': limit_orders_data,
            'account_size_data': account_size_data,
            'statistics': statistics_data,
            'elimination': elimination_data,
            'drawdown': drawdown_data,
            'auto_promotion': auto_promotion_data,
        }

    def broadcast_subaccount_dashboard(self, synthetic_hotkey: str) -> None:
        if self.running_unit_tests:
            return

        try:
            self._websocket_client.broadcast_subaccount_dashboard(synthetic_hotkey)
        except Exception as e:
            logger.error(f"[ENTITY_MANAGER] Dashboard broadcast failed for {synthetic_hotkey}: {e}")

    def get_all_entities(self) -> Dict[str, EntityData]:
        """Get all entities."""
        # Use master lock: copying entire dict
        with self._entities_lock:
            return dict(self.entities)

    def get_hl_leaderboard_data(self, entity_hotkey: Optional[str] = None) -> dict:
        """
        Build leaderboard data for all HL subaccounts using batch queries.

        Args:
            entity_hotkey: Optional entity hotkey to filter subaccounts. If None,
                returns data across all entities (backwards compatible).

        Returns a dict with:
        - summary: global metrics (totalTraders, fundedTraders, inChallenge, eliminated, totalVolume)
        - fundedTraders: list of funded trader dicts sorted by PnL descending
        - challengeTraders: list of in-challenge trader dicts sorted by progress descending
        """
        time_now_ms = TimeUtil.now_in_millis()

        # 1. Collect all HL subaccounts (active + eliminated) from entities
        all_hl_subaccounts = []  # (hl_address, subaccount_info, synthetic_hotkey)
        with self._entities_lock:
            if entity_hotkey is not None:
                entity_data = self.entities.get(entity_hotkey)
                entities_iter = [entity_data] if entity_data is not None else []
            else:
                entities_iter = self.entities.values()
            for entity_data in entities_iter:
                for subaccount in entity_data.subaccounts.values():
                    if subaccount.hl_address:
                        all_hl_subaccounts.append((
                            subaccount.hl_address,
                            subaccount,
                            subaccount.synthetic_hotkey
                        ))

        active_subaccounts = [
            (addr, sa, shk) for addr, sa, shk in all_hl_subaccounts
            if sa.status == 'active'
        ]
        eliminated_subaccounts = [
            (addr, sa, shk) for addr, sa, shk in all_hl_subaccounts
            if sa.status == 'eliminated'
        ]
        active_hotkeys = [shk for _, _, shk in active_subaccounts]

        # 2. Batch fetch from RPC services
        # Challenge period buckets
        challenge_buckets = {}  # hotkey -> (bucket_str, start_time_ms)
        try:
            testing_miners = self._challenge_period_client.get_testing_miners()
            success_miners = self._challenge_period_client.get_success_miners()
            for hk, start_time in testing_miners.items():
                challenge_buckets[hk] = ('testing', start_time)
            for hk, start_time in success_miners.items():
                challenge_buckets[hk] = ('funded', start_time)
        except Exception as e:
            logger.error(f"[LEADERBOARD] Challenge period fetch failed: {e}")

        # Batch statistics
        batch_stats = {}
        try:
            batch_stats = self._statistics_client.get_miner_statistics_for_hotkeys(active_hotkeys)
        except Exception as e:
            logger.error(f"[LEADERBOARD] Batch statistics fetch failed: {e}")

        # Batch account data
        batch_accounts = {}
        try:
            batch_accounts = self._miner_account_client.get_accounts(active_hotkeys)
        except Exception as e:
            logger.error(f"[LEADERBOARD] Batch accounts fetch failed: {e}")

        # 3. Build trader entries
        funded_traders = []
        challenge_traders = []
        total_volume = 0.0
        total_payouts = 0.0

        for hl_address, subaccount, synthetic_hotkey in active_subaccounts:
            bucket_info = challenge_buckets.get(synthetic_hotkey)
            if not bucket_info:
                # Registered but no trades placed yet — include with null stats at bottom
                since = datetime.fromtimestamp(
                    subaccount.created_at_ms / 1000, tz=timezone.utc
                ).strftime('%b %Y')
                challenge_traders.append({
                    'address': hl_address,
                    'pnl': None,
                    'progress': None,
                    'sharpe': None,
                    'trades': 0,
                    'winRate': None,
                    'volume': 0,
                    'drawdown': None,
                    'since': since,
                    'noTrades': True,
                })
                continue

            bucket_str, bucket_start_time = bucket_info
            stats = batch_stats.get(synthetic_hotkey) or {}
            account = batch_accounts.get(synthetic_hotkey)

            # Extract common fields
            engagement = stats.get('engagement') or {}
            n_positions = engagement.get('n_positions') or 0
            trader_volume = engagement.get('total_volume', 0.0)
            percentage_profitable = engagement.get('percentage_profitable')
            win_rate = round(percentage_profitable * 100, 1) if percentage_profitable is not None else None
            drawdowns = stats.get('drawdowns') or {}
            pnl_info = stats.get('pnl_info') or {}
            raw_pnl = pnl_info.get('raw_pnl', 0.0) if isinstance(pnl_info, dict) else 0.0

            # Sharpe: extract from scores
            sharpe = None
            scores = stats.get('scores') or {}
            for asset_class_scores in scores.values():
                sharpe_data = asset_class_scores.get('sharpe') or {}
                if 'value' in sharpe_data:
                    sharpe = round(sharpe_data['value'], 2)
                    break

            account_size = subaccount.account_size
            balance = account.balance if account else account_size
            total_realized_pnl = account.total_realized_pnl if account else 0.0

            total_volume += trader_volume

            # Since date from created_at_ms
            since = datetime.fromtimestamp(
                subaccount.created_at_ms / 1000, tz=timezone.utc
            ).strftime('%b %Y')

            if bucket_str == 'funded':
                weight_info = stats.get('weight') or {}
                funded_traders.append({
                    'address': hl_address,
                    'pnl': round(total_realized_pnl, 2),
                    'funding': account_size,
                    'sharpe': sharpe,
                    'trades': n_positions,
                    'winRate': win_rate,
                    'volume': trader_volume,
                    'payouts': 0,
                    'since': since,
                    'rank': weight_info.get('rank'),
                })
            elif bucket_str == 'testing':
                # Calculate challenge progress
                asset_class = (subaccount.asset_class or '').lower()
                target_return = ValiConfig.SUBACCOUNT_CHALLENGE_RETURNS_THRESHOLD.get(
                    MinerAssetClass(asset_class) if MinerAssetClass.is_valid(asset_class) else None,
                    ValiConfig.SUBACCOUNT_CHALLENGE_RETURNS_THRESHOLD_DEFAULT
                )
                if synthetic_hotkey == "5EPeU7Y8bqokEVf31ZWPZkP3F7Kv1v3ALuhnpp5T5Fvfjp85_87":   # remove once eliminated or promoted
                    target_return = 0.08

                current_return = None
                progress = 0.0
                drawdown_percent = 0.0

                if isinstance(account_size, (int, float)) and account_size > 0 and isinstance(balance, (int, float)):
                    current_return = balance / account_size
                    returns_pct = (current_return - 1.0) * 100.0
                    target_pct = target_return * 100.0
                    if target_pct > 0:
                        progress = round(min(max((returns_pct / target_pct) * 100.0, 0.0), 100.0), 1)

                    max_return = account.max_return if account else current_return
                    if isinstance(max_return, (int, float)) and max_return > 0:
                        drawdown_percent = round(max((1.0 - (current_return / max_return)) * 100.0, 0.0), 1)

                challenge_traders.append({
                    'address': hl_address,
                    'pnl': round(total_realized_pnl, 2),
                    'progress': progress,
                    'sharpe': sharpe,
                    'trades': n_positions,
                    'winRate': win_rate,
                    'volume': trader_volume,
                    'drawdown': drawdown_percent,
                    'since': since,
                })

        # 4. Sort
        funded_traders.sort(key=lambda t: t.get('rank') or float('inf'))
        for i, trader in enumerate(funded_traders, 1):
            trader['rank'] = i

        challenge_traders.sort(key=lambda t: (t.get('noTrades', False), -(t.get('pnl') or 0)))

        # 5. Build summary
        summary = {
            'totalPaidOut': 0,
            'totalTraders': len(all_hl_subaccounts),
            'fundedTraders': len(funded_traders),
            'inChallenge': len(challenge_traders),
            'eliminated': len(eliminated_subaccounts),
            'totalVolume': total_volume,
        }

        return {
            'summary': summary,
            'fundedTraders': funded_traders,
            'challengeTraders': challenge_traders,
            'timestamp': time_now_ms,
        }

    # ==================== Challenge Period & Elimination Assessment ====================

    def assess_eliminations(self) -> int:
        """
        Check all active subaccounts against the elimination registry and mark eliminated ones.

        This runs periodically (every 5 minutes via daemon) to sync subaccount status
        with the central elimination registry managed by EliminationManager.

        Returns:
            int: Number of subaccounts newly marked as eliminated
        """
        eliminated_count = 0
        now_ms = TimeUtil.now_in_millis()

        # Get all eliminated hotkeys from the central registry
        eliminated_hotkeys = self._elimination_client.get_eliminated_hotkeys()

        # Use master lock: iterating over all entities
        with self._entities_lock:
            for entity_hotkey, entity_data in self.entities.items():
                for subaccount_id, subaccount in entity_data.subaccounts.items():
                    # Skip if already eliminated
                    if subaccount.status == "eliminated":
                        continue

                    synthetic_hotkey = subaccount.synthetic_hotkey

                    # Check if this synthetic hotkey is in eliminations
                    if synthetic_hotkey in eliminated_hotkeys:
                        # Get elimination details for logging
                        elimination_info = self._elimination_client.get_elimination(synthetic_hotkey)
                        reason = elimination_info.get('reason', 'unknown') if elimination_info else 'unknown'

                        logger.info(
                            f"[ENTITY_MANAGER] Subaccount {synthetic_hotkey} found in eliminations. "
                            f"Reason: {reason}. Marking as eliminated."
                        )

                        # Mark subaccount as eliminated
                        subaccount.status = "eliminated"
                        subaccount.eliminated_at_ms = now_ms
                        eliminated_count += 1

                        self.broadcast_subaccount_dashboard(synthetic_hotkey)

            # Persist changes if any subaccounts were eliminated
            if eliminated_count > 0:
                self._write_entities_from_memory_to_disk()

        if eliminated_count > 0:
            logger.info(
                f"[ENTITY_MANAGER] Elimination assessment complete: "
                f"{eliminated_count} subaccounts newly marked as eliminated"
            )

        return eliminated_count

    def sync_entity_data(self, entities_checkpoint_dict: dict) -> dict:
        """
        Sync entity data from a checkpoint dict (from auto-sync or mothership).

        This merges incoming entity data with existing data:
        - Creates new entities if they don't exist
        - Adds new subaccounts to existing entities
        - Updates subaccount status (active/eliminated)
        - Preserves local-only data (e.g., newer subaccounts)

        Only touches entity state. Challenge period buckets, MinerAccount fields (hl_address,
        leverage_tier) and asset selections come from their own checkpoint syncs.

        Args:
            entities_checkpoint_dict: Dict from checkpoint (entity_hotkey -> EntityData dict)

        Returns:
            dict: Sync statistics (entities_added, subaccounts_added, subaccounts_updated)
        """
        stats = {
            'entities_added': 0,
            'subaccounts_added': 0,
            'subaccounts_updated': 0,
            'entities_skipped': 0,
        }

        # Validate input
        if not isinstance(entities_checkpoint_dict, dict):
            logger.warning(f"[ENTITY_MANAGER] Invalid entities_checkpoint_dict type: {type(entities_checkpoint_dict)}. Expected dict.")
            return stats

        if not entities_checkpoint_dict:
            logger.debug("[ENTITY_MANAGER] Empty entities_checkpoint_dict provided, nothing to sync")
            return stats

        # Parse checkpoint dict to EntityData objects (with error handling)
        try:
            incoming_entities = EntityManager.parse_checkpoint_dict(entities_checkpoint_dict)
        except Exception as e:
            logger.error(f"[ENTITY_MANAGER] Failed to parse entity checkpoint dict: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return stats

        # Use master lock: modifying entities dict
        with self._entities_lock:
            for entity_hotkey, incoming_entity in incoming_entities.items():
                # A take outside PEM_MIN_TAKE..PEM_MAX_TAKE is not taken from the checkpoint
                incoming_take = incoming_entity.pem_take
                if incoming_take is not None and (
                        not math.isfinite(incoming_take)
                        or not ValiConfig.PEM_MIN_TAKE <= incoming_take <= ValiConfig.PEM_MAX_TAKE):
                    logger.warning(f"[ENTITY_MANAGER] Ignored pem_take {incoming_take!r} of {entity_hotkey} from sync")
                    incoming_entity.pem_take = None
                    incoming_entity.pem_registered_at_ms = None

                # Check if entity exists locally
                local_entity = self.entities.get(entity_hotkey)

                if not local_entity:
                    # New entity - add it
                    self.entities[entity_hotkey] = incoming_entity
                    # Create lock for new entity
                    self._entity_locks[entity_hotkey] = threading.RLock()

                    # Update HL address reverse index for all subaccounts
                    for sub in incoming_entity.subaccounts.values():
                        if sub.hl_address:
                            normalized_hl = self._normalize_hl_address(sub.hl_address)
                            if normalized_hl:
                                self._hl_address_to_synthetic[normalized_hl] = sub.synthetic_hotkey

                    stats['entities_added'] += 1
                    stats['subaccounts_added'] += len(incoming_entity.subaccounts)
                    logger.info(f"[ENTITY_MANAGER] Added new entity {entity_hotkey} with {len(incoming_entity.subaccounts)} subaccounts from sync")
                else:
                    # Entity exists - merge subaccounts
                    # Use per-entity lock for updates
                    entity_lock = self._get_entity_lock(entity_hotkey)
                    with entity_lock:
                        for sub_id, incoming_sub in incoming_entity.subaccounts.items():
                            local_sub = local_entity.subaccounts.get(sub_id)

                            if not local_sub:
                                # New subaccount - add it
                                local_entity.subaccounts[sub_id] = incoming_sub

                                # Update reverse index
                                with self._entities_lock:
                                    self._uuid_to_hotkey[incoming_sub.subaccount_uuid] = incoming_sub.synthetic_hotkey

                                # Update HL address reverse index
                                if incoming_sub.hl_address:
                                    normalized_hl = self._normalize_hl_address(incoming_sub.hl_address)
                                    if normalized_hl:
                                        self._hl_address_to_synthetic[normalized_hl] = incoming_sub.synthetic_hotkey

                                stats['subaccounts_added'] += 1
                                logger.info(f"[ENTITY_MANAGER] Added subaccount {incoming_sub.synthetic_hotkey} from sync")
                            else:
                                # Subaccount exists - update status if changed
                                if local_sub.status != incoming_sub.status:
                                    old_status = local_sub.status
                                    local_sub.status = incoming_sub.status
                                    local_sub.eliminated_at_ms = incoming_sub.eliminated_at_ms
                                    stats['subaccounts_updated'] += 1
                                    logger.info(f"[ENTITY_MANAGER] Updated subaccount {incoming_sub.synthetic_hotkey} status: {old_status} -> {incoming_sub.status}")

                                # Update HL address if added
                                if incoming_sub.hl_address and not local_sub.hl_address:
                                    local_sub.hl_address = incoming_sub.hl_address
                                    normalized_hl = self._normalize_hl_address(incoming_sub.hl_address)
                                    if normalized_hl:
                                        self._hl_address_to_synthetic[normalized_hl] = incoming_sub.synthetic_hotkey
                                    stats['subaccounts_updated'] += 1

                                # Update payout_address if added
                                if incoming_sub.payout_address and not local_sub.payout_address:
                                    local_sub.payout_address = incoming_sub.payout_address
                                    stats['subaccounts_updated'] += 1

                                # Backfill client_ref set-once: a claim must not
                                # be reassignable by a peer, so only fill when we
                                # have none and never overwrite an existing one.
                                if incoming_sub.client_ref and not local_sub.client_ref:
                                    local_sub.client_ref = incoming_sub.client_ref
                                    stats['subaccounts_updated'] += 1

                                # Update leverage_tier if changed; MinerAccounts are reconciled below
                                if incoming_sub.leverage_tier is not None and local_sub.leverage_tier != incoming_sub.leverage_tier:
                                    local_sub.leverage_tier = incoming_sub.leverage_tier
                                    stats['subaccounts_updated'] += 1

                                # Adopt a pro promotion: the sizing the payout scale is built from,
                                # and the asset class the pro account trades under
                                if self.adopt_pro_sizing(local_sub, incoming_sub):
                                    logger.info(
                                        f"[ENTITY_MANAGER] Synced pro sizing for {incoming_sub.synthetic_hotkey}: "
                                        f"account_size=${local_sub.account_size}, "
                                        f"standard=${local_sub.standard_account_size}, "
                                        f"pro=${local_sub.pro_account_size}, type={local_sub.account_type}, "
                                        f"payout_scale={local_sub.payout_scale}"
                                    )
                                    stats['subaccounts_updated'] += 1
                                if incoming_sub.asset_class and local_sub.asset_class != incoming_sub.asset_class:
                                    local_sub.asset_class = incoming_sub.asset_class
                                    stats['subaccounts_updated'] += 1

                        # Update next_subaccount_id to prevent ID collisions
                        if incoming_entity.next_subaccount_id > local_entity.next_subaccount_id:
                            local_entity.next_subaccount_id = incoming_entity.next_subaccount_id

                        # Adopt roles the mothership added after this entity was first synced
                        for role in incoming_entity.roles:
                            if role not in local_entity.roles:
                                local_entity.roles.append(role)
                                logger.info(f"[ENTITY_MANAGER] Added role {role} to entity {entity_hotkey} from sync")
                        for role in incoming_entity.fee_waived_roles:
                            if role not in local_entity.fee_waived_roles:
                                local_entity.fee_waived_roles.append(role)
                        if incoming_entity.pem_take is not None and local_entity.pem_take is None:
                            local_entity.pem_take = incoming_entity.pem_take
                            local_entity.pem_registered_at_ms = incoming_entity.pem_registered_at_ms
                        # The mothership's PEM status when it changed later than this copy (a lifted blacklist
                        # included); a close is never undone
                        if (incoming_entity.pem_status_updated_ms or -1) > (local_entity.pem_status_updated_ms or -1):
                            local_entity.pem_closed_at_ms = local_entity.pem_closed_at_ms or incoming_entity.pem_closed_at_ms
                            local_entity.pem_blacklisted_at_ms = incoming_entity.pem_blacklisted_at_ms
                            local_entity.pem_status_updated_ms = incoming_entity.pem_status_updated_ms
                            logger.info(f"[ENTITY_MANAGER] Synced the permissionless entity miner status of {entity_hotkey}")

            # Persist changes to disk
            self._write_entities_from_memory_to_disk()

        logger.info(f"[ENTITY_MANAGER] Entity sync complete: {stats}")
        return stats

    # ==================== Persistence ====================

    def _write_entities_from_memory_to_disk(self):
        """Write entity data from memory to disk."""
        if self.is_backtesting:
            return

        entity_data = self.to_checkpoint_dict()
        ValiBkpUtils.write_file(self.ENTITY_FILE, entity_data)

    def to_checkpoint_dict(self) -> dict:
        """Get entity data as a checkpoint dict for serialization."""
        # Use master lock: iterating over all entities
        with self._entities_lock:
            checkpoint = {}
            for entity_hotkey, entity_data in self.entities.items():
                checkpoint[entity_hotkey] = entity_data.model_dump()
            return checkpoint

    @staticmethod
    def parse_checkpoint_dict(json_dict: dict) -> Dict[str, EntityData]:
        """Parse checkpoint dict from disk."""
        entities = {}
        for entity_hotkey, entity_dict in json_dict.items():
            # Convert subaccount dicts back to SubaccountInfo objects
            subaccounts_dict = {}
            for sub_id_str, sub_dict in entity_dict.get("subaccounts", {}).items():
                sub = SubaccountInfo(**sub_dict)
                sub.leverage_tier = EntityManager._sanitize_leverage_tier(sub.leverage_tier, sub.synthetic_hotkey)
                subaccounts_dict[int(sub_id_str)] = sub

            entity_dict["subaccounts"] = subaccounts_dict
            entities[entity_hotkey] = EntityData(**entity_dict)

        return entities

    # ==================== Validator Broadcast Methods ====================

    # Fields an EntityRegistration broadcast carries: the entity's registration, not its subaccounts
    ENTITY_REGISTRATION_FIELDS = ("entity_hotkey", "registered_at_ms", "roles", "pem_take", "pem_registered_at_ms",
                                  "fee_waived_roles") + PEM_STATUS_FIELDS

    def broadcast_entity_registration(self, entity_hotkey: str):
        """Broadcast an EntityRegistration synapse with the entity's roles to other validators, so they accept the
        orders a permissionless entity miner relays without waiting for a checkpoint sync."""
        with self._entities_lock:
            entity_data = self.entities.get(entity_hotkey)
            if entity_data is None:
                return
            data = {k: v for k, v in entity_data.model_dump().items() if k in self.ENTITY_REGISTRATION_FIELDS}

        def create_synapse():
            return template.protocol.EntityRegistration(entity_data=data)

        self._broadcast_to_validators(
            synapse_factory=create_synapse,
            broadcast_name="EntityRegistration",
            context={"entity_hotkey": entity_hotkey}
        )

    def receive_entity_registration_update(self, entity_data: dict, sender_hotkey: str = None) -> bool:
        """
        Process an incoming entity registration from the mothership: create the entity if it is unknown, otherwise
        add the roles it does not have yet. As in sync_entity_data, roles are never removed, pem_take is only
        filled when unset, and the PEM status (closed, blacklisted) is taken when it changed later than the local copy
        (a close is never undone). Idempotent.

        Args:
            entity_data: entity_hotkey, registered_at_ms, roles, pem_take, pem_registered_at_ms, fee_waived_roles and
                PEM_STATUS_FIELDS
            sender_hotkey: The hotkey of the validator that sent this broadcast

        Returns:
            bool: True if successful, False otherwise
        """
        try:
            if not self.verify_broadcast_sender(sender_hotkey, "EntityRegistration"):
                return False

            entity_hotkey = entity_data.get("entity_hotkey")
            roles = entity_data.get("roles")
            if (not isinstance(entity_hotkey, str) or not entity_hotkey or is_synthetic_hotkey(entity_hotkey)
                    or not isinstance(roles, list) or not roles or not all(EntityRole.is_valid(r) for r in roles)):
                logger.warning(f"[ENTITY_MANAGER] Invalid entity registration broadcast: {entity_data}")
                return False
            fee_waived_roles = [r for r in (entity_data.get("fee_waived_roles") or []) if EntityRole.is_valid(r)]
            pem_take = entity_data.get("pem_take")
            pem_registered_at_ms = entity_data.get("pem_registered_at_ms")
            status = {field: entity_data.get(field) for field in PEM_STATUS_FIELDS}
            if any(value is not None and (not isinstance(value, int) or isinstance(value, bool))
                   for value in status.values()):
                logger.warning(f"[ENTITY_MANAGER] Invalid permissionless entity miner status in broadcast: {entity_data}")
                return False
            if pem_take is not None and (
                    isinstance(pem_take, bool) or not isinstance(pem_take, (int, float)) or not math.isfinite(pem_take)
                    or not ValiConfig.PEM_MIN_TAKE <= pem_take <= ValiConfig.PEM_MAX_TAKE):
                logger.warning(f"[ENTITY_MANAGER] Invalid pem_take in entity registration broadcast: {entity_data}")
                return False
            if pem_registered_at_ms is not None and (isinstance(pem_registered_at_ms, bool)
                                                     or not isinstance(pem_registered_at_ms, int)):
                logger.warning(f"[ENTITY_MANAGER] Invalid pem_registered_at_ms in broadcast: {entity_data}")
                return False

            with self._entities_lock:
                local_entity = self.entities.get(entity_hotkey)
                is_new = local_entity is None
                if is_new:
                    self.entities[entity_hotkey] = EntityData(
                        entity_hotkey=entity_hotkey,
                        subaccounts={},
                        next_subaccount_id=0,
                        registered_at_ms=entity_data.get("registered_at_ms") or TimeUtil.now_in_millis(),
                        roles=list(dict.fromkeys(roles)),
                        pem_take=pem_take,
                        pem_registered_at_ms=pem_registered_at_ms,
                        fee_waived_roles=list(dict.fromkeys(fee_waived_roles))
                    )
                    self._entity_locks.setdefault(entity_hotkey, threading.RLock())
                else:
                    for role in roles:
                        if role not in local_entity.roles:
                            local_entity.roles.append(role)
                    for role in fee_waived_roles:
                        if role not in local_entity.fee_waived_roles:
                            local_entity.fee_waived_roles.append(role)
                    if pem_take is not None and local_entity.pem_take is None:
                        local_entity.pem_take = pem_take
                        local_entity.pem_registered_at_ms = pem_registered_at_ms
                # The mothership's PEM status when it changed later than this copy (a lifted blacklist included); a
                # close is never undone
                entity = self.entities[entity_hotkey]
                if (status["pem_status_updated_ms"] or -1) > (entity.pem_status_updated_ms or -1):
                    entity.pem_closed_at_ms = entity.pem_closed_at_ms or status["pem_closed_at_ms"]
                    entity.pem_blacklisted_at_ms = status["pem_blacklisted_at_ms"]
                    entity.pem_status_updated_ms = status["pem_status_updated_ms"]
                self._write_entities_from_memory_to_disk()

            if is_new:
                self._challenge_period_client.set_miner_bucket(entity_hotkey, MinerBucket.ENTITY, TimeUtil.now_in_millis())
            logger.info(f"[ENTITY_MANAGER] Entity registration from broadcast: {entity_hotkey} roles {roles}")
            return True
        except Exception as e:
            logger.error(f"[ENTITY_MANAGER] Error processing entity registration broadcast: {e}")
            return False

    def broadcast_subaccount_registration(self, entity_hotkey: str, subaccount_info: SubaccountInfo):
        """Broadcast SubaccountRegistration synapse to other validators."""
        def create_synapse():
            data = subaccount_info.model_dump()
            data["entity_hotkey"] = entity_hotkey
            return template.protocol.SubaccountRegistration(subaccount_data=data)

        self._broadcast_to_validators(
            synapse_factory=create_synapse,
            broadcast_name="SubaccountRegistration",
            context={"synthetic_hotkey": subaccount_info.synthetic_hotkey}
        )

    def receive_subaccount_registration_update(self, subaccount_data: dict, sender_hotkey: str = None) -> bool:
        """
        Process an incoming subaccount registration from another validator.
        Ensures idempotent registration (handles duplicates gracefully).

        Args:
            subaccount_data: Dictionary containing entity_hotkey, subaccount_id, subaccount_uuid, synthetic_hotkey
            sender_hotkey: The hotkey of the validator that sent this broadcast

        Returns:
            bool: True if successful, False otherwise
        """
        try:
            # SECURITY: Verify sender using shared base class method
            if not self.verify_broadcast_sender(sender_hotkey, "SubaccountRegistration"):
                return False

            # Use master lock: might create new entity, then modify it
            with self._entities_lock:
                entity_hotkey = subaccount_data.get("entity_hotkey")

                # Reconstruct SubaccountInfo; fall back gracefully for older broadcasts missing created_at_ms
                subaccount_info_data = {k: v for k, v in subaccount_data.items() if k != "entity_hotkey"}
                if "created_at_ms" not in subaccount_info_data or subaccount_info_data["created_at_ms"] is None:
                    subaccount_info_data["created_at_ms"] = TimeUtil.now_in_millis()
                try:
                    subaccount_info = SubaccountInfo(**subaccount_info_data)
                except Exception as parse_err:
                    logger.warning(
                        f"[ENTITY_MANAGER] Invalid subaccount registration data: {parse_err}"
                    )
                    return False
                subaccount_info.leverage_tier = self._sanitize_leverage_tier(
                    subaccount_info.leverage_tier, subaccount_info.synthetic_hotkey
                )

                subaccount_id = subaccount_info.subaccount_id
                subaccount_uuid = subaccount_info.subaccount_uuid
                synthetic_hotkey = subaccount_info.synthetic_hotkey
                account_size = subaccount_info.account_size
                asset_class = subaccount_info.asset_class
                status = subaccount_info.status
                hl_address = subaccount_info.hl_address
                normalized_hl = self._normalize_hl_address(hl_address)
                payout_address = subaccount_info.payout_address

                logger.info(
                    f"[ENTITY_MANAGER] Processing subaccount registration for {synthetic_hotkey}"
                )

                # Validate all required fields are present
                if not all([entity_hotkey, subaccount_id is not None, subaccount_uuid, synthetic_hotkey,
                            account_size, asset_class]):
                    logger.warning(
                        f"[ENTITY_MANAGER] Invalid subaccount registration data - missing required fields: {subaccount_data}"
                    )
                    return False

                # Get or create entity data
                entity_data = self.entities.get(entity_hotkey)
                if not entity_data:
                    # Auto-create entity if doesn't exist (from broadcast)
                    entity_data = EntityData(
                        entity_hotkey=entity_hotkey,
                        subaccounts={},
                        next_subaccount_id=subaccount_id + 1,  # Ensure monotonic ID continues
                        registered_at_ms=TimeUtil.now_in_millis()
                    )
                    self.entities[entity_hotkey] = entity_data
                    # Create lock for this entity
                    self._entity_locks[entity_hotkey] = threading.RLock()
                    logger.info(f"[ENTITY_MANAGER] Auto-created entity {entity_hotkey} from broadcast")

                # Check if subaccount already exists (idempotent)
                if subaccount_id in entity_data.subaccounts:
                    existing_sub = entity_data.subaccounts[subaccount_id]
                    if existing_sub.subaccount_uuid == subaccount_uuid:
                        existing_sub = existing_sub.model_copy()
                        changed = False
                        # Update status if changed
                        if existing_sub.status != status:
                            logger.info(
                                f"[ENTITY_MANAGER] Updating subaccount {synthetic_hotkey} status: "
                                f"{existing_sub.status} -> {status}"
                            )
                            existing_sub.status = status
                            changed = True
                        # Update hl_address if previously None and now provided
                        if hl_address and not existing_sub.hl_address:
                            existing_sub.hl_address = hl_address
                            if normalized_hl:
                                self._hl_address_to_synthetic[normalized_hl] = synthetic_hotkey
                            if self._miner_account_client:
                                self._miner_account_client.set_hl_address(synthetic_hotkey, hl_address)
                            logger.info(
                                f"[ENTITY_MANAGER] Set hl_address {hl_address} for subaccount {synthetic_hotkey}"
                            )
                            changed = True
                        # Update payout_address if previously None and now provided
                        if payout_address and not existing_sub.payout_address:
                            existing_sub.payout_address = payout_address
                            logger.info(
                                f"[ENTITY_MANAGER] Set payout_address {payout_address} for subaccount {synthetic_hotkey}"
                            )
                            changed = True
                        # Adopt the sender's asset class. It is immutable for a standard subaccount,
                        # but a pro promotion moves it to all_markets and every validator has to
                        # enforce the same universe.
                        if asset_class and existing_sub.asset_class != asset_class:
                            logger.info(
                                f"[ENTITY_MANAGER] Updating subaccount {synthetic_hotkey} asset_class: "
                                f"{existing_sub.asset_class} -> {asset_class}"
                            )
                            existing_sub.asset_class = asset_class
                            self._asset_selection_client.process_asset_selection_request(
                                asset_selection=asset_class, miner=synthetic_hotkey, overwrite=True
                            )
                            changed = True
                        # Adopt a pro promotion's sizing, which the payout scale is built from.
                        # Authoritative: a rolled back promotion clears here too.
                        if self.adopt_pro_sizing(existing_sub, subaccount_info, allow_clear=True):
                            logger.info(
                                f"[ENTITY_MANAGER] Updating subaccount {synthetic_hotkey} pro sizing: "
                                f"account_size=${existing_sub.account_size}, "
                                f"standard=${existing_sub.standard_account_size}, "
                                f"pro=${existing_sub.pro_account_size}, type={existing_sub.account_type}, "
                                f"payout_scale={existing_sub.payout_scale}"
                            )
                            changed = True
                        # Adopt the sender's tier; the MinerAccount is checked even when the tier is
                        # unchanged so a re-broadcast repairs an account that lost the field
                        new_tier = subaccount_info.leverage_tier
                        if new_tier is not None:
                            if existing_sub.leverage_tier != new_tier:
                                existing_sub.leverage_tier = new_tier
                                logger.info(
                                    f"[ENTITY_MANAGER] Set leverage_tier {new_tier} for subaccount {synthetic_hotkey}"
                                )
                                changed = True
                            if self._miner_account_client:
                                account = self._miner_account_client.get_accounts([synthetic_hotkey]).get(synthetic_hotkey)
                                if account is None or account.leverage_tier != new_tier:
                                    self._miner_account_client.set_leverage_tier(synthetic_hotkey, new_tier)
                        if changed:
                            entity_data.subaccounts[subaccount_id] = existing_sub
                            self._write_entities_from_memory_to_disk()
                        else:
                            logger.debug(
                                f"[ENTITY_MANAGER] Subaccount {synthetic_hotkey} already exists (idempotent)"
                            )
                        return True
                    else:
                        logger.warning(
                            f"[ENTITY_MANAGER] Subaccount ID conflict for {entity_hotkey}:{subaccount_id}"
                        )
                        return False

                # Set asset selection for synthetic hotkey
                asset_selection_result = self._asset_selection_client.process_asset_selection_request(
                    asset_selection=asset_class,
                    miner=synthetic_hotkey
                )
                if not asset_selection_result.get('successfully_processed', False):
                    logger.warning(
                        f"[ENTITY_MANAGER] Failed to set asset selection for {synthetic_hotkey} via broadcast: "
                        f"{asset_selection_result.get('error_message', 'Unknown error')}"
                    )

                # Add to entity
                entity_data.subaccounts[subaccount_id] = subaccount_info

                # Update reverse indices
                with self._entities_lock:
                    self._uuid_to_hotkey[subaccount_uuid] = synthetic_hotkey
                    if normalized_hl:
                        self._hl_address_to_synthetic[normalized_hl] = synthetic_hotkey

                # Propagate hl_address to MinerAccount so buying_power uses the correct HS divisor
                if hl_address and self._miner_account_client:
                    self._miner_account_client.set_hl_address(synthetic_hotkey, hl_address)

                # Propagate leverage_tier to MinerAccount (mirrors create_subaccount)
                if subaccount_info.leverage_tier is not None and self._miner_account_client:
                    self._miner_account_client.set_leverage_tier(synthetic_hotkey, subaccount_info.leverage_tier)

                initial_bucket = MinerBucket(subaccount_info.initial_bucket or MinerBucket.SUBACCOUNT_CHALLENGE.value)

                # Set account size for synthetic hotkey (mirrors create_subaccount)
                if self._miner_account_client:
                    cpt = registration_cpt(account_size, subaccount_info.initial_bucket,
                                           subaccount_info.intraday_drawdown_threshold, subaccount_info.eod_hwm_threshold)
                    set_size_success = self._miner_account_client.set_miner_account_size(
                        synthetic_hotkey,
                        collateral_balance_theta=account_size / cpt,
                        timestamp_ms=TimeUtil.now_in_millis(),
                        account_size=account_size,
                        bucket=initial_bucket
                    )
                    if not set_size_success:
                        logger.warning(
                            f"[ENTITY_MANAGER] Failed to set account size for {synthetic_hotkey} via broadcast"
                        )

                # Update next_subaccount_id if needed
                if subaccount_id >= entity_data.next_subaccount_id:
                    entity_data.next_subaccount_id = subaccount_id + 1

                # Save to disk
                self._write_entities_from_memory_to_disk()

                # Register with challenge period
                try:
                    self._challenge_period_client.set_miner_bucket(
                        synthetic_hotkey, initial_bucket, subaccount_info.created_at_ms,
                        drawdown_criteria=DrawdownCriteria(subaccount_info.drawdown_criteria),
                        intraday_drawdown_threshold=subaccount_info.intraday_drawdown_threshold,
                        eod_hwm_threshold=subaccount_info.eod_hwm_threshold,
                    )
                except Exception as e:
                    logger.error(
                        f"[ENTITY_MANAGER] Failed to register {synthetic_hotkey} with challenge period via broadcast: {e}"
                    )

                logger.info(
                    f"[ENTITY_MANAGER] Registered subaccount {synthetic_hotkey} via broadcast"
                )
                return True

        except Exception as e:
            logger.error(f"[ENTITY_MANAGER] Error processing subaccount registration: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return False

    # ==================== Entity Endpoint URL Methods ====================

    def set_endpoint_url(self, entity_hotkey: str, endpoint_url: str) -> Tuple[bool, str]:
        """
        Set the public endpoint URL for an entity miner.

        Args:
            entity_hotkey: The VANTA_ENTITY_HOTKEY
            endpoint_url: The public-facing endpoint URL (http/https, max 512 chars)

        Returns:
            (success: bool, message: str)
        """
        # Validate URL
        if not endpoint_url or not isinstance(endpoint_url, str):
            return False, "endpoint_url is required"

        if len(endpoint_url) > 512:
            return False, "endpoint_url must be 512 characters or fewer"

        if not endpoint_url.startswith("http://") and not endpoint_url.startswith("https://"):
            return False, "endpoint_url must start with http:// or https://"

        with self._entities_lock:
            entity_data = self.entities.get(entity_hotkey)
            if not entity_data:
                return False, f"Entity {entity_hotkey} not found. Register first."

            entity_data.endpoint_url = endpoint_url
            self._write_entities_from_memory_to_disk()

        logger.info(f"[ENTITY_MANAGER] Set endpoint URL for {entity_hotkey}: {endpoint_url}")

        # Broadcast to other validators (non-mothership validators receive this)
        self.broadcast_entity_endpoint_update(entity_hotkey, endpoint_url)

        return True, f"Endpoint URL set successfully: {endpoint_url}"

    def get_endpoint_url_by_address(self, hl_address: str = None, subaccount: str = None) -> Optional[str]:
        """
        Resolve an HL address or synthetic hotkey to the entity's endpoint URL.

        Args:
            hl_address: Hyperliquid address (0x-prefixed)
            subaccount: Synthetic hotkey (entity_hotkey_N)

        Returns:
            The entity's endpoint URL, or None if not found
        """
        entity_hotkey = None

        if hl_address:
            # HL address -> synthetic hotkey -> entity_hotkey
            normalized_hl = self._normalize_hl_address(hl_address)
            with self._entities_lock:
                synthetic = self._hl_address_to_synthetic.get(normalized_hl) if normalized_hl else None
            if synthetic:
                parsed = parse_synthetic_hotkey(synthetic)
                if parsed[0]:
                    entity_hotkey = parsed[0]

        elif subaccount:
            # Synthetic hotkey -> entity_hotkey
            parsed = parse_synthetic_hotkey(subaccount)
            if parsed[0]:
                entity_hotkey = parsed[0]

        if not entity_hotkey:
            return None

        with self._entities_lock:
            entity_data = self.entities.get(entity_hotkey)
            if entity_data:
                return entity_data.endpoint_url

        return None

    def broadcast_entity_endpoint_update(self, entity_hotkey: str, endpoint_url: str):
        """
        Broadcast EntityEndpointUpdate synapse to other validators.

        Args:
            entity_hotkey: The VANTA_ENTITY_HOTKEY
            endpoint_url: The public-facing endpoint URL
        """
        def create_synapse():
            endpoint_data = {
                "entity_hotkey": entity_hotkey,
                "endpoint_url": endpoint_url
            }
            return template.protocol.EntityEndpointUpdate(endpoint_data=endpoint_data)

        self._broadcast_to_validators(
            synapse_factory=create_synapse,
            broadcast_name="EntityEndpointUpdate",
            context={"entity_hotkey": entity_hotkey}
        )

    def receive_entity_endpoint_update(self, endpoint_data: dict, sender_hotkey: str = None) -> bool:
        """
        Process an incoming EntityEndpointUpdate from another validator (mothership).

        Args:
            endpoint_data: Dictionary containing entity_hotkey and endpoint_url
            sender_hotkey: The hotkey of the validator that sent this broadcast

        Returns:
            bool: True if successful, False otherwise
        """
        try:
            # SECURITY: Verify sender using shared base class method
            if not self.verify_broadcast_sender(sender_hotkey, "EntityEndpointUpdate"):
                return False

            entity_hotkey = endpoint_data.get("entity_hotkey")
            endpoint_url = endpoint_data.get("endpoint_url")

            if not entity_hotkey or not endpoint_url:
                logger.warning(
                    f"[ENTITY_MANAGER] Invalid endpoint update data - missing required fields: {endpoint_data}"
                )
                return False

            with self._entities_lock:
                entity_data = self.entities.get(entity_hotkey)
                if not entity_data:
                    logger.warning(
                        f"[ENTITY_MANAGER] Entity {entity_hotkey} not found for endpoint update"
                    )
                    return False

                entity_data.endpoint_url = endpoint_url
                self._write_entities_from_memory_to_disk()

            logger.info(
                f"[ENTITY_MANAGER] Received endpoint URL update for {entity_hotkey}: {endpoint_url}"
            )
            return True

        except Exception as e:
            logger.error(f"[ENTITY_MANAGER] Error processing endpoint update: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return False

    def set_reg_fee_time(self, entity_hotkey: str, subaccount_id: int, time: int | None) -> bool:
        """
        Set reg_fee_slashed_ms to the given timestamp for a subaccount.

        Pass a millisecond timestamp to mark the fee as slashed, or None to clear the
        mark (e.g. to revert an optimistic mark when an on-chain slash fails).

        Args:
            entity_hotkey: The VANTA_ENTITY_HOTKEY
            subaccount_id: The subaccount ID
            time: Millisecond timestamp to record, or None to clear.

        Returns:
            True if updated successfully, False if not found.
        """
        entity_lock = self._get_entity_lock(entity_hotkey)
        with entity_lock:
            entity_data = self.entities.get(entity_hotkey)
            if not entity_data:
                return False
            subaccount = entity_data.subaccounts.get(subaccount_id)
            if not subaccount:
                return False
            subaccount.reg_fee_slashed_ms = time
            self._write_entities_from_memory_to_disk()
            logger.info(
                f"[ENTITY_MANAGER] Set reg_fee_slashed_ms={time} for subaccount {subaccount.synthetic_hotkey}"
            )
            return True

    def set_pro_fee_pending(self, entity_hotkey: str, subaccount_id: int, theta: float) -> bool:
        """
        Set the unslashed portion of a subaccount's pro promotion fee.

        Pass 0.0 once the fee has been slashed on-chain, or the original amount to restore the
        claim when an on-chain slash fails.

        Args:
            entity_hotkey: The VANTA_ENTITY_HOTKEY
            subaccount_id: The subaccount ID
            theta: Theta still owed for the pro promotion. Floored at zero; a fee owed is never negative.

        Returns:
            True if updated successfully, False if not found.
        """
        theta = max(0.0, theta or 0.0)
        entity_lock = self._get_entity_lock(entity_hotkey)
        with entity_lock:
            entity_data = self.entities.get(entity_hotkey)
            if not entity_data:
                return False
            subaccount = entity_data.subaccounts.get(subaccount_id)
            if not subaccount:
                return False
            subaccount.pro_fee_theta_pending = theta
            self._write_entities_from_memory_to_disk()
            logger.info(
                f"[ENTITY_MANAGER] Set pro_fee_theta_pending={theta} for subaccount {subaccount.synthetic_hotkey}"
            )
            return True

    # ==================== Testing/Admin Methods ====================

    def clear_all_entities(self):
        """Clear all entity data (for testing)."""
        if not self.running_unit_tests:
            raise Exception("Clearing entities is only allowed during unit tests.")

        # Use master lock: clearing entire dict
        with self._entities_lock:
            self.entities.clear()
            self._entity_locks.clear()
            self._hl_address_to_synthetic.clear()
            self._write_entities_from_memory_to_disk()
        with self._entity_whitelist_lock:
            self.entity_whitelist.clear()
            ValiBkpUtils.write_file(self.ENTITY_WHITELIST_FILE, self.entity_whitelist)

        logger.info("[ENTITY_MANAGER] Cleared all entity data")
