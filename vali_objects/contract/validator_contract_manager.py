# developer: jbonilla
# Copyright (c) 2024 Taoshi Inc
"""
ValidatorContractManager - Business logic for contract/collateral management.

This manager handles all collateral operations including:
- Deposit/withdrawal processing
- Slashing calculations
- Collateral record broadcasting

The manager contains NO RPC infrastructure - that lives in ContractServer.
This is pure business logic that can be tested independently.
"""
import json
import os
import math
import threading
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from contextlib import contextmanager
from dataclasses import replace
import requests
from collateral_sdk import Network
from collateral_sdk.errors import CriticalError
from typing import Dict, Any, Optional
import time
from time_util.time_util import TimeUtil
from vali_objects.challenge_period.challengeperiod_client import ChallengePeriodClient
from vali_objects.enums.miner_bucket_enum import MinerBucket
from vali_objects.utils.elimination.elimination_client import EliminationClient
from vali_objects.validator_broadcast_base import ValidatorBroadcastBase
from vali_objects.position_management.position_manager_client import PositionManagerClient
from vali_objects.contract import miner_burn, opening_burn
from vali_objects.contract.payout import CollateralManager, PayoutUnconfirmedError
from vali_objects.utils.vali_bkp_utils import ValiBkpUtils
from vali_objects.utils.vali_utils import ValiUtils
from vali_objects.vali_config import ValiConfig, RPCConnectionMode
import template.protocol
from vali_objects.vali_dataclasses.ledger.perf.perf_ledger_client import PerfLedgerClient
from vali_objects.miner_account.miner_account_client import MinerAccountClient
from vali_objects.miner_account.account_size_lock import AccountSizeLock
from vali_objects.utils.asset_selection.asset_selection_client import AssetSelectionClient
from vali_objects.enums.miner_asset_class_enum import MinerAssetClass
from vali_objects.miner_account.standard_miner import (StandardMinerAccount, OpeningRejected, RetryLater, UPGRADE_MESSAGE,
                                                          check_confirmed_collateral_pct, open_account,
                                                          opening_drawdown_rules, closing_slash_proportion,
                                                          elimination_slash_proportion)
from vali_objects.enums.elimination_reason_enum import EliminationReason
from vali_objects.enums.opening_refusal_code_enum import OpeningRefusalCode
from vali_objects.enums.standard_account_status_enum import StandardAccountStatus
from shared_objects.rpc.rpc_client_base import RPCCallTimeoutError
from shared_objects.subtensor_ops.metagraph_utils import is_validator_stake_weight
from entity_management.entity_client import EntityClient
from entity_management.entity_utils import is_synthetic_hotkey
from vali_objects.utils.entity_collateral.entity_collateral_client import EntityCollateralClient
from shared_objects.log import logger


# ==================== Constants ====================

TARGET_MS = 1782338400000
# How long opening quotes reuse the open-account count; openings count again under their lock
OPEN_ACCOUNTS_QUOTE_TTL_MS = 10_000
# How long opening quotes reuse a hotkey's collateral balance; an opening reads it again
QUOTE_BALANCE_TTL_MS = 10_000


class NotInMetagraph(RetryLater):
    """The hotkey is not in the last metagraph sync (not registered yet, or registered moments ago)."""
    code = OpeningRefusalCode.NOT_IN_METAGRAPH


class CollateralBusyError(RuntimeError):
    """Another collateral transaction held the signing lock for too long; nothing was sent to the chain."""


# ==================== Manager Implementation ====================

class ValidatorContractManager(ValidatorBroadcastBase):
    """
    Business logic for contract/collateral management.

    This manager contains ALL business logic for:
    - Deposit/withdrawal processing
    - Slashing calculations based on drawdown
    - Collateral record broadcasting to validators

    Account size tracking is delegated to MinerAccountManager via MinerAccountClient.

    NO RPC infrastructure here - pure business logic only.
    ContractServer wraps this manager and exposes methods via RPC.

    Inherits from ValidatorBroadcastBase for shared broadcast functionality.
    """

    def __init__(
        self,
        config=None,
        running_unit_tests=False,
        is_backtesting=False,
        connection_mode: RPCConnectionMode = RPCConnectionMode.RPC,
        slack_notifier=None
    ):
        """
        Initialize ValidatorContractManager.

        Creates own RPC clients internally (forward compatibility pattern):
        - PositionManagerClient
        - PerfLedgerClient
        - MetagraphClient
        - MinerAccountClient

        Args:
            config: Bittensor config
            running_unit_tests: Whether running in test mode
            is_backtesting: Whether backtesting
            connection_mode: RPC or LOCAL mode
            slack_notifier: Alerts when collateral switches between the custom node and the public endpoints
        """
        self.running_unit_tests = running_unit_tests
        self.config = config
        self.is_backtesting = is_backtesting
        self.connection_mode = connection_mode
        # One account opening at a time per hotkey
        self._account_locks: Dict[str, threading.Lock] = {}
        self._account_locks_guard = threading.Lock()
        # One opening at a time from the open-account count to the record write, so two cannot take the last slot
        self._opening_lock = threading.Lock()
        # (counted at ms, opening generation, count) of the open standard accounts, reused by quotes for
        # OPEN_ACCOUNTS_QUOTE_TTL_MS while no opening has landed since
        self._open_account_count_cache: Optional[tuple[int, int, int]] = None
        # (counted at ms, opening generation, _promo_usage()) of the launch promotion, reused the same way
        self._promo_usage_cache: Optional[tuple[int, int, frozenset]] = None
        # Bumped by every opening, so a count a quote took before it, even one stored after it, is never reused
        self._opening_generation = 0
        # hotkey -> (read at ms, collateral theta), reused by quotes for QUOTE_BALANCE_TTL_MS. Only hotkeys in the
        # metagraph reach the read, and expired entries are dropped on every write, so it stays small
        self._quote_balance_cache: Dict[str, tuple[int, float]] = {}
        self._quote_balance_cache_lock = threading.Lock()
        # Account openings whose burn is not settled (signed, sent, or landed before the record was written), kept on
        # disk with the signed transaction: a retry or a restart sends that same transaction again and opens the account
        # on the record it paid for once it lands, never signing another while it can still land (mothership)
        self._burn_intents_lock = threading.Lock()
        self._burn_intents_unreadable = False
        self._burn_intents: Dict[str, dict] = self._load_burn_intents()
        # The latest refusal of each hotkey's opening on the miner's own burns, until its account opens (mothership):
        # what GET /account/status answers, and what the settler alerts on if the hotkey is eliminated first, as such a
        # burn can then never open an account
        self._burn_refusals_lock = threading.Lock()
        self._burn_refusals: Dict[str, dict] = self._load_burn_refusals()
        # Reads of the burns miners make themselves and send with their openings (miner_burn): a websocket of their
        # own, one read at a time, never the collateral signing connection or its lock; the burns read as counting are
        # kept, so an opening sent again reads only the rest
        self._burn_read_lock = threading.Lock()
        self._burn_substrate = None
        self._burn_evm = None
        # The same on the validator's own node (--collateral.chain_endpoint), tried first while it is healthy
        self._node_burn_substrate = None
        self._node_burn_evm = None
        self._verified_burns = miner_burn.VerifiedBurns()
        # After the node refuses a read for the rate of requests (HTTP 429), no burn is read until then (monotonic s),
        # backing off from BURN_RATE_LIMIT_BACKOFF_S, doubling up to BURN_RATE_LIMIT_BACKOFF_MAX_S, until a read
        # succeeds; under _burn_read_times_lock
        self._burn_reads_paused_until = 0.0
        self._burn_rate_limit_backoff_s = 0.0
        # hotkey -> when its burns were last read (monotonic s), for BURN_READ_MIN_INTERVAL_S
        self._burn_read_times: Dict[str, float] = {}
        self._burn_read_times_lock = threading.Lock()
        # Chain reads that keep failing (collateral balances, miners' burns): kind -> [failing since ms, alerted ms,
        # last failure ms, failures], under _chain_read_lock
        self._chain_read_failures: Dict[str, list] = {}
        self._chain_read_lock = threading.Lock()

        # Create RPC clients (forward compatibility - no parameter passing)
        self._position_client = PositionManagerClient(
            port=ValiConfig.RPC_POSITIONMANAGER_PORT,
            connection_mode=connection_mode
        )
        self._perf_ledger_client = PerfLedgerClient(connection_mode=connection_mode)

        # Store network type for dynamic max_theta property (before initializing base class)
        self.is_testnet = config.subtensor.network == "test"

        # Initialize ValidatorBroadcastBase with broadcast configuration (derives is_mothership internally)
        ValidatorBroadcastBase.__init__(
            self,
            running_unit_tests=running_unit_tests,
            is_testnet=self.is_testnet,
            config=config,
            connection_mode=connection_mode
        )

        # MinerAccountClient for account size operations
        self._miner_account_client = MinerAccountClient(connection_mode=connection_mode)

        # EntityClient for checking entity subaccounts during withdrawals
        self._entity_client = EntityClient(connection_mode=connection_mode, connect_immediately=False)

        # EntityCollateralClient for required collateral checks during withdrawals
        self._entity_collateral_client = EntityCollateralClient(connection_mode=connection_mode, connect_immediately=False)

        self._challenge_period_client = ChallengePeriodClient(connection_mode=connection_mode)
        self._elimination_client = EliminationClient(connection_mode=connection_mode)
        # A standard account trades all markets: the opening sets the asset selection
        self._asset_selection_client = AssetSelectionClient(connection_mode=connection_mode)

        # Lock for test collateral balances dict (prevents concurrent modifications in tests)
        self._test_balances_lock = threading.Lock()
        # (TEST ONLY) The drawdown tiers' start in place of the configured one, when set: (start ms or None,)
        self._test_tiers_start: Optional[tuple[Optional[int]]] = None
        # (TEST ONLY) The opening burn's start in place of the configured one, when set: (start ms or None,)
        self._test_burn_start: Optional[tuple[Optional[int]]] = None
        # Lock for coldkey-hotkey ownership cache (prevents concurrent modifications)
        self._coldkey_hotkey_cache_lock = threading.Lock()

        # Ownership chain-lookup bounds (seconds); see verify_coldkey_owns_hotkey.
        self.OWNERSHIP_QUERY_TIMEOUT_S = 10.0
        self.OWNERSHIP_FAILURE_COOLDOWN_S = 30.0

        self._slack_notifier = slack_notifier
        if self._burn_intents_unreadable and self.is_mothership:
            self._alert(f"The pending account opening burns in {self._burn_intents_file()} cannot be read or are "
                        f"missing: openings under the burn rules are refused. Never delete the file: each burn in it "
                        f"may still land; restore or repair it")

        # --collateral.chain_endpoint (e.g. a self-hosted node at ws://10.0.0.5:9944) carries
        # collateral traffic only; the metagraph and weight setting stay on --subtensor.chain_endpoint.
        # The node serves substrate and EVM RPC on the same port, so the EVM endpoint is that URL
        # over http(s). The public endpoints stay available: collateral runs on them whenever the
        # node is unhealthy, and a monitor thread switches back once it recovers.
        self._collateral_network = Network.TESTNET if self.is_testnet else Network.MAINNET
        self._public_collateral_manager = CollateralManager(self._collateral_network)
        self._node_collateral_manager = None
        self.collateral_manager = self._public_collateral_manager
        self._collateral_evm_endpoint = None
        self._collateral_subtensor_endpoint = None
        chain_endpoint = getattr(getattr(config, 'collateral', None), 'chain_endpoint', None)
        if isinstance(chain_endpoint, str) and chain_endpoint:
            if chain_endpoint.startswith(('ws://', 'wss://')):
                self._collateral_subtensor_endpoint = chain_endpoint
                self._collateral_evm_endpoint = 'http' + chain_endpoint[len('ws'):]
            else:
                logger.error(
                    f"--collateral.chain_endpoint {chain_endpoint} is not a ws:// or wss:// URL; "
                    f"collateral operations will use the public endpoints"
                )

        if self._collateral_evm_endpoint is not None:
            problem = self._collateral_node_problem(self.COLLATERAL_ENDPOINT_RETURN_LAG_BLOCKS)
            if problem == self.COLLATERAL_NODE_LAG_UNKNOWN:
                # Right chain, synced and peered; only its lag can't be measured with the public
                # endpoint unreachable, and then the public endpoints are no better a choice
                problem = None
            if problem is None:
                try:
                    self._node_collateral_manager = CollateralManager(
                        self._collateral_network,
                        evm_endpoint=self._collateral_evm_endpoint,
                        subtensor_endpoint=self._collateral_subtensor_endpoint,
                    )
                    self.collateral_manager = self._node_collateral_manager
                except Exception as e:
                    problem = str(e)
            if problem is not None:
                msg = (f"Collateral node {chain_endpoint} is unhealthy at startup ({problem}); "
                       f"collateral operations will use the public endpoints until it recovers")
                logger.error(msg)
                if self._slack_notifier:
                    self._slack_notifier.send_message(f"⚠️ {msg}", level="error", bypass_cooldown=True)
            if not running_unit_tests:
                threading.Thread(target=self._monitor_collateral_endpoint, daemon=True,
                                 name="collateral_endpoint_monitor").start()

        logger.info(
            f"Using {self._collateral_network.name.lower()} collateral manager "
            f"(evm: {getattr(self.collateral_manager, 'evm_endpoint', self._collateral_network.evm_endpoint)}, "
            f"subtensor: {getattr(self.collateral_manager, 'subtensor_endpoint', self._collateral_network.subtensor_network)})"
        )

        # GCP secret manager
        self._gcp_secret_manager_client = None

        # Test collateral balance registry (only used when running_unit_tests=True)
        # Allows tests to inject specific collateral balances instead of making blockchain calls
        # Key: miner_hotkey -> Value: balance in rao (int)
        self._test_collateral_balances: Dict[str, int] = {}

        # Test collateral balance queue (only used when running_unit_tests=True)
        # Allows tests to inject a sequence of balances for the same miner
        # Key: miner_hotkey -> Value: list of balances (FIFO queue)
        # This is needed for race condition tests that simulate multiple concurrent balance changes
        self._test_collateral_balance_queues: Dict[str, list] = {}

        # Coldkey-hotkey ownership cache
        # Key: (coldkey_ss58, hotkey_ss58) -> Value: is_owner (bool)
        # Cached permanently in memory (cleared only on restart)
        self._coldkey_hotkey_cache: Dict[tuple[str, str], bool] = {}

        # Bounded on-chain ownership lookups. query_subtensor has no timeout of
        # its own, so a slow/hung chain endpoint would pin the calling
        # (REST-facing) thread indefinitely; the query runs on this small
        # executor and the caller waits at most OWNERSHIP_QUERY_TIMEOUT_S.
        # After a failure, retries for the same key are short-circuited for
        # OWNERSHIP_FAILURE_COOLDOWN_S so a down chain can't stack up threads.
        self._ownership_query_executor = ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="owner-query")
        self._ownership_failure_ts: Dict[tuple[str, str], float] = {}

        # Journal of every collateral transaction (see _journal). Not written in unit tests.
        self._journal_path = None if running_unit_tests else os.path.join(
            ValiBkpUtils.get_vali_dir(running_unit_tests), self.JOURNAL_FILE_NAME)
        if not running_unit_tests:
            # Rotate only once every unfinished transaction is reported, or one could move out unreported
            if self._report_unfinished_operations():
                self._rotate_journal()
            threading.Thread(target=self._monitor_chain_writes, daemon=True,
                             name="collateral_write_monitor").start()

        self.setup()

    # ==================== Properties ====================

    @property
    def max_theta(self) -> float:
        """Get the current maximum collateral balance limit in theta tokens."""
        if self.is_testnet:
            return ValiConfig.MAX_COLLATERAL_BALANCE_TESTNET
        else:
            return ValiConfig.MAX_COLLATERAL_BALANCE_THETA

    @property
    def min_theta(self) -> float:
        """Get the current minimum collateral balance limit in theta tokens."""
        if self.is_testnet:
            return ValiConfig.MIN_COLLATERAL_BALANCE_TESTNET
        else:
            return ValiConfig.MIN_COLLATERAL_BALANCE_THETA


    # ==================== Setup Methods ====================

    def setup(self):
        """
        reinstate wrongfully eliminated miner deposits
        update all miner account sizes when COST_PER_THETA changes
        """
        if not self.is_mothership:
            return

        now_ms = TimeUtil.now_in_millis()
        if now_ms > TARGET_MS:
            return

        miners_to_reinstate = {}
        for miner, amount in miners_to_reinstate.items():
            self.force_deposit(amount, miner)

        update_thread = threading.Thread(target=self.refresh_miner_account_sizes, daemon=True)
        update_thread.start()
        logger.info("Miner account size refresh started in background thread")

    def refresh_miner_account_sizes(self):
        """
        refresh miner account sizes
        """
        # Let the orchestrator finish bringing up the miner_account RPC server before the first call.
        time.sleep(10)
        hotkeys = []
        update_count = 0
        for hotkey in hotkeys:
            try:
                prev_acct_size = self._miner_account_client.get_miner_account_size(hotkey)
                logger.info(f"Current account size for {hotkey}: ${prev_acct_size:,.2f}")
                self._set_miner_account_size(hotkey)
                update_count += 1
                time.sleep(0.5)
            except Exception as e:
                logger.error(f"Failed to update account size for {hotkey}: {e}")
        logger.info(f"Account size refresh completed for {update_count} miners")

    def health_check(self) -> dict:
        """Health check for monitoring: "degraded" while a collateral transaction has held the signing lock
        longer than CHAIN_WRITE_STUCK_S, which is what a hung chain connection looks like from outside."""
        active = ValidatorContractManager._chain_write_active
        age_s = time.time() - active["started_s"] if active else 0.0
        return {
            "status": "degraded" if age_s > self.CHAIN_WRITE_STUCK_S else "ok",
            "timestamp_ms": TimeUtil.now_in_millis(),
            # collateral_sdk < 1.0.12 has no endpoint overrides and always uses the network's endpoint
            "collateral_endpoint": getattr(self.collateral_manager, "evm_endpoint", self._collateral_network.evm_endpoint),
            "chain_write_in_flight": active["operation"] if active else None,
            "chain_write_hotkey": active["hotkey"] if active else None,
            "chain_write_age_s": round(age_s, 1),
            "last_chain_success_ms": ValidatorContractManager._last_chain_success_ms,
        }

    # ==================== Chain writes: one at a time, journaled ====================
    #
    # Every collateral transaction is signed by the same two keys (the contract owner's EVM key and the
    # vault coldkey) and, on the substrate side, sent over the SDK's one websocket. The RPC server runs
    # each caller on its own thread, so without this lock a deposit, a withdrawal and a slash could
    # fetch the same nonce (one then never mines) or read each other's replies off the socket (the
    # service then hangs until restarted). Class-level: there is one signer per process.
    _CHAIN_WRITE_LOCK = threading.RLock()
    _chain_write_active: Optional[dict] = None
    # Set where a transaction (or a balance read) is known to have succeeded, never on leaving _chain_write:
    # an early return out of it is as often a failure (a bad extrinsic, an unconfirmed slash) as a success
    _last_chain_success_ms: Optional[int] = None
    # How long a transaction waits for the one ahead of it before giving up, having sent nothing
    CHAIN_WRITE_LOCK_TIMEOUT_S = 240.0
    # A transaction holding the lock this long is reported as stuck; with the monitor's interval, the alert
    # goes out before the transactions queued behind it start giving up
    CHAIN_WRITE_STUCK_S = 180.0
    CHAIN_WRITE_MONITOR_INTERVAL_S = 30.0

    @contextmanager
    def _chain_write(self, operation: str, hotkey: Optional[str] = None, timeout_s: Optional[float] = None):
        """Hold the signing lock for one collateral transaction. Raises CollateralBusyError, before
        anything is sent, when the transaction ahead does not finish in timeout_s (default
        CHAIN_WRITE_LOCK_TIMEOUT_S; shorter for a caller inside a tighter RPC timeout)."""
        cls = ValidatorContractManager
        wait_s = self.CHAIN_WRITE_LOCK_TIMEOUT_S if timeout_s is None else timeout_s
        if not cls._CHAIN_WRITE_LOCK.acquire(timeout=wait_s):
            active = cls._chain_write_active or {}
            raise CollateralBusyError(
                f"Another collateral transaction ({active.get('operation')} for {active.get('hotkey')}) is still "
                f"in progress after {wait_s:.0f}s; nothing was sent, try again shortly")
        previous = cls._chain_write_active
        cls._chain_write_active = {"operation": operation, "hotkey": hotkey, "started_s": time.time(),
                                   "alerted": False}
        try:
            yield
        finally:
            cls._chain_write_active = previous
            cls._CHAIN_WRITE_LOCK.release()

    def _monitor_chain_writes(self):
        """Alert once when a collateral transaction has held the signing lock for CHAIN_WRITE_STUCK_S."""
        from shared_objects.rpc.shutdown_coordinator import ShutdownCoordinator
        while not ShutdownCoordinator.is_shutdown():
            time.sleep(self.CHAIN_WRITE_MONITOR_INTERVAL_S)
            try:
                active = ValidatorContractManager._chain_write_active
                if not active or active["alerted"]:
                    continue
                age_s = time.time() - active["started_s"]
                if age_s > self.CHAIN_WRITE_STUCK_S:
                    active["alerted"] = True
                    self._alert(
                        f"Collateral {active['operation']} for {active['hotkey']} has been running for "
                        f"{age_s:.0f}s and is blocking every other collateral transaction; the chain "
                        f"connection is likely hung. Check {self.JOURNAL_FILE_NAME} before restarting.")
            except Exception as e:
                logger.error(f"Collateral write monitor error: {e}")

    def _alert(self, message: str) -> None:
        """Log an error that needs an operator and send it to Slack."""
        logger.error(message)
        notifier = getattr(self, "_slack_notifier", None)
        if notifier:
            try:
                notifier.send_message(f"🚨 {message}", level="error", bypass_cooldown=True)
            except Exception as e:
                logger.error(f"Failed to send collateral alert to Slack: {e}")

    # One JSON line per event of each collateral transaction: "started" before anything is sent, then
    # "succeeded", "failed" (the SDK reverted or nothing landed) or "critical" (funds may be in limbo).
    # A "started" with no outcome is a transaction a restart or crash cut short; it is reported at the
    # next startup, since by then nothing in memory knows which step it reached.
    JOURNAL_FILE_NAME = "collateral_operations.jsonl"
    _journal_lock = threading.Lock()

    def _journal(self, op_id: str, operation: str, event: str, hotkey: Optional[str] = None, **details) -> None:
        path = getattr(self, "_journal_path", None)
        if not path:
            return
        try:
            record = {"op_id": op_id, "operation": operation, "event": event, "hotkey": hotkey,
                      "time_ms": TimeUtil.now_in_millis(), **details}
            with self._journal_lock:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record, default=str) + "\n")
                    f.flush()
                    os.fsync(f.fileno())
        except Exception as e:
            logger.error(f"Failed to journal collateral {operation} {event} for {hotkey}: {e}")

    @staticmethod
    def _new_op_id() -> str:
        return uuid.uuid4().hex[:12]

    def _record_failure(self, op_id: str, operation: str, hotkey: Optional[str], error: Exception) -> None:
        """Journal a failed transaction; a CriticalError (the SDK could neither finish nor revert, so funds
        may sit in the vault uncredited or be credited twice) also alerts an operator."""
        if isinstance(error, CriticalError):
            self._journal(op_id, operation, "critical", hotkey, error=str(error))
            self._alert(f"Collateral {operation} for {hotkey} needs manual reconciliation (op {op_id}): {error}")
        else:
            self._journal(op_id, operation, "failed", hotkey, error=str(error))

    def _unfinished_operations(self) -> list[dict]:
        """The journal's transactions that started and never recorded an outcome."""
        path = getattr(self, "_journal_path", None)
        if not path or not os.path.exists(path):
            return []
        last_by_op: Dict[str, dict] = {}
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    record = json.loads(line)
                    last_by_op[record["op_id"]] = record
                except Exception:
                    continue
        return [record for record in last_by_op.values() if record.get("event") == "started"]

    def _report_unfinished_operations(self) -> bool:
        """At startup: alert on every transaction the previous process left without an outcome, then mark
        it so it is reported once. False when the journal could not be checked."""
        try:
            unfinished = self._unfinished_operations()
            if not unfinished:
                return True
            lines = [
                f"- {r['operation']} for {r.get('hotkey')} started {TimeUtil.millis_to_formatted_date_str(r['time_ms'])} UTC"
                f" (op {r['op_id']}, " + ", ".join(
                    f"{k}={v}" for k, v in r.items()
                    if k not in ("op_id", "operation", "event", "hotkey", "time_ms")) + ")"
                for r in unfinished]
            self._alert(
                f"{len(unfinished)} collateral transaction(s) were cut short by a restart and their outcome is "
                f"unknown; compare each with the chain (vault stake and contract balance):\n" + "\n".join(lines))
            for r in unfinished:
                self._journal(r["op_id"], r["operation"], "abandoned", r.get("hotkey"))
            return True
        except Exception as e:
            logger.error(f"Failed to check the collateral journal for unfinished transactions: {e}")
            return False

    JOURNAL_ROTATE_BYTES = 10 * 1024 * 1024
    JOURNAL_KEEP_ROTATED = 3

    def _rotate_journal(self) -> None:
        """At startup, after the unfinished report: move a large journal aside, keeping the last few. Every
        transaction in it has an outcome by then."""
        path = getattr(self, "_journal_path", None)
        try:
            if not path or not os.path.exists(path) or os.path.getsize(path) < self.JOURNAL_ROTATE_BYTES:
                return
            for i in range(self.JOURNAL_KEEP_ROTATED - 1, 0, -1):
                if os.path.exists(f"{path}.{i}"):
                    os.replace(f"{path}.{i}", f"{path}.{i + 1}")
            os.replace(path, f"{path}.1")
            logger.info(f"Rotated the collateral journal to {path}.1")
        except Exception as e:
            logger.error(f"Failed to rotate the collateral journal: {e}")

    # Collateral node failover (--collateral.chain_endpoint)
    COLLATERAL_ENDPOINT_CHECK_INTERVAL_S = 60.0
    COLLATERAL_ENDPOINT_TIMEOUT_S = 5.0
    # Hysteresis: a node in use is left once it is more than 20 blocks (~4 min) behind the public
    # endpoint, but only used again (or at startup) within 2 blocks, so it has caught up on the
    # nonces and balances changed while collateral ran on the public endpoints.
    COLLATERAL_ENDPOINT_MAX_LAG_BLOCKS = 20
    COLLATERAL_ENDPOINT_RETURN_LAG_BLOCKS = 2
    # Consecutive checks needed to switch, so a node on the edge doesn't flap every minute
    COLLATERAL_ENDPOINT_FAILS_TO_LEAVE = 2
    COLLATERAL_ENDPOINT_PASSES_TO_RETURN = 3
    # The node checks out but the public endpoint can't be reached to measure its lag
    COLLATERAL_NODE_LAG_UNKNOWN = "lag unknown: public endpoint unreachable"
    GENESIS_HASHES = {
        Network.MAINNET: "0x2f0555cc76fc2840a25a6ea3b9637146806f1f44b090c175ffde2a7e5ab36c03",
        Network.TESTNET: "0x8f9cf856bf558a14440e75569c9e58594757048d7b3a84b5d25f6bd978263105",
    }

    def _collateral_node_problem(self, max_lag_blocks: int) -> Optional[str]:
        """Why the --collateral.chain_endpoint node can't serve collateral right now, or None if it can:
        it must answer, serve this network's chain (genesis hash and EVM chain id), have finished
        syncing, have peers (a node without them stops importing blocks while reporting it isn't
        syncing), and be within max_lag_blocks of the public endpoint. Returns
        COLLATERAL_NODE_LAG_UNKNOWN when everything but the lag checks out and the public endpoint
        can't be reached to measure it."""
        def call(url, method, params=None):
            response = requests.post(url, json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params or []},
                                     timeout=self.COLLATERAL_ENDPOINT_TIMEOUT_S)
            response.raise_for_status()
            body = response.json()
            if "error" in body:
                raise RuntimeError(body["error"])
            return body["result"]

        url = self._collateral_evm_endpoint
        try:
            genesis = call(url, "chain_getBlockHash", [0])
            if genesis != self.GENESIS_HASHES[self._collateral_network]:
                return f"wrong chain: genesis {genesis} is not {self._collateral_network.name}"
            chain_id = int(call(url, "eth_chainId"), 16)
            if chain_id != self._collateral_network.evm_chain_id:
                return f"wrong chain: EVM chain id {chain_id}, expected {self._collateral_network.evm_chain_id}"
            health = call(url, "system_health")
            if health["isSyncing"]:
                return "still syncing"
            if health.get("shouldHavePeers", True) and not health.get("peers"):
                return "no peers"
            node_block = int(call(url, "chain_getHeader")["number"], 16)
        except Exception as e:
            return f"unreachable: {e}"
        try:
            public_block = int(call(self._public_collateral_manager.evm_endpoint, "chain_getHeader")["number"], 16)
        except Exception:
            return self.COLLATERAL_NODE_LAG_UNKNOWN
        if public_block - node_block > max_lag_blocks:
            return f"stale: block {node_block}, public endpoint at {public_block}"
        return None

    def _monitor_collateral_endpoint(self):
        """Switch collateral to the public endpoints while the custom node is unhealthy and back once it
        recovers, after COLLATERAL_ENDPOINT_FAILS_TO_LEAVE / COLLATERAL_ENDPOINT_PASSES_TO_RETURN checks
        in a row. A check that can't measure the node's lag changes nothing. Each SDK call finishes on
        the endpoint it started on; the later steps of a multi-step operation (e.g. a slash's burn) use
        whichever endpoint is active when they run."""
        from shared_objects.rpc.shutdown_coordinator import ShutdownCoordinator
        fails = passes = 0
        while not ShutdownCoordinator.is_shutdown():
            time.sleep(self.COLLATERAL_ENDPOINT_CHECK_INTERVAL_S)
            try:
                on_node = self._node_collateral_manager is not None and self.collateral_manager is self._node_collateral_manager
                problem = self._collateral_node_problem(
                    self.COLLATERAL_ENDPOINT_MAX_LAG_BLOCKS if on_node else self.COLLATERAL_ENDPOINT_RETURN_LAG_BLOCKS)
                if problem == self.COLLATERAL_NODE_LAG_UNKNOWN:
                    continue
                if problem is None:
                    passes, fails = passes + 1, 0
                else:
                    passes, fails = 0, fails + 1
                if on_node and fails >= self.COLLATERAL_ENDPOINT_FAILS_TO_LEAVE:
                    self.collateral_manager = self._public_collateral_manager
                    fails = 0
                    msg = (f"Collateral node {self._collateral_subtensor_endpoint} is unhealthy ({problem}); "
                           f"collateral operations moved to the public endpoints")
                    logger.error(msg)
                    if self._slack_notifier:
                        self._slack_notifier.send_message(f"⚠️ {msg}", level="error", bypass_cooldown=True)
                elif not on_node and passes >= self.COLLATERAL_ENDPOINT_PASSES_TO_RETURN:
                    if self._node_collateral_manager is None:
                        self._node_collateral_manager = CollateralManager(
                            self._collateral_network,
                            evm_endpoint=self._collateral_evm_endpoint,
                            subtensor_endpoint=self._collateral_subtensor_endpoint,
                        )
                    self.collateral_manager = self._node_collateral_manager
                    passes = 0
                    msg = f"Collateral node {self._collateral_subtensor_endpoint} is healthy; collateral operations moved back to it"
                    logger.info(msg)
                    if self._slack_notifier:
                        self._slack_notifier.send_message(f"✅ {msg}", level="info", bypass_cooldown=True)
            except Exception as e:
                logger.error(f"Collateral endpoint monitor error: {e}")

    def to_theta(self, rao_amount: int) -> float:
        """
        Convert rao_theta amount to theta tokens.

        Args:
            rao_amount (int): Amount in RAO units

        Returns:
            float: Amount in theta tokens
        """
        theta_amount = rao_amount / 10 ** 9  # Convert rao_theta to theta
        return theta_amount

    def process_deposit_request(self, extrinsic_hex: str) -> Dict[str, Any]:
        """
        Process a collateral deposit request using raw data.

        Args:
            extrinsic_hex (str): Hex-encoded extrinsic data

        Returns:
            Dict[str, Any]: Result of deposit operation
        """
        op_id = self._new_op_id()
        miner_hotkey = None
        started = False
        try:
            logger.info("Received deposit request")
            # The decode reads the chain metadata over the SDK's websocket, so it runs under the signing lock too
            with self._chain_write("deposit"):
                try:
                    encoded_extrinsic = bytes.fromhex(extrinsic_hex)
                    extrinsic = self.collateral_manager.decode_extrinsic(encoded_extrinsic)
                    logger.info("Extrinsic decoded successfully")
                except Exception as e:
                    error_msg = f"Invalid extrinsic data: {str(e)}"
                    logger.error(error_msg)
                    return {
                        "successfully_processed": False,
                        "error_message": error_msg
                    }

                miner_hotkey = next(
                    arg["value"] for arg in extrinsic.value["call"]["call_args"] if arg["name"] == "hotkey")
                deposit_amount = next(
                    arg["value"] for arg in extrinsic.value["call"]["call_args"] if arg["name"] == "alpha_amount")
                deposit_amount_theta = self.to_theta(deposit_amount)
                ValidatorContractManager._chain_write_active["hotkey"] = miner_hotkey

                logger.info(f"Processing deposit for: {deposit_amount_theta} Theta to miner: {miner_hotkey} (op {op_id})")
                # The extrinsic hash and the coldkey identify the stake transfer on chain, should it need tracing
                self._journal(op_id, "deposit", "started", miner_hotkey, amount_theta=deposit_amount_theta,
                              extrinsic_hash=self._extrinsic_hash(extrinsic),
                              coldkey=extrinsic.value.get("address"))
                started = True
                owner_address = ValiUtils.get_secret("collateral_owner_address")
                owner_private_key = ValiUtils.get_secret("collateral_owner_private_key")
                vault_password = ValiUtils.get_secret("gcp_vali_pw_name")
                try:
                    deposited_balance = self.collateral_manager.deposit(
                        extrinsic=extrinsic,
                        source_hotkey=miner_hotkey,
                        vault_stake=self.wallet.hotkey.ss58_address,
                        vault_wallet=self.wallet,
                        owner_address=owner_address,
                        owner_private_key=owner_private_key,
                        wallet_password=vault_password
                    )
                finally:
                    del owner_address
                    del owner_private_key
                    del vault_password

        except Exception as e:
            error_msg = f"Deposit execution failed: {str(e)}"
            logger.error(error_msg)
            if started:
                self._record_failure(op_id, "deposit", miner_hotkey, e)
            if miner_hotkey is not None and not isinstance(e, CollateralBusyError):
                try:
                    self._set_miner_account_size(miner_hotkey, TimeUtil.now_in_millis())
                except Exception as refresh_error:
                    logger.error(f"Failed to refresh account size for {miner_hotkey} after deposit failure: {refresh_error}")
            return {
                "successfully_processed": False,
                "error_message": error_msg
            }

        # The deposit is on chain from here on: nothing below may turn it into a reported failure, or the
        # miner retries a deposit that already landed.
        deposited_theta = self.to_theta(deposited_balance.rao)
        ValidatorContractManager._last_chain_success_ms = TimeUtil.now_in_millis()
        self._journal(op_id, "deposit", "succeeded", miner_hotkey, amount_theta=deposited_theta)
        logger.info(f"Deposit successful: {deposited_theta} Theta deposited to miner: {miner_hotkey}")
        self._after_collateral_change(miner_hotkey, deposited_theta, "deposit")
        return {
            "successfully_processed": True,
            "error_message": ""
        }

    @staticmethod
    def _extrinsic_hash(extrinsic) -> Optional[str]:
        try:
            return "0x" + extrinsic.extrinsic_hash.hex()
        except Exception:
            return None

    def _after_collateral_change(self, hotkey: str, theta_delta: float, operation: str) -> None:
        """Bring the validator's own records in line with a collateral change that is already on chain. A failure
        here is logged and left to the next refresh; it never changes the outcome reported for the transaction."""
        try:
            if not self._set_miner_account_size(hotkey, TimeUtil.now_in_millis()):
                logger.error(f"{operation} for {hotkey} is on chain but its account size was not refreshed; "
                             f"refresh it with the account size refresh endpoint")
        except Exception as e:
            logger.error(f"{operation} for {hotkey} is on chain but refreshing its account size failed: {e}")
        try:
            self._entity_collateral_client.offset_collateral_cache(hotkey, theta_delta)
        except Exception as e:
            logger.error(f"{operation} for {hotkey} is on chain but the entity collateral cache was not updated "
                         f"(it corrects itself on its next refresh): {e}")

    def force_deposit(self, amount: float, miner_hotkey: str):
        """
        Update contract deposit without a stake transfer.
        Used to reinstate miners wrongfully slashed.

        Args:
            amount (float): Amount in theta tokens
            miner_hotkey (str): Miner's SS58 hotkey address
        """
        op_id = self._new_op_id()
        started = False
        try:
            logger.info(f"Processing force deposit to {miner_hotkey} for {amount} Theta (op {op_id})")
            with self._chain_write("force_deposit", miner_hotkey):
                self._journal(op_id, "force_deposit", "started", miner_hotkey, amount_theta=amount)
                started = True
                owner_address = ValiUtils.get_secret("collateral_owner_address")
                owner_private_key = ValiUtils.get_secret("collateral_owner_private_key")
                try:
                    self.collateral_manager.force_deposit(
                        address=miner_hotkey,
                        amount=int(amount * 10 ** 9),  # convert theta to rao_theta
                        owner_address=owner_address,
                        owner_private_key=owner_private_key
                    )
                finally:
                    del owner_address
                    del owner_private_key
            ValidatorContractManager._last_chain_success_ms = TimeUtil.now_in_millis()
            self._journal(op_id, "force_deposit", "succeeded", miner_hotkey, amount_theta=amount)
            logger.info(f"Force deposit successful: {amount} Theta deposited for {miner_hotkey}")
        except Exception as e:
            logger.error(f"Force deposit execution failed: {str(e)}")
            if started:
                self._record_failure(op_id, "force_deposit", miner_hotkey, e)
            raise

    def refresh_miner_account_size(self, hotkey: str) -> bool:
        """
        Refresh a miner's cached account size from their current on-chain collateral balance.
        Read-only -- makes no on-chain transaction.

        Args:
            hotkey (str): Miner's SS58 hotkey

        Returns:
            bool: True if successful, False otherwise
        """
        return self._set_miner_account_size(hotkey, TimeUtil.now_in_millis())

    def open_standard_miner_account(self, hotkey: str, leverage_tier: int, drawdown_tier: Optional[str] = None,
                                    confirmed_collateral_pct: Optional[float] = None,
                                    account_size: Optional[int] = None,
                                    coldkey: Optional[str] = None, burn_consent: bool = False,
                                    netuid: Optional[int] = None,
                                    referral_hotkey: Optional[str] = None,
                                    burn_tx_hashes: Optional[list] = None, burn_extrinsics: Optional[list] = None,
                                    burn_blocks: Optional[dict] = None) -> tuple[bool, str, Optional[dict]]:
        """Mothership only: open a hotkey's account, locking collateral at today's price, and broadcast it. Before the
        tiers' start the size follows the collateral. From it a request opens on Boost II only, names its drawdown tier,
        one of the fixed account sizes and the collateral percentage the miner confirmed from the quote, and is refused
        if the percentage is now higher or the slot cap is reached; openings are counted and priced one at a time. The
        coldkey is the one that signed the request, checked to own the hotkey: an opening while the launch promotion
        runs takes the discount unless that coldkey had it (see _promo_terms); without one there is no discount.
        From the burn start on, the opening burns the collateral it is sized on, one of two ways. The miner deposits it
        and the opening burns it out of the contract, only with the miner's signed consent (burn_consent) for this
        subnet (netuid). Or the miner burns it itself first on this hotkey (miner_burn), with its coldkey (substrate
        extrinsics: burn_extrinsics, signed with netuid, and burn_blocks, the blocks they landed in) or from an EVM
        wallet (burn_tx_hashes, signed with netuid): the account opens on what they burned, read from the chain, with
        nothing deposited, signed or sent here and no collateral lock taken; a burn that does not open an
        account now (the slot cap, a price move that leaves it short) stays the hotkey's for a later request, with a
        top-up burn if needed. referral_hotkey: the permissionless entity miner the miner signed as its referral,
        recorded on the account for good (an account already open keeps its own). Returns (opened, message for the
        miner, record dict); an opened account comes back, a missing step redone."""
        if not self.running_unit_tests and not self.is_mothership:
            return False, "Account openings are only processed by the mothership validator", None
        # A request sent again while the first still waits for its burn is answered at once instead of queueing behind
        # it, so neither outlasts the caller's RPC timeout (ValiConfig.STANDARD_MINER_OPENING_RPC_TIMEOUT_S)
        # An opening bound to the miner's own burns says whether a refusal may pass if the same request is sent again
        # ({"retry": ...} in place of the account), which is all the REST server lets it be sent again for
        bound_to_burns = bool(burn_tx_hashes or burn_extrinsics)
        lock = self._account_lock(hotkey)
        if not lock.acquire(timeout=self.OPENING_LOCK_WAIT_S):
            busy = {"retry": True, "code": OpeningRefusalCode.BUSY.value} if bound_to_burns else None
            return False, ("An opening or withdrawal for this hotkey is already being processed; send the request again "
                           "in a minute (nothing more is taken)"), busy
        burned_theta, burns = None, None  # the theta the miner burned itself and its burns, once read
        try:
            try:
                record = self._settle_burn_intent(hotkey)
                if record is not None:
                    # The burn landed: the account opens on the record it paid for, if the hotkey still may open one
                    record, already_opened = self._landed_burn_opening(hotkey, record)
                else:
                    # The miner's own burns are read before the opening turn, so a slow chain read holds up no other
                    # opening; an account already open is finished whatever the request carries
                    if (burn_tx_hashes or burn_extrinsics) and self._opening_checks(hotkey) is None:
                        burned_theta, burns = self._read_opening_burns(hotkey, burn_tx_hashes, burn_extrinsics,
                                                                       burn_blocks, netuid)
                    # One opening at a time from the open-account count until its slot is held: by the record, or by
                    # its burn's intent on disk, which the count and the promotion read while the burn is pending
                    if not self._opening_lock.acquire(timeout=self.OPENING_LOCK_WAIT_S):
                        raise RetryLater("Other account openings are being processed; send the request again in a "
                                         "minute (nothing more is taken)", code=OpeningRefusalCode.BUSY)
                    try:
                        burned = {} if burned_theta is None else {"collateral_theta": burned_theta}
                        record, already_opened = self._standard_miner_opening(
                            hotkey, leverage_tier, drawdown_tier, confirmed_collateral_pct, account_size, coldkey,
                            referral_hotkey, **burned)
                        if not already_opened:
                            if burned_theta is not None:
                                # Burned by the miner: its cost is the theta the account needed, nothing is sent
                                record = replace(record, burned_theta=record.locked_theta, **burns)
                            else:
                                record = self._burn_opening_collateral(hotkey, record, burn_consent, netuid)
                            if burned_theta is not None or not record.burns_collateral:
                                self._trade_all_markets(hotkey)
                                record = self._miner_account_client.open_standard_account(hotkey, record)
                            # Quotes count again from here, so none prices a slot or a discount this opening just took
                            self._opening_generation += 1
                    finally:
                        self._opening_lock.release()
                    if not already_opened and record.burns_collateral and burned_theta is None:
                        result = self._await_opening_burn(hotkey, self.BURN_WAIT_S, just_sent=True)
                        if result == opening_burn.NEVER:
                            raise OpeningRejected("The burn of the collateral did not go through; nothing was taken. "
                                                  "Send the request again")
                        if result != opening_burn.LANDED:
                            logger.warning(f"The opening burn {self._burn_intents[hotkey]['burn']['tx_hash']} for "
                                           f"{hotkey} is not settled yet")
                            raise OpeningRejected("The burn of the collateral is not confirmed yet. Send the request "
                                                  "again in a few minutes: nothing more is taken, and the account opens "
                                                  "once the burn is confirmed")
                        record, already_opened = self._landed_burn_opening(hotkey, record)
            except OpeningRejected as e:
                logger.info(f"Account opening for {hotkey} rejected: {e}")
                message = str(e)
                answer = {"retry": e.retry, "code": OpeningRefusalCode(e.code).value}
                if getattr(e, "retry_after_s", None) is not None:
                    answer["retry_after_s"] = math.ceil(e.retry_after_s)
                if burned_theta is not None:
                    needed_usd, collateral_usd = getattr(e, "needed_usd", None), getattr(e, "collateral_usd", None)
                    if needed_usd is not None and collateral_usd:
                        # The theta the burns fall short by at today's price. A small shortfall is a price move since
                        # the burn, which the same request may get past if the price comes back; a larger one needs a
                        # top-up burn and a new opening naming it
                        shortfall = burned_theta * (needed_usd / collateral_usd - 1)
                        answer.update(shortfall_theta=shortfall,
                                      retry=shortfall <= burned_theta * self.BURN_SHORTFALL_RETRY)
                        message += f". Your burns fall {shortfall:.4f} theta short at today's price"
                    if answer["retry"]:
                        message += (f". Your burn of {burned_theta:.4f} theta stays this hotkey's: send the same "
                                    f"request again later"
                                    + (", or sign a new opening naming the same burns and a top-up burn"
                                       if "shortfall_theta" in answer else ""))
                    else:
                        message += (f". Your burn of {burned_theta:.4f} theta stays this hotkey's for its opening: "
                                    f"sign a new opening naming the same burns"
                                    + (" and a top-up burn" if "shortfall_theta" in answer else ""))
                if bound_to_burns:
                    # Kept until the account opens, for GET /account/status and for the settler, which alerts if the
                    # hotkey is eliminated first. burned_theta is the theta last counted: a refusal before the burns
                    # were read (busy, a node error) keeps the count of an earlier one
                    now_ms = TimeUtil.now_in_millis()
                    try:
                        with self._burn_refusals_lock:
                            entry = dict(self._burn_refusals.get(hotkey) or {})
                            entry.update(refused_ms=now_ms, code=answer["code"], retry=answer["retry"],
                                         message=message, coldkey=coldkey,
                                         shortfall_theta=answer.get("shortfall_theta"),
                                         burn_tx_hashes=list(burn_tx_hashes or []) or None,
                                         burn_extrinsics=list(burn_extrinsics or []) or None)
                            if burned_theta is not None:
                                entry.update(burned_theta=burned_theta,
                                             burn_tx_hashes=list(burns["burn_tx_hashes"] or []) or None,
                                             burn_extrinsics=list(burns["burn_extrinsics"] or []) or None)
                            entry.setdefault("burned_theta", None)
                            # A final refusal of burns that counted: the miner paid and the account is not open. Alerted
                            # at most every BURN_ALERT_REPEAT_MS for the hotkey
                            alert = (burned_theta is not None and not answer["retry"]
                                     and now_ms - (entry.get("alerted_ms") or 0) >= self.BURN_ALERT_REPEAT_MS)
                            if alert:
                                entry["alerted_ms"] = now_ms
                            self._burn_refusals[hotkey] = entry
                            self._save_burn_refusals()
                    except Exception as save_error:
                        alert = False
                        logger.error(f"Could not record the refused opening of {hotkey}: {save_error}")
                    if alert:
                        self._alert(f"The opening of {hotkey} was refused after its burns counted {burned_theta:.4f} "
                                    f"theta ({entry['burn_tx_hashes'] or []} {entry['burn_extrinsics'] or []}), and "
                                    f"the same request cannot pass ({answer['code']}): {e}. The burn opens an account "
                                    f"only on a new signed opening, and is lost if the hotkey is deregistered first")
                return False, message, (answer if bound_to_burns else None)
            opened, message, account = self._complete_opening(hotkey, record, already_opened)
            if opened and bound_to_burns and not record.burned_by_miner:
                # The account is open on collateral deposited for it, so the burns this request names paid for nothing
                message += ("; it is open on the collateral deposited for it, so the burns this request names were not "
                            "used")
                self._alert(f"The opening of {hotkey} named the miner's own burns ({burn_tx_hashes or []} "
                            f"{burn_extrinsics or []}) but the account is open on its deposited collateral: those "
                            f"burns were not used. Refund them by hand if they landed")
            if opened and not already_opened and burned_theta is not None:
                above = burned_theta - record.locked_theta
                if above > self.BURN_TOLERANCE_THETA:
                    message += f"; the {above:.4f} theta burned above what the account needed is not part of its cost"
            return opened, message, account
        finally:
            lock.release()

    def _burns_at_opening(self, now_ms: int) -> bool:
        """Whether an opening now burns its collateral (from the burn start on)."""
        start_ms = (self._test_burn_start[0] if self._test_burn_start is not None
                    else ValiConfig.standard_miner_burn_start_ms(self.is_testnet))
        return start_ms is not None and now_ms >= start_ms

    def _read_opening_burns(self, hotkey: str, burn_tx_hashes, burn_extrinsics, burn_blocks,
                            netuid) -> tuple[float, dict]:
        """The theta the miner's own burns burned on this hotkey and subnet (miner_burn), with the burns as the record
        keeps them (burn_tx_hashes, burn_extrinsics as "<block>:<extrinsic>"), or OpeningRejected. Taken only under the
        burn rules, and the request must sign this subnet; each extrinsic needs the block it landed in (burn_blocks)."""
        if not self._burns_at_opening(TimeUtil.now_in_millis()):
            raise RetryLater("An account opens on a burn only from the burn start on; deposit collateral instead "
                             "(nothing more is taken)", code=OpeningRefusalCode.BURNS_NOT_STARTED)
        if self._burn_intents_unreadable:
            # A burn the mothership sent may be pending unseen: the hotkey could open twice, or past the slot cap
            raise RetryLater("Openings on a burn are paused while this validator's record of pending burns is being "
                             "repaired; send the request again later (your burn stays this hotkey's)",
                             code=OpeningRefusalCode.PAUSED)
        # Fails closed: without a configured netuid, the network's own (a burn on another subnet's cheap alpha never
        # counts)
        own_netuid = getattr(self.config, "netuid", None)
        if not isinstance(own_netuid, int) or isinstance(own_netuid, bool):
            own_netuid = 116 if self.is_testnet else 8
        if isinstance(netuid, bool) or not isinstance(netuid, int) or netuid != own_netuid:
            raise OpeningRejected(f"An opening on a burn must sign the subnet it is for (netuid {own_netuid})",
                                  code=OpeningRefusalCode.INVALID_REQUEST)

        def hashes(values) -> list:
            found = []
            for value in values or ():
                normalized = miner_burn.normalize_tx_hash(value)
                if normalized is None:
                    raise OpeningRejected(f"{value!r} is not a transaction or extrinsic hash",
                                          code=OpeningRefusalCode.INVALID_REQUEST)
                if normalized not in found:
                    found.append(normalized)
            return found

        tx_hashes, extrinsic_hashes = hashes(burn_tx_hashes), hashes(burn_extrinsics)
        if len(tx_hashes) + len(extrinsic_hashes) > ValiConfig.STANDARD_MINER_MAX_BURN_TXS:
            raise OpeningRejected(f"An opening takes at most {ValiConfig.STANDARD_MINER_MAX_BURN_TXS} burns",
                                  code=OpeningRefusalCode.TOO_MANY_BURNS)
        blocks = {}
        for key, value in (burn_blocks or {}).items() if isinstance(burn_blocks, dict) else ():
            if miner_burn.normalize_tx_hash(key) is not None and miner_burn.normalize_tx_hash(value) is not None:
                blocks[miner_burn.normalize_tx_hash(key)] = miner_burn.normalize_tx_hash(value)
        missing = [extrinsic for extrinsic in extrinsic_hashes if extrinsic not in blocks]
        if missing:  # burn_blocks is not signed: the same request may be sent again with it
            raise RetryLater(f"Send the block each burn extrinsic landed in (burn_blocks); none for "
                             f"{', '.join(missing)}", code=OpeningRefusalCode.BURN_BLOCKS_MISSING)
        extrinsics = [(extrinsic, blocks[extrinsic]) for extrinsic in extrinsic_hashes]
        # A hotkey's burns are read at most every BURN_READ_MIN_INTERVAL_S, so resending a request cannot keep the
        # reads busy
        now = time.monotonic()
        # The validator's own node is read first while the collateral monitor finds it healthy; the archive node after
        # it, for what it cannot serve (state older than it keeps), or alone
        use_node = (self._collateral_subtensor_endpoint is not None and self._node_collateral_manager is not None
                    and self.collateral_manager is self._node_collateral_manager)
        with self._burn_read_times_lock:
            paused_s = max(0.0, self._burn_reads_paused_until - now)  # the archive node's back-off only
            if paused_s and not use_node:
                raise RetryLater(f"The chain node is limiting our reads; send the request again in {paused_s:.0f} "
                                 f"seconds (nothing more is burned)", code=OpeningRefusalCode.CHAIN_RATE_LIMITED,
                                 retry_after_s=paused_s)
            last = self._burn_read_times.get(hotkey)
            if last is not None and now - last < self.BURN_READ_MIN_INTERVAL_S:
                raise RetryLater(f"This hotkey's burns were read moments ago; send the request again in "
                                 f"{self.BURN_READ_MIN_INTERVAL_S - (now - last):.0f} seconds",
                                 code=OpeningRefusalCode.BUSY)
            self._burn_read_times = {key: at for key, at in self._burn_read_times.items()
                                     if now - at < self.BURN_READ_MIN_INTERVAL_S}
            self._burn_read_times[hotkey] = now
        # One read at a time, given up after OPENING_LOCK_WAIT_S so a slow node never piles up requests
        if not self._burn_read_lock.acquire(timeout=self.OPENING_LOCK_WAIT_S):
            raise RetryLater("Other burns are being read; send the request again in a minute (nothing more is burned)",
                             code=OpeningRefusalCode.BUSY)
        endpoint = ValiConfig.STANDARD_MINER_BURN_READ_ENDPOINTS[bool(self.is_testnet)][0]
        min_block = ValiConfig.standard_miner_cutoff_block(self.is_testnet)
        burned_rao = None
        try:
            if use_node:
                try:
                    burned_rao = miner_burn.read_burns(hotkey, netuid,
                                                       self._burn_web3(node=True) if tx_hashes else None,
                                                       self._burn_reader(node=True), tx_hashes=tx_hashes,
                                                       extrinsics=extrinsics, min_block=min_block,
                                                       deadline_s=self.NODE_BURN_READ_DEADLINE_S,
                                                       verified=self._verified_burns)
                except miner_burn.BurnRejected as e:
                    # What the chain holds (a burn that does not count, or one not final yet) any node says alike; a
                    # burn it could not find or read may be older than the state it keeps: read on the archive node
                    if not e.retry or e.not_final:
                        raise (RetryLater if e.retry else OpeningRejected)(
                            str(e), code=OpeningRefusalCode.BURN_NOT_READY if e.retry
                            else OpeningRefusalCode.BURN_NOT_COUNTED) from e
                    if e.__cause__ is not None and not isinstance(e.__cause__, TimeoutError):
                        self._drop_burn_reader(node=True)
                    logger.info(f"The burns of {hotkey} are read on {endpoint}: the collateral node could not ({e})")
                except Exception as e:  # the connection itself failed
                    self._drop_burn_reader(node=True)
                    logger.warning(f"The burns of {hotkey} are read on {endpoint}: the collateral node failed ({e})")
            if burned_rao is None:
                if paused_s:
                    raise RetryLater(f"The chain node is limiting our reads; send the request again in "
                                     f"{paused_s:.0f} seconds (nothing more is burned)",
                                     code=OpeningRefusalCode.CHAIN_RATE_LIMITED, retry_after_s=paused_s)
                try:
                    burned_rao = miner_burn.read_burns(hotkey, netuid, self._burn_web3() if tx_hashes else None,
                                                       self._burn_reader(), tx_hashes=tx_hashes,
                                                       extrinsics=extrinsics, min_block=min_block,
                                                       verified=self._verified_burns)
                    self._note_chain_read("miners' burns", True)
                    with self._burn_read_times_lock:
                        self._burn_rate_limit_backoff_s = 0.0
                except miner_burn.BurnRejected as e:
                    if e.__cause__ is None:  # what the chain holds: the burn does not count, or not yet
                        raise (RetryLater if e.retry else OpeningRejected)(
                            str(e), code=OpeningRefusalCode.BURN_NOT_READY if e.retry
                            else OpeningRefusalCode.BURN_NOT_COUNTED) from e
                    # A node error
                    if not isinstance(e.__cause__, TimeoutError):  # past the deadline the connection itself is fine
                        self._drop_burn_reader()
                    self._note_chain_read("miners' burns", False, e.__cause__, endpoint)
                    if miner_burn.is_rate_limited(e.__cause__):
                        raise self._pause_burn_reads(endpoint, e.__cause__) from e
                    raise RetryLater(str(e), code=OpeningRefusalCode.CHAIN_READ_FAILED) from e
                except Exception as e:  # the connection itself failed
                    self._drop_burn_reader()
                    self._note_chain_read("miners' burns", False, e, endpoint)
                    logger.warning(f"The burns of {hotkey} could not be read: {e}")
                    if miner_burn.is_rate_limited(e):
                        raise self._pause_burn_reads(endpoint, e) from e
                    raise RetryLater("The burns could not be read from the chain; send the request again shortly "
                                     "(nothing more is burned)", code=OpeningRefusalCode.CHAIN_READ_FAILED) from e
        finally:
            self._burn_read_lock.release()
        return burned_rao / 10 ** 9, {"burn_tx_hashes": tuple(tx_hashes) or None,
                                      "burn_extrinsics": tuple(f"{block}:{extrinsic}"
                                                               for extrinsic, block in extrinsics) or None}

    # A hotkey's burns are read at most this often (a refused opening bound to burns may be sent again)
    BURN_READ_MIN_INTERVAL_S = 5.0
    # The read on the validator's own node gives up after this, leaving the rest of the opening's time to the archive
    NODE_BURN_READ_DEADLINE_S = 10.0

    # A kind of chain read failing this long without a success, at least CHAIN_READ_ALERT_MIN_FAILURES times, is
    # alerted, at most every CHAIN_READ_ALERT_EVERY_MS; failures further apart than CHAIN_READ_STREAK_GAP_MS start a
    # new count
    CHAIN_READ_ALERT_AFTER_MS = 5 * 60 * 1000
    CHAIN_READ_ALERT_MIN_FAILURES = 3
    CHAIN_READ_STREAK_GAP_MS = 30 * 60 * 1000
    CHAIN_READ_ALERT_EVERY_MS = 60 * 60 * 1000

    def _note_chain_read(self, kind: str, ok: bool, error: Optional[BaseException] = None,
                         endpoint: Optional[str] = None) -> None:
        """Track one kind of chain read (collateral balances, miners' burns): a success clears it; failures with no
        success for CHAIN_READ_ALERT_AFTER_MS (CHAIN_READ_ALERT_MIN_FAILURES of them at least) alert Slack, so a node
        down for hours does not go unnoticed, while two stray failures are not an outage."""
        with self._chain_read_lock:
            if ok:
                if self._chain_read_failures.pop(kind, None) is not None:
                    logger.info(f"Chain reads of {kind} work again")
                return
            now_ms = TimeUtil.now_in_millis()
            state = self._chain_read_failures.get(kind)
            if state is None or now_ms - state[2] > self.CHAIN_READ_STREAK_GAP_MS:
                state = self._chain_read_failures[kind] = [now_ms, None, now_ms, 0]
            state[2], state[3] = now_ms, state[3] + 1
            if (now_ms - state[0] < self.CHAIN_READ_ALERT_AFTER_MS or state[3] < self.CHAIN_READ_ALERT_MIN_FAILURES
                    or (state[1] is not None and now_ms - state[1] < self.CHAIN_READ_ALERT_EVERY_MS)):
                return
            state[1] = now_ms
            minutes = (now_ms - state[0]) // 60_000
        self._alert(f"Chain reads of {kind} have failed for {minutes} minutes on {endpoint} ({error}); the requests "
                    f"that need them are refused (with a request to retry) until it recovers")

    def _pause_burn_reads(self, endpoint: str, error: BaseException) -> RetryLater:
        """After the archive node refused a read for the rate of requests: pause every read on it, backing off, and the refusal
        to answer the opening with."""
        with self._burn_read_times_lock:
            self._burn_rate_limit_backoff_s = min(self.BURN_RATE_LIMIT_BACKOFF_MAX_S,
                                                  max(self.BURN_RATE_LIMIT_BACKOFF_S,
                                                      self._burn_rate_limit_backoff_s * 2))
            wait_s = self._burn_rate_limit_backoff_s
            self._burn_reads_paused_until = max(self._burn_reads_paused_until, time.monotonic() + wait_s)
        logger.warning(f"Burn reads are rate limited by {endpoint} ({error}); pausing them for {wait_s:.0f} seconds")
        return RetryLater(f"The chain node is limiting our reads; send the request again in {wait_s:.0f} seconds "
                          f"(nothing more is burned)", code=OpeningRefusalCode.CHAIN_RATE_LIMITED,
                          retry_after_s=wait_s)

    def _burn_web3(self, node: bool = False):
        """The EVM endpoint burns are read on (STANDARD_MINER_BURN_READ_ENDPOINTS), or with node the validator's own
        (--collateral.chain_endpoint). Caller holds _burn_read_lock."""
        if node:
            if self._node_burn_evm is None:
                self._node_burn_evm = miner_burn.connect_web3(self._collateral_evm_endpoint)
            return self._node_burn_evm
        if self._burn_evm is None:
            self._burn_evm = miner_burn.connect_web3(
                ValiConfig.STANDARD_MINER_BURN_READ_ENDPOINTS[bool(self.is_testnet)][1])
        return self._burn_evm

    def _drop_burn_reader(self, node: bool = False) -> None:
        """Close the burn-reading websocket (with node, the one to the validator's own node) after a node error, so the
        next read connects afresh. Caller holds _burn_read_lock."""
        if node:
            substrate, self._node_burn_substrate = self._node_burn_substrate, None
        else:
            substrate, self._burn_substrate = self._burn_substrate, None
        try:
            if substrate is not None and hasattr(substrate, "close"):
                substrate.close()
        except Exception as e:
            logger.debug(f"Closing the burn reader failed: {e}")

    def _burn_reader(self, node: bool = False):
        """The substrate connection burns are read on (STANDARD_MINER_BURN_READ_ENDPOINTS, nodes that keep old state),
        or with node the validator's own (--collateral.chain_endpoint), a websocket of its own, never the collateral
        signing connection. Caller holds _burn_read_lock."""
        if node:
            if self._node_burn_substrate is None:
                self._node_burn_substrate = miner_burn.connect_substrate(self._collateral_subtensor_endpoint)
            return self._node_burn_substrate
        if self._burn_substrate is None:
            self._burn_substrate = miner_burn.connect_substrate(
                ValiConfig.STANDARD_MINER_BURN_READ_ENDPOINTS[bool(self.is_testnet)][0])
        return self._burn_substrate

    def _complete_opening(self, hotkey: str, record: StandardMinerAccount,
                          already_opened: bool) -> tuple[bool, str, Optional[dict]]:
        """Under the hotkey's account lock: write the record (or redo what is missing of an opened account), drop its
        settled burn, broadcast it and put its challenge state in place."""
        repeat = already_opened and self._challenge_period_client.has_miner(hotkey)
        self._trade_all_markets(hotkey)
        record = self._miner_account_client.open_standard_account(hotkey, record)
        self._drop_burn_intent(hotkey)
        with self._burn_refusals_lock:
            if self._burn_refusals.pop(hotkey, None) is not None:
                try:
                    self._save_burn_refusals()
                except Exception as e:
                    logger.error(f"Could not drop the refused opening of {hotkey} now that it opened: {e}")
        if not repeat:
            # Sent as soon as the record exists: a failure in the state step costs the miner a retry, not the
            # peers their copy of the record
            self._broadcast_standard_miner_opening(hotkey, record)
        self._add_opening_state(hotkey, record)
        if repeat:
            return True, "This hotkey already opened its account", record.to_dict()
        if record.burned_by_miner:
            message = (f"Opened a ${record.account_size:,.2f} account at tier {record.opening_leverage_tier}, drawdown "
                       f"tier {record.drawdown_tier}, on the {record.burned_theta:.4f} theta you burned at "
                       f"${record.opening_price_usd:,.4f} per theta (${record.cost_usd:,.2f}, refunded if the account "
                       f"closes with net PnL since funded above it)")
        elif record.burns_collateral:
            message = (f"Opened a ${record.account_size:,.2f} account at tier {record.opening_leverage_tier}, drawdown "
                       f"tier {record.drawdown_tier}, burning "
                       f"{record.burned_theta:.4f} theta at ${record.opening_price_usd:,.4f} per theta "
                       f"(${record.cost_usd:,.2f}, refunded if the account closes with net PnL since funded above it); "
                       f"any collateral left in the contract withdraws freely")
        else:
            discount = f", with the {record.promo_discount:.0%} launch discount" if record.promo_discount else ""
            message = (f"Opened a ${record.account_size:,.2f} account at tier {record.opening_leverage_tier}, drawdown "
                       f"tier {record.drawdown_tier}, locking {record.locked_theta:.4f} theta at "
                       f"${record.opening_price_usd:,.4f} per theta{discount}")
        logger.info(f"{hotkey}: {message}")
        return True, message, record.to_dict()

    BURN_TOLERANCE_THETA = 1e-6
    # After a read refused for the rate of requests, burns are not read for this long, doubling on each further refusal
    # up to the max, until a read succeeds
    BURN_RATE_LIMIT_BACKOFF_S = 15.0
    BURN_RATE_LIMIT_BACKOFF_MAX_S = 300.0
    # A miner's burns short of the account by at most this share of them (a price move since the burn) are refused with
    # retry: the same request may pass if the price comes back
    BURN_SHORTFALL_RETRY = 0.05
    # How long an opening waits for its burn to settle before answering the miner to send the request again; with the
    # lock waits, signing and the last poll it stays well inside ValiConfig.STANDARD_MINER_OPENING_RPC_TIMEOUT_S
    BURN_WAIT_S = 90.0
    BURN_POLL_S = 6.0
    # How long an opening waits for the hotkey's account lock (a withdrawal, or an earlier request still waiting for its
    # burn) before answering the miner to try again
    OPENING_LOCK_WAIT_S = 15.0
    # How long the opening burn (signing to first send) and the vault's share of it wait for the collateral signing lock
    # (_chain_write), shorter than CHAIN_WRITE_LOCK_TIMEOUT_S so the opening stays inside its RPC timeout
    OPENING_CHAIN_WRITE_WAIT_S = 30.0

    def _burn_intents_file(self) -> str:
        return ValiBkpUtils.get_vali_dir(running_unit_tests=self.running_unit_tests) + "standard_miner_burn_intents.json"

    def _burn_intents_marker(self) -> str:
        """Written beside the intents file the first time it is: the file missing while this exists was lost (deleted,
        or left behind in a move), and the burns it held could still land."""
        return self._burn_intents_file()[:-len(".json")] + ".marker"

    def _load_burn_intents(self) -> Dict[str, dict]:
        """The pending burns on disk. A file that exists but cannot be read pauses every opening under the burn rules
        (a burn it held could still land, and a fresh opening would burn again) until an operator repairs it."""
        path = self._burn_intents_file()
        if not os.path.exists(path):
            if os.path.exists(self._burn_intents_marker()):
                self._burn_intents_unreadable = True
                logger.critical(f"The pending account opening burns file {path} is missing although one was written: "
                                f"openings under the burn rules are refused until it is restored")
            return {}
        try:
            with open(path) as f:
                return dict(json.load(f))
        except Exception as e:
            self._burn_intents_unreadable = True
            logger.critical(f"Could not read the pending account opening burns in {path}: {e}. Openings under the burn "
                            f"rules are refused until the file is repaired")
            return {}

    def _save_burn_intents(self) -> None:
        """Called under _burn_intents_lock: the whole file written beside it, flushed to disk, then moved into place, so
        a crash leaves the old file or the new one, never part of one."""
        path = self._burn_intents_file()
        directory = os.path.dirname(path)
        os.makedirs(directory, exist_ok=True)
        temp = path + ".tmp"
        with open(temp, "w") as f:
            json.dump(self._burn_intents, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
        marker = self._burn_intents_marker()
        if not os.path.exists(marker):
            with open(marker, "w") as f:
                f.write("standard_miner_burn_intents.json has been written here: never delete it, and move it with the "
                        "account records\n")
                f.flush()
                os.fsync(f.fileno())
        try:
            descriptor = os.open(directory, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        except OSError:
            pass

    def _update_burn_intent(self, hotkey: str, **fields) -> None:
        with self._burn_intents_lock:
            self._burn_intents[hotkey].update(fields)
            self._save_burn_intents()

    def _drop_burn_intent(self, hotkey: str) -> None:
        with self._burn_intents_lock:
            if self._burn_intents.pop(hotkey, None) is not None:
                self._save_burn_intents()

    def has_pending_burn(self, hotkey: str) -> bool:
        """Whether an account opening's burn for this hotkey is not settled yet."""
        return hotkey in self._burn_intents

    def _burn_refusals_file(self) -> str:
        return (ValiBkpUtils.get_vali_dir(running_unit_tests=self.running_unit_tests)
                + "standard_miner_burn_refusals.json")

    def _load_burn_refusals(self) -> Dict[str, dict]:
        """The refused openings on the miner's own burns on disk. They only inform the status read and the alerts, so an
        unreadable file is logged and started afresh, pausing nothing."""
        path = self._burn_refusals_file()
        if not os.path.exists(path):
            return {}
        try:
            with open(path) as f:
                return dict(json.load(f))
        except Exception as e:
            logger.error(f"Could not read the refused account openings in {path}: {e}; starting with none")
            return {}

    def _save_burn_refusals(self) -> None:
        """Called under _burn_refusals_lock: written beside the file, flushed, then moved into place."""
        path = self._burn_refusals_file()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        temp = path + ".tmp"
        with open(temp, "w") as f:
            json.dump(self._burn_refusals, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)

    def _owner_secrets(self) -> tuple[str, str]:
        return ValiUtils.get_secret("collateral_owner_address"), ValiUtils.get_secret("collateral_owner_private_key")

    def _sign_opening_burn(self, hotkey: str, amount_rao: int) -> dict:
        owner_address, owner_private_key = self._owner_secrets()
        try:
            return opening_burn.sign_slash(self.collateral_manager, hotkey, amount_rao, owner_address, owner_private_key)
        finally:
            del owner_private_key

    def _send_opening_burn(self, burn: dict) -> None:
        opening_burn.send(self.collateral_manager, burn)

    def _opening_burn_outcome(self, burn: dict) -> str:
        return opening_burn.outcome(self.collateral_manager, burn, ValiUtils.get_secret("collateral_owner_address"))

    def _burn_slashed_alpha(self, hotkey: str, amount_rao: int) -> None:
        """Burns the vault's share of a landed opening burn, as slash_miner_collateral does for a slash: once (marked in
        the intent before it is sent); a failure leaves it in the slashed pool for an operator, as for any slash."""
        intent = self._burn_intents.get(hotkey)
        if intent is None or intent.get("alpha_burn_sent"):
            return
        burn_amount_rao = int(amount_rao * ValiConfig.SLASH_BURN_PROPORTION)
        burn_amount = burn_amount_rao / 10 ** 9
        op_id = self._new_op_id()
        vault_password = ValiUtils.get_secret("gcp_vali_pw_name")
        try:
            # Sent over the SDK's one substrate websocket with the vault coldkey, as every other collateral transaction
            with self._chain_write("burn", hotkey, timeout_s=self.OPENING_CHAIN_WRITE_WAIT_S):
                self._update_burn_intent(hotkey, alpha_burn_sent=True)
                self._journal(op_id, "burn", "started", hotkey, amount_theta=burn_amount,
                              opening_burn=intent["burn"]["tx_hash"])
                self.collateral_manager.burn(amount=burn_amount_rao, vault_stake=self.wallet.hotkey.ss58_address,
                                             vault_wallet=self.wallet, wallet_password=vault_password)
                ValidatorContractManager._last_chain_success_ms = TimeUtil.now_in_millis()
                self._journal(op_id, "burn", "succeeded", hotkey, amount_theta=burn_amount)
                logger.info(f"Burned {burn_amount_rao} rao of the opening burn for {hotkey}")
        except CollateralBusyError as e:
            logger.critical(f"The opening burn for {hotkey} landed but burning {burn_amount_rao} rao of it was not sent "
                            f"(collateral signing lock busy); it remains in the slashedCollateral pool: {e}")
        except Exception as e:
            self._record_failure(op_id, "burn", hotkey, e)
            logger.critical(f"The opening burn for {hotkey} landed but burning {burn_amount_rao} rao of it failed; it "
                            f"remains in the slashedCollateral pool: {e}")
        finally:
            del vault_password

    BURN_ALERT_REPEAT_MS = 60 * 60 * 1000

    def _alert_burn(self, hotkey: str, kind: str, message: str) -> None:
        """_alert, at most once every BURN_ALERT_REPEAT_MS for a hotkey's pending burn and kind (the settler reads every
        pending burn every 30 seconds)."""
        intent = self._burn_intents.get(hotkey)
        now_ms = TimeUtil.now_in_millis()
        last_ms = (intent or {}).get("alerted", {}).get(kind)
        if last_ms is not None and now_ms - last_ms < self.BURN_ALERT_REPEAT_MS:
            return
        self._alert(message)
        if intent is not None:
            try:
                self._update_burn_intent(hotkey, alerted={**intent.get("alerted", {}), kind: now_ms})
            except Exception as e:
                logger.error(f"Could not note the alert for {hotkey}'s opening burn: {e}")

    def _await_opening_burn(self, hotkey: str, wait_s: float, just_sent: bool = False) -> str:
        """Sends the intent's signed burn (again) and reads its outcome until it settles or wait_s passes: LANDED (the
        intent marked, the vault's share burned), NEVER (proven never to be mined: reverted, or its nonce taken by
        another transaction; the intent dropped) or PENDING. just_sent: the caller sent it a moment ago, so the first
        pass only reads."""
        burn = self._burn_intents[hotkey]["burn"]
        deadline = time.monotonic() + wait_s
        while True:
            if just_sent:
                just_sent = False
            else:
                self._send_opening_burn(burn)
            result = self._opening_burn_outcome(burn)
            op_id = self._burn_intents[hotkey].get("op_id") or self._new_op_id()
            if result == opening_burn.LANDED:
                self._update_burn_intent(hotkey, landed=True)
                ValidatorContractManager._last_chain_success_ms = TimeUtil.now_in_millis()
                self._journal(op_id, "opening_burn", "succeeded", hotkey, tx_hash=burn["tx_hash"])
                self._burn_slashed_alpha(hotkey, burn["amount_rao"])
                return opening_burn.LANDED
            if result in (opening_burn.REVERTED, opening_burn.REPLACED):
                logger.warning(f"The opening burn {burn['tx_hash']} for {hotkey} can never land ({result}); dropping it")
                self._journal(op_id, "opening_burn", "failed", hotkey, tx_hash=burn["tx_hash"], error=result)
                self._drop_burn_intent(hotkey)
                return opening_burn.NEVER
            if time.monotonic() >= deadline:
                return opening_burn.PENDING
            time.sleep(self.BURN_POLL_S)

    def _burn_opening_collateral(self, hotkey: str, record: StandardMinerAccount, burn_consent: bool,
                                 netuid: Optional[int] = None) -> StandardMinerAccount:
        """From STANDARD_MINER_BURN_START_MS on, an opening burns the collateral it is sized on (the locked theta) out of
        the contract before the account exists; the rest of the deposit stays and withdraws freely. The burn is one
        signed transaction, written to disk before it is sent: a retry or a restart sends it again and settles it from
        its receipt (opening_burn), so it never burns twice and never opens without it. Returns the record once the burn
        is sent (burned_theta set; the caller waits for it), or unchanged when the opening burns nothing."""
        start_ms = (self._test_burn_start[0] if self._test_burn_start is not None
                    else ValiConfig.standard_miner_burn_start_ms(self.is_testnet))
        if start_ms is None or record.opened_at_ms < start_ms:
            return record
        if not burn_consent:
            raise OpeningRejected("This opening burns the collateral the account is sized on: the request must sign "
                                  "burn_collateral: true (update vanta-cli)")
        own_netuid = getattr(self.config, "netuid", None)
        if own_netuid is not None and (netuid is None or isinstance(netuid, bool) or int(netuid) != int(own_netuid)):
            raise OpeningRejected(f"This opening burns collateral: the request must sign the subnet it is for (netuid "
                                  f"{own_netuid}) (update vanta-cli)")
        if self._burn_intents_unreadable:
            raise OpeningRejected("Openings that burn collateral are paused while this validator's record of pending "
                                  "burns is repaired; nothing was taken. Try again later")
        if record.locked_theta > self.max_theta + self.BURN_TOLERANCE_THETA:
            raise OpeningRejected(f"The account needs {record.locked_theta:.4f} theta burned, more than the "
                                  f"{self.max_theta:.0f} theta one burn takes: open a smaller account (a lower deposit "
                                  f"or tier)")
        balance = self.get_miner_collateral_balance(hotkey)
        if balance is None:
            raise OpeningRejected("The collateral balance could not be read; try again shortly")
        if balance < record.locked_theta - self.BURN_TOLERANCE_THETA:
            raise OpeningRejected(f"The collateral balance ({balance:.4f} theta) is below the {record.locked_theta:.4f} "
                                  f"theta this opening burns; nothing was taken. Deposit more or open a smaller account")
        record = replace(record, burned_theta=record.locked_theta)
        op_id = self._new_op_id()
        try:
            # Signed with the owner's next ("pending") nonce, so the lock is held from signing until the first send: a
            # slash or withdrawal signed in between would take the same nonce and one of the two would never be mined.
            # Later sends of the same signed transaction take no nonce and are made outside it
            with self._chain_write("opening_burn", hotkey, timeout_s=self.OPENING_CHAIN_WRITE_WAIT_S):
                try:
                    burn = self._sign_opening_burn(hotkey, opening_burn.theta_to_rao(record.locked_theta))
                except Exception as e:
                    logger.error(f"Could not sign the opening burn for {hotkey}: {e}")
                    raise OpeningRejected("The burn of the collateral could not be prepared; nothing was taken. Try "
                                          "again shortly")
                with self._burn_intents_lock:
                    self._burn_intents[hotkey] = {"record": record.to_dict(), "burn": burn, "op_id": op_id,
                                                  "created_ms": TimeUtil.now_in_millis(), "landed": False}
                    try:
                        self._save_burn_intents()
                    except Exception as e:
                        self._burn_intents.pop(hotkey, None)
                        logger.error(f"Could not write the opening burn for {hotkey}; not sending it: {e}")
                        raise OpeningRejected("The burn of the collateral could not be recorded; nothing was taken. "
                                              "Try again shortly")
                self._journal(op_id, "opening_burn", "started", hotkey, amount_theta=record.locked_theta,
                              tx_hash=burn["tx_hash"], nonce=burn["nonce"])
                logger.info(f"Sending the opening burn {burn['tx_hash']} of {record.locked_theta} theta for {hotkey}")
                self._send_opening_burn(burn)
        except CollateralBusyError as e:
            logger.warning(f"Opening burn for {hotkey} not signed: {e}")
            raise OpeningRejected("Another collateral transaction is in progress; nothing was taken. Try again shortly")
        return record

    BURN_SETTLE_INTERVAL_S = 30.0

    def start_burn_settler(self) -> None:
        """Mothership: settle every pending opening burn every BURN_SETTLE_INTERVAL_S (settle_pending_burns), so a burn is
        read while its block is still in a pruned node's state, whatever the miner does. Started by the contract server
        only: other processes that build this manager must not send or settle burns."""
        if not self.is_mothership:
            return
        threading.Thread(target=self._burn_settler_loop, daemon=True, name="opening_burn_settler").start()
        logger.info("Opening burn settler started")

    def _burn_settler_loop(self) -> None:
        while True:
            time.sleep(self.BURN_SETTLE_INTERVAL_S)
            try:
                self.settle_pending_burns()
            except Exception as e:
                logger.error(f"Opening burn settler pass failed: {e}")
            try:
                self.alert_lost_burns()
            except Exception as e:
                logger.error(f"Refused opening check failed: {e}")

    def alert_lost_burns(self) -> None:
        """Every refused opening on the miner's own burns whose hotkey has since been eliminated (deregistered, most
        often: a hotkey with no account earns nothing and is pruned first) without its account opening: that burn can
        never open one, as an eliminated hotkey never opens or registers again. Alerted once, with what was burned, for
        a refund by hand; the refusal is kept, marked lost, for the status read."""
        for hotkey in list(self._burn_refusals):
            entry = self._burn_refusals.get(hotkey)
            if entry is None or entry.get("lost_ms") is not None:
                continue
            elimination = self._elimination_client.get_elimination(hotkey)
            if elimination is None:
                continue
            account = self._miner_account_client.get_account(hotkey)
            if account is not None and account.standard_account is not None:
                continue  # it opened after all: an account's end is its own
            with self._burn_refusals_lock:
                if hotkey not in self._burn_refusals:
                    continue
                entry = self._burn_refusals[hotkey]
                entry.update(lost_ms=TimeUtil.now_in_millis(), lost_reason=elimination.get("reason"))
                self._save_burn_refusals()
            burned = (f"{entry['burned_theta']:.4f} theta" if entry.get("burned_theta") is not None
                      else "burns never read as counting")
            self._alert(f"{hotkey} was eliminated ({elimination.get('reason')}) without its account opening, after "
                        f"it burned for one ({burned}: {entry.get('burn_tx_hashes') or []} "
                        f"{entry.get('burn_extrinsics') or []}, coldkey {entry.get('coldkey')}). That burn can never "
                        f"open an account. Its last opening was refused ({entry.get('code')}): {entry.get('message')}. "
                        f"Refund it by hand if warranted")

    def settle_pending_burns(self) -> None:
        """Every pending opening burn: sent again and read; once landed, its account opens (eligibility re-checked) with
        no request from the miner. One proven never to land is dropped, and nothing new is signed here: only the miner's
        next signed request starts a new opening. A hotkey whose opening is running is left to it."""
        for hotkey in list(self._burn_intents):
            lock = self._account_lock(hotkey)
            if not lock.acquire(blocking=False):
                continue
            try:
                if hotkey not in self._burn_intents:
                    continue
                record = self._settle_burn_intent(hotkey)
                if record is None:
                    continue
                record, already_opened = self._landed_burn_opening(hotkey, record)
                opened, message, _ = self._complete_opening(hotkey, record, already_opened)
                logger.info(f"Opening burn settler: {hotkey}: {message}")
            except OpeningRejected:
                continue
            except Exception as e:
                logger.error(f"Opening burn settler: {hotkey}: {e}")
            finally:
                lock.release()

    def _settle_burn_intent(self, hotkey: str) -> Optional[StandardMinerAccount]:
        """The record an earlier opening's burn paid for, once its transaction landed: the account opens on it with
        nothing burned again. None when there is none, or when it can never land (dropped: the opening starts afresh).
        Raises OpeningRejected while it can still land; it is never given up on a timer, only alerted on."""
        intent = self._burn_intents.get(hotkey)
        if intent is None:
            return None
        record = StandardMinerAccount.from_dict(intent["record"])
        if intent.get("landed"):
            self._burn_slashed_alpha(hotkey, intent["burn"]["amount_rao"])
            return record
        result = self._await_opening_burn(hotkey, 0.0)
        if result == opening_burn.LANDED:
            logger.warning(f"The opening burn for {hotkey} landed; opening its account")
            return record
        if result == opening_burn.NEVER:
            return None
        if TimeUtil.now_in_millis() - intent["created_ms"] >= ValiConfig.STANDARD_MINER_BURN_ALERT_MS:
            self._alert_burn(hotkey, "unsettled", f"The opening burn {intent['burn']['tx_hash']} for {hotkey} is "
                             f"unsettled after {(TimeUtil.now_in_millis() - intent['created_ms']) // 60_000} minutes "
                             f"(nonce {intent['burn']['nonce']}, signed at block {intent['burn'].get('signed_block')}). "
                             f"While it is unmined, every later transaction of the collateral owner key (slashes, "
                             f"withdrawals, entity fees, other burns) waits behind its nonce; if it is stuck in the "
                             f"mempool (underpriced), send another owner transaction with nonce "
                             f"{intent['burn']['nonce']} at a higher fee, which this burn then reads as replaced. "
                             f"It is never dropped on a timer: check it on chain (an archive node or explorer), then set "
                             f"\"landed\": true or remove it in {self._burn_intents_file()} with the contract server "
                             f"stopped")
        raise RetryLater("This hotkey's opening on its deposited collateral is still being confirmed, and the account "
                         "opens on that burn once it lands. Send the request again in a few minutes: nothing more is "
                         "taken", code=OpeningRefusalCode.DEPOSIT_OPENING_PENDING)

    def close_standard_miner_account(self, hotkey: str, netuid: Optional[int] = None) -> tuple[bool, str, Optional[dict]]:
        """Mothership only: close, at its miner's signed request, an account that burned its collateral: ACCOUNT_CLOSED
        with nothing slashed (nothing is at risk in the contract), then the refund decided (EliminationManager). The
        miner closes every position first, at live prices, and cannot close past a loss limit or under plagiarism
        review: those end the account by elimination, which forfeits the refund. An account that keeps its collateral
        in the contract closes by withdrawing into it. Returns (closed, message for the miner, record dict)."""
        if not self.running_unit_tests and not self.is_mothership:
            return False, "Account closes are only processed by the mothership validator", None
        own_netuid = getattr(self.config, "netuid", None)
        if netuid is not None and own_netuid is not None and int(netuid) != int(own_netuid):
            return False, f"This request was signed for subnet {netuid}, not {own_netuid}", None
        with self._account_lock(hotkey):
            record = self._miner_account_client.get_standard_account(hotkey)
            if record is None:
                return False, "This hotkey has no account to close", None
            if not record.burns_collateral:
                return False, ("This account keeps its collateral in the contract: it closes by withdrawing into its "
                               "locked theta (vanta collateral withdraw)"), None
            elimination = self._elimination_client.get_elimination(hotkey)
            ended_as = elimination.get("reason") if elimination is not None else record.closed_reason
            if ended_as is not None and ended_as != EliminationReason.ACCOUNT_CLOSED.value:
                outcome = ("its refund is decided as for a close" if ended_as == EliminationReason.INACTIVE.value
                           else "which forfeits the refund")
                return False, f"This account already ended ({ended_as}), {outcome}", None
            if elimination is None:
                # The close takes effect when the account was seen flat and inside its limits: the order gate reads the
                # account before any lock, so an order can still open a position between this check and the row, and
                # such a position counts only against the refund (net_pnl_since_usd)
                checked_ms = TimeUtil.now_in_millis()
                refusal = self._close_refusal(hotkey)
                if refusal:
                    return False, refusal, None
                # Nothing is slashed, so the row carries no drawdown: the refund is decided on the net PnL since funded
                try:
                    self._elimination_client.append_elimination_row(
                        hotkey=hotkey,
                        reason=EliminationReason.ACCOUNT_CLOSED,
                        elimination_time_ms=checked_ms,
                        slash_theta=0.0,
                    )
                except RPCCallTimeoutError as e:
                    logger.error(f"The closing of the account of {hotkey} timed out; outcome unknown: {e}")
                    return False, "The closing of the account is still being processed; check the account shortly", None
            row = self._elimination_client.get_elimination(hotkey)
            if row is None or row.get("reason") != EliminationReason.ACCOUNT_CLOSED.value:
                return False, "The closing of the account was not recorded; the account stays open, close it again", None
            record = self._miner_account_client.get_standard_account(hotkey)
        if record.refund_usd is None:
            return True, "The account is closed; its refund is still being decided", record.to_dict()
        message = (f"The account is closed and is refunded ${record.refund_usd:,.2f}, paid as emission over about "
                   f"{ValiConfig.STANDARD_MINER_REFUND_PAYOUT_DAYS} days while the hotkey stays registered"
                   if record.refund_usd > 0 else
                   "The account is closed. Its net PnL since funded did not exceed what it cost, so there is no refund")
        logger.info(f"{hotkey}: {message}")
        return True, message, record.to_dict()

    def _close_refusal(self, hotkey: str) -> Optional[str]:
        """Why an open account cannot be closed by its miner right now, None if it can."""
        if self._challenge_period_client.get_miner_bucket(hotkey) == MinerBucket.PLAGIARISM:
            return "The account is under plagiarism review and cannot be closed"
        error = self._open_positions_error(hotkey, "Closing the account needs every position closed at market first")
        if error:
            return error
        if closing_slash_proportion(self._flat_drawdown(hotkey)) >= 1.0 - 1e-9:
            return "The account is at or past a loss limit: it is being eliminated, not closed"
        return None


    def standard_miner_account_status(self, hotkey: str) -> dict:
        """Mothership only: where the hotkey's standard account stands, as `status` (StandardAccountStatus). Read only
        and public, so an account gives only its drawdown tier and how it ended, as the quote does; a refused opening on
        the miner's own burns gives its refusal (code, retry, message, refused_ms), the theta its burns last counted and
        the burns it named, which are public on chain. Not the coldkey."""
        if not self.running_unit_tests and not self.is_mothership:
            return {"error": "Account status is only given by the mothership validator"}
        account = self._miner_account_client.get_account(hotkey)
        record = account.standard_account if account else None
        elimination = self._elimination_client.get_elimination(hotkey)
        eliminated_as = elimination.get("reason") if elimination is not None else None
        if record is not None:
            ended_as = eliminated_as or record.closed_reason
            if ended_as == EliminationReason.ACCOUNT_CLOSED.value:
                return {"status": StandardAccountStatus.CLOSED.value, "drawdown_tier": record.drawdown_tier,
                        "reason": ended_as}
            if ended_as is not None or record.is_closed:
                return {"status": StandardAccountStatus.ELIMINATED.value, "drawdown_tier": record.drawdown_tier,
                        "reason": ended_as}
            return {"status": StandardAccountStatus.OPENED.value, "drawdown_tier": record.drawdown_tier,
                    "needs_completion": not self._challenge_period_client.has_miner(hotkey)}
        if hotkey in self._burn_intents:
            return {"status": StandardAccountStatus.PENDING.value,
                    "code": OpeningRefusalCode.DEPOSIT_OPENING_PENDING.value,
                    "reason": "The opening on deposited collateral is being confirmed; the account opens once its burn "
                              "lands"}
        with self._account_locks_guard:
            lock = self._account_locks.get(hotkey)  # never created here: a read of any hotkey must not add one
        if lock is not None and lock.locked() and eliminated_as is None:
            return {"status": StandardAccountStatus.PENDING.value, "code": OpeningRefusalCode.BUSY.value,
                    "reason": "A request for this hotkey (an opening, or a withdrawal) is being processed"}
        refusal = self._burn_refusals.get(hotkey)
        if refusal is not None:
            reply = {"status": (StandardAccountStatus.ELIMINATED if eliminated_as is not None
                                else StandardAccountStatus.REFUSED).value,
                     **{field: refusal.get(field) for field in ("code", "retry", "message", "refused_ms",
                                                                "burned_theta", "shortfall_theta", "burn_tx_hashes",
                                                                "burn_extrinsics")}}
            if eliminated_as is not None:
                # An eliminated hotkey never opens: the burn can no longer open an account
                reply.update(reason=eliminated_as, retry=False, burn_lost=True)
            return reply
        if eliminated_as is not None:
            return {"status": StandardAccountStatus.ELIMINATED.value, "reason": eliminated_as}
        return {"status": StandardAccountStatus.NONE.value}

    def quote_standard_miner_opening(self, hotkey: str, leverage_tier: int, for_burn: bool = False,
                                     coldkey: Optional[str] = None) -> dict:
        """Mothership only: what opening the hotkey's account would give now, by drawdown tier, from its collateral:
        before the tiers' start the one size the collateral covers, from it each fixed size with its deposit and
        whether the collateral covers it, and the share of every payout the miner would be paid. From the start the
        prices take off the launch discount of the coldkey that owns the hotkey in the last metagraph sync, when it
        has one (see _promo_terms). Writes nothing and takes no lock: the opening counts the open accounts, reads
        which coldkeys had the discount and prices again under its lock, so a quote that went stale is refused there
        rather than honored. burns_collateral: whether an opening now burns the collateral it locks (from the burn start on), which
        the request must consent to; miner_burn_accepted: whether the miner may instead burn a size's burn_theta itself
        and send the burns with the opening (open_standard_miner_account). An opened hotkey gets only its drawdown
        tier, since the record itself is not public, and needs_completion: true when its opening did not finish (no
        stage yet), which sending the opening again finishes.

        for_burn (a terminal or permissionless entity miner sizing a burn; vanta-cli never sends it, so its quote is
        unchanged): under the burn rules the quote goes on when the deposit balance cannot be read, and for a hotkey not
        in the metagraph yet (registered with the burn, in one batch) it is given as for a new hotkey
        (registered: false), with the launch discount of coldkey, the coldkey that will own it and sign the opening.
        Each size's can_open then says whether burning its burn_theta opens it now, whatever the deposit; a hotkey whose
        opening on deposited collateral is being completed gets can_open: false and pending_opening: true."""
        if not self.running_unit_tests and not self.is_mothership:
            return {"error": "Opening quotes are only given by the mothership validator"}
        now_ms = TimeUtil.now_in_millis()
        burns = self._burns_at_opening(now_ms)
        for_burn = bool(for_burn and burns)
        registered = True
        try:
            # Sizing a burn needs no deposit: an unreadable balance does not stop the quote (the sizes say the deposit
            # could not be read), and burn_theta is still given
            existing, collateral_theta, price_usd = self._opening_inputs(hotkey, for_quote=True,
                                                                         allow_unread_balance=for_burn)
        except NotInMetagraph as e:
            if not for_burn:
                return {"can_open": False, "reason": str(e)}
            try:
                # What refuses the hotkey whether or not it is registered refuses it before the burn
                existing = self._opening_checks_off_metagraph(hotkey)
            except OpeningRejected as refused:
                return {"can_open": False, "reason": str(refused)}
            registered, collateral_theta, price_usd = False, None, self._theta_price(hotkey)
        except OpeningRejected as e:
            return {"can_open": False, "reason": str(e)}
        if existing is not None:
            return {"already_opened": True, "drawdown_tier": existing.drawdown_tier,
                    "needs_completion": not self._challenge_period_client.has_miner(hotkey)}
        if for_burn and hotkey in self._burn_intents:
            # The account opens on the collateral deposited for it once that burn lands: a burn now pays for nothing
            return {"can_open": False, "pending_opening": True,
                    "reason": "This hotkey's opening on its deposited collateral is being confirmed, and the account "
                              "opens on it: do not burn for it"}
        active = self._tiers_active(now_ms)
        open_accounts = self._cached_open_account_count(now_ms)
        owner = self._owner_coldkey(hotkey) if registered else coldkey
        promo = (self._promo_terms(owner, self._cached_promo_usage(now_ms), now_ms, open_accounts) if active
                 else {"promo_discount": 0.0, "promo_ends_ms": None, "promo_openings_left": None,
                           "promo_coldkey_used": False})

        def quoted(drawdown_tier: str, percentage: float, account_size: Optional[int] = None,
                   collateral: Optional[float] = None) -> StandardMinerAccount:
            return open_account(collateral_theta if collateral is None else collateral, price_usd, leverage_tier,
                                MinerAssetClass.ALL_MARKETS.value, now_ms, drawdown_tier=drawdown_tier,
                                percentage=percentage, account_size=account_size)

        def quoted_size(drawdown_tier: str, percentage: float, account_size: int) -> dict:
            # burn_theta: what a miner that burns the theta itself (miner_burn) burns for this size at today's price,
            # whatever its deposit covers. Every amount is at the full percentage, what the miner prepares; can_open
            # is what the opening checks, which needs STANDARD_MINER_COLLATERAL_BUFFER less
            size = {"account_size": account_size, "deposit_usd": round(account_size * percentage, 2),
                    "locked_theta": None, "can_open": False, "reason": None,
                    "burn_theta": account_size * percentage / price_usd if price_usd else None}
            if for_burn:
                # Sizing a burn: whether burning burn_theta opens this size now, whatever the deposit or the
                # registration (a hotkey not registered yet burns with its registration)
                try:
                    quoted(drawdown_tier, percentage, account_size, collateral=size["burn_theta"])
                    size.update(locked_theta=size["burn_theta"], can_open=True)
                except OpeningRejected as e:
                    size["reason"] = str(e)
                return size
            if collateral_theta is None:
                size["reason"] = ("The collateral balance could not be read; try again shortly, or open on a burn "
                                  "(burn_theta)")
                return size
            try:
                quoted(drawdown_tier, percentage, account_size)
                size.update(locked_theta=min(collateral_theta, size["burn_theta"]), can_open=True)
            except OpeningRejected as e:
                size["reason"] = str(e)
            return size

        tiers = {}
        for drawdown_tier in (ValiConfig.STANDARD_MINER_DRAWDOWN_TIERS if active else ("standard",)):
            rules = opening_drawdown_rules(drawdown_tier)
            tier = {"daily_loss_limit": rules["intraday_drawdown_threshold"],
                    "drawdown_limit": rules["static_drawdown_threshold"],
                    "grow_daily_loss_limit": rules["grow_intraday_drawdown_threshold"],
                    "grow_eod_drawdown_limit": rules["eod_hwm_threshold"],
                    "collateral_pct": None, "account_size": None, "locked_theta": None, "sizes": None,
                    "can_open": False, "reason": None}
            try:
                terms = self._opening_terms(leverage_tier, drawdown_tier, now_ms, open_accounts if active else 0,
                                            promo["promo_discount"])
                tier["collateral_pct"] = terms["percentage"]
                if terms["account_sizes"] is None:  # before the start: the one size the collateral covers
                    opening = quoted(drawdown_tier, terms["percentage"])
                    tier.update(account_size=opening.account_size, locked_theta=opening.locked_theta, can_open=True)
                else:
                    tier["sizes"] = [quoted_size(drawdown_tier, terms["percentage"], account_size)
                                     for account_size in sorted(terms["account_sizes"])]
                    tier["can_open"] = any(size["can_open"] for size in tier["sizes"])
                    if not tier["can_open"]:  # what even the smallest size needs
                        tier["reason"] = tier["sizes"][0]["reason"]
            except OpeningRejected as e:
                tier["reason"] = str(e)
            tiers[drawdown_tier] = tier
        return {"can_open": any(tier["can_open"] for tier in tiers.values()), "rules_active": active,
                "burns_collateral": burns,
                # Under the burn rules the miner may instead burn a size's burn_theta itself and open with the burn
                "miner_burn_accepted": burns, "registered": registered,
                "theta_price_usd": price_usd, "collateral_theta": collateral_theta, "open_accounts": open_accounts,
                "slot_cap": ValiConfig.STANDARD_MINER_SLOT_CAP,
                "over_cap": active and open_accounts >= ValiConfig.STANDARD_MINER_SLOT_CAP,
                "miner_share": ValiConfig.STANDARD_MINER_MINER_SHARE if active else 1.0, **promo, "tiers": tiers}

    def _cached_open_account_count(self, now_ms: int) -> int:
        """The open-account count, counted again at most every OPEN_ACCOUNTS_QUOTE_TTL_MS so quotes stay cheap, and
        after every opening."""
        generation, cached = self._opening_generation, self._open_account_count_cache
        if cached is None or cached[1] != generation or now_ms - cached[0] >= OPEN_ACCOUNTS_QUOTE_TTL_MS:
            cached = (now_ms, generation, self._open_standard_account_count())
            self._open_account_count_cache = cached
        return cached[2]

    def _promo_usage(self) -> frozenset:
        """The coldkeys that had the launch discount, from every record: a closed account's and an eliminated hotkey's
        too, so a coldkey never has it twice; and from every opening whose burn is pending, whose record is written once
        the burn lands."""
        records = self._miner_account_client.get_standard_accounts()
        pending = [StandardMinerAccount.from_dict(intent["record"]) for hotkey, intent in list(self._burn_intents.items())
                   if hotkey not in records]
        return frozenset(record.opening_coldkey for record in [*records.values(), *pending] if record.promo_discount)

    def _cached_promo_usage(self, now_ms: int) -> frozenset:
        """_promo_usage, read again at most every OPEN_ACCOUNTS_QUOTE_TTL_MS so quotes stay cheap, and after every
        opening."""
        generation, cached = self._opening_generation, self._promo_usage_cache
        if cached is None or cached[1] != generation or now_ms - cached[0] >= OPEN_ACCOUNTS_QUOTE_TTL_MS:
            cached = (now_ms, generation, self._promo_usage())
            self._promo_usage_cache = cached
        return cached[2]

    def _promo_terms(self, coldkey: Optional[str], coldkeys: frozenset, now_ms: int, open_accounts: int) -> dict:
        """The launch promotion for an opening by this coldkey at now_ms, given the coldkeys that had their discount
        (_promo_usage) and the open accounts: the share it takes off the collateral percentage
        (ValiConfig.STANDARD_MINER_PROMO_DISCOUNT while the promotion runs, unless the coldkey had it, else 0), when
        the promotion ends (None while none runs), the openings it can still discount (every free account slot while
        it runs, else 0; vanta-cli before 3.4.1 shows this count) and whether the coldkey had its discount. An unknown
        coldkey gets none."""
        ends_ms = self._promo_end_ms(now_ms)
        coldkey_used = coldkey is not None and coldkey in coldkeys
        eligible = ends_ms is not None and coldkey is not None and not coldkey_used
        openings_left = max(0, ValiConfig.STANDARD_MINER_SLOT_CAP - open_accounts) if ends_ms is not None else 0
        return {"promo_discount": ValiConfig.STANDARD_MINER_PROMO_DISCOUNT if eligible else 0.0,
                "promo_ends_ms": ends_ms, "promo_openings_left": openings_left, "promo_coldkey_used": coldkey_used}

    def _promo_end_ms(self, now_ms: int) -> Optional[int]:
        """When the launch promotion running at now_ms ends, or None when none runs then."""
        start, end = ValiConfig.standard_miner_promo_window_ms(self.is_testnet)
        return end if start is not None and end is not None and start <= now_ms < end else None

    def _owner_coldkey(self, hotkey: str) -> Optional[str]:
        """The coldkey that owns the hotkey in the last metagraph sync, or None."""
        for neuron in self._metagraph_client.get_neurons():
            if neuron is not None and neuron.hotkey == hotkey:
                return neuron.coldkey
        return None

    def _tiers_active(self, now_ms: int) -> bool:
        """Whether the drawdown tiers' pricing applies; only the mothership reads the switch."""
        if self._test_tiers_start is not None:
            start = self._test_tiers_start[0]
        else:
            start = ValiConfig.standard_miner_tiers_start_ms(self.is_testnet)
        return start is not None and now_ms >= start

    def _opening_terms(self, leverage_tier: int, drawdown_tier: Optional[str], now_ms: int, open_accounts: int,
                       promo_discount: float = 0.0) -> dict:
        """The drawdown tier, collateral percentage, account sizes, miner share and launch discount of an opening now,
        or OpeningRejected. Before the tiers' start only the standard tier opens, at the leverage tier's percentage,
        sized from the collateral (account_sizes None), paid in full, with no discount. From it, only on Boost II and
        only while fewer than the slot cap are open, at one of the fixed sizes and the drawdown tier's percentage less
        promo_discount, paid the miner share."""
        if not ValiConfig.is_valid_standard_leverage_tier(leverage_tier):
            raise OpeningRejected(f"The leverage tier must be one of {list(ValiConfig.STANDARD_LEVERAGE_TIERS)}",
                                  code=OpeningRefusalCode.INVALID_TERMS)
        if not self._tiers_active(now_ms):
            if drawdown_tier is not None and drawdown_tier != "standard":
                raise OpeningRejected("Only the standard drawdown tier is open for now",
                                      code=OpeningRefusalCode.INVALID_TERMS)
            return dict(drawdown_tier="standard",
                        percentage=ValiConfig.STANDARD_MINER_COLLATERAL_PCT_BY_TIER[leverage_tier], account_sizes=None,
                        miner_share=1.0, promo_discount=0.0)
        # Refused rather than changed: the leverage tier is one of the terms the miner signed
        boost_ii = ValiConfig.STANDARD_MINER_LEVERAGE_TIER
        if leverage_tier != boost_ii:
            raise OpeningRejected(f"New accounts open on leverage tier {boost_ii} (Boost II) only",
                                  code=OpeningRefusalCode.INVALID_TERMS)
        if not isinstance(drawdown_tier, str) or drawdown_tier not in ValiConfig.STANDARD_MINER_COLLATERAL_PCT_BY_DRAWDOWN_TIER:
            raise OpeningRejected(f"The drawdown tier must be one of {list(ValiConfig.STANDARD_MINER_DRAWDOWN_TIERS)}",
                                  code=OpeningRefusalCode.INVALID_TERMS)
        if open_accounts >= ValiConfig.STANDARD_MINER_SLOT_CAP:
            raise RetryLater(f"All {ValiConfig.STANDARD_MINER_SLOT_CAP:,} standard account slots are taken; try "
                                  f"again once an account closes", code=OpeningRefusalCode.SLOTS_FULL)
        return dict(drawdown_tier=drawdown_tier,
                    percentage=ValiConfig.STANDARD_MINER_COLLATERAL_PCT_BY_DRAWDOWN_TIER[drawdown_tier]
                    * (1 - promo_discount),
                    account_sizes=ValiConfig.STANDARD_MINER_ACCOUNT_SIZES,
                    miner_share=ValiConfig.STANDARD_MINER_MINER_SHARE, promo_discount=promo_discount)

    @staticmethod
    def _check_account_size(account_size, account_sizes) -> None:
        """Before the tiers' start (account_sizes None) no size is chosen: it follows the collateral. From it the size
        must be one of the fixed sizes."""
        if account_sizes is None:
            if account_size is not None:
                raise OpeningRejected("The account size cannot be chosen yet; it follows the collateral",
                                      code=OpeningRefusalCode.INVALID_TERMS)
        elif not isinstance(account_size, int) or isinstance(account_size, bool) or account_size not in account_sizes:
            raise OpeningRejected(f"The account size must be one of {list(account_sizes)}",
                                  code=OpeningRefusalCode.INVALID_TERMS)

    def _open_standard_account_count(self) -> int:
        """Standard accounts holding a slot: opened, not closed and not eliminated, those from before the tiers too,
        and openings whose burn is pending (their record is written once it lands)."""
        eliminated = self._elimination_client.get_eliminated_hotkeys()
        records = self._miner_account_client.get_standard_accounts()
        pending = sum(1 for hotkey in list(self._burn_intents) if hotkey not in records)
        return pending + sum(1 for hotkey, record in records.items()
                             if not record.is_closed and hotkey not in eliminated)

    def _account_lock(self, hotkey: str) -> threading.Lock:
        """One account's opening and withdrawals run one at a time."""
        with self._account_locks_guard:
            return self._account_locks.setdefault(hotkey, threading.Lock())

    def _trade_all_markets(self, hotkey: str) -> None:
        """A standard account trades all markets, whatever the hotkey selected before."""
        if self._asset_selection_client.get_asset_selection(hotkey) == MinerAssetClass.ALL_MARKETS:
            return
        result = self._asset_selection_client.process_asset_selection_request(
            MinerAssetClass.ALL_MARKETS.value, hotkey, overwrite=True)
        if not result.get("successfully_processed"):
            raise RuntimeError(f"Could not move {hotkey} onto all markets: {result.get('error_message')}")

    def _landed_burn_opening(self, hotkey: str, record: StandardMinerAccount) -> tuple[StandardMinerAccount, bool]:
        """After an opening's burn landed, the record to write and whether the account was already written (a step
        after it failed). A hotkey that may no longer open one (eliminated, an entity or a validator since, the first
        request included) is refused with the landed burn kept, never burned again, and the operator alerted: the miner
        paid for an account it did not get."""
        try:
            existing = self._opening_checks(hotkey)
        except OpeningRejected as e:
            self._alert_burn(hotkey, "ineligible", f"The opening burn for {hotkey} landed ({record.burned_theta} theta, "
                             f"{self._burn_intents.get(hotkey, {}).get('burn', {}).get('tx_hash')}) but its account "
                             f"cannot open: {e}. The landed burn is kept; refund or open it by hand")
            # The miner is told the burn went through, not only the refusal, which alone reads as nothing taken
            raise OpeningRejected(f"Your burn of {record.burned_theta:.4f} theta went through, but the account cannot "
                                  f"open: {e}. The burn is kept on record (never taken again) and the operator has been "
                                  f"alerted to resolve it", code=OpeningRefusalCode.BURN_LANDED_ACCOUNT_REFUSED) from e
        return (existing, True) if existing is not None else (record, False)

    def _opening_checks(self, hotkey: str) -> Optional[StandardMinerAccount]:
        """The open account a hotkey already has, None when it may open one, or OpeningRejected: only a post-cutoff
        hotkey that is not eliminated, a validator, an entity or trading on the existing rules opens."""
        after_cutoff = self._metagraph_client.is_registered_after_cutoff(hotkey)
        if after_cutoff is None:
            raise NotInMetagraph("This hotkey is not in the last metagraph sync; try again shortly")
        if after_cutoff is False:
            raise OpeningRejected("Only a hotkey registered after the cutoff block opens an account this way; this "
                                  "one trades under the existing rules", code=OpeningRefusalCode.HOTKEY_INELIGIBLE)
        if self._elimination_client.is_hotkey_eliminated(hotkey):
            raise OpeningRejected("An eliminated hotkey cannot open a trading account",
                                  code=OpeningRefusalCode.HOTKEY_INELIGIBLE)
        account = self._miner_account_client.get_account(hotkey)
        existing = account.standard_account if account else None
        if existing is not None:
            if existing.is_closed:
                raise OpeningRejected("This account is closed and cannot reopen",
                                      code=OpeningRefusalCode.HOTKEY_INELIGIBLE)
            return existing
        hotkeys, stake_weights = self._metagraph_client.get_hotkeys(), self._metagraph_client.get_stake_weight()
        index = hotkeys.index(hotkey) if hotkey in hotkeys else -1
        if 0 <= index < len(stake_weights) and is_validator_stake_weight(stake_weights[index]):
            raise OpeningRejected("A validator hotkey cannot open a trading account",
                                  code=OpeningRefusalCode.HOTKEY_INELIGIBLE)
        if self._entity_client.get_entity_data(hotkey) is not None:
            raise OpeningRejected("An entity hotkey cannot open a trading account",
                                  code=OpeningRefusalCode.HOTKEY_INELIGIBLE)
        if self._challenge_period_client.has_miner(hotkey):
            raise OpeningRejected("This hotkey already trades under the existing rules and cannot open an account",
                                  code=OpeningRefusalCode.HOTKEY_INELIGIBLE)
        return None

    def _opening_checks_off_metagraph(self, hotkey: str) -> Optional[StandardMinerAccount]:
        """_opening_checks for a hotkey not in the metagraph (a burn quoted before its registration): those that do not
        need it. An eliminated hotkey, one whose account closed, an entity or a miner on the existing rules stays
        refused when registered again."""
        if self._elimination_client.is_hotkey_eliminated(hotkey):
            raise OpeningRejected("An eliminated hotkey cannot open a trading account",
                                  code=OpeningRefusalCode.HOTKEY_INELIGIBLE)
        account = self._miner_account_client.get_account(hotkey)
        existing = account.standard_account if account else None
        if existing is not None:
            if existing.is_closed:
                raise OpeningRejected("This account is closed and cannot reopen",
                                      code=OpeningRefusalCode.HOTKEY_INELIGIBLE)
            return existing
        if self._entity_client.get_entity_data(hotkey) is not None:
            raise OpeningRejected("An entity hotkey cannot open a trading account",
                                  code=OpeningRefusalCode.HOTKEY_INELIGIBLE)
        if self._challenge_period_client.has_miner(hotkey):
            raise OpeningRejected("This hotkey already trades under the existing rules and cannot open an account",
                                  code=OpeningRefusalCode.HOTKEY_INELIGIBLE)
        return None

    def _opening_inputs(self, hotkey: str, for_quote: bool = False, collateral_theta: Optional[float] = None,
                        allow_unread_balance: bool = False) -> tuple[Optional[StandardMinerAccount],
                                                                      Optional[float], Optional[float]]:
        """What an opening starts from, or OpeningRejected (_opening_checks): the record of an account already open (it
        stays), else the collateral in theta and the theta price. collateral_theta, when given, is the collateral (the
        theta the miner burned itself) and the contract is not read. Otherwise a quote (for_quote) reuses a balance read
        in the last QUOTE_BALANCE_TTL_MS and reads the chain once, without retries; an opening always reads it, with
        retries. allow_unread_balance: a balance that cannot be read comes back None instead of refusing (a quote under
        the burn rules, which a miner burning the theta itself needs without any deposit)."""
        existing = self._opening_checks(hotkey)
        if existing is not None:
            return existing, None, None
        if collateral_theta is not None:
            pass
        elif for_quote:
            now_ms = TimeUtil.now_in_millis()
            with self._quote_balance_cache_lock:
                cached = self._quote_balance_cache.get(hotkey)
            if cached is not None and now_ms - cached[0] < QUOTE_BALANCE_TTL_MS:
                collateral_theta = cached[1]
            else:
                collateral_theta = self.get_miner_collateral_balance(hotkey, max_retries=1)
                if collateral_theta is not None:
                    with self._quote_balance_cache_lock:
                        self._quote_balance_cache = {
                            key: entry for key, entry in self._quote_balance_cache.items()
                            if now_ms - entry[0] < QUOTE_BALANCE_TTL_MS}
                        self._quote_balance_cache[hotkey] = (now_ms, collateral_theta)
        else:
            collateral_theta = self.get_miner_collateral_balance(hotkey)
        if collateral_theta is None and not allow_unread_balance:
            raise OpeningRejected("The collateral balance could not be read; try again shortly")
        return None, collateral_theta, self._theta_price(hotkey)

    def _theta_price(self, hotkey: str) -> float:
        """The theta price in USD an opening is priced at, 0.0 when unavailable (which refuses it)."""
        from vali_objects.scoring.debt_based_scoring import DebtBasedScoring
        try:
            return DebtBasedScoring._convert_alpha_to_usd(1.0, self._metagraph_client)
        except Exception as e:
            logger.warning(f"Theta price unavailable for the opening of {hotkey}: {e}")
            return 0.0

    def _standard_miner_opening(self, hotkey: str, leverage_tier: int, drawdown_tier: Optional[str] = None,
                                confirmed_collateral_pct: Optional[float] = None, account_size: Optional[int] = None,
                                coldkey: Optional[str] = None, referral_hotkey: Optional[str] = None,
                                collateral_theta: Optional[float] = None) -> tuple[StandardMinerAccount, bool]:
        """Under _opening_lock: the record an opening earns and whether it existed, or OpeningRejected
        (_opening_inputs): priced on today's terms (_opening_terms), from the collateral (collateral_theta, the theta the
        miner burned itself, when given; else the contract's) at today's price, with its referral (an open account
        stays as it is). Checked before the mothership burns anything: the referral must be a permissionless entity
        miner that has not closed, been blacklisted or been eliminated, and not the hotkey itself."""
        existing, collateral_theta, price_usd = self._opening_inputs(hotkey, collateral_theta=collateral_theta)
        if existing is not None:
            return existing, True
        if referral_hotkey is not None:
            if referral_hotkey == hotkey:
                raise OpeningRejected("An account cannot be its own referral; nothing more is taken",
                                      code=OpeningRefusalCode.REFERRAL_INVALID)
            if not self._entity_client.is_permissionless_entity_miner(referral_hotkey):
                raise OpeningRejected(f"The referral {referral_hotkey} is not a registered permissionless entity "
                                      f"miner; nothing more is taken", code=OpeningRefusalCode.REFERRAL_INVALID)
            if not self._entity_client.is_permissionless_entity_miner(referral_hotkey, active_only=True):
                raise OpeningRejected(f"The referral {referral_hotkey} has closed or been blacklisted; nothing more "
                                      f"is taken", code=OpeningRefusalCode.REFERRAL_INVALID)
            if self._elimination_client.is_hotkey_eliminated(referral_hotkey):
                raise OpeningRejected(f"The referral {referral_hotkey} has been eliminated; nothing more is taken",
                                      code=OpeningRefusalCode.REFERRAL_INVALID)
        now_ms = TimeUtil.now_in_millis()  # one clock for the switch and the opening time
        active = self._tiers_active(now_ms)
        if active and None in (drawdown_tier, account_size, confirmed_collateral_pct):
            raise OpeningRejected(UPGRADE_MESSAGE, code=OpeningRefusalCode.UPGRADE_REQUIRED)
        open_accounts = self._open_standard_account_count() if active else 0
        promo_discount = (self._promo_terms(coldkey, self._promo_usage(), now_ms, open_accounts)["promo_discount"]
                          if active else 0.0)
        terms = self._opening_terms(leverage_tier, drawdown_tier, now_ms,
                                    open_accounts, promo_discount)
        self._check_account_size(account_size, terms["account_sizes"])
        if confirmed_collateral_pct is not None:
            check_confirmed_collateral_pct(confirmed_collateral_pct, terms["percentage"])
        record = open_account(collateral_theta, price_usd, leverage_tier, MinerAssetClass.ALL_MARKETS.value, now_ms,
                              drawdown_tier=terms["drawdown_tier"], percentage=terms["percentage"],
                              account_size=account_size, miner_share=terms["miner_share"],
                              opening_coldkey=coldkey, promo_discount=terms["promo_discount"])
        if referral_hotkey is not None:
            record = replace(record, referral_hotkey=referral_hotkey)
        return record, False

    def apply_standard_miner_opening(self, hotkey: str, record: StandardMinerAccount) -> StandardMinerAccount:
        """Put an opened account in place: the record, the opening tier and the bucket on the account in one step,
        the SUBACCOUNT_CHALLENGE state unless one exists or the account is closed, and all markets."""
        record = self._miner_account_client.open_standard_account(hotkey, record)
        self._add_opening_state(hotkey, record)
        try:
            self._trade_all_markets(hotkey)
        except Exception as e:
            # The mothership's own selection broadcast, or the nightly sync, still brings it
            logger.error(f"Could not move {hotkey} onto all markets on its opening: {e}")
        return record

    def _add_opening_state(self, hotkey: str, record: StandardMinerAccount) -> None:
        if record.is_closed or self._challenge_period_client.has_miner(hotkey):
            return
        self._challenge_period_client.set_miner_bucket(hotkey, MinerBucket.SUBACCOUNT_CHALLENGE, record.opened_at_ms,
                                                       **opening_drawdown_rules(record.drawdown_tier))

    def _broadcast_standard_miner_opening(self, hotkey: str, record: StandardMinerAccount) -> None:
        def create_synapse():
            return template.protocol.StandardMinerOpening(opening={"hotkey": hotkey, "record": record.to_dict()})

        self._broadcast_to_validators(synapse_factory=create_synapse, broadcast_name="StandardMinerOpening",
                                      context={"hotkey": hotkey})

    def receive_standard_miner_opening_update(self, opening_data: dict, sender_hotkey: str = None) -> bool:
        """Apply an account opening the mothership broadcast, as it is: nothing is recomputed, a record already held
        stays and no second challenge period state is made (apply_standard_miner_opening)."""
        def apply(data: dict):
            hotkey, record_data = data.get("hotkey"), data.get("record")
            if not hotkey or not isinstance(record_data, dict):
                raise ValueError(f"Invalid account opening data: {data}")
            self.apply_standard_miner_opening(hotkey, StandardMinerAccount.from_dict(record_data))

        return self._handle_incoming_broadcast(synapse_data=opening_data, sender_hotkey=sender_hotkey,
                                               broadcast_name="StandardMinerOpening", update_callback=apply)

    def query_withdrawal_request(self, amount: float, miner_hotkey: str) -> Dict[str, Any]:
        """
        Query for slashed amount when a withdrawal request is received.

        Args:
            amount (float): Amount to withdraw in theta tokens
            miner_hotkey (str): Miner's SS58 hotkey

        Returns:
            Dict[str, Any]: Result of withdrawal operation
        """
        try:
            logger.info(f"Received withdrawal query {miner_hotkey} withdraw amount: {amount:.4f}")

            # Check collateral balance
            theta_current_balance = self.get_miner_collateral_balance(miner_hotkey)
            if theta_current_balance is None:
                error_msg = f"Failed to retrieve collateral balance for {miner_hotkey}"
                logger.error(error_msg)
                return {"successfully_processed": False, "error_message": error_msg}

            if amount > theta_current_balance:
                error_msg = f"Insufficient collateral balance. Available: {theta_current_balance}, Requested: {amount}"
                logger.error(error_msg)
                return {"successfully_processed": False, "error_message": error_msg}

            # An entity's fees and realized losses still to be slashed stay in, with the margin of its open positions,
            # whatever account its hotkey holds as well. Other miners require nothing here
            required_min_theta = self._entity_collateral_client.compute_entity_required_collateral(
                miner_hotkey, include_pending=True)
            if required_min_theta > 0:
                # The balance is read again after the requirement, and the lower reading is used: a slash that lands
                # in between is then off the balance whenever it is off the requirement
                theta_balance_after = self.get_miner_collateral_balance(miner_hotkey)
                if theta_balance_after is None:
                    error_msg = f"Failed to retrieve collateral balance for {miner_hotkey}"
                    logger.error(error_msg)
                    return {"successfully_processed": False, "error_message": error_msg}
                theta_current_balance = min(theta_current_balance, theta_balance_after)
                if amount > theta_current_balance:
                    error_msg = f"Insufficient collateral balance. Available: {theta_current_balance}, Requested: {amount}"
                    logger.error(error_msg)
                    return {"successfully_processed": False, "error_message": error_msg}
            if theta_current_balance - amount < required_min_theta:
                error_msg = f"Insufficient collateral: {theta_current_balance - amount:.2f} theta after withdrawal < {required_min_theta:.2f} theta required"
                logger.error(f"{error_msg}")
                return {"successfully_processed": False, "error_message": error_msg}

            free_above = self.max_theta
            record = None if required_min_theta > 0 else self._miner_account_client.get_standard_account(miner_hotkey)
            if record is not None and record.burns_collateral:
                # The collateral the account opened on was burned: nothing in the contract is at risk, open or closed
                result = self._query_locked_withdrawal(amount, miner_hotkey, 0.0, False, theta_current_balance)
                logger.info(f"{miner_hotkey} Query withdrawal request results: {result}")
                return result
            if record is not None:
                # The elimination row is the word on a standard miner's account: none means it is open; one whose
                # slash is still owed takes it now; one slashed leaves the rest to the path below, which slashes nothing
                elimination = self._elimination_client.get_elimination(miner_hotkey)
                result = None
                if elimination is None:
                    result = self._query_locked_withdrawal(amount, miner_hotkey, record.locked_theta, record.is_closed,
                                                           theta_current_balance)
                elif not elimination.get("collateral_slashed", True):
                    result = self._query_owed_slash_withdrawal(miner_hotkey, record, theta_current_balance, elimination)
                if result is not None:
                    logger.info(f"{miner_hotkey} Query withdrawal request results: {result}")
                    return result
            elif required_min_theta <= 0 and not is_synthetic_hotkey(miner_hotkey):
                # A miner on the existing rules with a fixed size withdraws as a standard miner does while it is open;
                # once eliminated, the path below applies as for every other miner
                size_lock = getattr(self._miner_account_client.get_account(miner_hotkey), "size_lock", None)
                if isinstance(size_lock, AccountSizeLock) and self._elimination_client.get_elimination(miner_hotkey) is None:
                    # Theta up to the minimum collateral stays at risk: withdrawn by the path below, slashed by a close
                    at_risk = max(size_lock.locked_theta, ValiConfig.MIN_COLLATERAL_BALANCE_THETA)
                    new_balance = theta_current_balance - amount
                    if size_lock.is_closed or not size_lock.locked_theta - 1e-9 <= new_balance < at_risk - 1e-9:
                        result = self._query_locked_withdrawal(
                            amount, miner_hotkey, size_lock.locked_theta, size_lock.is_closed, theta_current_balance,
                            slashed_theta=max(size_lock.locked_theta, min(theta_current_balance, at_risk)))
                        logger.info(f"{miner_hotkey} Query withdrawal request results: {result}")
                        return result
                    free_above = at_risk

            positions = self._position_client.get_positions_for_one_hotkey(miner_hotkey)
            open_positions = [pos for pos in positions if pos.is_open_position]
            if open_positions:
                error_msg = (
                    f"Cannot withdraw collateral with open positions, please close all positions before withdrawing collateral. "
                    f"Open positions: {[pos.trade_pair.trade_pair_id for pos in open_positions]}"
                )
                logger.error(error_msg)
                return {"successfully_processed": False, "error_message": error_msg}

            slashed_amount = 0
            drawdown = 0
            elimination = self._elimination_client.get_elimination(miner_hotkey)
            if not elimination or not elimination["collateral_slashed"]:
                perf_ledger = self._perf_ledger_client.get_perf_ledger_for_hotkey(miner_hotkey)
                account = self._miner_account_client.get_account(miner_hotkey)

                max_return = 1.0
                if perf_ledger:
                    ledger = perf_ledger[miner_hotkey]
                    max_return = max(max(cp.equity_ret for cp in ledger.cps), 1.0) if ledger.cps else 1.0
                elif account:
                    max_return = account.max_return

                if account:
                    current_return = account.balance / account.account_size
                    drawdown = 1.0 - current_return / max_return

                # penalty free withdrawals down to MAX_COLLATERAL_BALANCE_THETA, or a fixed size's theta at risk
                # Prioritize withdrawing penalty free theta
                penalty_free_amount = max(0.0, theta_current_balance - free_above)
                penalty_amount = max(0.0, amount - penalty_free_amount)

                # max drawdown closer to eod drawdown
                bucket = self._challenge_period_client.get_miner_bucket(miner_hotkey)
                if bucket is None and elimination:
                    bucket_at_elimination = elimination["bucket_at_elimination"]
                    if bucket_at_elimination:
                        bucket = MinerBucket(bucket_at_elimination)

                drawdown_threshold = bucket.eod_drawdown_threshold() if bucket and bucket.is_active else (1 - ValiConfig.MAX_TOTAL_DRAWDOWN)

                # Don't slash penalty_free theta on withdrawal
                slashed_amount = penalty_amount * min(max(drawdown, 0) / drawdown_threshold, 1.0)

            withdrawal_amount = amount - slashed_amount
            new_balance = theta_current_balance - amount

            result = {
                "successfully_processed": True,
                "error_message": "",
                "drawdown": drawdown,
                "slashed_amount": slashed_amount,
                "withdrawal_amount": withdrawal_amount,
                "new_balance": new_balance
            }
            logger.info(f"{miner_hotkey} Query withdrawal request results: {result}")
            return result

        except Exception as e:
            error_msg = f"Withdrawal query error: {str(e)}"
            logger.error(error_msg)
            return {
                "successfully_processed": False,
                "error_message": error_msg
            }

    def _flat_drawdown(self, hotkey: str) -> dict:
        """The drawdown stats of an account with every position closed, measured on its balance right now (the stats
        themselves are a refresh pass old; flat, the balance is the equity)."""
        drawdown = dict(self._challenge_period_client.get_drawdown_stats(hotkey) or {})
        if drawdown:
            account = self._miner_account_client.get_account(hotkey)
            if account is not None and account.get_account_size():
                current = account.balance / account.get_account_size()
                day_open = drawdown.get("daily_open_balance") or drawdown.get("daily_open_equity")
                if day_open:
                    drawdown["intraday_drawdown_pct"] = (1.0 - current / day_open) * 100.0
                if drawdown.get("eod_hwm"):
                    drawdown["trailing_drawdown_pct"] = (1.0 - current / drawdown["eod_hwm"]) * 100.0
                drawdown["static_drawdown_pct"] = (1.0 - current) * 100.0
        return drawdown

    def _open_positions_error(self, hotkey: str, what: str) -> Optional[str]:
        positions = self._position_client.get_positions_for_one_hotkey(hotkey)
        open_positions = [pos for pos in positions if pos.is_open_position]
        if not open_positions:
            return None
        error_msg = f"{what}; close all positions first. Open positions: {[pos.trade_pair.trade_pair_id for pos in open_positions]}"
        logger.error(error_msg)
        return error_msg

    def _query_locked_withdrawal(self, amount: float, hotkey: str, locked_theta: float, is_closed: bool,
                                 balance: float, slashed_theta: Optional[float] = None) -> Dict[str, Any]:
        """Collateral above the locked theta leaves without a slash, whatever the positions. A withdrawal into it closes
        the account: positions closed, then the balance less the closing slash on slashed_theta (the locked theta)."""
        result = {"successfully_processed": True, "error_message": "", "locked_theta": locked_theta}
        if not is_closed and balance - amount >= locked_theta - 1e-9:
            return {**result, "closes_account": False, "drawdown": 0.0, "slashed_amount": 0.0,
                    "withdrawal_amount": amount, "new_balance": balance - amount}

        error_msg = self._open_positions_error(
            hotkey, f"Withdrawing {amount:.4f} theta goes into the {locked_theta:.4f} theta locked by the account "
                    f"and closes it")
        if error_msg:
            return {"successfully_processed": False, "error_message": error_msg}

        # An account closed without its elimination row has the close recorded again, never slashed again: its slash
        # was taken by the close that was cut short, or is owed through the row
        drawdown = {} if is_closed else self._flat_drawdown(hotkey)
        proportion = closing_slash_proportion(drawdown)
        intraday_pct = max(0.0, drawdown.get("intraday_drawdown_pct") or 0.0)
        # The other drawdown: from the starting balance while the static rules apply, else from the high-water mark
        other_key = "static_drawdown_pct" if drawdown.get("static_rules_apply") else "trailing_drawdown_pct"
        other_pct = max(0.0, drawdown.get(other_key) or 0.0)
        slashed_amount = min((locked_theta if slashed_theta is None else slashed_theta) * proportion, balance)
        return {**result, "closes_account": True, "drawdown": max(intraday_pct, other_pct) / 100.0,
                "intraday_drawdown_pct": intraday_pct, other_key: other_pct,
                "slash_proportion": proportion, "slashed_amount": slashed_amount,
                "withdrawal_amount": balance - slashed_amount, "new_balance": 0.0}

    def _query_owed_slash_withdrawal(self, hotkey: str, record: StandardMinerAccount, balance: float,
                                     elimination: Dict[str, Any]) -> Dict[str, Any]:
        """An eliminated account whose slash failed at the time: the share its reason takes of the locked theta, on the
        drawdown the row recorded, comes out of this withdrawal and the rest of the balance with it."""
        error_msg = self._open_positions_error(hotkey, "The account is eliminated")
        if error_msg:
            return {"successfully_processed": False, "error_message": error_msg}
        limits = self._challenge_period_client.get_drawdown_stats(hotkey) or {}
        drawdown = {"intraday_drawdown_pct": elimination.get("intraday_dd"),
                    "intraday_drawdown_threshold": limits.get("intraday_drawdown_threshold")}
        # The row's eod_dd holds the drawdown from the starting balance when the static rules applied
        if limits.get("static_rules_apply"):
            drawdown.update(static_rules_apply=True, static_drawdown_pct=elimination.get("eod_dd"),
                            static_drawdown_threshold=limits.get("static_drawdown_threshold"))
        else:
            drawdown.update(trailing_drawdown_pct=elimination.get("eod_dd"),
                            eod_drawdown_threshold=limits.get("eod_drawdown_threshold"))
        proportion = elimination_slash_proportion(
            EliminationReason(elimination["reason"]), elimination.get("elimination_drawdown_pct"), drawdown)
        slashed_amount = min(record.locked_theta * proportion, balance)
        return {"successfully_processed": True, "error_message": "", "locked_theta": record.locked_theta,
                "closes_account": False, "owed_slash": True,
                "drawdown": (elimination.get("elimination_drawdown_pct") or 0.0) / 100.0,
                "slash_proportion": proportion, "slashed_amount": slashed_amount,
                "withdrawal_amount": balance - slashed_amount, "new_balance": 0.0}

    def _close_account(self, hotkey: str, query_result: Dict[str, Any]) -> tuple[Optional[str], float]:
        """Close the account through its elimination (slash, record, account bucket, row) and return (error, the
        balance left to pay out), which is nothing unless the row says closed and slashed and the chain shows it."""
        try:
            self._elimination_client.append_elimination_row(
                hotkey=hotkey,
                reason=EliminationReason.ACCOUNT_CLOSED,
                elimination_drawdown_pct=query_result["drawdown"] * 100.0,
                intraday_drawdown_pct=query_result.get("intraday_drawdown_pct"),
                # The other drawdown the slash was measured on: from the starting balance under the static rules
                eod_drawdown_pct=query_result.get("static_drawdown_pct", query_result.get("trailing_drawdown_pct")),
                elimination_time_ms=TimeUtil.now_in_millis(),
                slash_theta=query_result["slashed_amount"],
            )
        except RPCCallTimeoutError as e:
            logger.error(f"The closing of the account of {hotkey} timed out; outcome unknown: {e}")
            return "The closing of the account is still being processed; check the account and withdraw again", 0.0
        row = self._elimination_client.get_elimination(hotkey)
        if row is None:
            return "The closing of the account was not recorded; the account stays open, withdraw again", 0.0
        if row["reason"] != EliminationReason.ACCOUNT_CLOSED.value:
            return (f"The account was eliminated ({row['reason']}) before this withdrawal closed it; "
                    f"withdraw again"), 0.0
        if not row.get("collateral_slashed", True):
            return "The closing slash is still owed; withdraw again", 0.0
        balance = self.get_miner_collateral_balance(hotkey)
        if balance is None:
            return "The account is closed but its balance could not be read; withdraw again", 0.0
        if balance > query_result["withdrawal_amount"] + 1e-9:
            return "The account is closed and its slash is still settling; withdraw again", 0.0
        return None, balance

    def _roll_back_slash(self, slashed_amount: float, miner_hotkey: str, failure: Exception) -> None:
        """A slash that ran for real is restored when the step after it failed, so a retry is not processed against an
        already-reduced balance. Non-mothership slashes are dry runs, so there is nothing to roll back."""
        if slashed_amount <= 0 or not self.is_mothership:
            return
        try:
            self.force_deposit(slashed_amount, miner_hotkey)
            logger.info(f"Rolled back {slashed_amount} Theta slash for {miner_hotkey} after a failure: {failure}")
        except Exception as rollback_error:
            self._alert(
                f"CRITICAL: failed to roll back {slashed_amount} Theta slash for {miner_hotkey} after a failure "
                f"({failure}); manual reinstatement required: {rollback_error}")

    def process_withdrawal_request(self, amount: float, miner_coldkey: str, miner_hotkey: str,
                                   close_account: bool = False) -> Dict[str, Any]:
        """
        Process a collateral withdrawal request, and slash proportionally.

        Args:
            amount (float): Amount to withdraw in theta tokens
            miner_coldkey (str): Miner's SS58 wallet coldkey address to return collateral to
            miner_hotkey (str): Miner's SS58 hotkey
            close_account (bool): The miner's consent to a withdrawal that closes an account with locked collateral

        Returns:
            Dict[str, Any]: Result of withdrawal operation
        """
        try:
            logger.info("Received withdrawal request")
            with self._account_lock(miner_hotkey):
                # Kept out of the entity's cached balance until the transfer has landed or failed
                self._entity_collateral_client.set_withdrawing_theta(miner_hotkey, amount)
                try:
                    query_result = self.query_withdrawal_request(amount, miner_hotkey)
                    if not query_result["successfully_processed"]:
                        return query_result
                    return self._withdraw(miner_coldkey, miner_hotkey, query_result, close_account)
                finally:
                    try:
                        self._entity_collateral_client.set_withdrawing_theta(miner_hotkey, 0.0)
                    except Exception as e:  # it lapses by itself; the outcome of the withdrawal stands
                        logger.error(f"The end of the withdrawal of {miner_hotkey} was not recorded: {e}")
        except Exception as e:
            error_msg = f"Withdrawal processing execution failed: {str(e)}"
            logger.error(error_msg)
            try:
                self._set_miner_account_size(miner_hotkey, TimeUtil.now_in_millis())
            except Exception as refresh_error:
                logger.error(f"Failed to refresh account size for {miner_hotkey} after withdrawal failure: {refresh_error}")
            return {
                "successfully_processed": False,
                "error_message": error_msg,
                "returned_amount": 0.0,
                "returned_to": ""
            }

    def _withdraw(self, miner_coldkey: str, miner_hotkey: str, query_result: Dict[str, Any],
                  close_account: bool = False) -> Dict[str, Any]:
        """Carry out a withdrawal the query allowed: the slash, or the elimination that closes the account, then the
        transfer. Caller holds the account's lock."""
        withdrawal_amount = query_result["withdrawal_amount"]
        slashed_amount = query_result["slashed_amount"]
        drawdown = query_result["drawdown"]
        closes_account = query_result.get("closes_account", False)

        logger.info(
            f"Processing withdrawal request from {miner_hotkey}. Current drawdown: {drawdown*100}%. {slashed_amount} Theta will be slashed. {withdrawal_amount} Theta will be withdrawn.")
        if closes_account:
            if not close_account:
                error_msg = (f"Withdrawing into the {query_result['locked_theta']:.4f} Theta locked by the account closes "
                             f"it for good, paying out {withdrawal_amount:.4f} Theta after a slash of "
                             f"{slashed_amount:.4f} Theta; send close_account true to confirm")
                logger.warning(f"{error_msg}: {miner_hotkey}")
                return {**query_result, "successfully_processed": False, "error_message": error_msg,
                        "returned_amount": 0.0, "returned_to": ""}
            if not self.running_unit_tests and not self.is_mothership:
                error_msg = "A withdrawal that closes the account is only processed by the mothership validator"
                logger.error(f"{error_msg}: {miner_hotkey}")
                return {"successfully_processed": False, "error_message": error_msg, "returned_amount": 0.0, "returned_to": ""}
            error_msg, withdrawal_amount = self._close_account(miner_hotkey, query_result)
            if error_msg:
                logger.error(f"{error_msg}: {miner_hotkey}")
                return {"successfully_processed": False, "error_message": error_msg, "returned_amount": 0.0, "returned_to": ""}
        # Taken in full or not at all, and burned only once the payout is through: until then it can be put back
        slash_op = self._new_op_id()
        slashed = slashed_amount > 0 and not closes_account and self.slash_miner_collateral(
            miner_hotkey, slashed_amount, in_full=True, op_id=slash_op, burn=False)
        if slashed_amount > 0 and not closes_account and not slashed:
            error_msg = f"The slash of {slashed_amount} Theta owed by the account failed; nothing was withdrawn"
            logger.error(f"{error_msg}: {miner_hotkey}")
            return {"successfully_processed": False, "error_message": error_msg, "returned_amount": 0.0, "returned_to": ""}

        returned_theta = 0.0
        if withdrawal_amount > 0:
            op_id = self._new_op_id()
            started = False
            owner_address = ValiUtils.get_secret("collateral_owner_address")
            owner_private_key = ValiUtils.get_secret("collateral_owner_private_key")
            vault_password = ValiUtils.get_secret("gcp_vali_pw_name")
            try:
                with self._chain_write("withdraw", miner_hotkey):
                    self._journal(op_id, "withdraw", "started", miner_hotkey, amount_theta=withdrawal_amount,
                                  coldkey=miner_coldkey, slashed_theta=slashed_amount if slashed else 0.0)
                    started = True
                    withdrawn_balance = self.collateral_manager.withdraw(
                        amount=int(withdrawal_amount * 10 ** 9),  # convert theta to rao_theta
                        source_coldkey=miner_coldkey,
                        source_hotkey=miner_hotkey,
                        vault_stake=self.wallet.hotkey.ss58_address,
                        vault_wallet=self.wallet,
                        owner_address=owner_address,
                        owner_private_key=owner_private_key,
                        wallet_password=vault_password
                    )
            except Exception as withdraw_error:
                if started:
                    self._record_failure(op_id, "withdraw", miner_hotkey, withdraw_error)
                # A closed account keeps its slash: what is left stays withdrawable as a closed account
                if slashed and isinstance(withdraw_error, PayoutUnconfirmedError):
                    self._alert(
                        f"The {slashed_amount} Theta slashed for withdrawal {op_id} of {miner_hotkey} is neither "
                        f"burned nor put back: burn it if the payout went through, else put it back too")
                elif slashed:
                    self._roll_back_slash(slashed_amount, miner_hotkey, withdraw_error)
                raise
            finally:
                del owner_address
                del owner_private_key
                del vault_password
            returned_theta = self.to_theta(withdrawn_balance.rao)
            ValidatorContractManager._last_chain_success_ms = TimeUtil.now_in_millis()
            self._journal(op_id, "withdraw", "succeeded", miner_hotkey, amount_theta=returned_theta)
        if query_result.get("owed_slash") and slashed:
            try:
                if not self._elimination_client.set_collateral_slashed(miner_hotkey, True):
                    raise RuntimeError("no elimination row")
            except Exception as e:
                logger.error(f"The slash owed by {miner_hotkey} was taken but its elimination row could not be updated: {e}")
        msg = f"Withdrawal successful: {returned_theta} Theta withdrawn for {miner_hotkey}, returned to {miner_coldkey}"
        logger.info(msg)
        # The withdrawal is on chain: a failure in the validator's own records must not report it as failed
        self._after_collateral_change(miner_hotkey, -returned_theta, "withdrawal")
        if slashed:
            self._burn_slash(miner_hotkey, slashed_amount, slash_op)
        return {
            "successfully_processed": True,
            "error_message": "",
            "returned_amount": returned_theta,
            "returned_to": miner_coldkey,
            "account_closed": closes_account,
        }

    def slash_miner_collateral_proportion(self, miner_hotkey: str, slash_proportion: float) -> bool:
        """
        Slash miner's collateral by a proportion (1.0 for 100%)
        """
        if not (0.0 <= slash_proportion <= 1.0):
            logger.error(f"Invalid collateral slash proportion: {slash_proportion}")
            return False

        current_balance_theta = self.get_miner_collateral_balance(miner_hotkey)
        if current_balance_theta is None or current_balance_theta <= 0:
            logger.info(f"No slashing available for {miner_hotkey}, balance is {current_balance_theta}")
            return False

        slash_amount = min(current_balance_theta, self.max_theta) * slash_proportion
        return self.slash_miner_collateral(miner_hotkey, slash_amount)

    def slash_miner_collateral(self, miner_hotkey: str, slash_amount: float, in_full: bool = False,
                               op_id: Optional[str] = None, burn: bool = True) -> bool:
        """
        Slash miner's collateral by a raw theta amount

        Args:
            miner_hotkey: miner hotkey to slash from
            in_full: take the whole amount or nothing (what an entity owes, which a part of it does not settle),
                instead of what the balance and max theta allow
            op_id: the caller's id for this slash, for get_slash_outcome when the call raises before it returns
            burn: burn it as well; False leaves that to the caller (_burn_slash)

        Non-mothership validators only log the slash and burn they would perform and return True,
        so callers proceed as they do on the mothership. They do so with in_full too: the balance they
        read may be what the mothership's slash left.
        """
        if op_id is None:
            return self._slash_miner_collateral(miner_hotkey, slash_amount, in_full, self._new_op_id(), burn)
        self._set_slash_outcome(op_id, self.SLASH_IN_PROGRESS)
        try:
            landed = self._slash_miner_collateral(miner_hotkey, slash_amount, in_full, op_id, burn)
        except BaseException:
            # Once sent, a slash that raised may still land
            sent = self._slash_outcome_in_memory(op_id) == self.SLASH_SENT
            self._set_slash_outcome(op_id, self.SLASH_UNKNOWN if sent else self.SLASH_NOT_LANDED)
            raise
        self._set_slash_outcome(op_id, self.SLASH_LANDED if landed else self.SLASH_NOT_LANDED)
        return landed

    # What get_slash_outcome answers. In memory a slash is in progress, then sent once it is journaled as started
    SLASH_IN_PROGRESS, SLASH_SENT = "in_progress", "sent"
    SLASH_LANDED, SLASH_NOT_LANDED, SLASH_UNKNOWN = "landed", "not_landed", "unknown"
    # The newest outcomes kept in memory; a caller asks within one entity collateral pass
    SLASH_OUTCOMES_KEPT = 10_000
    # Class-level, as the signing lock: one process slashes
    _slash_outcomes: "OrderedDict[str, str]" = OrderedDict()
    _slash_outcomes_lock = threading.Lock()

    def _set_slash_outcome(self, op_id: str, outcome: str) -> None:
        cls = ValidatorContractManager
        with cls._slash_outcomes_lock:
            cls._slash_outcomes[op_id] = outcome
            cls._slash_outcomes.move_to_end(op_id)
            while len(cls._slash_outcomes) > self.SLASH_OUTCOMES_KEPT:
                cls._slash_outcomes.popitem(last=False)

    def _slash_outcome_in_memory(self, op_id: str) -> Optional[str]:
        with ValidatorContractManager._slash_outcomes_lock:
            return ValidatorContractManager._slash_outcomes.get(op_id)

    def get_slash_outcome(self, op_id: str) -> str:
        """
        Whether the slash sent with op_id landed, for a caller whose slash_miner_collateral call raised: landed,
        not_landed, in_progress (still running, sent or not) or unknown (sent, and neither confirmed nor
        refuted; an operator compares it with the chain). An op this process has not seen is read from the
        journal, which a restart keeps: no record of it means nothing was sent.
        """
        outcome = self._slash_outcome_in_memory(op_id)
        if outcome == self.SLASH_SENT:
            return self.SLASH_IN_PROGRESS
        if outcome is not None:
            return outcome
        event = self._journal_last_event(op_id)
        if event == "succeeded":
            return self.SLASH_LANDED
        if event in (None, "failed"):
            return self.SLASH_NOT_LANDED
        return self.SLASH_UNKNOWN  # started and cut short (abandoned), critical, or the journal unreadable

    def _journal_last_event(self, op_id: str) -> Optional[str]:
        """The last event the journal, rotated files included, holds for op_id: None when it holds none, "unreadable"
        when it cannot be read."""
        path = getattr(self, "_journal_path", None)
        if not path:
            return "unreadable"
        last = None
        try:
            for file in [f"{path}.{i}" for i in range(self.JOURNAL_KEEP_ROTATED, 0, -1)] + [path]:
                if not os.path.exists(file):
                    continue
                with open(file, "r", encoding="utf-8") as f:
                    for line in f:
                        if op_id not in line:
                            continue
                        try:
                            record = json.loads(line)
                        except Exception:
                            continue
                        if record.get("op_id") == op_id:
                            last = record.get("event")
        except Exception as e:
            logger.error(f"Failed to read the collateral journal for op {op_id}: {e}")
            return "unreadable"
        return last

    def _slash_miner_collateral(self, miner_hotkey: str, slash_amount: float, in_full: bool, op_id: str,
                                burn: bool) -> bool:
        if slash_amount is None or slash_amount < 0:
            logger.error(f"Invalid collateral slash amount: {slash_amount}")
            return False

        if not self.is_mothership:
            current_balance_theta = self.get_miner_collateral_balance(miner_hotkey)
            if current_balance_theta is None or current_balance_theta <= 0:
                logger.info(f"No slashing available for {miner_hotkey}, balance is {current_balance_theta}")
                return False

            # Ensure we don't slash more than the current balance or max theta
            slash_amount = min(slash_amount, current_balance_theta, self.max_theta)
            if slash_amount <= 0:
                logger.info(f"No slashing required for {miner_hotkey} (calculated amount: {slash_amount})")
                return True

            logger.info(
                f"[DRY RUN] Non-mothership: would slash {slash_amount} Theta and burn "
                f"{slash_amount * ValiConfig.SLASH_BURN_PROPORTION} Theta from {miner_hotkey}"
            )
            return True

        # Call collateral SDK slash method
        owner_address = ValiUtils.get_secret("collateral_owner_address")
        owner_private_key = ValiUtils.get_secret("collateral_owner_private_key")
        try:
            # The lock is held through the confirmation and the burn: a slash whose receipt is still
            # unknown must not share its nonce window with the next owner transaction.
            with self._chain_write("slash", miner_hotkey):
                # The balance is read under the lock: every collateral write holds it, so nothing but this
                # slash can move the balance between this read and the _slash_landed check below. Read
                # before the lock, a deposit or withdrawal landing during the wait would make a failed
                # slash look landed (never charged) or a landed one look failed (charged again).
                current_balance_theta = self.get_miner_collateral_balance(miner_hotkey)
                if current_balance_theta is None or current_balance_theta <= 0:
                    logger.info(f"No slashing available for {miner_hotkey}, balance is {current_balance_theta}")
                    return False

                if in_full and current_balance_theta < slash_amount - 1e-6:
                    logger.error(f"{miner_hotkey} holds {current_balance_theta} Theta, less than the {slash_amount} "
                                 f"Theta it owes; nothing is slashed")
                    return False

                # Ensure we don't slash more than the current balance or max theta
                slash_amount = min(slash_amount, current_balance_theta, slash_amount if in_full else self.max_theta)
                if slash_amount <= 0:
                    logger.info(f"No slashing required for {miner_hotkey} (calculated amount: {slash_amount})")
                    return True

                logger.info(f"Processing slash of {slash_amount} Theta from {miner_hotkey} (op {op_id})")
                slash_amount_rao = int(slash_amount * 10 ** 9)
                if self._slash_outcome_in_memory(op_id) == self.SLASH_IN_PROGRESS:
                    self._set_slash_outcome(op_id, self.SLASH_SENT)
                self._journal(op_id, "slash", "started", miner_hotkey, amount_theta=slash_amount)
                try:
                    self.collateral_manager.slash(
                        address=miner_hotkey,
                        amount=slash_amount_rao,
                        owner_address=owner_address,
                        owner_private_key=owner_private_key,
                    )
                except Exception as e:
                    # The SDK raises when it cannot confirm the receipt, which includes a transaction
                    # that was broadcast and is mined later (e.g. a 429 while polling). Returning False
                    # then makes process_pending_slashes revert its marks and slash the same amount again
                    # on its next cycle. Only report failure once the balance shows the slash did not land.
                    if not self._slash_landed(miner_hotkey, current_balance_theta, slash_amount):
                        logger.error(f"Failed to execute slashing for {miner_hotkey}: {e}")
                        self._record_failure(op_id, "slash", miner_hotkey, e)
                        return False
                    logger.warning(
                        f"Slash call for {miner_hotkey} raised ({e}) but the collateral balance shows the "
                        f"{slash_amount} Theta slash executed; treating it as successful so it is not charged again"
                    )

                ValidatorContractManager._last_chain_success_ms = TimeUtil.now_in_millis()
                self._journal(op_id, "slash", "succeeded", miner_hotkey, amount_theta=slash_amount)
                logger.info(f"Successfully slashed {slash_amount} Theta from {miner_hotkey}")
                if burn:
                    self._burn_slash(miner_hotkey, slash_amount, op_id)

            return True
        except CollateralBusyError as e:
            # Nothing was sent; the caller's next cycle slashes again
            logger.error(f"Slash of {slash_amount} Theta from {miner_hotkey} not attempted: {e}")
            return False
        finally:
            del owner_address
            del owner_private_key

    def _burn_slash(self, miner_hotkey: str, slash_amount: float, slash_op: str) -> None:
        """Burn the vault's share of a slash that is on chain. Never raises: what is not burned stays in the
        slashedCollateral pool. Non-mothership slashes are dry runs, so there is nothing to burn."""
        if not self.is_mothership:
            return
        # Only burn a portion of the slash; the remainder stays in the vault stake
        burn_amount = slash_amount * ValiConfig.SLASH_BURN_PROPORTION
        burn_amount_rao = int(int(slash_amount * 10 ** 9) * ValiConfig.SLASH_BURN_PROPORTION)
        burn_op_id = self._new_op_id()
        try:
            with self._chain_write("burn", miner_hotkey):
                self._journal(burn_op_id, "burn", "started", miner_hotkey, amount_theta=burn_amount, slash_op=slash_op)
                self.collateral_manager.burn(
                    amount=burn_amount_rao,
                    vault_stake=self.wallet.hotkey.ss58_address,
                    vault_wallet=self.wallet,
                    wallet_password=ValiUtils.get_secret("gcp_vali_pw_name"),
                )
            ValidatorContractManager._last_chain_success_ms = TimeUtil.now_in_millis()
            self._journal(burn_op_id, "burn", "succeeded", miner_hotkey, amount_theta=burn_amount)
            logger.info(f"Successfully burned {burn_amount} of {slash_amount} slashed Theta for {miner_hotkey}")
        except Exception as e:
            self._record_failure(burn_op_id, "burn", miner_hotkey, e)
            logger.error(
                f"Slash succeeded but burn failed for {miner_hotkey} - "
                f"{burn_amount} Theta to burn remains in slashedCollateral pool: {e}"
            )

    # How long slash_miner_collateral waits for an unconfirmed slash to show up in the balance.
    SLASH_CONFIRM_ATTEMPTS = 5
    SLASH_CONFIRM_INTERVAL_S = 12.0

    def _slash_landed(self, miner_hotkey: str, balance_before_theta: float, slash_amount_theta: float) -> bool:
        """Re-read the balance after a slash call raised, to tell a slash that failed from one
        whose confirmation failed. Waits about one block between reads, since a transaction that
        was broadcast but not yet confirmed can still be mined."""
        tolerance = 1e-6
        for attempt in range(self.SLASH_CONFIRM_ATTEMPTS):
            if attempt:
                time.sleep(self.SLASH_CONFIRM_INTERVAL_S)
            balance_after = self.get_miner_collateral_balance(miner_hotkey)
            if balance_after is None:
                continue
            if balance_before_theta - balance_after >= slash_amount_theta - tolerance:
                return True
        return False

    def get_miner_collateral_balance(self, miner_address: str, max_retries: int = 4) -> Optional[float]:
        """
        Get a miner's current collateral balance in theta tokens.

        Args:
            miner_address (str): Miner's SS58 address
            max_retries (int): Maximum number of retry attempts

        Returns:
            Optional[float]: Balance in theta tokens, or None if error
        """
        # Return test data in unit test mode (data injection pattern from polygon_data_service.py)
        test_balance_rao = self._get_test_collateral_balance(miner_address)
        if test_balance_rao is not None:
            return self.to_theta(test_balance_rao)

        for attempt in range(max_retries):
            try:
                rao_balance = self.collateral_manager.balance_of(miner_address)
                ValidatorContractManager._last_chain_success_ms = TimeUtil.now_in_millis()
                self._note_chain_read("collateral balances", True)
                return self.to_theta(rao_balance)
            except Exception as e:
                # A 429, a timeout or a dropped connection all pass; only a bad address cannot. Callers
                # read None as "no balance to act on" (a refused withdrawal, a skipped slash), so one
                # failed read must not be the answer. Unit tests have no chain to retry against.
                if type(e) is ValueError or self.running_unit_tests or attempt >= max_retries - 1:
                    logger.error(f"Failed to get collateral balance for {miner_address}: {e}")
                    if type(e) is not ValueError:
                        self._note_chain_read("collateral balances", False, e,
                                              getattr(self.collateral_manager, "subtensor_endpoint", None))
                    return None
                wait_time = 2 ** attempt  # Exponential backoff: 1s, 2s, 4s
                logger.warning(
                    f"Could not read balance for {miner_address} ({e}), retrying in {wait_time}s... "
                    f"(attempt {attempt + 1}/{max_retries})")
                time.sleep(wait_time)
        return None

    def get_total_collateral(self) -> int:
        """Get total collateral in the contract in theta."""
        try:
            return self.collateral_manager.get_total_collateral()
        except Exception as e:
            logger.error(f"Failed to get total collateral: {e}")
            return 0

    def get_slashed_collateral(self) -> int:
        """Get total slashed collateral in theta."""
        try:
            return self.collateral_manager.get_slashed_collateral()
        except Exception as e:
            logger.error(f"Failed to get slashed collateral: {e}")
            return 0

    def _set_miner_account_size(self, hotkey: str, timestamp_ms: int | None = None, account_size: float | None = None) -> bool:
        """
        Set the account size for a miner by fetching collateral balance and updating via MinerAccountClient.

        Args:
            hotkey: Miner's hotkey (SS58 address)
            timestamp_ms: Timestamp for the record (defaults to now)
            account_size: Optional explicit account size in USD. If not provided, calculated from collateral balance.

        Returns:
            bool: True if successful, False otherwise
        """
        if account_size is None:
            # Get collateral balance outside lock (external RPC call)
            collateral_balance = self.get_miner_collateral_balance(hotkey)
            if collateral_balance is None:
                logger.warning(f"Could not retrieve collateral balance for {hotkey}")
                return False
        else:
            # Subaccount miner
            cpt = ValiConfig.std_reg_cpt(account_size)
            collateral_balance = account_size / cpt

        if account_size is None:
            account_size = min(ValiConfig.MAX_COLLATERAL_BALANCE_THETA, collateral_balance) * ValiConfig.COST_PER_THETA

        # Update account size via MinerAccountClient - returns CollateralRecord dict if successful
        collateral_record_dict = self._miner_account_client.set_miner_account_size(hotkey, collateral_balance, timestamp_ms, account_size)

        # Broadcast to other validators if mothership
        if collateral_record_dict and self.is_mothership:
            self._broadcast_collateral_record_update_to_validators(hotkey, collateral_record_dict)

        return collateral_record_dict is not None

    @staticmethod
    def min_collateral_penalty(collateral: float) -> float:
        """
        Penalize miners who do not reach the min collateral
        """
        if collateral >= ValiConfig.MIN_COLLATERAL_VALUE:
            return 1
        return 0.01

    def _broadcast_collateral_record_update_to_validators(self, hotkey: str, collateral_record_dict: dict):
        """
        Broadcast CollateralRecord synapse to other validators using shared broadcast base.

        Args:
            hotkey: Miner's hotkey
            collateral_record_dict: CollateralRecord as dict with keys:
                account_size, account_size_theta, update_time_ms, valid_date_timestamp
        """
        def create_collateral_synapse():
            """Factory function to create the CollateralRecord synapse."""
            collateral_record_data = {
                "hotkey": hotkey,
                "account_size": collateral_record_dict["account_size"],
                "account_size_theta": collateral_record_dict["account_size_theta"],
                "update_time_ms": collateral_record_dict["update_time_ms"]
            }
            return template.protocol.CollateralRecord(
                collateral_record=collateral_record_data
            )

        # Use shared broadcast method from base class
        self._broadcast_to_validators(
            synapse_factory=create_collateral_synapse,
            broadcast_name="CollateralRecord",
            context={"hotkey": hotkey}
        )

    # A coldkey's ownership of a hotkey is cached this long
    OWNERSHIP_CACHE_TTL_S = 600.0

    def _cache_ownership_time(self, cache_key) -> None:
        """When an ownership was cached (caller holds _coldkey_hotkey_cache_lock)."""
        if not hasattr(self, "_coldkey_hotkey_cache_ts"):
            self._coldkey_hotkey_cache_ts = {}
        self._coldkey_hotkey_cache_ts[cache_key] = time.time()

    def verify_coldkey_owns_hotkey(self, coldkey_ss58: str, hotkey_ss58: str) -> bool:
        """
        Verify that a coldkey owns a specific hotkey.
        Uses metagraph first (fast), falls back to subtensor query (cached).
        An owner is cached in memory for OWNERSHIP_CACHE_TTL_S; "not the owner" is held for the failure cooldown.

        Args:
            coldkey_ss58: The coldkey SS58 address
            hotkey_ss58: The hotkey SS58 address to verify ownership of

        Returns:
            bool: True if coldkey owns the hotkey, False otherwise
        """
        cache_key = (coldkey_ss58, hotkey_ss58)

        # 1. Check in-memory cache first: an owner is cached for OWNERSHIP_CACHE_TTL_S, then checked again, so a
        # coldkey swap or a hotkey registered anew is seen
        with self._coldkey_hotkey_cache_lock:
            cached_at = getattr(self, "_coldkey_hotkey_cache_ts", {})
            if cache_key in self._coldkey_hotkey_cache:
                if time.time() - cached_at.get(cache_key, time.time()) < self.OWNERSHIP_CACHE_TTL_S:
                    logger.info(f"Using cached ownership result for {hotkey_ss58}")
                    return self._coldkey_hotkey_cache[cache_key]
                self._coldkey_hotkey_cache.pop(cache_key, None)
                cached_at.pop(cache_key, None)

        # 2. Try metagraph (fast - already in memory, no blockchain query)
        try:
            neurons = self._metagraph_client.get_neurons()
            for neuron in neurons:
                if neuron.hotkey == hotkey_ss58 and neuron.coldkey == coldkey_ss58:
                    # Cache the result
                    with self._coldkey_hotkey_cache_lock:
                        self._coldkey_hotkey_cache[cache_key] = True
                        self._cache_ownership_time(cache_key)
                    logger.info(f"Verified ownership via metagraph for {coldkey_ss58} and {hotkey_ss58}")
                    return True
        except Exception as e:
            logger.warning(f"Failed to check metagraph for {hotkey_ss58}: {e}")

        # 3. Fallback to subtensor for non-registered hotkeys — bounded (see __init__).
        with self._coldkey_hotkey_cache_lock:
            failed_at = self._ownership_failure_ts.get(cache_key, 0.0)
            in_cooldown = time.time() - failed_at < self.OWNERSHIP_FAILURE_COOLDOWN_S
        if in_cooldown:
            logger.warning(
                f"Ownership query for {hotkey_ss58} in failure cooldown; refusing without chain query")
            return False

        try:
            logger.info(f"Hotkey {hotkey_ss58} not in metagraph, querying subtensor")
            future = self._ownership_query_executor.submit(self._query_owner_on_chain, hotkey_ss58)
            coldkey_owner = future.result(timeout=self.OWNERSHIP_QUERY_TIMEOUT_S)
            is_owner = coldkey_owner == coldkey_ss58

            # Only ownership is cached for good. A hotkey not owned yet may be registered a moment later (an opening
            # posted while its registration lands), so "no" is held only for the failure cooldown, then asked again
            with self._coldkey_hotkey_cache_lock:
                if is_owner:
                    self._coldkey_hotkey_cache[cache_key] = True
                    self._cache_ownership_time(cache_key)
                    self._ownership_failure_ts.pop(cache_key, None)
                else:
                    self._ownership_failure_ts[cache_key] = time.time()

            logger.info(f"Verified ownership via subtensor for {coldkey_ss58} and {hotkey_ss58}")
            return is_owner
        except FuturesTimeoutError:
            # cancel() only prevents QUEUED work from starting; a query that is
            # already running keeps its worker parked until the chain call
            # returns or the socket dies. The timeout is client-side only —
            # it frees THIS caller, it does not abort the chain request.
            future.cancel()
            logger.error(
                f"Ownership query for {hotkey_ss58} exceeded {self.OWNERSHIP_QUERY_TIMEOUT_S}s; "
                f"failing closed with {self.OWNERSHIP_FAILURE_COOLDOWN_S}s cooldown")
            with self._coldkey_hotkey_cache_lock:
                self._ownership_failure_ts[cache_key] = time.time()
            return False
        except Exception as e:
            logger.error(f"Error verifying coldkey-hotkey ownership: {e}")
            with self._coldkey_hotkey_cache_lock:
                self._ownership_failure_ts[cache_key] = time.time()
            return False

    def _query_owner_on_chain(self, hotkey_ss58: str):
        """Blocking chain query; runs on the bounded ownership executor, on a connection of its own.
        The SDK's websocket belongs to the signing lock: a query sharing it from this thread could
        read a collateral transaction's reply, and one abandoned at its timeout would leave the
        socket mid-request for the next deposit."""
        subtensor_api = self._open_ownership_subtensor()
        try:
            return subtensor_api.queries.query_subtensor("Owner", [hotkey_ss58])
        finally:
            try:
                subtensor_api.close()
            except Exception:
                pass

    def _open_ownership_subtensor(self):
        from bittensor.extras.subtensor_api import SubtensorApi
        endpoint = (getattr(self.collateral_manager, "subtensor_endpoint", None)
                    or self._collateral_network.subtensor_network)
        return SubtensorApi(network=endpoint)

    def shutdown_ownership_executor(self):
        """Release the bounded ownership executor (operator/teardown hook).

        In production this manager lives inside the ContractServer process,
        which the orchestrator terminates with the process — a parked worker's
        chain socket dies with it, so leaked-thread warnings at clean interpreter
        exit are not a practical concern. This hook exists for explicit
        teardown paths and tests.
        """
        self._ownership_query_executor.shutdown(wait=False, cancel_futures=True)

    # ==================== Test Data Injection Methods ====================

    def set_test_tiers_start_ms(self, start_ms: Optional[int], use_config: bool = False) -> None:
        """Test-only: open on the drawdown tiers' rules from start_ms (None = never), whatever the configured start,
        so a test does not change behavior once the real start passes; use_config goes back to the configured start.
        Only works when running_unit_tests=True."""
        if not self.running_unit_tests:
            raise RuntimeError("set_test_tiers_start_ms can only be used in unit test mode")
        self._test_tiers_start = None if use_config else (start_ms,)

    def set_test_burn_start_ms(self, start_ms: Optional[int], use_config: bool = False) -> None:
        """Test-only: burn the collateral of openings from start_ms (None = never), whatever the configured start, so a
        test does not change behavior once the real start passes; use_config goes back to the configured start.
        Only works when running_unit_tests=True."""
        if not self.running_unit_tests:
            raise RuntimeError("set_test_burn_start_ms can only be used in unit test mode")
        self._test_burn_start = None if use_config else (start_ms,)

    def set_test_collateral_balance(self, miner_hotkey: str, balance_rao: int) -> None:
        """
        Test-only method to inject collateral balances for specific miners.
        Only works when running_unit_tests=True for safety.

        This follows the same pattern as polygon_data_service.py's set_test_price_source().
        Allows tests to inject mock collateral balances without making blockchain calls.

        Args:
            miner_hotkey: Miner's hotkey (SS58 address)
            balance_rao: Collateral balance in rao units (int)
        """
        if not self.running_unit_tests:
            raise RuntimeError("set_test_collateral_balance can only be used in unit test mode")

        # Acquire lock to prevent concurrent modifications (race condition fix)
        with self._test_balances_lock:
            self._test_collateral_balances[miner_hotkey] = balance_rao
        with self._quote_balance_cache_lock:  # a quote reads the injected balance, not one cached before it
            self._quote_balance_cache.pop(miner_hotkey, None)

    def queue_test_collateral_balance(self, miner_hotkey: str, balance_rao: int) -> None:
        """
        Test-only method to queue a collateral balance for a miner.
        Multiple balances can be queued and will be consumed in FIFO order.
        Only works when running_unit_tests=True for safety.

        This is useful for race condition tests where multiple concurrent operations
        need different balances for the same miner.

        Args:
            miner_hotkey: Miner's hotkey (SS58 address)
            balance_rao: Collateral balance in rao units (int) to add to queue
        """
        if not self.running_unit_tests:
            raise RuntimeError("queue_test_collateral_balance can only be used in unit test mode")

        # Acquire lock to prevent concurrent modifications (race condition fix)
        with self._test_balances_lock:
            if miner_hotkey not in self._test_collateral_balance_queues:
                self._test_collateral_balance_queues[miner_hotkey] = []
            self._test_collateral_balance_queues[miner_hotkey].append(balance_rao)
        with self._quote_balance_cache_lock:  # a quote reads the queued balance, not one cached before it
            self._quote_balance_cache.pop(miner_hotkey, None)

    def clear_test_collateral_balances(self) -> None:
        """Clear all test collateral balances and queues (for test isolation)."""
        if not self.running_unit_tests:
            return

        # Acquire lock to prevent concurrent access (race condition fix)
        with self._test_balances_lock:
            self._test_collateral_balances.clear()
            self._test_collateral_balance_queues.clear()
        with self._quote_balance_cache_lock:
            self._quote_balance_cache.clear()

    def _get_test_collateral_balance(self, miner_hotkey: str) -> Optional[int]:
        """
        Helper method to get test collateral balance for a miner.
        Returns None if not in unit test mode or if no test balance registered.

        Checks the queue first (for race condition tests), then falls back to direct balance.

        Args:
            miner_hotkey: Miner's hotkey (SS58 address)

        Returns:
            Balance in rao (int) if in test mode and registered, None otherwise
        """
        if not self.running_unit_tests:
            return None

        # Acquire lock to prevent concurrent access (race condition fix)
        with self._test_balances_lock:
            # Check if there's a queued balance (for race condition tests)
            if miner_hotkey in self._test_collateral_balance_queues:
                queue = self._test_collateral_balance_queues[miner_hotkey]
                if queue:
                    # Pop from front of queue (FIFO)
                    return queue.pop(0)

            # Fall back to direct balance lookup
            return self._test_collateral_balances.get(miner_hotkey)
