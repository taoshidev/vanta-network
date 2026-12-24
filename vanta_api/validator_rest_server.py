import hashlib
import math
import re
import secrets
import threading
from string import hexdigits

from typing import Dict, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

from flask import jsonify, request, Response, send_file, make_response
from http import HTTPStatus
import os
import time
import json
from multiprocessing import current_process
import gzip
import traceback
from bittensor_wallet import Keypair
from scalecodec.utils.ss58 import ss58_encode

from entity_management.entity_client import EntityClient
from time_util.time_util import MS_IN_24_HOURS, TimeUtil
from entity_management.entity_utils import create_subaccount_dashboard
from entity_management.entity_utils import is_synthetic_hotkey, parse_synthetic_hotkey, pro_account_size_error, subaccount_creation_error
from vali_objects.miner_account.display_name import normalize_display_name
from shared_objects.rpc.common_data_client import CommonDataClient
from shared_objects.rpc.metagraph_client import MetagraphClient
from shared_objects.rpc.rpc_server_base import RPCServerBase
from shared_objects.subtensor_ops.subtensor_ops_client import SubtensorOpsClient
from shared_objects.locks.position_lock_client import PositionLockClient
from vali_objects.challenge_period.challengeperiod_client import ChallengePeriodClient
from vali_objects.contract.contract_client import ContractClient
from vali_objects.contract.miner_burn import normalize_tx_hash
from vali_objects.miner_account.standard_miner import highest_quoted_collateral_pct, is_valid_confirmed_collateral_pct
from vali_objects.data_export.core_outputs_client import CoreOutputsClient
from vali_objects.enums.miner_bucket_enum import EXISTING_RULES_BUCKETS, MinerBucket
from vali_objects.enums.order_type_enum import OrderType
from vali_objects.hl_funding.hl_funding_rate_client import HLFundingRateClient
from vali_objects.miner_account.account_size_lock import AccountSizeLock
from vali_objects.miner_account.account_snapshot import DEFAULT_SNAPSHOT_LIMIT, MAX_SNAPSHOT_LIMIT, read_last_n
from vali_objects.miner_account.miner_account_client import MinerAccountClient
from vali_objects.miner_account.standard_miner import StandardMinerAccount
from vali_objects.plagiarism.plagiarism_client import PlagiarismClient
from vali_objects.position_management.position_manager_client import PositionManagerClient
from vali_objects.price_fetcher.live_price_client import LivePriceFetcherClient
from vali_objects.scoring.weight_calculator_client import WeightCalculatorClient
from vali_objects.statistics.miner_statistics_client import MinerStatisticsClient
from vali_objects.utils.asset_selection.asset_selection_client import AssetSelectionClient
from vali_objects.utils.elimination.elimination_client import EliminationClient
from vali_objects.utils.entity_collateral.entity_collateral_client import EntityCollateralClient
from vali_objects.utils.limit_order.limit_order_client import LimitOrderClient
from vali_objects.utils.leverage_utils import (
    build_correlated_exposure_report,
    get_all_correlation_group_limits,
    get_correlation_legs,
    get_grandfathered_class_leverage,
    get_grandfathered_portfolio_leverage,
    get_grandfathered_positional_leverage,
    get_grandfathered_tier_key,
    get_legacy_leverage_tier,
    get_legacy_tier_positional_leverage,
    get_max_position_leverage,
    get_per_class_leverage_cap,
    get_pro_positional_leverage,
    get_standard_positional_leverage,
)
from vali_objects.utils.market_order.market_order_client import MarketOrderClient
from vali_objects.utils.mdd_checker.mdd_checker_client import MDDCheckerClient
from vali_objects.utils.limit_order.order_utils import OrderSize, convert_order_sizes
from vali_objects.miner_account.miner_account_manager import MinerAccountManager, CollateralRecord
from vali_objects.utils.vali_bkp_utils import CustomEncoder
from vali_objects.utils.vali_bkp_utils import ValiBkpUtils
from vali_objects.vali_config import ValiConfig, RPCConnectionMode, TradePairCategory, TradePair
from vanta_cli.src.config import VANTA_CLI_VERSION
from vali_objects.enums.miner_asset_class_enum import MinerAssetClass
from vali_objects.vali_dataclasses.ledger.debt.debt_ledger_client import DebtLedgerClient
from vali_objects.vali_dataclasses.ledger.perf.perf_ledger_client import PerfLedgerClient
from vali_objects.enums.elimination_reason_enum import EliminationReason
from vali_objects.enums.order_source_enum import OrderSource
from vali_objects.enums.drawdown_criteria_enum import DrawdownCriteria
from vali_objects.enums.entity_role_enum import EntityRole
from vali_objects.exceptions.signal_exception import SignalException
from vali_objects.vali_dataclasses.fee_event import FeeType
from vali_objects.vali_dataclasses.order import Order
from vanta_api.base_rest_server import BaseRestServer
from vanta_api.nonce_manager import NonceManager
import logging
from shared_objects.log import logger


def _read_build() -> dict:
    """The code this process runs, read once as it starts: the git commit and meta/meta.json's subnet_version, so a
    client can tell which build answered (GET /api/health). None for what cannot be read."""
    import subprocess
    build = {"commit": None, "subnet_version": None}
    try:
        build["commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ValiConfig.BASE_DIR, capture_output=True,
                                         text=True, timeout=5).stdout.strip() or None
    except Exception:
        pass
    try:
        with open(os.path.join(ValiConfig.BASE_DIR, "meta", "meta.json")) as f:
            build["subnet_version"] = json.load(f).get("subnet_version")
    except Exception:
        pass
    return build


BUILD = _read_build()


# current_equity and current_balance are recomputed from the account on every refresh, so they are
# not settable. The manager enforces the rules between the settable fields.
SETTABLE_DRAWDOWN_FIELDS = ('daily_open_equity', 'daily_open_balance', 'eod_hwm', 'last_eod_equity', 'last_eod_checked_ms')


class ValidatorRestServer(BaseRestServer, RPCServerBase):
    """Handles REST API requests with Flask and Waitress.

    Multiple inheritance:
    - BaseRestServer: Provides Flask app, metrics tracking, error handlers
    - RPCServerBase: Provides RPC server lifecycle management for health checks/control

    The server runs TWO servers:
    - Flask HTTP server on port 48888 (REST API) - from BaseRestServer
    - RPC server on port 50022 (health checks, control, monitoring) - from RPCServerBase
    """

    service_name = ValiConfig.RPC_REST_SERVER_SERVICE_NAME
    service_port = ValiConfig.RPC_REST_SERVER_PORT

    # Serializes issuing entity API keys (read api_keys.json, add a key, write it back), so concurrent requests for
    # one entity, from /entity/register and /request-api-key, get the same key rather than each writing its own
    _entity_api_key_lock = threading.Lock()

    def __init__(self, api_keys_file, refresh_interval=15,
                 metrics_interval_minutes=5, running_unit_tests=False,
                 connection_mode:RPCConnectionMode = RPCConnectionMode.RPC,
                 start_server=True, flask_host=None, flask_port=None,
                 is_mainnet=True, netuid=None, **kwargs):
        """Initialize the REST server with API key handling and routing.

        Uses multiple inheritance pattern:
        - BaseRestServer handles Flask app, metrics, error handlers, API keys
        - RPCServerBase handles RPC health monitoring server

        Note: Creates own clients internally via _initialize_clients():
        - PositionManagerClient
        - AssetSelectionClient
        - LimitOrderClient
        - ContractClient
        - CoreOutputsClient
        - StatisticsOutputsClient
        - DebtLedgerClient
        - PerfLedgerClient
        - EntityClient

        The server runs on configurable endpoints (defaults from ValiConfig):
        - Flask HTTP: flask_host:flask_port (default: ValiConfig.REST_API_HOST:REST_API_PORT)
        - RPC health: ValiConfig.RPC_REST_SERVER_PORT (50022)

        Args:
            api_keys_file: Path to the JSON file containing API keys
            refresh_interval: How often to check for API key changes (seconds)
            metrics_interval_minutes: How often to log API metrics (minutes)
            running_unit_tests: Whether running in unit test mode
            connection_mode: RPC or LOCAL mode
            start_server: Whether to start servers immediately
            flask_host: Host for Flask HTTP server
            flask_port: Port for Flask HTTP server
            netuid: The subnet this validator serves. Defaults to 8 on mainnet and 116 otherwise. Coldkey-signed
                entity requests must name its network: finney for netuid 8, test otherwise
        """
        # Store validator-specific config before initializing base classes
        self.running_unit_tests = running_unit_tests
        self.is_mainnet = is_mainnet
        self.netuid = netuid if netuid is not None else (8 if is_mainnet else 116)
        self.network = "finney" if self.netuid == 8 else "test"
        self.nonce_manager = NonceManager()
        # Openings bound to the miner's own burns: valid longer and across a restart, since replaying one is harmless
        # hotkey -> the newest signed timestamp of an opening bound to burns seen for it: an older one is refused, so a
        # trader's newer opening replaces one it abandoned (in memory: a restart forgets it)
        self._burn_open_newest: Dict[str, int] = {}
        self._burn_open_newest_lock = threading.Lock()
        self.burn_open_nonce_manager = NonceManager(ttl_ms=ValiConfig.STANDARD_MINER_BURN_OPEN_TTL_MS,
                                                    refuse_signed_before_start=False)
        self.market_order_client = MarketOrderClient()
        self.data_path = ValiConfig.BASE_DIR

        # Store connection_mode for use in _initialize_clients
        self._connection_mode = connection_mode

        print("[REST-INIT] Initializing VantaRestServer with multiple inheritance...")

        # Initialize BaseRestServer first (Flask, metrics, error handlers)
        # This will call _initialize_clients() and _register_routes()
        print("[REST-INIT] Initializing BaseRestServer (Flask)...")
        BaseRestServer.__init__(
            self,
            api_keys_file=api_keys_file,
            service_name=self.service_name,
            refresh_interval=refresh_interval,
            metrics_interval_minutes=metrics_interval_minutes,
            flask_host=flask_host if flask_host is not None else ValiConfig.REST_API_HOST,
            flask_port=flask_port if flask_port is not None else ValiConfig.REST_API_PORT,
            allow_legacy_api_keys=False,
            # Pass connection_mode and running_unit_tests to _initialize_clients via kwargs
            connection_mode=connection_mode,
            running_unit_tests=running_unit_tests
        )
        print("[REST-INIT] BaseRestServer initialized ✓")

        # Initialize RPCServerBase (health monitoring)
        print("[REST-INIT] Initializing RPCServerBase (health monitoring)...")
        RPCServerBase.__init__(
            self,
            service_name=self.service_name,
            port=self.service_port,
            connection_mode=connection_mode,
            start_server=start_server,
            start_daemon=False,  # Flask runs in background thread, no daemon needed
            **kwargs
        )
        print(f"[REST-INIT] RPCServerBase initialized on port {self.service_port} ✓")

        print(f"[{current_process().name}] VantaRestServer initialized with {len(self.accessible_api_keys)} API keys")
        print(f"[{current_process().name}] Flask HTTP server running on {self.flask_host}:{self.flask_port}")
        print(f"[{current_process().name}] RPC health server running on port {self.service_port}")

    # ============================================================================
    # ABSTRACT METHOD IMPLEMENTATIONS (from BaseRestServer)
    # ============================================================================

    def _initialize_clients(self, connection_mode=RPCConnectionMode.RPC, running_unit_tests=False, **kwargs):
        self._position_client = PositionManagerClient(connection_mode=connection_mode)
        self._debt_ledger_client = DebtLedgerClient(connection_mode=connection_mode)
        self._perf_ledger_client = PerfLedgerClient(connection_mode=connection_mode)
        self._asset_selection_client = AssetSelectionClient(connection_mode=connection_mode)
        self._limit_order_client = LimitOrderClient(connection_mode=connection_mode)
        self._contract_client = ContractClient(connection_mode=connection_mode)
        self._miner_account_client = MinerAccountClient(connection_mode=connection_mode)
        # connect_immediately=False: CoreOutputsClient defaults to eager-connect with 60 retries,
        # which makes REST construction CRASH if core is not yet up (fine in-core where state servers
        # start first, but fatal for the standalone/extracted app where startup order isn't guaranteed).
        # Lazy-connect matches the other 10 lazy-by-default clients (MinerStatisticsClient below needs
        # the same override — it is the only other eager one): boot immediately, connect on first use,
        # tolerate core being slow/absent. Readiness is surfaced by the entrypoint's watchdog + Slack alert.
        self._core_outputs_client = CoreOutputsClient(connection_mode=connection_mode, connect_immediately=False)
        # connect_immediately=False: like CoreOutputsClient above, MinerStatisticsClient defaults to
        # eager-connect with 60 retries — a second construction-time block/crash if core isn't up.
        # Lazy for the standalone/extracted app; connects on first use.
        self._statistics_client = MinerStatisticsClient(connection_mode=connection_mode, connect_immediately=False)
        self._entity_client = EntityClient(
            connection_mode=connection_mode,
            running_unit_tests=running_unit_tests
        )
        self._challenge_period_client = ChallengePeriodClient(
            connection_mode=connection_mode,
            running_unit_tests=running_unit_tests
        )
        self._elimination_client = EliminationClient(
            connection_mode=connection_mode,
            connect_immediately=False,
            running_unit_tests=running_unit_tests
        )

        # Clients for RPC services this REST server doesn't otherwise call directly.
        # Only used by /api/health/rpc, so they're created lazily (connect_immediately=False)
        # to avoid blocking REST server startup on services that may not be up yet.
        self._common_data_client = CommonDataClient(connect_immediately=False, connection_mode=connection_mode)
        self._metagraph_client = MetagraphClient(connect_immediately=False, connection_mode=connection_mode)
        self._subtensor_ops_client = SubtensorOpsClient(running_unit_tests=running_unit_tests, connect_immediately=False)
        self._position_lock_client = PositionLockClient()
        self._plagiarism_client = PlagiarismClient(connection_mode=connection_mode, connect_immediately=False)
        self._live_price_client = LivePriceFetcherClient(connection_mode=connection_mode)
        self._mdd_checker_client = MDDCheckerClient(connect_immediately=False, connection_mode=connection_mode)
        self._weight_calculator_client = WeightCalculatorClient(connect_immediately=False)
        self._entity_collateral_client = EntityCollateralClient(connect_immediately=False, connection_mode=connection_mode)
        self._hl_funding_client = HLFundingRateClient(connect_immediately=False, connection_mode=connection_mode)

        # Aggregate map of all RPC services for the /api/health/rpc fan-out check.
        self._rpc_health_clients = {
            'position_manager': self._position_client,
            'debt_ledger': self._debt_ledger_client,
            'perf_ledger': self._perf_ledger_client,
            'asset_selection': self._asset_selection_client,
            'limit_order': self._limit_order_client,
            'contract': self._contract_client,
            'miner_account': self._miner_account_client,
            'core_outputs': self._core_outputs_client,
            'miner_statistics': self._statistics_client,
            'entity': self._entity_client,
            'challenge_period': self._challenge_period_client,
            'elimination': self._elimination_client,
            'market_order': self.market_order_client,
            'common_data': self._common_data_client,
            'metagraph': self._metagraph_client,
            'subtensor_ops': self._subtensor_ops_client,
            'position_lock': self._position_lock_client,
            'plagiarism': self._plagiarism_client,
            'live_price_fetcher': self._live_price_client,
            'mdd_checker': self._mdd_checker_client,
            'weight_calculator': self._weight_calculator_client,
            'entity_collateral': self._entity_collateral_client,
            'hl_funding': self._hl_funding_client,
        }

    # ============================================================================
    # LIFECYCLE MANAGEMENT (multiple inheritance coordination)
    # ============================================================================

    def shutdown(self):
        """
        Override shutdown to coordinate both parent classes.

        Shuts down both Flask server (BaseRestServer) and RPC server (RPCServerBase).
        """
        logger.info(f"{self.service_name} shutting down...")
        # Stop Flask server (from BaseRestServer)
        BaseRestServer.shutdown(self)
        # Stop RPC server and daemon (from RPCServerBase)
        RPCServerBase.shutdown(self)
        logger.info(f"{self.service_name} shutdown complete")

    # ============================================================================
    # POSITION MANAGER ACCESS (forward compatibility - creates own client)
    # ============================================================================

    @property
    def position_manager(self):
        """Get position manager client."""
        return self._position_client

    @property
    def contract_manager(self):
        """Get contract client (forward compatibility - created internally)."""
        return self._contract_client

    # ============================================================================
    # RPCServerBase REQUIRED METHODS
    # ============================================================================

    def run_daemon_iteration(self) -> None:
        """
        Single iteration of daemon work.

        Note: PTNRestServer doesn't need a daemon loop - all work is done
        in Flask request handlers. This is a no-op.
        """
        pass

    def _jsonify_with_custom_encoder(self, data, status_code=200):
        """
        Create a JSON response using CustomEncoder to handle BaseModel objects.

        Args:
            data: The data to jsonify
            status_code: HTTP status code (default 200)

        Returns:
            Flask Response object with proper JSON serialization
        """
        json_str = json.dumps(data, cls=CustomEncoder)
        response = Response(json_str, content_type='application/json')
        response.status_code = status_code
        return response

    def _register_routes(self):
        """Register all API routes."""
        print("[REST-INIT] Registering validator endpoints...")

        # Health check
        self.app.route("/api/health", methods=["GET"])(self.health_endpoint)
        self.app.route("/api/health/rpc", methods=["GET"])(self.rpc_health_endpoint)

        # Miner position endpoints
        self.app.route("/miner-positions", methods=["GET"])(self.get_miner_positions)
        self.app.route("/miner-positions/<minerid>", methods=["GET"])(self.get_miner_positions_single)
        self.app.route("/miner-hotkeys", methods=["GET"])(self.get_miner_hotkeys)
        self.app.route("/miner/<hotkey>", methods=["GET"])(self.get_miner_dashboard)

        # Ledger endpoints
        self.app.route("/emissions-ledger/<minerid>", methods=["GET"])(self.get_emissions_ledger)
        self.app.route("/debt-ledger/<minerid>", methods=["GET"])(self.get_miner_debt_ledger)
        self.app.route("/perf-ledger/<minerid>", methods=["GET"])(self.get_perf_ledger)
        self.app.route("/account-snapshots/<minerid>", methods=["GET"])(self.get_account_snapshots)
        self.app.route("/debt-ledger", methods=["GET"])(self.get_debt_ledger)
        self.app.route("/penalty-ledger/<minerid>", methods=["GET"])(self.get_penalty_ledger)

        # Statistics endpoints
        self.app.route("/validator-checkpoint", methods=["GET"])(self.get_validator_checkpoint)
        self.app.route("/statistics", methods=["GET"])(self.get_validator_checkpoint_statistics)
        self.app.route("/statistics/<minerid>/", methods=["GET"])(self.get_validator_checkpoint_statistics_unique)
        self.app.route("/eliminations", methods=["GET"])(self.get_eliminations)
        self.app.route("/challenge-period/<minerid>", methods=["GET"])(self.get_challenge_period)

        # Trading endpoints
        self.app.route("/limit-orders/<minerid>", methods=["GET"])(self.get_limit_orders_unique)
        self.app.route("/orders/<minerid>", methods=["GET"])(self.get_orders_for_miner)
        self.app.route("/trade-pairs", methods=["GET"])(self.get_allowed_trade_pairs)
        self.app.route("/asset-selection", methods=["POST"])(self.asset_selection)
        self.app.route("/asset-selection/update/", methods=["POST"])(self.update_asset_selection)
        self.app.route("/account/open", methods=["POST"])(self.open_account)
        self.app.route("/account/quote/<hotkey>", methods=["GET"])(self.quote_account_opening)
        self.app.route("/account/status/<hotkey>", methods=["GET"])(self.account_status)
        self.app.route("/account/close", methods=["POST"])(self.close_account)
        self.app.route("/profile", methods=["POST"])(self.update_profile)
        self.app.route("/miner-selections", methods=["GET"])(self.get_miner_selections)

        # Account management endpoints
        self.app.route("/admin/rebuild-account/<hotkey>", methods=["POST"])(self.rebuild_miner_account)
        self.app.route("/wipe/<hotkey>", methods=["POST"])(self.wipe_hotkey)
        self.app.route("/admin/<hotkey>/positions/<position_uuid>", methods=["DELETE"])(self.delete_position)
        self.app.route("/admin/<hotkey>/positions/<position_uuid>", methods=["PATCH"])(self.patch_position)
        self.app.route("/admin/revert-elimination/<hotkey>", methods=["POST"])(self.revert_elimination)
        self.app.route("/admin/unseal-week/<hotkey>", methods=["POST"])(self.unseal_week)
        self.app.route("/admin/settled-segment/<hotkey>", methods=["GET"])(self.get_settled_segments)
        self.app.route("/admin/settled-segment/<hotkey>", methods=["POST"])(self.correct_settled_segment)
        self.app.route("/admin/eliminate/<hotkey>", methods=["POST"])(self.eliminate_hotkey)
        self.app.route("/admin/entity-whitelist", methods=["GET"])(self.get_entity_whitelist)
        self.app.route("/admin/entity-whitelist", methods=["POST"])(self.set_entity_whitelist_entry)
        self.app.route("/admin/entity-whitelist/<hotkey>", methods=["DELETE"])(self.remove_entity_whitelist_entry)
        self.app.route("/admin/entity-blacklist", methods=["GET"])(self.get_pem_blacklist)
        self.app.route("/admin/entity-blacklist", methods=["POST"])(self.set_pem_blacklisted)
        self.app.route("/admin/entity-blacklist/<hotkey>", methods=["DELETE"])(self.remove_pem_blacklisted)
        self.app.route("/admin/reset/<hotkey>", methods=["POST"])(self.reset_hotkey)
        self.app.route("/admin/force-deposit/<hotkey>", methods=["POST"])(self.force_deposit)
        self.app.route("/admin/refresh-account-size/<hotkey>", methods=["POST"])(self.refresh_account_size)
        self.app.route("/admin/reset-snapshot/<hotkey>", methods=["POST"])(self.reset_account_snapshot)
        self.app.route("/admin/account-size/<hotkey>", methods=["POST"])(self.set_account_size)
        self.app.route("/admin/drawdown-criteria", methods=["POST"])(self.update_drawdown_criteria)
        self.app.route("/admin/drawdown-stats/<hotkey>", methods=["POST"])(self.set_miner_drawdown_stats)
        self.app.route("/admin/speed-bump/<hotkey>", methods=["POST"])(self.set_speed_bump)

        # Collateral endpoints
        self.app.route("/collateral/deposit", methods=["POST"])(self.deposit_collateral)
        self.app.route("/collateral/query-withdraw", methods=["POST"])(self.query_withdraw_collateral)
        self.app.route("/collateral/withdraw", methods=["POST"])(self.withdraw_collateral)
        self.app.route("/collateral/", methods=["GET"])(self.get_all_collateral_data)
        self.app.route("/collateral/balance/<miner_address>", methods=["GET"])(self.get_collateral_balance)

        # Entity management endpoints
        self.app.route("/entity/register", methods=["POST"])(self.register_entity)
        self.app.route("/request-api-key", methods=["POST"])(self.request_entity_api_key)
        self.app.route("/entity/create-subaccount", methods=["POST"])(self.create_subaccount)
        self.app.route("/entity/create-hl-subaccount", methods=["POST"])(self.create_subaccount)
        self.app.route("/entity/<entity_hotkey>", methods=["GET"])(self.get_entity)
        self.app.route("/entity/<entity_hotkey>/traders", methods=["GET"])(self.get_pem_traders)
        self.app.route("/entity/<entity_hotkey>/splits", methods=["GET"])(self.get_pem_splits)
        self.app.route("/entities", methods=["GET"])(self.get_all_entities)
        self.app.route("/entity/subaccount/eliminate", methods=["POST"])(self.eliminate_subaccount)
        self.app.route("/entity/subaccount/leverage-tier", methods=["POST"])(self.update_subaccount_leverage_tier)
        self.app.route("/entity/subaccount/promote", methods=["POST"])(self.promote_subaccount)
        self.app.route("/entity/subaccount/<synthetic_hotkey>", methods=["GET"])(self.get_subaccount_dashboard)
        self.app.route("/v2/entity/subaccount/<synthetic_hotkey>", methods=["GET"])(self.v2_get_subaccount_dashboard)
        self.app.route("/entity/subaccount/payout", methods=["POST"])(self.calculate_subaccount_payout)
        self.app.route("/entity/set-endpoint", methods=["POST"])(self.set_entity_endpoint)
        self.app.route("/entity/close", methods=["POST"])(self.close_permissionless_entity_miner)
        self.app.route("/entity/endpoint", methods=["GET"])(self.get_entity_endpoint)

        # Public HL trader lookup (no auth required)
        self.app.route("/hl-traders/<hl_address>", methods=["GET"])(self.get_hl_trader)
        self.app.route("/hl-traders/<hl_address>/limits", methods=["GET"])(self.get_hl_trader_limits)
        self.app.route("/subaccounts/<synthetic_hotkey>/limits", methods=["GET"])(self.get_subaccount_limits)

        # Public HL leaderboard (no auth required)
        self.app.route("/hl-leaderboard", methods=["GET"])(self.get_hl_leaderboard)

        print("[REST-INIT] Validator endpoints registered ✓")

    # ============================================================================
    # MINER POSITION ENDPOINTS
    # ============================================================================

    def _get_access_error_response(
        self,
        tier_required: int = ValiConfig.SUBACCOUNT_SUBSCRIPTION_TIER,
        entity_management_required: bool = True,
    ):
        api_key = self._get_api_key_safe()
        if not self.is_valid_api_key(api_key):
            return jsonify({"error": "Unauthorized access"}), HTTPStatus.UNAUTHORIZED

        if not self.can_access_tier(api_key, tier_required):
            return jsonify({"error": f"Your API key does not have access to tier {tier_required} data"}), HTTPStatus.FORBIDDEN

        if entity_management_required:
            if not self._entity_client:
                return jsonify({"error": "Entity management not available"}), HTTPStatus.SERVICE_UNAVAILABLE

        return None

    def _authorize_hotkey_read(self, hotkey: str, tier_required: int = 0):
        """
        Decide whether the caller may read one hotkey's data (a miner, an entity or a subaccount).

        Two credentials are accepted, both as request headers; either one is enough:

        1. An API key (Authorization). An admin key (ValiConfig.ADMIN_API_TIER) reads every hotkey, live.
           Below that, a key whose alias is a registered entity hotkey reads only that entity and its
           subaccounts, live, whatever its tier (and, for a permissionless entity miner, its traders: below). Any other key reads every hotkey at its tier, as
           before: tier_required to be let in, tier 100 for the live view.
        2. A signature: Vanta-Hotkey (the signer's ss58), Vanta-Timestamp (ms) and Vanta-Signature
           (hex), the signer's sr25519 signature over "{METHOD}|{path}|{timestamp}", within
           ValiConfig.HOTKEY_READ_SIGNATURE_WINDOW_MS of now. The signer must be the hotkey itself or the
           entity whose subaccount it is. A signed read is live.

        A permissionless entity miner (its key or its signature) also reads its traders: a hotkey (not a subaccount)
        that named it as its referral at opening, or has an order it relayed among its positions, live or archived.
        Checked only when nothing else lets the caller in; an error in the check refuses.

        Returns (error_response, live_access): error_response is None when the read is allowed, else the
        (body, status) to return; live_access says whether the caller gets live data rather than its key
        tier's delayed file. With neither credential valid: 401; with one valid but not covering this
        hotkey (another owner, too low a tier): 403.
        """
        entity_owner, _ = parse_synthetic_hotkey(hotkey)
        owners = {hotkey, entity_owner} - {None}

        def is_pem_of_trader(candidate):
            # The candidate holds the PEM role and the hotkey is its trader: its referral, or the relay of an order
            if entity_owner is not None:
                return False
            try:
                if not self._entity_client or not self._entity_client.is_permissionless_entity_miner(candidate):
                    return False
                record = self._miner_account_client.get_standard_account(hotkey)
                if record is not None and record.referral_hotkey == candidate:
                    return True
                for archived in (False, True):
                    positions = self._position_client.get_positions_for_one_hotkey(hotkey, archived_positions=archived)
                    if any(order.relay_hotkey == candidate for position in positions for order in position.orders):
                        return True
            except Exception as e:
                logger.error(f"Error checking whether {candidate} is the PEM of {hotkey}: {e}")
            return False

        key_error = None
        api_key = self._get_api_key_safe()
        if api_key is not None and self.is_valid_api_key(api_key):
            # Admin keys see everything, whatever their alias
            if self.can_access_tier(api_key, ValiConfig.ADMIN_API_TIER):
                return None, True
            alias = self.api_key_to_alias.get(api_key)
            # Entity keys are stored under the entity hotkey (/request-api-key); operator keys under
            # names, which are not ss58, so they never reach the entity lookup.
            alias_is_ss58 = False
            if alias and self.can_access_tier(api_key, ValiConfig.SUBACCOUNT_SUBSCRIPTION_TIER):
                try:
                    Keypair(ss58_address=alias)
                    alias_is_ss58 = True
                except Exception:
                    pass
            is_entity_key = False
            if alias_is_ss58:
                if not self._entity_client:
                    return (jsonify({'error': 'Entity management not available'}), HTTPStatus.SERVICE_UNAVAILABLE), False
                try:
                    is_entity_key = self._entity_client.get_entity_data(alias) is not None
                except Exception as e:
                    # Fail closed: an entity key must never fall through to the unscoped tier check
                    logger.error(f"Error looking up entity for API key alias {alias}: {e}")
                    return (jsonify({'error': 'Entity management not available'}), HTTPStatus.SERVICE_UNAVAILABLE), False
            if is_entity_key:
                if alias in owners or is_pem_of_trader(alias):
                    return None, True
                key_error = (jsonify({'error': 'This API key may only read its own entity and subaccounts'}),
                             HTTPStatus.FORBIDDEN)
            elif self.can_access_tier(api_key, tier_required):
                return None, self.can_access_tier(api_key, 100)
            else:
                key_error = (jsonify({'error': f'Your API key does not have access to tier {tier_required} data'}),
                             HTTPStatus.FORBIDDEN)

        signer = request.headers.get('Vanta-Hotkey')
        signature_hex = request.headers.get('Vanta-Signature')
        timestamp_raw = request.headers.get('Vanta-Timestamp')
        if not (signer or signature_hex or timestamp_raw):
            return key_error or (jsonify({'error': 'Unauthorized access'}), HTTPStatus.UNAUTHORIZED), False

        if not (signer and signature_hex and timestamp_raw):
            signature_error = 'Vanta-Hotkey, Vanta-Timestamp and Vanta-Signature are all required'
        else:
            try:
                timestamp = int(timestamp_raw)
                signature = bytes.fromhex(signature_hex.removeprefix('0x'))
            except ValueError:
                timestamp, signature = None, None
            if timestamp is None:
                signature_error = 'Vanta-Timestamp must be an integer (ms) and Vanta-Signature hex'
            elif abs(TimeUtil.now_in_millis() - timestamp) > ValiConfig.HOTKEY_READ_SIGNATURE_WINDOW_MS:
                signature_error = 'Signature timestamp is outside the accepted window'
            else:
                message = f"{request.method}|{request.path}|{timestamp}".encode('utf-8')
                try:
                    is_valid = Keypair(ss58_address=signer).verify(message, signature)
                except Exception:  # an invalid ss58 or a signature of the wrong length
                    is_valid = False
                if not is_valid:
                    signature_error = 'Invalid signature'
                elif signer not in owners and not is_pem_of_trader(signer):
                    return key_error or (jsonify({'error': 'The signer may only read its own data'}),
                                         HTTPStatus.FORBIDDEN), False
                else:
                    return None, True
        return key_error or (jsonify({'error': signature_error}), HTTPStatus.UNAUTHORIZED), False

    def health_endpoint(self):
        """
        GET /api/health - Server health check.

        Response (200 OK):
        {
            "status": "healthy",
            "service": "ValidatorRestServer",
            "timestamp_ms": 1234567890123,
            "commit": "<the git commit this process started on>",
            "subnet_version": "8.18.0",
            "started_ms": 1234567000000
        }

        started_ms is when this server started: a request signed before it is refused (sign it again), except an
        opening bound to the miner's own burns.
        """
        return jsonify({
            'status': 'healthy',
            'service': 'ValidatorRestServer',
            'timestamp_ms': TimeUtil.now_in_millis(),
            'commit': BUILD["commit"],
            'subnet_version': BUILD["subnet_version"],
            'started_ms': getattr(getattr(self, 'nonce_manager', None), 'started_ms', None),
        }), 200

    def rpc_health_endpoint(self):
        """
        GET /api/health/rpc - Fan-out liveness + daemon-staleness check across every RPC service.

        Many entries in self._rpc_health_clients are shared with the server's own business
        logic, so a failed check never calls client.disconnect() - that would tear down a
        client still in use elsewhere. _invoke_rpc already self-heals a dead connection on
        the next real call.

        rpc_health and daemon_health are reported separately: daemon_health is only meaningful
        when rpc_health is "ok". A service with daemon_interval_s == 0 has no real daemon loop
        by design (RPCServerBase's own default), so daemon_health is reported None for it. Any
        other service that isn't daemon_running is reported "not_started" rather than skipped:
        daemon_running=False there means the daemon failed to start (e.g. the orchestrator's
        start_server_daemons() never reached it), which also means its watchdog never started,
        so a hang there produces no Slack alert on its own - this must not be silently invisible.

        Response:
        {
            "status": "healthy" | "degraded",
            "timestamp_ms": 1234567890123,
            "services": {
                "position_manager": {"rpc_health": "ok", "daemon_health": "ok", "detail": {...}},
                "miner_account": {"rpc_health": "ok", "daemon_health": "stale", "detail": {...}},
                "metagraph": {"rpc_health": "unreachable", "daemon_health": None, "error": "..."},
                ...
            }
        }
        Returns 200 if every service is healthy, 503 if any are not.
        """
        def check_one(name, client):
            try:
                client.connect(max_retries=1, retry_delay=0.2)
                detail = client.health_check()

                if detail.get("daemon_interval_s", 0) == 0:
                    daemon_health = None
                elif detail.get("daemon_running"):
                    hang_timeout_ms = detail.get("hang_timeout_s", 0) * 1000
                    is_stale = hang_timeout_ms > 0 and detail.get("elapsed_since_heartbeat_ms", 0) > hang_timeout_ms
                    daemon_health = "stale" if is_stale else "ok"
                else:
                    daemon_health = "not_started"

                return name, {"rpc_health": "ok", "daemon_health": daemon_health, "detail": detail}
            except Exception as e:
                return name, {"rpc_health": "unreachable", "daemon_health": None, "error": str(e)}

        services = {}
        with ThreadPoolExecutor(max_workers=len(self._rpc_health_clients)) as executor:
            futures = [
                executor.submit(check_one, name, client)
                for name, client in self._rpc_health_clients.items()
            ]
            for future in as_completed(futures):
                name, result = future.result()
                services[name] = result

        all_healthy = all(
            r["rpc_health"] == "ok" and r["daemon_health"] in ("ok", None)
            for r in services.values()
        )
        overall_status = "healthy" if all_healthy else "degraded"
        status_code = 200 if overall_status == "healthy" else 503

        return jsonify({
            "status": overall_status,
            "timestamp_ms": TimeUtil.now_in_millis(),
            "services": services
        }), status_code

    def get_miner_positions(self):
        api_key = self._get_api_key_safe()

        # Check if the API key is valid
        if not self.is_valid_api_key(api_key):
            return jsonify({'error': 'Unauthorized access'}), 401

        # Get the 'tier' query parameter from the request
        requested_tier = str(request.args.get('tier', 100))
        is_gz_data = True

        # Validate the 'tier' parameter
        if requested_tier not in ['0', '30', '50', '100']:
            return jsonify({'error': 'Invalid tier value. Allowed values are 0, 30, 50, or 100'}), 400

        # Check if API key has sufficient tier access
        if not self.can_access_tier(api_key, int(requested_tier)):
            return jsonify({'error': f'Your API key does not have access to tier {requested_tier} data'}), 403

        f = ValiBkpUtils.get_miner_positions_output_path(suffix_dir=requested_tier)

        # Attempt to retrieve the file
        data = self._get_file(f, binary=is_gz_data)

        if data is None:
            return jsonify({'error': 'Data not found'}), 404
        return Response(data, content_type='application/json', headers={
            'Content-Encoding': 'gzip'
        })

    def get_miner_positions_single(self, minerid):
        access_error, live_access = self._authorize_hotkey_read(minerid)
        if access_error is not None:
            return access_error

        if live_access and self.position_manager:
            existing_positions = self.position_manager.get_positions_for_one_hotkey(minerid, sort_positions=True, archived_positions=True)
            if not existing_positions:
                return jsonify({'error': f'Miner ID {minerid} not found', 'positions':[]}), 404
            filtered_data = self._position_client.positions_to_dashboard_dict(existing_positions,
                                                                              TimeUtil.now_in_millis())
        else:
            # Live callers fall back to the tier 100 file; key callers read their key tier's file
            requested_tier = "100" if live_access else str(self.get_api_key_tier(self._get_api_key_safe()))
            f = ValiBkpUtils.get_miner_positions_output_path(suffix_dir=requested_tier)
            data = self._get_file(f)

            if data is None:
                return jsonify({'error': 'Data not found'}), 404
            # Filter the data for the specified miner ID
            filtered_data = data.get(minerid, None)

        if not filtered_data:
            return jsonify({'error': f'Miner ID {minerid} not found', 'positions':[]}), 404

        return jsonify(filtered_data)

    def get_miner_hotkeys(self):
        api_key = self._get_api_key_safe()

        # Check if the API key is valid
        if not self.is_valid_api_key(api_key):
            return jsonify({'error': 'Unauthorized access'}), 401

        if self.position_manager:
            # Use the position manager to get miner hotkeys
            miner_hotkeys = list(self.position_manager.get_miner_hotkeys_with_at_least_one_position())
        else:
            f = ValiBkpUtils.get_miner_positions_output_path()
            data = self._get_file(f)

            if data is None:
                return jsonify({'error': 'Data not found'}), 404

            miner_hotkeys = list(data.keys())

        if len(miner_hotkeys) == 0:
            return jsonify({'error': 'No miner hotkeys found'}), 404
        else:
            return jsonify(miner_hotkeys)

    def get_miner_dashboard(self, hotkey):
        """
        Comprehensive dashboard for a regular (non-entity) miner hotkey — the
        same aggregated view as the entity subaccount dashboard (challenge
        period, drawdown, elimination, account size, positions, limit orders,
        ledger, statistics), minus subaccount-specific info.

        Requires a tier 100 API key, the entity's API key (its own hotkey and
        subaccounts), or a signature from the hotkey or its entity
        (see _authorize_hotkey_read).

        Example:
        curl -H "Authorization: Bearer YOUR_TIER_100_API_KEY" \
             http://localhost:48888/miner/YOUR_HOTKEY
        """
        access_error, _ = self._authorize_hotkey_read(hotkey, 100)
        if access_error is not None:
            return access_error

        query_args = request.args
        positions_time_ms = int(query_args.get("positions_time_ms", 0))
        limit_orders_time_ms = int(query_args.get("limit_orders_time_ms", 0))
        checkpoints_time_ms = int(query_args.get("checkpoints_time_ms", 0))
        daily_returns_time_ms = int(query_args.get("daily_returns_time_ms", 0))

        try:
            dashboard = create_subaccount_dashboard(
                hotkey,
                None,
                self._challenge_period_client,
                self._elimination_client,
                self._miner_account_client,
                self._position_client,
                self._limit_order_client,
                self._debt_ledger_client,
                self._statistics_client,
                positions_time_ms,
                limit_orders_time_ms,
                checkpoints_time_ms,
                daily_returns_time_ms,
            )
        except Exception as e:
            logger.error(f"Error retrieving dashboard for {hotkey}: {e}")
            return jsonify({'error': 'Internal server error retrieving dashboard'}), 500

        if not dashboard:
            return jsonify({'error': f'Miner {hotkey} not found'}), 404

        return jsonify({
            'status': 'success',
            'dashboard': dashboard,
            'timestamp': TimeUtil.now_in_millis(),
        })

    # ============================================================================
    # LEDGER ENDPOINTS
    # ============================================================================

    def get_emissions_ledger(self, minerid):
        access_error, _ = self._authorize_hotkey_read(minerid)
        if access_error is not None:
            return access_error

        # Use RPC getter to access emissions ledger via debt ledger manager
        data = self._debt_ledger_client.get_emissions_ledger(minerid)

        if data is None:
            return jsonify({'error': 'Emissions ledger data not found'}), 404
        else:
            return self._jsonify_with_custom_encoder(data)

    def get_miner_debt_ledger(self, minerid):
        access_error, _ = self._authorize_hotkey_read(minerid)
        if access_error is not None:
            return access_error

        data = self._debt_ledger_client.get_ledger(minerid)

        if data is None:
            return jsonify({'error': 'Debt ledger data not found'}), 404
        else:
            return self._jsonify_with_custom_encoder(data)

    def get_perf_ledger(self, minerid):
        access_error, _ = self._authorize_hotkey_read(minerid)
        if access_error is not None:
            return access_error

        # Check if perf ledger client is available
        if not self._perf_ledger_client:
            return jsonify({'error': 'Perf ledger data not available'}), 503

        try:
            # Use dedicated RPC method to get only this miner's ledger (efficient - no bulk transfer)
            data = self._perf_ledger_client.get_perf_ledger_for_hotkey(minerid)

            if data is None:
                return jsonify({'error': f'Perf ledger data not found for miner {minerid}'}), 404

            return self._jsonify_with_custom_encoder(data)

        except Exception as e:
            logger.error(f"Error retrieving perf ledger for {minerid}: {e}")
            return jsonify({'error': 'Internal server error retrieving perf ledger data'}), 500

    def get_account_snapshots(self, minerid):
        access_error, _ = self._authorize_hotkey_read(minerid)
        if access_error is not None:
            return access_error

        try:
            limit = int(request.args.get('limit', DEFAULT_SNAPSHOT_LIMIT))
        except (TypeError, ValueError):
            return jsonify({'error': 'limit must be an integer'}), 400
        if limit < 1:
            return jsonify({'error': 'limit must be >= 1'}), 400
        limit = min(limit, MAX_SNAPSHOT_LIMIT)

        snapshots = read_last_n(minerid, n=limit)
        if not snapshots:
            return jsonify({'error': f'No snapshots found for miner {minerid}'}), 404

        return self._jsonify_with_custom_encoder({
            'hotkey': minerid,
            'count': len(snapshots),
            'snapshots': [s.to_dict() for s in snapshots],
        })

    def get_debt_ledger(self):
        api_key = self._get_api_key_safe()

        # Check if the API key is valid
        if not self.is_valid_api_key(api_key):
            return jsonify({'error': 'Unauthorized access'}), 401

        # Check if debt ledger manager is available
        if not self._debt_ledger_client:
            return jsonify({'error': 'Debt ledger data not available'}), 503

        try:
            # Get compressed summaries directly from RPC (faster than disk I/O)
            # RPC call retrieves pre-compressed gzip bytes from memory
            compressed_data = self._debt_ledger_client.get_compressed_summaries_rpc()

            if compressed_data is None or len(compressed_data) == 0:
                return jsonify({'error': 'Debt ledger data not found'}), 404

            # Return pre-compressed data with gzip header (browser decompresses automatically)
            return Response(compressed_data, content_type='application/json', headers={
                'Content-Encoding': 'gzip'
            })

        except Exception as e:
            logger.error(f"Error retrieving debt ledger summaries via RPC: {e}")
            return jsonify({'error': 'Internal server error retrieving debt ledger data'}), 500

    def get_penalty_ledger(self, minerid):
        access_error, _ = self._authorize_hotkey_read(minerid)
        if access_error is not None:
            return access_error

        # Use RPC getter to access penalty ledger via debt ledger manager
        data = self._debt_ledger_client.get_penalty_ledger(minerid)

        if data is None:
            return jsonify({'error': 'Penalty ledger data not found'}), 404
        else:
            return self._jsonify_with_custom_encoder(data)

    # ============================================================================
    # STATISTICS ENDPOINTS
    # ============================================================================

    def get_validator_checkpoint(self):
        access_error_response = self._get_access_error_response(
            tier_required = ValiConfig.CHECKPOINT_TIER,
            entity_management_required = False,
        )
        if access_error_response is not None:
            return access_error_response

        checkpoint_filename = ValiBkpUtils.get_vcp_output_path()

        if os.path.exists(checkpoint_filename):
            response = make_response(send_file(checkpoint_filename, mimetype="application/json"))
            response.headers["Content-Encoding"] = "gzip"
            return response
        else:
            return jsonify({'error': 'Checkpoint data not found'}), 404

    def get_validator_checkpoint_statistics(self):
        api_key = self._get_api_key_safe()
        if not self.is_valid_api_key(api_key):
            return jsonify({'error': 'Unauthorized access'}), 401

        # Grab the optional "checkpoints" query param; default it to "true"
        show_checkpoints = request.args.get("checkpoints", "true").lower()
        include_checkpoints = show_checkpoints == "true"

        if include_checkpoints:
            stats_filename = ValiBkpUtils.get_miner_stats_compressed_path(self.running_unit_tests)
        else:
            stats_filename = ValiBkpUtils.get_miner_stats_no_checkpoints_compressed_path(self.running_unit_tests)

        if os.path.exists(stats_filename):
            response = make_response(send_file(stats_filename, mimetype="application/json"))
            response.headers["Content-Encoding"] = "gzip"
            return response

        # FALLBACK to the old uncompressed file until the first statistics are generated
        # This can be removed after the upgrade
        stats_filename = ValiBkpUtils.get_miner_stats_path(self.running_unit_tests)
        data = self._get_file(stats_filename)
        if data:
            # If no checkpoints, remove the "checkpoints" key from each element in data
            if not include_checkpoints:
                for element in data.get("data", []):
                    element.pop("checkpoints", None)

            return self._jsonify_with_custom_encoder(data)

        return jsonify({'error': 'Statistics data not found'}), 404

    def get_validator_checkpoint_statistics_unique(self, minerid):
        access_error, _ = self._authorize_hotkey_read(minerid)
        if access_error is not None:
            return access_error

        # Grab the optional "checkpoints" query param; default it to "true"
        show_checkpoints = request.args.get("checkpoints", "true").lower()
        include_checkpoints = show_checkpoints == "true"

        data = self._statistics_client.get_miner_statistics_for_hotkey(minerid, include_checkpoints)

        if not data:
            return jsonify({'error': f'Miner ID {minerid} not found'}), 404

        return self._jsonify_with_custom_encoder(data)

    def get_challenge_period(self, minerid):
        """
        Challenge-period status for a miner or subaccount hotkey.

        By default returns only the current bucket + start_time_ms (same shape
        as the challenge_period section of the dashboard endpoints). Pass
        ?history=true to instead get the full ordered bucket transition history
        (e.g. CHALLENGE -> MAINCOMP -> ELIMINATED), each with a
        start_time_ms. If the miner is eliminated, the elimination reason is
        attached to that entry.

        Pass ?account=true to also get "standard_account": whether this
        validator holds a standard account record for the hotkey and, if so,
        when it opened and when and why it closed. It is added to the 404 as
        well, so a hotkey with no account record can be told from one whose
        account exists without a stage. Without it the answer is unchanged.
        """
        access_error, _ = self._authorize_hotkey_read(minerid)
        if access_error is not None:
            return access_error

        full_history = request.args.get('history', 'false').lower() == 'true'
        include_account = request.args.get('account', 'false').lower() == 'true'

        try:
            if full_history:
                data = self._challenge_period_client.get_bucket_history(minerid)
            else:
                data = self._challenge_period_client.get_dashboard(minerid)
        except Exception as e:
            logger.error(f"Error retrieving challenge period data for {minerid}: {e}")
            return jsonify({'error': 'Internal server error retrieving challenge period data'}), 500

        account = None
        if include_account:
            # Read after the stage: an opening writes the record before the stage, so an opening landing between the
            # two reads is not answered as a stage without an account
            try:
                account = self._standard_account_existence(self._miner_account_client.get_standard_account(minerid))
            except Exception as e:
                # Never answered as "no account": a client would take it for a hotkey that never opened one
                logger.error(f"Error retrieving the account record for {minerid}: {e}")
                return jsonify({'error': 'Internal server error retrieving the account record'}), 500

        if data is None:
            not_found = {'error': f'Miner ID {minerid} not found'}
            if include_account:
                not_found['standard_account'] = account
            return jsonify(not_found), 404

        entries = data if full_history else [data]
        for entry in entries:
            if entry.get('bucket') == MinerBucket.ELIMINATED.value:
                try:
                    elimination = self._elimination_client.get_elimination(minerid)
                except Exception as e:
                    logger.error(f"Error retrieving elimination reason for {minerid}: {e}")
                    elimination = None
                if elimination:
                    entry['reason'] = elimination.get('reason')

        response = {
            'status': 'success',
            'hotkey': minerid,
            'timestamp': TimeUtil.now_in_millis(),
        }
        response['history' if full_history else 'challenge_period'] = data
        if include_account:
            response['standard_account'] = account
        return jsonify(response)

    @staticmethod
    def _standard_account_existence(record) -> dict:
        """Whether a standard account record exists, when it opened, and when and why it closed (None while open).
        Nothing else: the challenge-period route is open to every key tier, and the size, collateral and refund are
        read through /miner/<hotkey>."""
        if record is None:
            return {'exists': False}
        if not isinstance(record, StandardMinerAccount):
            raise TypeError(f"Expected a StandardMinerAccount or None, not {type(record).__name__}")
        return {
            'exists': True,
            'opened_at_ms': record.opened_at_ms,
            'closed_at_ms': record.closed_at_ms if record.is_closed else None,
            'closed_reason': record.closed_reason if record.is_closed else None,
        }

    def get_eliminations(self):
        api_key = self._get_api_key_safe()

        # Check if the API key is valid
        if not self.is_valid_api_key(api_key):
            return jsonify({'error': 'Unauthorized access'}), 401

        f = ValiBkpUtils.get_eliminations_dir()
        data = self._get_file(f)

        if data is None:
            return jsonify({'error': 'Eliminations data not found'}), 404
        else:
            return self._jsonify_with_custom_encoder(data)

    # ============================================================================
    # TRADING ENDPOINTS
    # ============================================================================

    def get_limit_orders_unique(self, minerid):
        access_error, live_access = self._authorize_hotkey_read(minerid)
        if access_error is not None:
            return access_error

        # Parse status filter from query param
        status_param = request.args.get('status')
        status_filter = None
        if status_param:
            status_filter = [s.strip().lower() for s in status_param.split(',')]
            valid = {'unfilled', 'filled', 'cancelled'}
            invalid = set(status_filter) - valid
            if invalid:
                return jsonify({'error': f'Invalid status values: {invalid}. Valid values are: unfilled, filled, cancelled'}), 400

        if live_access and self._limit_order_client:
            orders_data = self._limit_order_client.to_dashboard_dict(minerid, status_filter)
            if not orders_data:
                return jsonify({'error': f'No limit orders found for miner {minerid}'}), 404
        else:
            try:
                orders_data = ValiBkpUtils.get_limit_orders(minerid, "unfilled", running_unit_tests=False)
                if not orders_data:
                    return jsonify({'error': f'No limit orders found for miner {minerid}'}), 404
            except Exception as e:
                logger.error(f"Error retrieving limit orders for {minerid}: {e}")
                return jsonify({'error': 'Error retrieving limit orders'}), 500

        return jsonify(orders_data)

    def get_orders_for_miner(self, minerid):
        """
        Get all orders for a miner, grouped by status.

        Query params:
            status: Comma-separated list (unfilled, filled, cancelled)

        Returns:
            {"unfilled": [...], "filled": [...], "cancelled": [...]}
        """
        access_error, _ = self._authorize_hotkey_read(minerid, 100)
        if access_error is not None:
            return access_error

        # Parse status filter
        status_param = request.args.get('status')
        status_filter = None
        if status_param:
            status_filter = [s.strip().lower() for s in status_param.split(',')]
            valid = {'unfilled', 'filled', 'cancelled'}
            invalid = set(status_filter) - valid
            if invalid:
                return jsonify({'error': f'Invalid status values: {invalid}. Valid values are: unfilled, filled, cancelled'}), 400
        else:
            status_filter = ['unfilled', 'filled', 'cancelled']

        result = {s: [] for s in status_filter}

        try:
            # Get unfilled/cancelled from LimitOrderClient (same as /limit-orders)
            if ('unfilled' in status_filter or 'cancelled' in status_filter) and self._limit_order_client:
                limit_statuses = [s for s in status_filter if s in ('unfilled', 'cancelled')]
                limit_data = self._limit_order_client.to_dashboard_dict(minerid, limit_statuses)
                if limit_data:
                    for status in limit_statuses:
                        if status in limit_data:
                            result[status] = limit_data[status]

            # Get filled orders from positions
            if 'filled' in status_filter and self.position_manager:
                positions = self.position_manager.get_positions_for_one_hotkey(minerid, sort_positions=True)
                if positions:
                    for position in positions:
                        for order in position.orders:
                            result['filled'].append(order.to_python_dict())

            # Sort statuses by processed_ms
            for status in result:
                result[status].sort(key=lambda o: o.get('processed_ms', 0))

            if not any(result.values()):
                return jsonify({'error': f'No orders found for miner {minerid}'}), 404

            return jsonify(result)

        except Exception as e:
            logger.error(f"Error retrieving orders for {minerid}: {e}")
            return jsonify({'error': 'Error retrieving orders'}), 500

    def get_allowed_trade_pairs(self):
        """Return trade pairs grouped into three categories. No API key required.

        allowed:    can open and close positions
        disabled:   neither open nor close permitted (blocked or unsupported)

        If `asset_class` is provided as a query parameter, the `allowed` list is
        further filtered to pairs tradeable by that MinerAssetClass via
        MinerAssetClass.can_trade. Pairs filtered out are moved to `disabled`.
        When omitted, all trade pairs are considered tradeable by asset class.

        If `is_pro=true` is provided, the
        `allowed` list is restricted to the pro universe (TradePair.is_pro),
        matching what the order path enforces for a pro account. Every entry
        reports its own `is_pro` flag either way.

        The top-level `pro` block carries everything a pro account is sized
        against: its permitted pairs, the legacy class/portfolio caps it runs on,
        and the correlated-exposure limits.
        """
        miner_asset_class = None
        asset_class = request.args.get('asset_class')
        if asset_class is not None:
            if not MinerAssetClass.is_valid(asset_class):
                return jsonify({'error': f'Invalid asset class: {asset_class}'}), 400
            miner_asset_class = MinerAssetClass(asset_class.lower())
        is_pro_arg = request.args.get('is_pro')
        is_pro = str(is_pro_arg).strip().lower() == 'true'
        # Per-pair positional leverage (multipliers, not USD), resolved by the same functions the
        # order path enforces. Legacy tiers 1 to 4: HL-linked subaccounts (tier 1 == challenge).
        # Standard tiers 1 to 3: standard subaccounts, plus the tier 0 floor of a subaccount with no
        # stored tier under keys -1 to -4 (minus its legacy tier), the `tier` such an account
        # reports from /subaccounts/<synthetic_hotkey>/limits.
        subaccount_tiers = ValiConfig.LEGACY_LEVERAGE_TIERS

        # These lot sizes are not used in any network calculation; they're included in
        # this API response purely for UI convenience.
        contract_lot_size = {
            'GOLDUSDC': 100, 'SILVERUSDC': 5_000, 'PLATINUMUSDC': 100,
            'COPPERUSDC': 100, 'WTIOILUSDC': 100, 'NATGASUSDC': 1_000,
        }

        def build_entry(tp):
            entry = {
                'trade_pair_id': tp.trade_pair_id,
                'hl_coin': tp.hl_coin,
                'trade_pair': tp.trade_pair,
                'trade_pair_category': tp.trade_pair_category.value,
                'trade_pair_source': tp.src.value,
                'is_pro': tp.is_pro,
                'min_leverage': tp.min_leverage,
                'max_leverage': tp.max_leverage,
                # Correlated-exposure inputs, pro accounts only. `correlation_legs` is what a
                # long position in this pair contributes to, and is what the trade box has to
                # replicate to size an order; ungrouped pairs report an empty list.
                'exposure_group': tp.exposure_group.value if tp.exposure_group else None,
                'correlation_legs': [
                    {'group': group_key, 'direction': direction}
                    for group_key, direction in get_correlation_legs(tp)
                ],
                'pro_carry_fee_rate_per_interval': tp.carry_fee_rate_per_interval(is_pro=True),
                'subaccount_positional_leverage_by_tier': {
                    str(tier): get_legacy_tier_positional_leverage(tier, tp) for tier in subaccount_tiers
                },
                'standard_positional_leverage_by_tier': {
                    **{str(tier): get_standard_positional_leverage(tier, tp) for tier in ValiConfig.STANDARD_LEVERAGE_TIERS},
                    **{str(get_grandfathered_tier_key(t)): get_grandfathered_positional_leverage(t, tp)
                       for t in subaccount_tiers},
                },
                # Pro accounts run a flat table of their own -- no tier dimension.
                'pro_positional_leverage': get_pro_positional_leverage(tp),
            }
            if tp.trade_pair_id in contract_lot_size:
                entry['lot_size'] = contract_lot_size[tp.trade_pair_id]
            return entry

        try:
            allowed = []
            disabled = []
            for trade_pair in TradePair:
                entry = build_entry(trade_pair)
                if trade_pair.is_blocked:
                    disabled.append(entry)
                elif is_pro and not trade_pair.is_pro:
                    disabled.append(entry)
                elif miner_asset_class is not None and not miner_asset_class.can_trade(trade_pair, is_pro=is_pro):
                    disabled.append(entry)
                else:
                    allowed.append(entry)

            base = ValiConfig.STANDARD_LEVERAGE_TIER_BASE
            # Tier 0 floor rows (no stored tier), under the negative keys such an account reports
            floor_class = {
                str(get_grandfathered_tier_key(t)): {
                    cat.value: get_grandfathered_class_leverage(t, cat)
                    for cat in ValiConfig.STANDARD_CLASS_LEVERAGE_BY_TIER[base]
                }
                for t in subaccount_tiers
            }
            floor_portfolio = {
                str(get_grandfathered_tier_key(t)): {
                    asset_class.value: get_grandfathered_portfolio_leverage(t, asset_class)
                    for asset_class in ValiConfig.STANDARD_PORTFOLIO_LEVERAGE_BY_TIER[base]
                }
                for t in subaccount_tiers
            }

            return jsonify({
                'allowed': allowed,
                'disabled': disabled,
                'total_allowed': len(allowed),
                'total_disabled': len(disabled),
                # Echoed so a cached payload says which universe it describes
                'is_pro': is_pro,
                # Standard-tier class and portfolio caps (multiples of balance), keyed by tier:
                # 1 to 3, plus -1 to -4 for the tier 0 floor
                'standard_leverage_tiers': {
                    'class': {
                        **{str(tier): {cat.value: cap for cat, cap in row.items()}
                           for tier, row in ValiConfig.STANDARD_CLASS_LEVERAGE_BY_TIER.items()},
                        **floor_class,
                    },
                    'portfolio': {
                        **{str(tier): {asset_class.value: cap for asset_class, cap in row.items()}
                           for tier, row in ValiConfig.STANDARD_PORTFOLIO_LEVERAGE_BY_TIER.items()},
                        **floor_portfolio,
                    },
                },
                # Everything a pro account is sized against. Pro runs its own flat tables --
                # neither the standard nor the legacy curve applies, and there is no tier.
                'pro': {
                    'allowed_trade_pair_ids': [tp.trade_pair_id for tp in TradePair
                                               if tp.is_pro and not tp.is_blocked],
                    # Flat, untiered: per-asset-class caps and one overall portfolio cap.
                    'class_leverage': {cat.value: cap for cat, cap in ValiConfig.PRO_CLASS_LEVERAGE.items()},
                    'portfolio_leverage': ValiConfig.PRO_PORTFOLIO_LEVERAGE,
                    'default_positional_leverage': ValiConfig.PRO_DEFAULT_POSITIONAL_LEVERAGE,
                    # Correlated-exposure caps. Each is a multiple of the account's *balance*
                    # (not account_size), applied to gross long and gross short exposure
                    # independently, and checked only on orders that open or increase.
                    'basis': 'gross_per_side',
                    'denominator': 'balance',
                    'correlation_limits': get_all_correlation_group_limits(),
                    'currency_limits': dict(ValiConfig.PRO_CURRENCY_EXPOSURE_LIMITS),
                    'sector_limit': ValiConfig.PRO_SECTOR_EXPOSURE_LIMIT,
                    'us_index_limit': ValiConfig.PRO_US_INDEX_EXPOSURE_LIMIT,
                    'us_index_trade_pair_ids': sorted(ValiConfig.PRO_US_INDEX_TRADE_PAIR_IDS),
                },
                'timestamp': TimeUtil.now_in_millis(),
            })
        except Exception as e:
            logger.error(f"Error retrieving allowed trade pairs: {e}")
            return jsonify({'error': 'Internal server error retrieving allowed trade pairs'}), 500

    # ============================================================================
    # COLLATERAL ENDPOINTS
    # ============================================================================

    def deposit_collateral(self):
        """Process collateral deposit with encoded extrinsic."""
        MAX_EXTRINSIC_HEX = 200_000 # ~100 KB decoded;

        # Check if contract manager is available
        if not self.contract_manager:
            return jsonify({'error': 'Collateral operations not available'}), 503

        try:
            # Parse JSON request
            if not request.is_json:
                return jsonify({'error': 'Content-Type must be application/json'}), 400

            data = request.get_json()
            if not data:
                return jsonify({'error': 'Invalid JSON body'}), 400

            # Check vanta-cli version FIRST - reject outdated versions
            vanta_cli_version = (
                data.get('version')
                or data.get('ptncli_version')
                or '0.0.0'
            )
            vanta_cli_error = self.check_vanta_cli_version(vanta_cli_version)
            if vanta_cli_error:
                return jsonify({'error': vanta_cli_error}), 400

            # Validate required fields
            required_fields = ['extrinsic']
            for field in required_fields:
                if field not in data:
                    return jsonify({'error': f'Missing required field: {field}'}), 400

            # Validate extrinsic
            extrinsic = data.get('extrinsic')
            if not isinstance(extrinsic, str):
                return jsonify({'error': 'extrinsic must be a hex string'}), 400
            if len(extrinsic) > MAX_EXTRINSIC_HEX:
                return jsonify({'error': 'extrinsic too large'}), 413
            if len(extrinsic) % 2 != 0 or not all(c in hexdigits for c in extrinsic):
                return jsonify({'error': 'extrinsic must be even-length hex'}), 400

            # Process the deposit using raw data. A failed call (a timeout included) leaves the deposit's outcome
            # unknown: the contract server may still be processing it, and it may land
            try:
                result = self.contract_manager.process_deposit_request(
                    extrinsic_hex=extrinsic
                )
            except Exception as e:
                logger.error(f"Collateral deposit call failed, outcome unknown: {e}")
                return jsonify({'error': 'The deposit was not confirmed and may still land. Check your collateral '
                                         'balance (vanta collateral list) before sending it again.',
                                'outcome_unknown': True}), 503

            # Return response
            return jsonify(result)

        except Exception as e:
            logger.error(f"Error processing collateral deposit: {e}")
            return jsonify({'error': 'Internal server error processing deposit'}), 500

    def query_withdraw_collateral(self):
        """Query collateral withdrawal request for potential slashed amount"""
        # Check if contract manager is available
        if not self.contract_manager:
            return jsonify({'error': 'Collateral operations not available'}), 503

        try:
            # Parse JSON request
            if not request.is_json:
                return jsonify({'error': 'Content-Type must be application/json'}), 400

            data = request.get_json()
            if not data:
                return jsonify({'error': 'Invalid JSON body'}), 400

            # Check vanta-cli version FIRST - reject outdated versions
            vanta_cli_version = (
                data.get('version')
                or data.get('ptncli_version')
                or '0.0.0'
            )
            vanta_cli_error = self.check_vanta_cli_version(vanta_cli_version)
            if vanta_cli_error:
                return jsonify({'error': vanta_cli_error}), 400

            # Validate required fields for withdrawal query
            required_fields = ['amount', 'miner_hotkey']
            for field in required_fields:
                if field not in data:
                    return jsonify({'error': f'Missing required field: {field}'}), 400

            # Validate amount is a positive number
            try:
                amount = float(data['amount'])
                if not math.isfinite(amount) or amount <= 0:
                    return jsonify({'error': 'Amount must be a finite positive number'}), 400
            except (ValueError, TypeError):
                return jsonify({'error': 'Amount must be a valid number'}), 400

            # Validate miner_hotkey is a valid SS58 address
            miner_hotkey = data['miner_hotkey']
            try:
                # Attempt to create a Keypair to validate SS58 format
                Keypair(ss58_address=miner_hotkey)
            except Exception:
                return jsonify({'error': 'Invalid SS58 address format for miner_hotkey'}), 400

            # Process the withdrawal query
            result = self.contract_manager.query_withdrawal_request(
                amount=amount,
                miner_hotkey=miner_hotkey
            )

            # Return response
            return jsonify(result)

        except Exception as e:
            logger.error(f"Error processing collateral withdrawal query: {e}")
            return jsonify({'error': 'Internal server error processing withdrawal query'}), 500

    def withdraw_collateral(self):
        """Process collateral withdrawal request."""
        # Check if contract manager is available
        if not self.contract_manager:
            return jsonify({'error': 'Collateral operations not available'}), 503

        try:
            # Parse JSON request
            if not request.is_json:
                return jsonify({'error': 'Content-Type must be application/json'}), 400

            data = request.get_json()
            if not data:
                return jsonify({'error': 'Invalid JSON body'}), 400

            # Check vanta-cli version FIRST - reject outdated versions
            vanta_cli_version = (
                data.get('version')
                or data.get('ptncli_version')
                or '0.0.0'
            )
            vanta_cli_error = self.check_vanta_cli_version(vanta_cli_version)
            if vanta_cli_error:
                return jsonify({'error': vanta_cli_error}), 400

            # Validate required fields for signed withdrawal
            required_fields = ['amount', 'miner_coldkey', 'miner_hotkey', 'nonce', 'timestamp', 'signature',
                               'hotkey_signature']
            for field in required_fields:
                if field not in data:
                    return jsonify({'error': f'Missing required field: {field} (update vanta-cli to {VANTA_CLI_VERSION}: {ValiConfig.VANTA_CLI_UPDATE_STEPS})'}), 400

            # A withdrawal that closes an account with locked collateral is signed with its consent
            close_account = data.get('close_account', False)
            if close_account is not True and close_account is not False:
                return jsonify({'error': 'close_account must be a boolean'}), 400

            # Field formats: SS58 keys, a hex signature, an integer timestamp
            try:
                keypair = Keypair(ss58_address=data['miner_coldkey'])
                Keypair(ss58_address=data['miner_hotkey'])
                signature = bytes.fromhex(data['signature'])
                timestamp = int(data['timestamp'])
            except Exception:
                return jsonify({'error': 'miner_coldkey and miner_hotkey must be SS58 addresses, '
                                         'signature a hex string and timestamp an integer'}), 400

            # Verify the withdrawal signature
            signed = {
                "amount": data['amount'],
                "miner_coldkey": data['miner_coldkey'],
                "miner_hotkey": data['miner_hotkey'],
                "nonce": data['nonce'],
                "timestamp": data['timestamp']
            }
            if close_account:
                signed["close_account"] = True
            message = json.dumps(signed, sort_keys=True).encode('utf-8')
            try:
                is_valid = keypair.verify(message, signature)
            except ValueError:  # a signature of the wrong length
                is_valid = False
            if not is_valid:
                return jsonify({'error': 'Invalid signature. Withdrawal request unauthorized'}), 401
            if not self._signed_by_hotkey(data['miner_hotkey'], message, data['hotkey_signature']):
                return jsonify({'error': 'Invalid hotkey signature. Withdrawal request unauthorized'}), 401

            # Verify coldkey-hotkey ownership using subtensor
            owns_hotkey = self._verify_coldkey_owns_hotkey(data['miner_coldkey'], data['miner_hotkey'])
            if not owns_hotkey:
                return jsonify({'error': 'Coldkey does not own the specified hotkey'}), 403

            # Verify nonce
            nonce_key = f"{data['miner_coldkey']}::{data['miner_hotkey']}"
            is_valid, error_msg = self.nonce_manager.is_valid_request(
                address=nonce_key,
                nonce=str(data['nonce']),
                timestamp=timestamp
            )
            if not is_valid:
                return jsonify({'error': f'{error_msg}'}), 401

            # Validate amount is a positive number
            try:
                amount = float(data['amount'])
                if not math.isfinite(amount) or amount <= 0:
                    return jsonify({'error': 'Amount must be a finite positive number'}), 400
            except (ValueError, TypeError):
                return jsonify({'error': 'Amount must be a valid number'}), 400

            # Process the withdrawal using verified data
            result = self.contract_manager.process_withdrawal_request(
                amount=amount,
                miner_coldkey=data['miner_coldkey'],
                miner_hotkey=data['miner_hotkey'],
                close_account=close_account,
            )

            # Return response
            return jsonify(result)

        except Exception as e:
            logger.error(f"Error processing collateral withdrawal: {e}")
            return jsonify({'error': 'Internal server error processing withdrawal'}), 500

    def get_all_collateral_data(self):
        """Get collateral data for all miners.

        Example curl requests:

        # Get all collateral data for all miners
        curl -H "Authorization: Bearer YOUR_API_KEY" http://localhost:48888/collateral/

        # Get collateral data for a specific miner
        curl -H "Authorization: Bearer YOUR_API_KEY" http://localhost:48888/collateral/?hotkey=5GhDr...

        # Get only the most recent collateral record for each miner
        curl -H "Authorization: Bearer YOUR_API_KEY" http://localhost:48888/collateral/?most_recent=true

        # Combine filters: specific miner's most recent record
        curl -H "Authorization: Bearer YOUR_API_KEY" http://localhost:48888/collateral/?hotkey=5GhDr...&most_recent=true

        Response format:
        {
            "status": "success",
            "data": {
                "hotkey1": [{
                    "account_size": 1000.0,
                    "account_size_theta": 10.0,
                    "update_time_ms": 1234567890000,
                    "valid_date_timestamp": 1234567890000
                }],
                ...
            },
            "miner_count": 5,
            "total_records": 25,
            "timestamp": 1234567890000
        }
        """

        # Check API key authentication
        api_key = self._get_api_key_safe()
        if not self.is_valid_api_key(api_key):
            return jsonify({'error': 'Unauthorized access'}), 401

        # Check if contract manager is available
        if not self.contract_manager:
            return jsonify({'error': 'Collateral operations not available'}), 503

        try:
            # Get query parameters for filtering
            hotkey_filter = request.args.get('hotkey')
            most_recent_only = request.args.get('most_recent', 'false').lower() == 'true'

            # Get all collateral data using the proper serialization method
            # Pass most_recent_only directly to avoid double iteration
            data = self._miner_account_client.accounts_dict(most_recent_only=most_recent_only)

            # Apply hotkey filter if requested
            if hotkey_filter and hotkey_filter in data:
                data = {hotkey_filter: data[hotkey_filter]}

            # Return consistent response format
            return jsonify({
                'status': 'success',
                'data': data,
                'miner_count': len(data),
                'total_records': sum(len(records) for records in data.values()),
                'timestamp': TimeUtil.now_in_millis()
            })

        except Exception as e:
            logger.error(f"Error getting all collateral data: {e}")
            return jsonify({'error': 'Internal server error retrieving data'}), 500

    def get_collateral_balance(self, miner_address):
        """Get a miner's collateral balance."""
        # Check if contract manager is available
        if not self.contract_manager:
            return jsonify({'error': 'Collateral operations not available'}), 503

        try:
            # Get the balance
            balance = self.contract_manager.get_miner_collateral_balance(miner_address)

            if balance is None:
                return jsonify({'error': 'Failed to retrieve collateral balance'}), 500

            return jsonify({
                'miner_address': miner_address,
                'balance_theta': balance
            })

        except Exception as e:
            logger.error(f"Error getting collateral balance for {miner_address}: {e}")
            return jsonify({'error': 'Internal server error retrieving balance'}), 500

    def quote_account_opening(self, hotkey):
        """
        What opening this hotkey's trading account would give now, for each drawdown tier that is open, from its current
        collateral: the tier's limits and collateral percentage, and before the drawdown tiers' start the account size
        and locked theta, from it each fixed size ("sizes") with its deposit, its locked theta and whether the
        collateral covers it; "miner_share" is the share of every payout the account's miner would be paid, and the
        "promo_" fields the launch discount of the hotkey's coldkey, already taken off the prices, and when the
        promotion ends. Read only
        and public; vanta-cli shows it before the miner confirms a tier, and sends that tier's percentage with the
        opening.

        Example:
        curl "http://localhost:48888/account/quote/5GhDr...?leverage_tier=3"

        for_burn=true (a terminal or permissionless entity miner sizing the miner's own burn; vanta-cli never sends it):
        the quote goes on when the deposit balance cannot be read, and is given for a hotkey not in the metagraph yet
        (registered: false), with the launch discount of coldkey=<ss58>, the coldkey that will own it.

        A missing or invalid leverage_tier is a 400. A validator other than the mothership, or a service that did not
        answer, is a 503.
        """
        if not self.contract_manager:
            return jsonify({'error': 'Collateral operations not available'}), 503
        leverage_tier = request.args.get("leverage_tier", type=int)
        if not ValiConfig.is_valid_standard_leverage_tier(leverage_tier):
            return jsonify({'error': f'leverage_tier must be one of {list(ValiConfig.STANDARD_LEVERAGE_TIERS)}'}), 400
        for_burn = request.args.get("for_burn", "").lower() in ("1", "true")
        coldkey = request.args.get("coldkey") or None
        try:
            quote = (self.contract_manager.quote_standard_miner_opening(hotkey, leverage_tier, True, coldkey)
                     if for_burn else self.contract_manager.quote_standard_miner_opening(hotkey, leverage_tier))
        except Exception as e:
            logger.error(f"Opening quote for {hotkey} could not be computed: {e}")
            return jsonify({'error': 'A validator service did not answer; try again shortly'}), 503
        if "error" in quote:
            return jsonify(quote), 503
        return jsonify(quote)

    def account_status(self, hotkey):
        """
        Where this hotkey's standard account stands, as "status" (StandardAccountStatus): none, pending (an opening or
        a withdrawal is being processed, or the opening on deposited collateral is being confirmed: code), refused (the
        last opening naming the miner's own burns was refused and none opened: code, retry, message, refused_ms, the
        theta its burns last counted and the burns named), opened (drawdown_tier, needs_completion), closed or
        eliminated (reason; a hotkey eliminated with a refused opening on record carries that refusal and
        burn_lost: true, as an eliminated hotkey never opens). Read only and public, from the mothership, like the
        quote: no account details beyond the drawdown tier.

        Example:
        curl "http://localhost:48888/account/status/5GhDr..."

        A validator other than the mothership, or a service that did not answer, is a 503.
        """
        if not self.contract_manager:
            return jsonify({'error': 'Collateral operations not available'}), 503
        try:
            status = self.contract_manager.standard_miner_account_status(hotkey)
        except Exception as e:
            logger.error(f"Account status of {hotkey} could not be read: {e}")
            return jsonify({'error': 'A validator service did not answer; try again shortly'}), 503
        if "error" in status:
            return jsonify(status), 503
        return jsonify(status)

    def asset_selection(self):
        """Process asset selection request."""
        try:
            # Parse JSON request
            if not request.is_json:
                return jsonify({'error': 'Content-Type must be application/json'}), 400

            data = request.get_json()
            if not data:
                return jsonify({'error': 'Invalid JSON body'}), 400

            # Check vanta-cli version FIRST - reject outdated versions
            vanta_cli_version = (
                data.get('version')
                or data.get('ptncli_version')
                or '0.0.0'
            )
            vanta_cli_error = self.check_vanta_cli_version(vanta_cli_version)
            if vanta_cli_error:
                return jsonify({'error': vanta_cli_error}), 400

            # Validate required fields for the signed selection
            required_fields = ['asset_selection', 'miner_coldkey', 'miner_hotkey', 'nonce', 'timestamp', 'signature']
            for field in required_fields:
                if field not in data:
                    return jsonify({'error': f'Missing required field: {field} (update vanta-cli to {VANTA_CLI_VERSION}: {ValiConfig.VANTA_CLI_UPDATE_STEPS})'}), 400
            if not isinstance(data['asset_selection'], str):
                return jsonify({'error': 'asset_selection must be a string'}), 400

            # Verify signature over the action, the selection, the keys, a nonce and a timestamp
            try:
                keypair = Keypair(ss58_address=data['miner_coldkey'])
                Keypair(ss58_address=data['miner_hotkey'])
                signature = bytes.fromhex(data['signature'])
                timestamp = int(data['timestamp'])
            except Exception:
                return jsonify({'error': 'miner_coldkey and miner_hotkey must be SS58 addresses, '
                                         'signature a hex string and timestamp an integer'}), 400
            message = json.dumps({
                "action": "asset_selection",
                "asset_selection": data['asset_selection'],
                "miner_coldkey": data['miner_coldkey'],
                "miner_hotkey": data['miner_hotkey'],
                "nonce": data['nonce'],
                "timestamp": data['timestamp']
            }, sort_keys=True).encode('utf-8')
            try:
                is_valid = keypair.verify(message, signature)
            except ValueError:  # a signature of the wrong length
                is_valid = False
            if not is_valid:
                return jsonify({'error': 'Invalid signature. Asset selection request unauthorized'}), 401

            nonce_ok, nonce_error = self.nonce_manager.is_valid_request(
                address=f"{data['miner_coldkey']}::{data['miner_hotkey']}::asset_selection",
                nonce=str(data['nonce']),
                timestamp=timestamp
            )
            if not nonce_ok:
                return jsonify({'error': f'{nonce_error}'}), 401

            # Verify coldkey-hotkey ownership using subtensor
            owns_hotkey = self._verify_coldkey_owns_hotkey(data['miner_coldkey'], data['miner_hotkey'])
            if not owns_hotkey:
                return jsonify({'error': 'Coldkey does not own the specified hotkey'}), 403

            refusal = self._standard_track_selection_refusal(data['miner_hotkey'])
            if refusal:
                return jsonify({'successfully_processed': False, 'error_message': refusal})

            # Allow overwriting an existing selection only when switching into commodities
            allow_overwrite = (
                isinstance(data['asset_selection'], str)
                and data['asset_selection'].lower() == MinerAssetClass.COMMODITIES.value
            )

            # Process the asset selection using verified data
            result = self._asset_selection_client.process_asset_selection_request(
                asset_selection=data['asset_selection'],
                miner=data['miner_hotkey'],
                overwrite=allow_overwrite
            )

            # Return response
            return jsonify(result)

        except Exception as e:
            logger.error(f"Error processing asset selection: {e}")
            return jsonify({'error': 'Internal server error processing asset selection'}), 500

    def _standard_track_selection_refusal(self, hotkey: str) -> str | None:
        """A hotkey on the standard account track trades all markets, which its account opening sets, so it selects
        nothing here (nor switches into commodities later); None for a hotkey on the existing rules."""
        if isinstance(self._miner_account_client.get_standard_account(hotkey), StandardMinerAccount):
            return "A standard account trades all markets; its asset class cannot be changed"
        if getattr(self._miner_account_client.get_account(hotkey), "miner_bucket", None) in EXISTING_RULES_BUCKETS:
            return None
        after_cutoff = self._miner_account_client.is_registered_after_cutoff(hotkey)
        if after_cutoff is None:
            return "The registration of this hotkey is not known yet; try again shortly"
        if after_cutoff is True:
            return ("This hotkey trades on the standard account track, on all markets, and selects no asset class: "
                    "deposit collateral and open the account with vanta account open")
        return None

    def open_account(self):
        """
        Open the trading account of a miner registered after the standard miner cutoff block, by the mothership, on all
        markets, at today's theta price. The miner deposits collateral first; from the burn start it may instead burn
        the theta itself on this hotkey and subnet, with its coldkey (SubtensorModule.add_stake_burn or burn_alpha,
        sent as burn_extrinsics with burn_blocks) or from an EVM wallet through the staking precompile (sent as
        burn_tx_hashes).

        Example:
        curl -X POST http://localhost:48888/account/open \\
          -H "Content-Type: application/json" \\
          -d '{
            "miner_coldkey": "5FxY...",
            "miner_hotkey": "5GhDr...",
            "leverage_tier": 3,
            "drawdown_tier": "medium",
            "account_size": 50000,
            "confirmed_collateral_pct": 0.014,
            "nonce": "a-single-use-string",
            "timestamp": 1700000000000,
            "signature": "<the coldkey signature, hex without 0x>",
            "hotkey_signature": "<the hotkey's signature of the same message>",
            "version": "3.6.0"
          }'

        leverage_tier is one of ValiConfig.STANDARD_LEVERAGE_TIERS and version the vanta-cli version. drawdown_tier
        (one of ValiConfig.STANDARD_MINER_DRAWDOWN_TIERS), account_size (one of
        ValiConfig.STANDARD_MINER_ACCOUNT_SIZES) and confirmed_collateral_pct (the collateral percentage the
        miner confirmed from GET /account/quote, as a fraction: 0.014 = 1.4%) come from vanta-cli 3.4.0 on. Before the
        drawdown tiers' start the size follows the collateral and no account_size is taken. From the start an opening
        needs all three, and leverage_tier must be ValiConfig.STANDARD_MINER_LEVERAGE_TIER (3, Boost II), and an
        opening while the launch promotion runs takes its discount, once per miner_coldkey;
        whenever confirmed_collateral_pct is sent, the opening is refused if the percentage is now higher.
        burn_collateral and netuid, when sent, are the miner's consent to an opening that burns its deposited
        collateral and the subnet the request is for (an opening under the burn rules from a deposit needs both:
        burn_collateral true and the validator's netuid). burn_extrinsics (substrate extrinsic hashes) and
        burn_tx_hashes (EVM transaction hashes), at most ValiConfig.STANDARD_MINER_MAX_BURN_TXS in all, with netuid,
        are the burns of a miner that burned the theta itself instead: the account opens on what they burned on
        miner_hotkey and this subnet, read from the chain once final (vali_objects/contract/miner_burn.py), with
        nothing deposited; a burn that does not open an account now stays the hotkey's and can be sent again.
        burn_blocks, not signed, maps each of burn_extrinsics to the block it landed in, so the opening can be signed
        with the burn before it is submitted. An opening carrying burns stays valid
        ValiConfig.STANDARD_MINER_BURN_OPEN_TTL_MS (an hour) after its timestamp and across a restart of this server. referral_hotkey, when sent, is the permissionless entity miner that
        referred the miner, recorded on the account for good. The signature is the coldkey's over the sorted JSON of an
        action,
        "account_open", which is not sent, and leverage_tier, miner_coldkey, miner_hotkey, nonce, timestamp and
        whichever of the optional fields the request carries; a request carrying none of them may be signed without
        the action (vanta-cli before 3.4.0). hotkey_signature is the hotkey's signature of the same message; only a
        request naming burns goes without it. nonce and timestamp are single use within the NonceManager window, so
        every request is freshly signed; an opening bound to burns (burn_extrinsics or burn_tx_hashes) is valid an hour
        and across a restart, its nonce is used only once it opens or is refused for good (the 400 says "retry"), and
        one signed before the newest received for its hotkey is refused. Sending the request again for an opened
        account finishes an opening that did not finish and returns the account, whatever terms it carries.
        A rejection is a 400 with the reason; a validator service that did not answer the opening itself is a 503.
        """
        if not self.contract_manager:
            return jsonify({'error': 'Collateral operations not available'}), 503

        try:
            if not request.is_json:
                return jsonify({'error': 'Content-Type must be application/json'}), 400

            data = request.get_json(silent=True)
            if not data or not isinstance(data, dict):
                return jsonify({'error': 'Invalid JSON body'}), 400

            vanta_cli_version = (
                data.get('version')
                or data.get('ptncli_version')
                or '0.0.0'
            )
            vanta_cli_error = self.check_vanta_cli_version(vanta_cli_version)
            if vanta_cli_error:
                return jsonify({'error': vanta_cli_error}), 400

            required_fields = ['miner_coldkey', 'miner_hotkey', 'leverage_tier', 'nonce', 'timestamp', 'signature']
            missing_fields = [field for field in required_fields if field not in data]
            if missing_fields:
                return jsonify({'error': f'Missing required fields: {", ".join(missing_fields)}'}), 400

            leverage_tier = data['leverage_tier']
            if not ValiConfig.is_valid_standard_leverage_tier(leverage_tier):
                return jsonify({'error': f'leverage_tier must be one of {list(ValiConfig.STANDARD_LEVERAGE_TIERS)}'}), 400

            # The terms the miner chose, sent and signed by vanta-cli 3.4.0 on; an older request carries none
            chosen_terms = {field: data[field] for field in ("drawdown_tier", "account_size",
                                                             "confirmed_collateral_pct") if field in data}
            if "drawdown_tier" in chosen_terms and (
                    not isinstance(chosen_terms["drawdown_tier"], str)
                    or chosen_terms["drawdown_tier"] not in ValiConfig.STANDARD_MINER_DRAWDOWN_TIERS):
                return jsonify({'error': f'drawdown_tier must be one of {list(ValiConfig.STANDARD_MINER_DRAWDOWN_TIERS)}'}), 400
            sizes = ValiConfig.STANDARD_MINER_ACCOUNT_SIZES
            if "account_size" in chosen_terms and (
                    not isinstance(chosen_terms["account_size"], int) or isinstance(chosen_terms["account_size"], bool)
                    or chosen_terms["account_size"] not in sizes):
                return jsonify({'error': f'account_size must be one of {list(sizes)}'}), 400
            if ("confirmed_collateral_pct" in chosen_terms
                    and not is_valid_confirmed_collateral_pct(chosen_terms["confirmed_collateral_pct"])):
                return jsonify({'error': f'confirmed_collateral_pct must be a fraction above 0 and at most '
                                         f'{highest_quoted_collateral_pct():g}'}), 400

            try:
                keypair = Keypair(ss58_address=data['miner_coldkey'])
                Keypair(ss58_address=data['miner_hotkey'])
                signature = bytes.fromhex(str(data['signature']).removeprefix('0x'))
                timestamp = int(data['timestamp'])
            except Exception:
                return jsonify({'error': 'miner_coldkey and miner_hotkey must be SS58 addresses, '
                                         'signature a hex string and timestamp an integer'}), 400

            signed_fields = {
                "leverage_tier": leverage_tier,
                "miner_coldkey": data['miner_coldkey'],
                "miner_hotkey": data['miner_hotkey'],
                "nonce": data['nonce'],
                "timestamp": data['timestamp'],
                **chosen_terms,
            }
            if 'burn_collateral' in data:
                # The miner's consent to an opening that burns its collateral, signed with the rest
                if not isinstance(data['burn_collateral'], bool):
                    return jsonify({'error': 'burn_collateral must be true or false'}), 400
                signed_fields["burn_collateral"] = data['burn_collateral']
            if 'netuid' in data:
                # The subnet the request is for, signed with the rest: an opening that burns needs it
                if not isinstance(data['netuid'], int) or isinstance(data['netuid'], bool):
                    return jsonify({'error': 'netuid must be an integer'}), 400
                signed_fields["netuid"] = data['netuid']
            if 'referral_hotkey' in data:
                # The permissionless entity miner the miner names as its referral, signed with the rest so no one
                # else can attach one to the account
                try:
                    Keypair(ss58_address=data['referral_hotkey'])
                except Exception:
                    return jsonify({'error': 'referral_hotkey must be an SS58 address'}), 400
                signed_fields["referral_hotkey"] = data['referral_hotkey']
            # The burns the miner made itself, which its account opens on, signed with the rest: EVM transactions
            # (burn_tx_hashes) and substrate extrinsics (burn_extrinsics, by extrinsic hash, so the opening can be
            # signed before the burn is submitted)
            for field in ('burn_tx_hashes', 'burn_extrinsics'):
                if field in data:
                    burns = data[field]
                    if (not isinstance(burns, list) or not burns
                            or len(burns) > ValiConfig.STANDARD_MINER_MAX_BURN_TXS
                            or any(normalize_tx_hash(burn) is None for burn in burns)):
                        return jsonify({'error': f'{field} must be a list of 1 to '
                                                 f'{ValiConfig.STANDARD_MINER_MAX_BURN_TXS} hashes '
                                                 f'(0x and 64 hex digits)'}), 400
                    signed_fields[field] = burns
            # Where each burn extrinsic landed. Not signed: it only says where to look, and the extrinsic found there
            # must be the signed one
            if 'burn_blocks' in data:
                blocks = data['burn_blocks']
                if (not isinstance(blocks, dict) or 'burn_extrinsics' not in data
                        or any(normalize_tx_hash(key) is None or normalize_tx_hash(value) is None
                               for key, value in blocks.items())):
                    return jsonify({'error': 'burn_blocks must map each of burn_extrinsics to the hash of the block it '
                                             'landed in (0x and 64 hex digits)'}), 400
            # The signature covers the action, account_open, too; a request with none of the optional fields (vanta-cli
            # before 3.4.0) may be signed without it
            optional_sent = bool(chosen_terms) or any(
                field in data for field in ("burn_collateral", "netuid", "referral_hotkey", "burn_tx_hashes",
                                            "burn_extrinsics"))
            messages = [{**signed_fields, "action": "account_open"}] + ([] if optional_sent else [signed_fields])
            is_valid = False
            for message in messages:
                try:
                    if keypair.verify(json.dumps(message, sort_keys=True).encode('utf-8'), signature):
                        is_valid = True
                        break
                except ValueError:  # a signature of the wrong length
                    break
            if not is_valid:
                return jsonify({'error': 'Invalid signature. Account opening request unauthorized'}), 401

            # An opening on deposited collateral is signed by the hotkey too; burns are read for the hotkey they name
            bound_to_burns = 'burn_tx_hashes' in data or 'burn_extrinsics' in data
            if not bound_to_burns:
                if 'hotkey_signature' not in data:
                    return jsonify({'error': f'Missing required field: hotkey_signature (update vanta-cli to {VANTA_CLI_VERSION}: {ValiConfig.VANTA_CLI_UPDATE_STEPS})'}), 400
                coldkey_signed = json.dumps(message, sort_keys=True).encode('utf-8')
                if not self._signed_by_hotkey(data['miner_hotkey'], coldkey_signed, data['hotkey_signature']):
                    return jsonify({'error': 'Invalid hotkey signature. Account opening request unauthorized'}), 401

            owns_hotkey = self._verify_coldkey_owns_hotkey(data['miner_coldkey'], data['miner_hotkey'])
            if not owns_hotkey:
                return jsonify({'error': 'Coldkey does not own the specified hotkey'}), 403

            nonce_key = f"{data['miner_coldkey']}::{data['miner_hotkey']}"
            # An opening bound to the miner's own burns stays valid for STANDARD_MINER_BURN_OPEN_TTL_MS and across a
            # restart, and one refused may be sent again as it is (a hotkey opens one account for good, on terms its
            # coldkey signed, so a replay changes nothing); any other, 5 minutes and once
            nonces = self.burn_open_nonce_manager if bound_to_burns else self.nonce_manager
            nonce_ok, nonce_error = nonces.is_valid_request(
                address=nonce_key,
                nonce=str(data['nonce']),
                timestamp=timestamp
            )
            if not nonce_ok:
                return jsonify({'error': f'{nonce_error}'}), 401
            # Only a request whose timestamp and nonce passed counts as the hotkey's newest opening
            if bound_to_burns and not self._newest_burn_open(data['miner_hotkey'], timestamp):
                return jsonify({'error': 'A newer opening was signed for this hotkey; send that one'}), 401
        except Exception as e:
            logger.error(f"Error validating account opening request: {e}")
            return jsonify({'error': 'Internal server error processing account opening'}), 500

        try:
            opened, message, account = self.contract_manager.open_standard_miner_account(
                data['miner_hotkey'], leverage_tier, coldkey=data['miner_coldkey'],
                burn_consent=data.get('burn_collateral') is True, netuid=data.get('netuid'),
                referral_hotkey=data.get('referral_hotkey'), **chosen_terms,
                **{field: data[field] for field in ('burn_tx_hashes', 'burn_extrinsics', 'burn_blocks')
                   if field in data})
        except Exception as e:
            logger.error(f"Account opening for {data['miner_hotkey']} could not be processed: {e}")
            opened, message = False, None
        retry = message is None or (isinstance(account, dict) and account.get('retry') is True)
        if not opened and bound_to_burns and retry:
            # Refused before anything was taken (the burns are only read), by what may pass later: the same request may
            # be sent again, for example once its burns are final or its hotkey is in the metagraph
            nonces.release(nonce_key, str(data['nonce']))
        if message is None:
            return jsonify({'successfully_processed': False,
                            'error_message': 'A validator service did not answer; try again shortly'}), 503
        if not opened:
            reply = {'successfully_processed': False, 'error_message': message}
            if bound_to_burns:
                reply['retry'] = retry
                if isinstance(account, dict):
                    reply.update({field: account[field] for field in ('code', 'shortfall_theta', 'retry_after_s')
                                  if field in account})
            return jsonify(reply), 400
        return jsonify({'successfully_processed': True, 'success_message': message, 'account': account})

    def _newest_burn_open(self, hotkey: str, timestamp: int) -> bool:
        """Whether an opening bound to burns signed at timestamp is the hotkey's newest seen, recording it if so."""
        now_ms = TimeUtil.now_in_millis()
        with self._burn_open_newest_lock:
            if self._burn_open_newest.get(hotkey, timestamp) > timestamp:
                return False
            self._burn_open_newest[hotkey] = timestamp
            if len(self._burn_open_newest) > 10_000:
                self._burn_open_newest = {key: at for key, at in self._burn_open_newest.items()
                                          if now_ms - at < ValiConfig.STANDARD_MINER_BURN_OPEN_TTL_MS}
        return True

    def update_profile(self):
        """
        Set or clear the display name an account shows on the dashboard, any kind of account: a regular miner, a
        standard account (a permissionless entity miner's trader included), an entity or permissionless entity miner
        hotkey, or an entity subaccount. Processed by the mothership; the other validators take it from its checkpoint.

        Example:
        curl -X POST http://localhost:48888/profile \\
          -H "Content-Type: application/json" \\
          -d '{
            "miner_coldkey": "5FxY...",
            "miner_hotkey": "5GhDr...",
            "display_name": "Alpha Desk",
            "network": "finney",
            "nonce": "a-single-use-string",
            "timestamp": 1700000000000,
            "signature": "<the coldkey signature, hex without 0x>"
          }'

        miner_hotkey is the account's hotkey; for a subaccount its synthetic hotkey (<entity_hotkey>_<subaccount_id>),
        signed by the entity's coldkey. Otherwise miner_coldkey must own miner_hotkey on chain. display_name is 1 to
        DISPLAY_NAME_MAX_LENGTH printable characters (stored NFKC normalized without surrounding whitespace) and not
        held by another account in any case, or null to clear it. network must be this validator's. The signature is
        the coldkey's over the sorted JSON of an action, "set_display_name", which is not sent, and display_name,
        miner_coldkey, miner_hotkey, network, nonce and timestamp, as sent; nonce and timestamp are single use within
        the NonceManager window.
        """
        try:
            if not request.is_json:
                return jsonify({'error': 'Content-Type must be application/json'}), 400

            data = request.get_json(silent=True)
            if not data or not isinstance(data, dict):
                return jsonify({'error': 'Invalid JSON body'}), 400

            vanta_cli_error = self.check_vanta_cli_version(data.get('version') or '0.0.0')
            if vanta_cli_error:
                return jsonify({'error': vanta_cli_error}), 400

            required_fields = ['miner_coldkey', 'miner_hotkey', 'display_name', 'network', 'nonce', 'timestamp',
                               'signature']
            for field in required_fields:
                if field not in data:
                    return jsonify({'error': f'Missing required field: {field} (update vanta-cli to {VANTA_CLI_VERSION}: {ValiConfig.VANTA_CLI_UPDATE_STEPS})'}), 400

            # network binds the signed request to one network
            if data['network'] != self.network:
                return jsonify({'error': f"This request is for network {data['network']}; this validator serves {self.network}"}), 400

            display_name = None
            if data['display_name'] is not None:
                display_name, name_error = normalize_display_name(data['display_name'])
                if name_error:
                    return jsonify({'error': name_error}), 400

            hotkey = data['miner_hotkey']
            try:
                keypair = Keypair(ss58_address=data['miner_coldkey'])
                if not isinstance(hotkey, str):
                    raise ValueError("miner_hotkey must be a string")
                # A subaccount is signed for by its entity's coldkey
                owner_hotkey = parse_synthetic_hotkey(hotkey)[0] if is_synthetic_hotkey(hotkey) else hotkey
                Keypair(ss58_address=owner_hotkey)
                signature = bytes.fromhex(data['signature'])
                timestamp = int(data['timestamp'])
            except Exception:
                return jsonify({'error': 'miner_coldkey must be an SS58 address, miner_hotkey an SS58 address or a '
                                         'subaccount hotkey, signature a hex string and timestamp an integer'}), 400

            message = json.dumps({
                "action": "set_display_name",
                "display_name": data['display_name'],
                "miner_coldkey": data['miner_coldkey'],
                "miner_hotkey": hotkey,
                "network": data['network'],
                "nonce": data['nonce'],
                "timestamp": data['timestamp'],
            }, sort_keys=True).encode('utf-8')
            try:
                is_valid = keypair.verify(message, signature)
            except ValueError:  # a signature of the wrong length
                is_valid = False
            if not is_valid:
                return jsonify({'error': 'Invalid signature. Profile update request unauthorized'}), 401

            nonce_ok, nonce_error = self.nonce_manager.is_valid_request(
                address=f"{data['miner_coldkey']}::{hotkey}::set_display_name",
                nonce=str(data['nonce']),
                timestamp=timestamp
            )
            if not nonce_ok:
                return jsonify({'error': f'{nonce_error}'}), 401

            if owner_hotkey != hotkey:
                if not self._entity_client:
                    return jsonify({'error': 'Entity management not available'}), 503
                if self._entity_client.get_subaccount_info_for_synthetic(hotkey) is None:
                    return jsonify({'error': f'Subaccount {hotkey} not found'}), 404
            if not self._verify_coldkey_owns_hotkey(data['miner_coldkey'], owner_hotkey):
                return jsonify({'error': 'Coldkey does not own the specified hotkey'}), 403
        except Exception as e:
            logger.error(f"Error validating profile update request: {e}")
            return jsonify({'error': 'Internal server error processing profile update'}), 500

        try:
            done, result = self._miner_account_client.set_display_name(hotkey, display_name)
        except Exception as e:
            logger.error(f"Profile update for {hotkey} could not be processed: {e}")
            return jsonify({'successfully_processed': False,
                            'error_message': 'A validator service did not answer; try again shortly'}), 503
        if not done:
            return jsonify({'successfully_processed': False, 'error_message': result}), 400
        return jsonify({'successfully_processed': True, 'success_message': result, 'display_name': display_name})

    def close_account(self):
        """
        Close the account of a standard miner that burned its collateral at opening, for good: every position closed,
        no slash, and the refund decided (its opening cost in dollars when its net PnL since funded exceeds it, paid
        over ValiConfig.STANDARD_MINER_REFUND_PAYOUT_DAYS days; else nothing). Processed by the mothership. An account
        that keeps its collateral in the contract closes by withdrawing into it instead.

        Example:
        curl -X POST http://localhost:48888/account/close \\
          -H "Content-Type: application/json" \\
          -d '{
            "miner_coldkey": "5FxY...",
            "miner_hotkey": "5GhDr...",
            "netuid": 8,
            "nonce": "a-single-use-string",
            "timestamp": 1700000000000,
            "signature": "<the coldkey signature, hex without 0x>",
            "version": "3.2.0"
          }'

        The signature is the coldkey's over the sorted JSON of close_account (true), miner_coldkey, miner_hotkey, netuid
        (the subnet: 8 on mainnet, 116 on testnet), nonce and timestamp; nonce and timestamp are single use within the
        NonceManager window. Every position must be closed first. A rejection is a 400 with the reason; a validator
        service that did not answer is a 503.
        """
        if not self.contract_manager:
            return jsonify({'error': 'Collateral operations not available'}), 503

        try:
            if not request.is_json:
                return jsonify({'error': 'Content-Type must be application/json'}), 400

            data = request.get_json(silent=True)
            if not data or not isinstance(data, dict):
                return jsonify({'error': 'Invalid JSON body'}), 400

            vanta_cli_error = self.check_vanta_cli_version(data.get('version') or data.get('ptncli_version') or '0.0.0')
            if vanta_cli_error:
                return jsonify({'error': vanta_cli_error}), 400

            required_fields = ['miner_coldkey', 'miner_hotkey', 'netuid', 'nonce', 'timestamp', 'signature']
            missing_fields = [field for field in required_fields if field not in data]
            if missing_fields:
                return jsonify({'error': f'Missing required fields: {", ".join(missing_fields)}'}), 400

            try:
                keypair = Keypair(ss58_address=data['miner_coldkey'])
                Keypair(ss58_address=data['miner_hotkey'])
                signature = bytes.fromhex(data['signature'])
                timestamp = int(data['timestamp'])
                if isinstance(data['netuid'], bool) or not isinstance(data['netuid'], int):
                    raise ValueError("netuid")
            except Exception:
                return jsonify({'error': 'miner_coldkey and miner_hotkey must be SS58 addresses, signature a hex '
                                         'string, timestamp and netuid integers'}), 400

            # close_account and the subnet are part of what is signed, so no other request's signature, and no request
            # signed for another network, closes an account
            signed = json.dumps({
                "close_account": True,
                "miner_coldkey": data['miner_coldkey'],
                "miner_hotkey": data['miner_hotkey'],
                "netuid": data['netuid'],
                "nonce": data['nonce'],
                "timestamp": data['timestamp']
            }, sort_keys=True).encode('utf-8')
            try:
                is_valid = keypair.verify(signed, signature)
            except ValueError:  # a signature of the wrong length
                is_valid = False
            if not is_valid:
                return jsonify({'error': 'Invalid signature. Account close request unauthorized'}), 401

            # The cheap checks before the chain is asked who owns the hotkey
            nonce_ok, nonce_error = self.nonce_manager.is_valid_request(
                address=f"{data['miner_coldkey']}::{data['miner_hotkey']}",
                nonce=str(data['nonce']),
                timestamp=timestamp
            )
            if not nonce_ok:
                return jsonify({'error': f'{nonce_error}'}), 401
            record = self._miner_account_client.get_standard_account(data['miner_hotkey'])
            if record is None or not record.burns_collateral:
                return jsonify({'successfully_processed': False,
                                'error_message': 'This hotkey has no account that closes this way (an account that '
                                                 'keeps its collateral closes by withdrawing into it)'}), 400

            if not self._verify_coldkey_owns_hotkey(data['miner_coldkey'], data['miner_hotkey']):
                return jsonify({'error': 'Coldkey does not own the specified hotkey'}), 403
        except Exception as e:
            logger.error(f"Error validating account close request: {e}")
            return jsonify({'error': 'Internal server error processing account close'}), 500

        try:
            closed, message, account = self.contract_manager.close_standard_miner_account(data['miner_hotkey'],
                                                                                          data['netuid'])
        except Exception as e:
            logger.error(f"Account close for {data['miner_hotkey']} could not be processed: {e}")
            return jsonify({'successfully_processed': False,
                            'error_message': 'A validator service did not answer; try again shortly'}), 503
        if not closed:
            return jsonify({'successfully_processed': False, 'error_message': message}), 400
        return jsonify({'successfully_processed': True, 'success_message': message, 'account': account})

    def update_asset_selection(self):
        """
        Update (override) a miner's asset class selection. Requires tier 300 access.

        Unlike the miner-facing POST /asset-selection endpoint (which is immutable once set),
        this endpoint overwrites the existing selection. Supports a single hotkey or a bulk list
        of hotkeys, all updated to the same new asset selection. The transaction is logged with
        the old and new selection.

        Example (single):
        curl -X POST http://localhost:48888/asset-selection/update/ \\
          -H "Authorization: Bearer YOUR_API_KEY" \\
          -H "Content-Type: application/json" \\
          -d '{"asset_selection": "forex", "miner_hotkeys": "5GhDr..."}'

        Example (bulk):
        curl -X POST http://localhost:48888/asset-selection/update/ \\
          -H "Authorization: Bearer YOUR_API_KEY" \\
          -H "Content-Type: application/json" \\
          -d '{"asset_selection": "crypto", "miner_hotkeys": ["5GhDr...", "5FxY..."]}'
        """
        # Check API key authentication
        api_key = self._get_api_key_safe()
        if not self.is_valid_api_key(api_key):
            return jsonify({'error': 'Unauthorized access'}), 401

        # Check if API key has tier 300 access
        if not self.can_access_tier(api_key, 300):
            return jsonify({'error': 'Asset selection update endpoint requires tier 300 access'}), 403

        # Check if asset selection client is available
        if not self._asset_selection_client:
            return jsonify({'error': 'Asset selection data not available'}), 503

        try:
            # Parse JSON request
            if not request.is_json:
                return jsonify({'error': 'Content-Type must be application/json'}), 400

            data = request.get_json()
            if not data:
                return jsonify({'error': 'Invalid JSON body'}), 400

            # Validate asset_selection
            asset_selection = data.get('asset_selection')
            if asset_selection == "hl_all":
                asset_selection = "all_markets"

            if not asset_selection or not isinstance(asset_selection, str):
                return jsonify({'error': 'Missing or invalid required field: asset_selection (string)'}), 400

            if not MinerAssetClass.is_valid(asset_selection):
                return jsonify({'error': f'Invalid asset class: {asset_selection}'}), 400

            # Accept a single hotkey or a list of hotkeys (also accept singular miner_hotkey)
            raw_hotkeys = data.get('miner_hotkeys', data.get('miner_hotkey'))
            if raw_hotkeys is None:
                return jsonify({'error': 'Missing required field: miner_hotkeys (string or list of strings)'}), 400
            if isinstance(raw_hotkeys, str):
                hotkeys = [raw_hotkeys]
            elif isinstance(raw_hotkeys, list) and all(isinstance(h, str) for h in raw_hotkeys):
                hotkeys = raw_hotkeys
            else:
                return jsonify({'error': 'miner_hotkeys must be a string or a list of strings'}), 400
            if not hotkeys:
                return jsonify({'error': 'miner_hotkeys list is empty'}), 400

            # Update each hotkey to the same new asset selection
            results = {}
            for hotkey in hotkeys:
                if is_synthetic_hotkey(hotkey):
                    success, message = self._entity_client.update_subaccount_asset_selection(hotkey, asset_selection)
                    results[hotkey] = {'successfully_processed': success, 'error_message': message if not success else None}
                else:
                    results[hotkey] = self._asset_selection_client.process_asset_selection_request(
                        asset_selection=asset_selection,
                        miner=hotkey,
                        overwrite=True
                    )

            total_updated = sum(1 for r in results.values() if r.get('successfully_processed'))
            logger.info(
                f"[REST] Asset selection update to '{asset_selection}' for {len(hotkeys)} hotkey(s); "
                f"{total_updated} succeeded"
            )

            return jsonify({
                'status': 'success',
                'asset_selection': asset_selection,
                'results': results,
                'total_updated': total_updated,
                'total_requested': len(hotkeys),
                'timestamp': TimeUtil.now_in_millis()
            })

        except Exception as e:
            logger.error(f"Error processing asset selection update: {e}")
            return jsonify({'error': 'Internal server error processing asset selection update'}), 500

    def get_miner_selections(self):
        """Get all miner asset selection data."""
        try:
            # Check API key authentication
            api_key = self._get_api_key_safe()

            # Check if the API key is valid
            if not self.is_valid_api_key(api_key):
                return jsonify({'error': 'Unauthorized access'}), 401

            # Check if asset selection client is available
            if not self._asset_selection_client:
                return jsonify({'error': 'Asset selection data not available'}), 503

            # Get all miner selection data using the getter method
            selections_data = self._asset_selection_client.get_all_miner_selections()

            return jsonify({
                'miner_selections': selections_data,
                'total_miners': len(selections_data),
                'timestamp': TimeUtil.now_in_millis()
            })

        except Exception as e:
            logger.error(f"Error retrieving miner selections: {e}")
            return jsonify({'error': 'Internal server error retrieving miner selections'}), 500

    # ============================================================================
    # ACCOUNT MANAGEMENT ENDPOINTS
    # ============================================================================

    def rebuild_miner_account(self, hotkey):
        """
        Rebuild a miner's account state from position history.

        Supports preview mode (default) which computes the rebuilt state without persisting,
        and an optional open_ms_after filter to only include positions opened after a timestamp.

        Requires an admin API key (ValiConfig.ADMIN_API_TIER). preview is a boolean (default true) and
        open_ms_after an integer or null.

        Example:
        curl -X POST http://localhost:48888/admin/rebuild-account/<hotkey> \\
          -H "Authorization: Bearer YOUR_API_KEY" \\
          -H "Content-Type: application/json" \\
          -d '{"open_ms_after": 1700000000000, "preview": true}'
        """
        # Auth check - admin tier required
        api_key = self._get_api_key_safe()
        if not self.is_valid_api_key(api_key):
            return jsonify({'error': 'Unauthorized access'}), 401
        if not self.can_access_tier(api_key, ValiConfig.ADMIN_API_TIER):
            return jsonify({'error': f'Rebuild endpoint requires tier {ValiConfig.ADMIN_API_TIER} access'}), 403

        try:
            # Parse request body
            data = request.get_json(silent=True)
            if data is None:
                data = {}
            if not isinstance(data, dict):
                return jsonify({'error': 'Request body must be a JSON object'}), 400
            open_ms_after = data.get('open_ms_after')
            preview = data.get('preview', True)
            if not isinstance(preview, bool):
                return jsonify({'error': 'preview must be a boolean'}), 400
            if open_ms_after is not None and (isinstance(open_ms_after, bool) or not isinstance(open_ms_after, int)):
                return jsonify({'error': 'open_ms_after must be an integer or null'}), 400

            # Snapshot original account
            original_account = self._miner_account_client.get_account(hotkey)
            if original_account is None:
                return jsonify({'error': f'No account found for hotkey {hotkey}'}), 404

            # Fetch positions
            positions = self._position_client.get_positions_for_one_hotkey(hotkey)

            # Filter by open_ms_after if provided
            if open_ms_after is not None:
                positions = [p for p in positions if p.open_ms >= open_ms_after]

            if preview:
                computed = MinerAccountManager.compute_account_state_from_positions(positions, hotkey)
                account_size = original_account.get_account_size()
                computed.collateral_records = [CollateralRecord(
                    account_size=account_size,
                    account_size_theta=account_size / ValiConfig.COST_PER_THETA,
                    update_time_ms=0,
                    is_first_record=True,
                )]
                computed.asset_class = original_account.asset_class
                computed.miner_bucket = original_account.miner_bucket
                computed.hl_address = original_account.hl_address
                rebuilt_account = computed.to_dict()
            else:
                # Actual rebuild - persists to disk, preserving bucket and max_return
                self._miner_account_client.rebuild_account_state_from_positions(hotkey, positions)
                rebuilt_account_obj = self._miner_account_client.get_account(hotkey)
                rebuilt_account = rebuilt_account_obj.to_dict() if rebuilt_account_obj else None

            return jsonify({
                'status': 'success',
                'preview': preview,
                'position_count': len(positions),
                'original_account': original_account.to_dict(),
                'rebuilt_account': rebuilt_account
            })

        except Exception as e:
            logger.error(f"Error rebuilding miner account for {hotkey}: {e}")
            logger.error(traceback.format_exc())
            return jsonify({'error': f'Internal server error: {str(e)}'}), 500

    def wipe_hotkey(self, hotkey: str):
        """
        Wipe a miner's positions, challenge period status, perf/debt ledgers, and account state.
        Requires tier 300 access.

        Example:
        curl -X POST http://localhost:48888/wipe/<hotkey> \\
          -H "Authorization: Bearer YOUR_API_KEY" \\
          -H "Content-Type: application/json" \\
          -d '{
            "position_uuids_to_delete": [],
            "position_uuids_to_archive": [],
            "wipe_positions": false,
            "reopen_force_closed_orders": false
          }'

        The UUID fields are lists of strings and the flags booleans (400 otherwise).
        """
        if self.is_mainnet:
            return jsonify({'error': 'Wipe endpoint is not available on mainnet'}), 403

        api_key = self._get_api_key_safe()
        if not self.is_valid_api_key(api_key):
            return jsonify({'error': 'Unauthorized access'}), 401
        if not self.can_access_tier(api_key, 300):
            return jsonify({'error': 'Wipe endpoint requires tier 300 access'}), 403

        try:
            data = request.get_json(silent=True)
            if data is None:
                data = {}
            if not isinstance(data, dict):
                return jsonify({'error': 'Request body must be a JSON object'}), 400
            # Field formats: lists of position UUID strings and booleans
            for name in ('position_uuids_to_delete', 'position_uuids_to_archive'):
                value = data.get(name, [])
                if not isinstance(value, list) or not all(isinstance(u, str) for u in value):
                    return jsonify({'error': f'{name} must be a list of strings'}), 400
            for name in ('wipe_positions', 'reopen_force_closed_orders'):
                if not isinstance(data.get(name, False), bool):
                    return jsonify({'error': f'{name} must be a boolean'}), 400
            result = self._position_client.wipe_hotkey(
                hotkey,
                position_uuids_to_delete=data.get('position_uuids_to_delete', []),
                position_uuids_to_archive=data.get('position_uuids_to_archive', []),
                wipe_positions=data.get('wipe_positions', False),
                reopen_force_closed_orders=data.get('reopen_force_closed_orders', False),
            )
            return jsonify({'status': 'success', **result})
        except Exception as e:
            logger.error(f"Error wiping hotkey {hotkey}: {e}")
            logger.error(traceback.format_exc())
            return jsonify({'error': f'Internal server error: {str(e)}'}), 500

    def reset_hotkey(self, hotkey: str):
        """
        Admin reset of a miner: deletes all positions, wipes perf/debt ledgers, removes
        any active elimination, clears its challenge period drawdown (the EOD high-water mark
        included) and pro stats, and optionally updates the account size. account_size is
        only accepted for entity subaccounts, where it is mirrored into the EntityManager's
        SubaccountInfo (not just the MinerAccount record); regular miner account sizes are
        derived from actual on-chain collateral and cannot be set here.
        Requires tier 500 access.

        Optional JSON body:
          account_size: float -- USD account size (subaccounts only)
          move_to_funded: bool -- move a SUBACCOUNT_CHALLENGE miner to SUBACCOUNT_FUNDED (default false)

        Example:
        curl -X POST http://localhost:48888/admin/reset/<hotkey> \\
          -H "Authorization: Bearer YOUR_API_KEY" \\
          -H "Content-Type: application/json" \\
          -d '{"account_size": 75000.0}'
        """
        api_key = self._get_api_key_safe()
        if not self.is_valid_api_key(api_key):
            return jsonify({'error': 'Unauthorized access'}), 401
        if not self.can_access_tier(api_key, 500):
            return jsonify({'error': 'Reset hotkey endpoint requires tier 500 access'}), 403

        data = request.get_json(silent=True) or {}
        account_size = data.get('account_size')
        move_to_funded = data.get('move_to_funded')
        if move_to_funded is None:
            move_to_funded = False
        elif not isinstance(move_to_funded, bool):
            return jsonify({'error': f'move_to_funded must be a boolean, got "{move_to_funded}"'}), 400
        is_subaccount = is_synthetic_hotkey(hotkey)
        if account_size is not None:
            try:
                account_size = float(account_size)
            except (TypeError, ValueError):
                return jsonify({'error': 'account_size must be a number'}), 400
            if not math.isfinite(account_size) or account_size <= 0:
                return jsonify({'error': 'account_size must be a finite positive number'}), 400
            if not is_subaccount:
                return jsonify({
                    'error': 'account_size can only be set for entity subaccounts; '
                             'regular miner account size is derived from on-chain collateral'
                }), 400
            if not self._entity_client:
                return jsonify({'error': 'account_size update requires the entity client, which is unavailable'}), 500

        if move_to_funded:
            try:
                standard_miner = not is_subaccount and isinstance(
                    self._miner_account_client.get_standard_account(hotkey), StandardMinerAccount)
            except Exception as e:
                return jsonify({'error': f'Could not read the account of {hotkey}: {e}'}), 503
            if not is_subaccount and not standard_miner:
                return jsonify({'error': 'move_to_funded can only be set for entity subaccounts and standard miners'}), 400
            # The bucket the reset leaves the miner in: an elimination is reverted to the bucket before it
            history = self._challenge_period_client.get_bucket_history(hotkey) or []
            buckets = [entry['bucket'] for entry in history]
            if buckets[-1:] == [MinerBucket.ELIMINATED.value] and len(buckets) >= 2:
                buckets.pop()
            if buckets[-1:] != [MinerBucket.SUBACCOUNT_CHALLENGE.value]:
                return jsonify({
                    'error': f'move_to_funded requires {hotkey} to be in {MinerBucket.SUBACCOUNT_CHALLENGE.value}, '
                             f'found {buckets[-1] if buckets else None}'
                }), 400

        try:
            closed_by_miner = self._closed_by_its_miner(hotkey)
            if closed_by_miner:
                return jsonify({'error': closed_by_miner}), 400
            result = self._position_client.wipe_hotkey(hotkey, wipe_positions=True)
            self._perf_ledger_client.wipe_miners_perf_ledgers([hotkey], wipe_frozen=True)
            self._debt_ledger_client.delete_debt_ledger(hotkey)
            self._elimination_client.remove_elimination(hotkey)
            self._challenge_period_client.revert_elimination(hotkey)
            if not is_subaccount:
                self._miner_account_client.reopen_standard_account(hotkey, TimeUtil.now_in_millis())
            self._miner_account_client.reset_account(hotkey)

            if is_subaccount and self._entity_client:
                self._entity_client.restore_subaccount(hotkey)
            # Last of the reset, after the revert (which keeps a pro account's EOD high-water mark) and the account's
            # fresh day-open snapshot: the account starts again from its size, so no drawdown, high-water mark or pro
            # stats from before the reset is kept, and a refresh that read the account before it leaves it alone
            self._challenge_period_client.reset_drawdown(hotkey)

            if move_to_funded:
                bucket = self._challenge_period_client.get_miner_bucket(hotkey)
                if bucket != MinerBucket.SUBACCOUNT_CHALLENGE:
                    return jsonify({'error': f'Reset succeeded but {hotkey} is in '
                                             f'{bucket.value if bucket else None}, not moved to funded'}), 500
                success, message = self._challenge_period_client.admin_set_bucket(
                    hotkey, MinerBucket.SUBACCOUNT_FUNDED, TimeUtil.now_in_millis()
                )
                bucket = self._challenge_period_client.get_miner_bucket(hotkey)
                # An RPC retry of a move that already landed reports "already in" as a failure
                if not success and bucket != MinerBucket.SUBACCOUNT_FUNDED:
                    return jsonify({'error': f'Reset succeeded but failed to move {hotkey} to funded: {message}'}), 500
                result['bucket'] = bucket.value

            if account_size is not None:
                success, message = self._entity_client.update_subaccount_account_size(hotkey, account_size)
                if not success:
                    return jsonify({'error': f'Reset succeeded but failed to update account size for {hotkey}: {message}'}), 500
                result['account_size'] = account_size

            return jsonify({'status': 'success', **result})
        except Exception as e:
            logger.error(f"Error resetting hotkey {hotkey}: {e}")
            logger.error(traceback.format_exc())
            return jsonify({'error': f'Internal server error: {str(e)}'}), 500

    def update_drawdown_criteria(self):
        """
        Bulk update drawdown criteria for one or more synthetic hotkeys.
        Requires tier 500 access.

        Example:
        curl -X POST http://localhost:48888/admin/drawdown-criteria \\
          -H "Authorization: Bearer YOUR_API_KEY" \\
          -H "Content-Type: application/json" \\
          -d '{"<hotkey1>": "static", "<hotkey2>": "trailing"}'
        """
        api_key = self._get_api_key_safe()
        if not self.is_valid_api_key(api_key):
            return jsonify({'error': 'Unauthorized access'}), 401
        if not self.can_access_tier(api_key, 500):
            return jsonify({'error': 'Update drawdown criteria endpoint requires tier 500 access'}), 403

        data = request.get_json(silent=True)
        if not isinstance(data, dict) or not data:
            return jsonify({'error': 'Body must be a non-empty JSON object mapping hotkey to criteria'}), 400

        results = {}
        try:
            for hotkey, criteria in data.items():
                if criteria not in ('trailing', 'static'):
                    results[hotkey] = {'success': False, 'error': f'criteria must be "trailing" or "static", got "{criteria}"'}
                    continue

                entry = {'success': True, 'criteria': criteria}

                if is_synthetic_hotkey(hotkey) and self._entity_client:
                    success, msg = self._entity_client.update_subaccount_drawdown_criteria(hotkey, criteria)
                    if not success:
                        results[hotkey] = {'success': False, 'error': msg}
                        continue

                cp_success, cp_msg = self._challenge_period_client.update_drawdown_criteria(
                    hotkey, DrawdownCriteria(criteria)
                )
                if not cp_success:
                    entry['warning'] = f"challenge period: {cp_msg}"
                results[hotkey] = entry

            return jsonify({'status': 'success', 'results': results}), 200
        except Exception as e:
            logger.error(f"Error updating drawdown criteria: {e}")
            logger.error(traceback.format_exc())
            return jsonify({'error': f'Internal server error: {str(e)}'}), 500

    def set_miner_drawdown_stats(self, hotkey: str):
        """
        Overwrite a miner's cached drawdown fields, eod_hwm among them. Only the fields present
        in the body are changed; the rest are left as they are.
        Requires tier 500 access.

        Settable fields: daily_open_equity, daily_open_balance, eod_hwm, last_eod_equity, last_eod_checked_ms.
        - last_eod_checked_ms must be a UTC day boundary no later than today
        - daily_open_equity, daily_open_balance and last_eod_equity require last_eod_checked_ms to be today's open
        - daily_open_balance only on accounts whose daily loss limit is measured from it
        - eod_hwm cannot go below 1.0, last_eod_equity or daily_open_equity
        - "force": true is required when a change pushes a drawdown past its threshold or deepens
          the max_drawdown of a pro account or of an auto-promotion candidate

        Example:
        curl -X POST http://localhost:48888/admin/drawdown-stats/<hotkey> \\
          -H "Authorization: Bearer YOUR_API_KEY" \\
          -H "Content-Type: application/json" \\
          -d '{"eod_hwm": 1.03}'
        """
        api_key = self._get_api_key_safe()
        if not self.is_valid_api_key(api_key):
            return jsonify({'error': 'Unauthorized access'}), 401
        if not self.can_access_tier(api_key, 500):
            return jsonify({'error': 'Set drawdown stats endpoint requires tier 500 access'}), 403

        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({'error': 'Body must be a JSON object of drawdown fields'}), 400
        data = dict(data)
        force = data.pop('force', False)
        if not isinstance(force, bool):
            return jsonify({'error': f'force must be a boolean, got "{force}"'}), 400
        if not data:
            return jsonify({'error': f'Body must set at least one of {list(SETTABLE_DRAWDOWN_FIELDS)}'}), 400

        unknown = sorted(set(data) - set(SETTABLE_DRAWDOWN_FIELDS))
        if unknown:
            return jsonify({'error': f'{unknown} not settable, settable fields: {list(SETTABLE_DRAWDOWN_FIELDS)}'}), 400

        try:
            updates = {}
            for name, value in data.items():
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                    return jsonify({'error': f'{name} must be a finite number, got "{value}"'}), 400
                if name == 'last_eod_checked_ms':
                    if value != int(value) or value <= 0:
                        return jsonify({'error': f'{name} must be a positive integer, got "{value}"'}), 400
                    updates[name] = int(value)
                elif value <= 0:
                    return jsonify({'error': f'{name} must be a positive number, got "{value}"'}), 400
                else:
                    updates[name] = float(value)
        except OverflowError:
            return jsonify({'error': 'value out of range'}), 400

        try:
            success, message, drawdown = self._challenge_period_client.set_miner_drawdown_stats(hotkey, updates, force)
            if not success:
                return jsonify({'error': message}), 400

            return jsonify({
                'status': 'success',
                'hotkey': hotkey,
                'updates': updates,
                'drawdown': drawdown,
                'message': message,
            }), 200

        except Exception as e:
            logger.error(f"Error setting drawdown for {hotkey}: {e}")
            logger.error(traceback.format_exc())
            return jsonify({'error': f'Internal server error: {str(e)}'}), 500

    def force_deposit(self, hotkey: str):
        """
        Force a collateral deposit for a miner without a stake transfer.
        Used to reinstate miners wrongfully slashed.
        Requires tier 500 access.

        Required JSON body:
          amount: float (theta tokens), a finite positive JSON number
        The hotkey is an SS58 address.

        Example:
        curl -X POST http://localhost:48888/admin/force-deposit/<hotkey> \\
          -H "Authorization: Bearer YOUR_API_KEY" \\
          -H "Content-Type: application/json" \\
          -d '{"amount": 100.0}'
        """
        api_key = self._get_api_key_safe()
        if not self.is_valid_api_key(api_key):
            return jsonify({'error': 'Unauthorized access'}), 401
        if not self.can_access_tier(api_key, 500):
            return jsonify({'error': 'Force deposit endpoint requires tier 500 access'}), 403

        try:
            data = request.get_json(silent=True) or {}
            amount = data.get('amount')
            if amount is None:
                return jsonify({'error': 'Missing required field: amount'}), 400
            if isinstance(amount, bool) or not isinstance(amount, (int, float)) \
                    or not math.isfinite(amount) or amount <= 0:
                return jsonify({'error': 'amount must be a finite positive number'}), 400
            amount = float(amount)
            try:
                Keypair(ss58_address=hotkey)
            except Exception:
                return jsonify({'error': 'hotkey must be an SS58 address'}), 400

            self._contract_client.force_deposit(amount, hotkey)
            collateral_balance = self._contract_client.get_miner_collateral_balance(hotkey)
            if collateral_balance is None:
                return jsonify({'error': f'Could not retrieve collateral balance for {hotkey} after force deposit'}), 500
            account_size = min(ValiConfig.MAX_COLLATERAL_BALANCE_THETA, collateral_balance) * ValiConfig.COST_PER_THETA
            self._miner_account_client.set_miner_account_size(hotkey, collateral_balance, account_size=account_size)

            return jsonify({
                'status': 'success',
                'hotkey': hotkey,
                'amount': amount,
                'collateral_balance': collateral_balance,
                'account_size': account_size,
            }), 200

        except Exception as e:
            logger.error(f"Error force depositing for {hotkey}: {e}")
            logger.error(traceback.format_exc())
            return jsonify({'error': f'Internal server error: {str(e)}'}), 500

    def refresh_account_size(self, hotkey: str):
        """
        Refresh a miner's cached account size from their current on-chain collateral balance.
        Read-only -- no on-chain transaction is made.
        Requires tier 500 access.

        Example:
        curl -X POST http://localhost:48888/admin/refresh-account-size/<hotkey> \\
          -H "Authorization: Bearer YOUR_API_KEY"
        """
        api_key = self._get_api_key_safe()
        if not self.is_valid_api_key(api_key):
            return jsonify({'error': 'Unauthorized access'}), 401
        if not self.can_access_tier(api_key, 500):
            return jsonify({'error': 'Refresh account size endpoint requires tier 500 access'}), 403

        try:
            if not self._contract_client.refresh_miner_account_size(hotkey):
                return jsonify({'error': f'Could not retrieve collateral balance for {hotkey}'}), 500

            collateral_balance = self._contract_client.get_miner_collateral_balance(hotkey)
            if collateral_balance is None:
                return jsonify({'error': f'Could not retrieve collateral balance for {hotkey}'}), 500
            account_size = min(ValiConfig.MAX_COLLATERAL_BALANCE_THETA, collateral_balance) * ValiConfig.COST_PER_THETA

            return jsonify({
                'status': 'success',
                'hotkey': hotkey,
                'collateral_balance': collateral_balance,
                'account_size': account_size,
            }), 200

        except Exception as e:
            logger.error(f"Error refreshing account size for {hotkey}: {e}")
            logger.error(traceback.format_exc())
            return jsonify({'error': f'Internal server error: {str(e)}'}), 500

    def reset_account_snapshot(self, hotkey: str):
        """
        Reset a miner's daily open snapshot to their current balance/equity.
        Requires tier 500 access.

        Example:
        curl -X POST http://localhost:48888/admin/reset-snapshot/<hotkey> \\
          -H "Authorization: Bearer YOUR_API_KEY"
        """
        api_key = self._get_api_key_safe()
        if not self.is_valid_api_key(api_key):
            return jsonify({'error': 'Unauthorized access'}), 401
        if not self.can_access_tier(api_key, 500):
            return jsonify({'error': 'Reset snapshot endpoint requires tier 500 access'}), 403

        try:
            count = self._miner_account_client.take_account_snapshot(hotkey=hotkey, reset_snapshot=True)
            if count == 0:
                return jsonify({'error': f'No account found for hotkey {hotkey}'}), 404

            snapshot = self._miner_account_client.get_daily_open_snapshot(hotkey)
            return jsonify({'status': 'success', 'hotkey': hotkey, 'snapshot': snapshot}), 200
        except Exception as e:
            logger.error(f"Error resetting snapshot for {hotkey}: {e}")
            logger.error(traceback.format_exc())
            return jsonify({'error': f'Internal server error: {str(e)}'}), 500

    def set_account_size(self, hotkey: str):
        """
        Correct an entity subaccount's account size, in any bucket.
        Requires tier 500 access.

        On the pro track this sets pro_account_size (and the live account size outside
        PRO_CHALLENGE_TRANSITION), charging only the promotion fee above what was already assessed:
        100k standard -> 300k pro -> 500k pro pays for the 200k increase, not the full 400k.
        Off the pro track it sets the standard account size.

        Resetting the account afterwards (POST /admin/reset/<hotkey>) is recommended: the ledgers and
        daily snapshot were built against the old size, which can throw off drawdown checks.

        Required JSON body:
          account_size: float -- USD account size

        Example:
        curl -X POST http://localhost:48888/admin/account-size/<hotkey> \\
          -H "Authorization: Bearer YOUR_API_KEY" \\
          -H "Content-Type: application/json" \\
          -d '{"account_size": 500000}'
        """
        api_key = self._get_api_key_safe()
        if not self.is_valid_api_key(api_key):
            return jsonify({'error': 'Unauthorized access'}), 401
        if not self.can_access_tier(api_key, 500):
            return jsonify({'error': 'Account size endpoint requires tier 500 access'}), 403

        if not is_synthetic_hotkey(hotkey):
            return jsonify({'error': f'{hotkey} is not an entity subaccount'}), 400
        if not self._entity_client:
            return jsonify({'error': 'Entity management not available'}), 503

        data = request.get_json(silent=True) or {}
        account_size = data.get('account_size')
        if (isinstance(account_size, bool) or not isinstance(account_size, (int, float))
                or not math.isfinite(account_size) or account_size <= 0):
            return jsonify({'error': 'account_size must be a finite positive number'}), 400

        try:
            before = self._entity_client.get_subaccount_info_for_synthetic(hotkey)
            if not before:
                return jsonify({'error': f'Subaccount {hotkey} not found'}), 404

            bucket = self._challenge_period_client.get_miner_bucket(hotkey)
            if bucket is not None and bucket.is_pro_track:
                # Re-applying the current bucket resizes in place; the fee charged is the new size's
                # fee minus pro_fee_theta already assessed
                success, message = self._entity_client.apply_bucket_account_size(hotkey, bucket, account_size)
            else:
                success, message = self._entity_client.update_subaccount_account_size(hotkey, account_size)
            if not success:
                return jsonify({'error': message}), 400

            after = self._entity_client.get_subaccount_info_for_synthetic(hotkey) or {}
            fields = ('account_size', 'standard_account_size', 'pro_account_size', 'pro_fee_theta')
            logger.info(f"Admin account size update for {hotkey} ({bucket.value if bucket else None}): {message}")
            return jsonify({
                'status': 'success',
                'message': message,
                'hotkey': hotkey,
                'bucket': bucket.value if bucket else None,
                'before': {f: before.get(f) for f in fields},
                'after': {f: after.get(f) for f in fields},
            }), 200
        except Exception as e:
            logger.error(f"Error setting account size for {hotkey}: {e}")
            logger.error(traceback.format_exc())
            return jsonify({'error': f'Internal server error: {str(e)}'}), 500

    def set_speed_bump(self, hotkey: str):
        """
        Turn a miner's or entity subaccount's speed bump on or off. While it is on, every request the account sends is
        held for the speed bump delay before it is processed. Requires tier 500 access, and is taken on the mothership
        alone, which broadcasts it to the other validators. HL-linked subaccounts are refused.

        Required JSON body:
          on: bool -- true to turn it on, false to turn it off

        Example:
        curl -X POST http://localhost:48888/admin/speed-bump/<hotkey> \\
          -H "Authorization: Bearer YOUR_API_KEY" \\
          -H "Content-Type: application/json" \\
          -d '{"on": true}'
        """
        api_key = self._get_api_key_safe()
        if not self.is_valid_api_key(api_key):
            return jsonify({'error': 'Unauthorized access'}), 401
        if not self.can_access_tier(api_key, 500):
            return jsonify({'error': 'Speed bump endpoint requires tier 500 access'}), 403

        data = request.get_json(silent=True)
        on = data.get('on') if isinstance(data, dict) else None
        if not isinstance(on, bool):
            return jsonify({'error': 'on must be true or false'}), 400

        try:
            done, message, bump = self._miner_account_client.set_speed_bump(hotkey, on, "admin")
            if not done:
                return jsonify({'error': message}), 400
            logger.info(f"Admin speed bump for {hotkey}: {message}")
            return jsonify({
                'status': 'success',
                'message': message,
                'hotkey': hotkey,
                'speed_bump': bump.to_dict() if bump else None,
            }), 200
        except Exception as e:
            logger.error(f"Error setting the speed bump of {hotkey}: {e}")
            logger.error(traceback.format_exc())
            return jsonify({'error': f'Internal server error: {str(e)}'}), 500

    def delete_position(self, hotkey: str, position_uuid: str):
        """
        Delete (or archive) a single position for a miner.
        Requires admin access.

        Example:
        curl -X DELETE "http://localhost:48888/admin/<hotkey>/positions/<position_uuid>?archive=true" \\
          -H "Authorization: Bearer YOUR_API_KEY"
        """
        api_key = self._get_api_key_safe()
        if not self.is_valid_api_key(api_key):
            return jsonify({'error': 'Unauthorized access'}), 401
        if not self.can_access_tier(api_key, 500):
            return jsonify({'error': 'Delete position endpoint requires admin access'}), 403

        archive_raw = request.args.get('archive', 'false')
        archive = str(archive_raw).strip().lower() == 'true'

        try:
            if archive:
                result = self._position_client.wipe_hotkey(hotkey, position_uuids_to_archive=[position_uuid])
            else:
                result = self._position_client.wipe_hotkey(hotkey, position_uuids_to_delete=[position_uuid])
            return jsonify({'status': 'success', 'archived': archive, **result})
        except Exception as e:
            logger.error(f"Error deleting position {position_uuid} for hotkey {hotkey}: {e}")
            logger.error(traceback.format_exc())
            return jsonify({'error': f'Internal server error: {str(e)}'}), 500

    def patch_position(self, hotkey: str, position_uuid: str):
        """
        Edit orders and/or fee_history within a single position and rebuild the position state.
        Requires admin access. At least one of 'orders' or 'fee_history' must be provided.

        Fee history entries are identified by (time_ms, fee_type). Only 'amount' is editable;
        set to 0 to zero out a fee without removing the timestamp anchor used for accrual.

        Editable order fields: price, bid, ask, slippage, quote_usd_rate, usd_base_rate, leverage, value,
        quantity, realized_pnl, margin_loan, limit_price, stop_loss, take_profit, stop_price (finite numbers;
        the last four may be null), processed_ms (a non-negative integer), is_hl_taker (a boolean or null)
        and order_type. Fee amounts are finite numbers and time_ms an integer.

        order_type is editable. quantity/value/leverage signs are normalized to the new direction.
        Changing a FLAT order to LONG/SHORT requires a quantity, which lets an accidental close be
        turned into a partial reduce, reopening the position. Rejected with 409 if another open position
        exists for the trade pair, and with 422 if the edits close the position before its last order.

        Example:
        curl -X PATCH "http://localhost:48888/admin/<hotkey>/positions/<position_uuid>" \\
          -H "Authorization: Bearer YOUR_API_KEY" \\
          -H "Content-Type: application/json" \\
          -d '{
            "orders": [{"order_uuid": "...", "edits": {"price": 124.00}}],
            "fee_history": [{"time_ms": 1234567890123, "fee_type": "carry", "amount": 0}]
          }'
        """
        api_key = self._get_api_key_safe()
        if not self.is_valid_api_key(api_key):
            return jsonify({'error': 'Unauthorized access'}), 401
        if not self.can_access_tier(api_key, 500):
            return jsonify({'error': 'Patch position endpoint requires admin access'}), 403

        if not request.is_json:
            return jsonify({'error': 'Content-Type must be application/json'}), 400
        data = request.get_json()
        if not data or ('orders' not in data and 'fee_history' not in data):
            return jsonify({'error': 'Must provide at least one of: orders, fee_history'}), 400

        order_edits = data.get('orders', [])
        fee_edits = data.get('fee_history', [])

        if 'orders' in data and (not isinstance(order_edits, list) or not order_edits):
            return jsonify({'error': 'orders must be a non-empty list'}), 400
        if 'fee_history' in data and (not isinstance(fee_edits, list) or not fee_edits):
            return jsonify({'error': 'fee_history must be a non-empty list'}), 400

        # Field formats: each order edit names an order and edits only the listed fields, with typed values
        number_fields = {'price', 'bid', 'ask', 'slippage', 'quote_usd_rate', 'usd_base_rate', 'leverage', 'value',
                         'quantity', 'realized_pnl', 'margin_loan'}
        nullable_number_fields = {'limit_price', 'stop_loss', 'take_profit', 'stop_price'}
        editable_fields = number_fields | nullable_number_fields | {'processed_ms', 'is_hl_taker', 'order_type'}
        for edit in order_edits:
            if not isinstance(edit, dict) or not isinstance(edit.get('order_uuid'), str) \
                    or not isinstance(edit.get('edits'), dict) or not edit['edits']:
                return jsonify({'error': 'Each entry in orders must have an order_uuid string and a non-empty '
                                         'edits object'}), 400
            for field, value in edit['edits'].items():
                if field not in editable_fields:
                    return jsonify({'error': f'Cannot patch field: {field}; editable fields are '
                                             f'{sorted(editable_fields)}'}), 422
                if field in number_fields or (field in nullable_number_fields and value is not None):
                    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                        return jsonify({'error': f'{field} must be a finite number'}), 400
                elif field == 'processed_ms':
                    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                        return jsonify({'error': 'processed_ms must be a non-negative integer'}), 400
                elif field == 'is_hl_taker':
                    if value is not None and not isinstance(value, bool):
                        return jsonify({'error': 'is_hl_taker must be a boolean or null'}), 400
        for fee_edit in fee_edits:
            if not isinstance(fee_edit, dict):
                return jsonify({'error': 'Each fee_history entry must be an object'}), 400
            if 'time_ms' in fee_edit and (isinstance(fee_edit['time_ms'], bool)
                                          or not isinstance(fee_edit['time_ms'], int)):
                return jsonify({'error': 'fee_history time_ms must be an integer'}), 400
            if 'amount' in fee_edit and (isinstance(fee_edit['amount'], bool)
                                         or not isinstance(fee_edit['amount'], (int, float))
                                         or not math.isfinite(fee_edit['amount'])):
                return jsonify({'error': 'fee_history amount must be a finite number'}), 400

        try:
            position = self._position_client.get_position(hotkey, position_uuid)
            if position is None:
                return jsonify({'error': f'Position {position_uuid} not found for hotkey {hotkey}'}), 404

            # Validate all order edits before applying any
            order_by_uuid = {o.order_uuid: o for o in position.orders}
            for edit in order_edits:
                if edit['order_uuid'] not in order_by_uuid:
                    return jsonify({'error': f"Order {edit['order_uuid']} not found in position"}), 404
                if 'order_type' in edit['edits']:
                    try:
                        new_type = OrderType(edit['edits']['order_type'])
                    except (ValueError, TypeError):
                        return jsonify({'error': f"Invalid order_type: {edit['edits']['order_type']}"}), 400
                    edit['edits']['order_type'] = new_type.value
                    # A FLAT order's stored quantity is derived during rebuild (-net_quantity),
                    # so converting it to LONG/SHORT needs an explicit size.
                    if order_by_uuid[edit['order_uuid']].order_type == OrderType.FLAT and new_type != OrderType.FLAT:
                        if not edit['edits'].get('quantity'):
                            return jsonify({'error': 'Changing a FLAT order to LONG/SHORT requires a non-zero quantity'}), 400

            # Validate all fee_history edits before applying any
            fee_index = {(f.time_ms, f.fee_type): i for i, f in enumerate(position.fee_history)}
            for fee_edit in fee_edits:
                if 'time_ms' not in fee_edit or 'fee_type' not in fee_edit or 'amount' not in fee_edit:
                    return jsonify({'error': 'Each fee_history entry must have time_ms, fee_type, and amount'}), 400
                try:
                    fee_edit['fee_type'] = FeeType(fee_edit['fee_type'])
                except (ValueError, TypeError):
                    return jsonify({'error': f"Invalid fee_type: {fee_edit['fee_type']}"}), 400
                key = (fee_edit['time_ms'], fee_edit['fee_type'])
                if key not in fee_index:
                    return jsonify({'error': f"Fee not found: time_ms={fee_edit['time_ms']}, fee_type={fee_edit['fee_type']}"}), 404

            # Apply order edits
            for edit in order_edits:
                order = order_by_uuid[edit['order_uuid']]
                merged = {**order.to_python_dict(), **edit['edits'], 'src': OrderSource.CORRECTION}

                # If price changed and either side of the pair is USD, zero both conversion
                # rates so Pydantic recalculates the price-dependent one from the new price.
                # For cross pairs neither rate is derived from the pair's own price, so keep
                # the existing values from the original order.
                if 'price' in edit['edits'] and (order.trade_pair.quote == 'USD' or order.trade_pair.base == 'USD'):
                    merged['quote_usd_rate'] = 0.0
                    merged['usd_base_rate'] = 0.0

                new_order = Order.from_dict(merged)

                # Size fields are signed by direction (LONG > 0, SHORT < 0); normalize them to the order type
                if new_order.order_type in (OrderType.LONG, OrderType.SHORT):
                    sign = 1 if new_order.order_type == OrderType.LONG else -1
                    for field in ('quantity', 'value', 'leverage'):
                        size = getattr(new_order, field)
                        if size is not None:
                            setattr(new_order, field, sign * abs(size))

                # Recalculate value and leverage when price, quantity, or direction changes
                size_fields_changed = {'price', 'quantity', 'order_type'} & set(edit['edits'])
                if size_fields_changed and new_order.order_type != OrderType.FLAT and new_order.quantity is not None:
                    portfolio_value = self._miner_account_client.get_miner_account_size(
                        hotkey, timestamp_ms=new_order.processed_ms, use_account_floor=True
                    )
                    if portfolio_value:
                        _, lev, val = convert_order_sizes(
                            OrderSize(quantity=new_order.quantity),
                            new_order.usd_base_rate,
                            new_order.trade_pair,
                            portfolio_value,
                            round_qty=False,
                        )
                        new_order.leverage = lev
                        new_order.value = val

                idx = next(i for i, o in enumerate(position.orders) if o.order_uuid == edit['order_uuid'])
                position.orders[idx] = new_order

            # Apply fee_history edits (zero out amount, preserve timestamp anchor)
            for fee_edit in fee_edits:
                key = (fee_edit['time_ms'], fee_edit['fee_type'])
                position.fee_history[fee_index[key]].amount = fee_edit['amount']

            was_closed = position.is_closed_position
            position.rebuild_position_with_updated_orders()

            # Rebuild stops at the closing order, so any orders after it would be silently ignored
            if position.is_closed_position and position.orders[-1].processed_ms != position.close_ms:
                return jsonify({'error': 'Edits close the position before its last order; '
                                         'orders after the close would be ignored'}), 422

            # Reopening a closed position must not collide with a newer open position on the same trade pair
            if was_closed and position.is_open_position:
                open_pos = self._position_client.get_open_position_for_trade_pair(
                    hotkey, position.trade_pair.trade_pair_id
                )
                if open_pos and open_pos.position_uuid != position_uuid:
                    return jsonify({'error': f'Cannot reopen position: open position {open_pos.position_uuid} '
                                             f'already exists for {position.trade_pair.trade_pair_id}. '
                                             f'Close or delete it first.'}), 409

            if position.is_open_position and position.last_price_source:
                now_ms = TimeUtil.now_in_millis()
                realtime_price = position.last_price_source.parse_appropriate_price(
                    now_ms, position.trade_pair.is_forex, OrderType.FLAT, position.position_type
                )
                if realtime_price:
                    position.set_returns(
                        realtime_price,
                        quote_usd_conversion=position.last_quote_usd_conversion,
                        price_source=position.last_price_source,
                    )

            self._position_client.save_miner_position(position)

            positions = self._position_client.get_positions_for_one_hotkey(hotkey)
            self._perf_ledger_client.wipe_miners_perf_ledgers([hotkey])
            self._miner_account_client.rebuild_account_state_from_positions(hotkey, positions)

            return jsonify({
                'status': 'success',
                'position_uuid': position_uuid,
                'orders_patched': len(order_edits),
                'fees_patched': len(fee_edits),
                'is_closed_position': position.is_closed_position,
            })
        except Exception as e:
            logger.error(f"Error patching position {position_uuid} for hotkey {hotkey}: {e}")
            logger.error(traceback.format_exc())
            return jsonify({'error': f'Internal server error: {str(e)}'}), 500

    # ============================================================================
    # ENTITY MANAGEMENT ENDPOINTS
    # ============================================================================

    def register_entity(self):
        """
        Register a new entity, or add a role to a registered entity. Each role costs its own
        registration fee, slashed from the entity's collateral.

        Example:
        curl -X POST http://localhost:48888/entity/register \\
          -H "Content-Type: application/json" \\
          -d '{
            "entity_hotkey": "5GhDr...",
            "entity_coldkey": "5FxY...",
            "nonce": "<random>",
            "timestamp": 1700000000000,
            "role": "permissionless_entity_miner",
            "pem_take": 0.2,
            "network": "finney",
            "nonce": "a-single-use-string",
            "timestamp": 1700000000000,
            "signature": "<hex sr25519 signature by the coldkey over json.dumps({action: 'entity_register', entity_coldkey, entity_hotkey, role, nonce, timestamp, and pem_take when sent}, sort_keys=True)>",
            "hotkey_signature": "<the entity hotkey's signature of the same message>"
          }'

        role is an EntityRole value and is required. pem_take, the profit
        share of a permissionless entity miner (ValiConfig.PEM_MIN_TAKE to PEM_MAX_TAKE inclusive), is required
        for that role and refused for entity_miner. The signature is the coldkey's over the sorted JSON of
        the action (entity_register, signed but not sent), entity_coldkey, entity_hotkey, role, network, nonce,
        timestamp, and pem_take when the request carries it. network (finney or test) must be this validator's.
        nonce and timestamp are single use within the NonceManager window.

        A success carries the entity's tier 200 API key as api_key, the one POST /request-api-key returns (the
        same key on every call). If the key could not be issued, api_key is null, api_key_error says so, and the
        registration still stands.
        """
        # Check if entity client is available
        if not self._entity_client:
            return jsonify({'error': 'Entity management not available'}), 503

        try:
            # Parse and validate request
            if not request.is_json:
                return jsonify({'error': 'Content-Type must be application/json'}), 400

            data = request.get_json()
            if not data:
                return jsonify({'error': 'Invalid JSON body'}), 400

            # Check vanta-cli version FIRST - reject outdated versions
            vanta_cli_version = (
                data.get('version')
                or data.get('ptncli_version')
                or '0.0.0'
            )
            vanta_cli_error = self.check_vanta_cli_version(vanta_cli_version)
            if vanta_cli_error:
                return jsonify({'error': vanta_cli_error}), 400

            # Validate required fields
            required_fields = ['entity_coldkey', 'entity_hotkey', 'role', 'network', 'nonce', 'timestamp', 'signature',
                               'hotkey_signature']
            for field in required_fields:
                if field not in data:
                    return jsonify({'error': f'Missing required field: {field} (update vanta-cli to {VANTA_CLI_VERSION}: {ValiConfig.VANTA_CLI_UPDATE_STEPS})'}), 400

            # network binds the signed request to one network, so a body signed for testnet can't register on mainnet
            if data['network'] != self.network:
                return jsonify({'error': f"This request is for network {data['network']}; this validator serves {self.network}"}), 400

            entity_coldkey = data['entity_coldkey']
            entity_hotkey = data['entity_hotkey']
            role = data['role']
            pem_take = data.get('pem_take')

            if not EntityRole.is_valid(role):
                return jsonify({'error': f'role must be one of {[r.value for r in EntityRole]}'}), 400
            if role == EntityRole.PERMISSIONLESS_ENTITY_MINER.value:
                if pem_take is None:
                    return jsonify({'error': f'pem_take is required for the {role} role'}), 400
                if (isinstance(pem_take, bool) or not isinstance(pem_take, (int, float)) or not math.isfinite(pem_take)
                        or not ValiConfig.PEM_MIN_TAKE <= pem_take <= ValiConfig.PEM_MAX_TAKE):
                    return jsonify({'error': f'pem_take must be a number from {ValiConfig.PEM_MIN_TAKE} to '
                                             f'{ValiConfig.PEM_MAX_TAKE}'}), 400
            elif pem_take is not None:
                return jsonify({'error': f'pem_take only applies to the {EntityRole.PERMISSIONLESS_ENTITY_MINER.value} role'}), 400

            # Verify signature over the action, the keys, the role, a nonce and a timestamp, and pem_take when sent
            try:
                keypair = Keypair(ss58_address=entity_coldkey)
                Keypair(ss58_address=entity_hotkey)
                signature = bytes.fromhex(data['signature'])
                timestamp = int(data['timestamp'])
            except Exception:
                return jsonify({'error': 'entity_coldkey and entity_hotkey must be SS58 addresses, '
                                         'signature a hex string and timestamp an integer'}), 400
            signed_fields = {
                "action": "entity_register",
                "entity_coldkey": entity_coldkey,
                "entity_hotkey": entity_hotkey,
                "role": role,
                "network": data['network'],
                "nonce": data['nonce'],
                "timestamp": data['timestamp']
            }
            if 'pem_take' in data:
                signed_fields['pem_take'] = pem_take
            message = json.dumps(signed_fields, sort_keys=True).encode('utf-8')
            try:
                is_valid = keypair.verify(message, signature)
            except ValueError:  # a signature of the wrong length
                is_valid = False
            if not is_valid:
                return jsonify({'error': 'Invalid signature. Entity registration unauthorized'}), 401
            if not self._signed_by_hotkey(entity_hotkey, message, data['hotkey_signature']):
                return jsonify({'error': 'Invalid hotkey signature. Entity registration unauthorized'}), 401

            nonce_ok, nonce_error = self.nonce_manager.is_valid_request(
                address=f"{entity_coldkey}::{entity_hotkey}::entity_register",
                nonce=str(data['nonce']),
                timestamp=timestamp
            )
            if not nonce_ok:
                return jsonify({'error': f'{nonce_error}'}), 401

            # Verify coldkey-hotkey ownership using subtensor
            owns_hotkey = self._verify_coldkey_owns_hotkey(entity_coldkey, entity_hotkey)
            if not owns_hotkey:
                return jsonify({'error': 'Coldkey does not own the specified hotkey'}), 403

            # Register entity via RPC
            success, message = self._entity_client.register_entity(
                entity_hotkey=entity_hotkey,
                role=role,
                pem_take=pem_take
            )

            if not success:
                return jsonify({'error': message}), 400

            # The entity's API key (as /request-api-key issues it), so the caller needs no second request. The role
            # is registered and its fee slashed by now, so a failure here still answers success, with no key
            response = {
                'status': 'success',
                'message': message,
                'entity_hotkey': entity_hotkey,
                'role': role,
                'api_key': None
            }
            try:
                with self._entity_api_key_lock:
                    api_key = next((k for k, v in self.api_key_to_alias.items() if v == entity_hotkey), None)
                    if api_key is None:
                        try:
                            existing_data = json.loads(ValiBkpUtils.get_file(self.api_keys_file))
                        except (FileNotFoundError, json.JSONDecodeError):
                            existing_data = {}
                        # Written by a request in the last refresh interval, not yet in api_key_to_alias
                        api_key = existing_data.get(entity_hotkey, {}).get('key')
                        if api_key is None:
                            api_key = secrets.token_urlsafe(32)
                            existing_data[entity_hotkey] = {
                                "key": api_key,
                                "tier": ValiConfig.SUBACCOUNT_SUBSCRIPTION_TIER
                            }
                            ValiBkpUtils.write_file(self.api_keys_file, existing_data)
                response['api_key'] = api_key
            except Exception as e:
                logger.error(f"Entity {entity_hotkey} registered, but issuing its API key failed: {e}")
                response['api_key_error'] = 'The API key could not be issued. Request it with POST /request-api-key'
            return jsonify(response), 200

        except Exception as e:
            logger.error(f"Error registering entity: {e}")
            return jsonify({'error': 'Internal server error registering entity'}), 500

    def request_entity_api_key(self):
        """
        Issue an API key (tier 200) for a registered entity miner.

        Idempotent: returns the existing key if one has already been issued for this entity.

        Example:
        curl -X POST http://localhost:48888/request-api-key \\
          -H "Content-Type: application/json" \\
          -d '{
            "entity_coldkey": "5FxY...",
            "entity_hotkey": "5GhDr...",
            "network": "finney",
            "nonce": "<random>",
            "timestamp": 1700000000000,
            "signature": "<hex sr25519 signature by the coldkey over json.dumps({action: 'request_api_key', entity_coldkey, entity_hotkey, network, nonce, timestamp}, sort_keys=True)>"
          }'
        """
        if not self._entity_client:
            return jsonify({'error': 'Entity management not available'}), 503

        try:
            if not request.is_json:
                return jsonify({'error': 'Content-Type must be application/json'}), 400

            data = request.get_json()
            if not data:
                return jsonify({'error': 'Invalid JSON body'}), 400

            # Validate required fields
            required_fields = ['entity_coldkey', 'entity_hotkey', 'network', 'nonce', 'timestamp', 'signature']
            for field in required_fields:
                if field not in data:
                    return jsonify({'error': f'Missing required field: {field} (update vanta-cli to {VANTA_CLI_VERSION}: {ValiConfig.VANTA_CLI_UPDATE_STEPS})'}), 400

            # network binds the signed request to one network
            if data['network'] != self.network:
                return jsonify({'error': f"This request is for network {data['network']}; this validator serves {self.network}"}), 400

            entity_coldkey = data['entity_coldkey']
            entity_hotkey = data['entity_hotkey']

            # Verify signature over the action, the keys, a nonce and a timestamp
            try:
                keypair = Keypair(ss58_address=entity_coldkey)
                Keypair(ss58_address=entity_hotkey)
                signature = bytes.fromhex(data['signature'])
                timestamp = int(data['timestamp'])
            except Exception:
                return jsonify({'error': 'entity_coldkey and entity_hotkey must be SS58 addresses, '
                                         'signature a hex string and timestamp an integer'}), 400
            message = json.dumps({
                "action": "request_api_key",
                "entity_coldkey": entity_coldkey,
                "entity_hotkey": entity_hotkey,
                "network": data['network'],
                "nonce": data['nonce'],
                "timestamp": data['timestamp']
            }, sort_keys=True).encode('utf-8')
            try:
                is_valid = keypair.verify(message, signature)
            except ValueError:  # a signature of the wrong length
                is_valid = False
            if not is_valid:
                return jsonify({'error': 'Invalid signature. Request unauthorized'}), 401

            nonce_ok, nonce_error = self.nonce_manager.is_valid_request(
                address=f"{entity_coldkey}::{entity_hotkey}::request_api_key",
                nonce=str(data['nonce']),
                timestamp=timestamp
            )
            if not nonce_ok:
                return jsonify({'error': f'{nonce_error}'}), 401

            # Verify coldkey owns hotkey
            owns_hotkey = self._verify_coldkey_owns_hotkey(entity_coldkey, entity_hotkey)
            if not owns_hotkey:
                return jsonify({'error': 'Coldkey does not own the specified hotkey'}), 403

            # Verify entity is registered
            entity_data = self._entity_client.get_entity_data(entity_hotkey)
            if entity_data is None:
                return jsonify({'error': f'Entity {entity_hotkey} is not registered'}), 404

            # Idempotent: return existing key if already issued for this entity. Under the lock, and checking the
            # file as well as api_key_to_alias (refreshed every few seconds), so concurrent requests get one key
            with self._entity_api_key_lock:
                existing_key = next(
                    (k for k, v in self.api_key_to_alias.items() if v == entity_hotkey),
                    None
                )
                if existing_key:
                    return jsonify({'api_key': existing_key}), 200

                try:
                    existing_data = json.loads(ValiBkpUtils.get_file(self.api_keys_file))
                except (FileNotFoundError, json.JSONDecodeError):
                    existing_data = {}

                existing_key = existing_data.get(entity_hotkey, {}).get('key')
                if existing_key:
                    return jsonify({'api_key': existing_key}), 200

                # Generate new API key and persist to api_keys.json
                new_api_key = secrets.token_urlsafe(32)
                existing_data[entity_hotkey] = {
                    "key": new_api_key,
                    "tier": ValiConfig.SUBACCOUNT_SUBSCRIPTION_TIER
                }
                ValiBkpUtils.write_file(self.api_keys_file, existing_data)

            return jsonify({'api_key': new_api_key}), 200

        except Exception as e:
            logger.error(f"Error requesting entity API key: {e}")
            logger.error(traceback.format_exc())
            return jsonify({'error': 'Internal server error'}), 500

    def create_subaccount(self):
        """
        Create a new subaccount for an entity.

        When hl_address is provided, creates an HL-linked subaccount whose trades are
        automatically forwarded from the HyperliquidTracker as Vanta signals.
        asset_class is required for standard subaccounts; HL subaccounts always use 'hl_all'.

        Example (standard):
        curl -X POST http://localhost:48888/entity/create-subaccount \\
          -H "Content-Type: application/json" \\
          -d '{
            "entity_hotkey": "5GhDr...",
            "entity_coldkey": "5FxY...",
            "account_size": 25000,
            "asset_class": "crypto",
            "intraday_drawdown_threshold": 0.03,
            "signature": "0x..."
          }'

        intraday_drawdown_threshold is optional: one of ValiConfig.SUBACCOUNT_INTRADAY_DRAWDOWN_VALUES,
        applied in every bucket but PRO_FUNDED. Omitted keeps each bucket's default. Instant Funded
        (SUBACCOUNT_FUNDED, PRO_CHALLENGE_FROM_STANDARD) only accepts ValiConfig.INSTANT_FUNDED_INTRADAY_DRAWDOWN_THRESHOLD.

        Optional bucket options (see EntityManager.create_subaccount_ex):
          bucket: one of ValiConfig.SUBACCOUNT_CREATION_BUCKETS (default SUBACCOUNT_CHALLENGE)
          pro_account_size: required for pro buckets
          eod_hwm_threshold: one of ValiConfig.SUBACCOUNT_EOD_DRAWDOWN_VALUES, Instant Funded only
        intraday_drawdown_threshold and the bucket options are each signed only when sent, so a request
        without them verifies against the legacy field set.
        Hyperliquid subaccounts accept bucket, limited to ValiConfig.HL_SUBACCOUNT_CREATION_BUCKETS, and
        eod_hwm_threshold when created into SUBACCOUNT_FUNDED; they have no pro options.

        Example (HL-linked):
        curl -X POST http://localhost:48888/entity/create-subaccount \\
          -H "Content-Type: application/json" \\
          -d '{
            "entity_hotkey": "5GhDr...",
            "entity_coldkey": "5FxY...",
            "account_size": 25000,
            "asset_class": "hl_all",
            "hl_address": "0x1234...abcd",
            "payout_address": "0xAbCd...1234",
            "signature": "0x..."
          }'
        """
        import time
        t_start = time.time()
        timings = {}

        # Check if entity client is available
        if not self._entity_client:
            return jsonify({'error': 'Entity management not available'}), 503

        try:
            # Parse and validate request
            if not request.is_json:
                return jsonify({'error': 'Content-Type must be application/json'}), 400

            data = request.get_json()
            if not data:
                return jsonify({'error': 'Invalid JSON body'}), 400

            # Check vanta-cli version FIRST - reject outdated versions
            vanta_cli_version = (
                data.get('version')
                or data.get('ptncli_version')
                or '0.0.0'
            )
            vanta_cli_error = self.check_vanta_cli_version(vanta_cli_version)
            if vanta_cli_error:
                return jsonify({'error': vanta_cli_error}), 400

            is_hl = 'hl_address' in data

            # Validate required fields
            required_fields = ['entity_coldkey', 'entity_hotkey', 'account_size', 'asset_class', 'nonce', 'timestamp', 'signature']
            if is_hl:
                required_fields.append('hl_address')
            missing_fields = [field for field in required_fields if field not in data]
            if missing_fields:
                return jsonify({'error': f'Missing required fields: {", ".join(missing_fields)} '
                                         f'(update vanta-cli to {VANTA_CLI_VERSION}: {ValiConfig.VANTA_CLI_UPDATE_STEPS})'}), 400

            entity_coldkey = data['entity_coldkey']
            entity_hotkey = data['entity_hotkey']
            account_size = data['account_size']
            asset_class = data['asset_class']
            drawdown_criteria = data.get('drawdown_criteria', 'trailing')
            # Standard leverage tier 1 to 3; EntityManager applies the default when omitted
            leverage_tier = data.get('leverage_tier')
            # Intraday drawdown threshold, one of SUBACCOUNT_INTRADAY_DRAWDOWN_VALUES, for standard and HL
            # subaccounts alike. Omitted keeps each bucket's default.
            intraday_drawdown_threshold = data.get('intraday_drawdown_threshold')
            bucket = data.get('bucket')
            pro_account_size = data.get('pro_account_size')
            eod_hwm_threshold = data.get('eod_hwm_threshold')
            # Optional idempotency key, signed when sent. Absent/None => no dedupe.
            # required_fields must NEVER gain 'client_ref' — it stays optional.
            client_ref = data.get('client_ref')
            if client_ref is not None:
                if not isinstance(client_ref, str) or not re.match(r'^[A-Za-z0-9_.:-]{1,64}\Z', client_ref):
                    return jsonify({'error': 'client_ref must be 1-64 chars of [A-Za-z0-9_.:-]'}), 400

            # Every subaccount created here pays its collateral; the exemption is not taken from a request
            if data.get('collateral_exempt', False) is not False:
                return jsonify({'error': 'collateral_exempt is not accepted'}), 400

            if leverage_tier is not None:
                if is_hl:
                    return jsonify({'error': 'leverage_tier is not supported for Hyperliquid subaccounts'}), 400
                if not ValiConfig.is_valid_standard_leverage_tier(leverage_tier):
                    return jsonify({'error': f'leverage_tier must be one of {list(ValiConfig.STANDARD_LEVERAGE_TIERS)}'}), 400

            if (intraday_drawdown_threshold is not None
                    and intraday_drawdown_threshold not in ValiConfig.SUBACCOUNT_INTRADAY_DRAWDOWN_VALUES):
                return jsonify({'error': f'intraday_drawdown_threshold must be one of {ValiConfig.SUBACCOUNT_INTRADAY_DRAWDOWN_VALUES}'}), 400

            # Validate account_size is a positive number
            try:
                account_size = float(account_size)
                if not math.isfinite(account_size) or account_size <= 0:
                    return jsonify({'error': 'account_size must be a positive number'}), 400
            except (TypeError, ValueError):
                return jsonify({'error': 'account_size must be a valid number'}), 400

            if is_hl and (bucket not in (None, *ValiConfig.HL_SUBACCOUNT_CREATION_BUCKETS)
                          or pro_account_size is not None):
                return jsonify({'error': f'Hyperliquid subaccounts only accept bucket '
                                         f'{ValiConfig.HL_SUBACCOUNT_CREATION_BUCKETS} and have no pro options'}), 400
            # HL-linked subaccounts are always trailing, whatever drawdown_criteria was sent
            creation_error = subaccount_creation_error(bucket, account_size, pro_account_size,
                                                       eod_hwm_threshold, intraday_drawdown_threshold,
                                                       "trailing" if is_hl else drawdown_criteria)
            if creation_error:
                return jsonify({'error': creation_error}), 400

            # Validate asset_class is a non-empty string
            if not isinstance(asset_class, str) or not asset_class.strip():
                return jsonify({'error': 'asset_class must be a non-empty string'}), 400
            asset_class = asset_class.strip()

            if is_hl:
                hl_address = data['hl_address']
                payout_address = data.get('payout_address')

                # Validate hl_address format
                if not isinstance(hl_address, str) or not re.match(ValiConfig.HL_ADDRESS_REGEX, hl_address):
                    return jsonify({'error': 'hl_address must be a valid Hyperliquid address (0x followed by 40 hex characters)'}), 400

                # Validate payout_address format if provided
                if payout_address is not None:
                    if not isinstance(payout_address, str) or not re.match(ValiConfig.HL_ADDRESS_REGEX, payout_address):
                        return jsonify({'error': 'payout_address must be a valid EVM address (0x followed by 40 hex characters)'}), 400
            else:
                hl_address = None
                payout_address = None

            # Verify signature
            t0 = time.time()
            try:
                keypair = Keypair(ss58_address=entity_coldkey)
                Keypair(ss58_address=entity_hotkey)
                signature = bytes.fromhex(data['signature'])
                timestamp = int(data['timestamp'])
            except Exception:
                return jsonify({'error': 'entity_coldkey and entity_hotkey must be SS58 addresses, '
                                         'signature a hex string and timestamp an integer'}), 400
            sig_dict = {
                "action": "create_subaccount",
                "account_size": account_size,
                "asset_class": asset_class,
                "entity_coldkey": entity_coldkey,
                "entity_hotkey": entity_hotkey,
                "nonce": data['nonce'],
                "timestamp": data['timestamp'],
            }
            if is_hl:
                sig_dict["hl_address"] = hl_address
                if payout_address is not None:
                    sig_dict["payout_address"] = payout_address
            # Each optional field that is sent is part of the signed message
            for name, value in (("intraday_drawdown_threshold", intraday_drawdown_threshold), ("bucket", bucket),
                                ("pro_account_size", pro_account_size), ("eod_hwm_threshold", eod_hwm_threshold),
                                ("drawdown_criteria", data.get('drawdown_criteria')), ("leverage_tier", leverage_tier),
                                ("client_ref", client_ref)):
                if value is not None:
                    sig_dict[name] = value
            message = json.dumps(sig_dict, sort_keys=True).encode('utf-8')

            try:
                is_valid = keypair.verify(message, signature)
            except ValueError:  # a signature of the wrong length
                is_valid = False
            timings['verify_signature'] = int((time.time() - t0) * 1000)
            if not is_valid:
                return jsonify({'error': 'Invalid signature. Subaccount creation unauthorized'}), 401

            nonce_ok, nonce_error = self.nonce_manager.is_valid_request(
                address=f"{entity_coldkey}::{entity_hotkey}::create_subaccount",
                nonce=str(data['nonce']),
                timestamp=timestamp
            )
            if not nonce_ok:
                return jsonify({'error': f'{nonce_error}'}), 401

            # Verify coldkey-hotkey ownership using subtensor
            t0 = time.time()
            owns_hotkey = self._verify_coldkey_owns_hotkey(entity_coldkey, entity_hotkey)
            timings['verify_coldkey_ownership'] = int((time.time() - t0) * 1000)
            if not owns_hotkey:
                return jsonify({'error': 'Coldkey does not own the specified hotkey'}), 403

            # Create subaccount via RPC
            t0 = time.time()
            if is_hl:
                success, subaccount_info, message = self._entity_client.create_hl_subaccount(
                    entity_hotkey, account_size, hl_address, asset_class=asset_class,
                    payout_address=payout_address, client_ref=client_ref,
                    intraday_drawdown_threshold=intraday_drawdown_threshold, bucket=bucket,
                    eod_hwm_threshold=eod_hwm_threshold,
                )
            else:
                success, subaccount_info, message = self._entity_client.create_subaccount(
                    entity_hotkey, account_size, asset_class,
                    drawdown_criteria=drawdown_criteria, leverage_tier=leverage_tier,
                    client_ref=client_ref, intraday_drawdown_threshold=intraday_drawdown_threshold,
                    bucket=bucket, pro_account_size=pro_account_size, eod_hwm_threshold=eod_hwm_threshold,
                )
            timings['create_subaccount_rpc'] = int((time.time() - t0) * 1000)

            if success:
                total_ms = int((time.time() - t_start) * 1000)
                logger.info(f"[REST_API] create_subaccount completed ({total_ms} ms) | timings: {timings}")
                # Hoist the idempotency-duplicate flag to the top level and keep
                # the `subaccount` object shaped exactly as documented. Popping
                # it is harmless when absent (old manager) — defaults to False.
                duplicate = False
                if isinstance(subaccount_info, dict):
                    duplicate = bool(subaccount_info.pop('duplicate', False))
                return jsonify({
                    'status': 'success',
                    'message': message,
                    'subaccount': subaccount_info,
                    'duplicate': duplicate
                }), 200
            else:
                return jsonify({'error': message}), 400

        except Exception as e:
            logger.error(f"Error creating subaccount: {e}")
            return jsonify({'error': 'Internal server error creating subaccount'}), 500

    def get_entity(self, entity_hotkey):
        """
        Get entity data for a specific entity.

        Example:
        curl -H "Authorization: Bearer YOUR_API_KEY" http://localhost:48888/entity/5GhDr...
        """
        access_error, _ = self._authorize_hotkey_read(entity_hotkey, ValiConfig.SUBACCOUNT_SUBSCRIPTION_TIER)
        if access_error is not None:
            return access_error

        # Check if entity client is available
        if not self._entity_client:
            return jsonify({'error': 'Entity management not available'}), 503

        try:
            # Get entity data via RPC
            entity_data = self._entity_client.get_entity_data(entity_hotkey)

            if entity_data:
                return jsonify({
                    'status': 'success',
                    'entity': entity_data
                }), 200
            else:
                return jsonify({'error': f'Entity {entity_hotkey} not found'}), 404

        except Exception as e:
            logger.error(f"Error retrieving entity {entity_hotkey}: {e}")
            return jsonify({'error': 'Internal server error retrieving entity'}), 500

    def get_pem_traders(self, entity_hotkey):
        """
        GET /entity/<entity_hotkey>/traders - The standard accounts that named this permissionless entity miner as
        their referral at opening, closed ones included, newest first. Read as /entity/<entity_hotkey>.

        Example:
        curl -H "Authorization: Bearer YOUR_API_KEY" http://localhost:48888/entity/5GhDr.../traders
        """
        try:
            access_error, _ = self._authorize_hotkey_read(entity_hotkey, ValiConfig.SUBACCOUNT_SUBSCRIPTION_TIER)
            if access_error is not None:
                return access_error
            if not self._entity_client:
                return jsonify({'error': 'Entity management not available'}), HTTPStatus.SERVICE_UNAVAILABLE
            if not self._entity_client.is_permissionless_entity_miner(entity_hotkey):
                return jsonify({'error': f'{entity_hotkey} is not a permissionless entity miner'}), HTTPStatus.NOT_FOUND
            traders = []
            for hotkey, record in self._miner_account_client.get_standard_accounts().items():
                if record.referral_hotkey != entity_hotkey:
                    continue
                bucket = self._challenge_period_client.get_miner_bucket(hotkey)
                traders.append({
                    'hotkey': hotkey,
                    'opened_at_ms': record.opened_at_ms,
                    'account_size': record.account_size,
                    'bucket': bucket.value if bucket is not None else None,
                    'closed_at_ms': record.closed_at_ms if record.is_closed else None,
                    'closed_reason': record.closed_reason if record.is_closed else None,
                })
            traders.sort(key=lambda trader: trader['opened_at_ms'], reverse=True)
            return jsonify({'status': 'success', 'entity_hotkey': entity_hotkey, 'traders': traders}), HTTPStatus.OK
        except Exception as e:
            logger.error(f"Error retrieving the traders of {entity_hotkey}: {e}")
            return jsonify({'error': 'Internal server error retrieving traders'}), HTTPStatus.INTERNAL_SERVER_ERROR

    def get_pem_splits(self, entity_hotkey):
        """
        GET /entity/<entity_hotkey>/splits?from_week=<ms>&to_week=<ms> - This permissionless entity miner's referral
        and terminal shares by week (week start in ms, Monday 00:00 UTC; both bounds optional and inclusive) and
        trader, as the latest weight setting computed them. Read as /entity/<entity_hotkey>.

        GET /entity/<entity_hotkey>/splits?by=day&from_day=<ms>&to_day=<ms> - What it received each UTC day against
        those shares, and the traders and weeks each day paid. from_day is required, to_day defaults to
        from_day + PEM_DAILY_SPLITS_MAX_DAYS - 1 days; both are day starts (00:00 UTC), inclusive, at most
        PEM_DAILY_SPLITS_MAX_DAYS days.

        Example:
        curl -H "Authorization: Bearer YOUR_API_KEY" http://localhost:48888/entity/5GhDr.../splits?from_week=1764547200000
        """
        try:
            by = request.args.get('by', 'week')
            if by not in ('week', 'day'):
                return jsonify({'error': "by must be 'week' or 'day'"}), HTTPStatus.BAD_REQUEST
            by_day = by == 'day'
            names, unit = (('from_day', 'to_day'), 'day') if by_day else (('from_week', 'to_week'), 'week')
            other = ('from_week', 'to_week') if by_day else ('from_day', 'to_day')
            if any(name in request.args for name in other):
                return jsonify({'error': f"by={by} takes {names[0]} and {names[1]}"}), HTTPStatus.BAD_REQUEST
            bounds = {}
            for name in names:
                raw = request.args.get(name)
                if raw is None:
                    bounds[name] = None
                    continue
                try:
                    bounds[name] = int(raw)
                except ValueError:
                    return jsonify({'error': f'{name} must be a {unit} start in ms'}), HTTPStatus.BAD_REQUEST
            if by_day:
                day_ms = 24 * 60 * 60 * 1000
                max_days = ValiConfig.PEM_DAILY_SPLITS_MAX_DAYS
                from_day, to_day = bounds['from_day'], bounds['to_day']
                if from_day is None:
                    return jsonify({'error': 'from_day is required with by=day'}), HTTPStatus.BAD_REQUEST
                if to_day is None:
                    to_day = from_day + (max_days - 1) * day_ms
                if from_day % day_ms or to_day % day_ms:
                    return jsonify({'error': 'from_day and to_day must be day starts (00:00 UTC) in ms'}), \
                        HTTPStatus.BAD_REQUEST
                if not 0 <= to_day - from_day <= (max_days - 1) * day_ms:
                    return jsonify({'error': f'to_day must be from from_day to {max_days} days on'}), \
                        HTTPStatus.BAD_REQUEST
                bounds = {'from_day': from_day, 'to_day': to_day}
            access_error, _ = self._authorize_hotkey_read(entity_hotkey, ValiConfig.SUBACCOUNT_SUBSCRIPTION_TIER)
            if access_error is not None:
                return access_error
            if not self._entity_client:
                return jsonify({'error': 'Entity management not available'}), HTTPStatus.SERVICE_UNAVAILABLE
            if not self._entity_client.is_permissionless_entity_miner(entity_hotkey):
                return jsonify({'error': f'{entity_hotkey} is not a permissionless entity miner'}), HTTPStatus.NOT_FOUND
            splits = self._weight_calculator_client.get_pem_splits(entity_hotkey, bounds[names[0]], bounds[names[1]],
                                                                   by_day=by_day)
            return jsonify({'status': 'success', 'entity_hotkey': entity_hotkey, **splits}), HTTPStatus.OK
        except Exception as e:
            logger.error(f"Error retrieving the shares of {entity_hotkey}: {e}")
            return jsonify({'error': 'Internal server error retrieving shares'}), HTTPStatus.INTERNAL_SERVER_ERROR

    def get_all_entities(self):
        """
        Get all registered entities.

        Example:
        curl -H "Authorization: Bearer YOUR_API_KEY" http://localhost:48888/entities
        """
        # Check API key authentication
        api_key = self._get_api_key_safe()
        if not self.is_valid_api_key(api_key):
            return jsonify({'error': 'Unauthorized access'}), 401

        # Check if API key has tier 200 access
        if not self.can_access_tier(api_key, 200):
            return jsonify({'error': 'Your API key does not have access to tier 200 data'}), 403

        # Check if entity client is available
        if not self._entity_client:
            return jsonify({'error': 'Entity management not available'}), 503

        try:
            # Get all entities via RPC
            entities = self._entity_client.get_all_entities()
            # Below the admin tier, a key whose alias is a registered entity lists only that entity
            if not self.can_access_tier(api_key, ValiConfig.ADMIN_API_TIER):
                alias = self.api_key_to_alias.get(api_key)
                if alias in entities:
                    entities = {alias: entities[alias]}

            return jsonify({
                'status': 'success',
                'entities': entities,
                'entity_count': len(entities),
                'timestamp': TimeUtil.now_in_millis()
            }), 200

        except Exception as e:
            logger.error(f"Error retrieving all entities: {e}")
            return jsonify({'error': 'Internal server error retrieving entities'}), 500

    def update_subaccount_leverage_tier(self):
        """
        Change a standard subaccount's leverage tier (1 to 3). The entity coldkey signs the sorted
        JSON of every field except signature and version; nonce + timestamp make each signature
        single use within a 5 minute window (NonceManager). A change that lowers any of the
        subaccount's current limits requires it to have no open positions.

        Example:
        curl -X POST http://localhost:48888/entity/subaccount/leverage-tier \\
          -H "Content-Type: application/json" \\
          -d '{
            "entity_hotkey": "5GhDr...",
            "entity_coldkey": "5FxY...",
            "synthetic_hotkey": "5GhDr..._0",
            "leverage_tier": 2,
            "nonce": "3f9c1e...",
            "timestamp": 1749234567890,
            "signature": "0x..."
          }'
        """
        if not self._entity_client:
            return jsonify({'error': 'Entity management not available'}), 503

        try:
            if not request.is_json:
                return jsonify({'error': 'Content-Type must be application/json'}), 400

            data = request.get_json()
            if not data:
                return jsonify({'error': 'Invalid JSON body'}), 400

            vanta_cli_version = (
                data.get('version')
                or data.get('ptncli_version')
                or '0.0.0'
            )
            vanta_cli_error = self.check_vanta_cli_version(vanta_cli_version)
            if vanta_cli_error:
                return jsonify({'error': vanta_cli_error}), 400

            required_fields = ['entity_coldkey', 'entity_hotkey', 'synthetic_hotkey', 'leverage_tier',
                               'nonce', 'timestamp', 'signature']
            missing_fields = [field for field in required_fields if field not in data]
            if missing_fields:
                return jsonify({'error': f'Missing required fields: {", ".join(missing_fields)}'}), 400

            entity_coldkey = data['entity_coldkey']
            entity_hotkey = data['entity_hotkey']
            synthetic_hotkey = data['synthetic_hotkey']
            leverage_tier = data['leverage_tier']
            nonce = data['nonce']
            timestamp = data['timestamp']

            if not isinstance(synthetic_hotkey, str) or not synthetic_hotkey:
                return jsonify({'error': 'synthetic_hotkey must be a non-empty string'}), 400
            if not ValiConfig.is_valid_standard_leverage_tier(leverage_tier):
                return jsonify({'error': f'leverage_tier must be one of {list(ValiConfig.STANDARD_LEVERAGE_TIERS)}'}), 400
            if not isinstance(nonce, str) or not nonce:
                return jsonify({'error': 'nonce must be a non-empty string'}), 400
            if not isinstance(timestamp, int) or isinstance(timestamp, bool):
                return jsonify({'error': 'timestamp must be an integer in milliseconds'}), 400

            # The signature binds the target subaccount and tier; nonce + timestamp make it single use
            keypair = Keypair(ss58_address=entity_coldkey)
            signed_message = json.dumps({
                "entity_coldkey": entity_coldkey,
                "entity_hotkey": entity_hotkey,
                "synthetic_hotkey": synthetic_hotkey,
                "leverage_tier": leverage_tier,
                "nonce": nonce,
                "timestamp": timestamp,
            }, sort_keys=True).encode('utf-8')

            is_valid = keypair.verify(signed_message, bytes.fromhex(data['signature']))
            if not is_valid:
                return jsonify({'error': 'Invalid signature. Request unauthorized'}), 401

            owns_hotkey = self._verify_coldkey_owns_hotkey(entity_coldkey, entity_hotkey)
            if not owns_hotkey:
                return jsonify({'error': 'Coldkey does not own the specified hotkey'}), 403

            # Consume the nonce only after the signature and ownership checks pass
            nonce_ok, nonce_error = self.nonce_manager.is_valid_request(
                address=f"{entity_coldkey}::{entity_hotkey}", nonce=nonce, timestamp=timestamp
            )
            if not nonce_ok:
                return jsonify({'error': nonce_error}), 401

            success, message = self._entity_client.update_subaccount_leverage_tier(
                entity_hotkey, synthetic_hotkey, leverage_tier
            )

            if success:
                return jsonify({
                    'status': 'success',
                    'message': message,
                    'synthetic_hotkey': synthetic_hotkey,
                    'leverage_tier': leverage_tier,
                }), 200
            else:
                return jsonify({'error': message}), 400

        except Exception as e:
            logger.error(f"Error updating subaccount leverage tier: {e}")
            return jsonify({'error': 'Internal server error updating subaccount leverage tier'}), 500

    def promote_subaccount(self):
        """
        Promote a subaccount one step up the pro track on the entity's own signed request.

        The only moves allowed are the three hops in MinerBucket.promotion_target:
          SUBACCOUNT_CHALLENGE     -> PRO_CHALLENGE_DIRECT
          SUBACCOUNT_FUNDED        -> PRO_CHALLENGE_TRANSITION
          PRO_CHALLENGE_TRANSITION -> PRO_CHALLENGE_FROM_STANDARD

        Instant Funded subaccounts (created into SUBACCOUNT_FUNDED or PRO_CHALLENGE_FROM_STANDARD)
        cannot take the SUBACCOUNT_FUNDED -> PRO_CHALLENGE_TRANSITION hop. One created into
        PRO_CHALLENGE_FROM_STANDARD still reaches PRO_FUNDED by passing its challenge. A Hyperliquid-linked
        subaccount takes neither hop onto the pro track; one already on it moves on. A subaccount the
        network promoted automatically may take the PRO_CHALLENGE_TRANSITION -> PRO_CHALLENGE_FROM_STANDARD
        hop early, on the pro size the network granted and free of the promotion fee: a request that
        sends a pro_account_size for it is rejected.

        Requires a tier 200 API key.
        Ownership is proven via entity coldkey

        pro_account_size is the size the entity is asking for, capped at ValiConfig.MAX_PRO_ACCOUNT_SIZE
        and at least ValiConfig.PRO_ACCOUNT_SIZE_MIN_MULTIPLE times the subaccount's own standard account
        size. The promotion fee is ValiConfig.promotion_fee_theta at the subaccount's daily loss limit; the
        request fails when the entity's collateral cannot cover it and it is needed.

        Only the two hops onto a pro account switch accounts: promoting into PRO_CHALLENGE_DIRECT or
        PRO_CHALLENGE_FROM_STANDARD closes every open position, cancels every pending limit order and
        restarts the ledgers against the pro size, so neither is reversible. The hop into
        PRO_CHALLENGE_TRANSITION closes every open position and cancels every pending limit order on the
        standard account; the next refresh moves it on to PRO_CHALLENGE_FROM_STANDARD.

        Example:
        curl -X POST http://localhost:48888/entity/subaccount/promote \\
          -H "Authorization: Bearer YOUR_API_KEY" \\
          -H "Content-Type: application/json" \\
          -d '{
            "entity_hotkey": "5GhDr...",
            "entity_coldkey": "5FxY...",
            "synthetic_hotkey": "5GhDr..._0",
            "pro_account_size": 500000,
            "nonce": "3f9c1e...",
            "timestamp": 1749234567890,
            "signature": "0x..."
          }'
        """
        api_key = self._get_api_key_safe()
        if not self.is_valid_api_key(api_key):
            return jsonify({'error': 'Unauthorized access'}), 401
        if not self.can_access_tier(api_key, 200):
            return jsonify({'error': 'Your API key does not have access to tier 200 data'}), 403

        if not self._entity_client:
            return jsonify({'error': 'Entity management not available'}), 503

        try:
            if not request.is_json:
                return jsonify({'error': 'Content-Type must be application/json'}), 400

            data = request.get_json()
            if not data:
                return jsonify({'error': 'Invalid JSON body'}), 400

            vanta_cli_version = (
                data.get('version')
                or data.get('ptncli_version')
                or '0.0.0'
            )
            vanta_cli_error = self.check_vanta_cli_version(vanta_cli_version)
            if vanta_cli_error:
                return jsonify({'error': vanta_cli_error}), 400

            required_fields = ['entity_coldkey', 'entity_hotkey', 'synthetic_hotkey',
                               'nonce', 'timestamp', 'signature']
            missing_fields = [field for field in required_fields if field not in data]
            if missing_fields:
                return jsonify({'error': f'Missing required fields: {", ".join(missing_fields)}'}), 400

            entity_coldkey = data['entity_coldkey']
            entity_hotkey = data['entity_hotkey']
            synthetic_hotkey = data['synthetic_hotkey']
            nonce = data['nonce']
            timestamp = data['timestamp']

            if not isinstance(synthetic_hotkey, str) or not synthetic_hotkey:
                return jsonify({'error': 'synthetic_hotkey must be a non-empty string'}), 400
            if not isinstance(nonce, str) or not nonce:
                return jsonify({'error': 'nonce must be a non-empty string'}), 400
            if not isinstance(timestamp, int) or isinstance(timestamp, bool):
                return jsonify({'error': 'timestamp must be an integer in milliseconds'}), 400

            # request.get_json() parses the literals NaN and Infinity, and NaN passes a plain range
            # check, so the size must be a finite positive number within the pro cap. The floor at the
            # subaccount's standard size is checked in entity_manager, which can see the subaccount.
            pro_account_size = data.get('pro_account_size')
            if pro_account_size is not None:
                size_error = pro_account_size_error(pro_account_size)
                if size_error:
                    return jsonify({'error': size_error}), 400

            # A synthetic hotkey carries its owner: <entity_hotkey>_<subaccount_id>. Pairing that with
            # the signature and the on-chain coldkey check below is what makes ownership cryptographic.
            parsed_entity_hotkey, _ = parse_synthetic_hotkey(synthetic_hotkey)
            if parsed_entity_hotkey is None:
                return jsonify({'error': f'{synthetic_hotkey} is not a subaccount'}), 400
            if parsed_entity_hotkey != entity_hotkey:
                return jsonify({'error': f'Subaccount {synthetic_hotkey} does not belong to entity {entity_hotkey}'}), 403

            # The signature binds the target subaccount and the size asked for; nonce + timestamp
            # make it single use. pro_account_size is part of the signed message when sent.
            signed_fields = {
                "entity_coldkey": entity_coldkey,
                "entity_hotkey": entity_hotkey,
                "synthetic_hotkey": synthetic_hotkey,
                "nonce": nonce,
                "timestamp": timestamp,
            }
            if pro_account_size is not None:
                signed_fields["pro_account_size"] = pro_account_size

            keypair = Keypair(ss58_address=entity_coldkey)
            signed_message = json.dumps(signed_fields, sort_keys=True).encode('utf-8')

            is_valid = keypair.verify(signed_message, bytes.fromhex(data['signature']))
            if not is_valid:
                return jsonify({'error': 'Invalid signature. Request unauthorized'}), 401

            owns_hotkey = self._verify_coldkey_owns_hotkey(entity_coldkey, entity_hotkey)
            if not owns_hotkey:
                return jsonify({'error': 'Coldkey does not own the specified hotkey'}), 403

            if not self._entity_client.get_subaccount_info_for_synthetic(synthetic_hotkey):
                return jsonify({'error': f'Subaccount {synthetic_hotkey} not found'}), 404

            # Consume the nonce only after the signature and ownership checks pass
            nonce_ok, nonce_error = self.nonce_manager.is_valid_request(
                address=f"{entity_coldkey}::{entity_hotkey}", nonce=nonce, timestamp=timestamp
            )
            if not nonce_ok:
                return jsonify({'error': nonce_error}), 401

            # Gates the hop, sizes the account, charges the promotion fee, closes positions, cancels
            # limit orders, restarts the ledgers, and moves the bucket - rolling the sizing back if
            # any of it fails.
            success, message = self._challenge_period_client.promote_subaccount(
                synthetic_hotkey, TimeUtil.now_in_millis(), pro_account_size
            )
            if not success:
                return jsonify({'error': message}), 400

            subaccount = self._entity_client.get_subaccount_info_for_synthetic(synthetic_hotkey) or {}
            bucket = self._challenge_period_client.get_miner_bucket(synthetic_hotkey)
            logger.info(f"Promotion for {synthetic_hotkey}: {message}")
            return jsonify({
                'status': 'success',
                'message': message,
                'synthetic_hotkey': synthetic_hotkey,
                'bucket': bucket.value if bucket else None,
                'pro_account_size': subaccount.get('pro_account_size'),
                'account_size': subaccount.get('account_size'),
                'payout_scale': subaccount.get('payout_scale'),
                'pro_fee_theta': subaccount.get('pro_fee_theta'),
                'pro_fee_theta_pending': subaccount.get('pro_fee_theta_pending'),
            }), 200

        except Exception as e:
            logger.error(f"Error promoting subaccount: {e}")
            logger.error(traceback.format_exc())
            return jsonify({'error': 'Internal server error promoting subaccount'}), 500

    def eliminate_subaccount(self):
        """
        Eliminate a subaccount.

        Example:
        curl -X POST http://localhost:48888/entity/subaccount/eliminate \\
          -H "Authorization: Bearer YOUR_API_KEY" \\
          -H "Content-Type: application/json" \\
          -d '{"entity_hotkey": "5GhDr...", "subaccount_id": 0, "reason": "manual_elimination"}'

        Requires an admin API key (ValiConfig.ADMIN_API_TIER) or the API key of the entity that owns the
        subaccount (tier 200, its alias the entity hotkey).
        """
        # Check API key authentication
        api_key = self._get_api_key_safe()
        if not self.is_valid_api_key(api_key):
            return jsonify({'error': 'Unauthorized access'}), 401

        # Check if API key has tier 200 access
        if not self.can_access_tier(api_key, 200):
            return jsonify({'error': 'Your API key does not have access to tier 200 data'}), 403

        # Check if entity client is available
        if not self._entity_client:
            return jsonify({'error': 'Entity management not available'}), 503

        try:
            # Parse and validate request
            if not request.is_json:
                return jsonify({'error': 'Content-Type must be application/json'}), 400

            data = request.get_json()
            if not data:
                return jsonify({'error': 'Invalid JSON body'}), 400

            # Validate required fields
            required_fields = ['entity_hotkey', 'subaccount_id']
            for field in required_fields:
                if field not in data:
                    return jsonify({'error': f'Missing required field: {field}'}), 400

            entity_hotkey = data['entity_hotkey']
            subaccount_id = data['subaccount_id']
            reason = data.get('reason', 'manual_elimination')
            if not isinstance(entity_hotkey, str):
                return jsonify({'error': 'entity_hotkey must be a string'}), 400
            if not isinstance(reason, str) or len(reason) > 256:
                return jsonify({'error': 'reason must be a string of at most 256 characters'}), 400

            # Only an admin key or the owning entity's key eliminates a subaccount
            if (not self.can_access_tier(api_key, ValiConfig.ADMIN_API_TIER)
                    and self.api_key_to_alias.get(api_key) != entity_hotkey):
                return jsonify({'error': 'This API key may only eliminate its own entity\'s subaccounts'}), 403

            # Validate subaccount_id is a non-negative integer
            if isinstance(subaccount_id, bool) or not isinstance(subaccount_id, int) or subaccount_id < 0:
                return jsonify({'error': 'subaccount_id must be a non-negative integer'}), 400

            # Eliminate subaccount via RPC
            success, message = self._entity_client.eliminate_subaccount(
                entity_hotkey=entity_hotkey,
                subaccount_id=subaccount_id,
                reason=reason
            )

            if success:
                return jsonify({
                    'status': 'success',
                    'message': message
                }), 200
            else:
                return jsonify({'error': message}), 400

        except Exception as e:
            logger.error(f"Error eliminating subaccount: {e}")
            return jsonify({'error': 'Internal server error eliminating subaccount'}), 500

    def _closed_by_its_miner(self, hotkey: str) -> str | None:
        """The refusal for an account its standard miner closed by withdrawing the collateral, which no reversal
        reopens; None for every other hotkey."""
        if is_synthetic_hotkey(hotkey):
            return None
        elimination = self._elimination_client.get_elimination(hotkey)
        if elimination and elimination.get('reason') == EliminationReason.ACCOUNT_CLOSED.value:
            return f'The account of {hotkey} was closed by its miner ({elimination["reason"]}) and cannot be reopened'
        # A refund granted is never paid twice: reopening would let the account close and earn it again
        record = self._miner_account_client.get_standard_account(hotkey)
        if isinstance(record, StandardMinerAccount) and record.burns_collateral and record.refund_usd:
            return (f'The account of {hotkey} was granted a refund of ${record.refund_usd:,.2f} when it ended and '
                    f'cannot be reopened')
        # A fixed-size account closes only by its miner's withdrawal, row or not
        size_lock = getattr(self._miner_account_client.get_account(hotkey), 'size_lock', None)
        if isinstance(size_lock, AccountSizeLock) and size_lock.is_closed:
            return f'The account of {hotkey} was closed by its miner and cannot be reopened'
        return None

    def revert_elimination(self, hotkey: str):
        """
        Revert an elimination for a hotkey (regular or synthetic). Updates:
          - Elimination manager: removes the elimination record
          - Debt ledger: deleted
          - Challenge period manager: appends the penultimate bucket at the current time (restoring it),
            resets drawdown cache, syncs MinerAccount, saves to disk

        Query params:
          reopen_positions: if "true", strips force-close orders and reopens positions
          reopen_orders: if "true", restores ELIMINATION_CANCELLED limit orders

        Example:
        curl -X POST "http://localhost:48888/admin/revert-elimination/<hotkey>?reopen_positions=true&reopen_orders=true" \\
          -H "Authorization: Bearer YOUR_API_KEY"
        """
        api_key = self._get_api_key_safe()
        if not self.is_valid_api_key(api_key):
            return jsonify({'error': 'Unauthorized access'}), 401
        if not self.can_access_tier(api_key, 500):
            return jsonify({'error': 'Revert elimination endpoint requires tier 500 access'}), 403

        reopen_positions = str(request.args.get('reopen_positions', 'false')).strip().lower() == 'true'
        reopen_orders = str(request.args.get('reopen_orders', 'false')).strip().lower() == 'true'

        try:
            closed_by_miner = self._closed_by_its_miner(hotkey)
            if closed_by_miner:
                return jsonify({'error': closed_by_miner}), 400
            self._elimination_client.remove_elimination(hotkey)
            self._challenge_period_client.revert_elimination(hotkey)

            if is_synthetic_hotkey(hotkey):
                self._entity_client.restore_subaccount(hotkey)
            else:
                self._miner_account_client.reopen_standard_account(hotkey, TimeUtil.now_in_millis())

            self._perf_ledger_client.wipe_miners_perf_ledgers([hotkey], wipe_frozen=True)
            self._debt_ledger_client.delete_debt_ledger(hotkey)

            if reopen_positions:
                self._position_client.wipe_hotkey(hotkey, reopen_force_closed_orders=True)

            restored_orders = 0
            if reopen_orders:
                restored_orders = self._limit_order_client.restore_cancelled_limit_orders(hotkey)

            return jsonify({
                'status': 'success',
                'hotkey': hotkey,
                'reopen_force_closed_positions': reopen_positions,
                'restored_limit_orders': restored_orders,
            }), 200

        except Exception as e:
            logger.error(f"Error reverting elimination for {hotkey}: {e}")
            logger.error(traceback.format_exc())
            return jsonify({'error': f'Internal server error: {str(e)}'}), 500

    def unseal_week(self, hotkey: str):
        """
        Drop one settled payout-week record so the next ledger build recomputes it.

        A closed payout week is sealed with the paid/withheld decision it was settled on, and every
        rebuild replays that record instead of recomputing it. This is the deliberate door for
        correcting one: use it only when the sealed week is known to be wrong, because the next
        build will re-derive it from whatever the ledgers say at that point.

        Query params:
          week_start_ms: Monday 00:00 UTC of the week to unseal (required)

        Example:
        curl -X POST "http://localhost:48888/admin/unseal-week/<hotkey>?week_start_ms=1700000000000" \\
          -H "Authorization: Bearer YOUR_API_KEY"
        """
        api_key = self._get_api_key_safe()
        if not self.is_valid_api_key(api_key):
            return jsonify({'error': 'Unauthorized access'}), 401
        if not self.can_access_tier(api_key, 500):
            return jsonify({'error': 'Unseal week endpoint requires tier 500 access'}), 403

        raw_week_start = request.args.get('week_start_ms')
        try:
            week_start_ms = int(raw_week_start)
        except (TypeError, ValueError):
            return jsonify({'error': 'week_start_ms is required and must be an integer'}), 400

        if week_start_ms != TimeUtil.ms_at_start_of_week(week_start_ms):
            return jsonify({
                'error': f'week_start_ms must be Monday 00:00 UTC; got {week_start_ms}'
            }), 400

        try:
            removed = self._debt_ledger_client.unseal_week(hotkey, week_start_ms)
            return jsonify({
                'status': 'success',
                'hotkey': hotkey,
                'week_start_ms': week_start_ms,
                'unsealed': removed,
            }), 200
        except Exception as e:
            logger.error(f"Error unsealing week for {hotkey}: {e}")
            return jsonify({'error': f'Internal server error: {str(e)}'}), 500

    def get_settled_segments(self, hotkey: str):
        """
        List the payouts settled early for a subaccount because an account switch wiped its account.

        A subaccount promoted mid-week traded part of that week on the account being wound down.
        The switch archives its positions and deletes its perf, debt and penalty ledgers, so the
        payout for that stretch is settled at the switch and recorded instead. Nothing recomputes
        these records - the data they came from is gone - which is why they can be corrected below.

        Example:
        curl "http://localhost:48888/admin/settled-segment/<hotkey>" \\
          -H "Authorization: Bearer YOUR_API_KEY"
        """
        api_key = self._get_api_key_safe()
        if not self.is_valid_api_key(api_key):
            return jsonify({'error': 'Unauthorized access'}), 401
        if not self.can_access_tier(api_key, 500):
            return jsonify({'error': 'Settled segment endpoint requires tier 500 access'}), 403

        try:
            segments = self._debt_ledger_client.get_settled_segments(hotkey)
            return jsonify({
                'status': 'success',
                'hotkey': hotkey,
                'settled_segments': [segment.to_dict() for segment in segments],
            }), 200
        except Exception as e:
            logger.error(f"Error reading settled segments for {hotkey}: {e}")
            return jsonify({'error': f'Internal server error: {str(e)}'}), 500

    def correct_settled_segment(self, hotkey: str):
        """
        Correct or drop one settled-segment record.

        Nothing rebuilds these records, so a wrong figure stays wrong until it is corrected here,
        and a removed one is gone for good. Use only when the settled amount is known to be wrong.

        Query params:
          segment_end_ms: the account switch that identifies the record (required)
          payout_usd:     the corrected payout (required unless remove=true)
          remove:         true to drop the record entirely

        Example:
        curl -X POST "http://localhost:48888/admin/settled-segment/<hotkey>?segment_end_ms=1700000000000&payout_usd=1234.56" \\
          -H "Authorization: Bearer YOUR_API_KEY"
        """
        api_key = self._get_api_key_safe()
        if not self.is_valid_api_key(api_key):
            return jsonify({'error': 'Unauthorized access'}), 401
        if not self.can_access_tier(api_key, 500):
            return jsonify({'error': 'Settled segment endpoint requires tier 500 access'}), 403

        try:
            segment_end_ms = int(request.args.get('segment_end_ms'))
        except (TypeError, ValueError):
            return jsonify({'error': 'segment_end_ms is required and must be an integer'}), 400

        remove = request.args.get('remove', '').lower() == 'true'
        payout_usd = None
        if not remove:
            try:
                payout_usd = float(request.args.get('payout_usd'))
            except (TypeError, ValueError):
                return jsonify({
                    'error': 'payout_usd is required and must be a number unless remove=true'
                }), 400
            if not math.isfinite(payout_usd) or payout_usd < 0:
                return jsonify({'error': f'payout_usd must be a finite non-negative number; got {payout_usd}'}), 400

        try:
            if remove:
                changed = self._debt_ledger_client.remove_settled_segment(hotkey, segment_end_ms)
            else:
                changed = self._debt_ledger_client.amend_settled_segment(hotkey, segment_end_ms, payout_usd)
            return jsonify({
                'status': 'success',
                'hotkey': hotkey,
                'segment_end_ms': segment_end_ms,
                'removed' if remove else 'amended': changed,
                'payout_usd': payout_usd,
            }), 200
        except Exception as e:
            logger.error(f"Error correcting settled segment for {hotkey}: {e}")
            return jsonify({'error': f'Internal server error: {str(e)}'}), 500

    def get_entity_whitelist(self):
        """
        List the entity whitelist: hotkeys that register the listed roles without the registration fee.
        Kept by the mothership only. Requires tier 500 access.

        Example:
        curl "http://localhost:48888/admin/entity-whitelist" -H "Authorization: Bearer YOUR_API_KEY"
        """
        api_key = self._get_api_key_safe()
        if not self.is_valid_api_key(api_key):
            return jsonify({'error': 'Unauthorized access'}), 401
        if not self.can_access_tier(api_key, 500):
            return jsonify({'error': 'Entity whitelist endpoint requires tier 500 access'}), 403
        if not self._entity_client:
            return jsonify({'error': 'Entity management not available'}), 503
        try:
            return jsonify({'status': 'success', 'whitelist': self._entity_client.get_entity_whitelist()}), 200
        except Exception as e:
            logger.error(f"Error reading entity whitelist: {e}")
            return jsonify({'error': f'Internal server error: {str(e)}'}), 500

    def set_entity_whitelist_entry(self):
        """
        Add a hotkey to the entity whitelist, or replace its entry. Entity registration then waives the
        registration fee, and the collateral it would need, for each role listed. Removing or changing an
        entry does not affect roles already registered. Mothership only. Requires tier 500 access.

        JSON body:
          hotkey: the entity hotkey (SS58)
          roles: list of EntityRole values, e.g. ["permissionless_entity_miner"]
          note: optional, at most 256 characters (who the affiliate is, why)

        Example:
        curl -X POST "http://localhost:48888/admin/entity-whitelist" \\
          -H "Authorization: Bearer YOUR_API_KEY" -H "Content-Type: application/json" \\
          -d '{"hotkey": "5GhDr...", "roles": ["permissionless_entity_miner"], "note": "Acme Exchange"}'
        """
        api_key = self._get_api_key_safe()
        if not self.is_valid_api_key(api_key):
            return jsonify({'error': 'Unauthorized access'}), 401
        if not self.can_access_tier(api_key, 500):
            return jsonify({'error': 'Entity whitelist endpoint requires tier 500 access'}), 403
        if not self._entity_client:
            return jsonify({'error': 'Entity management not available'}), 503
        data = request.get_json(silent=True)
        if not isinstance(data, dict) or 'hotkey' not in data or 'roles' not in data:
            return jsonify({'error': 'Body must be a JSON object with hotkey and roles'}), 400
        try:
            success, message = self._entity_client.set_entity_whitelist_entry(data['hotkey'], data['roles'], data.get('note'))
        except Exception as e:
            logger.error(f"Error updating entity whitelist: {e}")
            return jsonify({'error': f'Internal server error: {str(e)}'}), 500
        if not success:
            return jsonify({'error': message}), 400
        return jsonify({'status': 'success', 'message': message}), 200

    def remove_entity_whitelist_entry(self, hotkey: str):
        """
        Remove a hotkey from the entity whitelist. Roles it already registered are kept. Mothership only.
        Requires tier 500 access.

        Example:
        curl -X DELETE "http://localhost:48888/admin/entity-whitelist/<hotkey>" -H "Authorization: Bearer YOUR_API_KEY"
        """
        api_key = self._get_api_key_safe()
        if not self.is_valid_api_key(api_key):
            return jsonify({'error': 'Unauthorized access'}), 401
        if not self.can_access_tier(api_key, 500):
            return jsonify({'error': 'Entity whitelist endpoint requires tier 500 access'}), 403
        if not self._entity_client:
            return jsonify({'error': 'Entity management not available'}), 503
        try:
            success, message = self._entity_client.remove_entity_whitelist_entry(hotkey)
        except Exception as e:
            logger.error(f"Error updating entity whitelist: {e}")
            return jsonify({'error': f'Internal server error: {str(e)}'}), 500
        if not success:
            return jsonify({'error': message}), 404 if 'not on the entity whitelist' in message else 400
        return jsonify({'status': 'success', 'message': message}), 200

    def get_pem_blacklist(self):
        """
        List the blacklisted permissionless entity miners. Requires tier 500 access.

        Example:
        curl "http://localhost:48888/admin/entity-blacklist" -H "Authorization: Bearer YOUR_API_KEY"
        """
        api_key = self._get_api_key_safe()
        if not self.is_valid_api_key(api_key):
            return jsonify({'error': 'Unauthorized access'}), 401
        if not self.can_access_tier(api_key, 500):
            return jsonify({'error': 'Entity blacklist endpoint requires tier 500 access'}), 403
        if not self._entity_client:
            return jsonify({'error': 'Entity management not available'}), 503
        try:
            return jsonify({'status': 'success', 'blacklist': self._entity_client.get_pem_blacklist()}), 200
        except Exception as e:
            logger.error(f"Error reading entity blacklist: {e}")
            return jsonify({'error': f'Internal server error: {str(e)}'}), 500

    def set_pem_blacklisted(self):
        """
        Blacklist a permissionless entity miner: validators refuse the orders it relays, traders cannot name it as their
        referral, and its referral and terminal shares stay with its traders until the blacklist is lifted. Mothership
        only; broadcast to the other validators. Requires tier 500 access.

        JSON body:
          hotkey: the permissionless entity miner's hotkey (SS58)

        Example:
        curl -X POST "http://localhost:48888/admin/entity-blacklist" \\
          -H "Authorization: Bearer YOUR_API_KEY" -H "Content-Type: application/json" -d '{"hotkey": "5GhDr..."}'
        """
        api_key = self._get_api_key_safe()
        if not self.is_valid_api_key(api_key):
            return jsonify({'error': 'Unauthorized access'}), 401
        if not self.can_access_tier(api_key, 500):
            return jsonify({'error': 'Entity blacklist endpoint requires tier 500 access'}), 403
        if not self._entity_client:
            return jsonify({'error': 'Entity management not available'}), 503
        data = request.get_json(silent=True)
        if not isinstance(data, dict) or not isinstance(data.get('hotkey'), str):
            return jsonify({'error': 'Body must be a JSON object with hotkey'}), 400
        try:
            success, message = self._entity_client.set_pem_blacklisted(data['hotkey'], True)
        except Exception as e:
            logger.error(f"Error updating entity blacklist: {e}")
            return jsonify({'error': f'Internal server error: {str(e)}'}), 500
        if not success:
            return jsonify({'error': message}), 400
        return jsonify({'status': 'success', 'message': message}), 200

    def remove_pem_blacklisted(self, hotkey: str):
        """
        Lift a permissionless entity miner's blacklist: it relays orders and is paid its shares again, including those
        of the weeks it was blacklisted. Mothership only; broadcast to the other validators. Requires tier 500 access.

        Example:
        curl -X DELETE "http://localhost:48888/admin/entity-blacklist/<hotkey>" -H "Authorization: Bearer YOUR_API_KEY"
        """
        api_key = self._get_api_key_safe()
        if not self.is_valid_api_key(api_key):
            return jsonify({'error': 'Unauthorized access'}), 401
        if not self.can_access_tier(api_key, 500):
            return jsonify({'error': 'Entity blacklist endpoint requires tier 500 access'}), 403
        if not self._entity_client:
            return jsonify({'error': 'Entity management not available'}), 503
        try:
            success, message = self._entity_client.set_pem_blacklisted(hotkey, False)
        except Exception as e:
            logger.error(f"Error updating entity blacklist: {e}")
            return jsonify({'error': f'Internal server error: {str(e)}'}), 500
        if not success:
            return jsonify({'error': message}), 404 if 'not blacklisted' in message else 400
        return jsonify({'status': 'success', 'message': message}), 200

    def close_permissionless_entity_miner(self):
        """
        Close a permissionless entity miner at its own request, for good: validators refuse the orders it relays,
        traders cannot name it as their referral, and its referral and terminal shares stay with its traders. If it holds
        no other role its entity slot is freed. Processed by the mothership and broadcast to the other validators.

        Example:
        curl -X POST http://localhost:48888/entity/close \\
          -H "Content-Type: application/json" \\
          -d '{
            "entity_coldkey": "5FxY...",
            "entity_hotkey": "5GhDr...",
            "network": "finney",
            "nonce": "a-single-use-string",
            "timestamp": 1700000000000,
            "signature": "<the coldkey signature over the sorted JSON of close_pem (true), entity_coldkey, entity_hotkey, network, nonce and timestamp, hex without 0x>"
          }'

        close_pem is signed but not sent, so the signature verifies on no other endpoint.
        """
        if not self._entity_client:
            return jsonify({'error': 'Entity management not available'}), 503
        try:
            data = request.get_json(silent=True)
            if not isinstance(data, dict):
                return jsonify({'error': 'Invalid JSON body'}), 400
            for field in ('entity_coldkey', 'entity_hotkey', 'network', 'nonce', 'timestamp', 'signature'):
                if field not in data:
                    return jsonify({'error': f'Missing required field: {field}'}), 400
            if data['network'] != self.network:
                return jsonify({'error': f"This request is for network {data['network']}; this validator serves {self.network}"}), 400
            entity_coldkey, entity_hotkey = data['entity_coldkey'], data['entity_hotkey']
            try:
                keypair = Keypair(ss58_address=entity_coldkey)
                signature = bytes.fromhex(data['signature'])
                timestamp = int(data['timestamp'])
            except Exception:
                return jsonify({'error': 'entity_coldkey must be an SS58 address, signature a hex string and '
                                         'timestamp an integer'}), 400
            message = json.dumps({
                "close_pem": True,
                "entity_coldkey": entity_coldkey,
                "entity_hotkey": entity_hotkey,
                "network": data['network'],
                "nonce": data['nonce'],
                "timestamp": data['timestamp']
            }, sort_keys=True).encode('utf-8')
            try:
                is_valid = keypair.verify(message, signature)
            except ValueError:  # a signature of the wrong length
                is_valid = False
            if not is_valid:
                return jsonify({'error': 'Invalid signature. Request unauthorized'}), 401
            if not self._verify_coldkey_owns_hotkey(entity_coldkey, entity_hotkey):
                return jsonify({'error': 'Coldkey does not own the specified hotkey'}), 403
            nonce_ok, nonce_error = self.nonce_manager.is_valid_request(
                address=f"{entity_coldkey}::{entity_hotkey}", nonce=str(data['nonce']), timestamp=timestamp)
            if not nonce_ok:
                return jsonify({'error': nonce_error}), 401
            success, result = self._entity_client.close_permissionless_entity_miner(entity_hotkey)
        except Exception as e:
            logger.error(f"Error closing permissionless entity miner: {e}")
            logger.error(traceback.format_exc())
            return jsonify({'error': 'Internal server error'}), 500
        if not success:
            return jsonify({'error': result}), 400
        return jsonify({'status': 'success', 'message': result}), 200

    def eliminate_hotkey(self, hotkey: str):
        """
        Manually eliminate a hotkey. Appends an elimination row and, for subaccounts,
        updates the entity client.

        Optional JSON body:
          reason: EliminationReason value string (default: "DEREGISTERED")

        Example:
        curl -X POST "http://localhost:48888/admin/eliminate/<hotkey>" \\
          -H "Authorization: Bearer YOUR_API_KEY" \\
          -H "Content-Type: application/json" \\
          -d '{"reason": "DEREGISTERED"}'
        """
        api_key = self._get_api_key_safe()
        if not self.is_valid_api_key(api_key):
            return jsonify({'error': 'Unauthorized access'}), 401
        if not self.can_access_tier(api_key, 500):
            return jsonify({'error': 'Eliminate hotkey endpoint requires tier 500 access'}), 403

        try:
            data = request.get_json(silent=True) or {}
            reason_str = data.get('reason', EliminationReason.DEREGISTERED.value)
            try:
                reason = EliminationReason(reason_str)
            except ValueError:
                valid = [r.value for r in EliminationReason]
                return jsonify({'error': f'Invalid reason. Must be one of: {valid}'}), 400
            if reason == EliminationReason.ACCOUNT_CLOSED:
                return jsonify({'error': f'{reason.value} is recorded by the withdrawal that closes an account'}), 400

            if is_synthetic_hotkey(hotkey):
                entity_hotkey, subaccount_id = parse_synthetic_hotkey(hotkey)
                if not entity_hotkey or subaccount_id is None:
                    return jsonify({'error': f'Invalid synthetic hotkey: {hotkey}'}), 400
                success, message = self._entity_client.eliminate_subaccount(
                    entity_hotkey=entity_hotkey,
                    subaccount_id=subaccount_id,
                    reason=reason_str,
                )
                if not success:
                    logger.warning(f"Entity client eliminate_subaccount failed for {hotkey}: {message}")

            self._elimination_client.append_elimination_row(hotkey, reason)
            self._challenge_period_client.set_miner_bucket(hotkey, MinerBucket.ELIMINATED, TimeUtil.now_in_millis())
            self._miner_account_client.set_miner_bucket(hotkey, MinerBucket.ELIMINATED)

            return jsonify({
                'status': 'success',
                'hotkey': hotkey,
                'reason': reason.value,
            }), 200

        except Exception as e:
            logger.error(f"Error eliminating hotkey {hotkey}: {e}")
            logger.error(traceback.format_exc())
            return jsonify({'error': f'Internal server error: {str(e)}'}), 500

    def get_subaccount_dashboard(self, synthetic_hotkey):
        """
        Get comprehensive dashboard data for a subaccount.

        This endpoint aggregates data from multiple RPC services:
        - Subaccount info (status, timestamps)
        - Challenge period status (bucket, start time)
        - Debt ledger data (DebtLedger instance)
        - Position data (positions, leverage)
        - Statistics (cached miner statistics with metrics, scores, rankings)
        - Elimination status (if eliminated)

        Example:
        curl -H "Authorization: Bearer YOUR_API_KEY" \
             http://localhost:48888/entity/subaccount/entity_alpha_0
        """
        access_error, _ = self._authorize_hotkey_read(synthetic_hotkey, ValiConfig.SUBACCOUNT_SUBSCRIPTION_TIER)
        if access_error is not None:
            return access_error

        # Check if entity client is available
        if not self._entity_client:
            return jsonify({'error': 'Entity management not available'}), 503

        try:
            # Get dashboard data via RPC
            dashboard_data = self._entity_client.get_subaccount_dashboard_data(synthetic_hotkey)

            if dashboard_data:
                # Serialize the dashboard payload (excluding the timestamp wrapper which changes every call)
                dashboard_json = json.dumps(dashboard_data, cls=CustomEncoder, sort_keys=True)

                # Compute ETag from dashboard content
                etag = '"' + hashlib.md5(dashboard_json.encode()).hexdigest() + '"'

                # Check If-None-Match
                if_none_match = request.headers.get('If-None-Match')
                if if_none_match == etag:
                    return Response(status=304, headers={'ETag': etag})

                # Build full response with ETag
                response_data = json.dumps({
                    'status': 'success',
                    'dashboard': dashboard_data,
                    'timestamp': TimeUtil.now_in_millis()
                }, cls=CustomEncoder)

                response = Response(response_data, content_type='application/json')
                response.headers['ETag'] = etag
                return response, 200
            else:
                return jsonify({'error': f'Subaccount {synthetic_hotkey} not found'}), 404

        except Exception as e:
            logger.error(f"Error retrieving dashboard for {synthetic_hotkey}: {e}")
            return jsonify({'error': 'Internal server error retrieving dashboard'}), 500

    def get_hl_trader(self, hl_address: str):
        """
        Public endpoint — no authentication required.
        Resolves a Hyperliquid address to its synthetic hotkey and returns the
        full subaccount dashboard. subaccount_info includes hl_address and
        payout_address for HL subaccounts.

        Example:
        curl http://localhost:48888/hl-traders/0xabcd1234...
        """
        if not self._entity_client:
            return jsonify({'error': 'Entity management not available'}), 503

        # Resolve hl_address -> synthetic_hotkey
        try:
            synthetic_hotkey = self._entity_client.get_synthetic_hotkey_for_hl_address(hl_address)
        except Exception as e:
            logger.error(f"get_hl_trader: lookup failed for {hl_address}: {e}")
            return jsonify({'status': 'error', 'message': 'Internal error'}), 500

        if not synthetic_hotkey:
            return jsonify({'status': 'error', 'message': 'HL address not found'}), 404

        try:
            subaccount_info = self._entity_client.get_subaccount_dashboard(synthetic_hotkey)
            if subaccount_info is None:
                return jsonify({'status': 'error', 'message': 'Trader data not available'}), 404
        except Exception as e:
            logger.error(f"get_hl_trader: subaccount lookup failed for {synthetic_hotkey}: {e}")
            return jsonify({'status': 'error', 'message': 'Internal error'}), 500

        ## TODO: update below when merging websocket v2
        dashboard = {"subaccount_info": subaccount_info}

        def add_to_dashboard(section, function, *args, **kwargs):
            try:
                section_data = function(synthetic_hotkey, *args, **kwargs)
                if section_data is not None:
                    dashboard[section] = section_data
            except Exception as ex:
                logger.error(f"get_hl_trader: error retrieving {section} for {synthetic_hotkey}: {ex}")

        query_args = request.args
        positions_time_ms = int(query_args.get("positions_time_ms", 0))
        limit_orders_time_ms = int(query_args.get("limit_orders_time_ms", 0))

        add_to_dashboard("challenge_period", self._challenge_period_client.get_dashboard)
        add_to_dashboard("drawdown", self._challenge_period_client.get_drawdown_stats)
        add_to_dashboard("pro_stats", self._challenge_period_client.get_pro_stats)
        add_to_dashboard("elimination", self._elimination_client.get_dashboard)
        add_to_dashboard("account_size_data", self._miner_account_client.get_dashboard)
        add_to_dashboard("positions", self._position_client.get_dashboard, positions_time_ms)
        add_to_dashboard("limit_orders", self._limit_order_client.get_dashboard, limit_orders_time_ms)

        return jsonify({
            'status': 'success',
            'dashboard': dashboard,
            'timestamp': TimeUtil.now_in_millis(),
        })

    def v2_get_subaccount_dashboard(self, synthetic_hotkey: str):
        access_error, _ = self._authorize_hotkey_read(synthetic_hotkey, ValiConfig.SUBACCOUNT_SUBSCRIPTION_TIER)
        if access_error is not None:
            return access_error

        if not self._entity_client:
            return jsonify({'error': 'Entity management not available'}), HTTPStatus.SERVICE_UNAVAILABLE

        try:
            subaccount_dashboard = self._entity_client.get_subaccount_dashboard(synthetic_hotkey)
            if subaccount_dashboard is None:
                return jsonify({'error': f'Subaccount {synthetic_hotkey} not found'}), HTTPStatus.NOT_FOUND
        except Exception as e:
            logger.error(f"Error retrieving dashboard for {synthetic_hotkey}: {e}")
            return jsonify({'error': 'Internal server error retrieving dashboard'}), HTTPStatus.INTERNAL_SERVER_ERROR

        query_args = request.args
        positions_time_ms = int(query_args.get("positions_time_ms", 0))
        limit_orders_time_ms = int(query_args.get("limit_orders_time_ms", 0))
        checkpoints_time_ms = int(query_args.get("checkpoints_time_ms", 0))
        daily_returns_time_ms = int(query_args.get("daily_returns_time_ms", 0))

        dashboard = create_subaccount_dashboard(
                synthetic_hotkey,
                subaccount_dashboard,
                self._challenge_period_client,
                self._elimination_client,
                self._miner_account_client,
                self._position_client,
                self._limit_order_client,
                self._debt_ledger_client,
                self._statistics_client,
                positions_time_ms,
                limit_orders_time_ms,
                checkpoints_time_ms,
                daily_returns_time_ms,
        )

        response = {
            'status': 'success',
            'dashboard': dashboard,
            'timestamp': TimeUtil.now_in_millis()
        }

        return jsonify(response)


    # Per-category positional leverage stand-in for the /hl-traders limits endpoint.
    # The endpoint only knows a subaccount's asset class, not a specific pair, so it
    # cannot use the per-pair source of truth (leverage_utils.get_legacy_tier_positional_leverage,
    # which is pair.subaccount_tier_base_leverage × tier). This table mirrors that result
    # for one canonical pair per class. Keep in sync with the order-entry path; once
    # per-pair bases diverge inside a class, switch this endpoint to per-pair reporting.
    _ENDPOINT_TIER_POSITIONAL_LEVERAGE = {
        1: {MinerAssetClass.HL_ALL: 0.5},
        2: {MinerAssetClass.HL_ALL: 1.0},
        3: {MinerAssetClass.HL_ALL: 1.5},
        4: {MinerAssetClass.HL_ALL: 2.0},
    }

    def get_hl_trader_limits(self, hl_address: str):
        """
        Public endpoint — no authentication required.
        Returns trading limits for a Hyperliquid subaccount: account size,
        leverage tier, asset class, per-class caps, overall portfolio cap,
        and challenge period status.

        DEPRECATED: max_position_per_pair_usd is a class-level stand-in that
        misreports pairs whose subaccount_tier_base_leverage diverges from the
        canonical base (e.g. GOLDUSDC at 1.0 vs 0.5). Clients should resolve
        per-pair caps from /trade-pairs instead:
        subaccount_positional_leverage_by_tier[tier] × account_size, using the
        `tier` field returned here.

        Note: all USD figures here are multiplier × static account_size. The
        order path applies the same multipliers to the live balance
        (account_size + realized PnL − fees), so USD amounts drift apart once
        the account has realized PnL; clients tracking live caps should
        re-apply the multipliers to their own balance figure.

        Example:
        curl http://localhost:48888/hl-traders/0xabcd1234.../limits
        """
        if not self._entity_client:
            return jsonify({'error': 'Entity management not available'}), 503

        try:
            limits_data = self._entity_client.get_hl_subaccount_limits_data(hl_address)
        except Exception as e:
            logger.error(f"get_hl_trader_limits: lookup failed for {hl_address}: {e}")
            return jsonify({'status': 'error', 'message': 'Internal error'}), 500

        if limits_data is None:
            return jsonify({'status': 'error', 'message': 'HL address not found'}), 404

        account_size = limits_data['account_size']
        challenge_bucket = limits_data['challenge_bucket']

        asset_class = MinerAssetClass.HL_ALL
        in_challenge = challenge_bucket is None or challenge_bucket == MinerBucket.SUBACCOUNT_CHALLENGE.value
        _bucket = MinerBucket.SUBACCOUNT_CHALLENGE if in_challenge else MinerBucket.SUBACCOUNT_FUNDED
        tier = get_legacy_leverage_tier(_bucket, account_size)

        ###### DEPRECATED TIER POSITIONAL LEVERAGE
        max_position_per_pair_usd = account_size * self._ENDPOINT_TIER_POSITIONAL_LEVERAGE[tier][asset_class]

        response_payload = {
            'status': 'success',
            'hl_address': hl_address,
            'account_size': account_size,
            'tier': tier,
            'asset_class': asset_class.value,
            'max_position_per_pair_usd': max_position_per_pair_usd,
            'in_challenge_period': in_challenge,
            'timestamp': TimeUtil.now_in_millis(),
        }

        response_payload['max_portfolio_usd'] = account_size * ValiConfig.LEGACY_TIER_PORTFOLIO_LEVERAGE_BY_ASSET_CLASS[tier][asset_class]
        response_payload['max_asset_class_usd'] = {
            c.value: account_size * ValiConfig.LEGACY_TIER_PORTFOLIO_LEVERAGE_BY_CATEGORY[tier][c]
            for c in (
                TradePairCategory.CRYPTO,
                TradePairCategory.FOREX,
                TradePairCategory.EQUITIES,
                TradePairCategory.COMMODITIES,
                TradePairCategory.INDICES,
            )
        }

        response_body = json.dumps(response_payload, cls=CustomEncoder)
        return Response(response_body, content_type='application/json'), 200

    def get_subaccount_limits(self, synthetic_hotkey: str):
        """
        Every limit an order against this subaccount is sized against, in one call.

        All USD figures are against the live `balance`, which is what the order path applies --
        not the static account_size. Per-pair caps come back resolved in `positional_leverage`;
        `tier` and `tier_curve` also key the matching GET /trade-pairs table (a negative `tier`
        is the tier 0 floor of a subaccount with no stored tier, published there too).

        Example:
        curl -H "Authorization: Bearer YOUR_API_KEY" \
             http://localhost:48888/subaccounts/5GhDr3xy...abc_0/limits
        """
        access_error, _ = self._authorize_hotkey_read(synthetic_hotkey, ValiConfig.SUBACCOUNT_SUBSCRIPTION_TIER)
        if access_error is not None:
            return access_error

        if not self._entity_client:
            return jsonify({'error': 'Entity management not available'}), HTTPStatus.SERVICE_UNAVAILABLE

        entity_hotkey, _ = parse_synthetic_hotkey(synthetic_hotkey)
        if not entity_hotkey:
            return jsonify({'error': f'{synthetic_hotkey} is not a subaccount hotkey'}), HTTPStatus.BAD_REQUEST

        try:
            subaccount_info = self._entity_client.get_subaccount_dashboard(synthetic_hotkey)
            if subaccount_info is None:
                return jsonify({'error': f'Subaccount {synthetic_hotkey} not found'}), HTTPStatus.NOT_FOUND
            account = self._miner_account_client.get_account(synthetic_hotkey)
            if account is None:
                return jsonify({'error': f'No account for {synthetic_hotkey}'}), HTTPStatus.NOT_FOUND
        except Exception as e:
            logger.error(f"get_subaccount_limits: lookup failed for {synthetic_hotkey}: {e}")
            return jsonify({'error': 'Internal server error retrieving limits'}), HTTPStatus.INTERNAL_SERVER_ERROR

        balance = account.balance
        leverage = account.leverage_limits()
        bucket = account.miner_bucket
        asset_class = account.asset_class

        # Per-class and per-pair caps resolved by the same functions the order path applies, so
        # the tier 0 floor (per account) comes out right here as well as under its /trade-pairs key.
        class_caps = {cat.value: get_per_class_leverage_cap(account, cat) for cat in TradePairCategory}
        positional_leverage = {} if asset_class is None else {
            tp.trade_pair_id: get_max_position_leverage(account, tp)
            for tp in TradePair if asset_class.can_trade(tp, is_pro=leverage['is_pro'])
        }

        payload = {
            'status': 'success',
            'synthetic_hotkey': synthetic_hotkey,
            'account_type': subaccount_info.get('account_type'),
            'bucket': bucket.value if bucket else None,
            'asset_class': asset_class.value if asset_class else None,
            'account_size': account.account_size,
            'balance': balance,
            'buying_power': account.buying_power,
            'in_challenge_period': bool(bucket and bucket.is_subaccount_challenge),
            **leverage,
            'max_portfolio_usd': balance * leverage['portfolio_multiplier'],
            'max_asset_class_usd': {cat: cap * balance for cat, cap in class_caps.items()},
            'positional_leverage': positional_leverage,
            'capital_used': account.capital_used,
            'capital_used_by_class': {cat.value: amt for cat, amt in account.capital_used_by_class.items()},
            'timestamp': TimeUtil.now_in_millis(),
        }

        # Correlated-exposure caps bind pro accounts only.
        if leverage['is_pro']:
            payload['correlation_limits'] = build_correlated_exposure_report(
                {k: (v[0], v[1]) for k, v in account.correlated_exposure_by_group.items()}, balance
            )

        # Entity collateral bounds every subaccount under the entity, so it caps this one too.
        collateral = {'entity_hotkey': entity_hotkey}
        try:
            headroom_theta = self._entity_collateral_client.get_entity_collateral_headroom(entity_hotkey)
            collateral['headroom_theta'] = headroom_theta
            # The margin this subaccount could still open against the headroom: theta * CPT / multiplier,
            # at this subaccount's margin CPT and payout multiplier (see compute_entity_required_collateral).
            margin_cpt = ValiConfig.PRO_MARGIN_CPT if bucket == MinerBucket.PRO_FUNDED else ValiConfig.MARGIN_CPT
            multiplier = 1.0
            if bucket == MinerBucket.PRO_CHALLENGE_FROM_STANDARD:
                payout_scale = (self._entity_client.get_subaccount_info_for_synthetic(synthetic_hotkey) or {}).get('payout_scale')
                multiplier = ValiConfig.PRO_TRANSITION_PAYOUT_MULTIPLIER if payout_scale is None else payout_scale
            # None means the entity's balance is unknown, which is not the same as no headroom.
            collateral['headroom_usd'] = (None if headroom_theta is None
                                          else headroom_theta * margin_cpt / multiplier)
            collateral['subaccount_margin_usd'] = self._entity_collateral_client.compute_subaccount_margin_requirement(
                synthetic_hotkey, bucket
            )
        except Exception as e:
            logger.error(f"get_subaccount_limits: collateral lookup failed for {synthetic_hotkey}: {e}")
            collateral['error'] = 'Collateral data unavailable'
        payload['entity_collateral'] = collateral

        return Response(json.dumps(payload, cls=CustomEncoder), content_type='application/json'), 200

    def get_hl_leaderboard(self):
        """
        Public endpoint — no authentication required.
        Returns aggregated leaderboard data for all Hyperliquid traders:
        summary metrics, funded traders table, and in-challenge traders table.

        Example:
        curl http://localhost:48888/hl-leaderboard
        curl http://localhost:48888/hl-leaderboard?entity_hotkey=xxxx
        """
        if not self._entity_client:
            return jsonify({'error': 'Entity management not available'}), 503

        entity_hotkey = request.args.get('entity_hotkey') or None

        try:
            leaderboard = self._entity_client.get_hl_leaderboard_data(entity_hotkey=entity_hotkey)
        except Exception as e:
            logger.error(f"get_hl_leaderboard: failed: {e}")
            return jsonify({'status': 'error', 'message': 'Internal error'}), 500

        response_body = json.dumps(leaderboard, cls=CustomEncoder)
        return Response(response_body, content_type='application/json'), 200

    def calculate_subaccount_payout(self):
        """
        Calculate payout for a subaccount based on debt ledger checkpoints.

        Request body:
        {
            "subaccount_uuid": "uuid-string",
            "start_time_ms": 1234567890000,
            "end_time_ms": 1234567890000
        }

        Response:
        {
            "status": "success",
            "payout_data": {
                "hotkey": "entity_hotkey_0",
                "total_checkpoints": 10,
                "checkpoints": [...],
                "payout": 1234.56
            },
            "timestamp": 1234567890000
        }

        Requires tier 200 access.
        """
        # Check API key authentication
        api_key = self._get_api_key_safe()
        if not self.is_valid_api_key(api_key):
            return jsonify({'error': 'Unauthorized access'}), 401

        # Check tier 200 access
        if not self.can_access_tier(api_key, 200):
            return jsonify({'error': 'Your API key does not have access to tier 200 data'}), 403

        # Check if entity client is available
        if not self._entity_client:
            return jsonify({'error': 'Entity management not available'}), 503

        try:
            # Parse JSON request
            if not request.is_json:
                return jsonify({'error': 'Content-Type must be application/json'}), 400

            data = request.get_json()
            if not data:
                return jsonify({'error': 'Invalid JSON body'}), 400

            # Validate required fields
            required_fields = ['subaccount_uuid', 'start_time_ms']
            for field in required_fields:
                if field not in data:
                    return jsonify({'error': f'Missing required field: {field}'}), 400

            subaccount_uuid = data['subaccount_uuid']

            # Validate timestamps
            try:
                start_time_ms = int(data['start_time_ms'])
                end_time_ms = int(data['end_time_ms']) if data.get('end_time_ms') is not None else None

                if start_time_ms < 0:
                    return jsonify({'error': 'Timestamps must be non-negative'}), 400

                if end_time_ms is not None:
                    if end_time_ms < 0:
                        return jsonify({'error': 'Timestamps must be non-negative'}), 400
                    if start_time_ms > end_time_ms:
                        return jsonify({'error': 'start_time_ms must be <= end_time_ms'}), 400
            except (ValueError, TypeError):
                return jsonify({'error': 'Timestamps must be valid integers'}), 400

            # Validate start_time_ms is Monday 00:00:00 UTC or 0
            # Unix epoch (1970-01-01) was a Thursday; Monday offset = (day_index + 3) % 7
            if start_time_ms != 0:
                start_day_index = start_time_ms // MS_IN_24_HOURS
                days_since_monday = (start_day_index + 3) % 7
                if start_time_ms % MS_IN_24_HOURS != 0 or days_since_monday != 0:
                    return jsonify({'error': 'start_time_ms must be Monday 00:00:00 UTC'}), 400

            # Validate end_time_ms aligns to 12-hour boundary
            if end_time_ms is not None and end_time_ms % ValiConfig.TARGET_CHECKPOINT_DURATION_MS != 0:
                return jsonify({'error': 'end_time_ms must align to a 12-hour boundary'}), 400

            # Calculate payout via EntityClient
            payout_data = self._entity_client.calculate_subaccount_payout(
                subaccount_uuid,
                start_time_ms,
                end_time_ms
            )

            # Only the entity's own key or an admin key reads a subaccount's payout
            if payout_data and not self.can_access_tier(api_key, ValiConfig.ADMIN_API_TIER):
                payout_entity, _ = parse_synthetic_hotkey(payout_data.get('hotkey') or '')
                if payout_entity is None or self.api_key_to_alias.get(api_key) != payout_entity:
                    return jsonify({'error': "This API key can only read its own entity's subaccounts"}), 403

            if payout_data:
                # An entity key reads only its own subaccounts; admin and other keys as before
                auth_error, _ = self._authorize_hotkey_read(payout_data.get('hotkey') or '', tier_required=200)
                if auth_error:
                    return auth_error
                return jsonify({
                    'status': 'success',
                    'data': payout_data,
                    'timestamp': TimeUtil.now_in_millis()
                }), 200
            else:
                return jsonify({
                    'error': f'Subaccount {subaccount_uuid} not found or has no debt ledger data'
                }), 404

        except Exception as e:
            error_msg = str(e)
            logger.error(f"Error calculating subaccount payout: {error_msg}")
            logger.error(traceback.format_exc())

            return jsonify({
                'error': 'Internal server error calculating payout',
                'detail': error_msg if self.running_unit_tests else None
            }), 500

    def set_entity_endpoint(self):
        """
        Set the public endpoint URL for an entity miner.

        Requires coldkey signature authentication (same pattern as register_entity).

        Example:
        curl -X POST http://localhost:48888/entity/set-endpoint \\
          -H "Content-Type: application/json" \\
          -d '{
            "entity_hotkey": "5GhDr...",
            "entity_coldkey": "5FxY...",
            "endpoint_url": "https://my-gateway.example.com",
            "nonce": "<random>",
            "timestamp": 1700000000000,
            "signature": "<hex sr25519 signature by the coldkey over json.dumps({action: 'set_endpoint', endpoint_url, entity_coldkey, entity_hotkey, nonce, timestamp}, sort_keys=True)>"
          }'
        """
        if not self._entity_client:
            return jsonify({'error': 'Entity management not available'}), 503

        try:
            if not request.is_json:
                return jsonify({'error': 'Content-Type must be application/json'}), 400

            data = request.get_json()
            if not data:
                return jsonify({'error': 'Invalid JSON body'}), 400

            # Validate required fields
            required_fields = ['entity_coldkey', 'entity_hotkey', 'endpoint_url', 'nonce', 'timestamp', 'signature']
            for field in required_fields:
                if field not in data:
                    return jsonify({'error': f'Missing required field: {field} (update vanta-cli to {VANTA_CLI_VERSION}: {ValiConfig.VANTA_CLI_UPDATE_STEPS})'}), 400

            entity_coldkey = data['entity_coldkey']
            entity_hotkey = data['entity_hotkey']
            endpoint_url = data['endpoint_url']
            if not isinstance(endpoint_url, str):
                return jsonify({'error': 'endpoint_url must be a string'}), 400

            # Verify signature over the action, the keys, the URL, a nonce and a timestamp
            try:
                keypair = Keypair(ss58_address=entity_coldkey)
                Keypair(ss58_address=entity_hotkey)
                signature = bytes.fromhex(data['signature'])
                timestamp = int(data['timestamp'])
            except Exception:
                return jsonify({'error': 'entity_coldkey and entity_hotkey must be SS58 addresses, '
                                         'signature a hex string and timestamp an integer'}), 400
            message = json.dumps({
                "action": "set_endpoint",
                "endpoint_url": endpoint_url,
                "entity_coldkey": entity_coldkey,
                "entity_hotkey": entity_hotkey,
                "nonce": data['nonce'],
                "timestamp": data['timestamp']
            }, sort_keys=True).encode('utf-8')
            try:
                is_valid = keypair.verify(message, signature)
            except ValueError:  # a signature of the wrong length
                is_valid = False
            if not is_valid:
                return jsonify({'error': 'Invalid signature'}), 401

            nonce_ok, nonce_error = self.nonce_manager.is_valid_request(
                address=f"{entity_coldkey}::{entity_hotkey}::set_endpoint",
                nonce=str(data['nonce']),
                timestamp=timestamp
            )
            if not nonce_ok:
                return jsonify({'error': f'{nonce_error}'}), 401

            # Verify coldkey-hotkey ownership
            owns_hotkey = self._verify_coldkey_owns_hotkey(entity_coldkey, entity_hotkey)
            if not owns_hotkey:
                return jsonify({'error': 'Coldkey does not own the specified hotkey'}), 403

            # Set endpoint URL via RPC
            success, message = self._entity_client.set_endpoint_url(
                entity_hotkey=entity_hotkey,
                endpoint_url=endpoint_url
            )

            if success:
                return jsonify({
                    'status': 'success',
                    'message': message,
                    'entity_hotkey': entity_hotkey,
                    'endpoint_url': endpoint_url
                }), 200
            else:
                return jsonify({'error': message}), 400

        except Exception as e:
            logger.error(f"Error setting entity endpoint: {e}")
            return jsonify({'error': 'Internal server error setting entity endpoint'}), 500

    def get_entity_endpoint(self):
        """
        Look up the public endpoint URL for an entity miner by HL address or subaccount.

        No authentication required.

        Example:
        curl http://localhost:48888/entity/endpoint?hl_address=0x1234...
        curl http://localhost:48888/entity/endpoint?subaccount=entity_hotkey_0
        """
        if not self._entity_client:
            return jsonify({'error': 'Entity management not available'}), 503

        try:
            hl_address = request.args.get('hl_address')
            subaccount = request.args.get('subaccount')

            if not hl_address and not subaccount:
                return jsonify({'error': 'Must provide hl_address or subaccount query parameter'}), 400

            endpoint_url = self._entity_client.get_endpoint_url_by_address(
                hl_address=hl_address,
                subaccount=subaccount
            )

            if endpoint_url:
                return jsonify({
                    'endpoint_url': endpoint_url,
                    'hl_address': hl_address,
                    'subaccount': subaccount
                }), 200
            else:
                return jsonify({
                    'error': 'No endpoint URL found for the given address',
                    'hl_address': hl_address,
                    'subaccount': subaccount
                }), 404

        except Exception as e:
            logger.error(f"Error looking up entity endpoint: {e}")
            return jsonify({'error': 'Internal server error looking up entity endpoint'}), 500

    @staticmethod
    def _signed_by_hotkey(hotkey: str, message: bytes, signature_hex) -> bool:
        """
        Whether signature_hex is the hotkey's own signature of message. What takes collateral held under a hotkey needs
        it besides the coldkey's: owning a hotkey on chain does not show that the caller holds its key. The hotkey must
        be in its standard SS58 form, the one its records are kept under (the same key can be written in others).
        """
        try:
            keypair = Keypair(ss58_address=hotkey)
            return (ss58_encode(keypair.public_key, 42) == hotkey
                    and keypair.verify(message, bytes.fromhex(signature_hex.removeprefix('0x'))))
        except Exception:  # not a hex string, or a signature of the wrong length
            return False

    def _verify_coldkey_owns_hotkey(self, coldkey_ss58: str, hotkey_ss58: str) -> bool:
        """
        Verify that a coldkey owns the specified hotkey using subtensor.

        Args:
            coldkey_ss58: The coldkey SS58 address
            hotkey_ss58: The hotkey SS58 address to verify ownership of

        Returns:
            bool: True if coldkey owns the hotkey, False otherwise
        """
        try:
            return self.contract_manager.verify_coldkey_owns_hotkey(coldkey_ss58, hotkey_ss58)
        except Exception as e:
            logger.error(f"Error verifying coldkey-hotkey ownership: {e}")
            return False


    def _get_api_key(self):
        """
        Get the API key from the query parameters or request headers.
        This is the original method kept for backward compatibility.
        """
        api_key = self._get_api_key_safe()
        if api_key is None:
            # Log when no API key is found
            logger.debug(f"No API key found in request to {request.path}")
        return api_key

    def _get_file(self, f, attempts=3, binary=False):
        """Read file with multiple attempts and return its contents."""
        file_path = os.path.abspath(os.path.join(self.data_path, f))
        if not os.path.exists(file_path):
            return None

        for attempt_number in range(attempts):
            try:
                if binary:
                    with open(file_path, 'rb') as f:
                        data = f.read()
                else:
                    if file_path.endswith('.gz'):
                        with gzip.open(file_path, 'rt', encoding='utf-8') as fh:
                            data = json.load(fh)
                    else:
                        with open(file_path, "r") as file:
                            data = json.load(file)
                return data
            except json.JSONDecodeError as e:
                if attempt_number == attempts - 1:
                    logger.error(f"Failed to decode JSON after {attempts} attempts: {file_path}")
                    raise
                else:
                    logger.debug(
                        f"Attempt {attempt_number + 1} failed with JSONDecodeError {e}, retrying..."
                    )
                time.sleep(1)  # Wait before retrying
            except Exception as e:
                logger.error(f"Unexpected error reading file {file_path}: {type(e).__name__}: {str(e)}")
                raise

    @staticmethod
    def check_vanta_cli_version(version: str) -> Optional[str]:
        """
        Check if vanta-cli version meets minimum requirements.
        This is now an enforced requirement - requests will be rejected if version is outdated.

        Args:
            version: vanta-cli version string (e.g., "1.0.5")

        Returns:
            Error message string if version is outdated or invalid, None if OK
        """
        try:
            # Parse version strings into tuples for comparison
            current = tuple(int(x) for x in version.split('.')[:3])
            minimum = tuple(int(x) for x in ValiConfig.VANTA_CLI_MINIMUM_VERSION.split('.')[:3])

            if current < minimum:
                return (f"Your vanta-cli version {version} is outdated and no longer supported. Update to vanta-cli "
                        f"{ValiConfig.VANTA_CLI_MINIMUM_VERSION} or later: {ValiConfig.VANTA_CLI_UPDATE_STEPS}")
        except (ValueError, AttributeError, IndexError):
            # Invalid version format - treat as error for security
            return f"Invalid vanta-cli version format: {version}. Reinstall vanta-cli: {ValiConfig.VANTA_CLI_UPDATE_STEPS}"
        return None



# This allows the module to be run directly for testing
if __name__ == "__main__":
    import argparse

    logger.setLevel(logging.INFO)

    # Set up command line argument parsing
    parser = argparse.ArgumentParser(description="Run the REST API server with API key authentication")
    parser.add_argument("--api-keys", type=str, default="api_keys.json", help="Path to API keys JSON file")

    parser_args = parser.parse_args()

    # Create test API keys file if it doesn't exist
    if not os.path.exists(parser_args.api_keys):
        with open(parser_args.api_keys, "w") as f:
            json.dump({"test_user": {"key": "test_key", "tier": 100}, "client": {"key": "abc", "tier": 100}}, f)
        print(f"Created test API keys file at {parser_args.api_keys}")

    print(f"REST server will run on {ValiConfig.REST_API_HOST}:{ValiConfig.REST_API_PORT} (hardcoded in ValiConfig)")

    # Create and run the server (host/port read from ValiConfig)
    server = ValidatorRestServer(
        api_keys_file=parser_args.api_keys,
        metrics_interval_minutes=1
    )
    server.run()
