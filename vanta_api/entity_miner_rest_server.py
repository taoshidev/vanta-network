# developer: jbonilla
# Copyright (c) 2025 Taoshi Inc
"""
Entity Miner REST Server - Gateway for entity miners.

Signs and forwards subaccount creation, promotion and leverage-tier
requests to the validator on behalf of an entity, and runs an optional
USDC payout daemon.

Inherits from MinerRestServer:
    POST /api/submit-order               - Synchronous order submission
    GET  /api/order-status/<order_uuid>   - Query order status

Entity-specific endpoints:
    POST /api/create-subaccount                 - Create a subaccount
    POST /api/update-subaccount-leverage-tier    - Change a subaccount's leverage tier
    POST /api/promote                            - Promote a subaccount a step up the pro track
    POST /api/pem/submit-order                   - Relay a trader-signed order (permissionless entity miner)
    POST /api/profile                            - Set or clear a display name
    GET  /api/health                             - Health check
"""
import json
import os
import re
import threading
import math
import secrets
import time
import uuid
from datetime import datetime, timezone, timedelta
from typing import Optional

from flask import jsonify, request

from miner_config import MinerConfig
from entity_management.entity_utils import pro_account_size_error, subaccount_creation_error
from vali_objects.utils.vali_utils import ValiUtils
from vali_objects.vali_config import ValiConfig
from vanta_cli.src.config import VANTA_CLI_VERSION
from vali_objects.enums.order_error_code_enum import OrderErrorCode
from vanta_api.miner_rest_server import MinerRestServer
from shared_objects.pem_envelope import EnvelopeError, verify_envelope
from time_util.time_util import TimeUtil
from vali_objects.vali_dataclasses.order_signal import Signal
from shared_objects.log import logger

try:
    from bittensor_wallet import Wallet
except ImportError:
    Wallet = None


# ==================== Entity Miner REST Server ====================

class EntityMinerRestServer(MinerRestServer):
    """
    Gateway server for entity miners.

    Extends MinerRestServer with entity-specific functionality:
    - Signs and forwards subaccount creation, promotion and leverage-tier
      requests to the validator
    - Runs an optional USDC payout daemon

    Inherits all MinerRestServer endpoints (submit-order, order-status)
    and adds entity-specific endpoints (create-subaccount,
    update-subaccount-leverage-tier, promote).
    """

    def __init__(self, api_keys_file, flask_host="0.0.0.0", flask_port=8088,
                 slack_notifier=None, prop_net_order_placer=None, **kwargs):
        # Payment daemon state
        self._payment_thread: Optional[threading.Thread] = None
        self._payment_stop_event = threading.Event()
        self._payment_service = None
        self._payment_ledger = None

        # Wallet/secrets (loaded in _initialize_clients)
        self._hotkey = None
        self._coldkey = None
        self._validator_url = None
        self._api_key = None

        super().__init__(
            prop_net_order_placer=prop_net_order_placer,
            api_keys_file=api_keys_file,
            service_name="EntityMinerRestServer",
            refresh_interval=15,
            metrics_interval_minutes=5,
            flask_host=flask_host,
            flask_port=flask_port,
            slack_notifier=slack_notifier,
            **kwargs
        )

    def _initialize_clients(self, **kwargs):
        """Load wallet secrets and start the payment daemon."""
        super()._initialize_clients(**kwargs)
        try:
            secrets = ValiUtils.get_secrets(secrets_path=MinerConfig.get_secrets_file_path())
            wallet_name = secrets.get('wallet_name')
            wallet_hotkey = secrets.get('wallet_hotkey')
            wallet_password = ValiUtils.get_secret('wallet_password', secrets_path=MinerConfig.get_secrets_file_path())
            self._validator_url = secrets.get('validator_url')
            self._api_key = secrets.get('validator_api_key')

            if Wallet and wallet_name and wallet_hotkey:
                wallet = Wallet(name=wallet_name, hotkey=wallet_hotkey)
                self._coldkey = wallet.get_coldkey(password=wallet_password)
                self._hotkey = wallet.hotkey
                del wallet_password
                print(f"[ENTITY-GW-INIT] Wallet loaded: {self._hotkey.ss58_address}")
            else:
                print("[ENTITY-GW-INIT] WARNING: Could not load wallet")
        except Exception as e:
            logger.error(f"[ENTITY-GW-INIT] Failed to load wallet secrets: {e}")

        # Send endpoint URL to validator if configured
        self._send_endpoint_url(secrets)

        # Initialize USDC payment daemon if configured
        self._initialize_payment_daemon(secrets)

    # ==================== Payment Daemon ====================

    def _initialize_payment_daemon(self, secrets: dict):
        """Initialize USDC payment service and start daemon thread if configured."""
        try:
            # Check if auto payouts are enabled
            enable_auto_payouts = (
                os.environ.get("ENABLE_AUTO_PAYOUTS", "").lower() == "true"
                or secrets.get("enable_auto_payouts", False)
            )
            if not enable_auto_payouts:
                logger.info("[ENTITY-GW] Auto payouts not enabled (set enable_auto_payouts in secrets)")
                return

            # Load required secrets
            usdc_private_key = os.environ.get("USDC_PRIVATE_KEY") or secrets.get("usdc_private_key")
            if not usdc_private_key:
                logger.warning("[ENTITY-GW] USDC_PRIVATE_KEY not configured, payment daemon disabled")
                return

            usdc_rpc_url = (
                os.environ.get("USDC_RPC_URL")
                or secrets.get("usdc_rpc_url")
                or MinerConfig.BASE_DEFAULT_RPC
            )
            validator_payout_api_key = (
                os.environ.get("VALIDATOR_PAYOUT_API_KEY")
                or secrets.get("validator_payout_api_key")
            )
            if not validator_payout_api_key:
                logger.warning("[ENTITY-GW] VALIDATOR_PAYOUT_API_KEY not configured, payment daemon disabled")
                return

            if not self._validator_url:
                logger.warning("[ENTITY-GW] validator_url not configured, payment daemon disabled")
                return

            from entity_management.payment_ledger import PaymentLedger
            from entity_management.usdc_payment_service import USDCPaymentService

            self._payment_ledger = PaymentLedger(MinerConfig.get_payment_ledger_file_path())
            self._payment_service = USDCPaymentService(
                private_key=usdc_private_key,
                rpc_url=usdc_rpc_url,
                validator_url=self._validator_url,
                validator_api_key=validator_payout_api_key,
                payment_ledger=self._payment_ledger,
                slack_notifier=self.slack_notifier
            )

            # Check for pending payments from previous run
            self._payment_service.check_pending_payments()

            # Read schedule config
            self._payout_schedule_day = secrets.get("payout_schedule_day", "sunday").lower()
            self._payout_schedule_hour = int(secrets.get("payout_schedule_hour", 1))

            # Start daemon thread
            self._payment_stop_event.clear()
            self._payment_thread = threading.Thread(
                target=self._payment_daemon_loop,
                daemon=True,
                name="entity-gw-payment"
            )
            self._payment_thread.start()

            logger.info(
                f"[ENTITY-GW] Payment daemon started: "
                f"wallet={self._payment_service.get_wallet_address()}, "
                f"schedule={self._payout_schedule_day} {self._payout_schedule_hour:02d}:00 UTC"
            )
        except Exception as e:
            logger.error(f"[ENTITY-GW] Failed to initialize payment daemon: {e}")

    def _payment_daemon_loop(self):
        """Main loop for the payment daemon thread."""
        DAY_NAMES = {
            "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
            "friday": 4, "saturday": 5, "sunday": 6
        }
        target_day = DAY_NAMES.get(self._payout_schedule_day, 6)

        while not self._payment_stop_event.is_set():
            try:
                now = datetime.now(timezone.utc)

                # Calculate next run time
                days_ahead = target_day - now.weekday()
                if days_ahead < 0 or (days_ahead == 0 and now.hour >= self._payout_schedule_hour):
                    days_ahead += 7

                next_run = now.replace(
                    hour=self._payout_schedule_hour, minute=0, second=0, microsecond=0
                ) + timedelta(days=days_ahead)

                sleep_seconds = (next_run - now).total_seconds()
                logger.info(
                    f"[USDC_PAYMENT_DAEMON] Next payout run at {next_run.isoformat()} "
                    f"(in {sleep_seconds / 3600:.1f} hours)"
                )

                # Sleep until next run (check stop event every 60s)
                while sleep_seconds > 0 and not self._payment_stop_event.is_set():
                    wait_time = min(sleep_seconds, 60.0)
                    self._payment_stop_event.wait(timeout=wait_time)
                    sleep_seconds -= wait_time

                if self._payment_stop_event.is_set():
                    break

                # Calculate previous week's period (Sunday 00:00 UTC -> Sunday 00:00 UTC)
                period_end = now.replace(
                    hour=0, minute=0, second=0, microsecond=0
                ) - timedelta(days=now.weekday()) + timedelta(days=(target_day - now.weekday()) % 7)
                # Adjust: period_end is the start of today's target day
                # period_start is 7 days before that
                if period_end > now:
                    period_end -= timedelta(days=7)
                period_start = period_end - timedelta(days=7)

                start_ms = int(period_start.timestamp() * 1000)
                end_ms = int(period_end.timestamp() * 1000)

                logger.info(
                    f"[USDC_PAYMENT_DAEMON] Running payout for period "
                    f"{period_start.isoformat()} to {period_end.isoformat()}"
                )

                entity_hotkey = self._hotkey.ss58_address if self._hotkey else None
                if not entity_hotkey:
                    logger.error("[USDC_PAYMENT_DAEMON] No hotkey available, skipping payout run")
                    continue

                result = self._payment_service.process_payouts(
                    entity_hotkey=entity_hotkey,
                    start_time_ms=start_ms,
                    end_time_ms=end_ms
                )

                logger.info(
                    f"[USDC_PAYMENT_DAEMON] Payout run {result.run_id} complete: "
                    f"{result.successful_count} successful, {result.failed_count} failed, "
                    f"${result.total_usd_paid:.2f} paid"
                )

            except Exception as e:
                logger.error(f"[USDC_PAYMENT_DAEMON] Error in payment daemon loop: {e}")
                # Sleep 5 minutes before retrying on error
                self._payment_stop_event.wait(timeout=300)

    def _register_routes(self):
        """Register miner endpoints (inherited) plus entity-specific endpoints."""
        # Register all MinerRestServer routes (submit-order, order-status, health).
        # health_endpoint is overridden in this class, so the parent's registration
        # will use our version via Python MRO.
        super()._register_routes()

        # Register entity-specific endpoints
        self.app.route("/api/create-subaccount", methods=["POST"])(self.create_subaccount_endpoint)
        self.app.route("/api/update-subaccount-leverage-tier", methods=["POST"])(self.update_subaccount_leverage_tier_endpoint)
        self.app.route("/api/promote", methods=["POST"])(self.promote_endpoint)
        self.app.route("/api/pem/submit-order", methods=["POST"])(self.pem_submit_order_endpoint)
        self.app.route("/api/profile", methods=["POST"])(self.update_profile_endpoint)
        print("[ENTITY-GW-INIT] 8 endpoints registered (3 inherited + 5 entity-specific)")

    def pem_submit_order_endpoint(self):
        """
        Relay an order a trader signed to validators, as a permissionless entity miner (docs/pem_envelope.md).

        The envelope is forwarded unchanged in SendSignal.origin_payload / origin_signature, signed by this miner's
        dendrite. It is checked here first so an order the validators would refuse fails fast: the trader's
        signature, that the payload names this miner's hotkey as relay_hotkey and this miner's netuid, and the
        freshness window. The validators repeat every check and also require this hotkey to be registered with
        the permissionless_entity_miner role.

        Request body (JSON):
        {
            "origin_payload": "{\"miner_order_uuid\":\"...\",\"netuid\":8,...}",  // the exact string the trader signed
            "origin_signature": "3608e544..."                                     // hex sr25519 signature by origin_hotkey
        }

        Response: as /api/submit-order, plus origin_hotkey and relay_hotkey. 400 for an envelope this miner
        refuses or the validators reject, 401 without a valid API key, 503 if this miner has no order placer or the
        order could not be confirmed (retryable: the network was unreachable, or sending failed).
        """
        api_key = self._get_api_key_safe()
        if not self.is_valid_api_key(api_key):
            return jsonify({'error': 'Unauthorized access'}), 401
        if self.order_placer is None:
            return jsonify({'success': False, 'error': 'Order relaying is not available on this miner',
                            'error_code': OrderErrorCode.UNAVAILABLE.value}), 503

        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({'success': False, 'error': 'Invalid request: expected a JSON object',
                            'error_code': OrderErrorCode.INVALID_REQUEST.value}), 400
        origin_payload = data.get('origin_payload')
        origin_signature = data.get('origin_signature')
        try:
            envelope = verify_envelope(origin_payload, origin_signature)
        except EnvelopeError as e:
            return jsonify({'success': False, 'error': f'Invalid order envelope: {e}', 'error_code': OrderErrorCode.INVALID_ENVELOPE.value}), 400

        relay_hotkey = self.order_placer.wallet.hotkey.ss58_address
        netuid = self.order_placer.config.netuid
        now_ms = TimeUtil.now_in_millis()
        if envelope.relay_hotkey != relay_hotkey:
            error = f"The envelope names relay_hotkey {envelope.relay_hotkey}, not this miner's {relay_hotkey}"
            error_code = OrderErrorCode.RELAY_MISMATCH.value
        elif envelope.netuid != netuid:
            error = f"The envelope is for netuid {envelope.netuid}, not {netuid}"
            error_code = OrderErrorCode.WRONG_NETUID.value
        elif not (now_ms - ValiConfig.PEM_ENVELOPE_MAX_AGE_MS <= envelope.timestamp_ms
                  <= now_ms + ValiConfig.PEM_ENVELOPE_MAX_FUTURE_MS):
            error = (f"The envelope's timestamp_ms {envelope.timestamp_ms} is outside the "
                     f"{ValiConfig.PEM_ENVELOPE_MAX_AGE_MS // 1000}s window. The trader must sign the order again")
            error_code = OrderErrorCode.ENVELOPE_EXPIRED.value
        else:
            error, error_code = None, None
        if error:
            return jsonify({'success': False, 'error': error, 'error_code': error_code}), 400

        try:
            signal = Signal.model_validate(envelope.signal)
        except Exception as e:
            return jsonify({'success': False, 'error': f'Invalid signal data: {e}', 'error_code': OrderErrorCode.INVALID_SIGNAL.value}), 400

        try:
            result = self.order_placer.process_a_signal_for_rest(
                order_uuid=envelope.miner_order_uuid,
                signal=signal,
                origin_payload=origin_payload,
                origin_signature=origin_signature,
            )
        except Exception as e:
            logger.error(f"[PEM] Error relaying order {envelope.miner_order_uuid} for {envelope.origin_hotkey}: {e}")
            return jsonify({
                'success': False,
                'order_uuid': envelope.miner_order_uuid,
                'error': f'Internal error processing order: {str(e)}'
            }), 500

        logger.info(f"[PEM] Relayed order {envelope.miner_order_uuid} for {envelope.origin_hotkey}: "
                    f"success={result.get('success')}")
        result = {**result, 'origin_hotkey': envelope.origin_hotkey, 'relay_hotkey': relay_hotkey}
        # 503 when the order could not be confirmed (the network was unreachable, or the miner failed while sending):
        # it may or may not be live. 400 is a rejection
        return jsonify(result), 200 if result.get('success') else (503 if result.get('retryable') else 400)

    # ==================== Endpoint URL Registration ====================

    def _send_endpoint_url(self, miner_secrets: dict):
        """
        Send the entity miner's public endpoint URL to the validator at startup.

        Reads from ENTITY_MINER_ENDPOINT_URL env var, falling back to
        entity_endpoint_url in miner_secrets.json.

        Args:
            miner_secrets: The loaded miner secrets dict
        """
        endpoint_url = os.environ.get("ENTITY_MINER_ENDPOINT_URL") or miner_secrets.get("entity_endpoint_url")

        if not endpoint_url:
            logger.info("[ENTITY-GW] No endpoint URL configured (set ENTITY_MINER_ENDPOINT_URL or entity_endpoint_url in secrets)")
            return

        if not self._coldkey or not self._hotkey or not self._validator_url:
            logger.warning("[ENTITY-GW] Cannot send endpoint URL: wallet or validator_url not configured")
            return

        try:
            import requests as http_requests

            entity_hotkey = self._hotkey.ss58_address
            entity_coldkey = self._coldkey.ss58_address

            # Sign the message (sorted keys)
            nonce = secrets.token_urlsafe()
            timestamp = int(datetime.now(timezone.utc).timestamp() * 1000)
            message_dict = {
                "action": "set_endpoint",
                "endpoint_url": endpoint_url,
                "entity_coldkey": entity_coldkey,
                "entity_hotkey": entity_hotkey,
                "nonce": nonce,
                "timestamp": timestamp,
            }
            message = json.dumps(message_dict, sort_keys=True).encode('utf-8')
            signature = self._coldkey.sign(message).hex()

            payload = {
                "entity_hotkey": entity_hotkey,
                "entity_coldkey": entity_coldkey,
                "endpoint_url": endpoint_url,
                "nonce": nonce,
                "timestamp": timestamp,
                "signature": signature
            }

            resp = http_requests.post(
                f"{self._validator_url}/entity/set-endpoint",
                json=payload,
                headers={"Content-Type": "application/json"},
                timeout=30
            )

            if resp.status_code == 200:
                logger.info(f"[ENTITY-GW] Endpoint URL registered: {endpoint_url}")
            else:
                try:
                    error_data = resp.json()
                    error_msg = error_data.get('error', resp.text)
                except json.JSONDecodeError:
                    error_msg = resp.text
                logger.warning(f"[ENTITY-GW] Failed to register endpoint URL ({resp.status_code}): {error_msg}")

        except Exception as e:
            logger.error(f"[ENTITY-GW] Error sending endpoint URL: {e}")

    def _notify_slack_async(self, message: str, level: str = "info", **kwargs):
        """Send a Slack notification without blocking the request thread.

        The Slack webhook POST can take up to ~10s; on the create-subaccount
        path that time was previously spent while holding one of Waitress's 32
        worker threads. Fire-and-forget on a daemon thread — send_message is
        internally locked, and delivery failures are logged by the notifier.
        """
        if not self.slack_notifier:
            return

        def _send():
            try:
                self.slack_notifier.send_message(message, level=level, **kwargs)
            except Exception as e:
                # Daemon threads die silently; surface delivery failures here.
                logger.warning(f"[ENTITY-GW] Async Slack notification failed: {e}")

        threading.Thread(target=_send, daemon=True, name="slack-notify").start()

    def create_subaccount_endpoint(self):
        """
        POST /api/create-subaccount - Create a subaccount via validator.

        Request body (JSON):
        {
            "asset_class": "crypto" | "forex" | "equities",  // Required
            "account_size": float,                           // Required, must be > 0
            "leverage_tier": 1 | 2 | 3,                      // Optional, default 1 (standard leverage tier)
            "intraday_drawdown_threshold": 0.03 | 0.05,     // Optional, SUBACCOUNT_INTRADAY_DRAWDOWN_VALUES; omitted keeps bucket defaults; only 0.03 for Instant Funded
            "bucket": str,                                   // Optional, SUBACCOUNT_CREATION_BUCKETS; default SUBACCOUNT_CHALLENGE
            "pro_account_size": float,                       // Required for pro buckets only
            "eod_hwm_threshold": 0.05 | 0.08                 // Optional, SUBACCOUNT_EOD_DRAWDOWN_VALUES; Instant Funded (SUBACCOUNT_FUNDED, PRO_CHALLENGE_FROM_STANDARD) only
        }

        collateral_exempt (or admin) is not accepted: every subaccount pays its collateral.
        """
        import requests as http_requests
        start_time = time.time()

        # 1. Validate API key
        api_key = self._get_api_key_safe()
        if not self.is_valid_api_key(api_key):
            return jsonify({'error': 'Unauthorized access'}), 401

        # 2. Parse and validate request body
        try:
            request_data = request.get_json()
            if not request_data:
                return jsonify({'status': 'error', 'message': 'Invalid request: missing JSON body'}), 400

            if "account_size" not in request_data:
                return jsonify({'status': 'error', 'message': 'Missing required field: account_size'}), 400

            if 'hl_address' in request_data:
                return jsonify({
                    'status': 'error',
                    'message': 'Hyperliquid-linked subaccount creation is no longer supported'
                }), 400

            # Intraday drawdown threshold, one of SUBACCOUNT_INTRADAY_DRAWDOWN_VALUES
            intraday_drawdown_threshold = request_data.get("intraday_drawdown_threshold")
            if (intraday_drawdown_threshold is not None
                    and intraday_drawdown_threshold not in ValiConfig.SUBACCOUNT_INTRADAY_DRAWDOWN_VALUES):
                return jsonify({
                    'status': 'error',
                    'message': f'intraday_drawdown_threshold must be one of {ValiConfig.SUBACCOUNT_INTRADAY_DRAWDOWN_VALUES}'
                }), 400

            if "asset_class" not in request_data:
                return jsonify({'status': 'error', 'message': 'Missing required field: asset_class'}), 400
            asset_class = request_data["asset_class"]
            drawdown_criteria = request_data.get("drawdown_criteria", "trailing")
            if drawdown_criteria not in ("trailing", "static"):
                return jsonify({'status': 'error', 'message': 'drawdown_criteria must be "trailing" or "static"'}), 400
            # Standard leverage tier 1 to 3; the validator applies the default when omitted
            leverage_tier = request_data.get("leverage_tier")
            if leverage_tier is not None and not ValiConfig.is_valid_standard_leverage_tier(leverage_tier):
                return jsonify({
                    'status': 'error',
                    'message': f'leverage_tier must be one of {list(ValiConfig.STANDARD_LEVERAGE_TIERS)}'
                }), 400

            # Every subaccount pays its collateral; the exemption is not taken from a request
            if (request_data.get("collateral_exempt", False) is not False
                    or request_data.get("admin", False) is not False):
                return jsonify({'status': 'error', 'message': 'collateral_exempt is not accepted'}), 400

            # Optional idempotency key forwarded to the validator. Validated
            # here so a malformed value fails fast; forwarded in the payload
            # only (never signed), matching how drawdown_criteria is handled.
            client_ref = request_data.get("client_ref")
            if client_ref is not None and (
                not isinstance(client_ref, str) or not re.match(r'^[A-Za-z0-9_.:-]{1,64}\Z', client_ref)
            ):
                return jsonify({'status': 'error', 'message': 'client_ref must be 1-64 chars of [A-Za-z0-9_.:-]'}), 400

            try:
                account_size = float(request_data["account_size"])
            except (ValueError, TypeError):
                return jsonify({'status': 'error', 'message': 'account_size must be a number'}), 400

            if asset_class not in ["crypto", "forex", "equities", "commodities", "all_markets"]:
                return jsonify({
                    'status': 'error',
                    'message': f"Invalid asset_class: {asset_class}. Must be one of crypto, forex, equities, commodities, all_markets"
                }), 400

            if not math.isfinite(account_size) or account_size <= 0:
                return jsonify({'status': 'error', 'message': 'account_size must be positive'}), 400

            bucket = request_data.get("bucket")
            pro_account_size = request_data.get("pro_account_size")
            eod_hwm_threshold = request_data.get("eod_hwm_threshold")
            creation_error = subaccount_creation_error(bucket, account_size, pro_account_size,
                                                       eod_hwm_threshold, intraday_drawdown_threshold,
                                                       drawdown_criteria)
            if creation_error:
                return jsonify({'status': 'error', 'message': creation_error}), 400

        except Exception as e:
            logger.error(f"Error parsing request body: {e}")
            return jsonify({'status': 'error', 'message': f'Invalid request: {str(e)}'}), 400

        # 3. Check wallet is configured
        if not self._coldkey or not self._hotkey or not self._validator_url:
            return jsonify({'status': 'error', 'message': 'Wallet not configured'}), 500

        # 4. Sign message
        try:
            nonce = secrets.token_urlsafe()
            timestamp = int(datetime.now(timezone.utc).timestamp() * 1000)
            message_dict = {
                "action": "create_subaccount",
                "account_size": account_size,
                "asset_class": asset_class,
                "entity_coldkey": self._coldkey.ss58_address,
                "entity_hotkey": self._hotkey.ss58_address,
                "nonce": nonce,
                "timestamp": timestamp,
            }
            # Signed when sent
            for name, value in (("intraday_drawdown_threshold", intraday_drawdown_threshold), ("bucket", bucket),
                                ("pro_account_size", pro_account_size), ("eod_hwm_threshold", eod_hwm_threshold),
                                ("drawdown_criteria", drawdown_criteria), ("leverage_tier", leverage_tier),
                                ("client_ref", client_ref)):
                if value is not None:
                    message_dict[name] = value
            message = json.dumps(message_dict, sort_keys=True).encode('utf-8')
            signature = self._coldkey.sign(message).hex()
        except Exception as e:
            logger.error(f"Error signing message: {e}")
            return jsonify({'status': 'error', 'message': f'Wallet error: {str(e)}'}), 500

        # 5. Send request to validator
        try:
            payload = {
                "entity_hotkey": self._hotkey.ss58_address,
                "entity_coldkey": self._coldkey.ss58_address,
                "account_size": account_size,
                "asset_class": asset_class,
                "drawdown_criteria": drawdown_criteria,
                "nonce": nonce,
                "timestamp": timestamp,
                "signature": signature,
                "version": VANTA_CLI_VERSION
            }
            if leverage_tier is not None:
                payload["leverage_tier"] = leverage_tier
            # Sent exactly as signed in message_dict above
            for name, value in (("intraday_drawdown_threshold", intraday_drawdown_threshold), ("bucket", bucket),
                                ("pro_account_size", pro_account_size), ("eod_hwm_threshold", eod_hwm_threshold)):
                if value is not None:
                    payload[name] = value
            if client_ref is not None:
                payload["client_ref"] = client_ref

            resp = http_requests.post(
                f"{self._validator_url}/entity/create-subaccount",
                json=payload,
                headers={"Content-Type": "application/json"},
                timeout=60
            )
            elapsed_s = time.time() - start_time

            try:
                response_data = resp.json()
            except json.JSONDecodeError:
                return jsonify({'status': 'error', 'message': 'Invalid JSON response from validator'}), 500

            if resp.status_code == 200:
                subaccount = response_data.get('subaccount', {})

                if self.slack_notifier:
                    timestamp = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')
                    msg = (
                        f"Subaccount created successfully!\n"
                        f"ID: {subaccount.get('subaccount_id')}\n"
                        f"UUID: {subaccount.get('subaccount_uuid')}\n"
                        f"Synthetic Hotkey: {subaccount.get('synthetic_hotkey')}\n"
                        f"Asset Class: {subaccount.get('asset_class')}\n"
                        f"Account Size: ${subaccount.get('account_size'):,.2f}\n"
                        f"Message: {response_data.get('message', '')}\n"
                        f"Created: {timestamp}\n"
                        f"Time: {elapsed_s:.2f}s"
                    )
                    self._notify_slack_async(msg, level="success", bypass_cooldown=True)

                return jsonify(response_data), 200
            else:
                error_message = response_data.get('error', response_data.get('message', 'Unknown error from validator'))
                if self.slack_notifier:
                    self._notify_slack_async(
                        f"Subaccount creation failed\n"
                        f"Asset Class: {asset_class}\n"
                        f"Account Size: ${account_size:,.2f}\n"
                        f"Error: {error_message}",
                        level="error"
                    )
                return jsonify({'status': 'error', 'message': error_message}), resp.status_code

        except http_requests.exceptions.Timeout:
            if self.slack_notifier:
                self._notify_slack_async(
                    f"Subaccount creation failed\n"
                    f"Asset Class: {asset_class}\n"
                    f"Account Size: ${account_size:,.2f}\n"
                    f"Error: Request to validator timed out",
                    level="error"
                )
            return jsonify({'status': 'error', 'message': 'Request to validator timed out'}), 504

        except http_requests.exceptions.ConnectionError:
            if self.slack_notifier:
                self._notify_slack_async(
                    f"Subaccount creation failed\n"
                    f"Asset Class: {asset_class}\n"
                    f"Account Size: ${account_size:,.2f}\n"
                    f"Error: Could not connect to validator",
                    level="error"
                )
            return jsonify({'status': 'error', 'message': 'Could not connect to validator'}), 503

        except Exception as e:
            logger.error(f"Error communicating with validator: {e}")
            if self.slack_notifier:
                self._notify_slack_async(
                    f"Subaccount creation failed\n"
                    f"Asset Class: {asset_class}\n"
                    f"Account Size: ${account_size:,.2f}\n"
                    f"Error: {str(e)}",
                    level="error"
                )
            return jsonify({'status': 'error', 'message': f'Validator communication error: {str(e)}'}), 500

    def update_subaccount_leverage_tier_endpoint(self):
        """
        POST /api/update-subaccount-leverage-tier - Change a standard subaccount's leverage tier via validator.

        Request body (JSON):
        {
            "synthetic_hotkey": "<entity_hotkey>_<id>",  // Required
            "leverage_tier": 1 | 2 | 3                   // Required
        }
        A change that lowers any of the subaccount's current limits requires it to have no open
        positions.
        """
        import requests as http_requests

        api_key = self._get_api_key_safe()
        if not self.is_valid_api_key(api_key):
            return jsonify({'error': 'Unauthorized access'}), 401

        request_data = request.get_json(silent=True)
        if not request_data:
            return jsonify({'status': 'error', 'message': 'Invalid request: missing JSON body'}), 400

        synthetic_hotkey = request_data.get("synthetic_hotkey")
        leverage_tier = request_data.get("leverage_tier")
        if not isinstance(synthetic_hotkey, str) or not synthetic_hotkey:
            return jsonify({'status': 'error', 'message': 'synthetic_hotkey must be a non-empty string'}), 400
        if not ValiConfig.is_valid_standard_leverage_tier(leverage_tier):
            return jsonify({
                'status': 'error',
                'message': f'leverage_tier must be one of {list(ValiConfig.STANDARD_LEVERAGE_TIERS)}'
            }), 400

        if not self._coldkey or not self._hotkey or not self._validator_url:
            return jsonify({'status': 'error', 'message': 'Wallet not configured'}), 500

        try:
            # The validator rebuilds this exact dict to verify; nonce + timestamp make it single use
            signed_fields = {
                "entity_coldkey": self._coldkey.ss58_address,
                "entity_hotkey": self._hotkey.ss58_address,
                "synthetic_hotkey": synthetic_hotkey,
                "leverage_tier": leverage_tier,
                "nonce": uuid.uuid4().hex,
                "timestamp": int(time.time() * 1000),
            }
            message = json.dumps(signed_fields, sort_keys=True).encode('utf-8')
            signature = self._coldkey.sign(message).hex()
        except Exception as e:
            logger.error(f"Error signing message: {e}")
            return jsonify({'status': 'error', 'message': f'Wallet error: {str(e)}'}), 500

        payload = {**signed_fields, "signature": signature, "version": "2.2.1"}
        try:
            resp = http_requests.post(
                f"{self._validator_url}/entity/subaccount/leverage-tier",
                json=payload,
                headers={"Content-Type": "application/json"},
                timeout=60,
            )
        except Exception as e:
            logger.error(f"Error reaching validator for leverage tier update: {e}")
            return jsonify({'status': 'error', 'message': f'Validator unreachable: {str(e)}'}), 502

        try:
            response_data = resp.json()
        except json.JSONDecodeError:
            return jsonify({'status': 'error', 'message': 'Invalid JSON response from validator'}), 500

        if resp.status_code == 200:
            logger.info(f"[ENTITY-GW] leverage_tier set to {leverage_tier} for {synthetic_hotkey}")
            return jsonify(response_data), 200
        error_message = response_data.get('error', response_data.get('message', 'Unknown error from validator'))
        return jsonify({'status': 'error', 'message': error_message}), resp.status_code

    def update_profile_endpoint(self):
        """
        POST /api/profile - Set or clear the display name of this entity's hotkey or one of its subaccounts.

        Request body (JSON):
        {
            "display_name": str | null,  // Required; 1 to 32 printable characters, or null to clear it
            "subaccount_id": int         // Optional; omitted names the entity hotkey itself
        }

        The gateway signs the request with the entity coldkey and forwards it to the validator's POST /profile,
        processed by the mothership, which checks that the coldkey owns the entity hotkey and, for a subaccount, that
        the subaccount exists, and refuses a name another account holds.
        """
        import requests as http_requests

        api_key = self._get_api_key_safe()
        if not self.is_valid_api_key(api_key):
            return jsonify({'error': 'Unauthorized access'}), 401

        request_data = request.get_json(silent=True)
        if not isinstance(request_data, dict) or 'display_name' not in request_data:
            return jsonify({'status': 'error', 'message': 'Missing required field: display_name'}), 400
        display_name = request_data['display_name']
        if display_name is not None and not isinstance(display_name, str):
            return jsonify({'status': 'error', 'message': 'display_name must be a string or null'}), 400
        subaccount_id = request_data.get('subaccount_id')
        if subaccount_id is not None and (not isinstance(subaccount_id, int) or isinstance(subaccount_id, bool)
                                          or subaccount_id < 0):
            return jsonify({'status': 'error', 'message': 'subaccount_id must be a non-negative integer'}), 400

        if not self._coldkey or not self._hotkey or not self._validator_url:
            return jsonify({'status': 'error', 'message': 'Wallet not configured'}), 500
        order_placer = getattr(self, 'order_placer', None)
        if order_placer is None:
            return jsonify({'status': 'error', 'message': 'Network not configured'}), 500
        # The validator's network: it refuses a request signed for the other one
        network = "finney" if order_placer.config.netuid == 8 else "test"

        entity_hotkey = self._hotkey.ss58_address
        target = entity_hotkey if subaccount_id is None else f"{entity_hotkey}_{subaccount_id}"
        try:
            # The validator rebuilds these fields plus the unsent action to verify; nonce + timestamp make it single use
            signed_fields = {
                "display_name": display_name,
                "miner_coldkey": self._coldkey.ss58_address,
                "miner_hotkey": target,
                "network": network,
                "nonce": secrets.token_urlsafe(),
                "timestamp": int(datetime.now(timezone.utc).timestamp() * 1000),
            }
            message = json.dumps({**signed_fields, "action": "set_display_name"}, sort_keys=True).encode('utf-8')
            signature = self._coldkey.sign(message).hex()
        except Exception as e:
            logger.error(f"Error signing message: {e}")
            return jsonify({'status': 'error', 'message': f'Wallet error: {str(e)}'}), 500

        payload = {**signed_fields, "signature": signature, "version": VANTA_CLI_VERSION}
        try:
            resp = http_requests.post(
                f"{self._validator_url}/profile",
                json=payload,
                headers={"Content-Type": "application/json"},
                timeout=60,
            )
        except Exception as e:
            logger.error(f"Error reaching validator for profile update: {e}")
            return jsonify({'status': 'error', 'message': f'Validator unreachable: {str(e)}'}), 502

        try:
            response_data = resp.json()
        except json.JSONDecodeError:
            return jsonify({'status': 'error', 'message': 'Invalid JSON response from validator'}), 500

        if resp.status_code == 200 and response_data.get('successfully_processed'):
            logger.info(f"[ENTITY-GW] display name of {target} set to {response_data.get('display_name')!r}")
            return jsonify(response_data), 200
        error_message = (response_data.get('error_message') or response_data.get('error')
                         or response_data.get('message') or 'Unknown error from validator')
        return jsonify({'status': 'error', 'message': error_message}), resp.status_code if resp.status_code != 200 else 400

    def promote_endpoint(self):
        """
        POST /api/promote - Promote one of this entity's subaccounts a step up the pro track.

        Request body (JSON):
        {
            "synthetic_hotkey": "<entity_hotkey>_<id>",  // Required
            "pro_account_size": 500000                   // Required entering the pro track, else optional
        }

        The gateway signs the request with the entity coldkey and forwards it to the validator's
        POST /entity/subaccount/promote, which verifies the signature, that the coldkey owns the
        entity hotkey on chain, and that the subaccount belongs to that hotkey. The validator picks
        the target bucket from the subaccount's current one and allows only these hops:
          SUBACCOUNT_CHALLENGE     -> PRO_CHALLENGE_DIRECT
          SUBACCOUNT_FUNDED        -> PRO_CHALLENGE_TRANSITION
          PRO_CHALLENGE_TRANSITION -> PRO_CHALLENGE_FROM_STANDARD
        Instant Funded subaccounts (created into SUBACCOUNT_FUNDED or PRO_CHALLENGE_FROM_STANDARD)
        are refused the SUBACCOUNT_FUNDED -> PRO_CHALLENGE_TRANSITION hop, and a Hyperliquid-linked one
        both hops onto the pro track (one already on it moves on). A subaccount the network
        promoted automatically may take the PRO_CHALLENGE_TRANSITION -> PRO_CHALLENGE_FROM_STANDARD
        hop early, on the pro size the network granted and free of the promotion fee: a request that
        sends a pro_account_size for it is refused.

        pro_account_size is the pro size the entity is buying: any amount up to $1,000,000 that is at
        least twice the subaccount's own standard account size. Send one the first time a subaccount
        enters the pro track; afterwards sending one replaces the recorded size and omitting it keeps it.
        The entity pays the promotion fee out of its collateral once the pro account goes live:
        pro size / PRO_REG_CPT minus standard size / STD_REG_CPT, both at the subaccount's daily loss
        limit, so a pro size of exactly twice the standard size is charged nothing.

        Only the two hops onto a pro account switch accounts: promoting into PRO_CHALLENGE_DIRECT or
        PRO_CHALLENGE_FROM_STANDARD closes every open position, cancels every pending limit order and
        restarts the ledgers, so neither can be undone. Promoting into PRO_CHALLENGE_TRANSITION keeps
        trading the standard account and wipes nothing: positions, limit orders and ledgers all carry
        on, and only the resting orders that could open or increase a position are cancelled.
        """
        import requests as http_requests

        api_key = self._get_api_key_safe()
        if not self.is_valid_api_key(api_key):
            return jsonify({'error': 'Unauthorized access'}), 401

        request_data = request.get_json(silent=True)
        if not request_data:
            return jsonify({'status': 'error', 'message': 'Invalid request: missing JSON body'}), 400

        synthetic_hotkey = request_data.get("synthetic_hotkey")
        if not isinstance(synthetic_hotkey, str) or not synthetic_hotkey:
            return jsonify({'status': 'error', 'message': 'synthetic_hotkey must be a non-empty string'}), 400

        # Checked here as well as on the validator so a bad size never costs a signature or a nonce.
        # The gateway cannot see the subaccount, so only the shape and the cap are checked here; the
        # validator's entity_manager enforces the floor at the standard account size.
        pro_account_size = request_data.get("pro_account_size")
        if pro_account_size is not None:
            size_error = pro_account_size_error(pro_account_size)
            if size_error:
                return jsonify({'status': 'error', 'message': size_error}), 400

        if not self._coldkey or not self._hotkey or not self._validator_url:
            return jsonify({'status': 'error', 'message': 'Wallet not configured'}), 500

        try:
            # The validator rebuilds this exact dict to verify; nonce + timestamp make it single use.
            # pro_account_size is part of the signed message when sent.
            signed_fields = {
                "entity_coldkey": self._coldkey.ss58_address,
                "entity_hotkey": self._hotkey.ss58_address,
                "synthetic_hotkey": synthetic_hotkey,
                "nonce": uuid.uuid4().hex,
                "timestamp": int(time.time() * 1000),
            }
            if pro_account_size is not None:
                signed_fields["pro_account_size"] = pro_account_size
            message = json.dumps(signed_fields, sort_keys=True).encode('utf-8')
            signature = self._coldkey.sign(message).hex()
        except Exception as e:
            logger.error(f"Error signing message: {e}")
            return jsonify({'status': 'error', 'message': f'Wallet error: {str(e)}'}), 500

        payload = {**signed_fields, "signature": signature, "version": "2.2.1"}
        try:
            resp = http_requests.post(
                f"{self._validator_url}/entity/subaccount/promote",
                json=payload,
                headers={"Content-Type": "application/json",
                         "Authorization": f"Bearer {self._api_key}"},
                timeout=60,
            )
        except Exception as e:
            logger.error(f"Error reaching validator for promotion: {e}")
            return jsonify({'status': 'error', 'message': f'Validator unreachable: {str(e)}'}), 502

        try:
            response_data = resp.json()
        except json.JSONDecodeError:
            return jsonify({'status': 'error', 'message': 'Invalid JSON response from validator'}), 500

        if resp.status_code == 200:
            logger.info(f"[ENTITY-GW] promoted {synthetic_hotkey} to {response_data.get('bucket')}: "
                        f"pro_account_size={response_data.get('pro_account_size')}")
            return jsonify(response_data), 200
        error_message = response_data.get('error', response_data.get('message', 'Unknown error from validator'))
        return jsonify({'status': 'error', 'message': error_message}), resp.status_code
    def health_endpoint(self):
        """GET /api/health - Health check."""
        health = {
            'status': 'healthy',
            'service': 'EntityMinerRestServer',
            'payment_daemon_active': self._payment_thread is not None and self._payment_thread.is_alive(),
            'timestamp': time.time()
        }
        return jsonify(health), 200

    def shutdown(self):
        """Gracefully shutdown the gateway."""
        self._payment_stop_event.set()
        if self._payment_thread and self._payment_thread.is_alive():
            self._payment_thread.join(timeout=5.0)
        self.stop_flask_server()
        logger.info("[ENTITY-GW] Shutdown complete")
