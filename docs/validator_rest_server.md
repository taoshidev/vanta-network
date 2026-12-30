# Vanta API and Websocket Data

## Overview

This repository provides a comprehensive API server and client for the [Vanta Network - Bittensor subnet 8](https://github.com/taoshidev/vanta-network/blob/main/docs/validator.md). It features both REST and WebSocket endpoints that enable real-time access to trading data, positions, statistics, and other critical information.

The REST API server is designed for validators to efficiently provide Vanta data to consumers, with support for different data freshness tiers, real-time updates, and secure authentication.

The Websocket server allows for real-time streaming of trading data, enabling clients to receive updates as they happen.

The Websocket client is built to interact with the Websocket server, allowing for real-time data streaming and processing. 

## Features

- **Dual API Support**:
  - REST API for standard HTTP requests
  - WebSocket API for real-time data streaming
- **Secure Authentication**:
  - Dynamic API key management with automatic refresh
  - Token-based authentication for all endpoints
- **Data Tiering**:
  - Support for different data freshness tiers (0%, 30%, 50%, 100%)
  - Customizable pricing models for data access
- **Performance Optimizations**:
  - GZIP compression for large payloads
  - Batch message processing for WebSocket communications
  - Efficient sequence tracking for message reliability
- **Fault Tolerance**:
  - Automatic reconnection with exponential backoff
  - Process isolation for stability

## Architecture

The system consists of three main components:

1. **API Manager**: Coordinates the REST and WebSocket services, handles process management, and maintains shared state.
2. **REST Server**: Provides HTTP endpoints for querying historical data and statistics.
3. **WebSocket Server**: Enables real-time data streaming with sequence tracking.

## Configuration

### API Keys Management

API keys are stored in a JSON file with the following format:

```json
    {
      "user_id": {
        "key": "the_api_key_string",
        "tier": <0,30,50,100>
      },
      ...
    }

    Where tier values represent access levels:
    - 0: Basic access (24-hour lagged data, no real-time access)
    - 30: Standard access (30% real-time data)
    - 50: Enhanced access (50% real-time data)
    - 100: Premium access (100% data freshness + WebSocket support)
```

By default, the system looks for this file at the relative path `vanta_api/api_keys.json`. The API keys are automatically refreshed from disk, allowing you to add or remove keys without restarting the server.

The validator REST and WebSocket servers accept only this format: every entry needs a non-empty string `key` and an integer `tier`. The legacy form (a bare key string, `"user_id": "the_api_key_string"`) is not accepted. If the file contains any entry in another form, it is not loaded and the keys already loaded stay in force (an `ERROR` line is logged); fix the file and it is picked up on the next refresh. An empty file (`{}`) removes all keys.


The [Request Network](https://request.taoshi.io/) is a Taoshi product which serves subnet data while handling security, rate limiting, data customization, and provides a polished customer-facing and validator setup UI. Running this repo's APIManager is a prerequisite to serving data on the Request Network

For end users who want to access Vanta data, you will need a Request Network API key. If you have any issues or questions, please reach out to the Taoshi team on Discord.

### Reading One Hotkey's Data

The endpoints that return one hotkey's data take one of two credentials, both sent as request headers. Either is enough.

**1. An API key** in `Authorization: Bearer <key>` (or the raw key). Its reach depends on the key:

- **An entity's key** (the one [`POST /request-api-key`](#request-entity-api-key) issues, stored under the entity hotkey) reads only its own entity hotkey and its subaccounts (`{entity_hotkey}_{N}`), always with live data, on these endpoints. Reading any other hotkey answers `403`. The bulk endpoints (`/miner-positions`, `/debt-ledger`, `/statistics`, ...) are unchanged for now.
- **Any other key** reads every hotkey at its tier, as before: the endpoint's tier to be let in, tier 100 for live data where an endpoint has a delayed view.

A **permissionless entity miner**, by its key or its hotkey's signature, also reads its traders, live: a hotkey (not a subaccount) that named it as its referral at opening, or that has an order it relayed among its positions, open, closed or archived. A closed or blacklisted PEM keeps this access. The check runs only when nothing else lets the caller in, and an error in it answers `403`.

**2. A hotkey signature**, for miners and entities that have no API key:

| Header | Value |
|---|---|
| `Vanta-Hotkey` | ss58 address of the signer |
| `Vanta-Timestamp` | Unix time in milliseconds |
| `Vanta-Signature` | hex (optionally `0x`-prefixed) sr25519 signature by that hotkey over `{METHOD}\|{path}\|{timestamp}` |

- `path` is the request path without the query string, e.g. `GET|/miner/5GhDr3xy...abc|1733300000000`. Query parameters are not signed.
- The timestamp must be within 60 seconds of the validator's clock (`ValiConfig.HOTKEY_READ_SIGNATURE_WINDOW_MS`); a signature with a timestamp outside that window is refused.
- The signer must be the hotkey being read, the entity hotkey that owns the subaccount being read, or a permissionless entity miner the hotkey is a trader of (above). A signed read always gets live data.
- Only the hotkey signs; the coldkey is not needed.

The [`vanta miner`](vanta_cli.md#miner-data) commands sign for you. To sign yourself:

```python
import time, requests
from bittensor_wallet import Wallet

hotkey = Wallet(name="miner", hotkey="default").hotkey
path = f"/miner/{hotkey.ss58_address}"
timestamp = int(time.time() * 1000)
headers = {
    "Vanta-Hotkey": hotkey.ss58_address,
    "Vanta-Timestamp": str(timestamp),
    "Vanta-Signature": hotkey.sign(f"GET|{path}|{timestamp}".encode()).hex(),
}
print(requests.get(f"https://validator.mainnet.vantatrading.io{path}", headers=headers).json())
```

**Endpoints:** `/miner-positions/<hotkey>`, `/miner/<hotkey>`, `/orders/<hotkey>`, `/limit-orders/<hotkey>`, `/perf-ledger/<hotkey>`, `/debt-ledger/<hotkey>`, `/emissions-ledger/<hotkey>`, `/penalty-ledger/<hotkey>`, `/account-snapshots/<hotkey>`, `/statistics/<hotkey>/`, `/challenge-period/<hotkey>`, `/entity/<entity_hotkey>`, `/entity/<entity_hotkey>/traders`, `/entity/<entity_hotkey>/splits`, `/entity/subaccount/<synthetic_hotkey>`, `/v2/entity/subaccount/<synthetic_hotkey>` and `/subaccounts/<synthetic_hotkey>/limits`.

**Errors:** `401` when no credential is valid (no key or an unknown one, a missing signature header, a malformed value, a timestamp outside the window, a bad signature); `403` when a valid credential does not cover the hotkey (an entity key or a signer reading another hotkey, a key below the endpoint's tier); `503` when an entity key can't be checked because entity management is unavailable.

### Signed Coldkey Requests

`POST /entity/register`, `POST /request-api-key`, `POST /entity/create-subaccount`, `POST /entity/set-endpoint`, `POST /asset-selection`, `POST /account/open` and `POST /profile` are signed by the coldkey instead of an API key. The body carries the request's fields plus `nonce` (string, new for every request), `timestamp` (integer, ms) and `signature` (hex sr25519 signature by the coldkey, without a `0x` prefix). The signed message is `json.dumps(payload, sort_keys=True)` of the endpoint's listed fields plus an `action` string; the `action` is signed but not sent in the body.

| Endpoint | `action` | Signed fields besides `action` |
|---|---|---|
| `POST /entity/register` | `entity_register` | `entity_coldkey`, `entity_hotkey`, `network`, `nonce`, `role`, `timestamp`, plus `pem_take` when sent |
| `POST /request-api-key` | `request_api_key` | `entity_coldkey`, `entity_hotkey`, `network`, `nonce`, `timestamp` |
| `POST /entity/create-subaccount` | `create_subaccount` | `account_size`, `asset_class`, `entity_coldkey`, `entity_hotkey`, `nonce`, `timestamp`, plus the optional fields listed under [Create Subaccount](#create-subaccount) that are sent |
| `POST /entity/set-endpoint` | `set_endpoint` | `endpoint_url`, `entity_coldkey`, `entity_hotkey`, `nonce`, `timestamp` |
| `POST /asset-selection` | `asset_selection` | `asset_selection`, `miner_coldkey`, `miner_hotkey`, `nonce`, `timestamp` |
| `POST /account/open` | `account_open` | `leverage_tier`, `miner_coldkey`, `miner_hotkey`, `nonce`, `timestamp`, plus `drawdown_tier`, `account_size`, `confirmed_collateral_pct`, `burn_collateral`, `burn_extrinsics`, `burn_tx_hashes`, `netuid` and `referral_hotkey` when sent; `burn_blocks` is not signed (see [Open Account](#open-account); a request without them may still be signed without the `action`, as vanta-cli before 3.4.0 signs it) |
| `POST /profile` | `set_display_name` | `display_name`, `miner_coldkey`, `miner_hotkey`, `network`, `nonce`, `timestamp` (see [Set Display Name](#set-display-name)) |

`POST /entity/register`, and `POST /account/open` unless it names burns, also carry `hotkey_signature`: the signature, hex, of the same message by the hotkey the request names, given in its standard SS58 form (prefix 42). So does [`POST /collateral/withdraw`](#withdraw-collateral). A request that takes collateral held under a hotkey needs the signature of that hotkey's key.

```python
import json, secrets, time
import bittensor as bt

wallet = bt.wallet(name="my_wallet", hotkey="my_hotkey")
coldkey, hotkey = wallet.coldkey, wallet.hotkey
body = {
    "entity_coldkey": coldkey.ss58_address,
    "entity_hotkey": hotkey.ss58_address,
    "role": "entity_miner",
    "network": "finney",
    "nonce": secrets.token_urlsafe(),
    "timestamp": int(time.time() * 1000),
}
message = json.dumps({"action": "entity_register", **body}, sort_keys=True).encode("utf-8")
body["signature"] = coldkey.sign(message).hex()
body["hotkey_signature"] = hotkey.sign(message).hex()
```

- Each nonce is accepted once per coldkey, hotkey and action within the 5-minute window of the validator's `NonceManager`; the timestamp must fall inside that window.
- `401`: a bad signature (the coldkey's or the hotkey's), a reused nonce, a timestamp outside the window, or a request signed before the validator's REST server last started (sign it again).
- `400`: a missing field (the error asks for the latest vanta-cli, with the update steps), a malformed SS58 key, a signature that is not hex, or a timestamp that is not an integer.
- The latest vanta-cli and the entity miner gateway sign requests this way.
- `POST /entity/close` and `POST /account/close` sign `close_pem` / `close_account` (`true`) in place of an `action`, with `network` / `netuid` (see [Close Permissionless Entity Miner](#close-permissionless-entity-miner) and [Close Account](#close-account)).

### Command Line Options

```
standalone usage: python api_manager.py [-h] [--serve] [--api-host API_HOST] [--api-rest-port API_REST_PORT]
                     [--api-ws-port API_WS_PORT] [--netuid NETUID] ...

optional arguments:
  -h, --help                       Show this help message and exit
  --serve                          Start the API server for REST and WebSocket endpoints
  --api-host API_HOST              Host address for the API server (default: 127.0.0.1)
  --api-rest-port API_REST_PORT    Port for the REST API server (default: 48888)
  --api-ws-port API_WS_PORT        Port for the WebSocket server (default: 8765)
  
 Provide the same args when running as a part of your SN8 validator.
```

### Making Server Accessible

By default, the server binds to `127.0.0.1` which only allows local requests. To allow access from any IP address:

```bash
python main.py --serve --api-host 0.0.0.0
```

## REST API Endpoints

### Health Check

`GET /api/health`

Basic liveness check for the REST server process itself. Does not check any downstream RPC services.

**Authentication:** None required. Public endpoint.

**Response:**
```json
{
  "status": "healthy",
  "service": "ValidatorRestServer",
  "timestamp_ms": 1234567890123,
  "commit": "5a3051140f7c...",
  "subnet_version": "8.18.0",
  "started_ms": 1234567000000
}
```

`commit` is the git commit the server started on and `subnet_version` the one in `meta/meta.json` (either `null` if it cannot be read), so a client can tell which build answers. `started_ms` is when the server started: a coldkey-signed request signed before it is refused as signed before a restart (sign it again), except an opening bound to the miner's own burns (see [Burning the theta yourself](#burning-the-theta-yourself)).

### RPC Health Check

`GET /api/health/rpc`

Fan-out liveness + daemon-staleness check across every RPC service the validator depends on (position manager, debt ledger, perf ledger, challenge period, elimination, entity, metagraph, weight calculator, etc.). Each service is checked concurrently with a single short-retry connect attempt, so one down or wedged service can't stall the rest of the check.

**Authentication:** None required. Public endpoint.

**Response:**
```json
{
  "status": "healthy",
  "timestamp_ms": 1234567890123,
  "services": {
    "position_manager": {"rpc_health": "ok", "daemon_health": "ok", "detail": {"...": "..."}},
    "miner_account": {"rpc_health": "ok", "daemon_health": "stale", "detail": {"...": "..."}},
    "position_lock": {"rpc_health": "ok", "daemon_health": null, "detail": {"...": "..."}},
    "metagraph": {"rpc_health": "unreachable", "daemon_health": null, "error": "Connection refused"}
  }
}
```

**Response Fields:**
- `status`: `"healthy"` if every service's `rpc_health` is `"ok"` and `daemon_health` is `"ok"` or `null`, otherwise `"degraded"`
- `services.<name>.rpc_health`: `"ok"` or `"unreachable"` — whether the service answered at all
- `services.<name>.daemon_health`: `"ok"` or `"stale"` when the service's daemon is running and tracked; `"not_started"` if the service has a real daemon loop (`daemon_interval_s != 0`) that isn't running — this also means its watchdog never started, so a hang here produces no Slack alert on its own; `null` if `rpc_health` is `"unreachable"` or the service has no daemon loop by design (`daemon_interval_s == 0`)
- `services.<name>.detail`: Service-specific health payload (only present when `rpc_health` is `"ok"`)
- `services.<name>.error`: Exception message (only present when `rpc_health` is `"unreachable"`)

**Status Codes:**
- `200` — all services healthy
- `503` — one or more services unreachable or stale

### All Miners Positions 

`GET /miner-positions`

This endpoint retrieves the positions of all miners, optionally filtered by a specified data freshness tier.

**Tier Parameter**:
- `tier` (optional): Specifies the data freshness tier ['0', '30', '50', '100']
- 0: 100% of positions show data with a 24-hour delay.
- 30: 30% of positions show real-time data, 70% show data with a 24-hour delay. (superset of tier 0)
- 50: 50% of positions show real-time data, 50% show data with a 24-hour delay. (superset of tier 30)
- 100: 100% of positions show real-time data. Equivalent to not providing a tier. (superset of tier 50)

**Response**:
A JSON file containing all miner positions at the specified tier.

e.x:

```json
{
    "5C5GANtAKokcPvJBGyLcFgY5fYuQaXC3MpVt75codZbLLZrZ": {
        "all_time_returns": 1.046956054826957,
        "n_positions": 15,
        "percentage_profitable": 0.8666666666666667,
        "positions": [
            {
                "average_entry_price": 0.59559,
                "close_ms": 1714156813363,
                "current_return": 1.0002165919508386,
                "initial_entry_price": 0.59559,
                "is_closed_position": true,
                "miner_hotkey": "5C5GANtAKokcPvJBGyLcFgY5fYuQaXC3MpVt75codZbLLZrZ",
                "net_leverage": 0.0,
                "open_ms": 1714139478990,
                "orders": [
                    {
                        "leverage": -0.1,
                        "order_type": "SHORT",
                        "order_uuid": "18ca3cdf-b785-4f88-90a9-d2c06e8653b1",
                        "price": 0.59559,
                        "price_sources": [],
                        "processed_ms": 1714139478990
                    },
                    {
                        "leverage": 0.0,
                        "order_type": "FLAT",
                        "order_uuid": "c902c428-fcfb-43ca-ab79-117c957dbbfa",
                        "price": 0.5943,
                        "price_sources": [],
                        "processed_ms": 1714156813363
                    }
                ],
                "position_type": "FLAT",
                "position_uuid": "1f3f427f-6cbe-497c-af11-2fbef2ca3c10",
                "return_at_close": 1.0002095904346948,
                "trade_pair": [
                    "NZDUSD",
                    "NZD/USD",
                    7e-05,
                    0.001,
                    500
                ]
            },
...
```

Hotkeys are mapped to a data dict. The data dict contains positions which contain orders.

**Explanation of Schema:**
* miner_hotkey: A unique identifier for a miner. This is the same as the Bittensor metagraph hotkey value.
* all_time_returns: The miner's total return on investment across all positions over all time.
* n_positions: The number of positions held by the miner.
* percentage_profitable: The proportion of the miner's positions that have been profitable.
* positions: A list of individual trading positions held by the miner.
* average_entry_price: The average price at which the miner entered the position.
* current_return: The current return on the position with no fees.
* return_at_close: The return on the position at the time it was closed with all fees applied.
* initial_entry_price: The price at which the position was first opened.
* is_closed_position: Indicates if the position is closed.
* net_leverage: The leverage currently used in the position. 0 if the position is closed.
* open_ms: The timestamp (in milliseconds) when the position was opened.
* close_ms: The timestamp (in milliseconds) when the position was closed. 0 if not closed.
* orders: A list of orders executed within the position.
    - leverage: The leverage applied to the order.
    - order_type: The type of order (e.g., SHORT, LONG, FLAT).
    - order_uuid: A unique identifier for the order. Must be unique across all miners
    - price: The price at which the order was executed (filled).
    - price_sources: Used for debugging. Info about the price sources used to determine the price. At the time of this writing the sources are Polygon and Tiingo.
    - src: 0 if the order was placed by the miner, 1 if it was an automatically generated FLAT order due to elimination, 2 for automatically generated FLAT order to due trade pair deprecation. 
    - bid: The bid price at the time of order execution.
    - ask: The ask price at the time of order execution.
* processed_ms: The timestamp (in milliseconds) when the order was processed.
* position_type: The current status of the position (e.g., FLAT, SHORT, LONG).
* position_uuid: A unique identifier for the position.
* trade_pair: Information about the trade pair (e.g., currency pair BTCUSD).

### Single Miner Positions

`GET /miner-positions/<minerid>`

Returns position data for a specific miner identified by their hotkey.

**Authentication:** Any valid API key, an entity's key for its own hotkey and subaccounts, or a hotkey signature (see [Reading One Hotkey's Data](#reading-one-hotkeys-data)). Tier 100 keys, entity keys and signed reads get live positions; lower tiers get their tier's delayed file.

### Miner Hotkeys

`GET /miner-hotkeys`

Returns all the hotkeys as seen in the metagraph from the validator's perspective.

### Miner Dashboard

`GET /miner/<hotkey>`

Comprehensive dashboard for a regular (non-entity) miner hotkey. Aggregates the same per-section data as the [Subaccount Dashboard](#get-subaccount-dashboard-version-2) endpoint (challenge period, drawdown, elimination, account size, positions, limit orders, ledger, statistics), minus the entity-specific `subaccount_info` section. Uses the same `create_subaccount_dashboard` aggregation logic — see that endpoint's docs for the full section-by-section response schema.

A miner on the [standard account track](miner.md#standard-account-track) that is an auto-promotion candidate also gets the `auto_promotion` section: see [Auto-promotion Progress](#auto-promotion-progress).

For a miner on the [standard account track](miner.md#standard-account-track), `account_size_data.standard_account` is the account record: `opened_at_ms`, `opening_leverage_tier`, `drawdown_tier` (`"standard"`, `"medium"` or `"high"`, chosen at opening; `"standard"` for an account opened before 2026-12-12 00:00 UTC), `asset_class`, `account_size` (fixed at opening, the size the pro challenge is paid on), `locked_theta`, `opening_price_usd`, `trading_account_size` (the size traded when it differs: the pro size on the pro track, else `null`), `pro_account_size`, `payout_scale` (the pro challenge multiplier, fixed with the pro size by the auto-promotion: 1.0 on the fast track at 3x, 1.5 at 5x and 2.0 at 10x on the steady track; `null` before one is granted), `closed_at_ms`, `reopened_at_ms`, `miner_share` (the share of every payout the miner is paid, fixed at opening: 0.8 from 2026-12-12 00:00 UTC, 1 before), `opening_coldkey` (the coldkey that signed the opening; `null` for an account opened before it was recorded), `promo_discount` (the share the launch promotion took off the collateral percentage: 0.2 for a discounted opening, else 0), `burned_theta` (the theta burned at opening for an account under the [burn rules](miner.md#accounts-opened-under-the-burn-rules); `null` for an account that locks its collateral), `closed_reason` (the elimination reason the account ended with), `refund_usd` (once such an account has ended: the dollars it is refunded, 0 for none; `null` until then), `refund_from_ms` (the emission paid from then on counts toward the refund), `refund_done_ms` (when the refund was fully paid) and `referral_hotkey` (the permissionless entity miner named as the referral at opening, fixed for good; `null` for none). It is `null` for every other miner. For a miner on the existing rules whose size is fixed (see [miner rule 3](miner.md#basic-rules)), `account_size_data.size_lock` is `{locked_ms, account_size, locked_theta, closed_at_ms}`: when the size was fixed, the size, the theta behind it and, once a withdrawal closed the account, when; `null` otherwise. Every validator fixes the size at its first pass after the lock start; the mothership broadcasts its locks and closes, which the other validators adopt. `account_size_data.peak_leverage_use` is the highest leverage use after any fill or fee since the account was last reset (on every move to a new account): the larger of the open positions' entry value over the portfolio cap and the highest asset class's over that class's cap, each on the balance. `account_size_data.peak_risk_leverage` is the highest risk leverage after any fill that opened or added to a position since the account was last reset: the open positions' entry value, each at its trade pair's risk weight (2% to 20%, see [miner.md](miner.md#risk-score)), over the balance. Divided by the account's daily loss limit it is the [risk score](miner.md#risk-score): from 2 on, a funded standard account's fast track asks 3% instead of 5% (see [miner.md](miner.md#standard-account-track)).

**Authentication:** A tier 100 API key, an entity's key for its own hotkey and subaccounts, or a hotkey signature (see [Reading One Hotkey's Data](#reading-one-hotkeys-data)).

**Query Parameters:**
- `positions_time_ms` (int, optional): Only include positions after this timestamp (milliseconds, exclusive)
- `limit_orders_time_ms` (int, optional): Only include limit orders after this timestamp (milliseconds, exclusive)
- `checkpoints_time_ms` (int, optional): Only include ledger checkpoints after this timestamp (milliseconds, exclusive)
- `daily_returns_time_ms` (int, optional): Only include daily returns after this timestamp (milliseconds, exclusive)

**Response:**
```json
{
  "status": "success",
  "dashboard": {
    "challenge_period": {
      "bucket": "MAINCOMP",
      "start_time_ms": 1702345678901
    },
    "drawdown": { "...": "..." },
    "account_size_data": { "...": "..." },
    "positions": { "...": "..." },
    "limit_orders": { "...": "..." },
    "ledger": { "...": "..." },
    "statistics": { "...": "..." }
  },
  "timestamp": 1702345690000
}
```

Each section is omitted if its underlying manager returns no data (same fail-gracefully behavior as the subaccount dashboard). If every section is empty, the endpoint returns `404`.

**Example:**
```bash
curl -H "Authorization: Bearer YOUR_TIER_100_API_KEY" \
     http://localhost:48888/miner/5GhDr3xy...abc

# or, signed with the miner's hotkey
vanta miner dashboard --wallet.name miner --wallet.hotkey default
```

**Error Responses:**
```json
// 401 - missing/invalid API key or signature
{ "error": "Unauthorized access" }

// 403 - insufficient tier access, or an entity key / signer reading another hotkey
{ "error": "Your API key does not have access to tier 100 data" }

// 404 - hotkey has no data in any section
{ "error": "Miner 5GhDr3xy...abc not found" }

// 500 - internal error building the dashboard
{ "error": "Internal server error retrieving dashboard" }
```

### Allowed Trade Pairs

`GET /trade-pairs`

Returns all trade pairs grouped into two categories. Use this endpoint to discover which `trade_pair_id` values are valid for placing orders and what leverage constraints apply per pair. Dynamic/legacy HyperLiquid trade pairs no longer exist — the trade pair set is fully static (see `vali_objects/trade_pair.py`).

**Authentication:** None required. Public endpoint.

**Query parameters:**
- `asset_class` (optional): A `MinerAssetClass` value (`crypto`, `forex`, `equities`, `commodities`, `hl_all`, `all_markets`). When provided, `allowed` is further filtered to pairs tradeable by that asset class (via `MinerAssetClass.can_trade`); pairs filtered out are moved to `disabled` instead. Omit to treat all trade pairs as tradeable regardless of asset class. Returns `400` if the value isn't a valid asset class.

**Response:**
```json
{
  "allowed": [
    {
      "trade_pair_id": "BTCUSDC",
      "hl_coin": "BTC",
      "trade_pair": "BTC/USDC",
      "trade_pair_category": "crypto",
      "trade_pair_source": "hyperliquid",
      "min_leverage": 0.01,
      "max_leverage": 1.0,
      "subaccount_positional_leverage_by_tier": {"1": 0.5, "2": 1.0, "3": 1.5, "4": 2.0},
      "standard_positional_leverage_by_tier": {"1": 1.5, "2": 2.0, "3": 7.0, "-1": 1.5, "-2": 1.5, "-3": 1.5, "-4": 2.0}
    },
    {
      "trade_pair_id": "EURUSD",
      "hl_coin": null,
      "trade_pair": "EUR/USD",
      "trade_pair_category": "forex",
      "trade_pair_source": "vanta",
      "min_leverage": 0.1,
      "max_leverage": 5,
      "subaccount_positional_leverage_by_tier": {"1": 2.5, "2": 5.0, "3": 7.5, "4": 10.0},
      "standard_positional_leverage_by_tier": {"1": 10.0, "2": 15.0, "3": 25.0, "-1": 10.0, "-2": 10.0, "-3": 10.0, "-4": 10.0}
    }
  ],
  "disabled": [
    {
      "trade_pair_id": "BTCUSD",
      "hl_coin": null,
      "trade_pair": "BTC/USD",
      "trade_pair_category": "crypto",
      "trade_pair_source": "vanta",
      "min_leverage": 0.001,
      "max_leverage": 0.5,
      "subaccount_positional_leverage_by_tier": {"1": 0.25, "2": 0.5, "3": 0.75, "4": 1.0}
    },
    {
      "trade_pair_id": "SPX",
      "hl_coin": null,
      "trade_pair": "SPX/USD",
      "trade_pair_category": "indices",
      "trade_pair_source": "vanta",
      "min_leverage": 0.1,
      "max_leverage": 5,
      "subaccount_positional_leverage_by_tier": {"1": 1.25, "2": 2.5, "3": 3.75, "4": 5.0}
    }
  ],
  "total_allowed": 1100,
  "total_disabled": 24,
  "standard_leverage_tiers": {
    "class": {
      "1": {"crypto": 1.5, "forex": 10.0, "equities": 1.0, "indices": 3.0, "commodities": 1.5},
      "2": {"crypto": 2.0, "forex": 15.0, "equities": 2.0, "indices": 6.0, "commodities": 2.0},
      "3": {"crypto": 10.0, "forex": 30.0, "equities": 4.0, "indices": 8.0, "commodities": 6.0},
      "-1": {"crypto": 2.0, "forex": 10.0, "equities": 1.0, "indices": 3.0, "commodities": 2.0},
      "-2": {"crypto": 2.0, "forex": 10.0, "equities": 1.5, "indices": 6.0, "commodities": 2.0},
      "-3": {"crypto": 3.0, "forex": 15.0, "equities": 2.0, "indices": 8.0, "commodities": 3.0},
      "-4": {"crypto": 4.0, "forex": 20.0, "equities": 2.0, "indices": 10.0, "commodities": 4.0}
    },
    "portfolio": {
      "1": {"crypto": 1.5, "forex": 10.0, "equities": 1.0, "commodities": 1.5, "all_markets": 15.0},
      "2": {"crypto": 2.0, "forex": 15.0, "equities": 2.0, "commodities": 2.0, "all_markets": 20.0},
      "3": {"crypto": 10.0, "forex": 30.0, "equities": 4.0, "commodities": 6.0, "all_markets": 40.0},
      "-1": {"crypto": 2.0, "forex": 10.0, "equities": 1.0, "commodities": 2.0, "all_markets": 15.0},
      "-2": {"crypto": 2.0, "forex": 10.0, "equities": 1.5, "commodities": 2.0, "all_markets": 15.0},
      "-3": {"crypto": 3.0, "forex": 15.0, "equities": 2.0, "commodities": 3.0, "all_markets": 18.0},
      "-4": {"crypto": 4.0, "forex": 20.0, "equities": 2.0, "commodities": 4.0, "all_markets": 24.0}
    }
  },
  "is_pro": false,
  "pro": {
    "allowed_trade_pair_ids": ["EURUSD", "NVDA", "SPY", "..."],
    "class_leverage": {"crypto": 12.0, "equities": 6.0, "commodities": 8.0, "indices": 10.0, "forex": 40.0},
    "portfolio_leverage": 50.0,
    "default_positional_leverage": 1.0,
    "basis": "gross_per_side",
    "denominator": "balance",
    "correlation_limits": {"currency:USD": 30.0, "currency:NZD": 30.0, "sector:Information Technology": 4.0, "index:us": 10.0},
    "currency_limits": {"USD": 30.0, "EUR": 30.0, "GBP": 30.0, "JPY": 30.0, "CHF": 30.0, "CAD": 30.0, "AUD": 30.0, "NZD": 30.0},
    "sector_limit": 4.0,
    "us_index_limit": 10.0,
    "us_index_trade_pair_ids": ["DIA", "IWM", "QQQ", "SP500USDC", "SPY", "XYZ100USDC"]
  },
  "timestamp": 1749234567890
}
```

**Response fields:**
- `allowed`: Trade pairs that can open and close positions. Includes all active Vanta pairs and hardcoded HyperLiquid pairs (and, when `asset_class` is given, only those tradeable by that asset class).
- `disabled`: Trade pairs that are fully blocked (`is_blocked`) or excluded by the `asset_class` filter — neither opening nor closing is permitted.
- `standard_leverage_tiers`: Per-class and portfolio caps (multiples of balance) for standard subaccounts, keyed by leverage tier `1` to `3` plus `-1` to `-4` for subaccounts with no stored `leverage_tier` (see `standard_positional_leverage_by_tier` below); `portfolio` is keyed by the subaccount's own asset class. See [entity_miner.md](entity_miner.md#leverage-limits).
- `is_pro`: Echoes the resolved `is_pro` query flag, so a cached payload says which universe it describes.
- `pro`: Everything a pro account is sized against.
  - `allowed_trade_pair_ids`: The pro universe (`TradePair.is_pro`), reviewed quarterly.
  - `class_leverage` / `portfolio_leverage`: Per-asset-class and overall caps. Pro runs its own **flat** tables — neither `standard_leverage_tiers` nor the legacy curve applies, and there is no tier to key on.
  - `default_positional_leverage`: What a pro-tradable pair the per-pair tables do not name falls back to.
  - `correlation_limits`: Per-side cap for every correlation group, keyed the same way as each pair's `correlation_legs`. `currency_limits`, `sector_limit` and `us_index_limit` are the same values split by group type.
  - `basis` / `denominator`: Correlated caps apply to **gross long and gross short independently** (never netted) as a multiple of the account's live `balance` — not `account_size` — and are checked **only on orders that open or increase** a position.
- `timestamp`: Response timestamp in milliseconds

**Per-pair fields:**
- `trade_pair_id`: Identifier to use in order requests (e.g., `"BTCUSDC"`)
- `hl_coin`: Underlying Hyperliquid coin symbol for HL-sourced pairs, `null` otherwise
- `trade_pair`: Display format (e.g., `"BTC/USDC"`)
- `trade_pair_category`: Asset class (`crypto`, `forex`, `equities`, `indices`, `commodities`)
- `trade_pair_source`: Data source — `"vanta"` for standard pairs, `"hyperliquid"` for HL-sourced pairs
- `min_leverage` / `max_leverage`: Leverage bounds for this pair
- `subaccount_positional_leverage_by_tier`: Legacy per-tier (1–4) positional leverage multiplier, used by HL-linked subaccounts
- `standard_positional_leverage_by_tier`: Positional leverage multiplier for standard subaccounts, keyed by tier `1` to `3` plus `-1` to `-4`. A subaccount created before tiers existed (no stored `leverage_tier`) reports a negative `tier` from [`GET /subaccounts/<synthetic_hotkey>/limits`](#get-subaccount-limits), minus its legacy tier (`-1` in challenge, `-2` once funded); that row is the higher of its legacy-curve value and tier 1 for every pair, so the same `tier` lookup works for every account
- `pro_positional_leverage`: Positional leverage multiplier for pro accounts. A single value, not a per-tier map — the pro curve is flat
- `exposure_group`: The pair's correlated-exposure sector (e.g. `"Information Technology"`), or `null` for pairs in no sector. Broad-market and country ETFs (SPY, QQQ, EFA, VT, …) are deliberately in none
- `correlation_legs`: What a **long** position in this pair contributes to, as `[{"group", "direction"}]`. Forex contributes base `+1` / quote `-1` for the eight limited currencies only (so `USDMXN` yields a USD leg alone, and `XAUUSD`/`XAGUSD` yield a `-1` USD leg); equities contribute one sector leg; US index pairs and broad US ETFs contribute one `index:us` leg. Empty for pairs in no group
- `pro_carry_fee_rate_per_interval`: Carry rate a pro account pays on this pair. `0` for Hyperliquid-sourced pairs, which pay live HL funding instead. Pro transaction/spread fees are identical to standard
- `lot_size`: Present only for a handful of Hyperliquid commodity pairs (e.g. `GOLDUSDC`); UI convenience field, not used in any network calculation

**Example:**
```bash
curl http://localhost:48888/trade-pairs
curl "http://localhost:48888/trade-pairs?asset_class=crypto"
```

**Error responses:**
```json
// 500 Internal Server Error
{
  "error": "Internal server error retrieving allowed trade pairs"
}
```

### All Miners Statistics 

`GET /statistics`

Returns statistics relevant for scoring miners, consumed by the Taoshi dashboard.

**Parameters**:
- `checkpoints` (optional): Include checkpoint data (default: "true")

### Single Miner Statistics 

`GET /statistics/<minerid>/`

Returns statistics for a specific miner.

**Authentication:** Any valid API key, an entity's key for its own hotkey and subaccounts, or a hotkey signature (see [Reading One Hotkey's Data](#reading-one-hotkeys-data)).

### Eliminations

`GET /eliminations`

Returns information about which miners have been eliminated and why. Note: deregistered miners are not shown in this list.
More information can be found here: https://github.com/taoshidev/vanta-network/blob/main/docs/miner.md#miner

e.x:
```json
 "eliminations": [
    {
      "dd": 0.0,
      "elimination_initiated_time_ms": 1711184954891,
      "hotkey": "5Dk2u35LRYEi9SC5cWamtzRkdXJJDLES7gABuey6cJ6t1ajK",
      "reason": "LIQUIDATED"
    },
    {
      "elimination_initiated_time_ms": 1711204151504,
      "hotkey": "5G1iDH2gvdAyrpUD4QfZXATvGEtstRBiXWieRDeaDPRfPEcU",
      "reason": "PLAGIARISM"
    },
    {
```

### Challenge Period Status

`GET /challenge-period/<minerid>`

Challenge-period status for a miner or subaccount hotkey. By default returns only the current bucket; pass `?history=true` to get the full ordered history of bucket transitions instead.

**Authentication:** Any valid API key, an entity's key for its own hotkey and subaccounts, or a hotkey signature (see [Reading One Hotkey's Data](#reading-one-hotkeys-data)).

**Query Parameters:**
- `history` (optional, default `false`): When `true`, returns the full ordered list of bucket transitions instead of just the current one.
- `account` (optional, default `false`): When `true`, the response (the 404 included) also carries `standard_account`: whether this validator holds a standard account record for the hotkey (see [the standard account track](miner.md#standard-account-track)) and, if so, when it opened and when and why it closed. Without it the response is unchanged.

**Response — default (current bucket only):**
```json
{
  "status": "success",
  "hotkey": "5GhDr3xy...abc",
  "challenge_period": {
    "bucket": "MAINCOMP",
    "start_time_ms": 1702345678901
  },
  "timestamp": 1702345690000
}
```

**Response — `?history=true`:**
```json
{
  "status": "success",
  "hotkey": "5GhDr3xy...abc",
  "history": [
    {"bucket": "CHALLENGE", "start_time_ms": 1690000000000},
    {"bucket": "MAINCOMP", "start_time_ms": 1695000000000},
    {"bucket": "ELIMINATED", "start_time_ms": 1702345678901, "reason": "FAILED_FUNDED_PERIOD_EOD_DRAWDOWN"}
  ],
  "timestamp": 1702345690000
}
```

Any bucket entry with `bucket: "ELIMINATED"` has a `reason` field joined in from the elimination record.

**Response — `?account=true`** (with either of the above):
```json
{
  "status": "success",
  "hotkey": "5GhDr3xy...abc",
  "timestamp": 1764000060000,
  "challenge_period": {
    "bucket": "SUBACCOUNT_CHALLENGE",
    "start_time_ms": 1764000000000,
    "bucket_start_time": 1764000000000,
    "reverted_ms": null
  },
  "standard_account": {
    "exists": true,
    "opened_at_ms": 1764000000000,
    "closed_at_ms": null,
    "closed_reason": null
  }
}
```

- `closed_at_ms` is set once the account has closed and is null while it is open. `closed_reason` (an elimination reason) is set with it, except for accounts closed before the reason was recorded, where it is null.
- Only these fields are returned. The account's size, collateral and refund are in `dashboard.account_size_data.standard_account` of [`/miner/<hotkey>`](#miner-dashboard).
- `{"exists": false}` means this validator holds no standard account record for the hotkey. That is the case for a miner on the existing rules, an entity subaccount and a hotkey that never opened an account. It is also the case for an opening that has not written its record yet, for example while its collateral burn is still being confirmed (a newly signed `POST /account/open`, with a new nonce, sent to the mothership takes nothing more). On a validator other than the mothership, it is also the case for an account whose opening has not reached this validator yet. Before concluding that an account was never opened, ask the mothership.
- Both reads describe the validator answering. The record is read after the stage, and an opening writes the record before the stage, so an opening that lands between the two reads is not answered as a stage without an account. An auto-sync writes the stages before the account records, so after one has replaced the stages a stage can be answered with `"exists": false` until the account records are synced.

The same field is added to the 404, so a hotkey with no account record can be told from one whose account exists without a stage. Examples: an opening whose stage is not written yet; an account that had already closed when this validator received its record, so no stage was written for it; a sync from a checkpoint older than the opening, which replaced the stages and kept the newer record:
```json
// 404 - no stage; the account record exists
{
  "error": "Miner ID 5GhDr3xy...abc not found",
  "standard_account": {"exists": true, "opened_at_ms": 1764000000000, "closed_at_ms": null, "closed_reason": null}
}

// 404 - no stage and no account record
{ "error": "Miner ID 5GhDr3xy...abc not found", "standard_account": {"exists": false} }
```

**Examples:**
```bash
curl -H "Authorization: Bearer YOUR_API_KEY" \
     http://localhost:48888/challenge-period/5GhDr3xy...abc

curl -H "Authorization: Bearer YOUR_API_KEY" \
     "http://localhost:48888/challenge-period/5GhDr3xy...abc?history=true"

curl -H "Authorization: Bearer YOUR_API_KEY" \
     "http://localhost:48888/challenge-period/5GhDr3xy...abc?account=true"
```

A hotkey signature covers the path without the query string, so the same signature reads the route with or without `?history=true` or `?account=true`.

**Error Responses:**
```json
// 401 - missing/invalid API key or signature
{ "error": "Unauthorized access" }

// 403 - an entity key reading another hotkey (a signer reading another hotkey gets "The signer may only read its own data")
{ "error": "This API key may only read its own entity and subaccounts" }

// 404 - hotkey not found
{ "error": "Miner ID 5GhDr3xy...abc not found" }

// 500 - internal error retrieving challenge period data
{ "error": "Internal server error retrieving challenge period data" }

// 500 - with ?account=true, a failed read of the record (an RPC error or a malformed answer), never answered as "exists": false
{ "error": "Internal server error retrieving the account record" }
```

### Validator Checkpoint 

`GET /validator-checkpoint`

Everything required for a validator to restore it's state when starting for the first time. This includes all miner positions as well as derived data such as perf ledgers, challenge period data, and eliminations.

Perf ledgers are portfolio-level only (no per-trade-pair ledgers). Each hotkey maps directly to a single `PerfLedger` object.

Perf Ledger schema
```json
"perf_ledgers": {
    "5C5GANtAKokcPvJBGyLcFgY5fYuQaXC3MpVt75codZbLLZrZ": {
      "initialization_time_ms": 1714140000000,
      "max_return": 1.0423,
      "target_cp_duration_ms": 21600000,
      "target_ledger_window_ms": 15552000000,
      "last_known_prices": {
        "BTCUSD": [67000.0, 1714182650595]
      },
      "cps": [
        {
          "last_update_ms": 1714161050595,
          "prev_portfolio_ret": 0.9999907311080851,
          "prev_portfolio_realized_pnl": -12.34,
          "prev_portfolio_unrealized_pnl": 5.67,
          "accum_ms": 21600000,
          "open_ms": 21599768,
          "n_updates": 17213,
          "gain": 0.12586433994869853,
          "loss": -0.12587360888356938,
          "mdd": 0.9998,
          "mpv": 1.0001,
          "realized_pnl": -12.34,
          "unrealized_pnl": 5.67,
          "equity_ret": 0.9999,
          "cumulative_fees_usd": 8.21,
          "min_equity_ret": 0.9987
        }
      ]
    }
}
```

**PerfCheckpoint fields:**
| Field | Type | Description |
|-------|------|-------------|
| `last_update_ms` | int | Timestamp of the last price update in this checkpoint |
| `prev_portfolio_ret` | float | Portfolio return multiplier at checkpoint end (1.0 = break-even) |
| `prev_portfolio_realized_pnl` | float | Cumulative realized PnL in USD up to this checkpoint |
| `prev_portfolio_unrealized_pnl` | float | Unrealized PnL snapshot in USD at checkpoint end |
| `accum_ms` | int | Total accumulated time covered by this checkpoint (ms) |
| `open_ms` | int | Time with at least one open position during checkpoint (ms) |
| `n_updates` | int | Number of price ticks processed in this checkpoint |
| `gain` | float | Sum of positive return contributions |
| `loss` | float | Sum of negative return contributions |
| `mdd` | float | Maximum drawdown ratio within this checkpoint (1.0 = no drawdown) |
| `mpv` | float | Maximum portfolio value achieved in this checkpoint |
| `realized_pnl` | float | Realized PnL in USD during this checkpoint period only (not cumulative) |
| `unrealized_pnl` | float | Unrealized PnL snapshot in USD at end of checkpoint |
| `equity_ret` | float | `(account_size + cumulative_realized_pnl - cumulative_fees_usd + unrealized_pnl) / account_size` |
| `cumulative_fees_usd` | float | Running total of all fees paid up to and including this checkpoint |
| `min_equity_ret` | float \| null | Lowest `equity_ret` reached during this checkpoint. `null` where equity has not been tracked yet (no account size, or no position open since the ledger began) and on checkpoints started before this field existed |

Perf ledgers are built based off realtime price data and are consumed in the scoring logic. More info in the Vanta repo.

### Perf Ledger (Single Miner)

`GET /perf-ledger/<minerid>`

Returns the portfolio-level performance ledger for a single miner. Requires any valid API key, an entity's key for its own hotkey and subaccounts, or a hotkey signature (see [Reading One Hotkey's Data](#reading-one-hotkeys-data)). The same applies to `/debt-ledger/<minerid>`, `/emissions-ledger/<minerid>`, `/penalty-ledger/<minerid>` and `/account-snapshots/<minerid>`.

**Parameters:**
- `minerid`: The miner's hotkey (SS58 address)

**Response:**
```json
{
  "<hotkey>": {
    "initialization_time_ms": 1714140000000,
    "max_return": 1.0423,
    "target_cp_duration_ms": 21600000,
    "target_ledger_window_ms": 15552000000,
    "last_known_prices": {
      "BTCUSD": [67000.0, 1714182650595]
    },
    "cps": [
      {
        "last_update_ms": 1714161050595,
        "prev_portfolio_ret": 0.9999907311080851,
        "prev_portfolio_realized_pnl": -12.34,
        "prev_portfolio_unrealized_pnl": 5.67,
        "accum_ms": 21600000,
        "open_ms": 21599768,
        "n_updates": 17213,
        "gain": 0.12586433994869853,
        "loss": -0.12587360888356938,
        "mdd": 0.9998,
        "mpv": 1.0001,
        "realized_pnl": -12.34,
        "unrealized_pnl": 5.67,
        "equity_ret": 0.9999,
        "cumulative_fees_usd": 8.21,
        "min_equity_ret": 0.9987
      }
    ]
  }
}
```

**Error responses:**
- `404` — miner not found or no ledger data available
- `503` — perf ledger service not available

> **Breaking change from V2 bundle format:** Previously the response was nested as `{ hotkey: { "portfolio": { "cps": [...] }, "BTCUSD": { "cps": [...] }, ... } }`. The ledger is now portfolio-only and returned flat as `{ hotkey: { "cps": [...], ... } }`.

### Rebuild Miner Account

`POST /admin/rebuild-account/<hotkey>`

Rebuilds a miner's account state from its position history. In preview mode (the default) it returns the rebuilt state without saving it.

**Authentication:** An admin API key (tier 500, `ValiConfig.ADMIN_API_TIER`).

**Request Body** (optional, a JSON object):
- `preview` (boolean, default `true`): `false` saves the rebuilt state
- `open_ms_after` (integer or `null`): include only positions opened after this timestamp (ms)

A body that is not a JSON object, a `preview` that is not a boolean or an `open_ms_after` that is neither an integer nor `null` is a `400`. The response carries `preview`, `position_count`, `original_account` and `rebuilt_account`; `404` when the hotkey has no account.

```bash
curl -X POST http://localhost:48888/admin/rebuild-account/<hotkey> \
  -H "Authorization: Bearer YOUR_ADMIN_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"open_ms_after": 1700000000000, "preview": true}'
```


## Collateral Management

The API includes comprehensive collateral management endpoints for miners to deposit, withdraw, and check their collateral balances. These endpoints interact with the collateral smart contract system.

### Deposit Collateral

`POST /collateral/deposit`

Process a collateral deposit with encoded extrinsic data.

**Request Body:**
```json
{
  "extrinsic": "1234567890abcdef...",
  "version": "3.2.0"
}
```

**Response:**
```json
{
  "successfully_processed": true,
  "error_message": ""
}
```

If the call from the REST server to the contract server fails or times out (it waits up to 600 s, `ValiConfig.RPC_CHAIN_CALL_TIMEOUT_S`), the answer is a 503:
```json
{
  "error": "The deposit was not confirmed and may still land. Check your collateral balance (vanta collateral list) before sending it again.",
  "outcome_unknown": true
}
```
The signed transfer may still land, so check the collateral balance before sending another deposit. A client posting deposits (such as a permissionless entity miner's backend) treats a 503 or a dropped connection the same way, and any proxy in front of the REST server must allow the wait.

**Parameters:**
- `extrinsic` (string, required): The signed stake-transfer extrinsic, hex-encoded without a `0x` prefix: an even number of hex digits (anything else, a `0x` prefix included, is a 400), at most 200,000 characters (a longer one is a 413)
- `version` (string, required): The vanta-cli version (`ptncli_version` is accepted in its place). It is checked before `extrinsic`: a missing or outdated one is a 400. A client other than vanta-cli, such as a permissionless entity miner's backend posting a deposit its trader signed, sends a version at or above `ValiConfig.VANTA_CLI_MINIMUM_VERSION`. The deposit is authorized by the extrinsic's signature, whoever posts it

### Query Withdrawal

`POST /collateral/query-withdraw`

What a withdrawal would do, without doing it: the slash, the net amount and, for a miner on the [standard account track](miner.md#standard-account-track) or a miner on the existing rules whose size is fixed (`locked_theta` is then the theta behind that size), whether it closes the account. No signature is needed.

**Request Body:**
```json
{
  "amount": 5.0,
  "miner_hotkey": "5FrLxJsyJ5x9n2rmxFwosFraxFCKcXZDngEP9H7qjkKgHLcK",
  "version": "3.2.0"
}
```

`version` is the vanta-cli version; an outdated one is rejected with a 400. `amount` must be a finite positive number and `miner_hotkey` an SS58 address (400 otherwise).

**Response (existing rules):**
```json
{
  "successfully_processed": true,
  "error_message": "",
  "drawdown": 0.02,
  "slashed_amount": 1.25,
  "withdrawal_amount": 3.75,
  "new_balance": 295.0
}
```

A standard account, or an account whose size is fixed, withdrawing unlocked collateral answers with the same fields plus `locked_theta` and `closes_account: false`, and is never slashed (`slashed_amount` 0), whatever the positions, as long as at least the locked theta stays in place. An account whose size is fixed keeps that only down to 300 theta: a withdrawal taking its balance below 300 answers as for every other miner, needs every position closed and is slashed on the part below 300.

**Response (a standard account withdrawing into its locked theta):**
```json
{
  "successfully_processed": true,
  "error_message": "",
  "closes_account": true,
  "locked_theta": 120.0,
  "intraday_drawdown_pct": 2.0,
  "static_drawdown_pct": 4.0,
  "drawdown": 0.04,
  "slash_proportion": 0.8,
  "slashed_amount": 96.0,
  "withdrawal_amount": 204.0,
  "new_balance": 0.0
}
```

Every position must be closed first (otherwise `successfully_processed` is false with the reason). The whole balance comes out as `withdrawal_amount`, less `slashed_amount` = `locked_theta` × `slash_proportion` (for an account whose size is fixed, `slash_proportion` applies to the larger of `locked_theta` and 300 theta), where the proportion is min(1, max(`intraday_drawdown_pct` ÷ the daily loss limit, the other drawdown ÷ its limit)) at the account's current stage, on the balance as it is now. The other drawdown is `static_drawdown_pct`, from the starting balance against the static limit (5%, or 7% or 8% for a Medium or High standard account), while the static rules apply (a standard account before the pro challenge, or an account whose size is fixed that runs the static rules), and `trailing_drawdown_pct`, from the end-of-day high-water mark against the EOD limit, otherwise (a standard account in the pro challenge or pro funded, or an account whose size is fixed on the trailing rules); the response carries the one that applies. `drawdown` is the larger of the two as a fraction. An eliminated standard account whose slash could not be taken at the time answers with `owed_slash: true` and the slash its elimination still owes, which the withdrawal takes first.

### Withdraw Collateral

`POST /collateral/withdraw`

Process a collateral withdrawal request.

**Request Body:**
```json
{
  "amount": 5.0,
  "miner_coldkey": "5HEo565WAy4Dbq3Sv271SAi7syBSofyfhhwRNjFNSM2gP9M2",
  "miner_hotkey": "5FrLxJsyJ5x9n2rmxFwosFraxFCKcXZDngEP9H7qjkKgHLcK",
  "nonce": "a-single-use-string",
  "timestamp": 1751409821967,
  "signature": "1234567890abcdef...",
  "hotkey_signature": "abcdef1234567890...",
  "version": "3.6.0"
}
```

The signatures are hex without a `0x` prefix.

**Response:**
```json
{
  "successfully_processed": true,
  "error_message": "",
  "returned_amount": 5.0,
  "returned_to": "5HEo565WAy4Dbq3Sv271SAi7syBSofyfhhwRNjFNSM2gP9M2",
  "account_closed": false
}
```

**Parameters:**
- `amount` (float): Amount to withdraw in theta tokens, a finite positive number
- `miner_coldkey` (string): Miner's coldkey SS58 address
- `miner_hotkey` (string): Miner's hotkey SS58 address
- `nonce` (string): Request nonce
- `timestamp` (int): Request timestamp
- `signature` (string): The coldkey's signature over the sorted JSON of `amount`, `miner_coldkey`, `miner_hotkey`, `nonce`, `timestamp` and, when it is true, `close_account` (a false value is neither signed nor needed)
- `hotkey_signature` (string): The signature of the same message by the key of `miner_hotkey`, given in its standard SS58 form (prefix 42). Without it the request is a 400 that asks to update vanta-cli; a wrong one is a 401
- `version` (string): The vanta-cli version; an outdated one is rejected with a 400
- `close_account` (bool, optional): A standard account's, or a fixed-size account's, consent to a withdrawal that closes it (one [Query Withdrawal](#query-withdrawal) answers with `closes_account: true`). Without it such a withdrawal is refused with the closing terms in `error_message`. With it, the mothership validator (the only one that processes a closing withdrawal) cancels any pending limit orders (every position must already be closed), records the elimination `ACCOUNT_CLOSED` with the slash, pays out the rest of the balance and answers `account_closed: true`. A closed hotkey never trades again, no operator reversal reopens it, and payouts it has not yet received are forfeited.

Nothing is withdrawn when the slash of a withdrawal cannot be taken. A payout that fails goes back to the balance with its slash. If the chain cannot be read to tell whether the payout went through, `error_message` says so, and the amount stays off the balance until an operator settles it.

A malformed SS58 key, a non-hex signature, a non-integer timestamp or an amount that is not a finite positive number is a 400.

### Get Collateral Balance

`GET /collateral/balance/<miner_address>`

Retrieve a miner's current collateral balance.

**Response:**
```json
{
  "miner_address": "5HEo565WAy4Dbq3Sv271SAi7syBSofyfhhwRNjFNSM2gP9M2",
  "balance_theta": 15.5
}
```

## Asset Class Selection

The asset class selection endpoint allows miners to permanently select their asset class. This selection cannot be undone.

Valid asset classes: `crypto`, `forex`, `equities`, `commodities`, `hl_all`, `all_markets`.

Miners selecting `hl_all` can trade any HyperLiquid-sourced pair (`trade_pair_source: "hyperliquid"`). All other selections are restricted to Vanta-sourced pairs of the matching category.

A hotkey on the [standard account track](miner.md#standard-account-track) selects nothing here: its account trades all markets, set by its [opening](#account-opening). The endpoint answers it with `successfully_processed: false` (and asks a hotkey whose registration is not known yet to retry shortly).

### Asset Selection

`POST /asset-selection`

Process an asset class selection.

**Request Body:**
```json
{
  "asset_selection": "forex",
  "miner_coldkey": "5HEo565WAy4Dbq3Sv271SAi7syBSofyfhhwRNjFNSM2gP9M2",
  "miner_hotkey": "5FrLxJsyJ5x9n2rmxFwosFraxFCKcXZDngEP9H7qjkKgHLcK",
  "nonce": "a-single-use-string",
  "timestamp": 1733300000000,
  "signature": "1234567890abcdef..."
}
```

**Response:**
```json
{
  "successfully_processed": true,
  "success_message": "Miner 5FrLxJsyJ5x9n2rmxFwosFraxFCKcXZDngEP9H7qjkKgHLcK successfully selected asset class: forex",
  "error_message": ""
}
```

**Parameters:**
- `asset_selection` (string): Miner's asset class selection; must be a string
- `miner_coldkey` (string): Miner's coldkey SS58 address
- `miner_hotkey` (string): Miner's hotkey SS58 address
- `nonce` (string) and `timestamp` (int, ms): single use (see [Signed Coldkey Requests](#signed-coldkey-requests))
- `signature` (string): The coldkey's signature, hex, over the sorted JSON of `action` (`"asset_selection"`, signed but not sent), `asset_selection`, `miner_coldkey`, `miner_hotkey`, `nonce` and `timestamp`

## Account Opening

A miner whose hotkey registered after the standard account cutoff block opens its trading account here, once it has deposited collateral; the account trades all markets (`all_markets`, which the opening sets whatever was selected before); see the [standard account track](miner.md#standard-account-track). The mothership validator processes the request and broadcasts the opened account to the other validators, which apply it as it is.

### Open Account

`POST /account/open`

**Request Body:**
```json
{
  "miner_coldkey": "5HEo565WAy4Dbq3Sv271SAi7syBSofyfhhwRNjFNSM2gP9M2",
  "miner_hotkey": "5FrLxJsyJ5x9n2rmxFwosFraxFCKcXZDngEP9H7qjkKgHLcK",
  "leverage_tier": 3,
  "drawdown_tier": "medium",
  "account_size": 50000,
  "confirmed_collateral_pct": 0.014,
  "nonce": "a-single-use-string",
  "timestamp": 1751409821967,
  "signature": "1234567890abcdef...",
  "hotkey_signature": "abcdef1234567890...",
  "version": "3.6.0"
}
```

**Response:**
```json
{
  "successfully_processed": true,
  "success_message": "Opened a $50,000.00 account at tier 3, drawdown tier medium, locking 135.8000 theta at $5.0000 per theta",
  "account": {
    "opened_at_ms": 1751409821967,
    "opening_leverage_tier": 3,
    "asset_class": "all_markets",
    "account_size": 50000.0,
    "locked_theta": 135.8,
    "opening_price_usd": 5.0,
    "trading_account_size": null,
    "pro_account_size": null,
    "payout_scale": null,
    "closed_at_ms": null,
    "reopened_at_ms": null,
    "drawdown_tier": "medium",
    "miner_share": 0.8,
    "opening_coldkey": "5HEo565WAy4Dbq3Sv271SAi7syBSofyfhhwRNjFNSM2gP9M2",
    "promo_discount": 0.0,
    "referral_hotkey": null
  }
}
```

**Parameters:**
- `miner_coldkey` (string): Miner's coldkey SS58 address; it must own `miner_hotkey` on chain
- `miner_hotkey` (string): Miner's hotkey SS58 address
- `leverage_tier` (int): 1 Base, 2 Boost I or 3 Boost II (`ValiConfig.STANDARD_LEVERAGE_TIERS`); from 2026-12-12 00:00 UTC only 3. The miner cannot change it afterwards, and passing the challenge moves the account to tier 3
- `drawdown_tier` (string): `"standard"`, `"medium"` or `"high"`. It sets the daily loss and drawdown limits until the pro challenge (see the [standard account track](miner.md#standard-account-track)) and the collateral percentage, and cannot be changed later. Required from 2026-12-12 00:00 UTC; before then only `"standard"` is accepted, or it is omitted.
- `account_size` (int): `25000`, `50000` or `100000` (`ValiConfig.STANDARD_MINER_ACCOUNT_SIZES`). Required from 2026-12-12 00:00 UTC; refused before then, when the size follows the collateral.
- `confirmed_collateral_pct` (number): the collateral percentage the miner confirmed from the [quote](#quote-account-opening), as a fraction (`0.014` = 1.4%), above 0 and at most the highest percentage an opening can be quoted (`0.019`). Whenever it is sent, the opening is refused if the percentage is higher when the mothership processes it. Required from 2026-12-12 00:00 UTC.
- `nonce` (string) and `timestamp` (int, ms): single use, so every request is freshly signed. A request is taken up to 5 minutes after `timestamp` and refused if signed before the server last started, except one carrying `burn_extrinsics` or `burn_tx_hashes`, which is taken up to an hour after it (`ValiConfig.STANDARD_MINER_BURN_OPEN_TTL_MS`) and across a restart, and which may be sent again as it is after a refusal that says `"retry": true` (see [Burning the theta yourself](#burning-the-theta-yourself)); once it opens the account, or is refused for good, its nonce is used. An opening bound to burns signed before one already received for the same hotkey is refused (401): the newest signed opening replaces the older ones
- `burn_collateral` (bool, optional): consent to the opening burn. An opening under the burn rules (below) needs it `true`; vanta-cli sends it only when the [quote](#quote-account-opening)'s `burns_collateral` is true
- `burn_extrinsics` (list of strings, optional): instead of a deposit, the substrate extrinsics, signed by any coldkey, that burned the theta on `miner_hotkey`, by extrinsic hash (`0x` and 64 hex digits; see [Burning the theta yourself](#burning-the-theta-yourself)). vanta-cli does not send it
- `burn_blocks` (object, with `burn_extrinsics`): each of `burn_extrinsics` mapped to the hash of the block it landed in. Not signed: it only says where to look, and the extrinsic found there must be the signed one, so the opening can be signed together with the burn, before the burn is submitted
- `burn_tx_hashes` (list of strings, optional): instead of a deposit, the EVM transactions that burned the theta on `miner_hotkey`. With `burn_extrinsics`, 1 to `ValiConfig.STANDARD_MINER_MAX_BURN_TXS` (5) burns in all. vanta-cli does not send it
- `netuid` (int, optional): the subnet the request is signed for (8 on mainnet, 116 on testnet). An opening under the burn rules needs this validator's; vanta-cli always sends it
- `referral_hotkey` (string, optional): The SS58 hotkey of the permissionless entity miner that referred the miner. Signed with the other fields when sent. It must hold the `permissionless_entity_miner` role, be active (not closed or blacklisted), not be eliminated, and not be `miner_hotkey`; otherwise the opening is refused before anything is burned or locked. It is recorded on the account (`referral_hotkey`) and never changes; a repeated request for an account already open keeps the referral it opened with
- `signature` (string): The coldkey's signature, hex, over the sorted JSON of `action` (`"account_open"`, signed but not sent), `leverage_tier`, `miner_coldkey`, `miner_hotkey`, `nonce`, `timestamp` and, when sent, `drawdown_tier`, `account_size`, `confirmed_collateral_pct`, `burn_collateral`, `burn_extrinsics`, `burn_tx_hashes`, `netuid` and `referral_hotkey` (never `burn_blocks`). A request carrying none of those eight may be signed without the `action` (vanta-cli before 3.4.0); one carrying any of them must include it
- `hotkey_signature` (string): The signature, hex, of the same message by the key of `miner_hotkey`, given in its standard SS58 form (prefix 42). Required unless the request carries `burn_extrinsics` or `burn_tx_hashes`: an opening on burns takes nothing from the deposit
- `version` (string): The vanta-cli version. A client other than vanta-cli, such as a permissionless entity miner's backend posting an opening its trader signed, sends a version at or above `ValiConfig.VANTA_CLI_MINIMUM_VERSION`; the request is authorized by its signatures, whoever posts it

From 2026-12-12 00:00 UTC the account size is the one chosen, and the drawdown tier's collateral percentage of it (1.0% Standard, 1.4% Medium, 1.9% High) is locked at the opening theta price; an opening from 2026-12-18 00:00 UTC until 2027-01-03 00:00 UTC locks 20% less (`promo_discount` in the record), once per `miner_coldkey` (one discounted from 2026-12-12 counts), and a coldkey's later accounts lock the full percentage. An opening needs, and locks, 3% less than the quoted percentage: a buffer, so that a theta price drop after the quote does not leave the miner short. Openings are refused while all standard account slots are taken (`slot_cap` in the [quote](#quote-account-opening)), and the account's miner is paid 80% of every payout (`miner_share` in the record). Before 2026-12-12 00:00 UTC the size is the collateral's USD value at the opening theta price divided by the leverage tier's percentage (0.7% / 1.1% / 1.5%), from $5,000 up to $100,000, the theta that backs it is locked, and the miner is paid in full.

From the burn start date (`ValiConfig.STANDARD_MINER_BURN_START_MS`: 2026-12-05 17:00 UTC on testnet, 2026-12-14 00:00 UTC on mainnet), the opening burns the theta it would lock (the drawdown tier's percentage of the account size, launch discount applied) from the collateral contract instead (`burned_theta` in the account) and the rest of the deposit withdraws freely. Such an opening needs `burn_collateral: true` and `netuid` (8 on mainnet, 116 on testnet) in the request, signed with the other fields (see `signature` above); without them, or with another subnet's `netuid`, it is rejected. An opening that needs more than 1,000 theta burned is rejected. The burn is one signed transaction, written to the mothership's disk before it is sent; the account opens only once its receipt is in a finalized block. One not confirmed within about 90 seconds is rejected for now: the mothership keeps checking it every 30 seconds and opens the account as soon as it is confirmed, with no further request (sending the request again sends the same transaction again, which can be mined only once). Only a transaction proven never to be mined (reverted, or another transaction found holding its nonce) lets a new opening sign a new burn; it is never given up on a timer. While its burn is pending, the opening holds its account slot and, if discounted, its coldkey's launch discount, until the account is written. The success message gives the size, the leverage tier, the drawdown tier, the theta burned, its cost and the condition for its refund. A hotkey with an opening burn pending cannot register as an entity. See [the burn rules](miner.md#accounts-opened-under-the-burn-rules).

#### Burning the theta yourself

Under the burn rules the theta can instead be burned before the request, and the request names the burns. Nothing needs to be deposited, and the mothership signs and sends nothing: it reads the burns from the chain and opens the account on them in the same request. Neither `burn_collateral` nor the deposit route's cap (`max_theta`) applies. Anyone may burn on `miner_hotkey`, but the opening is always signed by the coldkey that owns it, and a burn on a hotkey is that hotkey's whoever paid for it.

With the coldkey, as substrate extrinsics (what a browser wallet signs; this is the flow for a terminal or a permissionless entity miner onboarding a trader):

1. **Quote.** `GET /account/quote/<hotkey>?leverage_tier=3&for_burn=true&coldkey=<owner coldkey>` works before the hotkey is registered (`registered: false`, with the launch discount of that coldkey) and when the deposit balance cannot be read. Each size's `burn_theta` is the theta to burn at the current price, `collateral_pct` the percentage to sign as `confirmed_collateral_pct`, and `can_open` whether burning that `burn_theta` opens the size now, whatever the deposit. Burn only for a size with `can_open: true`: the quote refuses an eliminated hotkey, a hotkey whose account closed, an entity or a miner on the existing rules even before registration; `over_cap` means no slot is free now; and `pending_opening: true` means the hotkey's opening on deposited collateral is being completed, which the account opens on, so a burn would pay for nothing.
2. **Burn.** Sign `utility.batch_all(SubtensorModule.register_limit(netuid, hotkey, limit_price), SubtensorModule.add_stake_burn(hotkey, netuid, amount, limit))` with the coldkey. `add_stake_burn` buys theta with `amount` TAO (in rao) and burns exactly what it bought, all or nothing: past `limit` (the highest pool price after the buy, in rao per theta) it fails with `SlippageTooHigh`, and in `batch_all` the registration fails with it, so nothing is spent. Size `amount` for `burn_theta` (the opening needs 3% less, so a small price drop before it does not leave it short) from the pool's reserves (buying B theta from a pool of T TAO and A theta takes about B·T/(A − B) TAO, plus a 0.05% swap fee). Use `batch_all`, not `batch`: if the registration fails (someone registered the hotkey first), the burn must not land on a hotkey someone else owns. The coldkey needs the registration cost, `amount`, fees and the existential deposit. `burn_alpha(hotkey, amount, netuid)` burns theta the coldkey already has staked on the hotkey instead. Submit it as a plain extrinsic (not through an encrypted mempool, whose wrapper is a different extrinsic).
3. **Sign the opening** at the same time, with the signed burn's extrinsic hash in `burn_extrinsics`: blake2-256 of the signed extrinsic's bytes, length prefix included (polkadot.js `tx.hash` once signed). The signature is the coldkey's (sr25519) over the sorted JSON described above (Python `json.dumps(fields, sort_keys=True)`: `", "` and `": "` separators, non-ASCII escaped, numbers exactly as sent), as hex with or without `0x`; `burn_blocks`, `signature` and `version` are not signed. `timestamp` is ms since the epoch, at most a minute ahead of the server's clock (`GET /api/health` gives `timestamp_ms`).
4. **Open.** Once the burn's block is finalized (about 3 blocks, under a minute) and the hotkey is in the mothership's metagraph (read every minute), post the opening with `burn_blocks` (`{"<extrinsic hash>": "<hash of the finalized block it is in>"}`). Until then the opening is refused (the coldkey does not own the hotkey yet: 403, asked again after 30 seconds; not in the metagraph or not final yet: 400 with `"retry": true`), and the same request may be sent again as it is. A refusal of an opening bound to burns says `"retry": true` when the same request may pass later (not final or not on chain yet, the hotkey not in the metagraph yet, `burn_blocks` missing or wrong, the slot cap, a read that failed, a wait for its turn, the hotkey's opening on deposited collateral still being confirmed, burns short by at most 5% at today's price; a hotkey's burns are read at most every 5 seconds) and `"retry": false` when it never will (a burn on another hotkey or that failed, a burn named twice, the subnet, an eliminated or used hotkey, burns short by more than 5%, a price above `confirmed_collateral_pct`), after which its nonce is used. It also carries a stable `code` ([Opening refusal codes](#opening-refusal-codes)): act on `retry` and `code`, not on the wording. Burns short of the size add `shortfall_theta`, the theta they fall short by at today's price. An archive node that refuses the validator's reads for their rate (HTTP 429) pauses every read on it, for 15 seconds at first, doubling on each further refusal up to 5 minutes, until a read succeeds: until then an opening whose burns the validator's own node cannot read is answered `chain_rate_limited` with `retry_after_s`, the seconds to wait. A request that was not answered (503) may be sent again too. It stays valid for an hour after its `timestamp` (`ValiConfig.STANDARD_MINER_BURN_OPEN_TTL_MS`), across a restart of this server. Once it opens, the nonce is used, and sending it again is a 401: read the outcome with [`GET /account/status/<hotkey>`](#account-status) (`opened`) or the quote (`already_opened`). A burn short of the size by more than 5% needs a top-up burn of at least `shortfall_theta` and a new signed opening naming both; a smaller shortfall may also pass if the price comes back.

From an EVM wallet: call the staking precompile at `0x0000000000000000000000000000000000000805`, `addStakeBurn(bytes32 hotkey, uint16 netuid, uint64 tao, bool hasLimit, uint64 limit)` or `burnAlpha(bytes32 hotkey, uint256 amount, uint256 netuid)` (`hotkey` is the hotkey's 32-byte public key), and send the transaction hash in `burn_tx_hashes` once its block is finalized.

A burn counts when its block is finalized and at or after the standard miner cutoff block, and the `AlphaBurned` events of its extrinsic (for an EVM transaction, the one holding its `Ethereum.Executed` event) burned theta on `miner_hotkey` and this subnet; their amounts are summed over the burns sent, each extrinsic once (an EVM transaction is also an extrinsic of its block: naming it both ways is refused), so what counts is what the chain burned, not what was asked. A registration fee is not a burn, and an extrinsic that also minted Gamma credits does not count. A burn on another hotkey counts for nothing, so a burn seen on chain cannot be used by anyone else, and a hotkey opens one account for good. The account is sized on the burned theta exactly as on a deposit: the opening is refused if it falls short of the chosen size, and its cost (`burned_theta`) is what the account needed, so theta burned above it is not refunded. A burn that does not open an account now (not final yet, the hotkey not in the metagraph yet, short, the slot cap, the launch discount used up so the percentage is above `confirmed_collateral_pct`) stays the hotkey's: send the same opening again when the refusal says `"retry": true`, or sign a new one naming the same burns (with a top-up burn if it fell short) when it says `"retry": false`. A hotkey whose opening on deposited collateral has landed opens on that deposit: an opening naming burns is answered with the account and says its burns were not used, and the validator's operators are alerted. Signing a new opening replaces an older one once the new one has been sent (the older is then refused), until this server restarts; the first opening to succeed is the one that counts. The mothership keeps the latest refusal of each hotkey's opening on its burns until the account opens, answered by [`GET /account/status/<hotkey>`](#account-status) (`refused`), and alerts its operators on a refusal with `"retry": false` of burns that counted. A hotkey that is eliminated before its account opens (deregistered, most often: a registered hotkey without an account earns nothing, so it is pruned first once its immunity period ends) never opens and cannot register again, so its burn can no longer open an account: the status says `burn_lost: true` and the operators are alerted once, to refund it by hand if warranted. Open the account well within the immunity period. The account records the burns (`burn_extrinsics` as `"<block hash>:<extrinsic hash>"`, `burn_tx_hashes`).

The mothership reads burns first on its own node (`--collateral.chain_endpoint`), while that node is healthy; a pruning node keeps a block's state for under an hour, so a burn it can no longer read, or any read it fails, is read on a node that keeps old state (`ValiConfig.STANDARD_MINER_BURN_READ_ENDPOINTS`: the archive node on mainnet), and a burn can be sent hours later. The reads take at most about 30 seconds (none starts after 20); with the waits for the one-at-a-time reads and openings, an answer comes well within a minute. A burn read as counting is not read again: an opening sent again after a refusal reads only the burns it has not read yet, so many burns on a slow node finish over a few retries. A read the node cannot serve is refused with a request to send again shortly, never as "nothing burned", and burn reads failing for 5 minutes alert the validator's operators.

A request that fails validation is answered with `{"error": "..."}`: 400 for a missing field, an invalid `leverage_tier`, `drawdown_tier`, `account_size` or `confirmed_collateral_pct`, a malformed key, signature or timestamp, or an outdated `version`; 401 for a bad signature, a reused nonce, a timestamp outside the accepted window, or a request signed before the server last started (re-sign it); 403 when the coldkey does not own the hotkey; 503 when collateral operations are unavailable; 500 for an unexpected error. A rejection of the opening itself is a 400 with `successfully_processed: false` and the reason in `error_message`: the request reached a validator other than the mothership; the hotkey is not in the last metagraph sync (retry shortly); it registered before the cutoff block, so it trades under the existing rules (while the cutoff is unset, every hotkey); it already trades under the existing rules; it is eliminated, a validator or an entity; its collateral could not be read or none is posted; the collateral does not cover the chosen size (before 2026-12-12 00:00 UTC, an account of $5,000); there is no theta price; its miner has closed the account; from 2026-12-12 00:00 UTC, `drawdown_tier`, `account_size` or `confirmed_collateral_pct` is missing (an older vanta-cli), the leverage tier is not 3, the size is not one of the three, or all standard account slots are taken; before it, a drawdown tier other than standard or an account size was requested; the collateral percentage is above `confirmed_collateral_pct` (the price rose since the quote: request a new one); `referral_hotkey` is not an active, non-eliminated permissionless entity miner, or is `miner_hotkey`; or, under the burn rules, `burn_collateral` is not true, `netuid` is not this subnet's, or more than 1,000 theta would be burned; or, with burns, the burn rules are not in force yet, a burn extrinsic has no `burn_blocks` entry or is not in that block, a burn is not on chain, failed, is not final yet, is older than the cutoff block or burned nothing on `miner_hotkey` and this subnet, or the chain could not be read (send it again shortly). A malformed `burn_extrinsics`, `burn_blocks` or `burn_tx_hashes` is a 400. Openings are counted and priced one at a time; a request that cannot get its turn within 15 seconds is told to send it again, and nothing is taken. Sending the request again for an open account returns that account, whatever terms it carries; if the opening did not finish (the quote's `needs_completion`), it also finishes it. A 503 with `successfully_processed: false` means a validator service did not answer; resend the request.

### Quote Account Opening

`GET /account/quote/<hotkey>?leverage_tier=3`

This shows what opening the hotkey's account would give now, for each drawdown tier that is open, from its current collateral. Nothing is written. Only the mothership answers (503 elsewhere), and no authentication is required. The locked theta follows the theta price until the opening is processed; `collateral_pct` is what the miner confirms as `confirmed_collateral_pct`.

**Response:**
```json
{
  "can_open": true,
  "rules_active": true,
  "burns_collateral": false,
  "miner_burn_accepted": false,
  "theta_price_usd": 5.0,
  "collateral_theta": 300.0,
  "open_accounts": 1840,
  "slot_cap": 2300,
  "over_cap": false,
  "miner_share": 0.8,
  "promo_discount": 0.0,
  "promo_ends_ms": null,
  "promo_openings_left": 0,
  "promo_coldkey_used": false,
  "tiers": {
    "standard": {"daily_loss_limit": 0.03, "drawdown_limit": 0.05, "grow_daily_loss_limit": 0.03, "grow_eod_drawdown_limit": 0.05, "collateral_pct": 0.01, "account_size": null, "locked_theta": null, "can_open": true, "reason": null,
                 "sizes": [{"account_size": 25000, "deposit_usd": 250.0, "locked_theta": 50.0, "burn_theta": 50.0, "can_open": true, "reason": null},
                           {"account_size": 50000, "deposit_usd": 500.0, "locked_theta": 100.0, "can_open": true, "reason": null},
                           {"account_size": 100000, "deposit_usd": 1000.0, "locked_theta": 200.0, "can_open": true, "reason": null}]},
    "medium": {"...": "the same fields, at 0.014"},
    "high": {"daily_loss_limit": 0.05, "drawdown_limit": 0.08, "grow_daily_loss_limit": 0.03, "grow_eod_drawdown_limit": 0.05, "collateral_pct": 0.019, "account_size": null, "locked_theta": null, "can_open": true, "reason": null,
             "sizes": [{"account_size": 25000, "deposit_usd": 475.0, "locked_theta": 95.0, "can_open": true, "reason": null},
                       {"account_size": 50000, "deposit_usd": 950.0, "locked_theta": 190.0, "can_open": true, "reason": null},
                       {"account_size": 100000, "deposit_usd": 1900.0, "locked_theta": null, "can_open": false, "reason": "The collateral is worth $1,500.00; a $100,000 account needs $1,900.00 at 1.90% collateral"}]}
  }
}
```

`daily_loss_limit` and `drawdown_limit` (from the starting balance) hold until the pro challenge; `grow_daily_loss_limit` and `grow_eod_drawdown_limit` (from the EOD high-water mark) are the pro challenge's, the same for every tier. Each entry of `sizes` is an account size the miner can choose, its deposit in dollars and in theta (`locked_theta`), and whether the collateral covers it (else its `reason`). The deposit is at the full `collateral_pct`, which is what the miner prepares; the opening needs and locks 3% less, and `can_open` is read on that. A tier opens if any size does; one that cannot has `can_open: false` and the smallest size's `reason`. The top-level `can_open` is whether any tier can open, and `miner_share` is the share of every payout the account's miner would be paid.

`promo_discount` is the share the launch promotion takes off this opening's collateral percentage: 0.2 while the promotion runs (from 2026-12-18 00:00 UTC until 2027-01-03 00:00 UTC) and the coldkey that owns the hotkey (in the last metagraph sync) has not had its discount, else 0. Every `collateral_pct` and `deposit_usd` already has it taken off. `promo_ends_ms` is when the running promotion ends (ms), `null` while none runs. `promo_openings_left` is the free account slots while it runs, each one an opening it can still discount, else 0; vanta-cli before 3.4.1 shows it as the discounted openings left. `promo_coldkey_used` is whether that coldkey has had its discount. The opening is priced again when it is processed: a discount used up or a promotion ended in between makes the quoted percentage too low, and the opening is refused until the miner confirms the new one.

The other answers:
- Before 2026-12-12 00:00 UTC, `rules_active` is false, `miner_share` is 1, `promo_discount` is 0, `promo_ends_ms` and `promo_openings_left` are `null`, and only `standard` is quoted, at the leverage tier's percentage, with the `account_size` the collateral covers and its `locked_theta` in place of `sizes`.
- While `slot_cap` standard accounts are open, `over_cap` is true and every tier has `can_open: false` and that reason.
- From 2026-12-12 00:00 UTC, a `leverage_tier` other than 3 gets every tier refused with that reason.
- A hotkey that cannot open at all gets `{"can_open": false, "reason": "..."}`.
- With `for_burn=true`, a hotkey whose opening on deposited collateral is being completed gets `{"can_open": false, "pending_opening": true, "reason": "..."}`: the account opens on that deposit, so do not burn for it.
- A hotkey with an account gets `{"already_opened": true, "drawdown_tier": "...", "needs_completion": false}`. `needs_completion` is true when the opening did not finish (the account has no stage yet); sending `POST /account/open` again, with or without terms, finishes it.
- An invalid `leverage_tier` gets a 400.
- `burns_collateral` is whether an opening now burns the collateral it locks (from `ValiConfig.STANDARD_MINER_BURN_START_MS`; see [Open Account](#open-account)), and `miner_burn_accepted` whether it may instead open on theta burned beforehand. Each size's `burn_theta` is the theta to burn for it at the current price, whatever the deposit covers (see [Burning the theta yourself](#burning-the-theta-yourself)). With `for_burn=true` (vanta-cli never sends it, so its quote is unchanged), under the burn rules each size's `can_open` and `locked_theta` are for burning its `burn_theta`, whatever the deposit (a balance that cannot be read gives `collateral_theta: null` and does not stop the quote), and a hotkey not in the metagraph yet is quoted as a new one (`registered: false`), with the launch discount of `coldkey=<ss58>`, the coldkey that will own it and sign the opening.

#### Opening refusal codes

A refused opening bound to burns carries `code` next to `retry` (`OpeningRefusalCode` in `vali_objects/enums/opening_refusal_code_enum.py`). Other codes may be added; treat an unknown one by its `retry`.

| `code` | `retry` | Meaning |
|---|---|---|
| `not_in_metagraph` | true | The hotkey is not in the mothership's last metagraph sync yet |
| `burn_not_ready` | true | A burn is not on chain or final yet, or not in the block `burn_blocks` names |
| `burn_blocks_missing` | true | A burn extrinsic has no `burn_blocks` entry |
| `chain_read_failed` | true | The burns could not be read from the chain (a node error) |
| `chain_rate_limited` | true | The node is limiting the validator's reads: send it again after `retry_after_s` seconds |
| `busy` | true | Another opening, withdrawal or burn read held the turn, or the hotkey's burns were read moments ago |
| `slots_full` | true | All standard account slots are taken |
| `deposit_opening_pending` | true | The hotkey's opening on deposited collateral is still being confirmed; the account opens on it if it lands |
| `burns_not_started` | true | The burn rules are not in force yet |
| `paused` | true | Burn openings are paused on this validator |
| `price_unavailable` | true | There is no theta price |
| `collateral_short` | true or false | The burns do not cover the size at today's price; see `shortfall_theta`. Retryable when short by at most 5% |
| `burn_not_counted` | false | A burn failed, burned nothing on this hotkey and subnet, is older than the cutoff block, is named twice or minted Gamma credits |
| `collateral_pct_changed` | false | The collateral percentage is above `confirmed_collateral_pct`: quote again |
| `referral_invalid` | false | `referral_hotkey` is not an active permissionless entity miner, or is the hotkey itself |
| `hotkey_ineligible` | false | The hotkey is eliminated, a validator or an entity, trades under the existing rules, or its account closed |
| `burn_landed_account_refused` | false | The mothership's burn of the deposit landed but the account cannot open; the operators are alerted |
| `invalid_terms` | false | The leverage tier, drawdown tier, account size or confirmed percentage is not one the opening takes |
| `invalid_request` | false | The subnet is not this one's, or a hash is malformed |
| `too_many_burns` | false | More burns than `ValiConfig.STANDARD_MINER_MAX_BURN_TXS` |
| `upgrade_required` | false | The request lacks the terms an opening now needs |
| `no_collateral` | false | No collateral is posted |
| `refused` / `retry_later` | false / true | Any other refusal |

### Account Status

`GET /account/status/<hotkey>`

Where the hotkey's standard account stands. Nothing is written. Only the mothership answers (503 elsewhere, or when a validator service did not answer), and no authentication is required, so an account gives only its drawdown tier and how it ended, as the quote does. `status` is one of (`StandardAccountStatus` in `vali_objects/enums/standard_account_status_enum.py`; other values may be added):

| `status` | Meaning | Other fields |
|---|---|---|
| `none` | No account and no opening on record | |
| `pending` | A request for the hotkey (an opening, or a withdrawal) is being processed, or its opening on deposited collateral is being confirmed | `code` (`busy` or `deposit_opening_pending`), `reason` |
| `refused` | The last opening naming the miner's own burns was refused, and none has opened since | `code` and `retry` ([Opening refusal codes](#opening-refusal-codes)), `message`, `refused_ms`, `burned_theta` (the theta its burns last counted; null if they were never read), `shortfall_theta`, `burn_tx_hashes`, `burn_extrinsics` (the burns it named) |
| `opened` | The account is open | `drawdown_tier`, `needs_completion` (as in the quote) |
| `closed` | Its miner closed the account | `drawdown_tier`, `reason` (`ACCOUNT_CLOSED`) |
| `eliminated` | The hotkey is eliminated | `reason` (the elimination reason; `DEREGISTERED` once pruned), `drawdown_tier` when it had an account; with a refused opening on record and no account, that refusal's fields with `retry: false` and `burn_lost: true`: an eliminated hotkey never opens, so the burn can no longer open an account |

`retry` of a `refused` status is the refusal's: the same signed request may only be sent again within an hour of its `timestamp`; after that, sign a new opening naming the same burns. Only refusals of openings that name burns are kept; an opening on deposited collateral is answered by its own reply.

```bash
curl "http://localhost:48888/account/status/5GhDr..."
```

```json
{"status": "refused", "code": "slots_full", "retry": true, "message": "...", "refused_ms": 1797000000000,
 "burned_theta": 0.95, "shortfall_theta": null, "burn_tx_hashes": null,
 "burn_extrinsics": ["0x5c1d...:0x9e2a..."]}
```

### Close Account

`POST /account/close`

Closes for good an account opened under the [burn rules](miner.md#accounts-opened-under-the-burn-rules) whose positions are all closed, processed by the mothership: the elimination `ACCOUNT_CLOSED` is recorded with nothing slashed, and the refund is decided (the opening cost in dollars when the net PnL since the account was first funded is above it, paid as emission over `ValiConfig.STANDARD_MINER_REFUND_PAYOUT_DAYS` days; otherwise none). The close takes effect when the account is seen flat and inside its limits: a position an order opens after that check (the order gate takes no lock) is closed at market with the account and counts toward the refund only if it lost.

**Request Body:**
```json
{
  "miner_coldkey": "5HEo565WAy4Dbq3Sv271SAi7syBSofyfhhwRNjFNSM2gP9M2",
  "miner_hotkey": "5FrLxJsyJ5x9n2rmxFwosFraxFCKcXZDngEP9H7qjkKgHLcK",
  "netuid": 8,
  "nonce": "a-single-use-string",
  "timestamp": 1751409821967,
  "signature": "1234567890abcdef...",
  "version": "3.5.0"
}
```

**Response:**
```json
{
  "successfully_processed": true,
  "success_message": "The account is closed and is refunded $1,500.00, paid as emission over about 7 days while the hotkey stays registered",
  "account": {"...": "the account record, with closed_at_ms and refund_usd set"}
}
```

**Parameters:**
- `miner_coldkey`, `miner_hotkey`, `nonce`, `timestamp`, `version`: as for [Open Account](#open-account)
- `netuid` (int): The subnet the request is signed for (8 on mainnet, 116 on testnet); a request signed for another subnet is rejected
- `signature` (string): The coldkey's signature, hex, over the sorted JSON of `close_account` (`true`), `miner_coldkey`, `miner_hotkey`, `netuid`, `nonce` and `timestamp`. `close_account` is signed but not sent, so no other request's signature closes an account

Validation errors are answered as for [Open Account](#open-account) (a hotkey with no account that closes this way is a 400 before ownership is checked). A rejection is a 400 with `successfully_processed: false` and the reason in `error_message`: the request reached a validator other than the mothership or was signed for another subnet; the hotkey has no account; the account locks its collateral (it closes by withdrawing into the locked theta); a position is still open; the account is at or past a loss limit or under plagiarism review; or it already ended another way (an elimination, which forfeits the refund, or inactivity, whose refund is decided as for a close). Sending the request again for a closed account returns its refund. An admin cannot reopen an account whose refund was granted. A 503 with `successfully_processed: false` means a validator service did not answer; resend the request.

## Profile

### Set Display Name

`POST /profile`

Sets or clears the name an account shows on the dashboard in place of its hotkey (`vanta profile set-name`, or an entity miner's [`POST /api/profile`](entity_miner_rest_server.md#set-display-name) for its hotkey and subaccounts). Any account can have one: a regular miner, a standard account (a permissionless entity miner's trader included), an entity or permissionless entity miner hotkey, and an entity subaccount, standard or HL-linked. It has no effect on trading. Processed by the mothership; the other validators take it from its checkpoint.

**Request Body:**
```json
{
  "miner_coldkey": "5HEo565WAy4Dbq3Sv271SAi7syBSofyfhhwRNjFNSM2gP9M2",
  "miner_hotkey": "5FrLxJsyJ5x9n2rmxFwosFraxFCKcXZDngEP9H7qjkKgHLcK",
  "display_name": "Alpha Desk",
  "network": "finney",
  "nonce": "a-single-use-string",
  "timestamp": 1751409821967,
  "signature": "1234567890abcdef...",
  "version": "3.5.0"
}
```

**Response:**
```json
{
  "successfully_processed": true,
  "success_message": "Set the display name of 5FrLxJsyJ5x9n2rmxFwosFraxFCKcXZDngEP9H7qjkKgHLcK to Alpha Desk",
  "display_name": "Alpha Desk"
}
```

**Parameters:**
- `miner_hotkey` (string): The account's hotkey; for a subaccount, its synthetic hotkey (`{entity_hotkey}_{subaccount_id}`)
- `miner_coldkey` (string): The coldkey that owns `miner_hotkey` on chain; for a subaccount, the coldkey that owns the entity hotkey
- `display_name` (string or null): 1 to 32 printable characters (no control or zero-width characters), stored NFKC normalized without surrounding whitespace, and not held by another account in any letter case; `null` clears the name
- `network` (string): `finney` or `test`, this validator's network
- `nonce`, `timestamp`, `signature`, `version`: as for the other [signed coldkey requests](#signed-coldkey-requests); the signature covers the action `set_display_name`

The stored name is the account's `display_name`, in the checkpoint's miner accounts and in the [miner dashboard](#miner-dashboard) account. A 400 with `successfully_processed: false` and the reason in `error_message`: the request reached a validator other than the mothership, the hotkey has no account, or another account holds the name. A 403 is a coldkey that does not own the hotkey (or the subaccount's entity), a 404 a subaccount that does not exist; other validation errors are answered as for the other signed coldkey requests.

## Limit Orders

The limit orders endpoint allows querying a miner's limit and bracket orders with optional status filtering.

### Get Limit Orders

`GET /limit-orders/<minerid>`

Retrieve limit orders for a specific miner. Supports optional filtering by order status.

**Query Parameters:**
- `status` (optional): Comma-separated list of status values to filter by. Valid values: `unfilled`, `filled`, `cancelled`

**Response Format:**

Without `status` parameter - returns a flat list (backward compatible):
```json
[
  {
    "trade_pair": ["BTCUSD", "BTC/USD"],
    "order_type": "OrderType.LONG",
    "processed_ms": 1702345678901,
    "limit_price": 95000.0,
    "price": 0.0,
    "leverage": 0.1,
    "value": null,
    "quantity": null,
    "src": 5,
    "execution_type": "LIMIT",
    "order_uuid": "550e8400-e29b-41d4-a716-446655440000",
    "stop_loss": 90000.0,
    "take_profit": 100000.0
  }
]
```

With `status` parameter - returns orders grouped by status:
```json
{
  "unfilled": [
    {
      "trade_pair": ["BTCUSD", "BTC/USD"],
      "order_type": "OrderType.LONG",
      "processed_ms": 1702345678901,
      "limit_price": 95000.0,
      "price": 0.0,
      "leverage": 0.1,
      "value": null,
      "quantity": null,
      "src": 5,
      "execution_type": "LIMIT",
      "order_uuid": "550e8400-e29b-41d4-a716-446655440000",
      "stop_loss": 90000.0,
      "take_profit": 100000.0
    }
  ],
  "filled": [],
  "cancelled": []
}
```

**Examples:**

```bash
# Get all unfilled limit orders (default behavior)
curl -H "Authorization: Bearer YOUR_API_KEY" \
     http://localhost:48888/limit-orders/5GhDr...

# Get only unfilled orders (grouped response)
curl -H "Authorization: Bearer YOUR_API_KEY" \
     "http://localhost:48888/limit-orders/5GhDr...?status=unfilled"

# Get filled and cancelled orders
curl -H "Authorization: Bearer YOUR_API_KEY" \
     "http://localhost:48888/limit-orders/5GhDr...?status=filled,cancelled"

# Get all order statuses
curl -H "Authorization: Bearer YOUR_API_KEY" \
     "http://localhost:48888/limit-orders/5GhDr...?status=unfilled,filled,cancelled"
```

**Response Fields:**
- `trade_pair`: Array of [trade_pair_id, display_name]
- `order_type`: Order direction (LONG, SHORT)
- `processed_ms`: Timestamp when order was created/processed
- `limit_price`: Target price for limit orders (null for bracket orders)
- `price`: Fill price (0 if unfilled)
- `leverage`: Position leverage
- `value`: Order value in USD (if specified)
- `quantity`: Order quantity (if specified)
- `src`: Order source enum (5=LIMIT_UNFILLED, 6=LIMIT_FILLED, 7=LIMIT_CANCELLED, 8=BRACKET_UNFILLED, 9=BRACKET_FILLED, 10=BRACKET_CANCELLED)
- `execution_type`: LIMIT or BRACKET
- `order_uuid`: Unique order identifier
- `stop_loss`: Stop-loss price (for bracket orders or limit orders with SL/TP)
- `take_profit`: Take-profit price (for bracket orders or limit orders with SL/TP)

**Error Responses:**

```json
// Invalid status value
{
  "error": "Invalid status values: {'invalid'}. Valid values are: unfilled, filled, cancelled"
}

// No orders found
{
  "error": "No limit orders found for miner 5GhDr..."
}
```

## All Orders (Unified)

The orders endpoint provides a unified view of all orders for a miner, combining unfilled/cancelled limit orders with filled orders from positions.

**Access Requirements:**
- A **tier 100 API key**, an entity's key for its own hotkey and subaccounts, or a hotkey signature (see [Reading One Hotkey's Data](#reading-one-hotkeys-data))

### Get All Orders

`GET /orders/<minerid>`

Retrieve all orders for a specific miner, grouped by status. This endpoint combines:
- **Unfilled/Cancelled**: Limit and bracket orders from the LimitOrderManager (same source as `/limit-orders`)
- **Filled**: Orders extracted from the miner's positions

**Query Parameters:**
- `status` (optional): Comma-separated list of status values to filter by. Valid values: `unfilled`, `filled`, `cancelled`. Defaults to all three if not specified.

**Response Format:**

Orders are always grouped by status:
```json
{
  "unfilled": [
    {
      "trade_pair_id": "BTCUSD",
      "trade_pair": ["BTCUSD", "BTC/USD"],
      "order_type": "LONG",
      "processed_ms": 1702345678901,
      "limit_price": 95000.0,
      "price": 0.0,
      "leverage": 0.1,
      "value": null,
      "quantity": null,
      "src": 5,
      "execution_type": "LIMIT",
      "order_uuid": "550e8400-e29b-41d4-a716-446655440000",
      "stop_loss": 90000.0,
      "take_profit": 100000.0
    }
  ],
  "filled": [
    {
      "trade_pair_id": "ETHUSD",
      "trade_pair": ["ETHUSD", "ETH/USD"],
      "order_type": "SHORT",
      "processed_ms": 1702345600000,
      "price": 2500.50,
      "leverage": -0.2,
      "value": 5000.0,
      "quantity": 2.0,
      "src": 0,
      "execution_type": "MARKET",
      "order_uuid": "660e8400-e29b-41d4-a716-446655440001",
      "bid": 2500.40,
      "ask": 2500.60,
      "slippage": 0.0001,
      "quote_usd_rate": 1.0,
      "usd_base_rate": 0.0004,
      "stop_loss": null,
      "take_profit": null
    }
  ],
  "cancelled": []
}
```

**Examples:**

```bash
# Get all orders (unfilled, filled, and cancelled)
curl -H "Authorization: Bearer YOUR_API_KEY" \
     http://localhost:48888/orders/5GhDr...

# Get only filled orders
curl -H "Authorization: Bearer YOUR_API_KEY" \
     "http://localhost:48888/orders/5GhDr...?status=filled"

# Get unfilled and cancelled orders
curl -H "Authorization: Bearer YOUR_API_KEY" \
     "http://localhost:48888/orders/5GhDr...?status=unfilled,cancelled"
```

**Response Fields:**

Common fields across all statuses:
- `trade_pair_id`: Trade pair identifier (e.g., "BTCUSD")
- `trade_pair`: Array of [trade_pair_id, display_name]
- `order_type`: Order direction (LONG, SHORT, FLAT)
- `processed_ms`: Timestamp when order was created/filled
- `leverage`: Position leverage
- `value`: Order value in USD (if specified)
- `quantity`: Order quantity (if specified)
- `src`: Order source enum
- `execution_type`: MARKET, LIMIT, or BRACKET
- `order_uuid`: Unique order identifier
- `stop_loss`: Stop-loss price (if set)
- `take_profit`: Take-profit price (if set)

Additional fields for filled orders:
- `price`: Fill price
- `bid`: Bid price at execution time
- `ask`: Ask price at execution time
- `slippage`: Slippage amount
- `quote_usd_rate`: Quote currency to USD conversion rate
- `usd_base_rate`: USD to base currency conversion rate

Additional fields for unfilled orders:
- `limit_price`: Target price for limit orders

**Error Responses:**

```json
// Insufficient tier access
{
  "error": "Your API key does not have access to tier 100 data"
}

// Invalid status value
{
  "error": "Invalid status values: {'invalid'}. Valid values are: unfilled, filled, cancelled"
}

// No orders found
{
  "error": "No orders found for miner 5GhDr..."
}
```

## Entity Management

The entity management endpoints enable entity miners to register, create subaccounts, and manage trading under a hierarchical account structure. Entity miners can operate multiple subaccounts (each with its own synthetic hotkey) for diversified trading strategies.

**Access Requirements:**
- All entity management endpoints require **tier 200 API access**
- Standard API keys (tier 0-100) will receive a 403 Forbidden response
- `POST /entity/register`, `POST /request-api-key`, `POST /entity/create-subaccount` and `POST /entity/set-endpoint` take a coldkey signature instead of an API key (see [Signed Coldkey Requests](#signed-coldkey-requests))
- An entity's own key reads only its entity and subaccounts on the read endpoints (`GET /entity/<entity_hotkey>`, the subaccount dashboards and `/subaccounts/<synthetic_hotkey>/limits`, as on every [one-hotkey endpoint](#reading-one-hotkeys-data)), and a permissionless entity miner's its traders too; the entity hotkey's signature is accepted there too

### Key Concepts

**Entity Miner:** A parent account that can create and manage multiple subaccounts. Entity miners register with a unique hotkey (VANTA_ENTITY_HOTKEY).

**Subaccount:** A trading account under an entity with its own synthetic hotkey. Each subaccount can place orders independently and has separate performance tracking.

**Synthetic Hotkey:** A generated identifier for subaccounts following the format `{entity_hotkey}_{subaccount_id}` (e.g., `5GhDr3xy...abc_0`). Synthetic hotkeys are used for all trading operations.

### Register Entity

`POST /entity/register`

Register a new entity, or add a role to a registered entity. An entity registers as an entity miner (`entity_miner`: creates and manages subaccounts), as a permissionless entity miner (`permissionless_entity_miner`: relays orders its traders sign with their own hotkeys, see [entity_miner.md](entity_miner.md#permissionless-entity-miners)), or both. Each role costs a 1,000 Theta registration fee, slashed from the entity's collateral. Processed by the mothership only.

**Authentication:** Coldkey and hotkey signatures (no API key required), see [Signed Coldkey Requests](#signed-coldkey-requests).

**Request Body:**
```json
{
  "entity_coldkey": "<coldkey_ss58>",
  "entity_hotkey": "<hotkey_ss58>",
  "role": "permissionless_entity_miner",
  "pem_take": 0.2,
  "network": "finney",
  "nonce": "a-single-use-string",
  "timestamp": 1795000000000,
  "signature": "<coldkey_signature>",
  "hotkey_signature": "<hotkey_signature>",
  "version": "3.6.0"
}
```

**Parameters:**
- `entity_coldkey` (string, required): The coldkey that owns `entity_hotkey` on chain
- `entity_hotkey` (string, required): The entity's hotkey SS58 address
- `role` (string, required): `entity_miner` or `permissionless_entity_miner`
- `pem_take` (float): The permissionless entity miner's profit share, from `ValiConfig.PEM_MIN_TAKE` (0.2) to `ValiConfig.PEM_MAX_TAKE` (1.0), both included; outside that range a 400, before the signature check. Required for `permissionless_entity_miner`, refused for `entity_miner`
- `network` (string, required): the network the request is for, `finney` (mainnet) or `test` (testnet). It must be the validator's own, so a body signed for one network can't be used on the other (400 otherwise). vanta-cli signs its `--network`
- `nonce` (string, required) and `timestamp` (int, ms, required): single use within a 5-minute window, so every request is freshly signed. A request signed before the server last started is refused (401), since the nonces used before a restart are not kept
- `signature` (string, required): The coldkey's signature, hex without `0x`, over the sorted JSON (Python's `json.dumps(fields, sort_keys=True)`) of `action` (`"entity_register"`, signed but not sent), `entity_coldkey`, `entity_hotkey`, `network`, `nonce`, `role`, `timestamp`, and `pem_take` when the request carries it
- `hotkey_signature` (string, required): The signature of the same message by the key of `entity_hotkey`, given in its standard SS58 form (prefix 42)
- `version` (string): The vanta-cli version; an outdated one is rejected with a 400

Each coldkey-signed endpoint signs its own `action` (or, for the closes, its own consent field), so no request verifies on another endpoint. A missing field is a 400 asking for the latest vanta-cli; `VANTA_CLI_MINIMUM_VERSION` is unchanged.

**Response:**
```json
{
  "status": "success",
  "message": "Entity registered successfully as permissionless_entity_miner - 1000 theta registration fee slashed",
  "entity_hotkey": "5GhDr3xy...abc",
  "role": "permissionless_entity_miner",
  "api_key": "<token>"
}
```

**Example:**
```bash
curl -X POST http://localhost:48888/entity/register \
  -H "Content-Type: application/json" \
  -d '{
    "entity_coldkey": "5FxY...",
    "entity_hotkey": "5GhDr3xy...abc",
    "role": "entity_miner",
    "network": "finney",
    "nonce": "a-single-use-string",
    "timestamp": 1733300000000,
    "signature": "1234567890abcdef...",
    "hotkey_signature": "abcdef1234567890...",
    "version": "3.6.0"
  }'
```

`vanta entity register` builds and signs this request.

`api_key` is the entity's tier 200 validator API key, the same one [Request Entity API Key](#request-entity-api-key) returns: issued on the first registration and returned again by every later one. If it could not be issued, `api_key` is `null` and `api_key_error` says to request it; the registration stands either way. If the response is lost, do not resend the same request: its nonce is spent, so it is refused with 401 "Nonce already used" whether or not the registration went through. Read the entity with `GET /entity/<entity_hotkey>` to see whether the role was recorded, and get the key with `POST /request-api-key`. A freshly signed retry of a registration that went through answers "already registered as <role>".

A new entity counts toward `ValiConfig.MAX_REGISTERED_ENTITIES` (100) and must not already be a miner. A registered entity adding the other role does not count again. Errors: 400 for a missing field, another network, an invalid `role` or `pem_take`, a role the entity already holds, the entity cap, a hotkey already used as a miner, the `permissionless_entity_miner` role for a hotkey that has been eliminated (validators refuse the orders it relays) or when the eliminations could not be read, insufficient collateral, or a request that reached a validator other than the mothership; 401 for a bad signature, a reused nonce, a timestamp outside the window or a request signed before the server last started; 403 when the coldkey does not own the hotkey.

The registration's roles appear in `GET /entity/<entity_hotkey>` as `roles`, with `pem_take` and `pem_registered_at_ms` for a permissionless entity miner, and `fee_waived_roles` for the roles registered without the fee.

A hotkey on the [entity whitelist](#entity-whitelist-admin) registers its listed roles without the fee and without holding collateral; the response message then reads `registration fee waived (whitelisted)`. Every other check still applies.

### Entity Whitelist (admin)

Hotkeys whose registration fee is waived, for the roles listed, so pre-vetted affiliates can register as permissionless entity miners for free. Kept by the mothership in `validation/entity_whitelist.json` and not broadcast: only the mothership registers entities. Removing or changing an entry does not affect roles already registered. All three endpoints require **tier 500** access.

`GET /admin/entity-whitelist`

```json
{
  "status": "success",
  "whitelist": {
    "5GhDr3xy...abc": {"roles": ["permissionless_entity_miner"], "note": "Acme Exchange", "added_at_ms": 1795000000000}
  }
}
```

`POST /admin/entity-whitelist` adds a hotkey, or replaces its entry:

```json
{
  "hotkey": "5GhDr3xy...abc",
  "roles": ["permissionless_entity_miner"],
  "note": "Acme Exchange"
}
```

- `hotkey` (string, required): The entity hotkey. Not a synthetic subaccount hotkey
- `roles` (list, required): The roles whose fee is waived, `entity_miner` and/or `permissionless_entity_miner`. Only these are waived: a hotkey listed for `permissionless_entity_miner` still pays for `entity_miner`
- `note` (string, optional): Who the affiliate is, at most 256 characters

`DELETE /admin/entity-whitelist/<hotkey>` removes a hotkey (404 if it is not listed).

Errors: 400 for an invalid entry or a request to a validator other than the mothership, 401 without a valid API key, 403 below tier 500.

### Entity Blacklist (admin)

Blacklisted permissionless entity miners. A blacklisted PEM keeps its role, but validators refuse the orders it relays (`relay_deactivated`), traders cannot name it as their referral, its referral and terminal shares are paid to no one (they go to the other miners), and, if it holds no other role, its entity slot is free. Lifting the blacklist restores all of that, including the shares of the weeks it was blacklisted, which are owed to it again. Kept on the entity's record (`pem_blacklisted_at_ms`) and broadcast by the mothership to the other validators, so a lifted blacklist reaches them too. All three endpoints require **tier 500** access and change it only on the mothership.

`GET /admin/entity-blacklist`

```json
{
  "status": "success",
  "blacklist": {
    "5GhDr3xy...abc": {"blacklisted_at_ms": 1795000000000}
  }
}
```

`POST /admin/entity-blacklist` with `{"hotkey": "5GhDr3xy...abc"}` blacklists a permissionless entity miner.

`DELETE /admin/entity-blacklist/<hotkey>` lifts its blacklist (404 if it is not blacklisted). It is refused while every entity slot is taken by others, since the PEM would take one again.

Errors: 400 for a hotkey that is not a permissionless entity miner, one already blacklisted, or a request to a validator other than the mothership; 401 without a valid API key; 403 below tier 500.

### Close Permissionless Entity Miner

`POST /entity/close`

Closes a permissionless entity miner at its own request, for good: validators refuse the orders it relays (`relay_deactivated`), traders cannot name it as their referral, and its referral and terminal shares are paid to no one (they go to the other miners). Its role and record stay; if it holds no other role its entity slot is freed. An entity miner role it also holds, and its subaccounts, are not affected. Processed by the mothership and broadcast to the other validators.

```json
{
  "entity_coldkey": "5HEo565WAy4Dbq3Sv271SAi7syBSofyfhhwRNjFNSM2gP9M2",
  "entity_hotkey": "5GhDr3xy...abc",
  "network": "finney",
  "nonce": "a-single-use-string",
  "timestamp": 1795000000000,
  "signature": "<coldkey_signature>"
}
```

The signature is the entity coldkey's, hex, over the sorted JSON of `close_pem` (`true`), `entity_coldkey`, `entity_hotkey`, `network`, `nonce` and `timestamp`. `close_pem` is signed but not sent, so the signature verifies on no other endpoint. `network` must be this validator's (`finney` or `test`), and the nonce and timestamp make the request single use. Errors: 400 for another network, a hotkey that is not a permissionless entity miner or one already closed; 401 for a bad signature or a spent nonce; 403 when the coldkey does not own the hotkey.

### Request Entity API Key

`POST /request-api-key`

Returns (or creates) the validator API key for a registered entity. This key grants tier 200 access and is used to authenticate the entity miner gateway's WebSocket connection. On the [one-hotkey endpoints](#reading-one-hotkeys-data) it reads only the entity's own hotkey and subaccounts. Calling this endpoint multiple times for the same entity hotkey returns the same key (idempotent).

**Authentication:** Coldkey signature (no existing API key required).

**Request Body:**
```json
{
  "entity_coldkey": "<coldkey_ss58>",
  "entity_hotkey": "<hotkey_ss58>",
  "network": "finney",
  "nonce": "a-single-use-string",
  "timestamp": 1795000000000,
  "signature": "<coldkey_signature>"
}
```

The signature is the coldkey's, hex without `0x`, over the sorted JSON of `action` (`"request_api_key"`, signed but not sent), `entity_coldkey`, `entity_hotkey`, `network`, `nonce` and `timestamp` (see [Signed Coldkey Requests](#signed-coldkey-requests)). `network` (`finney` or `test`) must be the validator's own (400 otherwise). `nonce` and `timestamp` are single use within a 5-minute window. A reused nonce, a timestamp outside the window, or a request signed before the server last started is a 401. A missing field is a 400 asking for the latest vanta-cli.

**Response (200):**
```json
{
  "api_key": "<token>"
}
```

**Error Responses:**

| Code | Cause |
|------|-------|
| 400 | Missing or invalid field |
| 401 | Signature verification failed, reused nonce, or timestamp outside the window |
| 403 | Coldkey does not own hotkey |
| 404 | Entity hotkey is not registered |

**Example:**
```bash
curl -X POST http://localhost:48888/request-api-key \
  -H "Content-Type: application/json" \
  -d '{
    "entity_coldkey": "5FxY...",
    "entity_hotkey": "5GhDr3xy...abc",
    "nonce": "a-single-use-string",
    "timestamp": 1733300000000,
    "signature": "1234567890abcdef..."
  }'
```

Store the returned `api_key` as `validator_api_key` in the entity miner's `miner_secrets.json`. This key is typically obtained via `vanta entity apikey` rather than calling this endpoint directly.

### Create Subaccount

`POST /entity/create-subaccount`
`POST /entity/create-hl-subaccount` *(alias — both routes call the same implementation)*

Create a new trading subaccount under an entity. The subaccount receives a unique synthetic hotkey that can be used for order placement. This endpoint handles both standard subaccounts and Hyperliquid-linked subaccounts — the presence of the `hl_address` field in the request body selects the HL path.

**Authentication:** Coldkey signature (no API key required — the request is signed by the entity's coldkey).

**Request Body — Standard subaccount:**
```json
{
  "entity_hotkey": "5GhDr3xy...abc",
  "entity_coldkey": "5FxY...",
  "account_size": 50000,
  "asset_class": "crypto",
  "drawdown_criteria": "trailing",
  "nonce": "a-single-use-string",
  "timestamp": 1733300000000,
  "signature": "1234567890abcdef...",
  "version": "3.3.0"
}
```

**Request Body — Hyperliquid-linked subaccount:**
```json
{
  "entity_hotkey": "5GhDr3xy...abc",
  "entity_coldkey": "5FxY...",
  "account_size": 50000,
  "asset_class": "hl_all",
  "hl_address": "0xabcd1234...ef56",
  "payout_address": "0xAbCd...1234",
  "nonce": "a-single-use-string",
  "timestamp": 1733300000000,
  "signature": "1234567890abcdef...",
  "version": "3.3.0"
}
```

**Parameters:**
- `entity_hotkey` (string, required): The entity's hotkey SS58 address
- `entity_coldkey` (string, required): The entity's coldkey SS58 address
- `account_size` (float, required): Account size in USD. Must be positive.
- `asset_class` (string, required): `"crypto"`, `"forex"`, `"equities"`, or `"commodities"` for standard subaccounts. HL-linked subaccounts (with `hl_address`) use `"hl_all"`.
- `nonce` (string, required) and `timestamp` (int, ms, required): single use (see [Signed Coldkey Requests](#signed-coldkey-requests))
- `signature` (string, required): Coldkey signature over the sorted-JSON of `{action: "create_subaccount", account_size, asset_class, entity_coldkey, entity_hotkey, nonce, timestamp}` (the `action` is signed but not sent), plus `hl_address` and optionally `payout_address` for HL subaccounts, and each of `intraday_drawdown_threshold`, `bucket`, `pro_account_size`, `eod_hwm_threshold`, `drawdown_criteria`, `leverage_tier` and `client_ref` that is sent. An omitted option is left out of the signed payload, not signed as null.
- `collateral_exempt` is not accepted: a request carrying it with any value other than `false` is a 400, and every subaccount created pays its collateral.
- `hl_address` (string, optional): Hyperliquid wallet address (`0x` + 40 hex chars). Presence selects the HL subaccount path.
- `payout_address` (string, optional, HL only): EVM address for USDC payouts (`0x` + 40 hex chars).
- `drawdown_criteria` (string, optional): `"trailing"` (default) or `"static"` — see [Static vs. Trailing Drawdown Rules](#static-vs-trailing-drawdown-rules). Fixed for the life of the subaccount once created. HL-linked subaccounts always get `"trailing"` regardless of what's passed. Instant Funded buckets (`SUBACCOUNT_FUNDED`, `PRO_CHALLENGE_FROM_STANDARD`) accept only `"trailing"` for standard subaccounts.
- `bucket` (string, optional): bucket to create into, `SUBACCOUNT_CHALLENGE` (default), `SUBACCOUNT_FUNDED` (Instant Funded, not eligible for Pro), `PRO_CHALLENGE_FROM_STANDARD` (Instant Funded, eligible for Pro) or `PRO_CHALLENGE_DIRECT` (`ValiConfig.SUBACCOUNT_CREATION_BUCKETS`). HL-linked subaccounts accept only the first two and no `pro_account_size`. See [entity_miner.md](entity_miner.md#instant-funded).
- `pro_account_size` (float): required for pro buckets, rejected otherwise. At least twice `account_size`. Creation also charges the pro promotion fee.
- `eod_hwm_threshold` (float, optional): `0.05` or `0.08`, Instant Funded (`SUBACCOUNT_FUNDED`, `PRO_CHALLENGE_FROM_STANDARD`, including HL-linked `SUBACCOUNT_FUNDED`) only (default `0.08`). Both buckets fix `intraday_drawdown_threshold` at `0.03`. In `PRO_CHALLENGE_FROM_STANDARD` both are dropped for the pro defaults on reaching `PRO_FUNDED`.
- `version` (string, optional): vanta-cli version string for compatibility checking.

Instant Funded subaccounts are always paid at a payout scale of `1.0` (`ValiConfig.GROW_DIRECT_CREATION_PAYOUT_MULTIPLIER`); it is not a request field.

The registration fee is `account_size / CPT`: the standard CPT for the chosen daily loss limit (2,000 at 5%, 3,333.33 at 3%), or for Instant Funded the Instant Funded CPT for the chosen EOD limit (533.33 at 5%, 400 at 8%), halved for accounts of $10,000 or less. A pro bucket also pays the pro promotion fee. See [entity_miner.md](entity_miner.md#registration-fee).

**Response:**
```json
{
  "status": "success",
  "message": "Subaccount 0 created successfully",
  "subaccount": {
    "subaccount_id": 0,
    "subaccount_uuid": "550e8400-e29b-41d4-a716-446655440000",
    "synthetic_hotkey": "5GhDr3xy...abc_0",
    "asset_class": "crypto",
    "account_size": 50000.0,
    "drawdown_criteria": "trailing",
    "status": "active",
    "created_at_ms": 1702345678901,
    "eliminated_at_ms": null
  }
}
```

**Response Fields:**
- `subaccount_id`: Monotonically increasing ID (0, 1, 2, ...)
- `subaccount_uuid`: Unique identifier for the subaccount
- `synthetic_hotkey`: Generated hotkey for trading operations (`{entity_hotkey}_{id}`)
- `asset_class`: Asset class assigned to this subaccount
- `account_size`: USD account size
- `drawdown_criteria`: Drawdown rule set for this subaccount (`"trailing"` or `"static"`), fixed at creation
- `status`: Current status (`"active"`, `"eliminated"`, or `"unknown"`)
- `created_at_ms`: Timestamp when subaccount was created
- `eliminated_at_ms`: Timestamp when eliminated (null if active)

**Important Notes:**
- Subaccount IDs are monotonically increasing and never reused
- The synthetic hotkey must be used for all trading operations
- Entity hotkeys cannot place orders directly (only subaccounts can trade)
- New subaccounts are automatically broadcasted to all validators in the network
- The entity miner gateway (`EntityMinerRestServer`) handles signing and forwarding — end users typically call the miner-side endpoint rather than this one directly

### Update Subaccount Leverage Tier

`POST /entity/subaccount/leverage-tier`

Change a standard subaccount's `leverage_tier` (1 to 3) after creation, see [entity_miner.md](entity_miner.md#leverage-limits). A change that would lower any of the subaccount's current per-pair, class or portfolio limits is rejected while it has open positions; any other change is allowed at any time. Raising never lowers a limit and lowering always does; a subaccount on the pre-tier floor (no stored tier, reported as a negative `tier`) is compared limit by limit. HL-linked and pro subaccounts are rejected.

**Authentication:** Coldkey signature (no API key required). Each signature is single use.

**Request Body:**
```json
{
  "entity_hotkey": "5GhDr3xy...abc",
  "entity_coldkey": "5FxY...",
  "synthetic_hotkey": "5GhDr3xy...abc_0",
  "leverage_tier": 2,
  "nonce": "3f9c1e5a...",
  "timestamp": 1749234567890,
  "signature": "0x...",
  "version": "2.2.1"
}
```

**Parameters:**
- `entity_hotkey` (string, required): The entity's hotkey SS58 address
- `entity_coldkey` (string, required): The entity's coldkey SS58 address
- `synthetic_hotkey` (string, required): The subaccount to change. Must belong to `entity_hotkey`.
- `leverage_tier` (int, required): `1`, `2` or `3`
- `nonce` (string, required): Random string, new for every request. A nonce is accepted once per entity; a repeat is rejected with 401.
- `timestamp` (int, required): Request time in milliseconds. Requests older than 5 minutes, or more than 1 minute in the future, are rejected with 401.
- `signature` (string, required): Coldkey signature over the sorted-JSON of `{entity_coldkey, entity_hotkey, leverage_tier, nonce, synthetic_hotkey, timestamp}`. The signed payload names the subaccount and the tier; each nonce is accepted once within the timestamp window.
- `version` (string, optional): vanta-cli version string for compatibility checking.

**Response:**
```json
{
  "status": "success",
  "message": "leverage_tier updated to 2 for 5GhDr3xy...abc_0",
  "synthetic_hotkey": "5GhDr3xy...abc_0",
  "leverage_tier": 2
}
```

**Errors:**
- `400`: missing or invalid field, or the change was rejected (unknown subaccount, HL-linked, `hl_all` or pro subaccount, subaccount not active, a change that lowers a limit with open positions)
- `401`: invalid signature, reused nonce, or expired timestamp
- `403`: coldkey does not own the hotkey

**Important Notes:**
- The entity miner gateway (`POST /api/update-subaccount-leverage-tier`) builds and signs this request. End users typically call the gateway rather than this endpoint directly.
- The new tier is broadcast to all validators like a subaccount registration.

### Promote Subaccount

`POST /entity/subaccount/promote`

Move one of an entity's subaccounts a step up the pro account track, on the entity's own request.
An entity can also create a subaccount directly into `PRO_CHALLENGE_DIRECT` or
`PRO_CHALLENGE_FROM_STANDARD`, and the network promotes qualifying standard funded subaccounts by itself
(auto-promotion) — see [entity_miner.md](entity_miner.md#account-types).

The target bucket is derived from the subaccount's current one, and only these three hops exist
(`MinerBucket.promotion_target`):

| From | To |
| --- | --- |
| `SUBACCOUNT_CHALLENGE` | `PRO_CHALLENGE_DIRECT` |
| `SUBACCOUNT_FUNDED` | `PRO_CHALLENGE_TRANSITION` |
| `PRO_CHALLENGE_TRANSITION` | `PRO_CHALLENGE_FROM_STANDARD` |

A subaccount in any other bucket is rejected with a 400. One that was promoted automatically can take the
`PRO_CHALLENGE_TRANSITION` hop itself (the next refresh takes it otherwise), on the size the network granted and free of the promotion fee, but a
request that sends a `pro_account_size` for it is rejected with a 400. Every other bucket change on the
network happens organically (the end-of-week promotions, auto-promotion, demotions and eliminations), not
through this endpoint.

Ownership is proven, not asserted: the entity coldkey signs the request, the coldkey must own
`entity_hotkey` on chain, and `synthetic_hotkey` must be one of that hotkey's own subaccounts
(a synthetic hotkey is `<entity_hotkey>_<subaccount_id>`). An entity therefore cannot promote a
subaccount it does not own.

**Authentication:** Tier 200 API key, plus a coldkey signature that is single use.

**Request Body:**
```json
{
  "entity_hotkey": "5GhDr3xy...abc",
  "entity_coldkey": "5FxY...",
  "synthetic_hotkey": "5GhDr3xy...abc_0",
  "pro_account_size": 500000,
  "nonce": "3f9c1e5a...",
  "timestamp": 1749234567890,
  "signature": "0x...",
  "version": "2.2.1"
}
```

**Parameters:**
- `entity_hotkey` (string, required): The entity's hotkey SS58 address
- `entity_coldkey` (string, required): The entity's coldkey SS58 address
- `synthetic_hotkey` (string, required): The subaccount to promote. Must belong to `entity_hotkey`.
- `pro_account_size` (number, conditional): USD size of the pro account. There is no network default.
  When sent it must be a finite positive number no greater than $1,000,000
  (`ValiConfig.MAX_PRO_ACCOUNT_SIZE`) and at least twice the subaccount's standard account size;
  `NaN`, `Infinity`, strings and booleans are rejected with a 400 before the signature is checked or
  the nonce is used, so the same nonce can be retried with a corrected size. The network enforces only
  this range, not the Command Center presets.
  - **Required entering the pro track** (`SUBACCOUNT_CHALLENGE` or `SUBACCOUNT_FUNDED`).
  - **Optional on the hop within the track** (out of `PRO_CHALLENGE_TRANSITION`): a new size replaces
    the recorded one; omitted, the recorded size is kept.
  - For a subaccount created at or after the promotion rules start
    (`ValiConfig.SUBACCOUNT_PROMOTION_RULES_START_MS`), the first size granted fixes its
    `PRO_CHALLENGE_FROM_STANDARD` payout multiplier at 1.3, whatever the size.
- `nonce` (string, required): Random string, new for every request. A nonce is accepted once per entity; a repeat is rejected with 401.
- `timestamp` (int, required): Request time in milliseconds. Requests older than 5 minutes, or more than 1 minute in the future, are rejected with 401.
- `signature` (string, required): Coldkey signature over the sorted-JSON of
  `{entity_coldkey, entity_hotkey, nonce, synthetic_hotkey, timestamp}`, plus `pro_account_size` when
  one is sent. A size omitted is not signed as `null`.
- `version` (string, optional): vanta-cli version string for compatibility checking.

**What a promotion does.** Entering the pro track snapshots the subaccount's existing size, which
becomes its `standard_account_size` and the basis for payouts during the pro challenge, and records
the requested size as `pro_account_size`. The entity is charged the pro promotion fee out of its
collateral once the pro account goes live — the hops into `PRO_CHALLENGE_DIRECT` and
`PRO_CHALLENGE_FROM_STANDARD` — and the request fails if the entity's collateral cannot cover it.
The fee is `pro_account_size / PRO_REG_CPT − standard_account_size / STD_REG_CPT` at the subaccount's
daily loss limit (4,000 and 2,000 at 5%; 6,666.67 and 3,333.33 at 3%), floored at zero, less any
promotion fee already charged — see [entity_miner.md](entity_miner.md#pro-promotion-fee). An Instant Funded
subaccount created into `SUBACCOUNT_FUNDED`, or a Hyperliquid-linked subaccount, cannot be promoted
onto the pro track; a Hyperliquid-linked one already on it moves on.

**Every hop closes out the account; only the two hops onto a pro account wipe it.** A hop switches
accounts when the target bucket changes the account size (`MinerBucket.switches_account`), and
`PRO_CHALLENGE_TRANSITION` does not — it is a pass-through stage on the standard account lasting 1ms
(`ValiConfig.PRO_TRANSITION_DURATION_MS`), which the next challenge-period refresh ends by moving the
subaccount on to `PRO_CHALLENGE_FROM_STANDARD`:

| Hop | Positions | Limit orders | Ledgers |
| --- | --- | --- | --- |
| `SUBACCOUNT_CHALLENGE` → `PRO_CHALLENGE_DIRECT` | force closed | all cancelled | restart on the pro size |
| `SUBACCOUNT_FUNDED` → `PRO_CHALLENGE_TRANSITION` | force closed | all cancelled | **kept** |
| `PRO_CHALLENGE_TRANSITION` → `PRO_CHALLENGE_FROM_STANDARD` | none left open | none left | restart on the pro size |

The two account-switching hops cannot be undone. Entering `PRO_CHALLENGE_TRANSITION` closes every
position and cancels every limit order (`SUBACCOUNT_PROMOTION`) while the subaccount is still in
`SUBACCOUNT_FUNDED`, so the realized PnL is earned there, and keeps its perf and debt ledgers and its
account size.

A rejected promotion changes nothing: an invalid or missing size is a 400 before the subaccount or its
bucket is touched, and a move that fails *after* the sizing is applied rolls the sizing back, so a
subaccount is never left marked pro in a bucket that did not change — which would both leave it trading
the pro size off the pro track and let the next size-less attempt reuse that size instead of demanding one.

**Response:**
```json
{
  "status": "success",
  "message": "5GhDr3xy...abc_0 moved to PRO_CHALLENGE_FROM_STANDARD",
  "synthetic_hotkey": "5GhDr3xy...abc_0",
  "bucket": "PRO_CHALLENGE_FROM_STANDARD",
  "pro_account_size": 500000.0,
  "account_size": 500000.0,
  "payout_scale": null,
  "pro_fee_theta": 75.0,
  "pro_fee_theta_pending": 75.0
}
```

`payout_scale` is the `PRO_CHALLENGE_FROM_STANDARD` payout multiplier fixed on the subaccount (`null` for the default 2.0).

**Errors:**
- `400`: a field or `pro_account_size` is missing or invalid, `synthetic_hotkey` is not a subaccount, or the promotion was rejected (the subaccount's bucket has no promotion target, it is Instant Funded in `SUBACCOUNT_FUNDED` or Hyperliquid-linked and not yet on the pro track, no pro account size to use, or insufficient entity collateral for the promotion fee)
- `401`: missing or invalid API key, invalid signature, reused nonce, or expired timestamp
- `403`: API key below tier 200, coldkey does not own the hotkey, or the subaccount belongs to another entity
- `404`: no such subaccount

**Important Notes:**
- The entity miner gateway (`POST /api/promote`) builds and signs this request. End users typically call the gateway rather than this endpoint directly.

### Set Entity Endpoint

`POST /entity/set-endpoint`

Register the entity miner's public REST gateway URL with the validator. The validator stores this URL and uses it to direct HL address lookups. Called automatically by the entity miner gateway at startup.

**Authentication:** Coldkey signature (no API key required).

**Request Body:**
```json
{
  "entity_hotkey": "5GhDr3xy...abc",
  "entity_coldkey": "5FxY...",
  "endpoint_url": "https://my-gateway.example.com",
  "nonce": "a-single-use-string",
  "timestamp": 1733300000000,
  "signature": "1234567890abcdef..."
}
```

**Parameters:**
- `entity_hotkey` (string, required): The entity's hotkey SS58 address
- `entity_coldkey` (string, required): The entity's coldkey SS58 address
- `endpoint_url` (string, required): Publicly reachable URL of the entity miner gateway; must be a string
- `nonce` (string, required) and `timestamp` (int, ms, required): single use (see [Signed Coldkey Requests](#signed-coldkey-requests))
- `signature` (string, required): Coldkey signature over sorted-JSON of `{action: "set_endpoint", endpoint_url, entity_coldkey, entity_hotkey, nonce, timestamp}` (the `action` is signed but not sent)

**Response:**
```json
{
  "status": "success",
  "message": "Endpoint URL set successfully",
  "entity_hotkey": "5GhDr3xy...abc",
  "endpoint_url": "https://my-gateway.example.com"
}
```

### Get Entity Endpoint

`GET /entity/endpoint`

Look up the registered gateway URL for an entity miner. Resolves by HL address or synthetic hotkey.

**Authentication:** None required. Public endpoint.

**Query Parameters (one required):**
- `hl_address` (string): Hyperliquid wallet address
- `subaccount` (string): Synthetic hotkey (e.g., `5GhDr3xy...abc_0`)

**Response:**
```json
{
  "status": "success",
  "entity_hotkey": "5GhDr3xy...abc",
  "endpoint_url": "https://my-gateway.example.com"
}
```

**Examples:**
```bash
curl "http://localhost:48888/entity/endpoint?hl_address=0xabcd1234..."
curl "http://localhost:48888/entity/endpoint?subaccount=5GhDr3xy...abc_0"
```

### Get Entity Data

`GET /entity/<entity_hotkey>`

Retrieve comprehensive data for a specific entity, including all subaccounts and their status.

**Response:**
```json
{
  "status": "success",
  "entity": {
    "entity_hotkey": "5GhDr3xy...abc",
    "subaccounts": {
      "0": {
        "subaccount_id": 0,
        "subaccount_uuid": "550e8400-e29b-41d4-a716-446655440000",
        "synthetic_hotkey": "5GhDr3xy...abc_0",
        "status": "active",
        "created_at_ms": 1702345678901,
        "eliminated_at_ms": null
      },
      "1": {
        "subaccount_id": 1,
        "subaccount_uuid": "550e8400-e29b-41d4-a716-446655440001",
        "synthetic_hotkey": "5GhDr3xy...abc_1",
        "status": "active",
        "created_at_ms": 1702345688902,
        "eliminated_at_ms": null
      }
    },
    "next_subaccount_id": 2,
    "collateral_amount": 5000.0,
    "max_subaccounts": 10,
    "registered_at_ms": 1702345670000
  }
}
```

**Example:**
```bash
curl -H "Authorization: Bearer YOUR_TIER_200_API_KEY" \
     http://localhost:48888/entity/5GhDr3xy...abc
```

### Get a PEM's Traders

`GET /entity/<entity_hotkey>/traders`

The standard accounts that named this permissionless entity miner as their referral when they opened, closed ones included, newest first. Read as [Get Entity Data](#get-entity-data) is: the PEM's own API key or hotkey signature, or an admin key. 404 for a hotkey that does not hold the `permissionless_entity_miner` role (a closed or blacklisted PEM still holds it).

**Response:**
```json
{
  "status": "success",
  "entity_hotkey": "5GhDr3xy...abc",
  "traders": [
    {
      "hotkey": "5FTrader...xyz",
      "opened_at_ms": 1764547200000,
      "account_size": 10000.0,
      "bucket": "SUBACCOUNT_FUNDED",
      "closed_at_ms": null,
      "closed_reason": null
    }
  ]
}
```

`bucket` is the account's stage now (`null` once it has left the challenge period records); `closed_at_ms` and `closed_reason` are set once the account has closed or been eliminated.

### Get a PEM's Shares

`GET /entity/<entity_hotkey>/splits?from_week=<ms>&to_week=<ms>`

This permissionless entity miner's referral and terminal shares, by week and trader, as the latest weight setting computed them (see [Profit share](entity_miner.md#profit-share)). Weeks are named by their start in ms (Monday 00:00 UTC); `from_week` and `to_week` are optional and inclusive, and weeks come newest first. The figures are recomputed at every weight setting from the traders' payouts, so a week's can change while those do; while the PEM is closed or blacklisted it has none (they are paid to no one), and a lifted blacklist brings them back. `computed_ms` is when they were computed, `null` before this validator's first weight setting. The shares are what the PEM is owed, not what it has received. Read as [Get a PEM's Traders](#get-a-pems-traders); 400 for a bound that is not an integer.

**Response:**
```json
{
  "status": "success",
  "entity_hotkey": "5GhDr3xy...abc",
  "computed_ms": 1765000000000,
  "weeks": [
    {
      "week_start_ms": 1764547200000,
      "week_end_ms": 1765152000000,
      "referral_usd": 190.0,
      "terminal_usd": 4.0,
      "total_usd": 194.0,
      "traders": [
        {"hotkey": "5FTrader...xyz", "gross_usd": 1000.0, "trader_usd": 800.0, "referral_usd": 190.0, "terminal_usd": 4.0}
      ]
    }
  ]
}
```

`gross_usd` is the trader's payout for the week before its miner share and the split, and `trader_usd` what the trader keeps.

**Example:**
```bash
curl -H "Authorization: Bearer YOUR_TIER_200_API_KEY" \
     "http://localhost:48888/entity/5GhDr3xy...abc/splits?from_week=1764547200000"
```

#### By day

`GET /entity/<entity_hotkey>/splits?by=day&from_day=<ms>&to_day=<ms>`

What the PEM received each UTC day against its shares, and whose shares each day paid. A week's shares are owed once it closes and are paid over the weeks after it, so a day's figures are money received that day, not what its traders earned that day. `from_day` is required and `to_day` optional (it defaults to the longest range); both are day starts (00:00 UTC) in ms, inclusive, at most 31 days apart (`ValiConfig.PEM_DAILY_SPLITS_MAX_DAYS`). Days come newest first. A 400 for a bound that is not a day start, a range that is backwards or longer than 31 days, `from_week` or `to_week` with `by=day` (or `from_day` / `to_day` without it), or a `by` other than `week` or `day`.

- `received_usd`: everything the PEM's hotkey received that day, from the emissions ledger.
- `paid_to_shares_usd`: the part counted against its shares, as the weights count it: all of it, or for a hotkey with its own payouts as well (its entity's subaccounts) the part `own_emission_share` leaves to the shares. Receipts beyond what the shares owe are not counted.
- `traders`: whose shares that day paid. Each day pays the oldest week still owed first, from the week after that week closed; within a week, each trader is paid in proportion to what it owes the PEM that week (`referral_usd` + `terminal_usd`). The traders' `total_usd` add up to `paid_to_shares_usd`.
- `final`: true once the emissions ledger has recorded past the day's end. The latest days fill in as the ledger catches up with the chain.

The days are recomputed at every weight setting from the weekly shares, so a day's attribution can move while an unpaid week's figures change. A closed or blacklisted PEM has none, as with the weekly read.

**Response:**
```json
{
  "status": "success",
  "entity_hotkey": "5GhDr3xy...abc",
  "computed_ms": 1765000000000,
  "days": [
    {
      "day_start_ms": 1765152000000,
      "day_end_ms": 1765238400000,
      "final": true,
      "received_usd": 30.5,
      "paid_to_shares_usd": 27.71,
      "traders": [
        {"hotkey": "5FTrader...xyz", "week_start_ms": 1764547200000, "referral_usd": 27.14, "terminal_usd": 0.57,
         "total_usd": 27.71}
      ]
    }
  ]
}
```

**Example:**
```bash
curl -H "Authorization: Bearer YOUR_TIER_200_API_KEY" \
     "http://localhost:48888/entity/5GhDr3xy...abc/splits?by=day&from_day=1765152000000&to_day=1765670400000"
```

### Get All Entities

`GET /entities`

Retrieve all registered entities in the system.

**Authentication:** Tier 200 API key. Below the admin tier (`ValiConfig.ADMIN_API_TIER`, 500), a key whose alias is a registered entity hotkey (an entity's own key) lists only that entity.

**Response:**
```json
{
  "status": "success",
  "entities": {
    "5GhDr3xy...abc": {
      "entity_hotkey": "5GhDr3xy...abc",
      "subaccounts": { /* ... */ },
      "next_subaccount_id": 2,
      "collateral_amount": 5000.0,
      "max_subaccounts": 10,
      "registered_at_ms": 1702345670000
    },
    "5FghJk...xyz": {
      /* ... another entity ... */
    }
  },
  "entity_count": 2,
  "timestamp": 1702345690000
}
```

**Example:**
```bash
curl -H "Authorization: Bearer YOUR_TIER_200_API_KEY" \
     http://localhost:48888/entities
```

### Get Subaccount Dashboard

`GET /entity/subaccount/<synthetic_hotkey>`

Retrieve comprehensive dashboard data for a specific subaccount by aggregating information from multiple systems.

**Aggregated Data Includes:**
- Subaccount info (status, timestamps, entity parent)
- Challenge period status (bucket, start time, progress)
- Drawdown stats (trailing and static rule inputs/thresholds, applicable criteria — synthetic hotkeys only)
- Auto-promotion progress (auto-promotion candidates only)
- Debt ledger data (performance metrics, returns)
- Position data (open positions, leverage, PnL)
- Statistics (cached metrics, scores, rankings)
- Elimination status (if eliminated)

**Response:**
```json
{
  "status": "success",
  "dashboard": {
    "subaccount_info": {
      "synthetic_hotkey": "5GhDr3xy...abc_0",
      "entity_hotkey": "5GhDr3xy...abc",
      "subaccount_id": 0,
      "status": "active",
      "drawdown_criteria": "trailing",
      "created_at_ms": 1702345678901,
      "eliminated_at_ms": null
    },
    "challenge_period": {
      "bucket": "CHALLENGE",
      "start_time_ms": 1702345678901
    },
    // drawdown is only included for synthetic hotkeys and only after the first evaluation cycle
    "drawdown": {
      "current_equity": 1.032,
      "current_balance": 1.018,
      "daily_open_equity": 1.045,
      "daily_open_balance": null,
      "eod_hwm": 1.065,
      "last_eod_equity": 1.050,
      "max_drawdown": 1.0,
      "max_drawdown_since_ms": null,
      "intraday_drawdown_pct": 1.24,
      "eod_drawdown_pct": 1.41,
      "static_drawdown_pct": 0.0,
      "static_eod_drawdown_pct": 0.0,
      "current_return": 0.018,
      "intraday_drawdown_threshold": 0.05,
      "eod_drawdown_threshold": 0.05,
      "static_drawdown_threshold": 0.05,
      "static_eod_drawdown_threshold": 0.05,
      "criteria": "trailing",
      "static_rules_apply": false
    },
    // auto_promotion is null unless the subaccount is an auto-promotion candidate
    "auto_promotion": {
      "on_promotion_rules": true,
      "fast_track_target": 0.03,
      "first_funded_order_ms": 1702000000000,
      "peak_leverage_use": 0.31,
      "peak_risk_score": 0.62,
      "fast_track_held_since_ms": 1702345620000,
      "fast_track_hold_ms": 180000,
      "trading_days": 3,
      "calmar": 0.9,
      "daily_consistency": 0.42,
      "as_of_ms": 1702345680000
    },
    "ledger": {
      "hotkey": "5GhDr3xy...abc_0",
      "total_checkpoints": 2,
      "summary": {
        "cumulative_emissions_alpha": 10.5,
        "cumulative_emissions_tao": 0.05,
        "cumulative_emissions_usd": 25.0,
        "portfolio_return": 1.035,
        "weighted_score": 1.0143,
        "total_fees": -25.0
      },
      "checkpoints": [
        {
          "timestamp_ms": 1702345678901,
          "timestamp_utc": "2023-12-12T08:01:18.901000+00:00",
          "emissions": {
            "chunk_alpha": 10.5,
            "chunk_tao": 0.05,
            "chunk_usd": 25.0,
            "avg_alpha_to_tao_rate": 210.0,
            "avg_tao_to_usd_rate": 500.0,
            "tao_balance_snapshot": 0.05,
            "alpha_balance_snapshot": 10.5
          },
          "performance": {
            "portfolio_return": 1.035,
            "realized_pnl": 350.0,
            "unrealized_pnl": 50.0,
            "spread_fee_loss": -15.0,
            "carry_fee_loss": -10.0,
            "total_fees": -25.0,
            "max_drawdown": 0.985,
            "max_portfolio_value": 1.065,
            "open_ms": 21500000,
            "accum_ms": 21600000,
            "n_updates": 1250
          },
          "penalties": {
            "drawdown": 1.0,
            "risk_profile": 0.98,
            "min_collateral": 1.0,
            "risk_adjusted_performance": 1.0,
            "cumulative": 0.98,
            "challenge_period_status": "CHALLENGE"
          },
          "derived": {
            "return_after_fees": 1.015,
            "weighted_score": 0.9947
          }
        }
      ]
    },
    "positions": {
      "positions": [
        {
          "account_size": 100000.0,
          "average_entry_price": 1877.94680527407,
          "close_ms": 1743202810942,
          "cumulative_entry_value": 9550.0,
          "current_return": 1.0010596467171977,
          "is_closed_position": true,
          "miner_hotkey": "5GhDr3xy...abc_0",
          "net_leverage": 0.0,
          "net_quantity": 0.0,
          "net_value": 0.0,
          "open_ms": 1743152426534,
          "orders": [
            {
              "ask": 0.0,
              "bid": 0.0,
              "execution_type": "MARKET",
              "leverage": 0.025,
              "limit_price": null,
              "order_type": "LONG",
              "order_uuid": "4dcad73e-f120-4dda-aa7b-1471426cccc3",
              "price": 1905.82,
              "price_sources": [],
              "processed_ms": 1743152426534,
              "quantity": 1.3117713110367193,
              "quote_usd_rate": 1.0,
              "slippage": 0.0,
              "src": 0,
              "stop_loss": null,
              "take_profit": null,
              "usd_base_rate": 0.0005247085244146877,
              "value": 2500.0
            }
          ],
          "position_type": "LONG",
          "position_uuid": "4dcad73e-f120-4dda-aa7b-1471426cccc3",
          "realized_pnl": 105.96467171976529,
          "return_at_close": 1.000855671087971,
          "trade_pair": [
            "ETHUSD",
            "ETH/USD",
            0.003,
            0.01,
            0.5
          ],
          "unrealized_pnl": 0.0
        }
      ],
      "thirty_day_returns": 1.028,
      "all_time_returns": 1.035,
      "n_positions": 2,
      "percentage_profitable": 0.65,
      "total_leverage": 0.0
    },
    "statistics": {
      "hotkey": "5GhDr3xy...abc_0",
      "challengeperiod": {
        "bucket": "CHALLENGE",
        "start_time_ms": 1702345678901,
        "returns": 0.035,
        "drawdown": 0.015,
        "days_elapsed": 15,
        "pass_threshold_returns": 0.03,
        "pass_threshold_drawdown": 0.06
      },
      "scores": {
        "crypto": {
          "omega_score": {
            "value": 0.8542,
            "rank": 12,
            "percentile": 92.5,
            "overall_contribution": 0.0
          },
          "sharpe_score": {
            ...
          },
          "sortino_score": {
            ...
          },
          "calmar_score": {
            ...
          },
          "return_score": {
            ...
          }
        }
      },
      "augmented_scores": {
        "crypto": {
          "omega_score": {
            "value": 0.8765,
            "rank": 10,
            "percentile": 94.2,
            "overall_contribution": 0.0
          },
          "sharpe_score": {
            ...
          },
          "sortino_score": {
            ...
          },
          "calmar_score": {
            ...
          },
          "return_score": {
            ...
          }
        }
      },
      "daily_returns": [
        {
          "date": "2023-12-01",
          "value": 1.2
        }
      ],
      "volatility": {
        "annual": 0.185,
        "annual_downside": 0.092
      },
      "drawdowns": {
        "instantaneous_max_drawdown": 0.015,
        "daily_max_drawdown": 0.012
      },
      "plagiarism": 0.0,
      "engagement": {
        "n_checkpoints": 120,
        "n_positions": 45,
        "position_duration": 86400000,
        "checkpoint_durations": [21600000, 21600000, 21600000],
        "minimum_days_boolean": true
      },
      "risk_profile": {
        "risk_profile_score": 0.85,
        "risk_profile_penalty": 0.98
      },
      "asset_class_performance": {
        "crypto": {
          "score": 0.0425,
          "rank": 8,
          "percentile": 95.5
        }
      },
      "pnl_info": {
        "raw_pnl": {
          "value": 3500.0,
          "rank": 9,
          "percentile": 94.8
        }
      },
      "account_size_info": {
        "account_size_statistics": {
          "value": 50000.0,
          "rank": 15,
          "percentile": 88.5
        },
        "account_sizes": [
          {
            "account_size": 50000.0,
            "timestamp_ms": 1702345678901
          }
        ]
      },
      "penalties": {
        "drawdown_threshold": 1.0,
        "risk_profile": 1.0,
        "total": 1.0
      },
      "weight": {
        "value": 0.035,
        "rank": 11,
        "percentile": 93.2
      }
    },
    "elimination": null
  },
  "timestamp": 1702345690000
}
```

**Example:**
```bash
curl -H "Authorization: Bearer YOUR_TIER_200_API_KEY" \
     http://localhost:48888/entity/subaccount/5GhDr3xy...abc_0
```

**Response Field Descriptions:**

**Subaccount Info:**
- `synthetic_hotkey`: The subaccount's synthetic hotkey ({entity_hotkey}_{subaccount_id})
- `entity_hotkey`: The parent entity's hotkey
- `subaccount_id`: Monotonically increasing subaccount ID
- `status`: Current status ("active", "eliminated", or "unknown")
- `created_at_ms`: Timestamp when subaccount was created
- `eliminated_at_ms`: Timestamp when eliminated (null if active)

**Challenge Period:**
- `bucket`: Challenge period bucket ("CHALLENGE", "MAINCOMP", "PLAGIARISM", etc.)
- `start_time_ms`: Timestamp when challenge period started

**Ledger (DebtLedger):**
- `hotkey`: The synthetic hotkey for the subaccount
- `total_checkpoints`: Total number of checkpoints in the ledger
- `summary`: Aggregated summary statistics
  - `cumulative_emissions_alpha`: Total alpha emissions across all checkpoints
  - `cumulative_emissions_tao`: Total TAO emissions across all checkpoints
  - `cumulative_emissions_usd`: Total USD value of emissions across all checkpoints
  - `portfolio_return`: Current portfolio return multiplier (1.0 = break-even, 1.035 = 3.5% gain)
  - `weighted_score`: Current weighted score (return × penalties)
  - `total_fees`: Total fees from latest checkpoint
- `checkpoints`: Array of performance snapshots over time
  - `timestamp_ms`: Checkpoint timestamp in milliseconds
  - `timestamp_utc`: Checkpoint timestamp in UTC ISO format
  - `emissions`: Chunk emissions data (not cumulative)
    - `chunk_alpha`: Alpha earned in this checkpoint period
    - `chunk_tao`: TAO earned in this checkpoint period
    - `chunk_usd`: USD value earned in this checkpoint period
    - `avg_alpha_to_tao_rate`: Average alpha-to-TAO conversion rate
    - `avg_tao_to_usd_rate`: Average TAO/USD price
    - `tao_balance_snapshot`: TAO balance at checkpoint end
    - `alpha_balance_snapshot`: Alpha balance at checkpoint end
  - `performance`: Performance metrics for this checkpoint
    - `portfolio_return`: Portfolio return multiplier (1.0 = break-even)
    - `realized_pnl`: Net realized profit/loss during this checkpoint
    - `unrealized_pnl`: Net unrealized profit/loss during this checkpoint
    - `cumulative_fees_usd`: Running total of all fees paid (carry, Hyperliquid funding, equities borrow/margin, spread/transaction) up to this checkpoint
    - `max_drawdown`: Worst loss from peak (0.985 = 1.5% drawdown)
    - `max_portfolio_value`: Best portfolio value achieved
    - `open_ms`: Time with open positions (milliseconds)
    - `accum_ms`: Duration of this checkpoint period (milliseconds)
    - `n_updates`: Number of performance updates in this period
  - `penalties`: Penalty multipliers applied
    - `drawdown`: Drawdown threshold penalty multiplier
    - `risk_profile`: Risk profile penalty multiplier
    - `min_collateral`: Minimum collateral penalty multiplier
    - `risk_adjusted_performance`: Risk-adjusted performance penalty multiplier
    - `cumulative`: Combined penalty multiplier (product of all penalties)
    - `challenge_period_status`: Challenge period status for this checkpoint
  - `derived`: Derived/computed fields
    - `return_after_fees`: Portfolio return after deducting all fees
    - `weighted_score`: Final score after applying all penalties

**Positions:**
- `positions`: Array of trading positions (open and recently closed)
  - `position_uuid`: Unique identifier for this position
  - `miner_hotkey`: Subaccount's synthetic hotkey
  - `position_type`: LONG, SHORT, or FLAT
  - `is_closed_position`: Whether position is closed (false = still open)
  - `trade_pair`: [symbol, display_name, spread_fee_rate, min_leverage, max_leverage]
  - `open_ms`: When position was opened (timestamp)
  - `close_ms`: When position was closed (0 if still open)
  - `net_leverage`: Current leverage (positive = LONG, negative = SHORT, 0 = FLAT)
  - `average_entry_price`: Average price across all entries
  - `current_return`: Current return multiplier (1.0235 = 2.35% gain)
  - `return_at_close`: Final return when position closes
  - `realized_pnl`: Net realized profit/loss for this position
  - `unrealized_pnl`: Net unrealized profit/loss for this position
  - `orders`: Array of orders within this position
    - `order_uuid`: Unique identifier for this order
    - `order_type`: LONG, SHORT, or FLAT
    - `leverage`: Leverage applied to this order
    - `price`: Execution price
    - `bid`: Bid price at execution time
    - `ask`: Ask price at execution time
    - `processed_ms`: When order was processed
    - `price_sources`: Price data sources used for execution
    - `src`: 0 = miner order, 1 = auto-flatten (elimination), 2 = auto-flatten (pair deprecation)
- `thirty_day_returns`: Return multiplier over the last 30 days
- `all_time_returns`: Return multiplier across all positions
- `n_positions`: Total number of positions (open + closed in last 30 days)
- `percentage_profitable`: Percentage of closed positions that were profitable (0-1)
- `total_leverage`: Sum of net leverage across all open positions

**Statistics:**
- `hotkey`: The synthetic hotkey
- `challengeperiod`: Detailed challenge period progress (if applicable)
  - `bucket`: Current bucket (CHALLENGE/MAINCOMP/PLAGIARISM/UNKNOWN)
  - `start_time_ms`: Timestamp when miner entered challenge period
  - `returns`: Current returns during challenge period (e.g., 0.035 = 3.5%)
  - `drawdown`: Current drawdown during challenge period (e.g., 0.015 = 1.5%)
  - `days_elapsed`: Days spent in challenge period
  - `pass_threshold_returns`: Required returns to pass (e.g., 0.03 = 3%)
  - `pass_threshold_drawdown`: Maximum allowed drawdown (e.g., 0.06 = 6%)
- `scores`: Individual metric scores with rankings
  - `omega_score`, `sharpe_score`, `sortino_score`, `calmar_score`, `return_score`: Performance metrics
    - `value`: Calculated metric value
    - `rank`: Rank among all miners (lower is better, 1 = best)
    - `percentile`: Percentile ranking (higher is better, 100 = best)
    - `overall_contribution`: Weight in combined score (0-1, sum = 1.0)
- `augmented_scores`: Augmented scores (implementation-specific)
- `daily_returns`: Array of daily return data
- `volatility`: Volatility metrics
- `drawdowns`: Drawdown metrics
- `plagiarism`: Plagiarism score (0.0 = no plagiarism detected)
- `engagement`: Engagement metrics
- `risk_profile`: Risk profile analysis
- `asset_class_performance`: Performance by asset class
- `pnl_info`: Detailed PnL information
- `account_size_info`: Account size information
- `penalties`: Penalty breakdown
  - `drawdown_threshold`: Drawdown threshold penalty
  - `risk_profile`: Risk profile penalty
  - `total`: Total penalty multiplier
- `weight`: Weight assignment for this subaccount
  - `value`: Actual weight value
  - `rank`: Rank among all miners
  - `percentile`: Percentile ranking

**Auto-promotion:**
- `null` unless the subaccount is an auto-promotion candidate
- Object with the fields described under [Auto-promotion Progress](#auto-promotion-progress) if it is one

**Elimination:**
- `null` if subaccount is active
- Object with elimination details if eliminated:
  - `hotkey`: The eliminated hotkey
  - `reason`: Elimination reason (LIQUIDATED, PLAGIARISM, etc.)
  - `elimination_initiated_time_ms`: When elimination occurred
  - `dd`: Drawdown at elimination (if applicable)
  - `price_info`: Price information at elimination (optional)
  - `return_info`: Return information at elimination (optional)

**Use Cases:**
- Frontend dashboards for displaying subaccount performance
- Real-time monitoring of subaccount trading activity
- Challenge period progress tracking
- Position and risk management

### Get Subaccount Dashboard (version 2)

`GET /v2/entity/subaccount/<synthetic_hotkey>`

Retrieve comprehensive dashboard data for a specific subaccount by aggregating information from multiple systems.

**Aggregated Data Includes:**
- Subaccount info (status, timestamps, entity parent)
- Challenge period status (bucket, start time, progress)
- Drawdown stats (trailing and static rule inputs/thresholds, applicable criteria — synthetic hotkeys only)
- Auto-promotion progress (auto-promotion candidates only)
- Debt ledger data (performance metrics, returns)
- Position data (open positions, leverage, PnL)
- Statistics (daily returns)
- Elimination status (if eliminated)

**Parameters:**
- `positions_time_ms` (int): Only include positions after this timestamp (milliseconds, exclusive)
- `limit_orders_time_ms` (int): Only include limit orders after this timestamp (milliseconds, exclusive)
- `checkpoints_time_ms` (int): Only include ledger checkpoints after this timestamp (milliseconds, exclusive)
- `daily_returns_time_ms` (int): Only include daily returns after this timestamp (milliseconds, exclusive)

**Example:**
```bash
curl -H "Authorization: Bearer YOUR_TIER_200_API_KEY" \
     http://localhost:48888/entity/subaccount/5GhDr3xy...abc_123?positions_time_ms=1770027342742
```

**Response:**
```json
{
  "status": "success",
  "dashboard": {
    "subaccount_info": {
      "synthetic_hotkey": "5GhDr3xy...abc_123",
      "subaccount_uuid": "abc...789",
      "asset_class": "crypto",
      "account_size": 100000.0,
      "standard_account_size": null,
      "pro_account_size": null,
      "payout_scale": null,
      "account_type": "standard",
      "drawdown_criteria": "static",
      "status": "active",
      "created_at_ms": 1770657674533,
      "eliminated_at_ms": null
    },
    "challenge_period": {
      "bucket": "CHALLENGE",
      "start_time_ms": 1702345678901
    },
    // drawdown is only included for synthetic hotkeys and only after the first evaluation cycle
    "drawdown": {
      "current_equity": 1.032,
      "current_balance": 0.968,
      "daily_open_equity": 1.045,
      "daily_open_balance": null,
      "eod_hwm": 1.065,
      "last_eod_equity": 1.050,
      "max_drawdown": 1.0,
      "max_drawdown_since_ms": null,
      "intraday_drawdown_pct": 1.24,
      "eod_drawdown_pct": 1.41,
      "static_drawdown_pct": 3.2,
      "static_eod_drawdown_pct": 0.0,
      "current_return": -0.032,
      "intraday_drawdown_threshold": 0.05,
      "eod_drawdown_threshold": 0.05,
      "static_drawdown_threshold": 0.05,
      "static_eod_drawdown_threshold": 0.05,
      "criteria": "static",
      "static_rules_apply": true
    },
    // auto_promotion is only included if the subaccount is an auto-promotion candidate
    "auto_promotion": {
      "on_promotion_rules": true,
      "fast_track_target": 0.03,
      "first_funded_order_ms": 1702000000000,
      "peak_leverage_use": 0.31,
      "peak_risk_score": 0.62,
      "fast_track_held_since_ms": 1702345620000,
      "fast_track_hold_ms": 180000,
      "trading_days": 3,
      "calmar": 0.9,
      "daily_consistency": 0.42,
      "as_of_ms": 1702345680000
    },
    // elimination is only included if the subaccount is eliminated
    "elimination": {
      "elimination_initiated_time_ms": 1771893304364,
      "reason": "FAILED_CHALLENGE_PERIOD_STATIC_DRAWDOWN",
      "dd": 99.99929388128832
    },
    "account_size_data": {
      "account_size": 100000,
      "total_realized_pnl": -580.4117834499989,
      "capital_used": 0.0,
      "balance": 98339.3684339573,
      "buying_power": 122924.21054244661,
      "max_return": 1.0,
      // The highest share of its leverage limits the account has used after a fill or a fee since it was last reset
      "peak_leverage_use": 0.0,
      // The highest risk leverage after an opening fill since it was last reset: entry value at each pair's risk weight, over the balance
      "peak_risk_leverage": 0.0,
      // Which leverage curve this account trades and where it sits on it. `leverage_tier` is the
      // *standard* tier and is null for pro accounts, so size against `tier` + `tier_curve`
      // instead, pairing them with the matching table in GET /trade-pairs. A negative `tier` is a
      // subaccount with no stored leverage_tier; /trade-pairs carries its rows under that key too.
      "is_pro": false,
      "tier_curve": "standard",
      "tier": 1,
      "portfolio_multiplier": 15.0,
      // Raw gross [long, short] USD per correlation group. Pro accounts only; see
      // `correlated_exposures` below for the same data with limits and remaining room.
      "correlated_exposure_by_group": {},
      // Pro accounts only. Omitted entirely for non-pro; present with an empty `groups` for a
      // pro account carrying no exposure. Caps are per side against `balance`.
      "correlated_exposures": {
        "basis": "gross_per_side",
        "denominator": "balance",
        "balance": 98339.37,
        "groups": {}
      }
    },
    "positions": {
      // positions is only included if there are open positions or closed positions newer
      // than the positions_time_ms query parameter
      "positions": { 
        "7413e788-e000-465a-a37c-da22d7b94acc": { // position_uuid
          "tp": "SOL/USD", // trade_pair
          "t": "FLAT", // position_type
          "o": 1770727691818, // open_ms
          "r": 1.0001031522298502, // current_return
          "nl": 0.1, // net_leverage (if not zero)
          "nv": 1000.0, // net_value in USD, signed (if not zero)
          "nq": 11.926, // net_quantity in lot units, signed (if not zero)
          "ap": 83.88350685527055, // average_entry_price
          "rp": 10.315222985026267, // realized_pnl
          "c": 1770727882140, // close_ms (if closed)
          "rc": 0.9999031315994042, // return_at_close (if closed)
          "fo": { // filled_orders (if filled orders)
            "7413e788-e000-465a-a37c-da22d7b94acc": { // order_uuid
              "t": "LONG", // order_type
              "l": 0.1, // leverage (if not null)
              "q": 119.26058437686345, // quantity (if not null)
              "pr": 83.85, // price (if not zero)
              "v": 10000.0, // value
              "e": "MARKET", // execution_type
              "p": 1770727691818, // processed_ms
              "lp": 83.85, // limit_price (if not null)
              "sl": 78.34, // stop_loss (if not null)
              "tk": 88.42, // take_profit (if not null)
              "bpct": 0.5, // bracket_pct (BRACKET orders only, fraction of open position to close, [0, 1])
              "tsl": {"pct": 0.02}, // trailing_stop (if not null) — {"pct": <trailing_percent>} or {"val": <trailing_value>}
              "sp": 80.00, // stop_price (if STOP_LIMIT)
              "cond": "GTE", // stop_condition (if STOP_LIMIT) — "GTE" or "LTE"
              "s": 0.0001, // slippage (if not null)
              "rp": 10.315222985026267 // realized_pnl of this fill in USD, before fees (only reducing fills have one; the position-level `rp` above is the sum of these)
            }
          },
          "uo": { // unfilled_orders (if unfilled orders)
            "7413e788-e000-465a-a37c-da22d7b94acc": { // order_uuid
              "t": "LONG", // order_type
              "l": 0.1, // leverage (if not null)
              "q": 119.26058437686345, // quantity (if not null)
              "pr": 83.85, // price (if not zero)
              "v": 10000.0, // value
              "e": "MARKET", // execution_type
              "p": 1770727691818, // processed_ms
              "lp": 83.85, // limit_price (if not null)
              "sl": 78.34, // stop_loss (if not null)
              "tk": 88.42, // take_profit (if not null)
              "bpct": 0.5, // bracket_pct (BRACKET orders only, fraction of open position to close, [0, 1])
              "tsl": {"pct": 0.02}, // trailing_stop (if not null) — {"pct": <trailing_percent>} or {"val": <trailing_value>}
              "sp": 80.00, // stop_price (if STOP_LIMIT)
              "cond": "GTE" // stop_condition (if STOP_LIMIT) — "GTE" or "LTE"
            }
          },
          "fh": { // fee_history (if fee history)
            "1770727691818": { // time_ms
              "t": "transaction", // fee_type
              "a": 4.54 // amount
            }
          }
        }
      },
      // all_time_returns is only included if there are closed positions newer than the
      // positions_time_ms query parameter
      "all_time_returns": 1.035,
      "total_leverage": 0.0,
      "positions_time_ms": 1770727691818 // Use as a query parameter in next request
    },
    // limit_orders is only included if any limit orders newer than the limit_order_time_ms
    // query parameter
    "limit_orders": {
      "open_orders": {
        "7413e788-e000-465a-a37c-da22d7b94acc": { // order_uuid
          "tp": "SOL/USD", // trade_pair
          "t": "LONG", // order_type
          "l": 0.1, // leverage (if not null)
          "q": 119.26058437686345, // quantity (if not null)
          "pr": 83.85, // price (if not zero)
          "v": 10000.0, // value
          "e": "MARKET", // execution_type
          "p": 1770727691818, // processed_ms
          "lp": 83.85, // limit_price (if not null)
          "sl": 78.34, // stop_loss (if not null)
          "tk": 88.42, // take_profit (if not null)
          "bpct": 0.5, // bracket_pct (BRACKET orders only, fraction of open position to close, [0, 1])
          "tsl": {"pct": 0.02}, // trailing_stop (if not null) — {"pct": <trailing_percent>} or {"val": <trailing_value>}
          "sp": 80.00, // stop_price (if STOP_LIMIT)
          "cond": "GTE" // stop_condition (if STOP_LIMIT) — "GTE" or "LTE"
        }
      },
      "closed_orders": [
        "7413e788-e000-465a-a37c-da22d7b94acc" // order_uuid
      ],
      "limit_orders_time_ms": 1701388800000, // Use as a query parameter in next request
    },
    "ledger": {
      "checkpoints": {
        "1770768000000": { // timestamp_ms
          "r": -11.400847781869729, // realized_pnl (if not zero)
          "u": 9.2605843763286, // unrealized_pnl (if not zero)
          "m": 1.0001092732205306, // max_portfolio_value
          "s": "CHALLENGE" // challenge_period_status
        }
      },
      "portfolio_return": 2.2204460492503128e-16,
      "checkpoints_time_ms": 1770768000000 // Use as a query parameter in next request
    },
    // statistics is only included if any returns newer than the daily_returns_time_ms
    // query parameter
    "statistics": {
      "daily_returns": { 
        "2023-12-01" : 1.2 // date : value
      },
      "daily_returns_time_ms": 1701388800000 // Use as a query parameter in next request
    }
  },
  "timestamp": 1702345690000
}
```

**Response Field Descriptions:**

**Subaccount Info:**

This is the only guaranteed section of the response. All other sections may be missing if they do not contain new information or the manager that supplies the information is not available.
- `synthetic_hotkey`: The subaccount's synthetic hotkey ({entity_hotkey}_{subaccount_id})
- `subaccount_uuid`: Unique identifier for this subaccount
- `asset_class`: Asset class (crypto, forex, etc.)
- `account_size`: Current account size (in USD)
- `standard_account_size`: Account size on the standard track, snapshotted when the subaccount entered the pro track (null until then)
- `pro_account_size`: Pro account size the admin set when offering the subaccount the pro track, at least the subaccount's standard account size and at most $1,000,000 (null until the subaccount is first offered the pro track)
- `payout_scale`: The `PRO_CHALLENGE_FROM_STANDARD` payout multiplier fixed on the subaccount, which its margin there follows: `1.0` for Instant Funded, the one fixed with the first pro size for a subaccount created at or after the promotion rules start; `null` means `ValiConfig.PRO_TRANSITION_PAYOUT_MULTIPLIER` (2.0)
- `account_type`: `"standard"` or `"pro"`
- `status`: Current status ("active", "eliminated", or "unknown")
- `created_at_ms`: Timestamp when subaccount was created
- `eliminated_at_ms`: Timestamp when eliminated (null if active)

**Challenge Period:**
- `bucket`: Challenge period bucket ("CHALLENGE", "MAINCOMP", "PLAGIARISM", etc.)
- `start_time_ms`: Timestamp when challenge period started

**Drawdown (synthetic hotkeys only):**

Only present after the first challenge period evaluation cycle (~60s after startup). Values match exactly what the evaluation loop computed. All fields below are always computed and present regardless of which rule set applies to this subaccount (see [Static vs. Trailing Drawdown Rules](#static-vs-trailing-drawdown-rules)) — `criteria` indicates which pair of fields actually drives elimination for this subaccount.
- `current_equity`: Portfolio equity at last evaluation: `(balance + unrealized_pnl) / account_size`
- `current_balance`: Portfolio balance at last evaluation, excluding unrealized PnL: `balance / account_size`
- `daily_open_equity`: Equity at today's midnight UTC checkpoint (trailing Rule 1 baseline). Defaults to `1.0` if no midnight checkpoint exists yet.
- `daily_open_balance`: Balance at today's midnight UTC checkpoint, excluding unrealized PnL. Set only for standard subaccounts in `SUBACCOUNT_CHALLENGE`, `SUBACCOUNT_FUNDED` and `PRO_CHALLENGE_TRANSITION` (not HL-linked, not Instant Funded), whose intraday drawdown is measured from it; `null` for every other account.
- `eod_hwm`: Highest end-of-day equity across all midnight checkpoints ever (trailing Rule 2 high water mark). Defaults to `1.0` if no midnight checkpoints exist.
- `last_eod_equity`: Most recent midnight checkpoint equity. Defaults to `1.0` if no midnight checkpoints exist yet.
- `max_drawdown`: Worst `current_equity / eod_hwm` seen at any evaluation, in ratio form (`0.96` is a 4% drawdown); recovering does not raise it. Updated only while the account is an auto-promotion candidate (a standard subaccount in `SUBACCOUNT_FUNDED`, not HL-linked, not Instant Funded). An account that stops being one keeps its last value until its account is reset; one that never was one shows `1.0`.
- `max_drawdown_since_ms`: When `max_drawdown` started being tracked; `null` if it never was. Auto-promotion replays the perf ledger for the time before it.
- `intraday_drawdown_pct`: Percentage drop from `daily_open_balance` (when set, else `daily_open_equity`) to `current_equity`. Positive = drawdown, negative = gain since open. Drives elimination for both `criteria` values — the check is identical, only `intraday_drawdown_threshold` differs.
- `eod_drawdown_pct`: Percentage drop from `eod_hwm` to `last_eod_equity`. `0.0` if no midnight checkpoints exist. Drives elimination only when `criteria` is `"trailing"` (EOD rule).
- `static_drawdown_pct`: Percentage drop from starting balance (`1.0`) to `current_equity` (includes unrealized PnL). Drives elimination when `criteria` is `"static"`.
- `static_eod_drawdown_pct`: Percentage drop from starting balance (`1.0`) to `last_eod_equity`. Retired — no longer drives elimination for any subaccount, kept in the payload for dashboard/API compatibility only.
- `current_return`: `min(current_equity, current_balance) - 1.0` — used for challenge-period promotion, independent of drawdown criteria.
- `intraday_drawdown_threshold`: Elimination threshold for the daily loss rule in force now (e.g. `0.03` = 3%). A daily loss limit chosen at a subaccount's creation applies in every bucket but `PRO_FUNDED`. A standard account has its drawdown tier's limit (3%, 4% or 5%) until the pro buckets and 3% in `PRO_CHALLENGE_FROM_STANDARD`. Otherwise a `"static"` account has a flat 5% before the pro buckets, and every other case takes the bucket's value.
- `eod_drawdown_threshold`: Elimination threshold for the trailing EOD rule (e.g. `0.05` = 5%).
- `static_drawdown_threshold`: Elimination threshold for the static starting-balance rule (`0.05` = 5%; `0.07` or `0.08` for a Medium or High standard account).
- `static_eod_drawdown_threshold`: Retired rule's threshold — no longer enforced, kept for dashboard payload compatibility.
- `criteria`: Which rule set is actually applied for this subaccount — `"trailing"` or `"static"`. Mirrors `subaccount_info.drawdown_criteria`, fixed at creation.
- `static_rules_apply`: Whether the static rules are checked now: `true` for a `"static"` account in any bucket before the pro ones (once eliminated, judged on the bucket it was eliminated in). The pro buckets run the pro rules (daily loss and EOD high-water mark) whatever the criteria.

#### Static vs. Trailing Drawdown Rules

Each subaccount is assigned a `drawdown_criteria` at creation (see [Create Subaccount](#create-subaccount)) that never changes for the life of the subaccount:
- **`"trailing"`** (default): eliminated at intraday drawdown from the day's opening equity, or drawdown from the end-of-day equity high-water mark, reaching the applicable threshold (5% during challenge, 8% once funded — same as regular miners).
- **`"static"`**: eliminated when equity (including unrealized PnL) drops more than 5% below the subaccount's starting balance, or when intraday drawdown from the day's opening equity reaches 5% — the same intraday-drawdown check used for trailing accounts, just with the threshold pinned to a flat 5% instead of the bucket/registration-time lookup. These thresholds do not change between challenge and funded periods. HL-linked subaccounts always use `"trailing"`. A miner on the [standard account track](miner.md#standard-account-track) always runs `"static"`, with its drawdown tier's daily loss limit (3%, 4% or 5%) and drawdown limit from the starting balance (5%, 7% or 8%) in place of the flat 5% until the pro buckets.

Under either rule set, a standard subaccount in `SUBACCOUNT_CHALLENGE`, `SUBACCOUNT_FUNDED` or `PRO_CHALLENGE_TRANSITION` measures its intraday drawdown from the day's opening balance (`daily_open_balance`) instead of the opening equity. HL-linked, Instant Funded and pro accounts keep the opening equity.

Elimination reasons reflect which rule triggered: `FAILED_CHALLENGE_PERIOD_STATIC_DRAWDOWN` / `FAILED_FUNDED_PERIOD_STATIC_DRAWDOWN` for the starting-balance rule. The intraday drawdown rule reuses the same `FAILED_CHALLENGE_PERIOD_INTRADAY_DRAWDOWN` / `FAILED_FUNDED_PERIOD_INTRADAY_DRAWDOWN` reasons for both `"static"` and `"trailing"` subaccounts — check `criteria` to tell which threshold actually applied. `FAILED_*_STATIC_EOD_DRAWDOWN` is retired and no longer produced, but remains a valid value on historical elimination rows.

#### Auto-promotion Progress

`auto_promotion` is where a standard funded account stands on its way to a pro account (see [auto-promotion](entity_miner.md#auto-promotion)). Every value is the one the challenge period decided on at its last refresh (about every 30 seconds), so a client shows them as they are instead of working the rules out again. The section is on every dashboard built for the account: this endpoint, `GET /entity/subaccount/<synthetic_hotkey>`, `GET /miner/<hotkey>` and the websocket dashboard frames.

Only an auto-promotion candidate has it: an account in `SUBACCOUNT_FUNDED` that was created through `SUBACCOUNT_CHALLENGE`, is not HL-linked and has not been auto-promoted before. For any other account the key is left out here, on `GET /miner/<hotkey>` and in the websocket frames, and is `null` on `GET /entity/subaccount/<synthetic_hotkey>`. Between a validator restart and its first challenge period refresh a candidate reads like any other account.

- `on_promotion_rules` (bool): Whether the account is on the promotion rules: a subaccount created at or after the promotion rules start (`ValiConfig.SUBACCOUNT_PROMOTION_RULES_START_MS`), which takes the weekly and leverage fast track targets, or a miner on the standard account track, whose target is set by its risk score instead (see `peak_risk_score`). An account that is not has a 10% target at all times.
- `fast_track_target` (float): The fast track's return in force at `as_of_ms`, as a fraction of the account size (`0.03`, `0.05` or `0.10`). The fast track is met while `drawdown.current_equity - 1` is at or above it.
- `first_funded_order_ms` (int or `null`): The account's first order as a funded account (the first order of its live positions, since the positions before were archived on becoming funded), which the weeks of the target are counted from; `null` when it has none. Sent for every candidate, though only the target of a subaccount on the promotion rules depends on it. Such a subaccount with no such order yet has the 10% target until its first order.
- `peak_leverage_use` (float): `account_size_data.peak_leverage_use` as the refresh read it, which is the value a subaccount's target was decided on. From `0.5` on, a subaccount on the promotion rules has a 3% target in any week; a standard miner's target does not depend on it.
- `peak_risk_score` (float): The account's highest [risk score](miner.md#risk-score) after any opening fill as a funded account: `account_size_data.peak_risk_leverage` as the refresh read it, over the account's daily loss limit. A standard miner's target is 3% once it has reached 2 (`ValiConfig.STANDARD_MINER_FAST_TRACK_RISK_SCORE`), else 5%; a subaccount's target does not depend on it.
- `fast_track_held_since_ms` (int or `null`): Since when the account's equity has been at or above the target on every refresh; `null` when the last refresh found it below. The hold starts over after any refresh below the target, when the target rises at the end of a week, and when the validator restarts.
- `fast_track_hold_ms` (int): How long the equity has to hold (`180000`). The account is promoted on the first refresh at or after `fast_track_held_since_ms + fast_track_hold_ms`, provided the three values below are not `null`.
- `trading_days` (int or `null`), `calmar` (float or `null`), `daily_consistency` (float or `null`): What the steady track is measured on: full days on the funded ledger, all-time Calmar, and return consistency (the best day's share of the total return), each as in the pro challenge. All three are `null` for a candidate that cannot be measured yet, because it has no perf ledger or one whose drawdown cannot be replayed; it is promoted on neither track until it can.
- `as_of_ms` (int): The time of the refresh these values were decided at, on the same clock as `fast_track_held_since_ms`.

After a refresh that could not work these out, a candidate's section carries only `on_promotion_rules` and `as_of_ms` (the time of that refresh) until the next refresh that can. The same two fields, with the time of the last refresh, are all a candidate has when its challenge period state was reset or replaced since that refresh (an elimination reverted, an operator's move back into `SUBACCOUNT_FUNDED`, a state synced from another validator): the rest was decided for the state before and comes back with the next refresh. Read every missing field as unknown, never as a default. A number that is not finite is sent as `null`.

**Elimination:**

This section is only included if the subaccount is eliminated.
  - `elimination_initiated_time_ms`: When elimination occurred
  - `reason`: Elimination reason (LIQUIDATED, PLAGIARISM, etc.)
  - `dd`: Drawdown at elimination (if applicable)

**Positions:**
- `positions`: Dictionary of trading positions
  - `position_uuid`: Unique identifier for this position
  - `trade_pair`: display_name
  - `position_type`: LONG, SHORT, or FLAT
  - `open_ms`: When position was opened (timestamp)
  - `current_return`: Current return multiplier (1.0235 = 2.35% gain)
  - `net_leverage`: Current leverage (positive = LONG, negative = SHORT, 0 = FLAT)
  - `net_value`: Current position value in USD, signed like `net_leverage` (omitted when zero)
  - `net_quantity`: Current position size in the pair's lot unit (`TradePair.lot_size`: forex 100,000 units, XAUUSD 100 oz, XAGUSD 5,000 oz, everything else 1), i.e. the same unit an order's `quantity` is submitted in; signed like `net_leverage` (omitted when zero, or on a legacy position that has not been rebuilt on the quantity system)
  - `average_entry_price`: Average price across all entries
  - `close_ms`: When position was closed (only included if closed)
  - `return_at_close`: Final return when position closes (only included if closed)
  - `realized_pnl`: Net realized profit/loss for this position
  - `filled_orders`: Dictionary of filled orders within this position
    - `order_uuid`: Unique identifier for this order
    - `order_type`: LONG, SHORT, or FLAT
    - `leverage`: Leverage applied to this order
    - `quanity`: Quanity executed
    - `price`: Execution price
    - `value`: Value of order (quantity * price)
    - `execution_type`: MARKET, LIMIT, or BRACKET
    - `processed_ms`: When order was processed
    - `limit_price`: Limit price (if applicable)
    - `stop_loss`: Stop loss price (if applicable)
    - `take_profit`: Take profit price (if applicable)
    - `bracket_pct` (`bpct`): For BRACKET orders, fraction of the open position to close when the bracket triggers, in `[0, 1]` (mutually exclusive with leverage/value/quantity)
    - `trailing_stop`: Trailing stop (if applicable) — `{"pct": <trailing_percent>}` or `{"val": <trailing_value>}`
    - `stop_price`: Trigger price for STOP_LIMIT orders (if applicable)
    - `stop_condition`: Trigger direction for STOP_LIMIT orders — `"GTE"` (trigger when price >= stop_price) or `"LTE"` (trigger when price <= stop_price)
    - `slippage`: Slippage cost applied to this order (if applicable)
  - `unfilled_orders`: Dictionary of unfilled orders within this position
  - `fee_history`: Dictionary of fee events within this position
    - `time_ms`: Timestamp of fee
    - `fee_type`: transaction, carry, or interest
    - `amount`: Amount of fee` 
- `all_time_returns`: Return multiplier across all positions
- `total_leverage`: Sum of net leverage across all open positions
- `positions_time_ms`: Timestamp of last position or order (used as a query parameter in the next request)

**Limit Orders:**
- `open_orders`: Dictionary of untriggered limit orders
  - `order_uuid`: Unique identifier for this order
  - `trade_pair`: display_name
  - `order_type`: LONG, SHORT, or FLAT
  - `leverage`: Leverage applied to this order
  - `quanity`: Quanity executed
  - `price`: Execution price
  - `value`: Value of order (quantity * price)
  - `execution_type`: MARKET, LIMIT, or BRACKET
  - `processed_ms`: When order was processed
  - `limit_price`: Limit price (if applicable)
  - `stop_loss`: Stop loss price (if applicable)
  - `take_profit`: Take profit price (if applicable)
  - `bracket_pct` (`bpct`): For BRACKET orders, fraction of the open position to close when the bracket triggers, in `[0, 1]` (mutually exclusive with leverage/value/quantity)
  - `trailing_stop`: Trailing stop (if applicable) — `{"pct": <trailing_percent>}` or `{"val": <trailing_value>}`
  - `stop_price`: Trigger price for STOP_LIMIT orders (if applicable)
  - `stop_condition`: Trigger direction for STOP_LIMIT orders — `"GTE"` (trigger when price >= stop_price) or `"LTE"` (trigger when price <= stop_price)
- `closed_orders`: Array of closed limit orders
  - `order_uuid` Unique identifier for a closed order
- `limit_orders_time_ms`: Timestamp of last limit order (used as a query parameter in the next request)

**Ledger:**
- `checkpoints`: Array of performance snapshots over time
  - `timestamp_ms`: Checkpoint timestamp in milliseconds
  - `realized_pnl`: Net realized profit/loss during this checkpoint
  - `unrealized_pnl`: Net unrealized profit/loss during this checkpoint
  - `max_portfolio_value`: Best portfolio value achieved
  - `challenge_period_status`: Challenge period status for this checkpoint
- `portfolio_return`: Portfolio return multiplier (1.0 = break-even)
- `checkpoints_time_ms`: Timestamp of last checkpoint (used as a query parameter in the next request)

**Statistics:**
- `daily_returns`: Dictionary of daily return data
  - `date`
  - `value`
- `daily_returns_time_ms`: Timestamp of the last daily return (used as a query parameter in the next request)

**Use Cases:**
- Frontend dashboards for displaying subaccount performance
- Real-time monitoring of subaccount trading activity
- Challenge period progress tracking
- Position and risk management

### Eliminate Subaccount

`POST /entity/subaccount/eliminate`

Manually eliminate a subaccount. This permanently disables trading for the subaccount.

**Authentication:** An admin API key (tier 500, `ValiConfig.ADMIN_API_TIER`) or the API key of the entity that owns the subaccount (tier 200, its alias the entity hotkey, as issued by [`POST /request-api-key`](#request-entity-api-key)). Any other tier 200 key gets `403`.

**Request Body:**
```json
{
  "entity_hotkey": "5GhDr3xy...abc",
  "subaccount_id": 0,
  "reason": "manual_elimination"
}
```

**Response:**
```json
{
  "status": "success",
  "message": "Subaccount 0 eliminated successfully"
}
```

**Parameters:**
- `entity_hotkey` (string, required): The entity's hotkey SS58 address
- `subaccount_id` (int, required): The subaccount ID to eliminate, a non-negative JSON integer (a string is rejected with 400)
- `reason` (string, optional): Reason for elimination, at most 256 characters (default: "manual_elimination")

**Example:**
```bash
curl -X POST http://localhost:48888/entity/subaccount/eliminate \
  -H "Authorization: Bearer YOUR_ENTITY_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "entity_hotkey": "5GhDr3xy...abc",
    "subaccount_id": 0,
    "reason": "manual_elimination"
  }'
```

**Important Notes:**
- Eliminated subaccounts cannot be reactivated
- The subaccount ID will never be reused for this entity
- All open positions for the subaccount are automatically closed (FLAT order)
- Elimination is permanent and cannot be undone

### Calculate Subaccount Payout

`POST /entity/subaccount/payout`

Calculate payout for a subaccount based on debt ledger checkpoints within a specified time range. This endpoint aggregates performance data from the debt ledger to determine earnings over a period.

**Authentication:** Tier 200 API key. An entity's key gets a result only for its own subaccounts and `403` for any other, checked as a [one-hotkey read](#reading-one-hotkeys-data) of the subaccount's synthetic hotkey; admin and other tier 200 keys read any subaccount.

**Request Body:**
```json
{
  "subaccount_uuid": "550e8400-e29b-41d4-a716-446655440000",
  "start_time_ms": 1772409600000,
  "end_time_ms": 1775088000000
}
```

**Response:**
```json
{
  "status": "success",
  "data": {
    "hotkey": "5GhDr3xy...abc_0",
    "total_checkpoints": 10,
    "checkpoints": [...],
    "weekly_settlements": [
      {
        "start_ms": 1772409600000,
        "end_ms": 1773014400000,
        "eow_balance": 130.0,
        "eow_unrealized": -5.0,
        "payout": 125.0,
        "orders": [...]
      }
    ],
    "payout": 125.5
  },
  "timestamp": 1702857600000
}
```

**Parameters:**
- `subaccount_uuid` (string, required): The unique UUID of the subaccount
- `start_time_ms` (int, required): Start timestamp in milliseconds (inclusive). Must be Monday 00:00:00 UTC or `0`
- `end_time_ms` (int, required): End timestamp in milliseconds (inclusive). Must align to a 12-hour boundary

**Example:**
```bash
curl -X POST http://localhost:48888/entity/subaccount/payout \
  -H "Authorization: Bearer YOUR_ENTITY_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "subaccount_uuid": "550e8400-e29b-41d4-a716-446655440000",
    "start_time_ms": 1702252800000,
    "end_time_ms": 1702857600000
  }'
```

**Response Fields:**
- `hotkey`: The synthetic hotkey of the subaccount
- `total_checkpoints`: Total number of debt ledger checkpoints across the subaccount's history
- `checkpoints`: Array of all debt ledger checkpoint data for the subaccount
- `weekly_settlements`: Array of per-week payout breakdowns. Each entry includes:
  - `start_ms`: Monday 00:00:00 UTC start of the week
  - `end_ms`: Monday 00:00:00 UTC end of the week (exclusive)
  - `eow_balance`: Cumulative realized PnL minus fees at end of week
  - `eow_unrealized`: Unrealized PnL at the nearest checkpoint before week end
  - `payout`: `max(0, eow_balance - prev_hwm + min(0, eow_unrealized))` for this week
  - `orders`: Orders with non-zero realized PnL that settled in this week
- `payout`: Sum of weekly payouts for weeks whose `start_ms >= start_time_ms`

**Important Notes:**
- Timestamps must be valid integers and non-negative
- `start_time_ms` must be Monday 00:00:00 UTC or `0`
- `end_time_ms` must align to a 12-hour boundary
- `start_time_ms` must be less than or equal to `end_time_ms`
- Returns 404 if the subaccount is not found, is not in a funded/alpha bucket, or has no orders
- Payout uses a weekly high-water mark (HWM) model: only weeks where balance exceeds the previous HWM contribute to payout

### Entity Trading Workflow

**1. Register as an entity miner** (coldkey-signed, see [Signed Coldkey Requests](#signed-coldkey-requests)):
```bash
curl -X POST http://localhost:48888/entity/register \
  -H "Content-Type: application/json" \
  -d '{"entity_coldkey": "5FxY...", "entity_hotkey": "5GhDr...", "role": "entity_miner", "network": "finney", "nonce": "a-single-use-string", "timestamp": 1733300000000, "signature": "1234567890abcdef...", "hotkey_signature": "abcdef1234567890...", "version": "3.6.0"}'
```

**2. Create subaccounts** (coldkey-signed):
```bash
curl -X POST http://localhost:48888/entity/create-subaccount \
  -H "Content-Type: application/json" \
  -d '{"entity_coldkey": "5FxY...", "entity_hotkey": "5GhDr...", "account_size": 50000.0, "asset_class": "crypto", "nonce": "another-single-use-string", "timestamp": 1733300000000, "signature": "1234567890abcdef..."}'
```

**3. Place orders using synthetic hotkeys:**
- Use the `synthetic_hotkey` (e.g., `5GhDr..._0`) returned from subaccount creation
- Submit orders via the standard Vanta order placement mechanism
- Each subaccount trades independently with its own positions and performance tracking

**4. Monitor performance:**
```bash
# Get dashboard data for a subaccount
curl -H "Authorization: Bearer YOUR_TIER_200_API_KEY" \
     http://localhost:48888/entity/subaccount/5GhDr..._0

# Get all entity data
curl -H "Authorization: Bearer YOUR_TIER_200_API_KEY" \
     http://localhost:48888/entity/5GhDr...
```

### Entity Management with Python

```python
import json, secrets, time
import bittensor as bt
import requests

API_KEY = "YOUR_ENTITY_API_KEY"
BASE_URL = "http://localhost:48888"
HEADERS = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json"
}
wallet = bt.wallet(name="my_wallet", hotkey="my_hotkey")
coldkey, hotkey = wallet.coldkey, wallet.hotkey

def signed(action, fields):
    body = {**fields, "nonce": secrets.token_urlsafe(), "timestamp": int(time.time() * 1000)}
    message = json.dumps({"action": action, **body}, sort_keys=True).encode("utf-8")
    body["signature"] = coldkey.sign(message).hex()
    if action == "entity_register":
        body["hotkey_signature"] = hotkey.sign(message).hex()
        body["version"] = "3.6.0"
    return body

keys = {"entity_coldkey": coldkey.ss58_address, "entity_hotkey": hotkey.ss58_address}

# Register entity
response = requests.post(f"{BASE_URL}/entity/register", json=signed(
    "entity_register", {**keys, "role": "entity_miner", "network": "finney"}))
print(f"Entity registered: {response.json()}")

# Create subaccount
response = requests.post(
    f"{BASE_URL}/entity/create-subaccount",
    json=signed("create_subaccount", {**keys, "account_size": 50000.0, "asset_class": "crypto"})
)
subaccount = response.json()["subaccount"]
synthetic_hotkey = subaccount["synthetic_hotkey"]
print(f"Created subaccount with synthetic hotkey: {synthetic_hotkey}")

# Get entity data
response = requests.get(
    f"{BASE_URL}/entity/5GhDr3xy...abc",
    headers=HEADERS
)
entity_data = response.json()["entity"]
print(f"Entity has {len(entity_data['subaccounts'])} subaccounts")

# Get subaccount dashboard
response = requests.get(
    f"{BASE_URL}/entity/subaccount/{synthetic_hotkey}",
    headers=HEADERS
)
dashboard = response.json()["dashboard"]
print(f"Subaccount status: {dashboard['subaccount_info']['status']}")

# Eliminate subaccount (if needed)
response = requests.post(
    f"{BASE_URL}/entity/subaccount/eliminate",
    headers=HEADERS,
    json={
        "entity_hotkey": "5GhDr3xy...abc",
        "subaccount_id": 0,
        "reason": "poor_performance"
    }
)
print(f"Elimination result: {response.json()}")
```

### Error Responses

All entity endpoints may return the following error responses:

**401 Unauthorized:**
```json
{
  "error": "Unauthorized access"
}
```
Missing or invalid API key, or on a [coldkey-signed request](#signed-coldkey-requests) a bad signature, a reused nonce or a timestamp outside the window.

**403 Forbidden:**
```json
{
  "error": "Your API key does not have access to tier 200 data"
}
```
API key does not have tier 200 access required for entity management, or (`"This API key may only read its own entity and subaccounts"`) an entity's key reading another entity's data, or (`"This API key may only eliminate its own entity's subaccounts"`) a key below the admin tier eliminating a subaccount of an entity other than its own.

**404 Not Found:**
```json
{
  "error": "Entity 5GhDr... not found"
}
```
Requested entity or subaccount does not exist.

**400 Bad Request:**
```json
{
  "error": "Missing required field: entity_hotkey"
}
```
Invalid request format or missing required parameters.

**503 Service Unavailable:**
```json
{
  "error": "Entity management not available"
}
```
Entity management service is not running or unavailable.

## Hyperliquid Trader Endpoints

These endpoints expose data for Hyperliquid-linked subaccounts. **No authentication required** — they are public.

### Get HL Trader Dashboard

`GET /hl-traders/<hl_address>`

Resolve a Hyperliquid wallet address to its synthetic hotkey and return the full subaccount dashboard (same structure as `GET /entity/subaccount/<synthetic_hotkey>` v1 format).

**Authentication:** None required.

**Query Parameters (optional):**
- `positions_time_ms` (int): Only include positions newer than this timestamp (ms)
- `limit_orders_time_ms` (int): Only include limit orders newer than this timestamp (ms)

**Response:**
```json
{
  "status": "success",
  "dashboard": {
    "subaccount_info": {
      "synthetic_hotkey": "5GhDr3xy...abc_0",
      "entity_hotkey": "5GhDr3xy...abc",
      "subaccount_id": 0,
      "asset_class": "crypto",
      "hl_address": "0xabcd1234...",
      "payout_address": "0xAbCd...",
      "status": "active",
      "created_at_ms": 1702345678901,
      "eliminated_at_ms": null
    },
    "challenge_period": { "bucket": "CHALLENGE", "start_time_ms": 1702345678901 },
    "drawdown": { "..." : "..." },
    "elimination": null,
    "account_size_data": { "..." : "..." },
    "positions": { "..." : "..." },
    "limit_orders": { "..." : "..." }
  },
  "timestamp": 1702345690000
}
```

**Example:**
```bash
curl http://localhost:48888/hl-traders/0xabcd1234...
```

### Get HL Trader Limits

`GET /hl-traders/<hl_address>/limits`

Returns the trading limits for a Hyperliquid subaccount based on its account size and challenge period status.

**Authentication:** None required.

**Response:**
```json
{
  "status": "success",
  "hl_address": "0xabcd1234...",
  "account_size": 50000.0,
  "max_position_per_pair_usd": 25000.0,
  "max_portfolio_usd": 500000.0,
  "in_challenge_period": true,
  "timestamp": 1702345690000
}
```

**Response Fields:**
- `account_size`: Subaccount account size in USD
- `max_position_per_pair_usd`: Maximum USD exposure per trade pair (`account_size × max_leverage`; halved during challenge period)
- `max_portfolio_usd`: Maximum total portfolio value (`account_size × portfolio_cap`; halved during challenge period)
- `in_challenge_period`: Whether the subaccount is currently in the challenge period

**Example:**
```bash
curl http://localhost:48888/hl-traders/0xabcd1234.../limits
```

<a id="get-subaccount-limits"></a>
### Get Subaccount Limits

`GET /subaccounts/<synthetic_hotkey>/limits`

Every limit an order against this subaccount is sized against, in one call. This is the Vanta-native counterpart to `GET /hl-traders/<hl_address>/limits`, which is reachable only by Hyperliquid address and so cannot serve pro accounts (they are Vanta-native and have no `hl_address`).

All USD figures are against the live `balance`, which is what the order path applies — **not** the static `account_size`. Per-pair caps come back resolved in `positional_leverage`, one multiplier per pair this subaccount may trade, from the same functions the order path applies. `tier_curve` and `tier` still say which [`GET /trade-pairs`](#get-allowed-trade-pairs) table they match — `pro_positional_leverage` on the pro curve, `standard_positional_leverage_by_tier` on the standard one, `subaccount_positional_leverage_by_tier` on the legacy one. A subaccount with no stored `leverage_tier` reports a negative `tier` (minus its legacy tier) and `/trade-pairs` publishes its rows under that key, so either source gives the same numbers.

**Authentication:** API key required (same tier as the v2 dashboard; an entity's key only for its own subaccounts), or the entity hotkey's signature (see [Reading One Hotkey's Data](#reading-one-hotkeys-data)). Unlike the HL limits endpoint this one is authenticated, because it reports entity collateral.

**Response:**
```json
{
  "status": "success",
  "synthetic_hotkey": "5GhDr3xy...abc_0",
  "account_type": "pro",
  "bucket": "PRO_FUNDED",
  "asset_class": "all_markets",
  "account_size": 400000.0,
  "balance": 412350.11,
  "buying_power": 20617505.5,
  "in_challenge_period": false,
  "is_pro": true,
  "tier_curve": "pro",
  "tier": null,
  "portfolio_multiplier": 50.0,
  "max_portfolio_usd": 20617505.5,
  "max_asset_class_usd": {"crypto": 4948201.32, "equities": 2474100.66, "commodities": 3298800.88, "indices": 4123501.1, "forex": 16494004.4},
  "positional_leverage": {"BTCUSDC": 10.0, "EURUSD": 30.0, "NVDA": 2.5},
  "capital_used": 0.0,
  "capital_used_by_class": {},
  "correlation_limits": {
    "basis": "gross_per_side",
    "denominator": "balance",
    "balance": 412350.11,
    "groups": {
      "currency:EUR": {
        "limit_multiplier": 30.0, "limit_usd": 12370503.3,
        "gross_long_usd": 8247002.2, "gross_short_usd": 0.0,
        "long_room_usd": 4123501.1, "short_room_usd": 12370503.3
      }
    }
  },
  "entity_collateral": {
    "entity_hotkey": "entity_alpha",
    "headroom_theta": 100.0,
    "headroom_usd": 9333.33,
    "subaccount_margin_usd": 1234.0
  },
  "timestamp": 1702345690000
}
```

**Response fields:**
- `tier_curve`: `"pro"`, `"standard"` or `"legacy"` — which table in `/trade-pairs` to size against. Every pro bucket is `"pro"`; `PRO_CHALLENGE_TRANSITION` is `"standard"`, because it still trades the standard account.
- `tier`: The effective tier on that curve, and **`null` on the pro curve**, which is flat and has no tier dimension — do not fall back to a tiered table for it. Note this is not `leverage_tier`, which is the *standard* tier and is `null` for pro accounts. **Negative on the standard curve** (`-1` to `-4`) is a subaccount created before tiers existed: minus its legacy tier, and each of its limits is the higher of its legacy-curve value and tier 1 (Base). `/trade-pairs` publishes those rows under the same key.
- `positional_leverage`: Per-pair positional leverage multiplier, keyed by `trade_pair_id`, for every pair this subaccount's asset class may trade (blocked pairs omitted). Exactly what the order path caps against; multiply by `balance` for USD.
- `max_asset_class_usd`: Per-asset-class exposure cap in USD, from the account's own curve.
- `correlation_limits`: Present for pro accounts only. Groups with no exposure are omitted — they are at full room, which a client fills from `pro.correlation_limits` in `/trade-pairs`. A pro account with no exposure at all still returns the block with an empty `groups`, so "pro with nothing open" is distinguishable from "not pro".
- `entity_collateral.headroom_theta`: The parent entity's spare collateral (deposited minus what all its subaccounts require). **`null` means the entity's balance is unknown, not that there is no headroom** — do not render it as zero.
- `entity_collateral.headroom_usd`: The headroom as margin this subaccount could still open: `headroom_theta` × its margin CPT (93.33 in `PRO_FUNDED`, else 46.67), divided by its payout multiplier for a standard account growing into pro (`PRO_CHALLENGE_FROM_STANDARD`: 2, or the multiplier fixed with the pro size for a subaccount created at or after the promotion rules start). `null` when `headroom_theta` is.

**Example:**
```bash
curl -H "Authorization: Bearer YOUR_API_KEY" \
     http://localhost:48888/subaccounts/5GhDr3xy...abc_0/limits
```

### Get HL Leaderboard

`GET /hl-leaderboard`

Returns aggregated leaderboard data for all Hyperliquid traders, including summary metrics and trader rankings.

**Authentication:** None required.

**Example:**
```bash
curl http://localhost:48888/hl-leaderboard
```

## Compression Support

The API server supports automatic gzip compression for REST responses, which can significantly reduce payload sizes and improve performance. Compression is particularly beneficial for large responses like miner positions and statistics.

### Compression Benefits

- **Reduced Bandwidth**: Responses can be compressed by 70-90%, especially for JSON data
- **Faster Transmission**: Smaller payloads lead to quicker response times
- **Lower Costs**: Reduced data transfer costs with cloud hosting providers

### Using Compression with curl

To request compressed responses with curl, use the `--compressed` flag:

```bash
# Get positions with compression
curl --compressed -X GET "http://<server_ip>:48888/miner-positions" \
  -H "Authorization: Bearer your_api_key"

# Get positions with a specific tier (compressed)
curl --compressed -X GET "http://<server_ip>:48888/miner-positions?tier=30" \
  -H "Authorization: Bearer your_api_key"

# Check the size of the response without displaying it
curl -s --compressed -X GET "http://<server_ip>:48888/miner-positions" \
  -H "Authorization: Bearer your_api_key" -o /dev/null -w 'Size: %{size_download} bytes\n'

# View detailed headers to confirm compression
curl -v --compressed -X GET "http://<server_ip>:48888/miner-positions" \
  -H "Authorization: Bearer your_api_key" > /dev/null
```

## WebSocket API

The WebSocket API enables real-time streaming of trading data and updates.

### Connection and Authentication

After connecting to the WebSocket server at `ws://<server_ip>:8765`, clients must authenticate:

```json
{
  "api_key": "your_api_key",
  "last_sequence": -1
}
```

The `last_sequence` parameter helps track message continuity and allows clients to resume from where they left off.

### Websocket Message Format

Messages from the websocket server are parsed into VantaWebsocketMessage ([vanta_api/websocket_client.py](vanta_api/websocket_client.py)) objects which mirror the position data from the REST endpoint.

This data is serialized into a Vanta Position object, and the server will send a message with the sequence number of the last message sent. Sequence number can be used to detect gaps in the message stream. The client can use this to make a REST call to fill in the gaps.

Lag info is also included in the message. lag from the queue is lag from when the order was made available to the websocket server. Lag from the order is lag from when the order was placed and is larger due to variable time in price filling and order processing in the Vanta repo.

Here a snippet of a terminal printing VantaWebsocketMessage objects:
```bash
Received message VantaWebSocketMessage(seq=237)
Position Summary:
{
  "miner_hotkey": "5CUUWxGzf4qU5DCgLcL65qAKsQF1ezUTvBzfD548zPEDzxmR",
  "position_uuid": "0c2aa350-2bea-4ccd-8cce-6da220d5bae6",
  "open_ms": 1745897174103,
  "trade_pair": [
    "USDJPY",
    "USD/JPY",
    7e-05,
    0.1,
    5
  ],
  "current_return": 1.0,
  "close_ms": null,
  "net_leverage": -0.3000000000000007,
  "return_at_close": 1.0,
  "average_entry_price": 142.37951594322527,
  "cumulative_entry_value": -42.71385478296768,
  "realized_pnl": 0.0,
  "position_type": "SHORT",
  "is_closed_position": false
}
New Order:
{
  "trade_pair_id": "USDJPY",
  "order_type": "SHORT",
  "leverage": -0.3000000000000007,
  "price": 142.386,
  "bid": 142.386,
  "ask": 142.399,
  "slippage": 4.553858367205138e-05,
  "processed_ms": 1745897174103,
  "price_sources": [
    {
      "source": "Polygon_rest",
      "timespan_ms": 1000,
      "open": 142.39249999999998,
      "close": 142.39249999999998,
      "vwap": null,
      "high": 142.39249999999998,
      "low": 142.39249999999998,
      "start_ms": 1745897173000,
      "websocket": false,
      "lag_ms": 104,
      "bid": 142.386,
      "ask": 142.399
    }
  ],
  "order_uuid": "0c2aa350-2bea-4ccd-8cce-6da220d5bae6",
  "src": 0
}
Approx Timelag (ms): from_queue=49, from_order=1111
```

### Subaccount Dashboard Subscriptions

A tier 200 key subscribes to a subaccount's dashboard with `{"type": "subscribe_subaccount", "synthetic_hotkey": "<entity_hotkey>_<id>"}`, optionally with `positions_time_ms`, `limit_orders_time_ms`, `checkpoints_time_ms` and `daily_returns_time_ms` (non-negative integers). An entity's own key (below the admin tier) subscribes only to its own entity's subaccounts (`code: NOT_AUTHORIZED` otherwise). One connection holds at most `ValiConfig.WS_MAX_SUBACCOUNT_SUBSCRIPTIONS_PER_CONNECTION` (10,000) subaccount subscriptions (`code: MAX_SUBSCRIPTIONS_EXCEEDED`). Messages must be JSON objects.

### API Key Management

Each API key is limited to a maximum of 5 concurrent WebSocket connections. When this limit is reached, the oldest connection will be automatically disconnected to make room for new connections.

## Running the Server

### Prerequisites

- Python 3.8+
- Required packages: flask, waitress, flask_compress, websockets

### Launching the Server

```bash
python validator_api_manager.py --serve
```

## Client Usage Examples

### REST API with cURL

```bash
# Get positions with compression
curl --compressed -X GET "http://<server_ip>:48888/miner-positions" \
  -H "Authorization: Bearer your_api_key"

# Get positions with a specific tier
curl --compressed -X GET "http://<server_ip>:48888/miner-positions?tier=30" \
  -H "Authorization: Bearer your_api_key"

# Check the size of the response without displaying it
curl -s --compressed -X GET "http://<server_ip>:48888/miner-positions" \
  -H "Authorization: Bearer your_api_key" -o /dev/null -w 'Size: %{size_download} bytes\n'
```

### REST API with Python

```python
import requests
import json

# Basic request (compression is enabled by default in requests)
url = 'http://<server_ip>:48888/validator-checkpoint'
headers = {'Authorization': 'Bearer your_api_key'}

response = requests.get(url, headers=headers)
data = response.json()

# Check if compression was used
if 'Content-Encoding' in response.headers:
    print(f"Response was compressed using: {response.headers['Content-Encoding']}")
    # The requests library automatically decompresses the response
    print(f"Original compressed size (approximate): {len(response.content)} bytes")
    print(f"Decompressed size: {len(response.text)} bytes")

# Save to file
with open('validator_checkpoint.json', 'w') as f:
    json.dump(data, f)

# Using a session for multiple requests (more efficient)
with requests.Session() as session:
    session.headers.update({'Authorization': 'Bearer your_api_key'})
    
    # Get miner positions
    pos_response = session.get('http://<server_ip>:48888/miner-positions')
    positions = pos_response.json()
    
    # Get statistics
    stats_response = session.get('http://<server_ip>:48888/statistics')
    statistics = stats_response.json()
```

### WebSocket Client with Python

Our WebSocket client ([vanta_api/websocket_client.py](vanta_api/websocket_client.py)) provides a simple interface for receiving real-time data:

```python
from vanta_api.websocket_client import VantaWebSocketClient
import sys

...

if __name__ == "__main__":
    # Get API key from command line argument or use default
    api_key = sys.argv[1] if len(sys.argv) > 1 else "test_key"
    host = sys.argv[2] if len(sys.argv) > 2 else "localhost"
    port = int(sys.argv[3]) if len(sys.argv) > 3 else 8765


    # Define a simple message handler. print position and order details
    def handle_messages(messages):
        for msg in messages:
            print(f"\nReceived message {msg}")
    # Create client
    print(f"Connecting to ws://{host}:{port} with API key: {api_key}")
    client = VantaWebSocketClient(api_key=api_key, host=host, port=port)

    # Run client
    client.run(handle_messages)
```

### Async Message Handler

For more complex processing, you can use async handlers:

```python
from vanta_api.websocket_client import VantaWebSocketClient, VantaWebSocketMessage
import asyncio
from typing import List


async def process_message(msg: VantaWebSocketMessage):
    # Example: Check bid/ask spread
    if msg.new_order.bid and msg.new_order.ask:
        spread = msg.new_order.ask - msg.new_order.bid
        spread_bps = (spread / msg.new_order.price) * 10000  # Basis points

        # Only log significant spreads
        if spread_bps > 10:  # More than 10 bps
            return f"{msg.new_order.trade_pair}: Spread {spread_bps:.1f} bps"

    # Example: Track specific pairs
    if msg.new_order.trade_pair == "BTCUSD":
        return f"BTC: ${msg.new_order.price:.2f} ({msg.new_order.order_type})"

    return None


async def async_handler(messages: List[VantaWebSocketMessage]):
    # Process messages concurrently
    results = await asyncio.gather(*[process_message(msg) for msg in messages])

    # Print non-None results
    for result in filter(None, results):
        print(result)


# Run with async handler
client = VantaWebSocketClient(api_key="your_api_key_here")
client.subscribe()
client.run(async_handler)
```


## Best Practices for Trading Logic

1. **Use the Provided Client:**
   - Our WebSocketClient handles all the complexity of reliable message delivery
   - Focus on your trading strategy instead of communication infrastructure

2. **Process Messages Efficiently:**
    - Create separate handler functions for different order types
    - Use properties of the order object to make trading decisions
    - Track processed order UUIDs to avoid duplicate processing
    - Check the timestamp and time lag to ensure orders aren't stale before acting on them

3. **Optimize Network Usage:**
    - Always use compression for REST API requests to reduce bandwidth
    - For bulk data retrieval, use the REST API with compression
    - For real-time updates, use the WebSocket API
    - Monitor compression ratios to ensure they're working as expected

## Security Considerations

Store your API keys in a secure location with appropriate file permissions. The system will automatically reload the keys when the file changes.

For production, deploy the API server behind a reverse proxy that handles SSL/TLS termination:

```
Client <--HTTPS--> Nginx/Apache <--HTTP--> API Server
```


## Best Practices for Trading Logic

1. **Use the Provided Client:**
   - Our WebSocketClient handles all the complexity of reliable message delivery
   - Focus on your trading strategy instead of communication infrastructure

2. **Process Messages Efficiently:**
    - Create separate handler functions for different message types
    - Use a switch/case pattern based on message content
    - Track processed order uuids to avoid duplicate processing
    - Check the timestamp of orders to ensure they aren't stale before acting on them

3. **Optimize Network Usage:**
    - Always use compression for REST API requests to reduce bandwidth
    - For bulk data retrieval, use the REST API with compression
    - For real-time updates, use the WebSocket API

## Security Considerations

Store your API keys in a secure location with appropriate file permissions. The system will automatically reload the keys when the file changes.

For production, deploy the API server behind a reverse proxy that handles SSL/TLS termination:

```
Client <--HTTPS--> Nginx/Apache <--HTTP--> API Server
```

## Final Notes

The [Request Network](https://request.taoshi.io/) is a Taoshi product which serves subnet data while handling security, rate limiting, data customization, and provides a polished customer-facing and validator setup UI. Running this repo is a prerequisite to serving data on the Request Network.
