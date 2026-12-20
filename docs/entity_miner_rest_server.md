# Entity Miner REST Server

The `EntityMinerRestServer` is an extended version of the [miner REST server](miner_rest_server.md) that adds Hyperliquid subaccount management, real-time SSE streaming, and optional USDC payout automation.

It is started automatically when you run the entity miner with the `--entity-miner` flag. All endpoints from the base miner server are inherited, plus the entity-specific endpoints documented here.

**Port:** 8088 (same as the standard miner REST server)

## Inherited Endpoints

The entity miner server inherits all endpoints from `MinerRestServer`. See [miner_rest_server.md](miner_rest_server.md) for full documentation.

| Endpoint | Method | Auth | Purpose |
|----------|--------|------|---------|
| `/api/submit-order` | POST | API key | Submit trading orders synchronously |
| `/api/order-status/<uuid>` | GET | API key | Query order processing status |
| `/api/health` | GET | None | Health check (extended with entity fields) |

The entity-specific endpoints below add `/api/pem/submit-order` for permissionless entity miners, which relays orders traders sign themselves ([Relay a Trader's Order](#relay-a-traders-order)).

The health endpoint returns additional fields when running as an entity miner:

```json
{
  "status": "healthy",
  "service": "EntityMinerRestServer",
  "ws_connected": true,
  "hl_addresses_tracked": 12,
  "max_hl_traders": 100,
  "dashboard_cache_size": 12,
  "sse_subscribers": 3,
  "payment_daemon_active": false,
  "timestamp": 1702345690.123
}
```

## Entity-Specific Endpoints

The `/api/hl/<hl_address>/...` endpoints take `hl_address` as `0x` followed by 40 hex characters; any other value is a 400.

### Get HL Trader Dashboard

`GET /api/hl/<hl_address>/dashboard`

Returns the cached dashboard for a Hyperliquid address. The cache is populated in real-time from the validator WebSocket and refreshed from the validator REST API when stale (10 second TTL).

**Authentication:** None required.

**Response (200):**
```json
{
  "timestamp_ms": 1702345690000,
  "synthetic_hotkey": "5GhDr3xy...abc_0",
  "hl_address": "0xabcd1234...",
  "subaccount_id": 0,
  "asset_class": "hl_all",
  "status": "active",
  "created_at_ms": 1702345678901,
  "eliminated_at_ms": null,
  "challenge_period": { "bucket": "CHALLENGE", "start_time_ms": 1702345678901 },
  "drawdown": {
    "current_equity": 1.032,
    "current_balance": 1.018,
    "daily_open_equity": 1.045,
    "eod_hwm": 1.065,
    "last_eod_equity": 1.041,
    "intraday_drawdown_pct": 1.24,
    "eod_drawdown_pct": 1.41,
    "static_drawdown_pct": 0.0,
    "static_eod_drawdown_pct": 0.0,
    "current_return": 0.018,
    "intraday_drawdown_threshold": 0.05,
    "eod_drawdown_threshold": 0.05,
    "static_drawdown_threshold": 0.05,
    "static_eod_drawdown_threshold": 0.05,
    "criteria": "trailing"
  }
}
```

`drawdown_criteria` is fixed per subaccount at creation (see [entity_miner.md](entity_miner.md#elimination)) and reflected here as `criteria`. HL-linked subaccounts are always created with `criteria: "trailing"` — the `static_*` fields are still present (drawdown stats are always computed regardless of which rule set applies) but are not used to decide elimination for a `"trailing"` subaccount. For a `"static"` subaccount, elimination is driven by `static_drawdown_pct`/`static_drawdown_threshold` (equity vs. starting balance) and `intraday_drawdown_pct`/`intraday_drawdown_threshold` (the same intraday-drawdown check used for `"trailing"` subaccounts, with `intraday_drawdown_threshold` pinned to a flat 5%). `static_eod_drawdown_pct`/`static_eod_drawdown_threshold` are retired and kept only for payload compatibility — see [entity_miner.md](entity_miner.md#elimination) for current static-rule behavior.

**Error Responses:**
```json
// 404 — not found or cache invalidated and refresh failed
{ "status": "no_data", "hl_address": "0xabcd1234...", "message": "..." }
```

**Example:**
```bash
curl http://localhost:8088/api/hl/0xabcd1234.../dashboard
```

### Get HL Trader Order Events

`GET /api/hl/<hl_address>/events`

Returns the ring-buffered order event history for a Hyperliquid address (max 100 events per address). Events include accepted fills and rejected orders received from the validator WebSocket.

**Authentication:** None required.

**Query Parameters:**
- `since` (int, optional): Only return events with `timestamp_ms > since`. Defaults to 0 (all events).

**Response (200):**
```json
{
  "hl_address": "0xabcd1234...",
  "events": [
    {
      "timestamp_ms": 1702345678901,
      "hl_address": "0xabcd1234...",
      "trade_pair": "BTCUSDC",
      "order_type": "LONG",
      "status": "accepted",
      "error_message": "",
      "fill_hash": "0xdeadbeef...",
      "synthetic_hotkey": "5GhDr3xy...abc_0"
    },
    {
      "timestamp_ms": 1702345699000,
      "hl_address": "0xabcd1234...",
      "trade_pair": "ETHUSDC",
      "order_type": "SHORT",
      "status": "rejected",
      "error_message": "Insufficient buying power",
      "fill_hash": "",
      "synthetic_hotkey": "5GhDr3xy...abc_0"
    }
  ],
  "count": 2
}
```

**Event Fields:**
- `timestamp_ms`: When the event was received
- `hl_address`: The Hyperliquid wallet address
- `trade_pair`: Trade pair identifier (e.g., `"BTCUSDC"`)
- `order_type`: `"LONG"`, `"SHORT"`, or `"FLAT"`
- `status`: `"accepted"` or `"rejected"`
- `error_message`: Error reason for rejected orders (empty string for accepted)
- `fill_hash`: HL fill hash for accepted orders (empty string for rejected)
- `synthetic_hotkey`: The subaccount's synthetic hotkey

**Example:**
```bash
# All events
curl http://localhost:8088/api/hl/0xabcd1234.../events

# Only events since a specific timestamp
curl "http://localhost:8088/api/hl/0xabcd1234.../events?since=1702345678000"
```

### Stream HL Trader Events (SSE)

`GET /api/hl/<hl_address>/stream`

Server-Sent Events (SSE) stream for real-time order acceptance and rejection notifications. Connects are long-lived — the server pushes events as they arrive from the validator WebSocket.

**Authentication:** None required.

**Response:** `Content-Type: text/event-stream`

Each message is a JSON-encoded object on a `data:` line:

```
data: {"type": "event", "data": {"timestamp_ms": 1702345678901, "status": "accepted", ...}}

data: {"type": "dashboard", "data": {"timestamp_ms": 1702345678901, "synthetic_hotkey": "...", ...}}

: heartbeat
```

**Message Types:**
- `event`: An order acceptance or rejection event (same schema as `/events`)
- `dashboard`: A full dashboard update (same schema as `/dashboard`)
- `: heartbeat`: Keepalive comment sent every 30 seconds when no other messages arrive

**Example (curl):**
```bash
curl -N http://localhost:8088/api/hl/0xabcd1234.../stream
```

**Example (JavaScript EventSource):**
```javascript
const es = new EventSource('http://localhost:8088/api/hl/0xabcd1234.../stream');
es.onmessage = (e) => {
  const msg = JSON.parse(e.data);
  if (msg.type === 'event') console.log('Order event:', msg.data);
  if (msg.type === 'dashboard') console.log('Dashboard update:', msg.data);
};
```

### Create Standard Subaccount

`POST /api/create-subaccount`

Creates a new standard (non-HL) trading subaccount under this entity miner. The server signs the request with the entity coldkey and forwards it to the validator.

**Authentication:** API key required.

**Required Headers:**
```
Content-Type: application/json
Authorization: Bearer <api_key>
```

**Request Body:**
```json
{
  "asset_class": "crypto",
  "account_size": 50000.0,
  "drawdown_criteria": "trailing"
}
```

**Parameters:**
- `asset_class` (string, required): `"crypto"`, `"forex"`, `"equities"`, `"commodities"`, or `"all_markets"`. `"hl_all"` is accepted on this route and mapped to `"all_markets"` — it is reserved for HL-linked subaccounts, which are forced to it by `/api/create-hl-subaccount`.
- `account_size` (float, required): Account size in USD. Must be positive.
- `drawdown_criteria` (string, optional): `"trailing"` (default) or `"static"` — see [entity_miner.md](entity_miner.md#elimination). Fixed for the life of the subaccount once created. Always forced to `"trailing"` for HL-linked subaccounts (`hl_address` present), regardless of what's passed. Instant Funded buckets (`SUBACCOUNT_FUNDED`, `PRO_CHALLENGE_FROM_STANDARD`) accept only `"trailing"` for standard subaccounts.
- `leverage_tier` (int, optional): standard leverage tier `1` (default), `2` or `3` — see [entity_miner.md](entity_miner.md#leverage-limits). Not accepted for HL-linked subaccounts. Can be changed later with `/api/update-subaccount-leverage-tier`.
- `bucket` (string, optional): bucket to create into, `SUBACCOUNT_CHALLENGE` (default), `SUBACCOUNT_FUNDED` (Instant Funded, not eligible for Pro), `PRO_CHALLENGE_FROM_STANDARD` (Instant Funded, eligible for Pro) or `PRO_CHALLENGE_DIRECT`. HL-linked subaccounts accept only the first two. See [entity_miner.md](entity_miner.md#instant-funded).
- `pro_account_size` (float): required for pro buckets, rejected otherwise. At least twice `account_size`.
- `eod_hwm_threshold` (float, optional): `0.05` or `0.08`, Instant Funded (`SUBACCOUNT_FUNDED`, `PRO_CHALLENGE_FROM_STANDARD`) only (default `0.08`). Both buckets fix `intraday_drawdown_threshold` at `0.03`.

The registration fee is `account_size / CPT`, at a CPT set by the bucket and the chosen limits, and a pro bucket also pays the pro promotion fee — see [entity_miner.md](entity_miner.md#registration-fee). The `message` of a successful response states the theta charged.

Instant Funded example:
```json
{
  "asset_class": "all_markets",
  "account_size": 50000.0,
  "bucket": "PRO_CHALLENGE_FROM_STANDARD",
  "pro_account_size": 200000.0,
  "eod_hwm_threshold": 0.05
}
```

**Success Response (200):**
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
    "leverage_tier": 1,
    "status": "active",
    "created_at_ms": 1702345678901,
    "eliminated_at_ms": null
  }
}
```

**Error Responses:**

| Code | Cause |
|------|-------|
| 400 | Missing/invalid field (`asset_class`, `account_size`, `drawdown_criteria`, `leverage_tier`, `bucket`, `pro_account_size`, `eod_hwm_threshold`), or an option used with a bucket that does not accept it |
| 401 | Invalid or missing API key |
| 403 | Max HL traders limit reached (HL path only) |
| 500 | Wallet not configured or signing error |
| 503 | Validator unreachable |
| 504 | Request to validator timed out |

**Example:**
```bash
curl -X POST http://localhost:8088/api/create-subaccount \
  -H "Authorization: Bearer your_api_key" \
  -H "Content-Type: application/json" \
  -d '{"asset_class": "crypto", "account_size": 50000}'
```

**Notes:**
- Requires `wallet_name`, `wallet_hotkey`, `wallet_password`, and `validator_url` in `miner_secrets.json`
- Once created, use the returned `subaccount_id` in `/api/submit-order` requests via the `subaccount_id` field

### Update Subaccount Leverage Tier

`POST /api/update-subaccount-leverage-tier`

Changes a standard subaccount's `leverage_tier` (see [entity_miner.md](entity_miner.md#leverage-limits)). The server signs the request with the entity coldkey and forwards it to the validator.

**Authentication:** API key required.

**Request Body:**
```json
{
  "synthetic_hotkey": "5GhDr3xy...abc_0",
  "leverage_tier": 2
}
```

**Parameters:**
- `synthetic_hotkey` (string, required): The subaccount to change
- `leverage_tier` (int, required): `1`, `2` or `3`

**Success Response (200):** the validator response, including `synthetic_hotkey` and the new `leverage_tier`.

**Error Responses:**

| Code | Cause |
|------|-------|
| 400 | Invalid `leverage_tier` or `synthetic_hotkey`, or the validator rejected the change: unknown subaccount, HL-linked, `hl_all` or pro subaccount, or a change that lowers a limit while positions are open |
| 401 | Invalid or missing API key |
| 500 | Wallet not configured or signing error |
| 502 | Validator unreachable |

**Notes:**
- A change that would lower any of the subaccount's current limits requires every position on that subaccount to be closed first; any other change is allowed at any time. Raising the tier never lowers a limit and lowering it always does. A subaccount created before tiers existed trades a grandfathered floor (each limit is the higher of its old limit and Base, reported as a negative `tier`), which is compared limit by limit against the new tier.

### Set Display Name

`POST /api/profile`

Sets or clears the name the entity hotkey, or one of its subaccounts, shows on the dashboard in place of its hotkey. The server signs the request with the entity coldkey and forwards it to the validator's [`POST /profile`](validator_rest_server.md#set-display-name), processed by the mothership.

**Authentication:** API key required.

**Request Body:**
```json
{
  "display_name": "Alpha Desk",
  "subaccount_id": 0
}
```

**Parameters:**
- `display_name` (string or null, required): 1 to 32 printable characters, stored NFKC normalized without surrounding whitespace; `null` clears the name
- `subaccount_id` (int, optional): The subaccount to name (`{entity_hotkey}_{subaccount_id}`); omitted names the entity hotkey itself

**Success Response (200):** the validator response, with `successfully_processed: true` and the stored `display_name`.

**Error Responses:**

| Code | Cause |
|------|-------|
| 400 | `display_name` missing or not a string or null, `subaccount_id` not a non-negative integer, or the validator rejected it: a name outside the rules or held by another account, a hotkey with no account, or a validator other than the mothership |
| 401 | Invalid or missing API key |
| 403 | The entity coldkey does not own the entity hotkey |
| 404 | The subaccount does not exist |
| 500 | Wallet or network not configured, or signing error |
| 502 | Validator unreachable |

### Promote Subaccount to the Pro Track

`POST /api/promote`

Moves one of this entity's subaccounts one step up the pro account track. The server signs the
request with the entity coldkey and forwards it to the validator's
`POST /entity/subaccount/promote`, which verifies the signature, that the coldkey owns the entity
hotkey on chain, and that the subaccount belongs to that hotkey. See
[entity_miner.md](entity_miner.md#account-types) for what each bucket means.

The validator picks the target bucket from the subaccount's current one, and only these three hops
exist (`MinerBucket.promotion_target`):

| From | To |
|------|----|
| `SUBACCOUNT_CHALLENGE` | `PRO_CHALLENGE_DIRECT` |
| `SUBACCOUNT_FUNDED` | `PRO_CHALLENGE_TRANSITION` |
| `PRO_CHALLENGE_TRANSITION` | `PRO_CHALLENGE_FROM_STANDARD` |

**Authentication:** API key required.

**Request Body:**
```json
{
  "synthetic_hotkey": "5GhDr3xy...abc_0",
  "pro_account_size": 500000
}
```

**Parameters:**
- `synthetic_hotkey` (string, required): The subaccount to promote. Must belong to this entity.
- `pro_account_size` (number, conditional): USD size of the pro account. Must be finite and
  positive, at most `$1,000,000` (`ValiConfig.MAX_PRO_ACCOUNT_SIZE`), and at least twice the
  subaccount's own standard account size. **Required** when entering the pro track
  (`SUBACCOUNT_CHALLENGE` or `SUBACCOUNT_FUNDED`); **optional** on the hop out of
  `PRO_CHALLENGE_TRANSITION`, where sending one replaces the recorded size and omitting it keeps
  it. The gateway rejects a malformed size with a 400 before signing, so no signature or nonce is
  spent on a bad request.

**Success Response (200):** the validator response.

```json
{
  "status": "success",
  "message": "5GhDr3xy...abc_0 account size set to $500000",
  "synthetic_hotkey": "5GhDr3xy...abc_0",
  "bucket": "PRO_CHALLENGE_DIRECT",
  "pro_account_size": 500000,
  "account_size": 500000,
  "payout_scale": null,
  "pro_fee_theta": 75.0,
  "pro_fee_theta_pending": 75.0
}
```

(`75` is `ValiConfig.promotion_fee_theta(500_000, 100_000)` at a 5% daily loss limit:
`500,000 / 4,000 − 100,000 / 2,000`. At a 3% daily loss limit it is
`500,000 / 6,666.67 − 100,000 / 3,333.33 = 45`.
See [entity_miner.md](entity_miner.md#pro-promotion-fee).)

- `payout_scale`: The `PRO_CHALLENGE_FROM_STANDARD` payout multiplier fixed on the subaccount, `null` for the
  default 2.0; a subaccount created at or after the promotion rules start gets 1.3 with its first pro size
- `pro_fee_theta`: Total theta assessed for this subaccount's pro account so far
- `pro_fee_theta_pending`: The portion charged but not yet slashed on-chain by the collateral daemon

**Error Responses:**

| Code | Cause |
|------|-------|
| 400 | Missing/invalid `synthetic_hotkey` or `pro_account_size`, or the validator rejected the promotion: a bucket with no promotion target, a size below twice the standard account size, an Instant Funded subaccount in `SUBACCOUNT_FUNDED`, a Hyperliquid-linked subaccount not yet on the pro track, a `pro_account_size` sent for an auto-promoted subaccount in `PRO_CHALLENGE_TRANSITION`, a request that overlapped another promotion of the same subaccount which moved it first, missing size when entering the track, or insufficient entity collateral for the promotion fee |
| 401 | Invalid or missing API key, or a rejected signature/nonce at the validator |
| 403 | API key below tier 200, or the coldkey does not own the entity hotkey / the subaccount |
| 404 | Subaccount not found |
| 500 | Wallet not configured or signing error |
| 502 | Validator unreachable |
| 503 | Entity management not available on the validator |

**Notes:**
- Only the two hops **onto** a pro account (`PRO_CHALLENGE_DIRECT`, `PRO_CHALLENGE_FROM_STANDARD`)
  switch accounts: every open position is closed, every pending limit order is cancelled, and the
  ledgers restart on the pro size. Neither can be undone.
- Promoting into `PRO_CHALLENGE_TRANSITION` closes every open position and cancels every pending
  limit order on the standard account, but keeps its balance and ledgers.
- The entity pays the promotion fee out of its collateral once the pro account goes live, and only
  the increase over the fee already assessed is billed — so re-entering the pro track at the same
  size is free, and a pro size of exactly twice the standard size is charged nothing. A
  collateral-exempt subaccount (`reg_fee_theta == 0`) stays exempt on the pro track.
- A subaccount created at or after the promotion rules start
  (`ValiConfig.SUBACCOUNT_PROMOTION_RULES_START_MS`) is paid in `PRO_CHALLENGE_FROM_STANDARD` at 1.3x
  on a pro size granted this way, whatever the size; one created before keeps 2x.
- A subaccount in `PRO_CHALLENGE_TRANSITION` is advanced to `PRO_CHALLENGE_FROM_STANDARD`
  automatically on the next challenge-period refresh: the transition lasts 1ms
  (`ValiConfig.PRO_TRANSITION_DURATION_MS`). A failed hop is retried on every later refresh.
- A subaccount the network auto-promoted (see
  [entity_miner.md](entity_miner.md#auto-promotion)) can take the `PRO_CHALLENGE_TRANSITION` →
  `PRO_CHALLENGE_FROM_STANDARD` hop itself, free of the promotion fee, but only without a
  `pro_account_size`: one sent for it is refused with a 400.

### Create Hyperliquid-Linked Subaccount

`POST /api/create-hl-subaccount`

Creates a new Hyperliquid-linked subaccount. Trades detected on Hyperliquid for the given `hl_address` will be automatically forwarded as Vanta signals. This route is an alias for `/api/create-subaccount` — the `hl_address` field selects the HL path.

**Authentication:** API key required.

**Required Headers:**
```
Content-Type: application/json
Authorization: Bearer <api_key>
```

**Request Body:**
```json
{
  "hl_address": "0xabcd1234...ef56",
  "account_size": 50000.0,
  "payout_address": "0xAbCd...1234"
}
```

**Parameters:**
- `hl_address` (string, required): Hyperliquid wallet address (`0x` + 40 hex characters). Case-insensitive; stored normalized to lowercase.
- `account_size` (float, required): Account size in USD. Must be positive.
- `payout_address` (string, optional): EVM address for USDC payouts (`0x` + 40 hex characters). If omitted, USDC payouts will not be sent for this subaccount.

The `asset_class` is always `"hl_all"` for HL-linked subaccounts and does not need to be provided.

**Success Response (200):**
```json
{
  "status": "success",
  "message": "Subaccount 1 created successfully",
  "subaccount": {
    "subaccount_id": 1,
    "subaccount_uuid": "550e8400-e29b-41d4-a716-446655440001",
    "synthetic_hotkey": "5GhDr3xy...abc_1",
    "asset_class": "hl_all",
    "account_size": 50000.0,
    "status": "active",
    "created_at_ms": 1702345678901,
    "eliminated_at_ms": null
  }
}
```

**Error Responses:** Same as `/api/create-subaccount`, plus:
- `400 Bad Request` — `hl_address` or `payout_address` is not a valid EVM address
- `403 Forbidden` — `max_hl_traders` limit reached

**Example:**
```bash
curl -X POST http://localhost:8088/api/create-hl-subaccount \
  -H "Authorization: Bearer your_api_key" \
  -H "Content-Type: application/json" \
  -d '{
    "hl_address": "0xabcd1234...ef56",
    "account_size": 50000,
    "payout_address": "0xAbCd...1234"
  }'
```

**Notes:**
- The HL address is stored in `entity_hl_mappings.json` alongside `miner_secrets.json` and persists across restarts
- After creation, the gateway subscribes to the validator WebSocket for dashboard updates for this address
- If `max_hl_traders` is configured, the gateway enforces it before forwarding the request to the validator

### Relay a Trader's Order

`POST /api/pem/submit-order`

Relays an order a trader signed to the validators, for an entity registered as a permissionless entity miner (see [entity_miner.md](entity_miner.md#permissionless-entity-miners)). The trader's device builds and signs the payload ([pem_envelope.md](pem_envelope.md)); this server forwards it unchanged in `SendSignal.origin_payload` / `origin_signature`, signed by the miner's own hotkey, to the mothership and the other validators as for any order.

**Authentication:** API key required.

**Request Body:**
```json
{
  "origin_payload": "{\"miner_order_uuid\":\"0b3c1f4e-...\",\"netuid\":8,\"origin_hotkey\":\"5Grwva...\",\"relay_hotkey\":\"5FHneW...\",\"signal\":{...},\"timestamp_ms\":1795000000000,\"v\":1}",
  "origin_signature": "3608e544..."
}
```

**Parameters:**
- `origin_payload` (string, required): The exact string the trader signed. Do not re-serialize it
- `origin_signature` (string, required): The trader hotkey's sr25519 signature over `origin_payload`, hex

Before relaying, the server checks the trader's signature, that the payload names this miner's hotkey as `relay_hotkey` and this miner's netuid, that `timestamp_ms` is within the validators' window (at most 60 seconds old, 5 seconds ahead), and that the signal is valid, so an order the validators would refuse fails fast. The validators repeat these checks and also require this hotkey to hold the `permissionless_entity_miner` role, not be eliminated (`relay_eliminated`), and not have closed or been blacklisted (`relay_deactivated`).

**Success Response (200):** as [`/api/submit-order`](miner_rest_server.md), plus the trader and the relay:
```json
{
  "success": true,
  "order_uuid": "0b3c1f4e-7a2d-4c1e-9f6a-2d8e5b7c9a01",
  "order_json": "...",
  "error_message": "",
  "processing_time": 0.42,
  "message": "Order successfully processed by Vanta Network",
  "origin_hotkey": "5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY",
  "relay_hotkey": "5FHneW46xGXgs5mUiveU4sbTyGBzmstUspZC92UhjJM694ty"
}
```

**Error Responses:**

| Code | Cause |
|------|-------|
| 400 | Not a JSON object; an invalid envelope or signature; a payload for another relay or netuid; a timestamp outside the window; an invalid signal; or the validators rejected the order (`error_message` carries their reason) |
| 401 | Invalid or missing API key |
| 500 | Unexpected error in this server |
| 503 | The miner has no order placer, or the order could not be confirmed (`retryable: true`): the mothership was unreachable or kept asking for a retry, or sending failed. The order may or may not be live: `/api/order-status/<order_uuid>` reports it as `unconfirmed`. Check the network's record of the order before sending a new one |

Every refusal carries `error_code` ([codes](pem_envelope.md#refusal-codes)), passed through from the validators or set by this server.

**Notes:**
- The order is the trader's: it is processed under the trader's hotkey and account rules, and records this miner as `relay_hotkey`.
- Each signed payload is accepted once. A new order needs a new signature, and so does one the validators refuse as signed before they restarted.
- The payload's `miner_order_uuid` is the order's `order_uuid` as in the [signal reference](signal_reference.md): a new id for orders, the target (`ALL`, an order uuid, or position uuids) for `LIMIT_CANCEL`, `LIMIT_EDIT` and `FLAT_ALL`.

## WebSocket Connection

The entity miner gateway maintains a persistent WebSocket connection to the validator at startup. This connection:

- Authenticates via `Authorization: Bearer <validator_api_key>` header sent during the WebSocket upgrade handshake — no post-connect auth message is required
- Receives real-time dashboard updates for all registered subaccounts
- Receives order rejection notifications
- Populates the dashboard cache and SSE subscriber queues

The API key is obtained via `vanta entity apikey` and stored as `validator_api_key` in `miner_secrets.json`.

On successful authentication, the validator immediately sends a JSON message containing:
- `subscribed_subaccounts`: list of synthetic hotkeys the gateway has been auto-subscribed to
- `hl_mappings`: mapping of `synthetic_hotkey → hl_address` for all HL-linked subaccounts

Connection is automatic and includes exponential backoff reconnection (1s → 60s max). The validator sends the full HL address mapping on every successful connection, which the gateway uses to keep its local `hl_address ↔ synthetic_hotkey` mapping up to date.

## USDC Payment Daemon

When `enable_auto_payouts` is `true` (and required secrets are configured), the gateway runs a background daemon that automatically distributes USDC earnings to HL trader payout addresses on a configurable weekly schedule.

**Required configuration:**
- `usdc_private_key`: Private key of the wallet funding USDC payments
- `validator_payout_api_key`: API key for querying the validator's payout endpoint
- `validator_url`: Validator REST API URL

**Schedule:** Defaults to Sunday at 01:00 UTC. Configurable via `payout_schedule_day` and `payout_schedule_hour` in `miner_secrets.json`.

**Payment ledger:** All payment history is recorded in `entity_payment_ledger.json` (alongside `miner_secrets.json`). Pending payments from a previous run are automatically re-checked on startup.

Payment status is reported in the `/api/health` response via `payment_daemon_active`.
