# Signal Reference

Complete reference for all order signal types supported by Vanta Network.

---

## Common Fields

| Field | Type | Description |
|-------|------|-------------|
| `execution_type` | string | One of: `MARKET`, `LIMIT`, `STOP_LIMIT`, `BRACKET`, `LIMIT_CANCEL`, `LIMIT_EDIT`, `FLAT_ALL` |
| `trade_pair_id` | string | Asset identifier (e.g. `BTCUSD`, `EURUSD`) |
| `order_type` | string | `LONG`, `SHORT`, or `FLAT` |
| `leverage` | float | Position size as a multiplier of account size |
| `value` | float | Position size in USD notional |
| `quantity` | float | Position size in base currency units |
| `limit_price` | float | Execution price for LIMIT and STOP_LIMIT orders |
| `stop_price` | float | Trigger price for STOP_LIMIT orders |
| `stop_condition` | string | Trigger direction for STOP_LIMIT: `GTE` or `LTE` |
| `stop_loss` | float | Static stop loss price |
| `take_profit` | float | Take profit price |
| `trailing_stop` | object | Dynamic trailing stop — `{"trailing_percent": 0.02}` or `{"trailing_value": 500}` |
| `bracket_orders` | array | List of bracket order entries (see below) |
| `bracket_pct` | float | Fraction of the open position to close on BRACKET trigger — `[0, 1]`. BRACKET only; mutually exclusive with size fields. |
| `order_uuid` | string | Client-provided UUID (auto-generated if omitted): 1–128 characters from `A-Z a-z 0-9 _ - : .` |

**Size fields:** Exactly one of `leverage`, `value`, or `quantity` must be specified (except BRACKET and FLAT orders). BRACKET orders additionally accept `bracket_pct` as an alternative size specifier.

**Market hours:** which execution types are accepted and filled depends on the asset class and session (equities night session, pre-market, regular session, after-hours). See [Market Hours and Order Types](miner.md#market-hours-and-order-types).

---

## Execution Types

### MARKET

Executes immediately at the current market price.

**Required:** `trade_pair_id`, `order_type`, one size field

```json
{
  "execution_type": "MARKET",
  "trade_pair_id": "BTCUSD",
  "order_type": "LONG",
  "value": 1000.0
}
```

#### FLAT (close position)

```json
{
  "execution_type": "MARKET",
  "trade_pair_id": "BTCUSD",
  "order_type": "FLAT"
}
```

#### With static stop loss and take profit

Stop loss and take profit create a bracket order that fires when price crosses the threshold.

```json
{
  "execution_type": "MARKET",
  "trade_pair_id": "BTCUSD",
  "order_type": "LONG",
  "value": 1000.0,
  "stop_loss": 90000.0,
  "take_profit": 110000.0
}
```

Rules:
- LONG: `stop_loss` < fill price < `take_profit`
- SHORT: `take_profit` < fill price < `stop_loss`

#### With trailing stop

A trailing stop dynamically adjusts the stop loss as price moves favorably. `stop_loss` and `trailing_stop` can coexist — the more protective value is used.

```json
{
  "execution_type": "MARKET",
  "trade_pair_id": "BTCUSD",
  "order_type": "LONG",
  "value": 1000.0,
  "trailing_stop": {"trailing_percent": 0.02}
}
```

```json
{
  "execution_type": "MARKET",
  "trade_pair_id": "BTCUSD",
  "order_type": "LONG",
  "quantity": 0.01,
  "trailing_stop": {"trailing_value": 500},
  "take_profit": 110000.0
}
```

`trailing_stop` fields:
- `trailing_percent` — distance as a fraction of best price (e.g. `0.02` = 2%). Must be `0 < x < 1`.
- `trailing_value` — distance in quote currency units (e.g. `500` = $500). Must be `> 0`.

Trailing SL computation:
| Direction | trailing_percent | trailing_value |
|-----------|-----------------|----------------|
| LONG | `best_price × (1 - pct)` | `best_price - value` |
| SHORT | `best_price × (1 + pct)` | `best_price + value` |

When both `stop_loss` and `trailing_stop` are set:
- LONG: effective SL = `max(stop_loss, trailing_sl)`
- SHORT: effective SL = `min(stop_loss, trailing_sl)`

#### With explicit bracket orders

Use `bracket_orders` for multiple independent bracket entries or when specifying different sizes per bracket.

```json
{
  "execution_type": "MARKET",
  "trade_pair_id": "BTCUSD",
  "order_type": "LONG",
  "value": 1000.0,
  "bracket_orders": [
    {"stop_loss": 90000.0, "value": 500.0},
    {"take_profit": 110000.0, "value": 500.0}
  ]
}
```

Each bracket entry requires at least one of `stop_loss`, `take_profit`, `trailing_percent`, or `trailing_value`. Size is optional — use `leverage`, `value`, `quantity`, or `bracket_pct` (fraction of live position at trigger time). If no size is specified, `bracket_pct` defaults to `1.0` (full close).

---

### LIMIT

Places a resting order that fills when price reaches `limit_price`.

**Required:** `trade_pair_id`, `order_type`, one size field, `limit_price`

```json
{
  "execution_type": "LIMIT",
  "trade_pair_id": "BTCUSD",
  "order_type": "LONG",
  "value": 1000.0,
  "limit_price": 95000.0
}
```

Price validation:
- LONG: `stop_loss` < `limit_price` < `take_profit`
- SHORT: `take_profit` < `limit_price` < `stop_loss`
- SL validation is skipped when `trailing_stop` is set (SL computed at fill time)

Limit orders can be submitted at any time, including while the market is closed. They fill once the market is open.

**Equities in the night session (21:00–04:00 ET, Sunday to Thursday nights before a trading day), pre-market (04:00–09:30 ET) and after-hours (16:00–20:00 ET):** LIMIT is the only execution type that fills. The order fills at exactly `limit_price` when a round-lot trade (100+ shares) on the Nasdaq Basic feed prints at or through it after the order was placed: at or below `limit_price` for LONG, at or above for SHORT. There is no immediate fill on submission. Bracket orders attached via SL/TP are created on fill but do not trigger until the regular session.

#### With SL/TP (creates bracket on fill)

```json
{
  "execution_type": "LIMIT",
  "trade_pair_id": "BTCUSD",
  "order_type": "LONG",
  "value": 1000.0,
  "limit_price": 95000.0,
  "stop_loss": 90000.0,
  "take_profit": 105000.0
}
```

#### With trailing stop

```json
{
  "execution_type": "LIMIT",
  "trade_pair_id": "BTCUSD",
  "order_type": "LONG",
  "value": 1000.0,
  "limit_price": 95000.0,
  "trailing_stop": {"trailing_percent": 0.02}
}
```

#### With multiple bracket entries (creates brackets on fill)

```json
{
  "execution_type": "LIMIT",
  "trade_pair_id": "BTCUSD",
  "order_type": "LONG",
  "value": 1000.0,
  "limit_price": 95000.0,
  "bracket_orders": [
    {"stop_loss": 90000.0, "value": 500.0},
    {"take_profit": 105000.0, "value": 500.0}
  ]
}
```

---

### STOP_LIMIT

A stop-limit order combines a stop trigger with a limit execution. When the market hits `stop_price` (per `stop_condition`), a LIMIT order at `limit_price` is created. This gives control over worst-case execution price after a breakout/breakdown trigger.

**Required:** `trade_pair_id`, `order_type`, one size field, `stop_price`, `stop_condition`, `limit_price`

```json
{
  "execution_type": "STOP_LIMIT",
  "trade_pair_id": "BTCUSD",
  "order_type": "LONG",
  "value": 1000.0,
  "stop_price": 100000.0,
  "stop_condition": "GTE",
  "limit_price": 98000.0
}
```

`stop_condition` values:
- `GTE` — trigger when market price >= `stop_price`
- `LTE` — trigger when market price <= `stop_price`

Price validation:
- `stop_price` > 0, `limit_price` > 0
- `limit_price` can be above or below `stop_price` — it controls the worst-case fill price after the stop triggers
- `stop_loss` < `limit_price` < `take_profit` (LONG) or `take_profit` < `limit_price` < `stop_loss` (SHORT)

#### With SL/TP (creates bracket when the spawned limit order fills)

```json
{
  "execution_type": "STOP_LIMIT",
  "trade_pair_id": "BTCUSD",
  "order_type": "LONG",
  "value": 1000.0,
  "stop_price": 100000.0,
  "stop_condition": "GTE",
  "limit_price": 98000.0,
  "bracket_orders": [
    {"stop_loss": 93000.0, "take_profit": 115000.0}
  ]
}
```

#### Lifecycle

1. Order is stored as `STOP_LIMIT_UNFILLED`
2. Daemon checks if market price satisfies `stop_condition` against `stop_price`
3. When triggered, stop-limit is marked `STOP_LIMIT_FILLED` and a child LIMIT order is created with UUID `{parent_uuid}-limit`
4. The child limit order follows normal LIMIT lifecycle (may fill immediately if price is at or past `limit_price`)
5. `bracket_orders` are forwarded to the child and created when the child fills

#### Notes

- Stop-limit orders are **never filled immediately** on submission — they always wait for the daemon
- The trigger uses mid price (average of bid and ask)
- Equities: only triggers during the regular session (09:30–16:00 ET), not in the night session, pre-market or after-hours
- `FLAT` order type is not supported
- Cancellable via `LIMIT_CANCEL` while unfilled
- Editable via `LIMIT_EDIT` while unfilled
- Counts toward the max unfilled orders limit

---

### BRACKET

Sets a stop loss / take profit on an **existing open position**. Requires an open position for the trade pair.

**Required:** `trade_pair_id`, at least one of `stop_loss`, `take_profit`, `trailing_stop`

Size is optional — omit to close the entire position when triggered (equivalent to `bracket_pct: 1.0`).

Equities: stop loss, take profit and trailing stops only trigger during the regular session (09:30–16:00 ET), not in the night session, pre-market or after-hours.

```json
{
  "execution_type": "BRACKET",
  "trade_pair_id": "BTCUSD",
  "stop_loss": 90000.0,
  "take_profit": 110000.0
}
```

#### With `bracket_pct` (partial close)

Use `bracket_pct` to close a fraction of the **live position size** at trigger time. The percentage is resolved against `net_quantity` under the position lock at fill time, not at submission time.

```json
{
  "execution_type": "BRACKET",
  "trade_pair_id": "BTCUSD",
  "bracket_pct": 0.5,
  "stop_loss": 90000.0
}
```

```json
{
  "execution_type": "BRACKET",
  "trade_pair_id": "BTCUSD",
  "bracket_pct": 1.0,
  "take_profit": 110000.0
}
```

Rules:
- `bracket_pct` must be between `0` and `1` inclusive.
- Mutually exclusive with `leverage`, `value`, and `quantity`.
- When no size field is provided, `bracket_pct` defaults to `1.0` (full position close).

#### With explicit size

```json
{
  "execution_type": "BRACKET",
  "trade_pair_id": "BTCUSD",
  "value": 500.0,
  "stop_loss": 90000.0
}
```

#### With trailing stop

```json
{
  "execution_type": "BRACKET",
  "trade_pair_id": "BTCUSD",
  "trailing_stop": {"trailing_percent": 0.02},
  "take_profit": 110000.0
}
```

#### With multiple bracket entries

```json
{
  "execution_type": "BRACKET",
  "trade_pair_id": "BTCUSD",
  "bracket_orders": [
    {"stop_loss": 90000.0, "bracket_pct": 0.5},
    {"take_profit": 110000.0, "bracket_pct": 0.5}
  ]
}
```

---

### LIMIT_CANCEL

Cancels one or all pending limit/bracket orders.

#### Cancel all orders for a specific pair

```json
{
  "execution_type": "LIMIT_CANCEL",
  "trade_pair_id": "BTCUSD",
  "order_uuid": "ALL"
}
```

#### Cancel all limit orders across all pairs

```json
{
  "execution_type": "LIMIT_CANCEL",
  "order_uuid": "ALL"
}
```

#### Cancel a specific order by UUID

```json
{
  "execution_type": "LIMIT_CANCEL",
  "order_uuid": "your-order-uuid"
}
```

#### Cancel multiple orders by UUID

```json
{
  "execution_type": "LIMIT_CANCEL",
  "order_uuid": "uuid-one,uuid-two,uuid-three"
}
```

---

### LIMIT_EDIT

Modifies an existing pending limit or bracket order. The `order_uuid` must match an existing unfilled order.

**Required:** `trade_pair_id`, `order_uuid`

#### Edit a limit order price

```json
{
  "execution_type": "LIMIT_EDIT",
  "trade_pair_id": "BTCUSD",
  "order_uuid": "your-order-uuid",
  "order_type": "LONG",
  "value": 1000.0,
  "limit_price": 94000.0
}
```

#### Edit a bracket order

```json
{
  "execution_type": "LIMIT_EDIT",
  "trade_pair_id": "BTCUSD",
  "order_uuid": "your-order-uuid",
  "stop_loss": 89000.0,
  "take_profit": 111000.0
}
```

---

### FLAT_ALL

Closes open positions across all trade pairs.

Bracket orders (stop loss / take profit) are cancelled only on the trade pairs of the positions it closes. A position it leaves open, because it is not listed or because its close did not go through (its market is closed, for example), keeps its bracket orders.

A FLAT_ALL by position UUID can be resent with the same UUIDs: for a listed position that is already closed, the bracket orders still resting on its trade pair are cancelled, unless a position is open on that trade pair. This clean-up is best effort: only the first 100 listed UUIDs that are not open are looked up, and if a lookup or a cancel fails, those bracket orders are left in place. Resending `ALL` only acts on the positions that are open at that moment.

#### Close all open positions

```json
{
  "execution_type": "FLAT_ALL",
  "order_uuid": "ALL"
}
```

#### Close specific positions by position UUID

```json
{
  "execution_type": "FLAT_ALL",
  "order_uuid": "position-uuid-one,position-uuid-two"
}
```

---

## `bracket_orders` Entry Format

Each entry in `bracket_orders` supports:

| Field | Description |
|-------|-------------|
| `stop_loss` | Static stop loss price |
| `take_profit` | Take profit price |
| `trailing_percent` | Trailing distance as fraction of best price |
| `trailing_value` | Trailing distance in quote currency |
| `leverage` | Close size as leverage |
| `value` | Close size in USD |
| `quantity` | Close size in base units |
| `bracket_pct` | Fraction of the live position to close `[0, 1]`. Mutually exclusive with size fields. |

At least one price field (`stop_loss`, `take_profit`, `trailing_percent`, or `trailing_value`) is required. If no size is specified, `bracket_pct` defaults to `1.0` (closes the full position).

---

## Notes

- `order_uuid` is auto-generated if not provided. Providing your own UUID enables later cancellation by UUID.
- A client-provided `order_uuid` must be 1–128 characters from `A-Z a-z 0-9 _ - : .` (not `.` or `..`); otherwise the order is rejected and not retried. The same applies to each UUID of a comma-separated FLAT_ALL / LIMIT_CANCEL list and to each `order_uuid` set in `bracket_orders`.
- `trailing_stop` keeps only `trailing_percent` / `trailing_value`, and each `bracket_orders` entry only `stop_loss`, `take_profit`, `trailing_percent`, `trailing_value`, `leverage`, `value`, `quantity`, `bracket_pct` and `order_uuid`; other fields are dropped. Their price and size values must be finite numbers (or null), as must every top-level price and size field; each bracket's `bracket_pct` is in [0, 1].
- At most 10 `bracket_orders` entries per order (`ValiConfig.MAX_BRACKET_ORDERS_PER_ORDER`). An order's brackets count toward the 100 unfilled limit orders per miner: an order is refused if the unfilled orders plus the order itself (LIMIT) and its brackets would exceed 100.
- `subaccount_id`, when set, must be a non-negative integer. One signing hotkey may send at most 1,200 orders per minute across all its accounts (`ValiConfig.ORDER_SENDER_RATE_LIMIT_PER_MINUTE`); each account keeps its own limit of 10 per minute.
- `FLAT` order type on MARKET closes the position without specifying size — it closes the full open position.
- MARKET orders (including FLAT) are rejected when the trade pair's market is closed, and for equities during the night session, pre-market and after-hours. FLAT_ALL skips positions whose market is closed or in the night session/pre-market/after-hours, and closes the rest.
- Bracket orders created from a market/limit fill use the parent order's UUID as a prefix: `{parent_uuid}-bracket-{i}`.
- Trailing stop best price is tracked per tick and persisted to disk (rate-limited to once per minute).
