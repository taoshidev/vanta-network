# Entity Miner

Trading on Vanta Network is subject to the [Network Terms](../README.md#network-terms) (manipulation and security abuse lead to elimination and blacklisting).

Entity miners are a type of participant in the Vanta Network distinct from regular miners. Rather than operating a single trading account, an entity creates and manages multiple **subaccounts** — each acting as an independent trader competing in the network.

The **entity hotkey** identifies the operator on the validator. Under it, the entity creates **subaccounts** that submit orders and earn incentives. Each subaccount is identified by a **synthetic hotkey** in the format `{entity_hotkey}_{subaccount_id}` (e.g., `5GhDr..._0`, `5GhDr..._1`). These synthetic hotkeys participate in trading exactly like regular miners.

**Key rule: Entity hotkeys cannot submit orders directly. Only subaccounts can place trades.**

An entity can also register as a **permissionless entity miner** (PEM): a venue that relays orders its traders sign themselves, where each trader is a miner with their own hotkey rather than a subaccount. The two are roles of the same entity, and one hotkey can hold both. See [Permissionless Entity Miners](#permissionless-entity-miners).

## Basic Rules

1. Entity hotkeys must be registered on the Bittensor network and have sufficient Theta collateral.
2. An entity pays a one-time registration fee of **1,000 Theta** for each role it registers (`entity_miner`, `permissionless_entity_miner`), permanently slashed on registration.
3. Each subaccount requires collateral proportional to its account size (see [Collateral Requirements](#collateral-requirements)).
4. Each subaccount selects an asset class (`crypto`, `forex`, `equities`, `commodities`, `hl_all`, or `all_markets`) at creation. It **cannot be changed by the entity**; the one exception is promotion onto a pro account, which moves the subaccount to `all_markets` (see [Pro account size](#pro-account-size)). HyperLiquid-linked subaccounts always use `hl_all`.
5. New subaccounts enter a **challenge period** with stricter thresholds; HL-linked subaccounts also trade at reduced leverage during it (see [Challenge Period](#challenge-period--subaccount-lifecycle)).
6. Entity hotkeys **cannot place orders**. Orders must be submitted using the subaccount's synthetic hotkey.
7. Subaccounts follow the same trading rules as regular miners: uni-directional positions, leverage limits, market hours and per-session order types ([Market Hours and Order Types](miner.md#market-hours-and-order-types)), rate limits, etc. That includes the ban on latency arbitrage: each subaccount is scored on its own fills and gets its own [speed bump](miner.md#latency-arbitrage-and-the-speed-bump), which holds every request sent for it for 3 seconds and shows as `speed_bump` on the subaccount dashboard. HL-linked subaccounts are not scored and never get one.
8. A maximum of **100 entities** can be registered on the network at any time, counted by hotkey: an entity holding both roles counts once, and a permissionless entity miner holding no other role that has closed or been blacklisted does not count.
9. Each entity supports multiple subaccounts.
10. **CRITICAL**: Never reuse synthetic hotkeys from eliminated subaccounts. Eliminated synthetic hotkeys are permanently blacklisted.
11. Subaccounts are eliminated for inactivity: a subaccount in any trading bucket — `SUBACCOUNT_CHALLENGE`, `SUBACCOUNT_FUNDED`, `SUBACCOUNT_ALPHA`, or any pro bucket — that goes **60 days** without submitting a single order is eliminated with reason `INACTIVE`, the same rule applied to regular miners. This does not apply to the entity hotkey itself, which never submits orders.

## Permissionless Entity Miners

A permissionless entity miner is a venue or order router. It runs its own interface and infrastructure, onboards traders, and relays the orders they sign to the validators. Anyone can run one.

Its traders are **not subaccounts**. Each trader is a miner with their own hotkey registered on the subnet, trading on the [standard account track](miner.md#standard-account-track) under that hotkey and paid by the network directly. The PEM never holds a trader's keys or collateral, and posts no collateral for them.

### Registering the role

```bash
# A new entity, or an entity miner adding the role
vanta entity register --wallet-name <wallet> --wallet-hotkey <entity> --role permissionless_entity_miner --take 0.2
```

- The role costs **1,000 Theta** (`ValiConfig.PERMISSIONLESS_ENTITY_MINER_REGISTRATION_FEE`), slashed from the entity's collateral, whether the hotkey is new or already registered as an entity miner. An entity miner registers the role with the same command; a PEM adds the entity miner role with `--role entity_miner` (the default), for its own fee. An entity that is already registered pays the fee from the collateral its subaccounts do not require (its balance less their cross-margin requirement); with less than the fee there, registration is refused.
- A hotkey with an elimination on record, for any reason, cannot register the role, since validators refuse the orders an eliminated relay sends. That includes a hotkey that was deregistered and registered again, whose `DEREGISTERED` elimination stays until it is reverted. It is refused before any fee is taken, and the refusal names the elimination's reason. Register the role with a hotkey that has not been eliminated, or contact the team if you believe the elimination is in error.
- Vanta Partner affiliates can register the role **without the 1000 theta fee**. Reach out to the team if you are interested in becoming a Vanta Partner.
- A successful registration returns the entity's validator API key (`api_key`), the same one `vanta entity apikey` / `POST /request-api-key` returns.
- `--take` is the PEM's profit share of the PnL its traders make through it: from **20%** (`ValiConfig.PEM_MIN_TAKE`) to **100%** (`ValiConfig.PEM_MAX_TAKE`), both included; a take outside that range is refused. It is set at registration and cannot be changed yet.
- The hotkey goes to the `ENTITY` bucket, like any entity: it receives the entity dust weight and cannot place orders. A hotkey holding only this role cannot create subaccounts.

### How traders join

The PEM's interface creates the trader's keys **on the trader's device** and prepares each step; the trader's keys sign it, and the PEM may submit it. Every step uses the network's existing endpoints, which accept a request from any sender as long as the trader's key signed it.

| Step | What is signed | Submitted to |
|------|----------------|--------------|
| Register the hotkey on the subnet | The trader's coldkey (`register_limit`; with a burn, in one `utility.batch_all` with it) | The chain |
| Deposit collateral | The trader's coldkey signs the stake transfer extrinsic | `POST /collateral/deposit` |
| Or, instead of the deposit, burn the theta | The trader's coldkey signs `add_stake_burn` (or `burn_alpha`) on its hotkey and this subnet, alone or in a `utility.batch_all` with the registration; an EVM wallet may instead call the staking precompile | The chain |
| Open the standard account | The trader's coldkey signs the opening request, naming the PEM as `referral_hotkey`, with the burn's extrinsic hash in `burn_extrinsics` when the theta was burned (it can be signed with the burn, before it is submitted) | `POST /account/open`, with `burn_blocks` once the burn is finalized |
| Withdraw collateral | The trader's coldkey signs the withdrawal request | `POST /collateral/withdraw` |

These endpoints check the `version` field against `ValiConfig.VANTA_CLI_MINIMUM_VERSION`, so a PEM's client sends a version at or above it. See [validator_rest_server.md](validator_rest_server.md).

**Onboarding on a burn.** With a burn instead of a deposit, onboarding is two signatures the trader makes in the browser, in order: the registration and the burn (one `utility.batch_all` of `register_limit` and `add_stake_burn`, sized from the `for_burn` quote's `burn_theta` plus about 1%, which is given before the hotkey is registered), then the opening, which names the signed burn by its extrinsic hash. The PEM's backend can then do the rest without the trader: submit the extrinsic, wait for its block to be finalized and the hotkey to show in the metagraph (read every minute), and post the opening with `burn_blocks`. Until then the opening is refused with `"retry": true`, and the same request may be posted again as it is, for an hour and across a restart of the validator's REST server, so a retry never needs the trader; only a refusal with `"retry": false` does (a burn short by more than 5% needs a top-up of `shortfall_theta` and a new opening). Act on `retry` and `code`, not the wording ([Opening refusal codes](validator_rest_server.md#opening-refusal-codes)). The validator reads the burn from the chain, so the account opens on what was actually burned; it sends nothing on the trader's behalf, so there is no deposit queue and no outcome to guess. Burn only for a size whose `can_open` is true in the `for_burn` quote (it is false for `over_cap`, a hotkey already used or eliminated, and `pending_opening`, an opening on deposited collateral being completed). A burn a PEM pays for from its own wallet is the trader's hotkey's once on chain, whatever the opening names. `GET /api/health` names the build (`commit`, `subnet_version`) and when the server started. See [Burning the theta yourself](validator_rest_server.md#burning-the-theta-yourself).

**Referral.** The PEM that brings a trader in is recorded on the trader's account when it opens: the trader's coldkey signs the PEM's hotkey as `referral_hotkey` in the opening request (`vanta account open --referral <pem_hotkey>`). The mothership checks that it holds this role, is not eliminated and is not the trader's own hotkey, and refuses the opening otherwise, before anything is burned or locked. The referral never changes: it stays the PEM's for as long as the account is open, whichever terminal the trader's orders go through, and a trader who wants another PEM opens a new account. Accounts opened without one, including every account opened before referrals existed, have no referral.

### Relaying orders

1. The trader's device builds the order payload, which names the trader, the PEM's hotkey as `relay_hotkey`, the netuid and the time, and signs it with the trader's hotkey. The format is in [pem_envelope.md](pem_envelope.md).
2. The PEM posts the payload and signature unchanged to its entity miner's `POST /api/pem/submit-order` ([entity_miner_rest_server.md](entity_miner_rest_server.md#relay-a-traders-order)), which sends them to the validators in `SendSignal`.
3. The validator checks the trader's signature, that the sender is the PEM the payload names, holds the role and is not eliminated, the netuid, that the payload is at most 60 seconds old, and that the trader is registered. It then processes the order as the trader's, under the trader's account rules, rate limit and [speed bump](miner.md#latency-arbitrage-and-the-speed-bump) (not the PEM's). Each signed payload is accepted once.

Every order the trader places through the PEM records the PEM as `relay_hotkey`, and so do the orders that follow from it: limit and stop-limit fills, brackets, and the closes of a `FLAT_ALL`. The terminal share follows these orders: each week it goes to the PEMs whose orders realized the trader's profit (see below).

### Closing and the blacklist

- A PEM closes itself for good with `vanta entity close` (`POST /entity/close`, signed by its coldkey). An admin may also **blacklist** it (`POST /admin/entity-blacklist`), and lift the blacklist later.
- While closed or blacklisted, a PEM keeps its role, but validators refuse the orders it relays (`relay_deactivated`), traders cannot name it as their referral, and its referral and terminal shares are paid to no one (they go to the other miners). A PEM holding no other role frees its entity slot.
- A lifted blacklist restores all of that, including the shares of the weeks it was blacklisted. A close is never undone.
- An entity miner role the hotkey also holds, and its subaccounts, are not affected.

### Profit share

A trader's gross weekly payout F (its realized PnL above the high-water mark, scaled and withheld as for any standard account, before the account's miner share: 80% for an account opened from 2026-12-12 00:00 UTC on, 100% before) is split, recomputed at every weight setting:

- **Referral**: the PEM named at opening is paid (`pem_take` − 1%) × F, whichever terminal the trader used that week.
- **Terminal**: 1% × F (`ValiConfig.PEM_TERMINAL_SHARE`) goes to the PEMs that relayed the trader's orders, in proportion to the profit each one's orders realized that week. A PEM whose orders lost on balance gets none of it. The part earned by orders the trader sent directly, and all of it in a week no group made a profit, is paid to no one: it goes to the other miners, as any weight not owed does.
- **Trader**: F less what the PEMs are paid, but at most its miner share of F and, with a referral, at most (1 − `pem_take`) × F. On the 80% miner share, a 20% take leaves the trader 80% (referral 19%, relays 1%), a 30% take 70% (referral 29%), a 100% take nothing. With no referral the trader keeps 80% and a relay is paid its 1% from the other 20%. An account opened before 2026-12-12 00:00 UTC (100% miner share) keeps 80% with a 20% referral, and with no referral 99% when a relay earned the 1%, else all of it.

For example, a trader on the 80% miner share with a 20% referral and a gross payout F of $1,000, whose week realized $300 through PEM A, −$100 through A, $100 through PEM B and $200 sent directly: the referral is paid $190, A $4 (200 of the 500 in profit), B $2, the trader $800, and the remaining $4 (the direct orders' part of the 1%) goes to the other miners.

A PEM is paid its shares as emission to its own hotkey, the way a standard account is paid: its weight is capped at what it is still owed, a week's shortfall carries to the next, and when the week's emissions do not cover everything owed it is cut pro rata like everyone else. A hotkey that is also an entity miner counts the emission it receives against its subaccounts' payout and its shares in proportion to what each is owed. Shares are paid only while the PEM is active and registered on the subnet: a closed or blacklisted PEM's shares are paid to no one (its traders still keep at most their miner share; a lifted blacklist is owed the weeks it missed again), and one that is not registered is owed them until it is.

A PEM reads the traders that named it as their referral with `GET /entity/<pem_hotkey>/traders`, and its shares by week and trader with `GET /entity/<pem_hotkey>/splits`, and what it received each day against them, with the traders and weeks each day paid, with `GET /entity/<pem_hotkey>/splits?by=day` ([validator_rest_server.md](validator_rest_server.md#get-a-pems-traders)), with its own API key or hotkey signature.

**Reading traders' data.** On the endpoints that return one hotkey's data (`/miner/<hotkey>`, `/miner-positions/<hotkey>`, the ledgers, `/orders/<hotkey>`, ...), a PEM's validator API key (`vanta entity apikey`, tier 200) or its hotkey's signature reads the PEM itself and its traders: every account that named it as its referral, and every hotkey with an order it relayed ([validator_rest_server.md](validator_rest_server.md#reading-one-hotkeys-data)). Any other hotkey answers `403`. The bulk endpoints (`/miner-positions`, `/validator-checkpoint`, `/statistics`, ...) are not scoped: the key reads them at its tier, every miner included.

## Collateral Requirements

Collateral is denominated in **Theta**, deposited via the Vanta CLI. Entity miners must hold theta for two distinct purposes: one-time fees (a registration fee per subaccount, and a promotion fee when a subaccount moves onto a pro account), and an ongoing cross-margin requirement based on open positions.

### Registration Fee

When a subaccount is created, the registration fee is burned from the entity's collateral balance. The price per dollar of account size (CPT, USD per theta) depends on the bucket the subaccount is created into and the drawdown limit it chooses. Standard and Hyperliquid-linked subaccounts are priced the same.

| Created into | Priced by | CPT | Fee at $100,000 | Fee at $10,000 |
|---|---|---|---|---|
| Entity registration (one-time, per role) | — | — | 1,000 Theta | — |
| `SUBACCOUNT_CHALLENGE` or `PRO_CHALLENGE_DIRECT` | 5% daily loss limit (default) | 2,000 | 50 Theta | 10 Theta |
| `SUBACCOUNT_CHALLENGE` or `PRO_CHALLENGE_DIRECT` | 3% daily loss limit | 3,333.33 | 30 Theta | 6 Theta |
| Instant Funded (`SUBACCOUNT_FUNDED` or `PRO_CHALLENGE_FROM_STANDARD`) | 5% EOD limit | 533.33 | 187.5 Theta | 37.5 Theta |
| Instant Funded (`SUBACCOUNT_FUNDED` or `PRO_CHALLENGE_FROM_STANDARD`) | 8% EOD limit (default) | 400 | 250 Theta | 50 Theta |

A subaccount created into a pro bucket also pays the [pro promotion fee](#pro-promotion-fee) at creation.

### Registration Fee Formula

```
required_theta = account_size / CPT

CPT (standard)       = 2,000 at a 5% daily loss limit, 3,333.33 at 3%   (ValiConfig.STD_REG_CPT)
CPT (Instant Funded) = 533.33 at a 5% EOD limit, 400 at 8%              (ValiConfig.INSTANT_REG_CPT)
Both are halved for an account_size ≤ $10,000                           (ValiConfig.REG_CPT_HALVING_THRESHOLD)
```
If the entity's balance is below the required theta, subaccount creation is rejected immediately. Otherwise the subaccount is created with `status = "pending"` and collateral is burned asynchronously — transitioning to `active` on success or `failed` if the balance is insufficient.

### Pro Promotion Fee

Moving a subaccount onto a pro account of size `P` from a standard account of size `S` costs:

```
promotion_fee_theta = max(0, P / PRO_REG_CPT - S / STD_REG_CPT)

PRO_REG_CPT = 4,000 at a 5% daily loss limit, 6,666.67 at 3%   (ValiConfig.PRO_REG_CPT)
STD_REG_CPT = 2,000 at a 5% daily loss limit, 3,333.33 at 3%   (always the full rate, never the halved one)
P ≥ 2 × S                                                      (ValiConfig.PRO_ACCOUNT_SIZE_MIN_MULTIPLE)
```

Both CPTs are taken at the subaccount's own daily loss limit, so a pro account of exactly twice the standard size costs nothing. The credit is what registering the standard size costs at today's full rate, whatever the subaccount actually paid to register. `ValiConfig.promotion_fee_theta` computes it.

- The fee is charged when the pro account goes live: on entering `PRO_CHALLENGE_DIRECT` or `PRO_CHALLENGE_FROM_STANDARD`, not on entering `PRO_CHALLENGE_TRANSITION`.
- It is charged only when the account size actually changes. Moving a subaccount between pro buckets at the size it already trades (an admin move, for example) charges nothing, even if the fee formula has changed since it paid.
- Only the increase over a promotion fee already charged is billed, so re-entering the pro track at a size already paid for is free.
- An Instant Funded subaccount created into `PRO_CHALLENGE_FROM_STANDARD` pays it at its fixed 3% daily loss limit, on top of its Instant Funded registration fee.
- Collateral-exempt subaccounts pay nothing. Subaccount creation does not accept `collateral_exempt`, so only subaccounts already exempt are.
- An [auto-promoted](#auto-promotion) subaccount pays nothing, and its move is not checked against the entity's collateral.

| Promotion ($100,000 → $500,000) | Fee |
|---|---|
| 5% daily loss limit | 125 − 50 = **75 Theta** |
| 3% daily loss limit | 75 − 30 = **45 Theta** |
| Instant Funded, created into `PRO_CHALLENGE_FROM_STANDARD`, 5% EOD | 187.5 + 45 = **232.5 Theta** (registration included) |
| Instant Funded, created into `PRO_CHALLENGE_FROM_STANDARD`, 8% EOD | 250 + 45 = **295 Theta** (registration included) |

### Cross-Margin Requirement

After subaccounts are funded, the entity must maintain enough theta on-chain to cover the combined open-position exposure of all *earning* subaccounts — `SUBACCOUNT_FUNDED`, `SUBACCOUNT_ALPHA`, `PRO_FUNDED`, `PRO_CHALLENGE_TRANSITION` and `PRO_CHALLENGE_FROM_STANDARD` (`MinerBucket.is_subaccount_earning`). Each one's margin is capped at **5%** of its account size, whatever daily loss limit it chose. Theta is held at **46.67 USD per theta** (exactly 140 / 3, `ValiConfig.MARGIN_CPT`), except in `PRO_FUNDED`, which holds **93.33 USD per theta** (280 / 3, `ValiConfig.PRO_MARGIN_CPT`). A standard account growing into pro (`PRO_CHALLENGE_FROM_STANDARD` reached by promotion) holds its standard margin times its [payout multiplier](#traders-who-have-already-passed-the-standard-challenge): **twice** it at the 2x a subaccount created before the promotion rules start is paid, or 1.3, 1.5 or 2 times it at the multiplier fixed with the pro size of one created at or after; an Instant Funded account in the same bucket is paid at 1x and holds 1x. The challenge buckets (`SUBACCOUNT_CHALLENGE` and `PRO_CHALLENGE_DIRECT`) are fully exempt, and do not require or consume any margin collateral.

Incoming orders from funded subaccounts are blocked if the projected required collateral would exceed the entity's deposited balance. The validator reads deposited balances from an on-chain cache refreshed every ~30 minutes — if the cache has no entry for the entity, orders are rejected.

Collateral is slashed proportionally to realized losses each time a position closes at a loss, up to a maximum of 5% of the subaccount's account size, at the **same rate as its margin** — so the most a subaccount can ever be slashed is exactly the margin it holds. If a subaccount is eliminated, all remaining collateral headroom is slashed in a single call. Withdrawals are rejected if they would leave the entity below its current cross-margin requirement.

Full margin at a glance ($100,000 standard account, $500,000 pro account; 46.67 and 93.33 are the exact 140 / 3 and 280 / 3):

| State | Margin held (= maximum slash) |
|---|---|
| Standard funded, `PRO_CHALLENGE_TRANSITION`, `SUBACCOUNT_ALPHA` | 5,000 / 46.67 = **107.14 Theta** |
| Grow (`PRO_CHALLENGE_FROM_STANDARD` reached by promotion) | 2 × 5,000 / 46.67 = **214.29 Theta**; created at or after the promotion rules start: 1.3, 1.5 or 2 × 5,000 / 46.67 = **139.29**, **160.71** or **214.29 Theta** |
| Instant Funded (`SUBACCOUNT_FUNDED` or `PRO_CHALLENGE_FROM_STANDARD`) | 5,000 / 46.67 = **107.14 Theta** |
| `PRO_FUNDED` | 25,000 / 93.33 = **267.86 Theta** |
| `SUBACCOUNT_CHALLENGE`, `PRO_CHALLENGE_DIRECT` | 0 |

`PRO_CHALLENGE_FROM_STANDARD` is margined on the standard account size it came from; the pro account's margin lands when it reaches `PRO_FUNDED`.

### Cross-Margin Formulas

Per-subaccount margin (USD):

```
max_slash_usd      = account_size × 5% (the bucket's intraday drawdown threshold)
remaining_headroom = max_slash_usd - cumulative_slashed_usd
margin_usd         = min(total_open_position_value, remaining_headroom)
```

Per-subaccount margin (theta), and entity-level required collateral (theta):

```
margin_theta   = margin_usd × multiplier / CPT          (ValiConfig.margin_theta)

CPT            = 93.33 in PRO_FUNDED, else 46.67
multiplier     = the subaccount's payout multiplier in PRO_CHALLENGE_FROM_STANDARD
                 (2 growing from standard funded, or the one fixed with the pro size for a
                 subaccount created at or after the promotion rules start; 1 Instant Funded), else 1

required_theta = sum(margin_theta across all earning subaccounts)
```

<details>
<summary><strong>Collateral System Details</strong></summary>

### Cross-Margin Example

Entity has three standard subaccounts. `MARGIN_CPT = 46.67`, intraday drawdown threshold `= 5%`.

| Subaccount | Account Size | Max Slash (5%) | Cum. Slashed | Remaining Headroom | Open Position Value | Margin (USD) | Margin (theta) |
|-----------|-------------|---------------|-------------|-------------------|---------------------|-------------|---------------|
| A (funded)     | $100,000    | $5,000        | $2,000      | $3,000             | $50,000             | $3,000       | 64.3 theta   |
| B (funded)     | $25,000     | $1,250        | $0          | $1,250             | $800                | $800         | 17.1 theta    |
| C (challenge)  | $50,000     | $2,500        | $0          | $2,500             | $30,000             | **$0** (exempt) | 0 theta   |
| **Total**  |             |               |             |                    |                     |             | **81.4 theta** |

### Order Blocking Formula

```
margin_delta_usd   = min(current_position + new_position, headroom) - min(current_position, headroom)
margin_delta_theta = margin_theta(margin_delta_usd)    (the ordering subaccount's CPT and multiplier)
projected_required = current_required_theta + margin_delta_theta

if projected_required > deposited_theta → ORDER REJECTED
```

### Slashing on Position Close

```
cumulative_realized_loss += abs(realized_pnl)
target_slash  = min(cumulative_realized_loss, max_slash_usd)
slash_delta   = target_slash - cumulative_slashed
slash_theta   = margin_theta(slash_delta)            (the same CPT and multiplier as the margin)

if slash_delta > 0:
    slash_miner_collateral(entity_hotkey, slash_theta)
    cumulative_slashed += slash_delta
```

**Example** (\$25,000 standard funded account, 5% intraday threshold → \$1,250 max slash, `MARGIN_CPT = 46.67`):

| Trade | Loss   | Cum. Loss | Target Slash | Cum. Slashed | Slash Delta | Theta Slashed |
|-------|--------|-----------|-------------|-------------|-------------|---------------|
| 1     | $400   | $400      | $400        | $0          | $400        | 8.6 theta |
| 2     | $500   | $900      | $900        | $400        | $500        | 10.7 theta |
| 3     | $600   | $1,500    | $1,250 (cap)| $900        | $350        | 7.5 theta (eliminated) |

The same losses on a `PRO_FUNDED` account slash half the theta (`/ 93.33`), and on a Grow account the theta times its payout multiplier (`× 2 / 46.67`, or `× 1.3`, `× 1.5` or `× 2` for a subaccount created at or after the promotion rules start).

### Slashing on Elimination

```
remaining = max_slash_usd - cumulative_slashed
slash_on_realized_loss(entity_hotkey, hotkey, remaining)
```

### Withdrawal Check

```
balance_after = current_balance - withdrawal_amount

if balance_after < required_theta → WITHDRAWAL REJECTED
```

If the entity has no open positions, `required_theta = 0` and the full balance is withdrawable.

### Configuration Reference

| Config Key | Value | Description |
|-----------|-------|-------------|
| `STD_REG_CPT` | {5%: 2,000, 3%: 10,000 / 3 (3,333.33)} | USD per theta for standard registration, keyed by daily loss limit |
| `INSTANT_REG_CPT` | {5%: 1,600 / 3 (533.33), 8%: 400} | USD per theta for Instant Funded registration, keyed by EOD limit |
| `PRO_REG_CPT` | {5%: 4,000, 3%: 20,000 / 3 (6,666.67)} | USD per theta of pro account size in the promotion fee |
| `REG_CPT_HALVING_THRESHOLD` | $10,000 | Account sizes at or below this register at half the standard and Instant Funded CPT |
| `PRO_ACCOUNT_SIZE_MIN_MULTIPLE` | 2 | A pro account is at least this multiple of its standard account |
| `MAX_PRO_ACCOUNT_SIZE` | $1,000,000 | Maximum USD pro account size |
| `MAX_SUBACCOUNT_ACCOUNT_SIZE` | $100,000 | Maximum USD account size per subaccount |
| `ENTITY_MAX_SUBACCOUNTS` | 10,000 | Maximum subaccounts per entity |
| `FUNDED_INTRADAY_DRAWDOWN_THRESHOLD` | 5% | Intraday drawdown threshold; also the slash/margin cap applied to earning subaccounts |
| `MARGIN_CPT` | 140 / 3 (46.67) | USD of margin (and of realized loss slashed) per theta, every earning bucket but `PRO_FUNDED` |
| `PRO_MARGIN_CPT` | 280 / 3 (93.33) | USD of margin (and of realized loss slashed) per theta in `PRO_FUNDED` |
| `ENTITY_COLLATERAL_CACHE_REFRESH_S` | 1800 | Seconds between on-chain collateral cache refreshes (30 min) |

</details>

## Challenge Period & Subaccount Lifecycle

Every new subaccount enters a challenge period. The lifecycle is:

```
pending → active → [SUBACCOUNT_CHALLENGE] → [SUBACCOUNT_FUNDED]
                                ↓
                           eliminated
```

| Stage | Bucket | Description |
|---|---|---|
| SUBACCOUNT_CHALLENGE | 1× dust | Challenge phase — no payout (HL-linked: reduced leverage) |
| SUBACCOUNT_FUNDED | earning | Passed challenge — earns payouts |
| eliminated | — | Permanently removed from competition |

### Challenge Period Requirements

**To pass the challenge period**, a subaccount must achieve:

| Asset Class                           | Minimum Return Required |
|----------------------------------------|-------------------------|
| Forex                                  | ≥ 8%                    |
| Crypto, Equities, Commodities, HL All  | ≥ 10%                   |

Passing is evaluated continuously — a subaccount is promoted once its equity, unrealized PnL included, has met the threshold on every challenge-period refresh for 3 minutes (`ChallengePeriodManager.PROMOTION_HOLD_MS`), so a bad price tick cannot promote it. A refresh below the threshold starts the hold over. Assessment runs automatically via the validator's EntityServer daemon every 5 minutes.

**Elimination during challenge:** Each subaccount is assigned a drawdown rule set at creation (`drawdown_criteria`), which is fixed for the life of the subaccount:
- **Trailing** (default): eliminated if intraday drawdown from the day's opening equity, or drawdown from the end-of-day equity high-water mark, reaches **5%**.
- **Static**: eliminated if equity (including unrealized PnL) drops more than **5%** below the subaccount's starting balance, or if intraday drawdown from the day's opening equity reaches **5%** (same intraday drawdown check as trailing, with a flat 5% threshold).

**Day-open balance:** for standard subaccounts (not HL-linked, not Instant Funded), the intraday drawdown in both rule sets is measured from the day's opening **balance** instead of the opening equity: equity cannot drop more than the threshold below the balance at 00:00 UTC. This applies in `SUBACCOUNT_CHALLENGE`, `SUBACCOUNT_FUNDED` and `PRO_CHALLENGE_TRANSITION`. A position carried overnight at a loss therefore leaves less room that day, and one carried at a gain leaves more.

**Intraday drawdown threshold (daily loss limit):** a subaccount may choose its own intraday drawdown threshold at creation (`intraday_drawdown_threshold`): **3%** or **5%**, sent as a decimal (`0.03` or `0.05`; the allowed values are `ValiConfig.SUBACCOUNT_INTRADAY_DRAWDOWN_VALUES`). It replaces the intraday drawdown threshold above. If omitted, each bucket keeps its default threshold.

### Leverage Limits

Standard subaccounts carry a `leverage_tier` (1 = Base, 2 = Boost I, 3 = Boost II), set at creation (default 1) and changeable later (see [Change Leverage Tier](#change-leverage-tier)). Challenge and funded share the same limits, and account size does not change them. All values are multiples of the subaccount balance; an order is capped by the tightest of the per-pair, per-class and portfolio limits.

Per-pair positional leverage:

| Pairs | Tier 1 | Tier 2 | Tier 3 |
|---|---|---|---|
| Crypto majors (BTC, ETH) | 1.5x | 2x | 7x |
| SOL, XRP, DOGE | 1.5x | 2x | 4x |
| All other coins | 0.5x | 0.75x | 1.5x |
| FX EURUSD, AUDUSD, USDCAD, USDCHF | 10x | 15x | 25x |
| FX, all other pairs except the NZD crosses | 10x | 15x | 20x |
| FX NZD crosses (EURNZD, GBPNZD, NZDJPY, AUDNZD, NZDCAD, NZDCHF) | 5x | 7.5x | 10x |
| Indices SP500, XYZ100 | 2.5x | 4x | 8x |
| Indices EWY | 1x | 1.5x | 3x |
| Commodities GOLD, WTI, COPPER, NATGAS | 1.5x | 2x | 6x |
| Commodities SILVER, PLATINUM | 1.5x | 2x | 4x |
| Equities | 0.5x | 1x | 2x |

Per-class and portfolio caps:

| | Tier 1 | Tier 2 | Tier 3 |
|---|---|---|---|
| Crypto | 1.5x | 2x | 10x |
| Forex | 10x | 15x | 30x |
| Commodities | 1.5x | 2x | 6x |
| Indices | 3x | 6x | 8x |
| Equities | 1x | 2x | 4x |
| Portfolio (`all_markets`) | 15x | 20x | 40x |

Single-class subaccounts (`crypto`, `forex`, `equities`, `commodities`) use their class row as the portfolio cap. The tables live in `ValiConfig.STANDARD_*_LEVERAGE_BY_TIER`; `GET /trade-pairs` on the validator exposes the per-pair values under `standard_positional_leverage_by_tier` and the class and portfolio caps under `standard_leverage_tiers`.

Standard subaccounts created before tiers existed have no stored `leverage_tier` and keep a **grandfathered floor** until the entity sets one: every per-pair, class and portfolio limit is the higher of the legacy-curve value they already had (tier 1 in challenge, then by account size, see below) and the Tier 1 (Base) value, so the tier rollout lowered nothing. Such a subaccount reports a negative `tier` from `GET /subaccounts/<synthetic_hotkey>/limits`, minus its legacy tier (`-1` in challenge, `-2` once funded), and `GET /trade-pairs` publishes the floor rows under those keys next to `1` to `3`; the limits payload also carries the resolved per-pair caps in `positional_leverage`. Moving it to a tier needs a flat book only if that tier would lower one of these limits (see [Change Leverage Tier](#change-leverage-tier)).

**Legacy curve.** HL-linked subaccounts keep the legacy tier 1 to 4 curve below: **Tier 1** during `SUBACCOUNT_CHALLENGE`, then by account size once promoted, using the same $200K / $1M breakpoints as regular miners (see [miner.md](miner.md#leverage-limits)).

| Tier | Bucket                                                      | Crypto | Forex | Commodities | Equities | HL All | All Markets |
|------|--------------------------------------------------------------|--------|-------|-------------|----------|--------|-------------|
| 1    | HL-linked, SUBACCOUNT_CHALLENGE (any size)                   | 2.0x   | 5.0x  | 2.0x        | 1.0x     | 4.0x   | 6.0x        |
| 2    | HL-linked FUNDED, <$200K                                     | 2.0x   | 10.0x | 2.0x        | 1.5x     | 7.0x   | 12.0x       |
| 3    | HL-linked FUNDED, $200K–$1M                                  | 3.0x   | 15.0x | 3.0x        | 2.0x     | 10.0x  | 18.0x       |
| 4    | HL-linked FUNDED, ≥$1M                                       | 4.0x   | 20.0x | 4.0x        | 2.0x     | 12.0x  | 24.0x       |

### Pro account leverage

**Pro accounts run neither curve above.** They have their own flat table with no tier dimension: account size does not change it, and every pro bucket gets the same limits. `PRO_CHALLENGE_TRANSITION` is the exception — it still trades the standard account, so it keeps the standard tier tables.

Per-pair positional leverage (multiples of balance):

| Asset class | Leverage | Pairs |
|---|---|---|
| Crypto | 10x | BTC, ETH |
| | 5x | SOL, XRP, DOGE |
| | 2x | HYPE, SUI, BNB, kPEPE, ADA, ZEC, LINK, LTC, AVAX, TRX |
| Equities | 2.5x | all pro-tradable US stocks and ETFs |
| Commodities | 8x | WTI, COPPER, GOLD, NATGAS |
| | 5x | SILVER, PLATINUM |
| Indices | 10x | SP500, XYZ100 |
| | 5x | EWY |
| Forex | 30x | EURUSD, AUDUSD, USDCAD, USDCHF |
| | 20x | the other 18 majors and crosses |
| | 10x | the six NZD crosses (EURNZD, GBPNZD, NZDJPY, AUDNZD, NZDCAD, NZDCHF) |

Per-asset-class and portfolio caps:

| Crypto | Equities | Commodities | Indices | FX | Portfolio |
|---|---|---|---|---|---|
| 12x | 6x | 8x | 10x | 40x | 50x |

All of these apply to **gross** exposure — offsetting positions never free up room. A pro-tradable pair the table does not name falls back to `ValiConfig.PRO_DEFAULT_POSITIONAL_LEVERAGE` (1x).

The tables live in `ValiConfig.PRO_*`. `GET /trade-pairs` publishes the per-pair value as `pro_positional_leverage` and the caps under the `pro` block; `GET /subaccounts/<synthetic_hotkey>/limits` reports which curve a given subaccount is on (`tier_curve`, with `tier` null for pro).

### Correlated-exposure caps (pro accounts only)

On top of the per-pair, per-class and portfolio caps, a pro account's exposure is capped across *correlated* instruments:

| Group | Cap (multiple of balance) |
|---|---|
| Each of USD, EUR, GBP, JPY, CHF, CAD, AUD, NZD | 30x |
| Each equity sector (11 GICS sectors) | 4x |
| US index — `SP500USDC`, `XYZ100USDC`, `SPY`, `QQQ`, `IWM`, `DIA` combined | 10x |

Three rules matter for sizing:
- **Per side, never netted.** Gross long and gross short are capped independently, so a group may carry up to its full cap in each direction at once, and an offsetting position never frees room on the opposite side.
- **Against `balance`, not `account_size`.** The live balance (account size + realized PnL − fees).
- **Only on open/increase.** Closes and reductions are never checked against these caps.

A long forex pair contributes `+1` to its base currency and `−1` to its quote, for the eight capped currencies only — so `USDMXN` contributes a USD leg alone, and `XAUUSD`/`XAGUSD` (both forex) contribute a `−1` USD leg. Equities contribute one sector leg; broad-market and country ETFs belong to no sector. `GET /trade-pairs` publishes each pair's `exposure_group` and `correlation_legs`, and the caps under `pro.correlation_limits`, so a client never has to reproduce these assignments.

An order that would breach a cap is **clamped to the room left**, not rejected; it is only rejected when there is no room at all, with `" exposure cap "` in the message. When a cap does shrink an order, the order response carries `binding_cap` naming it.

`HL All` and `All Markets` apply to multi-class subaccounts (Hyperliquid-linked and standard subaccounts using those asset classes, respectively) as the overall cap across all asset classes; single-class subaccounts (crypto, forex, equities, commodities) use only their own column.

### After the Challenge Period

Once in SUBACCOUNT_FUNDED, the subaccount keeps the same `drawdown_criteria` it was created with:
- **Trailing** (default): the same two rules as regular miners — eliminated at a **5%** intraday drawdown from the day's opening equity, or an **8%** drawdown from the end-of-day equity high-water mark. Subaccounts registered before the cutoffs in `ValiConfig.FUNDED_V0_CUTOFF_MS` / `FUNDED_V1_CUTOFF_MS` keep the looser thresholds they were registered under.
- **Static**: still eliminated at **5%** below starting balance, or **5%** intraday drawdown from the day's opening equity, same thresholds as during challenge — this rule set does not loosen after funding.

A subaccount that chose an `intraday_drawdown_threshold` at creation keeps that value as its intraday threshold instead of the 5% above. Standard subaccounts keep measuring it from the day's opening balance (see [Day-open balance](#challenge-period-requirements) above).

A standard funded subaccount that meets the [auto-promotion](#auto-promotion) criteria is moved onto the pro track automatically.

### Account Types

By default a subaccount is created as `standard` in `SUBACCOUNT_CHALLENGE`. Creation can instead
place it directly in `SUBACCOUNT_FUNDED` or `PRO_CHALLENGE_FROM_STANDARD` (both Instant Funded, below)
or `PRO_CHALLENGE_DIRECT` through the `bucket` field (`ValiConfig.SUBACCOUNT_CREATION_BUCKETS`;
HL-linked subaccounts only `SUBACCOUNT_CHALLENGE` and `SUBACCOUNT_FUNDED`). Otherwise a pro account is reached by promoting an
existing subaccount through `POST /api/promote`, or by [auto-promotion](#auto-promotion) of a
standard funded one.

Pro accounts run on a parallel bucket track with their own leverage tables, carry, stock-borrow and
margin-interest rates, drawdown thresholds, correlated-exposure caps, and permitted trade pairs.
Hyperliquid *subaccounts* have no pro tier (a request to promote one onto the pro track is
refused), but the pro universe itself is not Vanta-only: its crypto, commodities and indices pairs
are all Hyperliquid-sourced. Note that the pro fee schedule
applies only to Vanta-sourced positions (`position.py` gates it on `src == VANTA`), so HL-sourced
pro positions pay live HL funding plus the standard schedule.

| Bucket                        | Account traded | Earns payouts | Payout basis            |
|-------------------------------|----------------|---------------|-------------------------|
| `PRO_CHALLENGE_TRANSITION`    | standard       | yes           | standard account size   |
| `PRO_CHALLENGE_FROM_STANDARD` | pro            | yes           | 2x standard account size (1x for Instant Funded; 1.3x, 1.5x or 2x if created at or after the promotion rules start) |
| `PRO_CHALLENGE_DIRECT`        | pro            | no            | —                       |
| `PRO_FUNDED`                  | pro            | yes           | pro account size        |

#### Pro account size

There is no network default pro account size. The entity picks it in the `pro_account_size` of the
promotion request. The network accepts any finite positive amount up to **$1,000,000**
(`ValiConfig.MAX_PRO_ACCOUNT_SIZE`) that is at least **twice** the subaccount's own standard account
size (`ValiConfig.PRO_ACCOUNT_SIZE_MIN_MULTIPLE`). The entity pays the
[pro promotion fee](#pro-promotion-fee) for it out of its collateral. The preset amounts offered in
the Command Center are a UI choice, not a network rule. An [auto-promoted](#auto-promotion)
subaccount is the exception: the network sets its size, free of the fee.

- **Entering the pro track** (`SUBACCOUNT_FUNDED` → `PRO_CHALLENGE_TRANSITION`, or
  `SUBACCOUNT_CHALLENGE` → `PRO_CHALLENGE_DIRECT`) requires a size.
- **Moving within the pro track** (`PRO_CHALLENGE_TRANSITION` → `PRO_CHALLENGE_FROM_STANDARD`) keeps
  the recorded size, or takes a new one (still within the allowed range) when the request sends one.
  A recorded size is never re-checked, so a subaccount granted a size under an earlier rule finishes
  its journey on it.
- **Standard buckets** never record a pro size.

The granted size is published as `subaccount_info.pro_account_size` in the v2 subaccount dashboard
(`GET /v2/entity/subaccount/<synthetic_hotkey>` and the websocket dashboard stream): null until the
subaccount is first offered the pro track.

Promoting into a bucket that trades the pro account (`PRO_CHALLENGE_DIRECT` or
`PRO_CHALLENGE_FROM_STANDARD`) also moves the subaccount's asset class to `all_markets`, whatever it
was registered under: the pro universe spans every asset class and a single-class subaccount could
otherwise reach only part of it. `PRO_CHALLENGE_TRANSITION` is still on the standard account, so it
keeps its registered class.

Every pro bucket is subject to two drawdown rules:
- **Daily loss limit:** equity cannot drop **5%** below the day's opening equity at any point during the day, or the subaccount's chosen `intraday_drawdown_threshold` (3% or 5%) if it set one at creation, except in `PRO_FUNDED`, which always uses 5%. Checked continuously.
- **EOD trailing loss limit:** end-of-day equity cannot drop **8%** below the end-of-day equity high-water mark. Evaluated once per UTC day against the midnight snapshot, not in real time — an intraday dip below the mark that recovers before midnight does not breach.

`PRO_CHALLENGE_TRANSITION` is still trading the standard account, so it keeps the `SUBACCOUNT_FUNDED` rules instead. Instant Funded accounts replace both limits until `PRO_FUNDED` (see below).

#### Instant Funded

An Instant Funded subaccount skips the standard challenge: it is created straight into a funded
bucket and earns payouts from its first day. It comes in two forms:

| | Not eligible for Pro | Eligible for Pro |
|---|---|---|
| Created with | `"bucket": "SUBACCOUNT_FUNDED"` | `"bucket": "PRO_CHALLENGE_FROM_STANDARD"` |
| Subaccount types | standard and HL-linked | standard only |
| Trades | `account_size` | `pro_account_size` (required, at least 2 × `account_size`) |
| Paid on | `account_size` | `account_size / pro_account_size × PnL` (payout scale 1.0) |
| Pro track | never: the `SUBACCOUNT_FUNDED` → `PRO_CHALLENGE_TRANSITION` hop is refused | reaches `PRO_FUNDED` by passing the [pro challenge](#passing-the-pro-challenge) |
| Fee | [Instant Funded registration](#registration-fee) | Instant Funded registration + [promotion fee](#pro-promotion-fee) at 3% |

Both forms share:

- **`account_size`** is the funded account it is paid on ($25K, $50K or $100K in the Command Center).
- **Drawdown limits:** the daily loss limit is fixed at **3%**
  (`ValiConfig.INSTANT_FUNDED_INTRADAY_DRAWDOWN_THRESHOLD`; any other
  `intraday_drawdown_threshold` is rejected). The EOD high-water-mark limit is **5%** or **8%**
  (`eod_hwm_threshold`, `ValiConfig.SUBACCOUNT_EOD_DRAWDOWN_VALUES`; omitted keeps 8%), and it sets
  the registration price: `account_size / 533.33` at 5%, `account_size / 400` at 8%. Breaching
  either limit eliminates. `drawdown_criteria` must be `"trailing"`: the static rules never check the
  EOD high-water mark.
- **Margin:** 5% of `account_size` at 46.67 USD per theta, the same as any standard funded account.

The eligible form runs the pro challenge in every other respect: pro leverage, `all_markets`, the pro
universe and the promotion criteria. Its payout scale is fixed at `1.0`
(`ValiConfig.GROW_DIRECT_CREATION_PAYOUT_MULTIPLIER`) rather than the multiplier of a standard-to-pro
transition, and is not selectable. **After passing**, it is in `PRO_FUNDED`: it is paid on the pro
account size, and both creation-time limits are dropped for the pro defaults, a **5%** daily loss
limit and an **8%** EOD limit. From then on it follows every `PRO_FUNDED` rule.

`eod_hwm_threshold` is accepted only for the two Instant Funded buckets, and every pro bucket requires
`pro_account_size`. All creation options are fixed for the life of the subaccount.

#### Traders who have already passed the standard challenge

A `SUBACCOUNT_FUNDED` trader offered a pro account is moved to `PRO_CHALLENGE_TRANSITION`, a
pass-through stage on their existing standard account. Entering it force closes every open position
and cancels every pending limit order on the standard account, while it is still in
`SUBACCOUNT_FUNDED`, so the PnL realized by the close is earned there. The transition lasts 1ms
(`ValiConfig.PRO_TRANSITION_DURATION_MS`): the next challenge-period refresh, within seconds, moves
the trader to `PRO_CHALLENGE_FROM_STANDARD`, resizes the account to the pro account size and
restarts the ledgers. The entity can also take that hop itself (`POST /api/promote`). If the hop
fails (for instance, the entity's collateral cannot cover the promotion fee), the trader stays in
the transition and every later refresh retries it.

Throughout `PRO_CHALLENGE_FROM_STANDARD` the trader trades the larger pro account but is paid on
**twice** the size of the standard account they came from:
`PRO_TRANSITION_PAYOUT_MULTIPLIER × standard_account_size / pro_account_size × PnL`, with the
multiplier at `2.0`. So $5K of eligible PnL on a $500K pro account pays a $100K standard account
`(5K / 500K) × 2 × 100K = $2K`. A soft breach (all-time Calmar) does **not** withhold their payout
during either of these two buckets. Scaling stops once they reach `PRO_FUNDED`.

A subaccount created at or after 2026-11-14 00:00 UTC is
paid instead at the multiplier fixed when its pro size is granted: the one of its
[auto-promotion](#auto-promotion)'s multiple, 1.3 at 3x, 1.5 at 5x and 2.0 at 10x
(`ValiConfig.AUTO_PROMOTION_PAYOUT_MULTIPLIERS`), or 1.3 when the entity grants the pro size itself
through `POST /api/promote`, whatever the size. It never changes afterwards, and the margin follows it.

##### Risk score

Every fill also measures the account's risk score, which does not depend on whether the trade wins or loses:

```
risk score = Σ (position leverage × risk weight) / daily loss limit
```

A position's leverage is its entry value over the account balance, and its risk weight is its asset class's
(`ValiConfig.RISK_WEIGHTS`, `ValiConfig.RISK_BUCKET_BY_CATEGORY`):

| Risk bucket | Risk weight | Asset classes |
| --- | --- | --- |
| Low | 2% | Forex, indices |
| Medium | 5% | Equities |
| High | 10% | Crypto, commodities |

Long and short positions both count and never offset each other, and price moves between fills do not change it.
A $100,000 balance long $50,000 of BTC (0.5x, High) and short $200,000 of EUR/USD (2x, Low) on a 5% daily loss
limit scores `(0.5 × 10% + 2 × 2%) / 5% = 1.8`. The highest value after any fill is `peak_risk_leverage` in the
account data (before the division) and `peak_risk_score` in the
[auto-promotion progress](validator_rest_server.md#auto-promotion-progress); it starts over with every new account.

A subaccount created at or after 2026-11-14 00:00 UTC whose risk score reached
`ValiConfig.AUTO_PROMOTION_RISK_SCORE_THRESHOLD` at any time as a funded account is granted its pro size as
usual but paid at a multiplier of 1.0 (`ValiConfig.AUTO_PROMOTION_RISK_PAYOUT_MULTIPLIER`) in the pro challenge,
whether it is auto-promoted or promoted through `POST /api/promote`. The threshold is not set yet (`None`): the
score is measured and shown, and no multiplier changes until it is.

#### Auto-promotion

The network also moves standard funded subaccounts onto the pro track by itself, with no entity
request. Only a standard subaccount in `SUBACCOUNT_FUNDED` that was created through
`SUBACCOUNT_CHALLENGE` is eligible: Instant Funded and HL-linked subaccounts are never auto-promoted.
The entity cannot refuse it.

A subaccount qualifies on whichever of two paths it meets first:

| Path | Requirements | Pro account size |
|---|---|---|
| Fast track | Equity, unrealized PnL included, at least 10% above the account size (less for a subaccount created at or after the promotion rules start, below), held there for 3 minutes | 3x the standard account size |
| Steady track | All of: at least 60 full days on its funded ledger, equity more than 3% above the account size, return consistency of at most 50%, and all-time Calmar of at least 1.5 | 5x the standard account size, or 10x at a Calmar of at least 2.0 |

Meeting both on the same check takes the larger multiple. The thresholds are the
`ValiConfig.AUTO_PROMOTION_*` values.

- **Balance and equity** are the funded account's own, which starts at its account size when it
  becomes funded. Balance is the account size plus realized PnL and dividends, net of fees; equity adds
  the unrealized PnL of open positions.
  Both paths read equity, so open gains count as well as open losses.
- **The fast track for a subaccount created at or after the promotion rules start**
  (`ValiConfig.SUBACCOUNT_PROMOTION_RULES_START_MS`): 3% in the first week from its first order as a
  funded account, 5% in the second week and 10% after that
  (`ValiConfig.AUTO_PROMOTION_FAST_TRACK_WEEKLY_RETURNS`), and 3% in any week once its leverage use
  has reached 50% at any time as a funded account (`ValiConfig.AUTO_PROMOTION_FAST_TRACK_LEVERAGE_USE`).
  Leverage use is the larger of the open positions' entry value over the portfolio cap and the
  highest asset class's over that class's cap, each on the balance; it is measured after every fill and fee,
  and its peak is `peak_leverage_use` in the subaccount's account data.
- **The fast track's hold**: equity must stay at or above the line on every challenge-period refresh
  for 3 minutes (`ChallengePeriodManager.AUTO_PROMOTION_FAST_TRACK_HOLD_MS`), so a bad price tick
  cannot trigger it. A refresh below the line starts the hold over.
- **Return consistency** and **all-time Calmar** are measured as in the
  [pro challenge](#passing-the-pro-challenge), over the funded account. Calmar's drawdown is the
  largest drop of live equity below the end-of-day equity high-water mark, and it ratchets. Time
  before a validator began tracking it live is replayed from the perf ledger's lowest equity in each
  checkpoint.
- The paths are checked on every challenge-period refresh.
- **Progress** on both paths is the `auto_promotion` section of the subaccount's dashboard: the fast
  track's line in force, the first order its weeks are counted from, since when the equity has held,
  and the steady track's measurements, as of the last refresh (see
  [Auto-promotion Progress](validator_rest_server.md#auto-promotion-progress)).

Once it qualifies:

1. It moves to `PRO_CHALLENGE_TRANSITION` with the pro account size above. As in any transition
   (see [above](#traders-who-have-already-passed-the-standard-challenge)), every open position is
   force closed and every pending limit order cancelled on entry. The entity can take the next hop
   itself with `POST /api/promote`, but only without a `pro_account_size`: the network has set the
   size, and a request that sends one is rejected.
2. On the next challenge-period refresh it moves to `PRO_CHALLENGE_FROM_STANDARD`: the account is
   resized to the pro account size and the ledgers restart. From then on it is
   like any subaccount promoted there, paid at twice its standard account size and holding twice its
   standard margin (see [Cross-Margin Requirement](#cross-margin-requirement)), or, if it was created
   at or after the promotion rules start, at the multiplier of its multiple, with the margin to match.
3. No [promotion fee](#pro-promotion-fee) is charged, and the entity's collateral is not checked for
   the move.

A subaccount is auto-promoted at most once.

#### Traders who have not passed the standard challenge

A `SUBACCOUNT_CHALLENGE` trader offered a pro account is moved to `PRO_CHALLENGE_DIRECT` and starts
the pro challenge from scratch on the pro account. They earn no payouts until `PRO_FUNDED`, so a soft
breach has nothing to withhold while they are in this bucket.

#### Passing the pro challenge

Promotion from a pro challenge bucket to `PRO_FUNDED` requires all of:

- **90 full calendar days since the account's first trade.** Counted from the ledger, which starts
  at the first order on the pro account, so sitting in the bucket without trading earns nothing and
  the partial first and current days do not count.
- **6% return** on the account, read on the lower of balance and equity, so open losses count and
  open gains do not, and held on every challenge-period refresh for 3 minutes
  (`ChallengePeriodManager.PROMOTION_HOLD_MS`). This is the only promotion that does not read equity
  alone. Missing this target only prevents promotion — pro buckets have no time limit, so it never
  eliminates the trader.
- **All-time Calmar of at least 1.75** — realized return since the start of the challenge divided by
  the max drawdown over the same period. Max drawdown is the largest drop of live account equity
  below the end-of-day equity high-water mark, so it tracks real-time equity against the marks
  snapshotted at prior UTC midnights. It ratchets: once reached, it never recovers.
- **Return consistency of at most 20%** — after capping each day's profit at 1.5%, no single day may
  account for more than 20% of the account's total return. The total is the sum of these capped daily
  returns, with losing days counted in full. This one is a promotion gate only.

All-time Calmar is also a **soft breach**: in `PRO_FUNDED` (`MinerBucket.soft_breach_applies`),
breaching it defers that week's payout without eliminating the trader. It resolves by continuing to
trade until the ratio recovers past its threshold. Calmar is measured over the account's whole
history from the first day of the challenge onward, so a funded account keeps the ratio it passed
with. Return consistency is **not** a soft breach: it decides whether a trader reaches `PRO_FUNDED`
and nothing after that, so a funded trader's lumpy week is still paid in full.

Passing the pro challenge **keeps the account**, but starts it flat. Every open position is force
closed and every pending limit order cancelled while the account is still in the pro challenge, and
it enters `PRO_FUNDED` 1ms later. Balance, equity and every ledger carry over; unlike the two hops
*onto* a pro account, this one wipes nothing. What resets is the payout basis: the high-water mark rebases at the
promotion, so returns earned during the challenge move the balance but are never paid at pro scale.
A `PRO_CHALLENGE_DIRECT` trader is therefore paid nothing for the challenge, and a
`PRO_CHALLENGE_FROM_STANDARD` trader keeps what they were already paid at standard scale without
being paid for it a second time.

Calmar is evaluated continuously rather than only when a checkpoint closes. Any UTC day on which it
is broken at any point is recorded, and a payout week containing even one such day is deferred in
full — a breach that heals before the next 12-hour checkpoint still holds the week. The deferred
amount is released on the first later week that is clean and still on the pro track.

#### Failing the pro challenge

Both drawdown rules are hard breaches on every pro bucket: breaching either in
`PRO_CHALLENGE_DIRECT`, `PRO_CHALLENGE_FROM_STANDARD` or `PRO_FUNDED` eliminates the subaccount
outright — there is no fall back to the standard track. A breach in `PRO_CHALLENGE_TRANSITION` is
judged against the standard funded account it is still trading, and also eliminates.

Missing the 6% return target or a soft breach never eliminates: pro buckets have no time limit, so a
trader who has not passed simply stays in the challenge bucket.

#### Testnet overrides

The promotion criteria are read from `ValiConfig` once at import and can be overridden on a testnet
validator through environment variables of the same name. Each value must be a positive number; the
validator logs a warning for every override in force.

These values move consensus — they decide promotions and the weekly penalties the weight
calculator reads — so an override is only honored when `PTN_ALLOW_CONFIG_OVERRIDES=1` is also set.
A knob present without that flag fails the import rather than quietly changing the validator, and a
validator started on netuid 8 (mainnet) with any of these names in its environment refuses to run.

| Environment variable | Default | Controls |
|----------------------|---------|----------|
| `PRO_CHALLENGE_MINIMUM_DAYS` | `90` | Full trading days required in a pro challenge bucket before promotion (integer, at most 3650). |
| `PRO_CHALLENGE_RETURNS_THRESHOLD_DEFAULT` | `0.06` | Return required for promotion, applied to every asset class. |
| `PRO_CHALLENGE_CALMAR_THRESHOLD` | `1.75` | Minimum all-time Calmar for promotion; also the soft-breach line. |
| `PRO_CHALLENGE_DAILY_CONSISTENCY_THRESHOLD` | `0.2` | Maximum return consistency for promotion. Promotion only — it is not a soft breach. |

## Getting Started

### Prerequisites

- Python 3.10+
- [Bittensor](https://github.com/opentensor/bittensor#install)

### 1. Install Vanta

Clone the repository:

```bash
git clone https://github.com/taoshidev/vanta-network.git
cd vanta-network
```

Create and activate a virtual environment:

```bash
python3 -m venv venv
. venv/bin/activate
```

Install dependencies:

```bash
export PIP_NO_CACHE_DIR=1
pip install -r requirements.txt
python3 -m pip install -e .
```

### 2. Create Wallets

Create a coldkey and hotkey for your entity:

```bash
btcli wallet new_coldkey --wallet.name <wallet>
btcli wallet new_hotkey --wallet.name <wallet> --wallet.hotkey <entity>
```

Save your mnemonics.

### 3. Register on the Subnet

Register your entity hotkey on the subnet:

```bash
# Mainnet (netuid 8)
btcli subnet register --wallet.name <wallet> --wallet.hotkey <entity>

# Testnet (netuid 116)
btcli subnet register --wallet.name <wallet> --wallet.hotkey <entity> --subtensor.network test --netuid 116
```

| Environment | Netuid |
|---|---|
| Mainnet | 8 |
| Testnet | 116 |

### 4. Add Stake

Before depositing Theta collateral, add TAO stake for your hotkey:

```bash
# Mainnet
btcli stake add --wallet.name <wallet> --wallet.hotkey <entity>

# Testnet
btcli stake add --wallet.name <wallet> --wallet.hotkey <entity> --subtensor.network test
```

### 5. Deposit Collateral

Deposit Theta collateral via the Vanta CLI. You need at least **1,000 Theta** to register an entity, plus additional Theta for each subaccount you plan to create.

```bash
# Mainnet
vanta collateral deposit --wallet-name <wallet> --wallet-hotkey <entity> --amount <theta>

# Testnet
vanta collateral deposit --wallet-name <wallet> --wallet-hotkey <entity> --amount <theta> --network test
```

Check your balance:

```bash
vanta collateral list --wallet-name <wallet> --wallet-hotkey <entity>
```

Withdraw collateral:

```bash
vanta collateral withdraw --wallet-name <wallet> --wallet-hotkey <entity> --amount <theta>
```

### 6. Register the Entity

Register your entity hotkey on the validator. This costs **1,000 Theta** (permanently slashed):

```bash
# Mainnet
vanta entity register --wallet-name <wallet> --wallet-hotkey <entity>

# Testnet
vanta entity register --wallet-name <wallet> --wallet-hotkey <entity> --network test
```

`vanta entity register`, `vanta entity apikey` and subaccount creation need the latest vanta-cli; the validator answers an older client's request with a 400 asking to update.

On success, the entity hotkey is assigned to the `ENTITY` bucket and receives a baseline 4× dust weight in the incentive system.

To register as a [permissionless entity miner](#permissionless-entity-miners) instead, or to add that role to a registered entity, pass `--role permissionless_entity_miner --take <share>`. Each role costs its own 1,000 Theta.

### 7. Obtain Validator API Key

Registration already returns your validator API key (shown by `vanta entity register`); the command below returns the same key again if you need it. This key authenticates the entity miner gateway's WebSocket connection to the validator, which is required for real-time subaccount dashboard streaming.

```bash
# Mainnet
vanta entity apikey --wallet-name <wallet> --wallet-hotkey <entity>

# Testnet
vanta entity apikey --wallet-name <wallet> --wallet-hotkey <entity> --network test
```

The command prints your API key. Store it — you will need it in `miner_secrets.json` as `validator_api_key`. Running the command again returns the same key (idempotent).

The key reads only your own entity: on the validator's [one-hotkey endpoints](validator_rest_server.md#reading-one-hotkeys-data) (`/miner/<hotkey>`, `/miner-positions/<hotkey>`, the ledgers, the subaccount dashboards, ...) it reaches your entity hotkey and its subaccounts (`{entity_hotkey}_{N}`) and answers `403` for anyone else's. Your entity hotkey's signature reads the same data without the key, e.g. `vanta miner dashboard --subaccount 0`.

### 8. Configure Miner Secrets

Create `mining/miner_secrets.json` with your wallet credentials (copy `mining/miner_secrets_example.json` as a starting point, which also documents the optional USDC auto-payout fields):

```json
{
  "wallet_name": "your_wallet_name",
  "wallet_hotkey": "your_hotkey_name",
  "wallet_password": "your_wallet_password",
  "validator_url": "your_validator_rest_url",
  "validator_ws_url": "your_validator_ws_url",
  "validator_api_key": "your_validator_api_key"
}
```

| Field | Description |
|---|---|
| `wallet_name` | Bittensor wallet name |
| `wallet_hotkey` | Bittensor hotkey name |
| `wallet_password` | Wallet coldkey password (used for signing subaccount creation requests) |
| `validator_url` | Validator REST API URL (required for the dashboard and USDC payout daemon) |
| `validator_ws_url` | Validator WebSocket URL (required for real-time dashboard streaming) |
| `validator_api_key` | API key for the validator WebSocket connection (obtained via `vanta entity apikey`) |

To register your entity miner's public endpoint URL with the validator, add:

```json
{
  "entity_endpoint_url": "https://your-domain.com:8088"
}
```

Or set the `ENTITY_MINER_ENDPOINT_URL` environment variable instead.

### 9. Configure Your Own API Key

Requests *to* your entity miner gateway (order submission, subaccount creation, dashboard endpoints) are authenticated separately, against `vanta_api/api_keys.json` — not `miner_secrets.json`. Create it (copy `vanta_api/api_keys_example.json` as a starting point):

```json
{
  "my_api_key": {
    "key": "your_api_key",
    "tier": 100
  }
}
```

Send this key as the `Authorization` header on requests to your gateway (see [entity_miner_rest_server.md](entity_miner_rest_server.md)).

### 10. Run the Miner

Run the miner with the `--entity-miner` flag to enable the Entity Miner Gateway:

```bash
# Mainnet
python neurons/miner.py \
  --netuid 8 \
  --wallet.name <wallet> \
  --wallet.hotkey <entity> \
  --entity-miner

# Testnet
python neurons/miner.py \
  --netuid 116 \
  --subtensor.network test \
  --wallet.name <wallet> \
  --wallet.hotkey <entity> \
  --entity-miner
```

### Command-Line Options

| Flag | Default  | Description |
|---|----------|---|
| `--netuid` | 8        | Subnet UID (8 for mainnet, 116 for testnet) |
| `--entity-miner` | disabled | Enable the Entity Miner Gateway |
| `--api-host` | 0.0.0.0  | Host address for the API server |
| `--api-rest-port` | 8088     | Port for the standard Miner REST API |
| `--run-position-inspector` | disabled | Enable the position inspector thread |

This starts the miner REST API on port 8088, which handles both order submission and subaccount management.

### 11. Create Subaccounts

Create subaccounts under your entity via the Vanta CLI or directly via the Entity Miner Gateway.

#### Standard Subaccount

```bash
# Via Vanta CLI
vanta entity create-subaccount \
  --wallet-name <wallet> \
  --wallet-hotkey <entity> \
  --account-size <usd_amount> \
  --asset-class <crypto|forex|equities|commodities|hl_all>

# Via Entity Miner Gateway (requires miner running)
curl -X POST http://localhost:8088/api/create-subaccount \
  -H "Content-Type: application/json" \
  -H "Authorization: your_api_key" \
  -d '{"asset_class": "crypto", "account_size": 10000.0, "drawdown_criteria": "trailing"}'
```

#### Response

```json
{
  "status": "success",
  "message": "Subaccount created successfully",
  "subaccount": {
    "subaccount_id": 0,
    "subaccount_uuid": "550e8400-e29b-41d4-a716-446655440000",
    "synthetic_hotkey": "5GhDr..._0",
    "account_size": 10000.0,
    "asset_class": "crypto",
    "drawdown_criteria": "trailing",
    "status": "active"
  }
}
```

#### Subaccount Fields

| Field | Type | Required | Description                                                                  |
|---|---|---|------------------------------------------------------------------------------|
| `asset_class` | string | Yes | `"crypto"`, `"forex"`, `"equities"`, `"commodities"`, `"hl_all"` |
| `account_size` | float | Yes | Account size in USD                                                          |
| `drawdown_criteria` | string | No | `"trailing"` (default) or `"static"` — see [Elimination](#elimination). Set once at creation; immutable afterward. Instant Funded (`SUBACCOUNT_FUNDED`, `PRO_CHALLENGE_FROM_STANDARD`) accepts only `"trailing"`. |
| `leverage_tier` | int | No | Standard leverage tier `1` (default), `2` or `3` — see [Leverage Limits](#leverage-limits). Not accepted for HL-linked subaccounts. Can be changed later via [Change Leverage Tier](#change-leverage-tier). |
| `intraday_drawdown_threshold` | float | No | Intraday drawdown threshold (daily loss limit): `0.03` or `0.05` (`ValiConfig.SUBACCOUNT_INTRADAY_DRAWDOWN_VALUES`) — see [Challenge Period Requirements](#challenge-period-requirements). Any other value is rejected. Accepted for standard and HL-linked subaccounts. Omitted keeps each bucket's default. Set once at creation; immutable afterward. Only `0.03` for Instant Funded (`SUBACCOUNT_FUNDED`, `PRO_CHALLENGE_FROM_STANDARD`); `0.03` registers at a lower [CPT](#registration-fee). |
| `bucket` | string | No | Bucket to create into: `SUBACCOUNT_CHALLENGE` (default), `SUBACCOUNT_FUNDED`, `PRO_CHALLENGE_FROM_STANDARD` or `PRO_CHALLENGE_DIRECT`. HL-linked subaccounts accept only the first two. See [Instant Funded](#instant-funded). |
| `pro_account_size` | float | Pro buckets | Pro account size traded, at least twice `account_size`; required for pro buckets, rejected otherwise. Charged the [pro promotion fee](#pro-promotion-fee). |
| `eod_hwm_threshold` | float | No | EOD high-water-mark drawdown limit `0.05` or `0.08` (omitted keeps 8%). Instant Funded (`SUBACCOUNT_FUNDED`, `PRO_CHALLENGE_FROM_STANDARD`) only; sets the [registration CPT](#registration-fee). |

#### Change Leverage Tier

A standard subaccount's `leverage_tier` can be changed after creation through the Entity Miner Gateway:

```bash
curl -X POST http://localhost:8088/api/update-subaccount-leverage-tier \
  -H "Authorization: Bearer YOUR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"synthetic_hotkey": "5GhDr..._0", "leverage_tier": 2}'
```

A change that would lower any per-pair, class or portfolio limit the subaccount trades under is rejected while it has open positions, because the new caps may sit below the current exposure; any other change is allowed at any time. Raising the tier never lowers a limit and lowering it always does. A subaccount created before tiers existed trades the grandfathered floor (negative `tier`, see [Leverage Limits](#leverage-limits)), which is compared limit by limit: moving it to tier 3 lowers nothing, while moving it to tier 1 or 2 can (a funded `all_markets` subaccount's EWY goes from 3x to 1.5x at tier 2). HL-linked, pro and pre-migration `hl_all` subaccounts do not use standard leverage tiers and are rejected.

### 12. Submit Orders

Send orders to specific subaccounts by including `subaccount_id` in your order request:

```bash
curl -X POST http://localhost:8088/api/submit-order \
  -H "Content-Type: application/json" \
  -H "Authorization: your_api_key" \
  -d '{
    "execution_type": "MARKET",
    "trade_pair": "BTCUSDC",
    "order_type": "LONG",
    "leverage": 0.1,
    "subaccount_id": 0
  }'
```

The `subaccount_id` is the integer returned when the subaccount was created (e.g., `0`, `1`, `2`). It maps to the synthetic hotkey `{entity_hotkey}_{subaccount_id}`. Each subaccount has independent rate limits, so orders across subaccounts can be submitted in parallel.

**Do not use the entity hotkey directly** — it will be rejected. Only subaccount orders (identified by `subaccount_id`) are accepted.

For full order submission documentation (execution types, order sizing, limit orders, etc.), see [miner_rest_server.md](miner_rest_server.md).

## Monitoring

### Health Check

```bash
curl http://localhost:8088/api/health \
  -H "Authorization: your_api_key"
```

```json
{
  "status": "healthy",
  "service": "EntityMinerRestServer",
  "timestamp": 1700000000.0
}
```

## Payout Computation

Entity miner payouts use the same **debt-based scoring system** as regular miners, with a few differences:

- **SUBACCOUNT_CHALLENGE**: No payout — subaccounts in the challenge period do not earn incentives.
- **SUBACCOUNT_FUNDED**: Subaccounts earn payouts based on their PnL performance checkpoints, exactly like MAINCOMP miners.
- **Entity hotkey**: Receives a baseline **4× dust weight** (the minimum floor weight) regardless of subaccount performance.

The payout for a subaccount is calculated from its debt ledger checkpoints that fall within the SUBACCOUNT_FUNDED status window. Performance is weighted 100% on average daily PnL (same as regular miners). All subaccount debt ledgers are aggregated into a single entity-level ledger for weight calculation. Eliminated subaccounts are excluded from aggregation.

**Dust weight multipliers:**

| Bucket | Dust Multiplier |
|---|---|
| ENTITY (entity hotkey) | 4× dust |
| SUBACCOUNT_FUNDED | earning (proportional to debt) |
| SUBACCOUNT_CHALLENGE | 1× dust |
| UNKNOWN | 0× dust |

To query a subaccount's payout for a time period:

```bash
POST https://validator.<mainnet|testnet>.vantatrading.io/entity/subaccount/payout
Authorization: <api_key>
Content-Type: application/json

{
  "subaccount_uuid": "<uuid>",
  "start_time_ms": 1700000000000,
  "end_time_ms": 1700604800000
}
```

Response:

```json
{
  "status": "success",
  "payout_data": {
    "hotkey": "5GhDr..._0",
    "total_checkpoints": 14,
    "checkpoints": [],
    "payout": 123.45
  },
  "timestamp": 1700604800000
}
```

## REST API Reference

### Validator REST Server

All validator endpoints require a valid API key (tier 200) in the `Authorization` header.

**Base URL:**
- Mainnet: `https://validator.mainnet.vantatrading.io`
- Testnet: `https://validator.testnet.vantatrading.io`
- Local: `http://<validator-ip>:48888`

| Method | Endpoint | Description                                                       |
|---|---|-------------------------------------------------------------------|
| POST | `/entity/register` | Register a new entity or add a role to one (requires coldkey signature + 1,000 Theta per role) |
| POST | `/entity/create-subaccount` | Create a subaccount (requires coldkey signature + collateral)     |
| GET | `/entity/<entity_hotkey>` | Get entity data and subaccount list                               |
| GET | `/entities` | List all registered entities (an entity's key: its own entity only) |
| GET | `/entity/subaccount/<synthetic_hotkey>` | Get subaccount dashboard data (deprecated, use v2 endpoint below) |
| GET | `/v2/entity/subaccount/<synthetic_hotkey>` | Get v2 subaccount dashboard data                                  |
| POST | `/entity/subaccount/payout` | Calculate payout for a subaccount by UUID and time range (an entity's key: its own subaccounts only) |
| POST | `/entity/subaccount/eliminate` | Manually eliminate a subaccount (admin key, or the owning entity's own key) |

#### POST /entity/register

```json
{
  "entity_coldkey": "<coldkey_ss58>",
  "entity_hotkey": "<hotkey_ss58>",
  "role": "entity_miner",
  "network": "finney",
  "nonce": "a-single-use-string",
  "timestamp": 1795000000000,
  "signature": "<coldkey_signature>"
}
```

The signature is produced by signing `{"action": "entity_register", "entity_coldkey", "entity_hotkey", "network", "nonce", "role", "timestamp"}` (JSON, sorted keys) with the coldkey; `action` is signed but not sent in the body. `network` (`finney` or `test`) must be the validator's own, so the request can't be used on the other network; `nonce` and `timestamp` make each request single use.

To register the permissionless entity miner role, send `"role": "permissionless_entity_miner"` and `"pem_take": 0.2` (from 0.2 to 1.0, both included; outside that range a 400, before the signature check), and sign `pem_take` too; `pem_take` is refused for `entity_miner`. The mothership broadcasts each registration, and each role added, to the other validators.

Every coldkey-signed request (`/entity/register`, `/request-api-key`, `/entity/create-subaccount`, `/entity/set-endpoint`) carries a `nonce` (string) and a `timestamp` (integer, ms) and signs them together with an `action` string (`entity_register`, `request_api_key`, `create_subaccount`, `set_endpoint`) that is not sent. Each nonce is accepted once within the validator's 5-minute window, and a request signed before the validator's REST server started is refused (sign it again); a timestamp outside the window, a reused nonce or a bad signature is a 401, and a missing field is a 400 asking for the latest vanta-cli (`/entity/register` and `/request-api-key` also sign `network`). The latest vanta-cli and the entity miner gateway sign this way. See [Signed Coldkey Requests](validator_rest_server.md#signed-coldkey-requests).

#### POST /entity/create-subaccount

```json
{
  "entity_coldkey": "<coldkey_ss58>",
  "entity_hotkey": "<hotkey_ss58>",
  "account_size": 10000.0,
  "asset_class": "crypto",
  "drawdown_criteria": "trailing",
  "intraday_drawdown_threshold": 0.03,
  "nonce": "<single_use_string>",
  "timestamp": 1733300000000,
  "signature": "<coldkey_signature>"
}
```

The signature covers `{action: "create_subaccount", account_size, asset_class, entity_coldkey, entity_hotkey, nonce, timestamp}` (JSON, sorted keys; `action` is signed but not sent). A request carrying `collateral_exempt` (or `admin`) other than `false` is a 400: every subaccount created pays its collateral. `drawdown_criteria` is optional (defaults to `"trailing"` if omitted). `drawdown_criteria`, `intraday_drawdown_threshold` (`0.03` or `0.05`; omitted keeps each bucket's default), `bucket`, `pro_account_size`, `eod_hwm_threshold` (see [Instant Funded](#instant-funded)), `leverage_tier` and `client_ref` are optional and each is added to the signed payload when sent; an omitted one is left out.

Response:

```json
{
  "status": "success",
  "message": "Subaccount created successfully",
  "subaccount": {
    "subaccount_id": 0,
    "subaccount_uuid": "uuid-string",
    "synthetic_hotkey": "5GhDr..._0",
    "account_size": 10000.0,
    "asset_class": "crypto"
  }
}
```

### Entity Miner Gateway (port 8088)

| Method | Endpoint | Description |
|---|---|---|
| POST | `/api/create-subaccount` | Create a standard subaccount (proxies to validator) |
| POST | `/api/promote` | Promote a subaccount a step up the pro track (proxies to validator) |
| POST | `/api/pem/submit-order` | Relay an order a trader signed, as a permissionless entity miner ([details](entity_miner_rest_server.md#relay-a-traders-order)) |
| GET | `/api/health` | Health check |

#### POST /api/promote

```json
{
  "synthetic_hotkey": "5GhDr..._0",
  "pro_account_size": 500000
}
```

Promotes one of this entity's subaccounts a step up the pro track. The gateway signs the request with
the entity coldkey and forwards it to the validator's `POST /entity/subaccount/promote`, which proves
the entity owns the subaccount before anything moves. The target bucket comes from the subaccount's
current one, and only three hops exist: `SUBACCOUNT_CHALLENGE` → `PRO_CHALLENGE_DIRECT`,
`SUBACCOUNT_FUNDED` → `PRO_CHALLENGE_TRANSITION`, and `PRO_CHALLENGE_TRANSITION` →
`PRO_CHALLENGE_FROM_STANDARD`. A subaccount the network [auto-promoted](#auto-promotion) can take the
last hop early, free of the promotion fee, but only without a `pro_account_size`: it keeps the size
the network set.

`pro_account_size` is required entering the pro track and optional on the hop within it (omitted
keeps the recorded size) — see [Pro account size](#pro-account-size).

Every hop force closes every open position and cancels every pending limit order. Only the two hops
onto a pro account, into `PRO_CHALLENGE_DIRECT` or `PRO_CHALLENGE_FROM_STANDARD`, also restart the
ledgers on the pro size, so neither can be undone. Promoting into `PRO_CHALLENGE_TRANSITION` closes
out the standard account but keeps its balance and ledgers, and the next challenge-period refresh
moves it on to `PRO_CHALLENGE_FROM_STANDARD`. The automatic promotion to `PRO_FUNDED` also keeps the
balance and ledgers: it is the same account, already on the pro size, and only the payout basis moves
(see [Passing the pro challenge](#passing-the-pro-challenge)).

#### Settled payout weeks

Once a payout week closes, the decision it was settled on — paid or withheld, at which account-size
scale, on or off the pro track — is recorded and never recomputed. Rebuilding the perf, penalty or
debt ledgers replays that record instead of re-deriving it, so a later change to a trader's account
size, to the ratcheted drawdown, or to their bucket history cannot retroactively turn a week that
paid into a week that was withheld. Only the week still in progress is live. A validator operator
can force a specific week to be recomputed with `POST /admin/unseal-week/<hotkey>?week_start_ms=…`
(tier 500), which is the only way to change one.

Reverting an elimination on the pro track restores the account rather than resetting it. The
`ELIMINATED` entry stays in the bucket history as the record that it happened, but is marked
reverted so it never governs a timestamp — bucket history is replayed to stamp historical
checkpoints, and a reverted span left governing its window would reclassify every checkpoint inside
it and change weeks that were already settled. The ratcheted drawdown, the latched soft-breach days
and the end-of-day equity high-water mark all survive the revert.

Both restorations are scoped to the pro track. A standard subaccount reverts exactly as it did
before pro accounts existed: the eliminated span still governs its window and the drawdown cache is
cleared outright.

The entity collateral slashed on elimination is **not** returned automatically for either; the
revert response reports `collateral_slashed` so it can be settled by hand.

### Miner REST Server (port 8088)

| Method | Endpoint | Description |
|---|---|---|
| POST | `/api/submit-order` | Submit a trading order for a subaccount (include `subaccount_id`) |
| GET | `/api/order-status/<order_uuid>` | Query order processing status |
| GET | `/api/health` | Health check |

## Notes

### Synthetic Hotkeys

Each subaccount is identified by a synthetic hotkey with the format `{entity_hotkey}_{subaccount_id}`. For example, if your entity hotkey is `5abc...xyz` and you create subaccount 0, the synthetic hotkey is `5abc...xyz_0`.

- Entity hotkeys **cannot** place orders directly — only subaccounts can
- Eliminated subaccount IDs are never reused; new subaccounts always get the next incremental ID

### Limits

| Constraint                                    | Value                                  |
|------------------------------------------------|----------------------------------------|
| Max entities on the network                   | 10, by hotkey (both roles count once)  |
| Permissionless entity miner profit share      | At least 20%, set at registration      |
| Max account size per subaccount               | $100,000 USD                           |
| Challenge period return threshold             | 10% crypto/equities/commodities/multi-class, 8% forex; on equity, held 3 minutes |
| Challenge period drawdown threshold (trailing) | 5%                                     |
| Funded period drawdown threshold (trailing)    | 8%                                     |
| Drawdown threshold (static, challenge + funded) | 5%                                    |
| Intraday drawdown threshold chosen at creation (optional) | 3% or 5%, all buckets |

### Elimination

Subaccounts can be eliminated for:
- **Trailing criteria, challenge period failure** — drawdown exceeds 5% before achieving the return threshold
- **Trailing criteria, funded period failure** — drawdown exceeds 8%
- **Static criteria (challenge or funded)** — equity drops more than 5% below starting balance, or intraday drawdown from the day's opening equity reaches 5%
- **Chosen intraday drawdown threshold (any bucket but `PRO_FUNDED`)** — intraday drawdown from the day's opening equity exceeds the `intraday_drawdown_threshold` chosen at creation, which replaces the intraday threshold in each rule above
- Standard subaccounts (not HL-linked, not Instant Funded) in `SUBACCOUNT_CHALLENGE`, `SUBACCOUNT_FUNDED` and `PRO_CHALLENGE_TRANSITION` measure every intraday drawdown above from the day's opening balance instead of the opening equity
- **Plagiarism** — detected order similarity with other miners

Eliminated subaccount ids are permanently retired. Create a new subaccount to replace an eliminated one.

## Dashboard

Monitor subaccount performance at:

- Mainnet: https://dashboard.taoshi.io
- Testnet: https://testnet.dashboard.taoshi.io

Log in using a [polkadot.js](https://polkadot.js.org/extension/) browser wallet. API key tier 200 is required to access subaccount dashboard data. Contact a team member for an API key if you are interested in registering an entity miner.

## Troubleshooting

### Entity Miner Gateway fails to start
- Verify `mining/miner_secrets.json` exists and contains valid wallet credentials
- Check that `wallet_password` decrypts the coldkey successfully
- Ensure port 8088 is not already in use

### Subaccount creation fails
- Ensure your entity is registered with the validator
- Verify you have sufficient Theta collateral for the requested account size
- Check that you haven't exceeded the maximum number of active subaccounts

### Orders rejected for subaccount
- Confirm the subaccount is active (not eliminated or still in `pending` status)
- Verify you're using `subaccount_id` (not the full synthetic hotkey) in the order request
- Check that the subaccount's asset class matches the trade pair

## Hyperliquid Subaccounts

Hyperliquid-linked subaccounts automatically forward trades from a Hyperliquid address as Vanta signals. They always use `hl_all` as their asset class, which grants access to all HyperLiquid-sourced trade pairs. This section applies only if you intend to link Hyperliquid traders — it is not required for standard entity miners.

The information below is optional for entity miners that do not choose to host Hyperliquid subaccount miners.

### Miner Secrets

Add the following fields to `mining/miner_secrets.json`:

```json
{
  "validator_url": "https://validator.mainnet.vantatrading.io",
  "validator_ws_url": "ws://34.65.245.134:8765",
  "validator_api_key": "your_validator_api_key"
}
```

| Field | Description |
|---|---|
| `validator_url` | Validator REST API URL  |
| `validator_ws_url` | Validator WebSocket URL |
| `validator_api_key` | API key for the validator WebSocket connection (obtained via `vanta entity apikey`) |
| `max_hl_traders` | Maximum number of Hyperliquid traders that can be registered (optional, no limit if unset). Can also be set via `MAX_HL_TRADERS` env var (env var takes precedence). |

### Creating HL-Linked Subaccounts

```bash
# Via Vanta CLI
vanta entity create-hl-subaccount \
  --wallet-name <wallet> \
  --wallet-hotkey <entity> \
  --account-size <usd_amount> \
  --hl-address <0x...>

# Via Entity Miner Gateway (requires miner running)
curl -X POST http://localhost:8088/api/create-hl-subaccount \
  -H "Content-Type: application/json" \
  -H "Authorization: your_api_key" \
  -d '{
    "hl_address": "0xYourHyperliquidAddress",
    "account_size": 10000.0,
    "payout_address": "0xOptionalPayoutAddress"
  }'
```

#### Fields

| Field | Type | Required | Description |
|---|---|---|---|
| `hl_address` | string | Yes | Hyperliquid wallet address (0x + 40 hex chars) |
| `account_size` | float | Yes | Account size in USD |
| `payout_address` | string | No | Optional EVM payout address |
| `intraday_drawdown_threshold` | float | No | Intraday drawdown threshold (daily loss limit): `0.03` or `0.05` — see [Challenge Period Requirements](#challenge-period-requirements). Omitted keeps each bucket's default. |
| `bucket` | string | No | `SUBACCOUNT_CHALLENGE` (default) or `SUBACCOUNT_FUNDED` ([Instant Funded](#instant-funded), not eligible for Pro). HL-linked subaccounts have no pro options. |
| `eod_hwm_threshold` | float | No | EOD high-water-mark drawdown limit `0.05` or `0.08` (omitted keeps 8%). `SUBACCOUNT_FUNDED` only; sets the [registration CPT](#registration-fee). |

### Monitoring

#### Health Check (HL fields)

When HL is configured, the health check response includes additional fields:

| Field | Description |
|---|---|
| `ws_connected` | Whether the WebSocket connection to the validator is active |
| `hl_addresses_tracked` | Number of Hyperliquid addresses currently being tracked |
| `max_hl_traders` | Configured limit on HL traders |
| `dashboard_cache_size` | Number of HL dashboards cached |
| `sse_subscribers` | Number of active SSE stream subscribers |

#### Hyperliquid Dashboard

Get cached dashboard data for a Hyperliquid address:

```bash
curl http://localhost:8088/api/hl/<hl_address>/dashboard \
  -H "Authorization: your_api_key"
```

#### Order Events

Get the ring buffer of recent order events (accepted/rejected):

```bash
curl "http://localhost:8088/api/hl/<hl_address>/events?since=1700000000000" \
  -H "Authorization: your_api_key"
```

#### Real-Time SSE Stream

Subscribe to a server-sent events stream for real-time dashboard updates and rejection notifications:

```bash
curl -N http://localhost:8088/api/hl/<hl_address>/stream \
  -H "Authorization: your_api_key"
```

### REST API

#### Validator REST Server

| Method | Endpoint | Description |
|---|---|---|
| POST | `/entity/create-hl-subaccount` | Alias for `/entity/create-subaccount` with `hl_address` |

HL-linked subaccount creation (include `hl_address`; `asset_class` is always `"hl_all"`):

```json
{
  "entity_coldkey": "<coldkey_ss58>",
  "entity_hotkey": "<hotkey_ss58>",
  "account_size": 10000.0,
  "hl_address": "0x1234...abcd",
  "payout_address": "0xAbCd...1234",
  "nonce": "<single_use_string>",
  "timestamp": 1733300000000,
  "signature": "<coldkey_signature>"
}
```

The signature covers `{action: "create_subaccount", account_size, asset_class, entity_coldkey, entity_hotkey, hl_address, nonce, timestamp}` (JSON, sorted keys; `action` is signed but not sent), plus `payout_address` if provided. An optional `intraday_drawdown_threshold` (`0.03` or `0.05`), `bucket`, `eod_hwm_threshold`, `drawdown_criteria`, `leverage_tier` and `client_ref` are added to the signed payload when sent.

#### Entity Miner Gateway (port 8088)

| Method | Endpoint | Description |
|---|---|---|
| POST | `/api/create-hl-subaccount` | Create an HL-linked subaccount (proxies to validator) |
| GET | `/api/hl/<hl_address>/dashboard` | Cached HL dashboard data |
| GET | `/api/hl/<hl_address>/events` | Order event ring buffer |
| GET | `/api/hl/<hl_address>/stream` | SSE real-time stream |

### Limits

| Constraint | Value |
|---|---|
| Max HL traders per entity miner | Configurable via `max_hl_traders` / `MAX_HL_TRADERS` (no limit if unset) |

### Troubleshooting

#### WebSocket not connecting
- Confirm `validator_ws_url` in secrets matches the validator's WebSocket server (`ws://34.65.245.134:8765`)
- Confirm `validator_api_key` is set in `miner_secrets.json` and was obtained via `vanta entity apikey`. An invalid or missing key causes an immediate disconnect after the WebSocket upgrade.
- Check network connectivity to the validator
- The gateway retries with exponential backoff (1s to 60s) on connection failures

#### Subaccount creation fails
- Verify the validator REST API is reachable at the configured `validator_url` (`https://validator.mainnet.vantatrading.io`)

## Security Notes

- Do not expose your coldkey or private keys.
- Always test on testnet (netuid 116) before mainnet.
- Do not reuse the password of your mainnet wallet on testnet.
- The entity coldkey is used to sign subaccount creation requests — keep it secure.
- Do not commit `mining/miner_secrets.json` to version control.
