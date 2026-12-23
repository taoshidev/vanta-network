# Miner

Trading on Vanta Network is subject to the [Network Terms](../README.md#network-terms) (manipulation and security abuse lead to elimination and blacklisting).

Our miners act like traders. To score well and receive incentive, they place **orders** on our system against different trade pairs. The magnitude of each order is determined by its **leverage**, which can be thought of as the percentage of the portfolio used for the transaction. An order with a leverage of 1.0x indicates that the miner is betting against their entire portfolio value.

The first time a miner places an order on a trade pair, they will open a **position** against it. The leverage and directionality of this position determines the miner's expectation of the trade pair's future movement. As long as this position is open, the miner is communicating an expectation of continued trade pair movement in this direction. There are two types of positions: **LONG** and **SHORT**.

A long position is a bet that the trade pair will increase, while a short position is a bet that the trade pair will decrease. Even if the overall position is LONG, a miner can submit a number of orders within this position to manage their risk exposure by adjusting the leverage. SHORT orders on a long position will reduce the overall leverage of the position, reducing the miner's exposure to the trade pair. LONG orders on a long position will increase the overall leverage of the position, increasing the miner's exposure to the trade pair.

## Basic Rules

1. Your miner must register on the Bittensor network to participate.
   - There is a minimal registration fee <1 TAO on mainnet.
   - There is an immunity period of 4 hours. Eliminated miners do not benefit from being in the immunity period.
2. Your miner will start in the challenge period upon entry. During this period, they will receive a small amount of TAO that will help them avoid getting deregistered. The requirements to pass the challenge period:
   - Don't exceed a 5% intraday drawdown (measured from the day-open equity) or a 5% EOD drawdown (measured from the highest-ever end-of-day equity)
   - Achieve cumulative returns above 10% (crypto/equities/commodities) or 8% (forex), measured on equity (unrealized PnL included) and held on every refresh for 3 minutes

   There is no ranking requirement, no minimum number of trading days and no time limit. A miner whose hotkey registered after the standard account cutoff block does not enter this challenge period: it trades on the [standard account track](#standard-account-track) instead, where rules 3, 4, 6, 7 and 9 below are replaced by that track's own.
3. Miner's account size is determined from your miner's deposited collateral. Each theta deposited unlocks \$500 of trading capacity. Miners are required to deposit a minimum of 300 Theta, and are capped at a maximum of 1000 Theta deposited as collateral. From the lock start (`ValiConfig.ACCOUNT_SIZE_LOCK_START_MS`: 2026-11-14 00:00 UTC) the account size is fixed at the size in force when a validator first sees the miner trading after it (for a miner already trading, right after the lock start): later deposits never raise it. The theta behind that size (up to 1,000) is locked. Collateral above the larger of the locked theta and 300 Theta can be withdrawn at any time without a slash; below 300 Theta a withdrawal works as before, with every position closed first and a slash proportional to the drawdown. A withdrawal into the locked theta closes the account for good, as for a [standard account](#withdrawals-closing-and-elimination), with the slash at the limits of the miner's own stage on the larger of the locked theta and 300 Theta, reading the drawdown from the EOD high-water mark (from the starting balance for a miner on the static rules). The 300 Theta minimum is still measured on the collateral itself, and elimination slashes are unchanged.
4. Miner's must select an asset category in order to submit trades. Miners will be restricted to only submitting trades in their chosen asset class.
5. Positions are uni-directional. Meaning, if a position starts LONG (the first order it receives is LONG),
   it can't flip SHORT. If you try and have it flip SHORT (using more leverage SHORT than exists LONG) it will close out
   the position. You'll then need to open a second position which is SHORT with the difference.
6. Position leverage is capped per trade pair, at that pair's own `max_leverage` in [`vali_objects/trade_pair.py`](../vali_objects/trade_pair.py). For a regular miner this cap does **not** vary with account size:

   | Asset class | Per-pair leverage range |
   |------|--------|
   | Crypto (Hyperliquid USDC perps) | 0.01x – 1.0x |
   | Forex | 0.1x – 10x |
   | Equities | 0.01x – 2x |
   | Commodities (Hyperliquid USDC perps) | 0.01x – 1.0x |

7. Portfolio leverage (the sum of all open position leverages) is capped by your leverage tier, which is determined purely by account size: **Tier 2** applies below $200K, **Tier 3** from $200K to $1M, and **Tier 4** at $1M and above.

   | Tier | Crypto | Forex  | Commodities | Equities |
   |------|--------|--------|-------------|----------|
   | 2 (<$200K)    | 2.0x | 10.0x | 2.0x | 1.5x |
   | 3 ($200K–$1M) | 3.0x | 15.0x | 3.0x | 2.0x |
   | 4 (≥$1M)      | 4.0x | 20.0x | 4.0x | 2.0x |

   An order that would push you past a cap is **clamped to the room left** rather than rejected, and the order response carries `binding_cap` naming the cap that shrank it. An order with no room at all is rejected.

8. You can take profit on an open position using LONG and SHORT. Say you have an open LONG position with .5x
   leverage and you want to reduce it to a .25x leverage position to start taking profit on it. You would send in a SHORT signal
   of size .25x leverage to reduce the size of the position. LONG and SHORT signals can be thought of working in opposite
   directions in this way.
9. Miners that have passed the challenge period will be eliminated for exceeding a 5% intraday drawdown (measured from the day-open equity) or an 8% EOD drawdown (measured from the highest-ever end-of-day equity). Miners in the main competition are no longer demoted on rank: there is no probation.
10. Miners are eliminated for inactivity: if a miner in the challenge period or the main competition, or a standard account in any stage, goes **60 days** without submitting a single order, it is eliminated with reason `INACTIVE`. A standard account that has never placed an order is not eliminated for inactivity; it earns nothing until it trades, so its UID is among the first to be deregistered. This is checked continuously alongside the other elimination checks.
11. A miner can have a maximum of 1 open position per trade pair. No limit on the number of closed positions.
12. Each asset class has its own trading hours, and which order types are accepted and filled depends on the session. See [Market Hours and Order Types](#market-hours-and-order-types). Market orders sent while their market is closed are rejected.
13. A miner's order is ignored while the miner is rate limited
14. There is a 15-second cooldown period between orders of the same trade pair, during which the miner cannot place another order.
15. **CRITICAL**: Never reuse hotkeys that have been previously eliminated or deregistered. Once a hotkey is eliminated or deregistered, it is **permanently blacklisted** by the network. Validators internally track all departed hotkeys (both eliminated miners and voluntary deregistrations) and will reject orders from re-registered hotkeys. **Each registration must use a completely new, unused hotkey**. This policy ensures network integrity and prevents circumventing elimination penalties.
16. Latency arbitrage is not allowed. An account found trading on the lag of the validators' prices gets a permanent [speed bump](#latency-arbitrage-and-the-speed-bump): every request it sends is processed 3 seconds after it arrives.

## Standard Account Track

A miner whose hotkey registered after 2026-11-14 00:00 UTC trades on the standard account track: the same stages and leverage tables as a standard entity subaccount, with the drawdown limits of the drawdown tier it opens with until the pro challenge, under the miner's own hotkey.

### Opening the account

1. Register the hotkey on the subnet and deposit collateral (`vanta collateral deposit`). No asset class is selected: a standard account trades all markets (the `all_markets` asset class), and the opening sets it whatever was selected before.
2. Open the account with `vanta account open --drawdown-tier standard|medium|high --account-size 25000|50000|100000`. Accounts open on leverage tier 3 (Boost II). The command first shows a quote for your collateral: each drawdown tier's collateral percentage and the deposit for each account size. The locked theta follows the theta price until the mothership processes the request; the size and the percentage are what you confirm. Nothing is opened until you confirm. Your coldkey signs the request together with the drawdown tier, the size and that percentage, and the mothership validator processes it and broadcasts the account to the other validators. If the percentage has risen since the quote, the opening is refused and nothing is locked: run the command again to see the new quote. Until the account is open the hotkey has no account and its orders are rejected.
3. The account size is the one you choose: $25,000, $50,000 or $100,000. The opening locks the drawdown tier's collateral percentage of it, valued at the theta price at that moment, less 3%, and is rejected if your collateral does not cover that. Deposit the full percentage: the 3% is a buffer, so that a theta price drop before the opening is processed does not leave you short. The size never changes afterwards: later deposits do not raise it, and no promotion costs more collateral. The drawdown tier is fixed too.

| Drawdown tier | Daily loss limit | Drawdown limit | Collateral percentage | Collateral for a $100,000 account |
|---------------|------------------|----------------|-----------------------|-----------------------------------|
| Standard | 3% | 5% | 1.0% | $1,000 |
| Medium | 4% | 7% | 1.4% | $1,400 |
| High | 5% | 8% | 1.9% | $1,900 |

The tier's limits apply until the pro challenge; from the pro challenge on, every tier has the same limits (see Stages).

**Account limit.** The number of standard accounts open at a time (neither closed nor eliminated, those opened before 2026-12-12 00:00 UTC included) is limited; the [quote](validator_rest_server.md#quote-account-opening) gives the limit as `slot_cap`. While that many are open a new opening is refused; one can open again once an account closes or is eliminated. Openings are counted and priced one at a time; a request that cannot get its turn within 15 seconds is refused with nothing taken, and can be sent again.

**Launch promotion.** An account opened from 2026-12-18 00:00 UTC until 2027-01-03 00:00 UTC locks 20% less collateral: 0.8% for Standard, 1.12% for Medium and 1.52% for High ($800, $1,120 and $1,520 for a $100,000 account). Each coldkey gets the discount once (one it had from 2026-12-12 counts): its later accounts lock the full percentage, even if the discounted account is later closed or eliminated. A refused opening uses up nothing. The quote shows whether your opening gets the discount and when the promotion ends.

The theta that backed the account size at the opening price is **locked**: locked theta = account size × collateral percentage ÷ theta price at opening. It is the only collateral ever at risk. Anything above it, deposited then or later, is unlocked and can be withdrawn at any time without a slash, whatever your positions.

An account opened before 2026-12-12 00:00 UTC keeps the terms it opened with: its leverage tier and that tier's collateral percentage (0.7% Base, 1.1% Boost I, 1.5% Boost II), its size (from $5,000, set by its collateral), the Standard drawdown tier, and all of every payout.

#### Accounts opened under the burn rules

From the burn start date (`ValiConfig.STANDARD_MINER_BURN_START_MS`: 2026-12-14 00:00 UTC on mainnet, 2026-12-05 17:00 UTC on the testnet; the quote's `burns_collateral` says whether an opening now burns), an account that opens burns its collateral instead of locking it. Accounts opened before that date keep the locked theta rules above, and entity subaccounts are unchanged.

1. **At opening** the collateral the account is sized on (the same amount that would have been locked) is burned from the collateral contract before the account exists. The opening request signs your consent to the burn and the subnet it is for (`vanta account open` does this when you confirm). Its value at the opening price is the account's **cost**: account size × the collateral percentage the opening is priced at (the drawdown tier's, less the launch discount when it applies), less the 3% buffer, for example $970 for a $100,000 account at the Standard drawdown tier without the discount. One burn takes at most 1,000 theta, so an account that would need more is refused. The burn is a single transaction, and the account opens only once it is confirmed on chain. If it is not confirmed within about a minute and a half, the opening is refused for now, and the account opens on its own as soon as the burn is confirmed (sending the request again is harmless: it sends the same transaction, so nothing more is taken). While its burn is pending the opening holds its account slot and, if discounted, its coldkey's launch discount, until the account is written. A burn that did not go through (for example because the collateral was withdrawn meanwhile) takes nothing, and the next request starts afresh.

   Instead of depositing, the theta can be burned before the request on your hotkey and this subnet: with your coldkey (`add_stake_burn` or `burn_alpha`, sent as `burn_extrinsics` with `burn_blocks`), or from an EVM wallet through the staking precompile (`burn_tx_hashes`), yours or a terminal's or permissionless entity miner's for you. The mothership reads the burns from the chain once final and opens the account at once, with nothing deposited; the cost is what the account needed, so burn the quote's `burn_theta` and no more: it already includes the 3% buffer. `GET /account/status/<hotkey>` shows whether the opening is pending, refused (and why) or open; open it before the hotkey can be deregistered, as a hotkey deregistered first can never open, and its burn is lost. See [Burning the theta yourself](validator_rest_server.md#burning-the-theta-yourself). `vanta account open` keeps the deposit route.
2. **The rest of your deposit** stays in the contract and can be withdrawn at any time, open or closed, without a slash. A withdrawal never closes the account.
3. **Trading and payouts** are the same as for any standard account.
4. **The account ends** when you close it with `vanta account close` (signed by your coldkey), when it goes 60 days without an order (inactivity counts as closing it), or when it is eliminated. Close every position first: the close itself trades nothing. An account at or past a loss limit, or under plagiarism review, cannot be closed. After closing, the hotkey cannot open another account, and payouts not yet received are forfeited.
5. **The refund**: when the account is closed or goes inactive, and its net PnL since it was first funded (Funded, Grow and Pro together: realized PnL less fees, plus dividend credits, counted once every position is closed; a position opened after the close request was checked counts only if it lost) is above its cost, the cost is refunded in dollars. It is paid as emission over about 7 days at each day's price, starting at the next 00:00 or 12:00 UTC, while the hotkey stays registered; in a week whose emissions do not cover everything owed it is cut pro rata like every other payout and the rest follows. Otherwise nothing is refunded. It is all or nothing, and a refund once granted is never reopened.
6. **Any elimination forfeits the refund**: a daily loss, drawdown or other breach, plagiarism, or a hotkey that left the metagraph (deregistration). Nothing is slashed, since the collateral was already burned.

### Stages

The tier's limits are a 3% daily loss limit and a 5% drawdown limit for Standard, 4% and 7% for Medium, and 5% and 8% for High. They apply until the pro challenge; the pro challenge and pro funded stages have the same limits for every tier.

| Stage | Bucket | Daily loss limit | Drawdown limit | Leverage | Paid |
|-------|--------|------------------|----------------|----------|------|
| Challenge | `SUBACCOUNT_CHALLENGE` | the tier's | the tier's, below the starting balance | standard tier tables at the opening tier | nothing |
| Funded | `SUBACCOUNT_FUNDED` | the tier's | the tier's, below the starting balance | standard tier tables at tier 3, set on passing | PnL |
| Transition to the pro challenge (pass-through: closed out on entry, moved on at the next refresh) | `PRO_CHALLENGE_TRANSITION` | the tier's | the tier's, below the starting balance | standard tier tables at tier 3 | PnL |
| Pro challenge (Grow) | `PRO_CHALLENGE_FROM_STANDARD` | 3% | 5% below the EOD high-water mark | pro tables | PnL × 1.0, 1.5 or 2.0 on the standard size, by the auto-promotion |
| Pro funded | `PRO_FUNDED` | 5% | 8% below the EOD high-water mark | pro tables | PnL on the pro size |

- The challenge is passed on cumulative returns of 10%, measured on equity (unrealized PnL included) and held for 3 minutes; there is no rank and no time limit. Passing moves the account to funded on the same size.
- A funded account is promoted into the pro challenge automatically, on the fast or the steady track described in the [entity miner guide](entity_miner.md#auto-promotion), with the pro size the network grants: there is no promotion fee, no extra collateral and no self-service promotion. Its fast track asks for less: equity, unrealized PnL included, 5% above the account size (`ValiConfig.STANDARD_MINER_FAST_TRACK_RETURN`), or 3% once the account's [risk score](#risk-score) has reached 2 at any time as a funded account (`ValiConfig.STANDARD_MINER_FAST_TRACK_RISKY_RETURN`, `ValiConfig.STANDARD_MINER_FAST_TRACK_RISK_SCORE`; `peak_risk_score` in the auto-promotion progress). Equity has to stay above the target for 3 minutes. Entering the transition stage closes every position and cancels every limit order on the standard account, and the next refresh moves the account on to the pro challenge, where it trades the pro size in the pro challenge, paid on the standard size at the multiplier fixed with the pro size: 1.0× PnL after the fast track (3x, `ValiConfig.STANDARD_MINER_FAST_TRACK_PAYOUT_MULTIPLIER`), 1.5× after the steady track at 5x and 2.0× at 10x (`ValiConfig.AUTO_PROMOTION_PAYOUT_MULTIPLIERS`), until the account reaches `PRO_FUNDED`, where it is paid on the pro size. The pro challenge is passed on a 6% return read on the lower of balance and equity, also held for 3 minutes; reaching `PRO_FUNDED` closes every position and cancels every limit order but keeps the account.
- Until the pro challenge the account runs static rules: equity, unrealized PnL included, may never be more than its tier's drawdown limit (5%, 7% or 8%) below the starting balance (the account size, from which a funded account starts again). This is checked continuously, and there is no end-of-day limit. From the pro challenge on, the limits are the same whatever the tier: in the pro challenge (Grow) a 3% daily loss limit and 5% below the highest-ever end-of-day equity, checked once a day, and in pro funded a 5% daily loss limit and 8% from the high-water mark. The daily loss is measured from the day-open balance in the challenge, funded and transition stages and from the day-open equity after that. The leverage tables are in the entity miner guide: [Leverage Limits](entity_miner.md#leverage-limits) and [Pro account leverage](entity_miner.md#pro-account-leverage).
- Instant Funded accounts and Hyperliquid-linked accounts are not available on this track, and the only choice of drawdown limits is the drawdown tier, which covers the stages before the pro challenge.

### Risk score

Every fill that opens or adds to a position also measures the account's risk score, which does not depend on whether
the trade wins or loses:

```
risk score = Σ (position leverage × risk weight) / daily loss limit
```

A position's leverage is its entry value over the account balance, and its risk weight is its trade pair's, listed in
`vali_objects/utils/risk_parameters/risk_weights.json` (`ValiConfig.RISK_WEIGHTS_FILE`), which lists every tradable
pair:

| Risk weight | Trade pairs |
| --- | --- |
| 2% | Forex |
| 5% | SP500 and XYZ100 index perps, SPY, QQQ, DIA, gold, and lower-volatility equities and ETFs |
| 10% | Most equities, BTC, ETH, SOL, BNB, LTC, HBAR, TRX, and the other commodities |
| 13% | EWY, XRP, DOGE, ADA, AVAX, BCH, LINK, DOT, XLM, AAVE, CRV, kSHIB |
| 20% | The other crypto pairs, and higher-volatility equities |

Long and short positions both count and never offset each other, and price moves between fills do not change it.
Closing or reducing a position frees its weighted value but is not measured, since it can only lower the score.
A $100,000 balance long $50,000 of BTC (0.5x, 10%) and short $200,000 of EUR/USD (2x, 2%) on a 5% daily loss
limit scores `(0.5 × 10% + 2 × 2%) / 5% = 1.8`. The highest value after any opening fill is `peak_risk_leverage` in the
account data (before the division) and `peak_risk_score` in the
[auto-promotion progress](validator_rest_server.md#auto-promotion-progress); it starts over with every new account.

A standard account whose risk score has reached 2 at any time as a funded account is promoted on the fast track at
a 3% return instead of 5% (see [Stages](#stages)). In the example above, opening another $50,000 of SOL (0.5x, 10%)
raises the score to `(0.5 × 10% + 2 × 2% + 0.5 × 10%) / 5% = 2.8`, so from then on its fast track asks 3%, even
after the positions are closed. Entity subaccounts are measured too, but their fast track does not depend on it.

### Payouts

A standard account is paid exactly what it is owed: its realized PnL above the account's high-water mark for the week, scaled as in the table, with a pro funded week withheld by the weekly penalty the way a subaccount's is. An account opened from 2026-12-12 00:00 UTC on is paid 80% of that amount, and the other 20% goes to the other miners. Its weight is capped at that amount, so it takes no share of the surplus emissions that the other miners split, and it receives no dust weight in any stage. When the week's emissions do not cover everything owed, every miner, standard accounts included, receives the same fraction of the payout it is owed. Emissions are projected from the miners' half of the subnet's emission; when no projection is available (for example, the pool reserves cannot be read), a standard account receives no weight for that weight setting rather than a share of the surplus, and what it is still owed is paid over the following days once the projection is back. Payouts stop when the account is eliminated or closed: anything not yet received is not paid, including the current week's PnL. An account opened through a permissionless entity miner shares its weekly payout, before the 80% miner share, with it: the referral named at opening is paid its take less 1%, 1% goes to the PEMs that relayed the week's profitable orders (the part of orders sent directly goes to the other miners), and you keep the rest, at most 80% (all of it for an account opened before 2026-12-12 00:00 UTC) and at most 1 − take; see [Profit share](entity_miner.md#profit-share). That PEM, and any PEM that relayed one of your orders, can read your account's data on the validators' one-hotkey endpoints, as you can.

### Withdrawals, closing and elimination

The rules below are for accounts that lock their collateral. An account opened under the [burn rules](#accounts-opened-under-the-burn-rules) withdraws everything left in the contract freely, is never slashed, and closes with `vanta account close`.

- Withdrawing unlocked collateral never slashes and never touches the account.
- A withdrawal that goes into the locked theta **closes the account for good**: every position must be closed first, all of the collateral comes out, and the locked theta is slashed by min(1, max(today's loss ÷ the daily loss limit, the drawdown ÷ the drawdown limit)) at the stage's limits: the drawdown tier's until the pro challenge, with the drawdown from the starting balance, and the same for every tier after that, with the drawdown from the EOD high-water mark (3% and 5% in the pro challenge). `vanta collateral withdraw` shows this before asking you to confirm, the confirmation is signed with the request, and a closed hotkey can never trade again or be reopened. Payouts not yet received are forfeited. For example:
  - A Standard account down 2% today under its 3% limit and 4% below the starting balance under its 5% limit slashes 80% of the locked theta.
  - A Medium account down 2% today under its 4% limit and 3.5% below the starting balance under its 7% limit slashes 50%.
  - In the pro challenge, an account of any tier down 1.5% today under the 3% limit and 4% below its high-water mark under the 5% limit slashes 80%.
- An elimination for a daily loss, static drawdown or EOD drawdown breach, or for a breach of the [Network Terms](../README.md#network-terms) (`SERVICE_VIOLATION`), slashes the whole locked theta. An elimination for inactivity (60 days without an order) or for a hotkey that left the metagraph slashes by the closing formula above, so with no drawdown everything comes back on withdrawal. Any other reason slashes the locked theta in proportion to the drawdown at elimination, as for every miner.

### Trading through a permissionless entity miner

A trader can also run a standard account through a permissionless entity miner (PEM): a venue with its own interface that creates the keys on the trader's device, prepares the registration, deposit and opening for the trader to sign, and relays the orders the trader signs to the validators. The account is the same standard account under the trader's own hotkey, with the rules above, and the network pays the trader directly. Orders placed through a PEM record it as `relay_hotkey`, for its profit share of the PnL made through it. See [Permissionless Entity Miners](entity_miner.md#permissionless-entity-miners).

## Market Hours and Order Types

All times are US Eastern (ET).

### Trading hours by asset class

| Asset class | Trading hours |
|---|---|
| Crypto (Hyperliquid USDC perps) | 24/7 |
| Commodities (Hyperliquid USDC perps) | 24/7 |
| Indices (Hyperliquid perps, e.g. SP500USDC) | 24/7 |
| Equity perps on Hyperliquid (USDC pairs) | 24/7 |
| Forex | Sunday 17:00 to Friday 17:00, closed on forex holidays (see [Holidays](#holidays)) |
| Equities (Vanta stocks/ETFs, e.g. AAPL) | Night session 21:00–04:00 (the evening before), pre-market 04:00–09:30, regular session 09:30–16:00, after-hours 16:00–20:00, on NYSE/Nasdaq trading days. Closed 20:00–21:00 |

Equities follow the NYSE/Nasdaq calendar: closed on exchange holidays, and on early-close days (e.g. the day after Thanksgiving) the regular session ends at 13:00 and there is **no after-hours session**.

The night session (Nasdaq 23/5, from Sunday 2026-12-06 21:00 ET) belongs to the next trading day: it runs Sunday to Thursday nights, never on Friday or Saturday night, and not on the night before an exchange holiday (e.g. none on Christmas Eve).

### Order types by session

For 24/7 asset classes every order type is accepted and can fill at any time. Forex behaves like the equities "Closed" column outside forex hours and like the "Regular" column during them.

| Order type | Equities night session and pre-market | Equities regular session | Equities after-hours | Closed (equities 20:00–21:00, weekends, holidays; forex outside hours) |
|---|---|---|---|---|
| `MARKET` (including `FLAT`) | Rejected | Accepted, fills immediately | Rejected | Rejected |
| `FLAT_ALL` | Does not close equity positions | Closes positions | Does not close equity positions | Does not close positions in closed markets |
| `LIMIT` | Accepted; fills on trades (see below) | Accepted; fills on quotes, can fill immediately | Accepted; fills on trades (see below) | Accepted and stored; fills once the market opens |
| `STOP_LIMIT` | Accepted and stored; not triggered | Accepted; triggers | Accepted and stored; not triggered | Accepted and stored; not triggered |
| `BRACKET` (stop loss / take profit), trailing stops | Accepted and stored; not triggered | Accepted; triggers | Accepted and stored; not triggered | Accepted and stored; not triggered |
| `LIMIT_CANCEL`, `LIMIT_EDIT` | Accepted | Accepted | Accepted | Accepted |

`LIMIT` orders cannot be `FLAT`. To reduce or close an equity position during the night session, pre-market or after-hours, send a `LIMIT` order in the opposite direction (e.g. a `SHORT` limit to reduce a `LONG` position).

### How equity orders fill

**Regular session.** Market orders and limit orders fill against the quote: buys (`LONG`, or `FLAT` closing a short) at the ask, sells (`SHORT`, or `FLAT` closing a long) at the bid. Limit fills never fill worse than your `limit_price`. Validators with the Nasdaq Basic data feed use real Nasdaq quotes (or Databento quotes, whichever is closest in time). Validators without it use the Business fair market value (FMV), where bid and ask are the same price. Open equity positions are valued at the price they could be closed at: longs at the bid, shorts at the ask.

**Night session, pre-market and after-hours (LIMIT orders only).** A limit order fills when a qualifying trade prints **at or through** your `limit_price` after the order was placed:
- `LONG` limit: a trade at or below `limit_price`. `SHORT` limit: a trade at or above `limit_price`.
- Qualifying trades are round lots (100 shares or more) reported on the Nasdaq Basic feed. Overnight (Form T) prints count. Odd lots, average-price, out-of-sequence, derivatively priced, contingent, prior-reference, closing-auction and similar prints do not count.
- The fill price is your `limit_price`, with no slippage.
- There is no immediate fill on submission. The order waits for a qualifying trade after it was placed.
- Stop-limit, bracket (stop loss / take profit) and trailing-stop orders do not trigger until the next regular session.
- Open equity positions are re-valued outside the regular session too, from the latest real-time quote (Nasdaq Basic quotes run through the night session, pre-market and after-hours), so equity and drawdown, the daily loss limit included, move with prices in those sessions. During the 20:00–21:00 pause and on closed days the last quote stands. Since only limit orders fill in these sessions, a position you want out of before the open has to be closed with a limit order. A fill that reduces or closes a position realizes PnL at the limit price immediately.

## Latency Arbitrage and the Speed Bump

Validators' prices reach them a moment after the market moves. Trading on that lag (latency arbitrage) is not allowed.

**How it is detected.** Each fill a request makes is scored by how far the mid price moves in its favor over the next 3 seconds, times its size in USD. An account's score is the sum of these results divided by the square root of the sum of their squares. When the score over the last 7 or 30 days reaches **5**, the account's speed bump turns on.

**What the speed bump does.** Every request the account sends (orders, edits and cancels) is processed 3 seconds after it arrives, as if it arrived then:
- An order that fills then uses no real-time price more than 3 seconds old, fetching one from the data provider instead. A market order is rejected if it gets none, or if its stop loss or take profit no longer fits the fill price.
- Fills the market triggers (stop losses, take profits, trailing stops, resting limit orders) are not delayed.
- Each order records when it was processed (`processed_ms`) and when its request arrived (`received_ms`).
- An order a permissionless entity miner relays for you is held by your speed bump, not the PEM's.

It stays on until the Taoshi team turns it off, and the score then starts again. The dashboard and `/statistics` show only whether it is on (`speed_bump`).

## Asset Class Selection
Each miner selects a single asset class to compete in (crypto, forex, equities, or commodities), and competes only against other miners with the same asset class selection. Miners who do not select an asset class are restricted from placing orders. A miner on the [standard account track](#standard-account-track) selects none: its account trades all markets.

## Available Trade Pairs

Trade pairs, their leverage limits, and blocked/disabled status are defined in [`vali_objects/trade_pair.py`](../vali_objects/trade_pair.py) — refer to that file for the authoritative, up-to-date list.

### Crypto

Native USD-denominated pairs (e.g. BTC/USD) are blocked in favor of their Hyperliquid USDC-denominated equivalents:

| Symbol    | Pair       |
|-----------|------------|
| BTCUSDC   | BTC/USDC   |
| ETHUSDC   | ETH/USDC   |
| SOLUSDC   | SOL/USDC   |
| BNBUSDC   | BNB/USDC   |
| XRPUSDC   | XRP/USDC   |
| DOGEUSDC  | DOGE/USDC  |
| ADAUSDC   | ADA/USDC   |
| AVAXUSDC  | AVAX/USDC  |
| LINKUSDC  | LINK/USDC  |
| DOTUSDC   | DOT/USDC   |
| TRXUSDC   | TRX/USDC   |
| LTCUSDC   | LTC/USDC   |
| BCHUSDC   | BCH/USDC   |
| TAOUSDC   | TAO/USDC   |
| SUIUSDC   | SUI/USDC   |
| ARBUSDC   | ARB/USDC   |
| NEARUSDC  | NEAR/USDC  |
| ALGOUSDC  | ALGO/USDC  |
| ASTERUSDC | ASTER/USDC |
| UNIUSDC   | UNI/USDC   |
| AAVEUSDC  | AAVE/USDC  |
| CRVUSDC   | CRV/USDC   |
| HYPEUSDC  | HYPE/USDC  |
| XMRUSDC   | XMR/USDC   |
| ZECUSDC   | ZEC/USDC   |
| ENAUSDC   | ENA/USDC   |
| ZROUSDC   | ZRO/USDC   |
| WLDUSDC   | WLD/USDC   |
| PUMPUSDC  | PUMP/USDC  |
| kPEPEUSDC | kPEPE/USDC |
| HBARUSDC  | HBAR/USDC  |
| XLMUSDC   | XLM/USDC   |
| kSHIBUSDC | kSHIB/USDC |
| CCUSDC    | CC/USDC    |

### Forex

| Symbol | Pair    |
|--------|---------|
| AUDUSD | AUD/USD |
| EURUSD | EUR/USD |
| GBPUSD | GBP/USD |
| NZDUSD | NZD/USD |
| USDCAD | USD/CAD |
| USDCHF | USD/CHF |
| EURAUD | EUR/AUD |
| EURCAD | EUR/CAD |
| EURCHF | EUR/CHF |
| EURGBP | EUR/GBP |
| EURNZD | EUR/NZD |
| GBPAUD | GBP/AUD |
| GBPCAD | GBP/CAD |
| GBPCHF | GBP/CHF |
| GBPNZD | GBP/NZD |
| AUDCAD | AUD/CAD |
| AUDCHF | AUD/CHF |
| AUDNZD | AUD/NZD |
| CADCHF | CAD/CHF |
| NZDCAD | NZD/CAD |
| NZDCHF | NZD/CHF |
| AUDJPY | AUD/JPY |
| CADJPY | CAD/JPY |
| CHFJPY | CHF/JPY |
| EURJPY | EUR/JPY |
| NZDJPY | NZD/JPY |
| GBPJPY | GBP/JPY |
| USDJPY | USD/JPY |

### Commodities

Native spot XAU/USD and XAG/USD are blocked in favor of their Hyperliquid USDC-denominated equivalents:

| Symbol       | Pair              |
|--------------|-------------------|
| GOLDUSDC     | GOLD/USDC         |
| SILVERUSDC   | SILVER/USDC       |
| COPPERUSDC   | COPPER/USDC       |
| NATGASUSDC   | NATGAS/USDC       |
| PLATINUMUSDC | PLATINUM/USDC     |
| WTIOILUSDC   | WTIOIL/USDC       |

### Equities

Equities now include the Russell 1000 index constituents in addition to the curated stocks/ETFs below and a handful of additional single stocks matching Hyperliquid futures offered in the all-market challenge (COIN, CRCL, MSTR, PLTR, SNDK, INTC, HOOD, SPCX) — over 1,000 tickers in total. The full, current list is generated by [`runnable/generate_equity_universe.py`](../runnable/generate_equity_universe.py) and defined in `vali_objects/trade_pair.py`; it's too large to enumerate here in full.

**Stocks:**

| Symbol | Name                    | Sector                 |
|--------|-------------------------|------------------------|
| NVDA   | NVIDIA                  | Technology             |
| MSFT   | Microsoft               | Technology             |
| AAPL   | Apple                   | Technology             |
| AVGO   | Broadcom                | Technology             |
| TSM    | Taiwan Semiconductor    | Technology             |
| ORCL   | Oracle                  | Technology             |
| AMD    | Advanced Micro Devices  | Technology             |
| MU     | Micron Technology       | Technology             |
| CRM    | Salesforce              | Technology             |
| UBER   | Uber                    | Technology             |
| BRK_B  | Berkshire Hathaway B    | Financial Services     |
| JPM    | JPMorgan Chase          | Financial Services     |
| V      | Visa                    | Financial Services     |
| MA     | Mastercard              | Financial Services     |
| BAC    | Bank of America         | Financial Services     |
| AMZN   | Amazon                  | Consumer Discretionary |
| TSLA   | Tesla                   | Consumer Discretionary |
| HD     | Home Depot              | Consumer Discretionary |
| BABA   | Alibaba                 | Consumer Discretionary |
| SBUX   | Starbucks               | Consumer Discretionary |
| GOOGL  | Alphabet                | Communication Services |
| META   | Meta Platforms          | Communication Services |
| NFLX   | Netflix                 | Communication Services |
| APP    | AppLovin                | Communication Services |
| T      | AT&T                    | Communication Services |

**Sector ETFs:**

| Symbol | Sector (Provider)                    |
|--------|--------------------------------------|
| XLK    | Technology (SPDR)                    |
| VGT    | Technology (Vanguard)                |
| XLF    | Financial Services (SPDR)            |
| VFH    | Financial Services (Vanguard)        |
| XLY    | Consumer Discretionary (SPDR)        |
| VCR    | Consumer Discretionary (Vanguard)    |
| XLC    | Communication Services (SPDR)        |
| VOX    | Communication Services (Vanguard)    |
| XLV    | Healthcare (SPDR)                    |
| VHT    | Healthcare (Vanguard)                |
| XLI    | Industrials (SPDR)                   |
| VIS    | Industrials (Vanguard)               |
| XLP    | Consumer Staples (SPDR)              |
| VDC    | Consumer Staples (Vanguard)          |
| XLE    | Energy (SPDR)                        |
| VDE    | Energy (Vanguard)                    |
| XLB    | Materials (SPDR)                     |
| VAW    | Materials (Vanguard)                 |
| XLU    | Utilities (SPDR)                     |
| VPU    | Utilities (Vanguard)                 |
| XLRE   | Real Estate (SPDR)                   |
| VNQ    | Real Estate (Vanguard)               |

**Index ETFs:**

| Symbol | Description                              |
|--------|------------------------------------------|
| SPY    | S&P 500 ETF (SPDR)                       |
| QQQ    | Nasdaq 100 ETF (Invesco)                 |
| DIA    | Dow Jones ETF (SPDR)                     |
| IWM    | Russell 2000 ETF (iShares)               |
| EWU    | UK ETF (iShares)                         |
| EWG    | Germany ETF (iShares)                    |
| EWJ    | Japan ETF (iShares)                      |
| EWH    | Hong Kong ETF (iShares)                  |
| EWA    | Australia ETF (iShares)                  |
| EWQ    | France ETF (iShares)                     |
| EFA    | Developed Markets ETF (iShares)          |
| IEMG   | Emerging Markets ETF (iShares)           |
| INDA   | India ETF (iShares)                      |
| VT     | Total World ETF (Vanguard)               |

### Blocked / Disabled Trade Pairs

The following pairs are defined in the system but currently disabled:

| Symbol       | Category    | Reason                                            |
|--------------|-------------|----------------------------------------------------|
| BTCUSD       | Crypto      | Native pair deprecated for BTCUSDC                |
| ETHUSD       | Crypto      | Native pair deprecated for ETHUSDC                |
| SOLUSD       | Crypto      | Native pair deprecated for SOLUSDC                |
| XRPUSD       | Crypto      | Native pair deprecated for XRPUSDC                |
| DOGEUSD      | Crypto      | Native pair deprecated for DOGEUSDC               |
| ADAUSD       | Crypto      | Native pair deprecated for ADAUSDC                |
| TAOUSD       | Crypto      | Native pair deprecated for TAOUSDC                |
| HYPEUSD      | Crypto      | Native pair deprecated for HYPEUSDC               |
| ZECUSD       | Crypto      | Native pair deprecated for ZECUSDC                |
| LINKUSD      | Crypto      | Native pair deprecated for LINKUSDC               |
| XMRUSD       | Crypto      | Native pair deprecated for XMRUSDC                |
| LTCUSD       | Crypto      | Native pair deprecated for LTCUSDC                |
| BCHUSD       | Crypto      | Native pair deprecated for BCHUSDC                |
| TONUSDC      | Crypto      | Delisted from Hyperliquid                         |
| PAXGUSDC     | Crypto      | Gold; kept GOLDUSDC instead                       |
| USDMXN       | Forex       | Exotic, larger spreads                            |
| XAUUSD       | Forex       | Gold; replaced with GOLDUSDC                      |
| XAGUSD       | Forex       | Silver; replaced with SILVERUSDC                  |
| BRENTOILUSDC | Commodities | Oil; kept WTIOILUSDC instead                      |
| SPX          | Indices     | Disabled indices                                  |
| DJI          | Indices     | Disabled indices                                  |
| NDX          | Indices     | Disabled indices                                  |
| VIX          | Indices     | Disabled indices                                  |
| FTSE         | Indices     | Disabled indices                                  |
| GDAXI        | Indices     | Disabled indices                                  |
| NSA          | Equities    | De-listed 2026-07-22                              |
| AES          | Equities    | De-listed                                         |
| AVB          | Equities    | De-listed                                         |
| DV           | Equities    | De-listed                                         |
| EA           | Equities    | De-listed                                         |
| EQR          | Equities    | De-listed                                         |
| KVUE         | Equities    | De-listed                                         |
| LBRDA        | Equities    | De-listed                                         |
| LBRDK        | Equities    | De-listed                                         |
| MSGS         | Equities    | De-listed                                         |
| QRVO         | Equities    | De-listed                                         |
| ROKU         | Equities    | De-listed                                         |
| TECH         | Equities    | De-listed                                         |
| WBD          | Equities    | De-listed                                         |
| WBS          | Equities    | De-listed                                         |

## Scoring Details

**Debt-Based Scoring System** (Active December 2025+)

Vanta uses a debt-based scoring system that pays miners proportionally based on their previous week's performance. The system tracks three key components for each miner:

1. **Emissions Ledger**: Records ALPHA/TAO/USD tokens earned in 12-hour checkpoints
2. **Performance Ledger**: Tracks PnL, fees, drawdown, and portfolio returns
3. **Penalty Ledger**: Applies multipliers for drawdown, risk profile, min collateral, and risk-adjusted performance

These components are combined into a **Debt Ledger** that calculates:
- **Needed Payout**: Previous week's PnL scaled by penalties (in USD)
- **Actual Payout**: Current week's emissions already received (in USD)
- **Remaining Payout**: Debt still owed to the miner (in USD)

Weights are distributed proportionally to remaining payouts, targeting completion by **midnight on Sunday of each week**.

*Average Daily PnL* currently has 100% weight and incentivizes miners to maintain high returns on their account size. The remaining scoring metrics (Calmar, Sharpe, Omega, Sortino, Statistical Confidence) are tracked but currently have 0% weight.

We calculate daily returns for all positions and the entire portfolio, spanning from 12:00 AM UTC to 12:00 AM UTC the following day. However, if a trading day is still ongoing, we still monitor real-time performance and risks. 

This daily calculation and evaluation framework closely aligns with real-world financial practices, enabling accurate, consistent, and meaningful performance measurement and comparison across strategies. This remains effective even for strategies trading different asset classes at different trading frequencies. This approach can also enhance the precision of volatility measurement for strategies.

Annualization is used for the Sharpe ratio, Sortino ratio, and risk adjusted return with either volatility or returns being annualized to better evaluate the long-term value of strategies and standardize our metrics. Volatility is the standard deviation of returns and is a key factor in the Sharpe and Sortino calculations.

In determining the correct annualization factor, we weigh more recent trading days slightly higher than older trading days. This should encourage miners to regularly update their strategies and adapt to changing market conditions, continually providing the network with the most relevant signals. The most recent 10 days account for 25% of the total score, the most recent 30 days account for 50%, and the most recent 70 days account for 75%, with a pattern that tapers exponentially over time.
The average daily PnL metric has a more aggressive recency weighting to encourage frequent trading activity. The first 10 days has 40% of the total score, the first 30 days account for 70%, and the first 70 days account for 87% also with weight that tapers exponentially over time.

Additionally, normalization with annual risk-free rate of T-bills further standardizes our metrics and allows us to measure miner performance on a more consistent basis.

### Scoring Metrics

We use **Average Daily PnL** and five risk-adjusted scoring metrics to evaluate miners based on daily returns: **Calmar Ratio**, **Sharpe Ratio**, **Omega Ratio**, **Sortino Ratio**, and **Statistical Confidence (T-Statistic)**.

The miner risk used in the risk adjusted returns is the miner’s maximum portfolio drawdown.

_Average Daily PnL_ will look at the average USD change in portfolio value for full trading days. The PnL values are based on the account sizes of miners, which are calculated from deposited collateral and fixed from the lock start on.

_Calmar Ratio_ looks at the daily returns held in the performance ledger (`ValiConfig.TARGET_LEDGER_WINDOW_DAYS`, currently 1000 days) and is normalized by the max drawdown.

$$
\text{Return / Drawdown} = \frac{(\frac{365}{n}\sum_{i=0}^n{R_i}) - R_{rf}}{\sum_i^{n}{\text{MDD}_i} / n}
$$

The _sharpe ratio_ will look at the annualized excess return, returns normalized with the risk-free rate, divided by the annualized volatility which is the standard deviation of the returns. To avoid gaming on the bottom, a minimum value of 1% is used for the volatility.

$$
\text{Sharpe} = \frac{(\frac{365}{n}\sum_{i=0}^n{R_i}) - R_{rf}}{\sqrt{\text{var}{(R) * \frac{365}{n}}}}
$$

The _omega ratio_ is a measure of the winning days versus the losing days. The numerator is the sum of the positive daily log returns while the denominator is the product of the negative daily log returns. It serves as a useful proxy for the risk to reward ratio the miner is willing to take with each day. Like the Sharpe ratio, we will use a minimum value of 1% for the denominator.

$$
\text{Omega} = \frac{\sum_{i=1}^n \max(r_i, 0)}{\lvert \sum_{i=1}^n \min(r_i, 0) \rvert}
$$

The _sortino ratio_ is similar to the Sharpe ratio except that the denominator, the annualized volatility, is calculated using only negative daily returns (i.e., losing days).

$$
\text{Sortino} = \frac{(\frac{365}{n}\sum_{i=0}^n{R_i}) - R_{rf}}{\sqrt{\frac{365}{n} \cdot \text{var}(R_i \;|\; R_i < 0)}}
$$

_Statistical Confidence_ uses a t-statistic to measure how similar the daily distribution of returns is to a normal distribution with zero mean. Low similarity means higher confidence that a miner’s strategy is statistically different from a random distribution.

$$
t = \frac{\bar{R} - \mu}{s / \sqrt{n}}
$$

| Metric                 | Scoring Weight |
|------------------------|----------------|
| Average Daily PnL      | 100%           |
| Calmar Ratio           | 0%             |
| Sharpe Ratio           | 0%             |
| Omega Ratio            | 0%             |
| Sortino Ratio          | 0%             |
| Statistical Confidence | 0%             |

### Scoring Penalties

There are two primary penalties in place for each miner:

1. Drawdown Limits: Vanta eliminates miners who exceed their intraday or EOD drawdown thresholds. Challenge-period miners are eliminated at 5% intraday or 5% EOD. Miners in main competition are eliminated at 5% intraday or 8% EOD.
2. Risk-Profiling: Miners are penalized for having positions that may create undue risk for copy traders.

To avoid the impact of a risk profiling penalty, we recommend that you avoid doing the following:

- Step three or more times into a position or increasing the max leverage twice on a losing position.
- Use more than 50% of the available leverage on the trade pair or increasing leverage by 150% relative to the entry leverage of the position
- Having uneven time intervals between orders, which would indicate they are not TWAP-scheduled orders.

Full implementation details may be found [here](https://docs.taoshi.io/tips/p19/).

The Max Drawdown penalty and Risk Profiling penalty help us detect the absolute and relative risks of a miner's trading strategy in real time.

### Fees and Transaction Costs

We want to simulate real costs of trading for our miners, to make signals from Vanta more valuable outside our platform. To do this, we have incorporated three primary costs: **Cost of Carry**, **Slippage**, and **Spread Fee**.

Cost of carry is reflective of real exchanges, and how they manage the cost of holding a position overnight. This rate changes depending on the asset class, the logic of which may be found in [our proposal 4](https://docs.taoshi.io/tips/p4/).

Slippage costs are modeled to estimate the difference between a trade's expected price (typically the last traded price or mid-price between the best bid and ask) and its actual execution price. This cost is higher for larger orders, as well as for assets with lower liquidity and higher volatility. Slippage is only applied to market orders. Read more in [proposal 16](https://docs.taoshi.io/tips/p16/).

Spread fee is applied to crypto, equities and commodities orders and is calculated as a percentage of the order's USD value (see the table below). This fee simulates a transaction cost that a normal exchange would add.

##### Implementation Details

**Carry Fees:**

A carry fee is charged at each interval based on the current market value of the position. The fee is calculated as a percentage of the position's market value and deducted at each fee interval.

| Market      | Fee Period | Fee Per Interval                | Annual Rate |
|-------------|------------|-----------------------------------|-------------|
| Forex       | 24h        | 0.008% × position market value  | 3%          |
| Crypto      | 8h         | 0.01% × position market value   | 10.95%      |
| Commodities | —          | None for standard positions      | 0%          |
| Equities    | 24h        | See below                        | —           |

The rates above apply to Vanta-native trade pairs (`TradePair.src == VANTA`). Equities don't use the flat carry fee above — instead, at each UTC midnight: SHORT positions accrue a **3%/yr stock-borrow fee** on the position's market value, and LONG positions accrue **6.6%/yr margin interest** on the borrowed (margin loan) portion of the position only, not the full market value.

Positions in Hyperliquid-sourced trade pairs (`TradePair.src == HYPERLIQUID`) are charged actual, live Hyperliquid funding rates instead of the flat carry fee (or the equities borrow/margin-interest fee) above, regardless of asset class. This includes most crypto perp pairs (the USDC-quoted ones; native USD-denominated crypto pairs are blocked in their favor), all commodities and indices pairs, and a subset of equities (e.g. NVDA, AAPL, COIN, MSTR — offered both as Vanta-native and as Hyperliquid-linked USDC perps).

**Spread Fee (Transaction Fee):**

| Market      | Spread Fee Rate       | Applied To           |
|-------------|-----------------------|----------------------|
| Forex       | None                  | N/A                  |
| Indices     | None                  | N/A                  |
| Crypto      | 0.03% \* order value  | Each order placed    |
| Equities    | 0.01% \* order value  | Each order placed    |
| Commodities | 0.005% \* order value | Each order placed    |

The rate depends only on asset class — market and limit orders, and both legs of a bracket order, are all charged the same.

### Leverage Limits

We also set limits on leverage usage, to ensure that the network has a level of risk protection and mitigation of naive strategies. Two caps apply to every order, and an order is sized down to whichever is tighter.

**[Positional leverage limit](https://docs.taoshi.io/tips/p5/)** — the cap on a single position, taken from the trade pair's own `max_leverage`. For a regular miner this does not scale with account size:

| Asset class | Per-pair leverage range |
|------|--------|
| Crypto (Hyperliquid USDC perps) | 0.01x – 1.0x |
| Forex | 0.1x – 10x |
| Equities | 0.01x – 2x |
| Commodities (Hyperliquid USDC perps) | 0.01x – 1.0x |

The authoritative per-pair values are in [`vali_objects/trade_pair.py`](../vali_objects/trade_pair.py) and are published per pair by `GET /trade-pairs` as `min_leverage` / `max_leverage`.

**[Portfolio leverage limit](https://docs.taoshi.io/tips/p10/)** — the sum of all open position leverages. This one *does* scale with your leverage tier, which is determined purely by account size:

- **Tier 2**: account size < $200K
- **Tier 3**: $200K ≤ account size < $1M
- **Tier 4**: account size ≥ $1M

| Tier | Crypto | Forex  | Commodities | Equities |
|------|--------|--------|-------------|----------|
| 2 (<$200K)    | 2.0x | 10.0x | 2.0x | 1.5x |
| 3 ($200K–$1M) | 3.0x | 15.0x | 3.0x | 2.0x |
| 4 (≥$1M)      | 4.0x | 20.0x | 4.0x | 2.0x |

For example, a Tier 4 forex miner can open 20 positions at 1x leverage each, or 10 positions at 2x leverage each.

These tables are `ValiConfig.LEGACY_TIER_PORTFOLIO_LEVERAGE_BY_ASSET_CLASS`. Entity subaccounts run different curves entirely — see [entity_miner.md](entity_miner.md#leverage-limits).

An order that would breach a cap is **clamped to the room left** rather than rejected; the order response carries `binding_cap` naming the cap that shrank it. An order with no room at all is rejected with the same text in `error_messages`.

## Incentive Distribution

**Debt-Based Weight Calculation** (Active December 2025+)

Starting in December 2025, Vanta uses a debt-based scoring algorithm to calculate miner weights:

1. **Previous Week's Performance**: Calculate each miner's needed payout from previous week (PnL × penalties in USD)
2. **Current Week's Emissions**: Sum emissions already received in current week (in USD)
3. **Remaining Debt**: Calculate remaining payout = needed - actual (in USD)
4. **Weight Assignment**: Weights are proportional to remaining debt, targeting payout completion by midnight on Sunday
5. **Dynamic Dust Weights**: Miners on the existing rules receive minimum weights based on their challenge period status:
   - MAINCOMP: 3× dust floor (scaled up to +1 dust based on 30-day performance)
   - CHALLENGE/PLAGIARISM: 1× dust floor (scaled up to +1 dust based on 30-day performance)
   - UNKNOWN: 0× dust (no weight)
6. **Burn Address**: Excess weight (when sum < 1.0) goes to burn address (UID 229 mainnet / UID 5 testnet)
7. **Standard accounts**: a [standard account](#standard-account-track) is paid its owed amount and no more: its weight is capped at what it is still owed for the week, it takes no share of the surplus the other miners split, and it receives no dust weight in any stage. When emissions fall short of everything owed, every miner receives the same fraction of the payout it is owed.

This system ensures miners are compensated fairly based on their performance while maintaining network security through minimum weights and preventing weight concentration through the burn mechanism.

## Holidays

Forex is closed on the following holidays. Market orders are rejected, and other orders are stored and wait for the market to reopen:

| Holiday       | Date                      | Asset |
|---------------|---------------------------|-------|
| New Years     | Jan 1                     | Forex |
| Good Friday   | Friday before Easter      | Forex |
| Christmas Day | Dec 25                    | Forex |
| Boxing Day    | Dec 26                    | Forex |

Where a holiday falls on a weekend, it is observed on the nearest working day.

Equities follow the NYSE/Nasdaq holiday and early-close calendar (see [Market Hours and Order Types](#market-hours-and-order-types)). Crypto, commodities, indices and other Hyperliquid perps trade through all holidays.

# Easy Setup

Here are platforms that allows you to trade on Vanta with a simple interface or connect to an existing API. These facilitate trading so you can focus on building your strategy.

1. [Horizon](https://x.com/taoshiio/status/1895516351814365201)
2. [Delta Prop Shop](https://x.com/DeltaDeFi_)

# Default Setup

For our power users with more technical knowledge, we've setup some helpful infrastructure for you to send in signals to the network programatically.

When you run `neurons/miner.py`, a REST server starts automatically on port 8088 to receive order signals. You do not need to run any separate server process. Submit signals via `POST http://127.0.0.1:8088/api/submit-order`. To see an example, use `mining/sample_signal_request.py`. Full API documentation is available in [docs/miner_rest_server.md](miner_rest_server.md).

The current flow of information is as follows:

1. Run `neurons/miner.py` — the REST server starts automatically alongside the miner
2. Send order signals from your choice of data provider (TradingView, python script, manually running `mining/sample_signal_request.py`)
3. Allow the miner to automatically send in your signals to validators
4. Validators update your existing positions, or create new positions based on your signals
5. Validators track your positions returns
6. Validators review your positions to assess drawdown every few seconds to determine if a miner should be eliminated (see main README for more info)
7. Validators wait for you to send in signals to close out positions (FLAT)
8. Validators set weights based on miner returns every 5 minutes based on portfolio performance with both open and closed positions.

When getting set up, we recommend running `neurons/miner.py` and `mining/sample_signal_request.py` locally to verify that order signals can be created and parsed correctly.

After that, we suggest running `neurons/miner.py` on testnet and sending test signals via `mining/sample_signal_request.py`. Inspect the log outputs to ensure that validators receive your orders. Ensure you are on your intended environment and add the appropriate testnet flags.

| Environment | Netuid |
| ----------- |--------|
| Mainnet     | 8      |
| Testnet     | 116    |

The simplest way to get a miner to submit orders to validators is by manually running `mining/sample_signal_request.py`. However, we expect most top miners to interface their existing trading software with `neurons/miner.py` directly to automatically send trade signals.

**DANGER**

- Do not expose your private keys.
- Only use your testnet wallet.
- Do not reuse the password of your mainnet wallet.
- Make sure your incentive mechanism is resistant to abuse.
- Your incentive mechanisms are open to anyone. They emit real TAO. Creating these mechanisms incur a lock_cost in TAO.
- Before attempting to register on mainnet, we strongly recommend that you run a miner on the testnet.
- Miners should use real exchange prices directly for training and live data purposes. This should come from MT5 and CB Pro / Binance. They should not rely on the data sources validators are providing for prices, as the data is subject to change based on potential downtime and fallback logic.

# System Requirements

- Requires **Python 3.10.**
- [Bittensor](https://github.com/opentensor/bittensor#install)

Below are the prerequisites for miners. You may be able to make a miner work off lesser specs but it is not recommended.

- 2 vCPU + 8 GB memory
- Run the miner using CPU

# Getting Started

## 1. Install Vanta

Clone repository

```bash
git clone https://github.com/taoshidev/vanta-network.git
```

Change directory

```bash
cd vanta-network
```

Create Virtual Environment

```bash
python3 -m venv venv
```

Activate a Virtual Environment

```bash
. venv/bin/activate
```

Disable pip cache

```bash
export PIP_NO_CACHE_DIR=1
```

Install dependencies

```bash
pip install -r requirements.txt
```

Note: You should disregard any warnings about updating Bittensor after this. We want to use the version specified in `requirements.txt`.

Create a local and editable installation

```bash
python3 -m pip install -e .
```

Create `vanta_api/api_keys.json` and replace xxxx with your API key. The API key value is determined by you and must be passed as the `Authorization` header when sending signals to the REST server.

```json
{
  "my_api_key": {
    "key": "xxxx",
    "tier": 200
  }
}
```

## 2. Create Wallets

This step creates local coldkey and hotkey pairs for your miner.

The miner will be registered to the subnet specified. This ensures that the miner can run the respective miner scripts.

Create a coldkey and hotkey for your miner wallet. A coldkey can have multiple hotkeys, so if you already have an existing coldkey, you should create a new hotkey only. Be sure to save your mnemonics!

```bash
btcli wallet new_coldkey --wallet.name <wallet>
btcli wallet new_hotkey --wallet.name <wallet> --wallet.hotkey <miner>
```

You can list the local wallets on your machine with the following.

```bash
btcli wallet list
```

## 2a. Getting Testnet TAO

### Miners' Union Testnet Token Faucet

The Miners' Union maintains a testnet token faucet here: https://app.minersunion.ai/testnet-faucet

## 3. Register keys

This step registers your subnet miner keys to the subnet, giving it the first slot on the subnet.

```bash
btcli subnet register --wallet.name <wallet> --wallet.hotkey <miner>
```

To register your miner on the testnet add the `--subtensor.network test` and `--netuid 116` flags.

Follow the below prompts:

```bash
>> Enter netuid (0): # Enter the appropriate netuid for your environment (8 for the mainnet)
Your balance is: # Your wallet balance will be shown
The cost to register by recycle is τ0.000000001 # Current registration costs
>> Do you want to continue? [y/n] (n): # Enter y to continue
>> Enter password to unlock key: # Enter your wallet password
>> Recycle τ0.000000001 to register on subnet:8? [y/n]: # Enter y to register
📡 Checking Balance...
Balance:
  τ5.000000000 ➡ τ4.999999999
✅ Registered
```

## 4. Check that your keys have been registered

This step returns information about your registered keys.

Check that your miner has been registered:

```bash
btcli wallet overview --wallet.name <wallet>
```

To check your miner on the testnet add the `--subtensor.network test` flag

The above command will display the below:

```bash
Subnet: 8 # or 116 on testnet
COLDKEY  HOTKEY   UID  ACTIVE  STAKE(τ)     RANK    TRUST  CONSENSUS  INCENTIVE  DIVIDENDS  EMISSION(ρ)   VTRUST  VPERMIT  UPDATED  AXON  HOTKEY_SS58
wallet   miner    196    True   0.00000  0.00000  0.00000    0.00000    0.00000    0.00000            0  0.00000        *      134  none  5HRPpSSMD3TKkmgxfF7Bfu67sZRefUMNAcDofqRMb4zpU4S6
1        1        1            τ0.00000  0.00000  0.00000    0.00000    0.00000    0.00000           ρ0  0.00000
                                                                               Wallet balance: τ4.998999856
```

## 6. Run your Miner

Run the subnet miner:

```bash
python neurons/miner.py --netuid 8  --wallet.name <wallet> --wallet.hotkey <miner>
```

To run your miner on the testnet add the `--subtensor.network test` flag and override the netuuid flag to `--netuid 116`.

To enable debug logging, add the `--logging.debug` flag

You will see the below terminal output:

```bash
>> 2023-08-08 16:58:11.223 |       INFO       | Running miner for subnet: 8 on network: ws://127.0.0.1:9946 with config: ...
```

## 7. Stopping your miner

To stop your miner, press CTRL + C in the terminal where the miner is running.

# Running Multiple Miners

You may use multiple miners when testing if you pass a different port per registered miner.

You can run a second miner using the following example command:

```bash
python neurons/miner.py --netuid 116 --subtensor.network test --wallet.name <wallet> --wallet.hotkey <miner2> --logging.debug --axon.port 8095
```



# Vanta CLI: Selecting your asset class and managing collateral

Miners on the existing rules are required to select an asset class before submitting orders (a [standard account](#standard-account-track) trades all markets and opens with `vanta account open` instead). They are also required to deposit a minimum of 300 Theta as collateral, up to a maximum of 1000 Theta. Asset class selection and Collateral can be managed from the Vanta CLI.

### Installing the Vanta CLI

The [Vanta CLI](vanta_cli.md) is now installed with Vanta. Check it with:

```bash
vanta --version
```

If you installed an earlier release, the old standalone `vanta-cli` package may still be installed and will break the `vanta` command. Remove it and reinstall:

```bash
pip uninstall -y vanta-cli
pip install -r requirements.txt
python3 -m pip install -e .
```

See [Upgrading from the standalone vanta-cli](vanta_cli.md#upgrading-from-the-standalone-vanta-cli) for details.

### Selecting an asset class with the Vanta CLI

Miners can select an asset class using the following command. Once an asset class is selected, it cannot be changed. Miners who wish to participate in multiple asset classes must register another miner. A miner on the [standard account track](#standard-account-track) selects no asset class: its account trades all markets.

```bash
vanta asset select
```

To select an asset class on the testnet add the `--subtensor.network test` flag

### Depositing and managing collateral

Miners can also deposit and manage collateral using the following commands:

View deposited collateral

```bash
vanta collateral list
```

Deposit collateral

```bash
vanta collateral deposit
```

Withdraw collateral. For a miner on the existing rules without a fixed size, withdrawn collateral is subject to slashing proportional to the miner's current drawdown. For a miner whose size is fixed (rule 3) and for a standard account, collateral above the locked theta leaves without a slash (for a fixed size, only down to 300 Theta: below that, withdrawals are slashed as above), while a withdrawal into the locked theta closes the account for good with a slash for the current drawdown (see [Withdrawals, closing and elimination](#withdrawals-closing-and-elimination)); the command shows this and asks for confirmation. A miner on the existing rules who is eliminated will have their collateral deposit slashed and burnt; for a standard account at most the locked theta is slashed, as that section describes.

```bash
vanta collateral withdraw
```

To manage collateral on the testnet add the `--subtensor.network test` flag

### Opening the trading account

A miner on the [standard account track](#standard-account-track) opens its account once its collateral is deposited; the account trades all markets, on leverage tier 3 (Boost II). Omit `--drawdown-tier` or `--account-size` to pick from a prompt. `--referral <pem_hotkey>` names the permissionless entity miner that referred you.

Before asking for confirmation the command shows the quote:
- each drawdown tier's limits and collateral percentage
- the deposit for each account size, and which sizes your collateral covers
- the share of every payout you are paid
- whether all account slots are taken, in which case nothing can open
- whether an opening now burns its collateral ([burn rules](#accounts-opened-under-the-burn-rules))

The request carries the percentage you confirmed, so a price that rose in between is refused rather than charged. Once the account is open, the command prints its size, its drawdown tier, the locked theta (or, under the burn rules, the collateral burned, its dollar cost and when it is refunded) and the theta price at opening.

```bash
vanta account open --drawdown-tier medium --account-size 50000
```

Before 2026-12-12 00:00 UTC the command asks for the leverage tier instead (`--tier`), and the account size follows your collateral.

An account opened under the [burn rules](#accounts-opened-under-the-burn-rules) is closed for good with the command below, once every position is closed; it says whether the cost is refunded. An account that locks its collateral closes by withdrawing into the locked theta instead.

```bash
vanta account close
```

# Miner Dashboard

The old local miner dashboard has been replaced by a new dashboard which can be accessed here:

- Mainnet: https://dashboard.taoshi.io
- Testnet: https://testnet.dashboard.taoshi.io

## Logging In

In order to view your miner's private positions and orders, you will need to log in to the dashboard and authenticate using a browser wallet, such as [polkadot.js](https://polkadot.js.org/extension/).

![Imgur](https://i.imgur.com/1gn58nM.png)

You may connect multiple miner hotkeys, and switch between them.

![Imgur](https://i.imgur.com/d8Yynxl.png)

Once connected, clicking the `Miner Dashboard` button will bring you to your logged in miner's page.

![Imgur](https://i.imgur.com/SrgtRpx.png)

## From the command line

You can also read your own miner's data straight from the validator, signed with the miner's hotkey (no API key needed):

```bash
vanta miner dashboard --wallet.name miner --wallet.hotkey default
vanta miner positions --wallet.name miner --wallet.hotkey default
```

Any script can do the same by signing its requests: see [Reading One Hotkey's Data](validator_rest_server.md#reading-one-hotkeys-data). A miner can only read its own hotkey this way.

## Important Note

The miner will only have data if validators have already picked up its orders.
A brand new miner may not have any data until after submitting an order.

# Issues?

If you are running into issues, please run with `--logging.debug` and `--logging.trace` set so you can better analyze why your miner isn't running.

# Terms of Service

We do not permit any third-party strategies to be used on the platform which are in violation of the terms and services of the original provider. Failure to comply will result in miner removal from the platform.
