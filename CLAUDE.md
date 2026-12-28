# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

The Vanta Network (formerly Proprietary Trading Network/PTN) is a Bittensor subnet (netuid 8 mainnet, 116 testnet) developed by Taoshi. It operates as a competitive trading signal network where miners submit trading strategies and validators evaluate their performance using sophisticated metrics and risk-adjusted scoring.

## Development Commands

### Python Environment Setup
```bash
python3 -m venv venv
. venv/bin/activate
pip install -r requirements.txt
python3 -m pip install -e .
```

### Running Components
```bash
# Validator (production with PM2) - uses "vanta" process name
./run.sh --netuid 8 --wallet.name <wallet> --wallet.hotkey <hotkey>

# Miner
python neurons/miner.py --netuid 8 --wallet.name <wallet> --wallet.hotkey <miner>

# Validator (development mode)
python neurons/validator.py --netuid 8 --wallet.name <wallet> --wallet.hotkey <default>

# Signal reception server for miners
./run_receive_signals_server.sh

# Utility scripts in runnable/
python runnable/check_validator_weights.py
python runnable/daily_portfolio_returns.py
python runnable/local_debt_ledger.py
```

### Testing
```bash
# Run all validator tests
python tests/run_vali_testing_suite.py

# Run specific test file
python tests/run_vali_testing_suite.py test_positions.py
```

## Architecture Overview

### Core Network Components
- **`neurons/`** - Main network participants
  - `validator.py` - Validator orchestration and network management
  - `miner.py` - Miner signal generation and submission
  - `validator_base.py` - Base validator functionality
  - `backtest_manager.py` - Backtesting utilities
- **`vali_objects/`** - Validator logic and services
  - `challenge_period/` - Bucket state machine: challenge, promotion, the standard account track and the pro account track
  - `plagiarism/` - Polls the external plagiarism service and tracks flagged miners
  - `position_management/` - Position tracking and management
  - `price_fetcher/` - Real-time price data services
  - `miner_account/` - Per-miner account state: balance, account size, asset class, leverage tier, capital used, the standard account record (`standard_miner.py`), and the owner-set display name (`display_name.py`; coldkey-signed `POST /profile`, `vanta profile set-name` or the entity gateway's `POST /api/profile`, for any account, a subaccount signed by its entity's coldkey; set on the mothership, which refuses a name another account holds in any case, and taken by the others from its checkpoint)
  - `hl_funding/` - Live Hyperliquid funding rates for HL-sourced positions
  - `scoring/` - Performance metrics calculation
  - `statistics/` - Miner performance statistics
  - `utils/` - Utility services (elimination, asset selection, MDD checking, limit orders, market orders, entity collateral)
  - `utils/leverage_utils.py` - Resolves which leverage curve (legacy / standard tier / pro) an account is on and clamps order size
  - `vali_dataclasses/` - Data structures for positions, orders, and the perf/debt/penalty/weekly-seal ledgers
- **`shared_objects/`** - Common infrastructure
  - `rpc/` - RPC architecture (server_orchestrator, rpc_server_base, rpc_client_base)
  - `locks/` - Position locking mechanisms
  - `metagraph/` - Metagraph management and caching
  - Utilities: cache_controller, slack_notifier, error_utils
  - `pem_envelope.py` - Builds, signs and verifies the order envelope a trader signs for a permissionless entity miner (`docs/pem_envelope.md`)
- **`miner_objects/`** - Miner tooling
  - `prop_net_order_placer.py` - Order placement utilities
  - `position_inspector.py` - Position analysis tools
- **`entity_management/`** - Entity miners: entity registration and roles (`EntityRole`: `entity_miner`, `permissionless_entity_miner`), subaccount creation, bucket promotion, and payout calculation
- **`template/`** - Bittensor protocol definitions and base classes

### Data Infrastructure
- **`data_generator/`** - Financial market data services: Polygon/Massive (Business FMV for equities, forex), Polygon/Massive Nasdaq Basic (`polygon_nasdaq_basic_data_service.py`: equities quotes and pre/post-market trades, auto-detected per key), Tiingo (forex), Hyperliquid (crypto, commodities, indices, equity perps), Databento (optional equities quotes)
- **`vanta_api/`** - Vanta Network API layer
  - `base_rest_server.py` - Shared REST server base; `miner_rest_server.py`, `entity_miner_rest_server.py`, `validator_rest_server.py` - per-role REST servers for signal submission and queries
  - `websocket_server.py` / `websocket_client.py` - Real-time WebSocket communication
  - `miner_api_manager.py`, `entity_miner_api_manager.py`, `validator_api_manager.py` - API key and authentication management
  - One-hotkey reads (`/miner/<hotkey>`, `/miner-positions/<hotkey>`, the per-hotkey ledgers, `/statistics/<hotkey>/`, `/challenge-period/<hotkey>` (`?account=true` adds `standard_account`: whether this validator holds a standard account record for the hotkey, when it opened and when and why it closed, on the 404 too), `/orders/<hotkey>`, `/limit-orders/<hotkey>`, `/entity/<hotkey>` (and a PEM's `/entity/<hotkey>/traders` and `/entity/<hotkey>/splits`), the subaccount dashboards and limits) go through `ValidatorRestServer._authorize_hotkey_read`: an API key (an admin key, tier `ADMIN_API_TIER` 500, reads everything; below it an entity's key, recognised by its alias being a registered entity hotkey, reads only its entity and subaccounts (a PEM also its traders: a non-synthetic hotkey whose `StandardMinerAccount.referral_hotkey` is the PEM or with an order it relayed in its live or archived positions, by key or signature, checked last and failing closed); any other key reads at its tier) or the hotkey's (or its entity's) signature in `Vanta-Hotkey` / `Vanta-Timestamp` / `Vanta-Signature` over `{METHOD}|{path}|{timestamp}`, within 60s (`HOTKEY_READ_SIGNATURE_WINDOW_MS`); `vanta miner dashboard|positions` signs with the hotkey. Bulk endpoints are not scoped
  - Coldkey-signed requests (`/entity/register`, `/request-api-key`, `/entity/create-subaccount`, `/entity/set-endpoint`, `/asset-selection`, `/account/open`, `/profile`) carry `nonce` and `timestamp` and sign the sorted JSON of their fields plus an unsent `action` (`entity_register`, `request_api_key`, `create_subaccount`, `set_endpoint`, `asset_selection`, `account_open`; `/profile` signs `set_display_name`; an `/account/open` request with none of its optional fields (the drawdown tier terms, `burn_collateral`, `burn_extrinsics`, `burn_tx_hashes`, `netuid`, `referral_hotkey`; `burn_blocks` is never signed) may be signed without it, as vanta-cli before 3.4.0 does); each nonce is single use within the 5-minute `NonceManager` window (401 otherwise), and a missing field is a 400 asking for the latest vanta-cli (`VANTA_CLI_VERSION` in `vanta_cli/src/config.py`, with `ValiConfig.VANTA_CLI_UPDATE_STEPS`); `/entity/register` and `/request-api-key` also sign `network`. What takes collateral held under a hotkey, `/collateral/withdraw`, `/entity/register` and an `/account/open` naming no burns, also needs `hotkey_signature`, the hotkey's own signature of the message its coldkey signed (`_signed_by_hotkey`; the hotkey in its standard SS58 form, prefix 42): owning a hotkey on chain does not show that the caller holds its key. Subaccount creation signs every optional field sent, `drawdown_criteria`, `leverage_tier` and `client_ref` included
  - `POST /entity/subaccount/eliminate` takes an admin key or the owning entity's key (other tier-200 keys 403; `subaccount_id` a non-negative JSON integer, `reason` at most 256 chars); `POST /entity/subaccount/payout` gives an entity's key only its own subaccounts; `GET /entities` lists only the caller's entity for an entity key below the admin tier; `POST /admin/rebuild-account/<hotkey>` needs an admin key (`preview` a boolean, `open_ms_after` an integer or null)
  - `nonce_manager.py` - Request nonce handling
  - API keys file (`vanta_api/api_keys.json`): the validator REST and WebSocket servers accept only `{"key": str, "tier": int}` entries (`APIKeyMixin(allow_legacy_api_keys=False)`); a file with any other entry is not loaded and the keys already loaded stay. Miner and entity gateways still accept the legacy bare-string form
- **`mining/`** - Signal processing pipeline
  - `received_signals/` - Incoming miner signals
  - `processed_signals/` - Validated and processed signals
- **`validation/`** - Validator state persistence
  - `miners/` - Per-miner performance and position data
  - `entities/` - Entity and subaccount records (`ValiConfig.ENTITY_DATA_DIR`)
  - `challengeperiod.json`, `eliminations.json`, `perf_ledgers.json`, `miner_account_sizes.json` - Checkpointed service state
  - `tmp/` - Temporary processing files
- **`runnable/`** - Utility scripts and analysis tools
  - Portfolio analytics, debt ledger management, elimination analysis
  - Checkpoint validation and migration scripts
- **`tests/`** - Test suites
  - `vali_tests/` - Comprehensive validator unit and integration tests
  - `validation/` - Validation-specific test scenarios
  - `shared_objects/` - Shared infrastructure tests

### RPC Architecture
The system uses a distributed RPC architecture for inter-process communication:
- **Server Orchestrator**: Manages lifecycle of all RPC servers
- **23 RPC Services** (registered in `server_orchestrator.py`): Position management, elimination, plagiarism, price fetching, ledgers, miner accounts, entities, entity collateral, market orders, HL funding, etc.
- **Port Range**: 50000-50027 (centrally managed in vali_config.py)
- **Connection Modes**: LOCAL (direct/testing) and RPC (network/production)

### Key Configuration Files
- **`vali_objects/vali_config.py`** - Main validator configuration
  - RPC service definitions and ports
  - Trade pair definitions (crypto, forex, equities, indices)
  - Scoring weights and risk parameters
  - Challenge period and elimination thresholds
- **`miner_config.py`** - Miner configuration
- **`requirements.txt`** - Python dependencies (Bittensor 10.3.0, Pydantic 2.10.3, financial APIs)
- **`meta/meta.json`** - Version management (subnet_version: 8.18.1)
- **`setup.py`** - Package setup (taoshi-prop-net)

## Trading System Architecture

### Signal Flow
1. Miners submit LONG/SHORT/FLAT signals via Vanta API (REST/WebSocket). A client-provided `order_uuid` (each item of a FLAT_ALL / LIMIT_CANCEL list, each bracket `order_uuid`) must match `ValiConfig.ORDER_UUID_PATTERN` (1–128 of `A-Z a-z 0-9 _ - : .`), checked at intake by `Signal.validate_intake`; position and limit order file names go through `ValiBkpUtils.join_file`, which takes only a single path component. The miner sends each order to the mothership, found by its hotkey, and to every other validator chosen by chain stake weight (`metagraph_client.get_validator_axons()`, `STAKE_MIN`; on testnet every served axon), the same rule validators broadcast on; the validator permit and validator trust are not consulted, since under Null consensus one UID holds them
2. Validators receive and validate signals through `vanta_api/validator_rest_server.py`
   - **Speed bump** (latency arbitrage is not allowed): each request from an account whose speed bump is on (`MinerAccount.speed_bump`, `vali_objects/miner_account/speed_bump.py`) is held until `ValiConfig.SPEED_BUMP_MS` (3s) after `ValidatorBase.receive_signal` took it, on the event loop and not in the 32-worker pool, then processed as if it arrived then (`received_ms` keeps the arrival): market, FLAT, FLAT_ALL, limit/stop-limit/bracket placement, edits and cancels. The validator reads the accounts from `MinerAccountClient`'s local cache (5s). At the end of the hold a fill takes no websocket price older than 3s (`max_price_age_ms`: REST otherwise, a REST price without a bid and ask taking the newest quote's spread; none if REST has nothing), and a market order whose attached stop loss or take profit no longer fits the fill price is refused whole; market-triggered fills (stops, take profits, resting limits, a stop-limit's limit order) are not held, and the 15s cooldown runs from the fill
   - The mothership turns it on when an account's 3-second markout score (`vali_objects/miner_account/markout.py`: each ORGANIC fill's (not a triggered stop-limit's) side × (our mid 3s later − mid at the fill) / mid × USD notional, fills ≤3s apart merged, score Σm / √Σm²) reaches `MARKOUT_SPEED_BUMP_Z` (5) over 7 or 30 days. Slack hears of it, and of a score reaching `MARKOUT_ALERT_Z` (3), with the accounts sharing its request IPs or coldkey; every scored fill is logged to `validation/markouts/`. An admin turns it on or off with `POST /admin/speed-bump/<hotkey>` (tier 500), and the score restarts after an "off". It is broadcast as `SpeedBumps`; the checkpoint and `/collateral/` carry the full record, the dashboards and `/statistics` only on/off; HL-linked subaccounts are never scored or held
3. Real-time price validation using multiple data sources (Hyperliquid, Polygon/Massive, Tiingo, Databento). For equities a Nasdaq Basic quote replaces FMV when one is within 8s (`PriceSource.apply_nasdaq_fmv_rule`)
4. Position tracking via RPC services with leverage limits and slippage modeling
5. Performance calculation using debt-based scoring system

**Permissionless entity miners (PEM)**: an entity registered with the `permissionless_entity_miner` role (`vanta entity register --role permissionless_entity_miner --take 0.2`, 1,000 theta per role, waived for the roles a hotkey is listed for on the mothership's entity whitelist (`validation/entity_whitelist.json`, tier-500 `GET`/`POST /admin/entity-whitelist`, `DELETE /admin/entity-whitelist/<hotkey>`; recorded as `EntityData.fee_waived_roles`), a take from `ValiConfig.PEM_MIN_TAKE` (0.2) to `PEM_MAX_TAKE` (1.0) inclusive, refused outside it by `/entity/register` (400, before the signature check), in the mothership's registration broadcast and (the take dropped) in a checkpoint sync; one hotkey may hold both roles, counted once toward `MAX_REGISTERED_ENTITIES`) relays orders its traders sign. Traders are standard accounts under their own hotkeys, not subaccounts; the PEM posts their trader-signed `/collateral/deposit` and `/account/open`. The trader signs a payload (`shared_objects/pem_envelope.py`); the PEM posts it to its entity miner's `POST /api/pem/submit-order`, which forwards it in `SendSignal.origin_payload` / `origin_signature`. The validator (`Validator._receive_signal_sync`) checks the trader's signature, that the sender holds the role, is not eliminated (the `EliminationClient` local cache, refused as `relay_check_unavailable` for a retry until its first refresh lands; an elimination leaves the role in place, so `register_entity` refuses the role to an eliminated hotkey before any fee) and is the payload's `relay_hotkey`, the netuid, a 60s/5s freshness window (`PEM_ENVELOPE_MAX_AGE_MS` / `PEM_ENVELOPE_MAX_FUTURE_MS`) and the trader's registration, refuses a payload or order uuid already known to be used before counting the trader's rate limit, claims the payload's SHA-256 so each payload is used once (fail closed: `check_and_add(..., fail_open=False, not_before_ms=timestamp_ms)` refuses when the store is unreachable or started after the payload was signed), and processes the order as the trader with `relay_hotkey` passed down (the speed bump that applies is the trader's, the envelope's `origin_hotkey`, not the PEM's). Registrations and roles added reach the other validators through the mothership's `EntityRegistration` broadcast (`EntityManager.broadcast_entity_registration`); `register_entity` reserves the hotkey under the master lock, slashes on chain with no lock held, then commits; a registered entity adding a role pays from `get_entity_collateral_headroom` (collateral less its subaccounts' requirement) and the fee is reserved in the collateral cache before the slash (refunded if it fails; `offset_collateral_cache(..., balance_if_missing=)` creates the entry for an entity not cached yet). A relayed bracket without a signed `order_uuid` gets `<payload sha256[:16]>-bracket-<i>`, so every validator assigns the same one. Relayed orders are limited per sender before verification (`PEM_RELAY_RATE_LIMIT_PER_MINUTE` 1,200), on top of the per-sender order limit every sending hotkey has (`ORDER_SENDER_RATE_LIMIT_PER_MINUTE` 1,200, which an entity miner's subaccounts share) and the trader's own 10 orders a minute (each account has its own), rate-limit refusals set `should_retry=False`, and a signal `order_uuid` that differs from `miner_order_uuid` is refused. Refusals carry `SendSignal.error_code` (`OrderErrorCode` in `vali_objects/enums/order_error_code_enum.py`; table in `docs/pem_envelope.md#refusal-codes`), passed through the placer to the gateway; a payload signed before the claim store started is `signed_before_restart` (the claim returns None), distinct from `duplicate`. `/api/submit-order` and `/api/pem/submit-order` answer 503 when the placer reports `retryable` (unreachable or failed send, order state unknown), 400 for a rejection; such a send is filed with `unconfirmed: true`, and `/api/order-status` reports it as `unconfirmed`. `/entity/register` signs `action` (`entity_register`, not sent), `role` (required), `network`, `nonce` and `timestamp`; `/request-api-key` signs `action` (`request_api_key`), `network`, `nonce` and `timestamp`, so neither verifies on the other, and `network` (`finney` or `test`) must be the REST server's own (`ValidatorRestServer.network`, from its netuid), so neither can be replayed on the other network. `NonceManager` refuses a request signed before it started, so used nonces lost in a REST restart can't be replayed. `Order.relay_hotkey` is set on every order the signal creates and inherited by limit/stop-limit fills, brackets and FLAT_ALL closes; validator-generated orders leave it None. A trader's coldkey may name a PEM as `referral_hotkey` in `/account/open` (`vanta account open --referral`, signed with the request): the mothership checks it holds the role, is not eliminated and is not the trader's own hotkey before anything is burned or locked, and records it on `StandardMinerAccount.referral_hotkey`, fixed for good (accounts opened before have none). A PEM closes itself for good (coldkey-signed `POST /entity/close`, `vanta entity close`, signing `close_pem`, `network`, `nonce`, `timestamp`) or is blacklisted by an admin until lifted (tier-500 `GET`/`POST /admin/entity-blacklist`, `DELETE /admin/entity-blacklist/<hotkey>`); both are single states on `EntityData` (`pem_closed_at_ms`, `pem_blacklisted_at_ms`, versioned by a strictly increasing `pem_status_updated_ms` so a lifted blacklist reaches peers through the `EntityRegistration` broadcast and the sync). Either keeps the role but makes it inactive (`EntityData.pem_active`, `is_permissionless_entity_miner(..., active_only=True)`): relays refused as `relay_deactivated`, no new referrals, and a PEM holding no other role frees its slot (`occupies_entity_slot`). The profit split (`DebtBasedScoring.split_pem_shares`, applied in `WeightCalculatorManager._compute_miner_weights` to each standard account's weekly gross payout F, the `payout_penalized` before the account's `miner_share` (0.8 from the tiers' start, else 1.0), recomputed every run): the referral gets (`pem_take` − `PEM_TERMINAL_SHARE` 0.01) × F whoever relays; 0.01 × F goes to the week's relays by the profit each one's orders realized (`Order.realized_pnl` grouped by `relay_hotkey`; a group at a net loss gets none; the direct group's part, and all of it in a week with no profit, is paid to no one and goes to the other miners); the trader keeps F less the PEMs' shares, at most `miner_share` × F and, with an active referral, at most (1 − `pem_take`) × F; only PEMs in `get_active_pem_takes()` (active now) are paid (an inactive PEM's share is paid to no one, not to the trader), so a lifted blacklist is owed its weeks again. Each PEM's shares are weighed as capped owed emission under `<pem>#pem_shares` (`PEM_SHARE_KEY_SUFFIX`), folded into its hotkey's weight; a hotkey with its own payouts too (entity subaccounts) counts received emissions against both pro rata (`own_emission_share`); a PEM not in the metagraph is paid nothing that run. The last run's breakdown (`split_pem_shares(..., breakdown=)`: per trader `gross_usd`, `trader_usd`, `referral_usd`, `terminal_usd`) is kept on the manager (`pem_splits`) and read through `WeightCalculatorClient.get_pem_splits` by `GET /entity/<pem>/splits`; `?by=day` (`by_day=True`, `from_day`/`to_day` day starts, at most `PEM_DAILY_SPLITS_MAX_DAYS` 31) returns `pem_daily_paid`, what the PEM's hotkey received each UTC day against its shares (emissions-ledger chunks times the share `own_emission_share` leaves them), allocated to the oldest week still owed once it has closed and within a week to its traders pro rata, `final` once the ledger has passed the day

### Supported Assets
- **Crypto**: BTC/USDC, ETH/USDC, SOL/USDC, XRP/USDC, DOGE/USDC, ADA/USDC, etc. (Hyperliquid USDC pairs; native USD-denominated equivalents are blocked in favor of these)
- **Forex**: 28 tradable currency pairs (EUR/USD, GBP/USD, USD/JPY, etc.); USDMXN is blocked
  - Grouped into G1-G5 subcategories by liquidity/volume
- **Equities**: Russell 1000 single stocks plus HL-matched additions (COIN, CRCL, MSTR, PLTR, SNDK, INTC, HOOD, SPCX), less the de-listed NSA, AES, AVB, DV, EA, EQR, KVUE, LBRDA, LBRDK, MSGS, QRVO, ROKU, TECH, WBD and WBS (blocked) - priced via Massive Nasdaq Basic quotes (if the key has the expansion) or Business FMV, plus optional Databento
  - Sessions (ET): regular 09:30–16:00; night 21:00–04:00 (Nasdaq 23/5: the evening before each trading day, so Sunday–Thursday nights and none before a holiday, from `ValiConfig.NASDAQ_NIGHT_SESSION_START_MS`, 2026-12-06 21:00; 20:00–21:00 stays closed), pre-market 04:00–09:30 and after-hours 16:00–20:00 are limit-only (`EQUITY_LIMIT_ONLY_SESSIONS`), filling at the limit price on round-lot Nasdaq Basic trades at or through it (`get_equity_session`); market orders, stops and brackets wait for the regular session. Open equity positions are re-valued outside the regular session as well, from the newest websocket quote of any age (`MDDChecker.get_sorted_price_sources`, `websocket_only=True`), so drawdown moves with night and extended-hours prices
- **Indices**: Hyperliquid index perps SP500USDC, XYZ100USDC, EWYUSDC. The 6 Vanta-native indices (SPX, DJI, NDX, VIX, FTSE, GDAXI) are blocked. There is no `indices` MinerAssetClass — index perps are reached through `hl_all`, `all_markets` or a pro account
- **Commodities**: Hyperliquid perps GOLDUSDC, SILVERUSDC, COPPERUSDC, NATGASUSDC, PLATINUMUSDC, WTIOILUSDC. Vanta-native spot XAU/USD and XAG/USD are blocked in their favor

### Performance Evaluation
- **Current Scoring**: Debt-based system tracking emissions, performance, and penalties
  - PnL weight: 100% (other metrics set to 0 in current config)
  - Weights are set from the previous week's PnL (scaled by penalties); payout periods run midnight-to-midnight UTC, Sunday-to-Sunday
- **Legacy Metrics** (configurable): Calmar, Sharpe, Omega, Sortino ratios + returns
  - Weighted average with decay rate (0.075) for recent performance emphasis, 1000-day target ledger window
- **Risk Management**:
  - 5% intraday drawdown elimination threshold, measured from the day's opening equity (FUNDED_INTRADAY_DRAWDOWN_THRESHOLD = 0.05)
  - 8% end-of-day drawdown elimination threshold, measured from the highest-ever end-of-day equity (FUNDED_EOD_DRAWDOWN_THRESHOLD = 0.08)
  - Risk-adjusted performance penalties based on Sharpe, Sortino, Calmar, Omega ratios
- **Fees**:
  - Carry fees: 10.95% annually (crypto), 3% annually (forex); equities instead pay a 3% annual stock-borrow fee (short) or 6.6% annual margin interest on the borrowed amount (long). Positions in Hyperliquid-sourced trade pairs (`TradePair.src == HYPERLIQUID` — most crypto pairs, all commodities and indices, and several equities) pay live Hyperliquid funding rates instead of the flat carry fee, regardless of asset class or which miner holds the position; this is keyed on the trade pair itself, not on whether the position belongs to an entity/HL-mirrored account.
  - Spread fees: 0.03% × order value (crypto), 0.01% (equities), 0.005% (commodities); none for forex or indices. Set per asset class in `HL_FEE_BY_CATEGORY` (Hyperliquid-sourced pairs) and `TRANSACTION_FEE_RATE` (Vanta-native), which currently hold the same rates. Maker and taker are priced identically.
  - Slippage costs: Higher for high leverage and low liquidity assets
  - Entity subaccount collateral (theta; CPT = USD of account size per theta, see `docs/entity_miner.md`): registration fee `account_size / CPT` at `STD_REG_CPT` (2,000 at 5% daily loss limit, 3,333.33 at 3%) or, for Instant Funded, `INSTANT_REG_CPT` (533.33 at 5% EOD, 400 at 8%), both halved at ≤ $10K; pro promotion fee `max(0, P / PRO_REG_CPT − S / STD_REG_CPT)` at the subaccount's daily loss limit (`PRO_REG_CPT` 4,000 at 5%, 6,666.67 at 3%) with pro size P ≥ 2 × standard size S (`ValiConfig.promotion_fee_theta`); margin on earning subaccounts is 5% of account size at `MARGIN_CPT` 46.67 (`PRO_MARGIN_CPT` 93.33 in PRO_FUNDED; times the subaccount's payout multiplier in `PRO_CHALLENGE_FROM_STANDARD`), and realized losses are slashed at the same rate (`ValiConfig.margin_theta`), summed over the subaccount's life (a promotion archives the old account's positions; their losses still count, `_archived_earning_positions`); what an entity owes (fees and realized losses not slashed yet) is slashed every 30 minutes, whole or not at all (`process_pending_slashes`, `slash_miner_collateral(in_full=True)`), its withdrawals must leave it in until then (`compute_entity_required_collateral(include_pending=True)`), and a withdrawal under way is kept out of the balance it can spend (`set_withdrawing_theta`); CPTs that are not whole numbers are exact fractions (10,000 / 3, not 3,333.33), so each pro CPT stays exactly twice the standard one
- **Leverage Limits**:
  - Crypto: 0.01 to 0.5x
  - Forex: 0.1 to 5x
  - Equities: 0.1 to 3x
  - Indices: 0.1 to 5x
  - Portfolio cap: 10x across all positions

### Elimination Mechanisms
- **Plagiarism**: Cross-correlation analysis detecting order similarity
  - 75% similarity threshold, 10-day lookback window
  - Time-lag analysis for follower detection
  - 2-week review period before elimination
- **Max Drawdown**: Automatic elimination at a 5% intraday drawdown (from the day's opening equity) or an 8% end-of-day drawdown (from the highest-ever end-of-day equity)
  - Continuous monitoring via `challenge_period/challengeperiod_manager.py`
  - 30-second refresh interval
- **Challenge Period**: New miners on the existing rules enter the challenge period and promote to MAINCOMP on their asset class's returns threshold alone (10% crypto/equities/commodities/all-market, 8% forex), read on equity (unrealized PnL included) and held on every refresh for 3 minutes (`ChallengePeriodManager.PROMOTION_HOLD_MS`): no rank requirement, no minimum stay and no time limit (`FAILED_CHALLENGE_PERIOD_TIME` and `FAILED_PROBATION_TIME` stay in the enum for history; no miner is placed in PROBATION any more)
  - Minimal weights during challenge period
  - Entity subaccounts run a separate returns-based challenge (10% crypto/equities/commodities/multi-class, 8% forex), on equity with the same 3-minute hold, with no rank requirement and no time limit
  - Every returns promotion reads equity (`DrawdownStats.current_return`) except the pro challenge's to PRO_FUNDED, which reads the lower of equity and balance (`DrawdownStats.lower_return`); both are held for 3 minutes
  - Entering PRO_CHALLENGE_TRANSITION (entity request, auto-promotion or admin) closes every position and cancels every limit order on the standard account; it lasts `ValiConfig.PRO_TRANSITION_DURATION_MS` (1ms), so the next refresh moves it on to PRO_CHALLENGE_FROM_STANDARD (`ChallengePeriodManager._check_transition_expiry`). Promotion to PRO_FUNDED likewise closes every position and cancels every limit order, but keeps the account, balance and ledgers
  - Entity subaccounts (standard and HL-linked) may choose an `intraday_drawdown_threshold` (daily loss limit) of 3% or 5% (sent as 0.03 or 0.05, the values in `SUBACCOUNT_INTRADAY_DRAWDOWN_VALUES`) at creation; it replaces the intraday drawdown threshold in every standard and pro bucket except PRO_FUNDED. Omitted keeps each bucket's default
  - Standard subaccounts (not HL-linked, not Instant Funded) in SUBACCOUNT_CHALLENGE, SUBACCOUNT_FUNDED and PRO_CHALLENGE_TRANSITION measure the intraday drawdown from the day-open balance (`DrawdownStats.daily_open_balance`) instead of the day-open equity; every other account keeps the equity
  - Subaccounts may be created directly into a bucket (`bucket`, `ValiConfig.SUBACCOUNT_CREATION_BUCKETS`). **Instant Funded** skips the standard challenge, with a fixed 3% daily loss limit and a chosen 5%/8% EOD HWM limit (`eod_hwm_threshold`), in two forms: created into `SUBACCOUNT_FUNDED` (standard or HL-linked; not eligible for Pro — the hop to `PRO_CHALLENGE_TRANSITION` is refused), or into `PRO_CHALLENGE_FROM_STANDARD` (eligible for Pro): paid immediately on `account_size` (fixed payout scale 1.0) while trading `pro_account_size` under pro rules; on reaching PRO_FUNDED it is paid on the pro size and reverts to the pro 5%/8% limits
  - **Auto-promotion** (`ChallengePeriodManager._auto_promote`, `ValiConfig.AUTO_PROMOTION_*`): standard SUBACCOUNT_FUNDED subaccounts created through the challenge (not Instant Funded, not HL-linked) move to `PRO_CHALLENGE_TRANSITION` on their own, on the fast track (equity, unrealized PnL included, at least 10% above the account size for 3 minutes, 3x) or the steady track (60 days, equity above 3%, consistency at most 0.5, Calmar 1.5 for 5x or 2.0 for 10x). Only the mothership sizes it; the rest follow its record. Its positions are closed as it enters the transition, and the next refresh moves it to `PRO_CHALLENGE_FROM_STANDARD` on the granted size (an entity hop out sending a `pro_account_size` is refused) with no promotion fee or collateral check. At most once per subaccount
  - HL-linked subaccounts never enter the pro track: not at creation, not by auto-promotion, and a promotion request or admin move onto it is refused (`can_admin_set_bucket`); one already on it carries on
  - A subaccount created from `ValiConfig.subaccount_promotion_rules_start_ms(is_testnet)` on (2026-11-14 00:00 UTC on both networks; None = none) takes the weekly and leverage fast track returns: 3% in the first week from its first order as a funded account, 5% in the second, then 10% (`AUTO_PROMOTION_FAST_TRACK_WEEKLY_RETURNS`, read from the first order of its live positions, which are archived on becoming funded), and 3% in any week once its leverage use has reached `AUTO_PROMOTION_FAST_TRACK_LEVERAGE_USE` (0.5) as a funded account (`MinerAccount.peak_leverage_use`: the highest `leverage_use()` after a fill or a fee, the larger of the whole account's entry value over the portfolio cap and its highest asset class's over that class's cap, on the balance; reset with every new account); one created before keeps 10% (`ChallengePeriodManager._fast_track_return`, which reads the network from the entity server). A standard miner's fast track return is set by its risk score instead (below)
  - **Grow payout multiplier** (`PRO_CHALLENGE_FROM_STANDARD`, paid on the standard size): `PRO_TRANSITION_PAYOUT_MULTIPLIER` 2.0 for a subaccount created before `ValiConfig.subaccount_promotion_rules_start_ms(is_testnet)` (for every subaccount while it is None), Instant Funded 1.0. A standard miner, and a subaccount created from it on, get the multiplier of the auto-promotion's multiple (`AUTO_PROMOTION_PAYOUT_MULTIPLIERS`: 3x 1.3, 5x 1.5, 10x 2.0; a standard miner's fast track `STANDARD_MINER_FAST_TRACK_PAYOUT_MULTIPLIER`, 1.0), or the lowest (1.3) for a pro size granted any other way (the entity's own promotion, an operator); it is written once with the pro size (`payout_scale`, broadcast with it) and the margin follows it, so a later change to the table applies only to later promotions
  - **Risk score** (not `RiskProfiling.risk_profile_score`): Σ(position leverage × risk weight) / daily loss limit, the weight by trade pair id from `vali_objects/utils/risk_parameters/risk_weights.json` (`ValiConfig.RISK_WEIGHTS_FILE`, 2% to 20%, every tradable pair; one not listed has none; `leverage_utils.get_risk_weight`). `MinerAccount.risk_leverage()` is the numerator, `risk_capital_used` (open entry value at each pair's weight, kept on fills and rebuilt from positions) on the balance, and `peak_risk_leverage` its highest value after a fill that opens or adds to a position (not a close or a fee), reset with every new account; `ChallengePeriodManager._risk_score` divides it by the state's daily loss limit (`peak_risk_score` in the auto-promotion progress and the `AutoPromotion` record). It sets a funded standard miner's fast track return (`_fast_track_return`, below); a subaccount's is measured but sets nothing
- **Fixed account size (existing rules)** (`vali_objects/miner_account/account_size_lock.py`): from `ValiConfig.account_size_lock_start_ms(is_testnet)` (2026-11-14 00:00 UTC on both networks; None = no new locks; locks already written stay) a miner on the existing rules that has traded keeps the size in force when the challenge period refresh first sees it after the start (`MinerAccount.size_lock`, written through `lock_account_sizes` on every validator; the mothership broadcasts its locks and closes as `AccountSizeLocks` and peers adopt them, as they do a synced snapshot's lock, but never reopen a closed one). A collateral record made after the lock and below its theta (a withdrawal still in flight when the lock was written, or a slash once a record follows it) shrinks an open lock to the balance. "On the existing rules" is one predicate, the account's bucket in `EXISTING_RULES_BUCKETS` (pushed by the refresh), read by the order gate, the account size and the asset-selection refusal. Deposits never raise it; collateral above the larger of the theta behind the size and 300 theta withdraws freely, the part below 300 the old way (flat positions, drawdown slash), and a withdrawal into the theta behind the size closes the account (`ACCOUNT_CLOSED`, closing slash at the stage's limits on the larger of that theta and 300, read on the EOD high-water mark, or on the starting balance for a miner on the static rules, orders and admin reversals refused) as for a standard account; elimination slashes are unchanged. The 300-theta minimum collateral penalty reads the collateral itself (`get_collateral_account_size`)
- **Standard account track** (`vali_objects/miner_account/standard_miner.py`, `docs/miner.md#standard-account-track`): a hotkey registered after `ValiConfig.standard_miner_cutoff_block(is_testnet)` (block 9500888 mainnet, 8439345 testnet, about 2026-11-14 00:00 UTC; None = every miner stays on the existing rules) has no account until it deposits collateral and opens the account (on `all_markets`, which the opening sets) with the coldkey-signed `POST /account/open` (`vanta account open --drawdown-tier standard|medium|high --account-size 25000|50000|100000`, which first shows the quote from `GET /account/quote/<hotkey>`), processed by the mothership and broadcast as a `StandardMinerAccount` record; it then runs the subaccount pipeline under its own hotkey (SUBACCOUNT_CHALLENGE → SUBACCOUNT_FUNDED at tier 3 → auto-promotion into PRO_CHALLENGE_TRANSITION → PRO_CHALLENGE_FROM_STANDARD → PRO_FUNDED) on the limits of the drawdown tier chosen at opening and fixed, until the pro buckets (`STANDARD_MINER_DRAWDOWN_TIERS`: Standard 3% daily / 5% drawdown, Medium 4% / 7%, High 5% / 8%; Standard for every account opened before the tiers' start; `opening_drawdown_rules(record.drawdown_tier)`): static rules (equity at most the tier's drawdown limit below the starting balance, `static_drawdown_threshold_override`, and the tier's daily loss limit, `intraday_drawdown_threshold_override`; no EOD limit); then, for every tier, a 3% daily loss limit (`grow_intraday_drawdown_threshold_override`) and a 5% EOD high-water mark limit (`eod_hwm_threshold_override`) in PRO_CHALLENGE_FROM_STANDARD, and PRO_FUNDED's 5%/8%; and no Instant Funded, HL link, other choice of drawdown rules or self-service promotion
  - The account size is fixed for good; the locked theta that backed it at opening is the only collateral at risk, the rest withdraws freely. From `ValiConfig.standard_miner_tiers_start_ms(is_testnet)` (2026-12-12 00:00 UTC on mainnet, 2026-12-10 00:00 UTC on testnet; None = off; read only by the mothership when it opens or quotes) a new account opens on leverage tier 3 only (`STANDARD_MINER_LEVERAGE_TIER`), at a size the miner chooses from `STANDARD_MINER_ACCOUNT_SIZES` ($25K / $50K / $100K) and its drawdown tier's percentage of it (`STANDARD_MINER_COLLATERAL_PCT_BY_DRAWDOWN_TIER`: 1.0% / 1.4% / 1.9%; the opening needs and takes `STANDARD_MINER_COLLATERAL_BUFFER`, 3%, less, so that a theta price drop after the quote does not leave the miner short, while the quote, a refusal's amount and `shortfall_theta` stay at the full percentage), and is refused once `STANDARD_MINER_SLOT_CAP` standard accounts are open (record not closed, hotkey not eliminated); an opening from the start up to the end of `ValiConfig.standard_miner_promo_window_ms(is_testnet)` (2026-12-18 00:00 to 2027-01-03 00:00 UTC on mainnet, 2026-12-17 00:00 to 2027-01-03 00:00 UTC on testnet; None for either = no promotion; read only by the mothership) takes `STANDARD_MINER_PROMO_DISCOUNT` (20%) off the percentage (`promo_discount` in the record), once per coldkey (the signing coldkey, `opening_coldkey` in the record; a discount on any record counts, closed or eliminated too), and a coldkey's later accounts pay in full; the quote sends the end as `promo_ends_ms` and, while it runs, the free slots as `promo_openings_left` (what vanta-cli before 3.4.1 shows as the discounted openings left); a request must carry the signed `drawdown_tier`, `account_size` and the `confirmed_collateral_pct` the miner confirmed from the quote, and the mothership counts and prices openings one at a time and refuses one whose percentage is above it. Before the start, and for every account opened before it: any leverage tier at its percentage (`STANDARD_MINER_COLLATERAL_PCT_BY_TIER`: 0.7% / 1.1% / 1.5%), size = collateral USD at opening / that percentage, from $5K up to $100K
  - Burn rules (`ValiConfig.standard_miner_burn_start_ms(is_testnet)`: 2026-12-14 00:00 UTC on mainnet, 2026-12-05 17:00 UTC on testnet; None = off): an account opening from then on needs the signed `burn_collateral: true` and `netuid` (`/account/open` signs them when present; `burn_consent`, `netuid` down the RPC, checked against `config.netuid`), is refused above `max_theta`, and burns its locked theta (the collateral the tiered terms price: drawdown tier percentage × account size, launch discount applied, less the 3% buffer) as one signed contract `slash` transaction (`vali_objects/contract/opening_burn.py`, never `slash_miner_collateral`, so no cap and no balance inference) in `ValidatorContractManager._burn_opening_collateral`. The signed transaction (hash, raw, nonce, amount) is written to `validation/standard_miner_burn_intents.json` (`_burn_intents`, under `_burn_intents_lock`, fsynced and atomically replaced) before it is sent; `opening_burn.outcome` reads the finalized block only (no fallback): LANDED on a status-1 receipt in a finalized block whose hash matches, REVERTED on status 0, REPLACED only on positive proof (binary search of the owner nonce from `signed_block` to finalized, within `STANDARD_MINER_BURN_PROOF_WINDOW_BLOCKS`, and that block holding another owner transaction with the nonce), PENDING otherwise (absence is never proof: pruned or lagging nodes). The burn is signed with a fee cap of `STANDARD_MINER_BURN_BASE_FEE_HEADROOM` (10) times the base fee plus the tip, since it is never re-priced. The opening waits `BURN_WAIT_S` (a request sent again while one holds the hotkey's lock is answered after `OPENING_LOCK_WAIT_S`), inside its own RPC timeout `STANDARD_MINER_OPENING_RPC_TIMEOUT_S`; `settle_pending_burns` (thread started by the contract server only, mothership only, every `BURN_SETTLE_INTERVAL_S`) resends and settles every intent and opens a landed one without a request, never signing; every landed burn, the first request included, goes through `_landed_burn_opening` (eligibility re-checked: refused with the landed intent kept and alerted); REVERTED or REPLACED drops the intent; never a timer drop; alerts (`_alert_burn`) at most hourly. The vault's share is burned once per landed burn (`alpha_burn_sent`). An unreadable intents file, or a missing one once `standard_miner_burn_intents.marker` exists, pauses burn openings (`_burn_intents_unreadable`). Entity registration refuses a hotkey with a pending burn (`has_pending_burn` RPC). An opening whose burn is pending counts as an open account toward `STANDARD_MINER_SLOT_CAP` and, if discounted, as its coldkey's launch discount until its record is written; a request that cannot get the one-at-a-time opening turn within 15s is told to send again (nothing taken). `GET /account/status/<hotkey>` (public, mothership; `StandardAccountStatus`: none, pending, refused, opened, closed, eliminated) answers where an account stands; the latest refusal of each hotkey's opening on its own burns is kept in `validation/standard_miner_burn_refusals.json` until it opens, a final refusal of counted burns is alerted, and `alert_lost_burns` (the settler) alerts once when such a hotkey is eliminated first (its burn can never open). `GET /account/quote/<hotkey>` returns `burns_collateral`; vanta-cli signs `burn_collateral: true` only when it is true, always signs `netuid`, and `--referral` when given. **Miner's own burn** (the other route, for the terminal and PEMs; vanta-cli keeps the deposit route): the theta is burned beforehand on the opening hotkey and netuid, by anyone, as a substrate extrinsic (`add_stake_burn` / `burn_alpha`, possibly in a `utility.batch_all` with `register_limit`; sent as the signed `burn_extrinsics`, extrinsic hashes, plus the unsigned locator `burn_blocks` {extrinsic hash: block hash}, so the opening can be signed with the burn before it is submitted) or from an EVM wallet through the staking precompile (`burnAlpha` / `addStakeBurn` at `0x…0805`; signed `burn_tx_hashes`); 1 to `STANDARD_MINER_MAX_BURN_TXS` (5) in all, with `netuid`, passed down only when sent. An `/account/open` carrying burns uses `ValidatorRestServer.burn_open_nonce_manager`: valid `STANDARD_MINER_BURN_OPEN_TTL_MS` (1h) and across a REST restart (`NonceManager(refuse_signed_before_start=False)`), and its nonce is released (`NonceManager.release`) when the opening is not answered or is refused by what may pass later: the manager answers a burn-bound refusal with `{"retry": bool, "code": str}` in place of the account (`OpeningRejected.retry` and `.code`, an `OpeningRefusalCode` in `vali_objects/enums/opening_refusal_code_enum.py`, `RetryLater`, `BurnRejected(retry=)`: not final or on chain yet, `NotInMetagraph`, `burn_blocks`, slot cap, lock waits, read failures, `BURN_READ_MIN_INTERVAL_S` (5 s per hotkey), a pending deposit opening), which the REST reply carries as `retry` and `code` (table in `docs/validator_rest_server.md#opening-refusal-codes`); a burn-bound opening whose timestamp and nonce passed and that was signed before the newest such one received for the hotkey is refused (`_newest_burn_open`, in memory). The signature may carry `0x`. `verify_coldkey_owns_hotkey` caches an owner for `OWNERSHIP_CACHE_TTL_S` (10 min, coldkey swaps) and "not the owner" for `OWNERSHIP_FAILURE_COOLDOWN_S` (an opening posted while its registration lands). `ValidatorContractManager._read_opening_burns` reads them before the opening turn, outside `_opening_lock`, under `_burn_read_lock` (bounded wait), on connections of their own: first to the `--collateral.chain_endpoint` node while the collateral monitor finds it healthy (`NODE_BURN_READ_DEADLINE_S` 10s; a burn it cannot find or read, which may be older than the state it keeps, and a connection failure fall back), then to `ValiConfig.STANDARD_MINER_BURN_READ_ENDPOINTS` (archive node on mainnet, the public testnet node, which keeps state; a pruning node serves an empty event list or no receipt for old blocks; its 429 back-off pauses only the archive reads; a burn that does not count or is not final yet is answered by the node alone, `BurnRejected.not_final`): `vali_objects/contract/miner_burn.py` counts a burn in a finalized block (extrinsic: `chain_getBlock` of the locator, matched by blake2-256 of the raw extrinsic, the block's hash canonical at its number; EVM: status-1 receipt whose block hash matches) at or after the cutoff block, summing the `AlphaBurned` events of that extrinsic (EVM: the one holding its `Ethereum.Executed`) whose hotkey and netuid are the opening's (the chain burns "up to" the amount asked, so the call proves nothing; registration fees emit no `AlphaBurned`; an extrinsic with a `GammaMinted` event (`mint_gamma_with_stake` repays the burner in credits) is refused; the burner is not checked, and a hotkey opens one account for good, so no burn opens two); a node error is `chain_read_failed`, and an HTTP 429 (`miner_burn.is_rate_limited`) pauses every read on the archive node (`_pause_burn_reads`: `BURN_RATE_LIMIT_BACKOFF_S` 15 s, doubling to `BURN_RATE_LIMIT_BACKOFF_MAX_S` 300 s, reset by a read that succeeds), answered `chain_rate_limited` with `retry_after_s`; a burn read as counting is kept (`miner_burn.VerifiedBurns`, by burn hash, block hash, hotkey, netuid and cutoff, the newest 10,000) and not read again; each extrinsic counts once across both lists (an EVM transaction is also an extrinsic: keyed by (block, index)); the extrinsic's events must include its ExtrinsicSuccess/Failed, else the read is a node error (never "nothing burned"); the expected netuid fails closed to the network's (8 / 116) without `config.netuid`; no call starts after `READ_DEADLINE_S` (20 s, each call `READ_TIMEOUT_S` 8 s, the finalized head read once); a node error is a retry and closes the connection (`_drop_burn_reader`; a read past the deadline keeps it), and `_note_chain_read` alerts Slack when burn or collateral balance reads have failed at least 3 times over 5 minutes (a gap over 30 minutes starts a new count; hourly after). The burned theta is the collateral (`_opening_inputs(collateral_theta=)`, the contract not read; no `burn_consent`, no `max_theta`); the record takes `burned_theta` = `locked_theta` (above it is not cost), `burn_tx_hashes` and `burn_extrinsics` ("<block>:<extrinsic>"; `burned_by_miner`), and is written under the opening turn with nothing signed, sent or journaled. A refusal after the read (slot cap, price, short) says the burn stays the hotkey's: the same request again when `retry` is true, else a new opening naming the same burns. Burns short of the size (`collateral_short`) carry `shortfall_theta` and are retryable when short by at most `BURN_SHORTFALL_RETRY` (5%) of the burns, a price move. A deposit-route burn intent for the hotkey comes first: pending, the request is a `RetryLater` (`deposit_opening_pending`) and its burns are not read; landed, the account opens on it and the reply says the burns named were not used (operator alerted). The quote adds `miner_burn_accepted`, `registered` and each size's `burn_theta`; with `for_burn=true` (`quote_standard_miner_opening(..., for_burn, coldkey)`; vanta-cli never sends it, so its quote is unchanged) under the burn rules it goes on when the deposit balance cannot be read (`allow_unread_balance`; `collateral_theta` null) and quotes a hotkey not in the metagraph yet (`NotInMetagraph`) as a new one, with the launch discount of the `coldkey` sent, after the checks that need no metagraph (`_opening_checks_off_metagraph`: eliminated, closed or open record, entity, existing rules); each size's `can_open` is then for burning its `burn_theta`, whatever the deposit, and a hotkey with a deposit-route burn intent gets `can_open: false`, `pending_opening: true`. `GET /api/health` adds `commit`, `subnet_version` and `started_ms`. Records `burned_theta`; cost = burned_theta × opening price. Leftover collateral withdraws freely and never closes the account; no elimination slashes it. It ends by the coldkey-signed `POST /account/close` (`vanta account close`; signs `close_account: true` and `netuid`; nonce and a burned record checked before ownership; `close_standard_miner_account` needs every position closed and refuses PLAGIARISM, a loss limit reached on the flat balance (`_flat_drawdown`, `closing_slash_proportion` >= 1) and a record closed for another reason; writes `ACCOUNT_CLOSED` with `slash_theta=0`) or any elimination. `close_standard_account(..., reason)` stores `closed_reason`, which the refund is decided on whatever attempt decides. After positions are flattened, `EliminationManager._decide_standard_refund` sets `refund_usd` (mothership, once, `set_standard_refund`, which also sets `refund_from_ms` = the next 12h ledger chunk boundary): cost when the reason is ACCOUNT_CLOSED or INACTIVE (`REFUND_KEEPING_REASONS`) and net PnL since the first non-reverted entry in a funded bucket (`FUNDED_BUCKETS`; no history raises and is retried; a position opened at or after `closed_at_ms`, which a miner's close sets to when it saw the account flat, counts only a loss) exceeds it, else 0; failures are retried by `_decide_pending_refunds` in the eliminated-miner pass (mothership only, `MinerAccountClient.is_mothership`). Weights (`WeightCalculatorManager._standard_refunds_usd`) pay a capped, no-dust target of min(owed, refund / `STANDARD_MINER_REFUND_PAYOUT_DAYS`) a day, owed = refund − emissions USD since `refund_from_ms` − what the lagging ledger has not recorded yet (the daily rate since its newest chunk); held while the ledger is older than `STANDARD_MINER_REFUND_LEDGER_MAX_AGE_MS` or starts after `refund_from_ms`; once received the mothership stamps `refund_done_ms` (`set_standard_refund_done`) and it is never paid again; owed counts in the week's total. Admin reopen of a burned account whose refund was granted is refused (`_closed_by_its_miner`); a reopen clears `END_FIELDS`. Record stage = (closed, refund decided, refund paid, pro size); peers drop a broadcast their held record supersedes
  - Auto-promotion as a subaccount's, except the fast track: its return is 3% (`STANDARD_MINER_FAST_TRACK_RISKY_RETURN`) once its peak risk score as a funded account (above) has reached `STANDARD_MINER_FAST_TRACK_RISK_SCORE` (2.0), else 5% (`STANDARD_MINER_FAST_TRACK_RETURN`), whatever the week or the leverage use, and it pays `STANDARD_MINER_FAST_TRACK_PAYOUT_MULTIPLIER` (1.0) in Grow
  - A withdrawal into the locked theta closes the account: positions closed first, all collateral out, elimination `ACCOUNT_CLOSED`, slash = locked theta × min(1, max(today's loss / daily limit, the other drawdown / its limit)), the other drawdown being the one from the starting balance against the tier's drawdown limit (`static_drawdown_threshold` in the drawdown stats) while the static rules apply (`static_rules_apply` in the drawdown stats) and the one from the EOD high-water mark against the EOD limit in the pro buckets, signed `close_account` consent, mothership only, never reopened. Drawdown eliminations (daily loss, static or EOD) and `SERVICE_VIOLATION` (a Network Terms breach, admin only; it also takes a regular miner's whole collateral up to the max theta) slash the locked theta in full, INACTIVE, ZOMBIE and DEREGISTERED by the closing formula, other reasons by the usual drawdown proportion
  - Paid on realized PnL above the high-water mark: Grow weeks at the multiplier fixed with the pro size (1.0 after the fast track, `STANDARD_MINER_FAST_TRACK_PAYOUT_MULTIPLIER`; 1.5 or 2.0 after the steady track at 5x or 10x, `AUTO_PROMOTION_PAYOUT_MULTIPLIERS`), PRO_FUNDED weeks withheld by the weekly penalty as a subaccount's; the weight is capped at what is owed (no share of the surplus, no dust in any bucket) and scaled pro rata with everyone when emissions fall short (emissions are projected as half the subnet's per-UID emission, `DebtBasedScoring.MINER_EMISSION_SHARE`, the miners' share under Yuma and Null alike; with no projection a standard miner gets 0 weight that weight setting and its target catches it up later); a bucket switch settles the weeks owed first (`record_settled_segment`); an eliminated or closed account drops out of the weights at once, so payouts not yet received are forfeited (unlike an entity subaccount, whose frozen ledger stays in its entity's aggregate); an account opened from the tiers' start is paid its record's `miner_share` (`STANDARD_MINER_MINER_SHARE`, 0.8) of every payout, and its weight is computed on that share, so the rest goes to the other miners as any weight it is not owed does, not to the burn UID (weight to the owner's hotkeys, the burn UID 229 included, counts as miner burn, which scales down the subnet's share of TAO emissions)
- **Inactivity**: Automatic elimination (`INACTIVE`) after 60 days without a submitted order
  - Applies to every regular-miner bucket (MAINCOMP, CHALLENGE) and every subaccount or standard account bucket, standard (SUBACCOUNT_CHALLENGE/SUBACCOUNT_FUNDED/SUBACCOUNT_ALPHA) and pro (PRO_CHALLENGE_TRANSITION/PRO_CHALLENGE_FROM_STANDARD/PRO_CHALLENGE_DIRECT/PRO_FUNDED)
  - Does not apply to the entity hotkey itself (`ENTITY` bucket), which never submits orders directly
  - An open standard account with no live order counts from its last archived order (a move to a new stage archives its positions; an admin reopening restarts the count). One with no order at all (never traded, or an admin reset deleted them) is not eliminated for inactivity, as any miner without orders: it earns no emissions, so it is the first to be deregistered

## Development Patterns

### File Naming Conventions
- Use snake_case for Python files
- RPC servers: `*_server.py` (e.g., `position_manager_server.py`)
- RPC clients: `*_client.py` (e.g., `elimination_client.py`)
- Test files: `test_*.py` prefix
- Configuration files: descriptive names (vali_config.py, miner_config.py)

### Code Organization
- **RPC Architecture**: Services communicate via RPC for modularity and fault isolation
  - `shared_objects/rpc/rpc_server_base.py` - Base RPC server class
  - `shared_objects/rpc/rpc_client_base.py` - Base RPC client class
  - `shared_objects/rpc/server_orchestrator.py` - Manages server lifecycle
  - Connection modes: LOCAL (testing) vs RPC (production)
- **Validators**: Orchestrate multiple RPC services for position tracking, scoring, elimination
- **Miners**: Signal generation and submission via Vanta API
- **Shared Objects**: Common utilities (locks, metagraph, cache, error handling)
- **Data Flow**: Real-time → Vanta API → RPC services → Performance ledgers

### RPC Service Pattern
```python
# Server implementation inherits from RPCServerBase
from shared_objects.rpc.rpc_server_base import RPCServerBase

class MyServer(RPCServerBase):
    def __init__(self, config, connection_mode=RPCConnectionMode.RPC):
        super().__init__(
            service_name="MyServer",
            port=config.RPC_MY_PORT,
            config=config,
            connection_mode=connection_mode
        )

    def my_rpc_method(self, arg1, arg2):
        # RPC-exposed method
        return result

# Client usage
from vali_objects.vali_config import RPCConnectionMode

# Production (RPC mode)
client = MyClient(connection_mode=RPCConnectionMode.RPC)

# Testing (LOCAL mode - bypass RPC)
client = MyClient(connection_mode=RPCConnectionMode.LOCAL)
client.set_direct_server(server_instance)
```

### External Dependencies
- **Bittensor 10.3.0** - Blockchain and subnet integration
- **Pydantic 2.10.3** - Data validation and serialization
- **Financial APIs**:
  - Polygon API Client 1.16.0 (Massive: Currencies Starter + Stocks Business, optional Nasdaq Basic expansion)
  - Tiingo 0.15.6 ($50/month)
  - Databento 0.69.0 (optional, supplementary equities price source)
- **ML Stack**: scikit-learn 1.5.0, scipy 1.13.0, pandas 2.2.2
- **Web Services**:
  - Flask 3.0.3 + Waitress 2.1.2 for REST API
  - WebSockets 15.0.1 for real-time communication
- **Data Visualization**: matplotlib 3.9.0
- **Cloud Services**: Google Cloud Storage 2.17.0, Secret Manager 2.21.1
- **Taoshi SDKs**:
  - collateral_sdk@1.0.13 - Collateral management. Every transaction (deposit, withdraw, slash, burn, force deposit) runs one at a time under `ValidatorContractManager._chain_write` and is journaled to `validation/collateral_operations.jsonl`; one left without an outcome by a restart is reported to Slack at the next startup. A withdrawal needs its slash taken in full first and burns it only once the payout is through; a payout that does not report success is settled from the finalized chain (`vali_objects/contract/payout.py`), and one that cannot be read there is alerted and left to an operator (`PayoutUnconfirmedError`). `--collateral.chain_endpoint ws://<node>:9944` sends collateral traffic only (substrate on that URL, EVM on it over http(s)) through a self-hosted node; `ValidatorContractManager` keeps a public-endpoint SDK instance and a monitor thread switches between them every 60s on a health probe (genesis hash, EVM chain id, not syncing, within 20 blocks of the public endpoint), alerting Slack on each switch

## Production Deployment

### PM2 Process Management
The `run.sh` script provides production deployment with:
- Process name: `vanta` (migrated from legacy `ptn` name)
- Automatic version checking every 30 minutes (at :07 and :37)
- Git pull and automatic updates from GitHub (taoshidev/vanta-network)
- Exponential backoff retry logic (1s → 60s max) for version checks
- Process monitoring with auto-restart on failure
- Minimum uptime: 5 minutes, Max restarts: 20, exponential restart backoff starting at 1s (`exp_backoff_restart_delay`)
- `kill_timeout` 10s for `vanta`, `vanta-state`, `vanta-orders`, `vanta-rest` and `vanta-ws` (PM2's default is 1.6s)

### Version Management
- Current version: 8.18.1 (in `meta/meta.json`)
- Version checking against GitHub API
- Automatic pip install and package updates
- Safe rollback: git pull only if version is newer

### State Management
- **Checkpoints**: Compressed validator checkpoint (`validator_checkpoint.json.gz`) written by `vali_objects/data_export/core_outputs_manager.py`
  - Covers positions, archived positions, limit orders, eliminations, perf/debt/emissions/penalty ledgers, challenge period, miner accounts, asset selections, entities and weekly seals
  - Consumed by auto-sync (`data_sync/validator_sync_base.py`) and by `restore_validator_from_backup.py`
  - Migration scripts in `runnable/` for state transformations
- **Persistence**:
  - Position data per miner in `validation/miners/`
  - Performance ledgers (RPC service)
  - Debt, penalty, and weekly-seal ledgers (RPC service)
  - Elimination tracking (RPC service)
  - Plagiarism flags held in memory by the plagiarism RPC service, refreshed from `ValiConfig.PLAGIARISM_URL`
- **Recovery**: `restore_validator_from_backup.py` overwrites `validation/` from a checkpoint (no local backup is taken first); see `docs/regenerating_validator_state.md`

### RPC Service Management
- Server orchestrator manages 23 RPC services
- Health monitoring and automatic restarts
- Exponential backoff for failed connections
- Port conflict detection and resolution
- Graceful shutdown coordination

## Testing Strategy

### Test Organization
- **`tests/vali_tests/`** - Comprehensive validator test suite (60+ test files)
  - Position management and tracking (`test_positions*.py`)
  - Plagiarism detection (`test_plagiarism*.py`)
  - Elimination logic (`test_elimination*.py`)
  - Challenge period (`test_challengeperiod*.py`)
  - Debt and performance ledgers (`test_debt*.py`, `test_ledger*.py`)
  - Limit orders (`test_limit_order*.py`)
  - Auto-sync and checkpointing (`test_auto_sync*.py`)
  - Risk profiling and metrics (`test_risk*.py`, `test_metrics*.py`)
  - Asset selection and segmentation
- **`tests/validation/`** - Validation scenario tests
- **`tests/shared_objects/`** - Infrastructure tests

### Test Execution
```bash
# Run entire test suite
python tests/run_vali_testing_suite.py

# Run specific test file
python tests/run_vali_testing_suite.py test_positions.py

# Run with pytest directly
python -m pytest tests/vali_tests/test_elimination_manager.py -v
```

### Test Patterns
- Use `RPCConnectionMode.LOCAL` for fast unit tests (bypass RPC)
- Use `RPCConnectionMode.RPC` for integration tests (full RPC behavior)
- Mock utilities in `tests/vali_tests/mock_utils.py`
- Base objects in `tests/vali_tests/base_objects/`
- Fixtures defined in `conftest.py`

## Requirements
- **Python**: 3.10+ (required), supports 3.10, 3.11, 3.12
- **Hardware**:
  - CPU: 2-4 vCPU minimum
  - RAM: 8-16 GB recommended
  - Storage: Sufficient for checkpoints and position data
- **Network**:
  - Registration: 2.5 TAO on mainnet
  - Stable internet connection for API access
  - Open ports: 50000-50027 (RPC services), 48888 (REST API), 8765 (WebSocket)
- **Software**:
  - PM2 for process management
  - jq for JSON parsing (required by run.sh)
  - Git for version management
