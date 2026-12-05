# Vanta Network Validator

This guide details how to set up and run a Vanta Network validator on Bittensor's Subnet 8.

## Overview

Your validator receives trade signals from miners and maintains a portfolio per miner with all their positions on disk in the `validation/miners` directory.

Your validator:
- Tracks portfolio returns using live price information
- Eliminates miners whose portfolio value declines beyond the drawdown limits
- Eliminates miners copying from the network, using plagiarism scores polled hourly from Taoshi's plagiarism service (`ValiConfig.PLAGIARISM_URL`) and held in memory by the plagiarism RPC service
- Records eliminated miners (due to drawdown limits or plagiarism) in `validation/eliminations.json`
- Maintains debt ledgers for each miner, combining emissions, penalties, and performance data
- Sets weights every 5 minutes using a debt-based scoring system that pays miners based on previous week's performance (PnL scaled by penalties), targeting payout completion by midnight on Sunday of each week

**Important Note**: Only registered non-eliminated miners can be given weights. Once eliminated, a miner can no longer send requests to validators until they are deregistered by the network and then re-register.

## Environment Options

| Environment | Netuid | Description |
| ----------- | -----: | ----------- |
| Mainnet     |      8 | Production environment with real TAO rewards |
| Testnet     |    116 | Testing environment recommended before mainnet |

> **IMPORTANT**: We strongly recommend running on testnet first before registering on mainnet.

## System Requirements

- **Hardware**: 4 vCPU + 16 GB memory with 1 TB balanced persistent disk
- **Software**: Python 3.10 (required)
- **Token**: 1000 SN8 Alpha (theta) Token staked
- **Data Provider Subscriptions**:
  - [Tiingo API](https://www.tiingo.com/) with "Commercial" subscription
  - [Massive API](https://massive.com/) (formerly Polygon.io) with:
    - "Currencies Starter" — forex
    - "Stocks Business" — required. Provides the real-time equities fair market value (FMV) feed.
    - "Nasdaq Basic" expansion to Stocks Business — optional, recommended. Real-time Nasdaq quotes and trades. When present it supersedes FMV for equities pricing and is required to fill equity limit orders in the night session, pre-market and after-hours (see [Price Data Sources](#price-data-sources)).
  - [Databento API](https://databento.com/) (optional) — supplementary equities quote source. If `databento_apikey` is omitted from `secrets.json`, equities are priced from Massive alone.

> **IMPORTANT**: After subscribing to Massive, complete the KYC questionnaire to enable realtime US equities prices. Message a Taoshi team member ASAP if you need guidance with this step!

## Price Data Sources

The validator picks the price source for each asset class automatically. All Massive feeds use the same `polygon_apikey`.

| Asset class | Live source | Fallback |
|---|---|---|
| Crypto, commodities, indices, equity perps (Hyperliquid USDC pairs) | Hyperliquid order book websocket (best bid/ask) | Hyperliquid REST |
| Forex | Massive forex quotes and Tiingo websockets | Massive and Tiingo REST |
| Equities, regular session (09:30–16:00 ET) | **With Nasdaq Basic:** Massive Nasdaq Basic quotes, racing Databento quotes (if configured) on timestamp. **Without Nasdaq Basic:** Massive Business FMV, racing Databento quotes (if configured) | Massive REST per-second bars |
| Equities, night session (21:00–04:00 ET, Sunday to Thursday nights before a trading day, from 2026-12-06; `ValiConfig.NASDAQ_NIGHT_SESSION_START_MS`), pre-market (04:00–09:30 ET) and after-hours (16:00–20:00 ET) | Massive Nasdaq Basic round-lot trades fill limit orders. Open positions are re-valued from the newest websocket quote of any age (Nasdaq Basic over FMV, no Databento or REST; `get_tp_to_sorted_price_sources(..., websocket_only=True)`), which also holds through the 20:00–21:00 pause and on closed days | None. Without Nasdaq Basic, no orders fill in these sessions |

### Nasdaq Basic (equities)

When the key has the Nasdaq Basic expansion, Nasdaq quotes **supersede FMV for equities**:
- Market and limit orders fill against the Nasdaq bid/ask: buys at the ask, sells at the bid.
- Open positions are valued at the closing side: longs at the bid, shorts at the ask.
- Limit, stop and take-profit triggers use the quotes.

A quote replaces FMV only when it is within 8 seconds of the price being requested. Quotes with a missing side, crossed/locked prices, or a spread wider than 50 bps are dropped on receipt. Otherwise FMV is used as before.

**No configuration is needed.** The validator opens a second Massive websocket (`nasdaq-basic-business`) next to the Business FMV websocket and subscribes to quotes and trades. If Massive replies "not authorized", the validator closes that connection, keeps pricing equities from FMV, and re-checks every 10 minutes. The FMV websocket stays connected either way. It is the fallback, and the only equities source for validators without the expansion.

Validators with and without Nasdaq Basic can record different fill prices for the same equity order, and only validators with it fill equity limit orders outside regular hours. Fills and eliminations from the network's primary validator are synced daily.

Use **one Massive key per validator process**. Massive limits concurrent connections per feed, and when the limit is exceeded it drops the older connection.

## Installation

### 1. Install Python 3.10

```bash
sudo apt update && sudo apt upgrade -y

sudo apt install -y software-properties-common \
    make build-essential libssl-dev zlib1g-dev \
    libbz2-dev libreadline-dev libsqlite3-dev wget \
    curl llvm libncurses5-dev xz-utils tk-dev \
    libxml2-dev libxmlsec1-dev libffi-dev liblzma-dev

cd /usr/src
sudo wget https://www.python.org/ftp/python/3.10.12/Python-3.10.12.tgz
sudo tar xzf Python-3.10.12.tgz
cd Python-3.10.12

sudo ./configure --enable-optimizations
sudo make -j$(nproc)
sudo make altinstall

python3.10 --version
```

### 2. Clone Repository and Install Dependencies

```bash
git clone https://github.com/taoshidev/vanta-network.git
cd vanta-network
python3.10 -m venv venv
. venv/bin/activate
export PIP_NO_CACHE_DIR=1
pip install -r requirements.txt
python -m pip install -e .
```

> **Note**: Disregard any warnings about updating Bittensor. Use the version specified in `requirements.txt`.

## Wallet Setup

### 1. Create Wallet Keys

```bash
btcli wallet new_coldkey --wallet.name validator
btcli wallet new_hotkey --wallet.name validator --wallet.hotkey default
```

List local wallets:
```bash
btcli wallet list
```

### 2. Get Testnet TAO (For Testnet Only)

Join the [Bittensor Discord](https://discord.com/invite/bittensor) and request testnet TAO in the [help-forum channel](https://discord.com/channels/799672011265015819/1331693251589312553/1331694633822060544).

### 3. Register Your Validator

```bash
btcli subnet register --wallet.name validator --wallet.hotkey default
```

For testnet, add the flags: `--subtensor.network test --netuid 116`

Follow the prompts to complete registration:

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

### 4. Verify Registration

```bash
btcli wallet overview --wallet.name validator
```

For testnet, add: `--subtensor.network test`

The above command will display:

```bash
Subnet: 8 # or 116 on testnet
COLDKEY    HOTKEY   UID  ACTIVE  STAKE(τ)     RANK    TRUST  CONSENSUS  INCENTIVE  DIVIDENDS  EMISSION(ρ)   VTRUST  VPERMIT  UPDATED  AXON  HOTKEY_SS58
validator  default  197    True   0.00000  0.00000  0.00000    0.00000    0.00000    0.00000            0  0.00000                56  none  5GKkQKmDLfsKaumnkD479RBoD5CsbN2yRbMpY88J8YeC5DT4
1          1        1            τ0.00000  0.00000  0.00000    0.00000    0.00000    0.00000           ρ0  0.00000
                                                                                Wallet balance: τ0.000999999
```

## Running Your Validator

### Prerequisites

1. Install PM2 and jq:
```bash
npm install -g pm2
brew install jq  # or apt install jq for Linux
```

2. Create a `secrets.json` file in the repository root (copy `secrets_example.json` as a starting point). `polygon_apikey` is your Massive (formerly Polygon) API key; the Nasdaq Basic expansion, if subscribed, is detected on the same key:
```json
{
  "polygon_apikey": "YOUR_POLYGON_API_KEY",
  "tiingo_apikey": "YOUR_TIINGO_API_KEY",
  "databento_apikey": "YOUR_DATABENTO_API_KEY"
}
```

3. **Optional: Decodo Proxy for Hyperliquid Tracking**

The Hyperliquid WebSocket API limits tracking to 10 unique user addresses per IP. To scale beyond this, you can route connections through Decodo datacenter SOCKS5 proxies. Each purchased IP (accessed via a dedicated port) gets its own WebSocket connection handling up to 10 addresses.

Add the following to your `secrets.json`:
```json
{
  "hl_proxy_url": "socks5://USERNAME:PASSWORD@dc.decodo.com",
  "hl_proxy_ports": "10001-10010"
}
```

- `hl_proxy_url`: Base SOCKS5 proxy URL (without port). Your Decodo username and password.
- `hl_proxy_ports`: Port list. Supports range format (`"10001-10010"`) or comma-separated (`"10001,10002,10005"`). Each port maps to a different static IP.

Each port = 1 IP = up to 10 HL addresses. 10 ports = 100 addresses. Max 20 ports (200 addresses).

Install the SOCKS5 dependencies (both are in `requirements.txt`):
- `python-socks` – WebSocket connections through SOCKS5
- `PySocks` – HTTP/REST requests through SOCKS5 (used by `requests`)

```bash
pip install -r requirements.txt
```

If no proxy keys are present in `secrets.json`, the tracker falls back to a single direct connection (max 10 addresses). Unhealthy proxy IPs are automatically detected after 5 consecutive connection failures and their addresses are redistributed to healthy IPs.

### Launch Options

The `run.sh` script provides automated updating and simplified execution.

#### Optional Flags:
- `--start-generate`: Enables JSON file generation for trade data (can be sold via Request Network)
- `--autosync`: Synchronizes your data with a Taoshi-trusted validator (recommended)

#### For Mainnet:
```bash
pm2 start run.sh --name sn8 -- --wallet.name validator --wallet.hotkey default --netuid 8 [--start-generate] [--autosync]
```

#### For Testnet:
```bash
pm2 start run.sh --name sn8 -- --wallet.name validator --wallet.hotkey default --netuid 116 --subtensor.network test [--start-generate]
```

`sn8` is the auto-update process (`run.sh`). It checks for and applies updates every 30 minutes, and every time it starts it (re)creates the validator's PM2 apps, in this order:

| PM2 app | Started when | Role |
|---|---|---|
| `vanta-state` | `--split-state` is passed | Order-write state servers (positions, limit/market orders, miner accounts, collateral, prices) |
| `vanta` | always | Core validator: wallet/chain, metagraph, scoring, weight setting |
| `vanta-orders` | `--no-axon` is passed | Axon and order reception |
| `vanta-rest`, `vanta-ws` | `--serve` is passed | REST and WebSocket APIs |
| `generate` | `--start-generate` is passed | Trade data JSON generation |

Each app's PM2 settings (graceful-stop timeout, restart policy) are written by `run.sh` when it creates the app. Restarting an app with `pm2 restart` keeps its old settings, so after an update, restart the validator through `sn8` as described in [Stopping and Restarting Your Validator](#stopping-and-restarting-your-validator).

### Manual Synchronization

If you prefer not to use `--autosync` but need to synchronize your validator:
1. Follow the [manual restore mechanism](https://github.com/taoshidev/vanta-network/blob/main/docs/regenerating_validator_state.md)
2. This performs a "nuke and force rebuild" to synchronize with trusted validator data

### Alternative Testing Method

You can also test Vanta on the testnet with a direct run command:

```bash
python neurons/validator.py --netuid 116 --subtensor.network test --wallet.name validator --wallet.hotkey default
```

Note this won't launch the autoupdater. To launch with the autoupdater, use the run.sh command.

### Stopping and Restarting Your Validator

Use this procedure whenever you stop the validator, or restart all of its services together, for example to deploy an update by hand. `vanta` and `vanta-state` must always be restarted together: they talk to each other over RPC and must run the same code version. The apps that depend on them (`vanta-orders`, `vanta-rest`, `vanta-ws`) are restarted with them.

`lsof` must be installed (`sudo apt install lsof`). The validator's servers use it on startup to clear a stale listener from their port.

#### 1. Stop

```bash
pm2 stop sn8
pm2 stop vanta-ws vanta-rest vanta-orders vanta vanta-state generate
```

- Stop `sn8` first. While it runs, an update check can restart apps in the middle of the procedure.
- Leave out any app you don't run (see the table in [Launch Options](#launch-options)). The order is deliberate: clients first, `vanta-state` last.
- Each app should stop within 10 seconds; `vanta` and `vanta-state` usually take about 5.

#### 2. Check that every RPC port is free

```bash
lsof -nP -iTCP:50000-50027 -sTCP:LISTEN
```

This should print nothing. A clean stop leaves no validator process running, so no port stays held. If something is still listening, the stop did not complete: look at that app's log (`pm2 logs <app> --lines 200`) before starting again.

#### 3. Update (only when deploying new code)

```bash
cd vanta-network/
. venv/bin/activate
git pull
pip install -r requirements.txt
```

#### 4. Start

```bash
pm2 start sn8
```

`sn8` deletes and recreates every app with its current settings, in the order shown in [Launch Options](#launch-options). You don't need to start the other apps yourself or wait between them.

#### 5. Confirm the restart is healthy

```bash
pm2 status
pm2 logs vanta-state --lines 100
pm2 logs vanta --lines 100
```

- `vanta-state` logs `State servers up and daemons started`.
- `vanta` logs `vanta-state tier is up`.
- `pm2 status` shows every app `online` with a restart count of 0.
- There are no repeated `Connection refused` errors after startup.

On a cold start (for example right after an update), the servers that load the most data from disk can take several minutes to come up. The logs show this as progress, not as errors:

- `<Server> still starting (PID ..., Ns elapsed)`: a server is still loading its data. This is logged every 30 seconds, for up to 15 minutes.
- `Waiting for vanta-state (Ns elapsed); not yet listening: [...]`: `vanta` is waiting for `vanta-state`. This is logged every 30 seconds, for up to 20 minutes.

### How Shutdown and Startup Work

These behaviors are why the procedure above is enough on its own:

- **Bounded shutdown.** When an app gets PM2's stop signal, it sets a shutdown flag shared with its server subprocesses. The subprocesses stop their background loops and exit on their own, releasing their ports. Any still running after 4 seconds are force-killed. Shutdown usually takes about 5 seconds, inside the 10-second limit `run.sh` gives each validator app before PM2 force-kills it. Server subprocesses ignore PM2's stop signal and respond only to the shared flag, so they always go through this sequence. If `vanta-state` hasn't finished shutting down after 9 seconds, it force-kills its own subprocesses before exiting, so none of them is left running and holding a port.
- **State is not saved at shutdown.** Services write their state to disk as it changes; shutdown runs no final save. A subprocess force-killed at the 4-second mark may be cut off in the middle of a write, so always stop the validator with the procedure above rather than killing processes by hand.
- **No leftover servers on the next start.** Each start uses a new shutdown flag, so server processes left behind by a crashed run can't be revived. Each server also clears any stale listener from its own port before it binds.
- **Startup waits instead of failing.**
  - A server binds its port only after loading its data from disk. Startup waits for each server for as long as it is loading, up to 15 minutes, and fails at once if a server process dies.
  - `vanta` waits for every `vanta-state` server to be listening before it uses them, instead of failing on connection-refused while `vanta-state` loads.
- **Automatic recovery from a slow start.** If an app does crash during startup, PM2 restarts it with increasing delays (1 second, growing to 15 seconds), up to 20 times. Only an app that keeps crashing beyond that is left `errored`.
- **Queued requests survive a connection reset.** A request queued inside the validator while a connection to a restarting server is being reset is retried on the new connection instead of failing with an error.

### Relaunching with Different Configuration
You will need to do this if you want to change any runtime configuration to run.sh such as adding or removing the `--start-generate`/ `--autosync` flags. Prepare your new `pm2 start run.sh ...` command before proceeding to minimize downtime.

Stop and check the ports as in steps 1 and 2 of [Stopping and Restarting Your Validator](#stopping-and-restarting-your-validator). Then delete the apps and relaunch `sn8` with your new options (leave out any app you don't run):
```bash
cd vanta-network/
. venv/bin/activate
pm2 delete sn8 vanta-ws vanta-rest vanta-orders vanta vanta-state generate
pm2 start run.sh --name sn8 -- [YOUR NEW OPTIONS]
pm2 save
```

Verify processes are running:
```bash
pm2 status
pm2 log
```

## Commit-Reveal and Emissions Timeline

Subnet 8 uses a commit-reveal mechanism in mainnet for weight setting:

- **What is Commit-Reveal?** Weights are set in two phases:
  1. **Commit Phase**: Publish a hashed version of your weights
  2. **Reveal Phase**: Reveal actual weights, verified against the committed hash

- **Timeline**:
  - Each epoch = 360 blocks (~12 seconds per block)
  - 20 epochs = ~24 hours wait time
  - Emissions begin only after weights are successfully revealed

- **Why no immediate emissions?**
  - You're protected by the 65,535-block immunity period
  - After ~24 hours from first weight commit, you should see:
    - Trust, rank, incentive values > 0
    - Emissions (τ) > 0

## Common Pitfalls and Prevention

1. **Rate Limiting**: Run a local subtensor to avoid rate limit issues on finney that prevent weights from being set, and 429 errors during collateral deposits, withdrawals and slashes
   - [Subtensor installation guide](https://github.com/RaoFoundation/subtensor). A synced lite node (`--sync=warp`) is enough; add `--blocks-pruning=7200`, since by default even a lite node keeps every block body and its disk use grows without limit. Build or pull the latest release tag (the runtime upgrades itself on-chain, but the node binary does not)
   - Start the validator with `--collateral.chain_endpoint ws://<node>:9944` to send collateral deposits, withdrawals and slashes through the node (the same URL for subtensor calls, `http://<node>:9944` for EVM calls). Only collateral uses it: the metagraph and weight setting stay on `--subtensor.chain_endpoint` (the public endpoint by default)
   - Collateral falls back to the public endpoints whenever the node is unhealthy (unreachable, on another chain, still syncing, or more than 20 blocks behind the public endpoint), at startup and every 60 seconds after, and moves back once it recovers, with a Slack alert on each switch. A node outage never stops the validator

2. **Consensus config overrides**: The `PRO_CHALLENGE_*` environment variables — and the `PTN_ALLOW_CONFIG_OVERRIDES=1` opt-in that unlocks them — are **testnet-only** knobs that change promotion decisions and the weekly penalties the weight calculator reads. A validator started on netuid 8 with any of them set in its environment refuses to start. See [entity_miner.md](entity_miner.md#testnet-overrides).

3. **Testnet Configuration**: Always include `--subtensor.network test` and `--netuid 116` for testnet

4. **JSON Format**: Ensure `secrets.json` is correctly formatted with proper syntax

5. **API Key Sharing**: Do not share API keys across multiple validators/scripts
   - Each key allows only one websocket connection

6. **Port Configuration**: In cloud environments (e.g., Runpod), you may not have your Bittensor default port open (8091)
   - This will cause your validator to be unable to communicate with miners and thus have a low VTRUST
   - Explicitly open a TCP port and pass it with: `--axon.port <YOUR_OPEN_PORT>`

7. **Generated Trade Data**: Reach out to the Taoshi team on how to sell the generated trade data via the Request Network

8. **Port Issues**: When running a validator in certain cloud environments such as Runpod, you may not have your Bittensor default port open (8091). This will cause your validator to be unable to communicate with miners and thus have a low VTRUST as your validator isn't receiving the latest orders. In order to correct this issue, explicitly open a tcp port, and pass this as an arugment with `--axon.port <YOUR_OPEN_PORT>`

## Security Warnings

- **DO NOT** expose your private keys
- **ONLY** use your testnet wallet for testing
- **DO NOT** reuse passwords between mainnet and testnet

## Additional Resources

- [Bittensor Documentation](https://github.com/opentensor/bittensor)
- [Manual Validator Synchronization Guide](https://github.com/taoshidev/vanta-network/blob/main/docs/regenerating_validator_state.md)
