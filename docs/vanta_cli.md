>  The standalone [vanta-cli](https://github.com/taoshidev/vanta-cli) repository is now deprecated, please follow the upgrade steps [here](#upgrading-from-the-standalone-vanta-cli)

# Vanta CLI

## Overview

**Vanta CLI** is a command-line tool for Vanta Network operations. It provides asset class selection, collateral management and entity management. Help information can be invoked for every command and option with `--help` option.

Vanta CLI is independent of bittensor-cli. Wallet, staking and registration operations are done with `btcli`, which is installed separately (see [Bittensor](https://github.com/opentensor/bittensor#install)).

The CLI source lives in this repository under [`vanta_cli/`](../vanta_cli).

### Process Flow
From a high level, here is what happens to register with collateral on Vanta Network.

1. Register your hotkey with Vanta Network: `btcli subnets register`
2. Stake TAO into theta using your own hotkey: `btcli stake add`
3. Collateral deposit, which signs an extrinsic and sends the command off to the super validator. The super validator will then transfer the amount specified into the smart contract: `vanta collateral deposit`
4. (Optional) View collateral amount tracked in the contract: `vanta collateral list`

## Installation

The `vanta` command is now installed with Vanta. Follow the install steps in the [miner](miner.md), [entity miner](entity_miner.md) or [validator](validator.md) guide.

Check the install:

```bash
vanta --version
```

This prints the Vanta CLI version and the Vanta Network version.

## Upgrading from the standalone vanta-cli

Earlier releases installed the CLI as a separate `vanta-cli` package, which may cause conflicts with the current version of Vanta CLI. Uninstall the existing vanta-cli package with:

```bash
pip uninstall -y vanta-cli
pip install -r requirements.txt
python3 -m pip install -e .
```

Check the install:

```bash
vanta --version
```

## Commands

All commands are prefixed with `vanta`. For example: `vanta collateral list`. Run `vanta --commands` to list every command.

### Collateral Operations

#### Deposit Collateral
```bash
vanta collateral deposit [OPTIONS]
```
Deposit collateral to the Vanta Network.

**Options:**
- `--wallet-name, --name` - Name of the wallet to use for collateral (required)
- `--wallet-path` - Path to the wallet directory (default: `~/.bittensor/wallets`)
- `--hotkey, --wallet_hotkey` - Hotkey name
- `--network` - Network to connect to (default: `finney`)
- `--amount` - Amount of Theta to deposit (prompted if omitted)

#### List Collateral Balance
```bash
vanta collateral list [OPTIONS]
```
Check collateral balance for a miner address.

**Options:**
- `--wallet-name, --name` - Name of the wallet to use for collateral (required)
- `--wallet-path` - Path to the wallet directory (default: `~/.bittensor/wallets`)
- `--hotkey, --wallet_hotkey` - Hotkey name
- `--network` - Network to connect to (default: `finney`)

#### Withdraw Collateral
```bash
vanta collateral withdraw [OPTIONS]
```
Withdraw collateral from the Vanta Network. The command shows what the withdrawal would slash and asks for confirmation. For a miner on the [standard account track](miner.md#standard-account-track), or a miner whose account size is fixed ([miner rule 3](miner.md#basic-rules)), collateral above the locked theta leaves without a slash (for a fixed size, only down to 300 Theta), while a withdrawal into the locked theta closes the account for good, forfeiting payouts not yet received: the command shows the slash, asks you to confirm the close and signs that consent with the request.

**Options:**
- `--wallet-name, --name` - Name of the wallet (for display purposes)
- `--wallet-path` - Path to wallet directory (default: `~/.bittensor/wallets`)
- `--hotkey, --wallet_hotkey` - Hotkey name
- `--network` - Network to connect to (default: `finney`)
- `--amount` - Amount of Theta to withdraw (prompted if omitted)

### Asset Class Selection

#### Select Asset Class
```bash
vanta asset select [OPTIONS]
```
Select the asset class your miner trades. Once selected, it cannot be changed. A miner on the [standard account track](miner.md#standard-account-track) selects none (its account trades all markets) and is refused. See the [miner guide](miner.md) for details.

**Options:**
- `--wallet-name, --name` - Name of the wallet (required)
- `--wallet-path` - Path to the wallet directory (default: `~/.bittensor/wallets`)
- `--hotkey, --wallet_hotkey` - Hotkey name
- `--network` - Network to connect to (default: `finney`)
- `--prompt/--no-prompt` - Whether to prompt for confirmation

### Trading Account

#### Open Account
```bash
vanta account open [OPTIONS]
```
Open the trading account of a miner on the [standard account track](miner.md#standard-account-track), sized once from its deposited collateral at the chosen leverage tier, on all markets. Deposit collateral first; no asset class is selected. The size cannot be changed afterwards and the opening tier is fixed (passing the challenge moves the account to tier 3); a higher tier allows more leverage but opens a smaller account from the same collateral.

**Options:**
- `--wallet-name, --name` - Name of the wallet (required)
- `--wallet-path` - Path to the wallet directory (default: `~/.bittensor/wallets`)
- `--hotkey, --wallet_hotkey` - Hotkey name
- `--network` - Network to connect to (default: `finney`)
- `--tier` - Leverage tier: 1 Base, 2 Boost I, 3 Boost II (prompted when omitted)
- `--referral` - Hotkey of the permissionless entity miner that referred you (optional). It is signed with the request and recorded on the account for good: the referral earns its share of the account's payouts while the account is open, whichever terminal your orders go through
- `--prompt/--no-prompt` - Whether to prompt for confirmation

Under the [burn rules](miner.md#accounts-opened-under-the-burn-rules) the collateral the account is sized on is burned at opening and the command shows the theta burned and its dollar cost; the rest of the deposit stays withdrawable. Confirming signs your consent to the burn (`burn_collateral`) and the subnet it is for (`netuid`, from `--network`), which an opening under the burn rules requires.

#### Close Account
```bash
vanta account close [OPTIONS]
```
Close for good an account opened under the [burn rules](miner.md#accounts-opened-under-the-burn-rules), once every position is closed: nothing is slashed, payouts not yet received are forfeited, and the reply says whether the opening cost is refunded (in dollars, paid as emission over about 7 days, when the net PnL since the account was funded is above it). An account at or past a loss limit, or under plagiarism review, cannot be closed. The request is signed by your coldkey for the network's subnet. An account that locks its collateral closes by withdrawing into the locked theta (`vanta collateral withdraw`) instead.

**Options:**
- `--wallet-name, --name` - Name of the wallet (required)
- `--wallet-path` - Path to the wallet directory (default: `~/.bittensor/wallets`)
- `--hotkey, --wallet_hotkey` - Hotkey name
- `--network` - Network to connect to (default: `finney`)
- `--prompt/--no-prompt` - Whether to prompt for confirmation

### Miner Data

These commands read your own data from the validator, signed with your wallet's **hotkey** (no API key and no coldkey password needed; see [Reading One Hotkey's Data](validator_rest_server.md#reading-one-hotkeys-data)). They print JSON, so the output can be piped or redirected.

#### Dashboard
```bash
vanta miner dashboard [OPTIONS]
```
Your miner's dashboard (`GET /miner/<hotkey>`): challenge period, drawdown, account size, positions, limit orders, ledger and statistics.

#### Positions
```bash
vanta miner positions [OPTIONS]
```
Your miner's live positions, open and closed (`GET /miner-positions/<hotkey>`).

**Options (both commands):**
- `--wallet-name, --name` - Name of the wallet (required)
- `--wallet-path` - Path to the wallet directory (default: `~/.bittensor/wallets`)
- `--hotkey, --wallet_hotkey` - Hotkey name
- `--network` - Network to connect to (default: `finney`)
- `--subaccount` - For an entity: read subaccount `N` (`{entity_hotkey}_{N}`) instead of the entity hotkey

### Entity Management

These commands are for entity miners. See the [entity miner guide](entity_miner.md) for the full workflow.

#### Register Entity
```bash
vanta entity register [OPTIONS]
```
Register your hotkey as an entity on the Vanta Network, or add a role to a registered entity. Each role costs 1,000 Theta.

**Additional options:**
- `--role` - `entity_miner` (default: creates subaccounts) or `permissionless_entity_miner` (relays orders its traders sign, see [Permissionless Entity Miners](entity_miner.md#permissionless-entity-miners))
- `--take` - Profit share of a permissionless entity miner, e.g. `0.2` for 20% (at least 0.2, below 1). Required for `permissionless_entity_miner` (prompted when omitted)

```bash
# Register as a permissionless entity miner, or add the role to an entity miner
vanta entity register --wallet-name <wallet> --hotkey <entity> --role permissionless_entity_miner --take 0.2
```

#### Create Subaccount
```bash
vanta entity create-subaccount [OPTIONS]
```
Create a new subaccount for your entity.

**Additional options:**
- `--account-size` - Account size in USD (prompted if omitted)
- `--asset-class` - Asset class of the subaccount (prompted if omitted)

#### Get API Key
```bash
vanta entity apikey [OPTIONS]
```
Request or retrieve the API key your entity miner uses to connect to validators.

#### Close Permissionless Entity Miner
```bash
vanta entity close [OPTIONS]
```
Close your permissionless entity miner for good: validators refuse the orders it relays, traders can no longer name it as their referral, and its referral and terminal shares stay with its traders. Signed by your coldkey for `--network`. An entity miner role the hotkey also holds, and its subaccounts, are not affected.

All entity commands accept `--wallet-name`, `--wallet-path`, `--hotkey` and `--network` as above. `register`, `create-subaccount` and `close` also accept `--prompt/--no-prompt`.

## License
The MIT License (MIT)
