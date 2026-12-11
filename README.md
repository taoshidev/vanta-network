<p align="center">
  <a href="https://www.vantanetwork.io">
    <img width="385" alt="Vanta Network logo" src="https://www.taoshi.io/white-black.png">
  </a>
</p>

<div align='center'>

[![Discord Chat](https://img.shields.io/discord/1454234235677184004.svg)](https://discord.gg/vantatrading)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)

</div>

<p align="center">
  <a href="https://www.vantanetwork.io">Vanta Network</a>
  ·
  <a href="https://www.vantatrading.io">Vanta Trading</a>
  ·
  <a href="#get-started">Installation</a>
  ·  
  <a href="https://www.vantanetwork.io/dashboard">Dashboard</a>
  ·
  <a href="https://x.com/VantaNetworkSN8">Twitter</a>
    ·
  <a href="https://www.bittensor.com">Bittensor</a>
</p>

---

<details>
  <summary>Table of contents</summary>
  <ol>
    <li><a href="#vanta-network">Vanta Network</a></li>
    <li><a href="#features">Features</a></li>
    <li><a href="#how-does-it-work">How does it work?</a></li>
    <li><a href="#eliminations">Eliminations</a></li>
    <li><a href="#network-terms">Network Terms</a></li>
    <li>
      <a href="#get-started">Get Started</a>
    </li>
    <li><a href="#building-a-strategy">Building a Strategy</a></li>
    <li><a href="#contributing">Contributing</a></li>
    <li><a href="#license">License</a></li>

  </ol>
</details>

---

<details id='bittensor'>
  <summary>What is Bittensor?</summary>

Bittensor is a mining network, similar to Bitcoin, that includes built-in incentives designed to encourage computers to provide access to machine learning models in an efficient and censorship-resistant manner. Bittensor is comprised of Subnets, Miners, and Validators.

> Explain Like I'm Five

Bittensor is an API that connects machine learning models and incentivizes correctness through the power of the blockchain.

### Subnets

Subnets are decentralized networks of machines that collaborate to train and serve machine learning models.

### Miners

Miners run machine learning models. They send signals to the Validators.

### Validators

Validators recieve trade signals from Miners. Validators ensure trades are valid, store them, and track portfolio returns. 

</details>

<br />
<br />

# Vanta Network

**Decentralized prop trading on Bittensor Subnet 8.** Vanta Network, built by Taoshi, runs simulated
funded trading accounts. Validators evaluate every account by the open-source rules in this
repository, and rewards are paid on chain to the traders who perform. No approvals, no
middleman: a wallet is all it takes to start.

- **Traders (miners)** send LONG, SHORT and FLAT orders across 1,000+ markets (crypto, forex,
  equities, commodities and indices, including Hyperliquid perps) through the Vanta API, CLI
  or terminal.
- **Validators** price every order against live market data and track each account's positions,
  fees, drawdown and performance. An account that breaks a risk limit is eliminated.
- **Evaluation and funding:** a one-step challenge (10% profit target on equity, no time limit)
  leads to a funded account of up to \$100,000, with promotion to a pro account of up to \$1,000,000.
- **Prop firms and platforms (entities)** run many accounts under their own brand through the
  entity API ([Entity Miner docs](docs/entity_miner.md)).
- **Rewards** follow each account's realized performance, set weekly from the previous week's PnL
  and scaled by penalties.

> Trading and capital on Vanta Network are simulated. Rewards are not guaranteed. Nothing here is
> financial advice.

# Features

🛠️&nbsp;Open Source Strategy Building Techniques (In Our Taoshi Community)<br>
🫰&nbsp;Signals From a <a href="https://github.com/taoshidev/vanta-network/blob/main/vali_objects/trade_pair.py#L46"> Variety of Asset Classes</a> - Forex, Crypto, Equities, and Commodities<br>
📈&nbsp;<a href="https://tokenomics.taoshi.io">Millions of $ Funding</a> to Top Traders<br>
💪&nbsp;Innovative Trader Performance Metrics that Identify the Best Traders<br>
🔎&nbsp;<a href="https://www.vantanetwork.io/dashboard">Trading + Metrics Visualization Dashboard</a><br>
🔎&nbsp;Maximum <a href="https://www.vantanetwork.io/transparency">Transparency</a> for all updates

## How does it work?

Every account trades simulated capital under the same open-source rules. Validators price each order, charge realistic fees
and slippage, and eliminate any account that breaks its drawdown limits. The accounts that earn the most within those limits
earn the most rewards.

### Rules

1. Miners can submit LONG, SHORT, or FLAT signal for Forex, Crypto, Equities, or Commodities trade pairs into the network during market hours. Crypto, commodities and other Hyperliquid perps trade 24/7, forex trades Sunday 17:00 to Friday 17:00 ET, and equities trade 09:30–16:00 ET with limit-only night (21:00–04:00 ET, Sunday to Thursday nights), pre-market (04:00–09:30 ET) and after-hours (16:00–20:00 ET) sessions. <a href="https://github.com/taoshidev/vanta-network/blob/main/docs/miner.md#market-hours-and-order-types">Market hours and order types</a> · <a href="https://github.com/taoshidev/vanta-network/blob/main/vali_objects/trade_pair.py#L125">Currently supported trade pairs</a>
2. Miners are eliminated if they are detected as plagiarising other miners, if they exceed a 5% intraday drawdown from the day's opening equity, an 8% end-of-day drawdown from their highest-ever end-of-day equity (high-water mark), or if they go 60 days without submitting a single order (more info in the "Eliminations" section).
3. There is a fee for leaving positions open "carry fee". The fee is equal to 10.95%/3% per year for a 1x leverage position (crypto/forex respectively); equities instead pay a 3%/yr stock-borrow fee (short) or 6.6%/yr margin interest on the borrowed amount (long). Positions in Hyperliquid-sourced trade pairs (most crypto pairs, commodities, indices, and some equities) pay live Hyperliquid funding rates instead of the flat rates above <a href="https://docs.taoshi.io/tips/p4/">More info</a>
4. There is a spread (transaction) fee applied to crypto, equities, and commodities orders, calculated as a percentage of order value - 0.03% for crypto, 0.01% for equities, and 0.005% for commodities (forex and indices have no spread fee). This simulates a transaction cost that a normal exchange would add. Maker and taker fills are priced identically.
5. There is a slippage assessed per order. The slippage cost is is greater for orders with higher leverages, and in assets with lower liquidity.
6. Miners are rewarded using a debt-based scoring system that tracks their emissions, performance, and penalties. Weights are set based on the previous week's performance (PnL scaled by penalties), with payout periods starting and ending at midnight UTC on Sunday <a href="https://github.com/taoshidev/vanta-network/blob/main/docs/miner.md">More info</a>
7. Miners whose hotkey registered after 2026-11-14 00:00 UTC trade on the standard account track: an account sized once from their collateral, the same challenge and funded stages as an entity subaccount, and a weight that pays what they are owed and no share of the surplus <a href="https://github.com/taoshidev/vanta-network/blob/main/docs/miner.md#standard-account-track">More info</a>. From the burn start date (2026-12-14 00:00 UTC on mainnet), an account opening burns the collateral it is sized on, and the rest of the deposit stays withdrawable. That cost is refunded in dollars, paid as emission over about 7 days, when the miner closes the account (or it goes 60 days without an order) with net PnL since it was funded above the cost; any elimination forfeits it <a href="https://github.com/taoshidev/vanta-network/blob/main/docs/miner.md#accounts-opened-under-the-burn-rules">More info</a>
8. Traders can also trade through a permissionless entity miner: a venue anyone can run, which onboards traders with their own hotkeys and relays the orders they sign, for a profit share: the PEM a trader names as its referral when opening the account is paid its take (20% to 100%) less 1% of the trader's weekly payout, 1% goes to the PEMs that relayed the week's profitable orders, and the trader keeps at most 80% (an account opened before 2026-12-12 00:00 UTC, all of it), or 1 − take if lower <a href="https://github.com/taoshidev/vanta-network/blob/main/docs/entity_miner.md#permissionless-entity-miners">More info</a>

With this system only the world's best traders & deep learning / quant based trading systems can compete.


# Eliminations

In the Vanta Network, eliminations occur for miners that commit plagiarism, breach drawdown limits, or are inactive.


### Plagiarism Eliminations

Miners who repeatedly copy another miner's trades will be eliminated. Our system analyzes the uniqueness of each submitted order. If an order is found to be a copy (plagiarized), it triggers the miner's elimination.

### Max Drawdown Elimination

Miners who exceed a 5% intraday drawdown (measured from the day's opening equity) or an 8% end-of-day drawdown (measured from their highest-ever end-of-day equity) will be eliminated. Our system continuously tracks each miner's equity to enforce these limits and maintain risk control.

Entity subaccounts (see <a href="https://github.com/taoshidev/vanta-network/blob/main/docs/entity_miner.md">Entity Miner docs</a>) follow a related but distinct drawdown rule set, assigned per-subaccount at creation: either the same trailing intraday/EOD rules as regular miners, or a static rule set that eliminates if equity (including unrealized PnL) drops more than 5% below the subaccount's starting balance, or if equity drops more than 5% below the day's opening equity (the same intraday drawdown check as trailing accounts, with a flat 5% threshold). Standard subaccounts in the challenge and funded stages (not HL-linked, not Instant Funded) measure that intraday drop from the day's opening balance instead of the opening equity.

### Inactivity Elimination

Miners in the challenge period or the main competition, and standard accounts in any stage, who go 60 days without submitting a single order will be eliminated. This also applies to entity-miner subaccounts, though not to the entity hotkey itself, which never submits orders directly. For an account opened under the burn rules, inactivity counts as closing the account: its refund is decided as for a close, not forfeited.

### Post-Elimination

After elimination, miners are not immediately deregistered from the network. They will undergo a waiting period, determined by registration timelines and the network's immunity policy, before official deregistration. Upon official deregistration, the miner forfeits registration fees paid. An account opened under the burn rules forfeits its refund on any elimination, deregistration included.

# Network Rules

Effective 12/08/2026.

These rules apply to every hotkey and account on Vanta Network. The PEM Terms and Trader Terms incorporate them.

**Exploitation and manipulation.** Any attempt to gain an advantage from a flaw, error, delay or unintended behavior in the network, or to manipulate its prices, evaluations, scoring or rewards, gets the account eliminated and its hotkey blacklisted, whether or not the attempt is profitable. This includes, without limitation:
- trading on price feed errors, stale or delayed prices, or latency between live market data and validator prices, including trading on price differences caused by delays in network prices;
- exploiting order timing, cooldowns, execution, fill, slippage, fee or rounding mechanics;
- exploiting bugs, glitches, outages or data errors in validators, price feeds or other network infrastructure;
- trading patterns designed to exploit the scoring, ranking or evaluation formulas rather than to trade the market;
- wash trading, self-trading or other non-bona-fide orders;
- coordinating accounts or keys to game an evaluation, scoring or rewards.

Violations are identified under published detection criteria, including order markout (the price move in the seconds after a fill), and supporting order and price records. Accounts whose order markout exceeds the published threshold may have a delay of up to [3] seconds applied to their order execution while under review, and are eliminated if the review confirms exploitation.

**Security abuse.** Any hotkey or coldkey that attempts to gain unauthorized access to, disrupt, or extract data or credentials from a validator or other Vanta infrastructure is eliminated and blacklisted.

**Sanctions.** Wallets connected to sanctioned persons or sanctioned regions are not scored.

**PEMs.** A PEM is blacklisted for any of the above, for taking traders' keys or funds, or for continuing misleading claims after notice. Its traders then keep their full rewards.

**Enforcement.** An account eliminated under these rules forfeits rewards not yet paid. An account eliminated for ordinary limits, such as drawdown or failing its evaluation, still receives rewards already settled. Where an account has posted collateral, elimination under these rules forfeits all of it; elimination for ordinary limits slashes it in proportion to drawdown, as before. Forfeited and slashed collateral is burned. Eliminated accounts earn no closing bonus, and blacklisted keys are not scored if they register again.

### Hotkey Blacklisting

**IMPORTANT**: Once a hotkey is eliminated or deregistered from the network, it is **permanently blacklisted** and cannot be re-registered. The network internally tracks all departed hotkeys (both eliminated and voluntarily deregistered) in a frozen/blacklisted state.

If you attempt to re-register a previously used hotkey after elimination or deregistration:
- Your orders will be rejected by validators
- You will not be able to participate in the network
- You will need to create and register a **completely new hotkey** to participate again

**Each registration requires a fresh, unused hotkey.** This policy ensures network integrity and prevents circumventing elimination penalties.



# Get Started

### Mainnet Trade Dashboard
Take a look at the top traders on Vanta <a href="https://www.vantanetwork.io/dashboard">Dashboard</a>

### Auto Trade with Vanta data 
https://x.com/TradeWithGlitch

### Theta Token
https://www.taoshi.io/theta

### Validator Installation

Please see our [Validator Installation](https://github.com/taoshidev/vanta-network/blob/main/docs/validator.md) guide.

### Miner Installation

Please see our [Miner Installation](https://github.com/taoshidev/vanta-network/blob/main/docs/miner.md) guide.

### Vanta CLI

The `vanta` command (asset class selection, trading account opening and closing, collateral and entity management) is installed with Vanta. Please see the [Vanta CLI](https://github.com/taoshidev/vanta-network/blob/main/docs/vanta_cli.md) guide, including how to upgrade from the old standalone vanta-cli package.

# Building a strategy

We recommend joining our community hub via Discord to get assistance in building a trading strategy. Analysis and information
on how to build a deep learning ML based strategy will continue to be discussed in an open manner by team Taoshi to help
guide miners to compete.

# Contributing

To contribute to Taoshi, open a pull request or file an issue on this repository. For support, join us in the [Vanta Trading Discord](https://discord.gg/vantatrading).

# License

Bittensor's source code in this repository is licensed under the MIT License.
Taoshi Inc's source code in this repository is licensed under the MIT License.
