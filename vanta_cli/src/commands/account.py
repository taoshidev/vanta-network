"""`vanta account`: Trading account opening and closing for a miner on the standard account rules."""
from datetime import datetime, timezone
import getpass
import json
import secrets
from typing import Annotated, Optional

import typer
from rich.panel import Panel
from rich.markup import escape
from rich.prompt import IntPrompt, Prompt
from rich.table import Table
from rich.text import Text

from vanta_cli.src.config import VANTA_API_BASE_URL_MAINNET, VANTA_API_BASE_URL_TESTNET
from vanta_cli.src.options import EPILOG, Network, PromptFlag, WalletHotkey, WalletName, WalletPath, wallet_ask
from vanta_cli.src.utils.api import make_api_request
from vanta_cli.src.utils.console import console

app = typer.Typer(no_args_is_help=True, help="Vanta Network - Trading account commands", epilog=EPILOG,
                  pretty_exceptions_show_locals=False)

# Higher tiers allow more leverage during the challenge
LEVERAGE_TIERS = {1: "Base", 2: "Boost I", 3: "Boost II"}
BOOST_II = 3  # the only leverage tier a new account opens on once the drawdown tiers start
# The daily loss and drawdown limits until the pro challenge; the opening quote shows each tier's limits and price
DRAWDOWN_TIERS = ("standard", "medium", "high")

LeverageTier = Annotated[Optional[int], typer.Option(
    "--tier",
    help="Leverage tier: 1 Base, 2 Boost I, 3 Boost II",
)]
DrawdownTier = Annotated[Optional[str], typer.Option(
    "--drawdown-tier",
    help="Drawdown tier: standard, medium or high",
)]
AccountSize = Annotated[Optional[int], typer.Option(
    "--account-size",
    help="Account size in dollars once the drawdown tiers start: 25000, 50000 or 100000",
)]

Referral = Annotated[Optional[str], typer.Option(
    "--referral",
    help="Hotkey of the permissionless entity miner that referred you; it earns its referral share of your account's "
         "payouts for as long as the account is open, and cannot be changed later",
)]


def network_netuid(network: str) -> int:
    """The subnet a request is signed for, so it is never accepted on the other network."""
    return 116 if network == "test" else 8


def opening_request(coldkey, hotkey_ss58: str, leverage_tier: int, netuid: int, referral_hotkey: Optional[str] = None) -> dict:
    """The signed request the validator verifies; its nonce and timestamp make it single use. burn_collateral is the
    miner's consent to an opening that burns its collateral, and netuid the subnet it is given for, both of which an
    opening under the burn rules requires. referral_hotkey, when given, is signed too: the permissionless entity miner
    recorded on the account as its referral."""
    opening_data = {
        "burn_collateral": True,
        "leverage_tier": leverage_tier,
        "miner_coldkey": coldkey.ss58_address,
        "miner_hotkey": hotkey_ss58,
        "netuid": netuid,
        "nonce": secrets.token_urlsafe(),
        "timestamp": int(datetime.now(timezone.utc).timestamp() * 1000),
    }
    if referral_hotkey:
        opening_data["referral_hotkey"] = referral_hotkey
    message = json.dumps(opening_data, sort_keys=True)
    signature = coldkey.sign(message.encode('utf-8')).hex()
    return {**opening_data, "signature": signature}


def close_request(coldkey, hotkey_ss58: str, netuid: int) -> dict:
    """The signed close request; close_account and the subnet are signed too, so no other request's signature, and no
    request signed for the other network, closes an account."""
    close_data = {
        "close_account": True,
        "miner_coldkey": coldkey.ss58_address,
        "miner_hotkey": hotkey_ss58,
        "netuid": netuid,
        "nonce": secrets.token_urlsafe(),
        "timestamp": int(datetime.now(timezone.utc).timestamp() * 1000),
    }
    message = json.dumps(close_data, sort_keys=True)
    signature = coldkey.sign(message.encode('utf-8')).hex()
    payload = {key: value for key, value in close_data.items() if key != "close_account"}
    return {**payload, "signature": signature}


@app.command("open", rich_help_panel="Trading account")
def open_account(
    wallet_name: WalletName = None,
    wallet_path: WalletPath = None,
    wallet_hotkey: WalletHotkey = None,
    network: Network = "finney",
    leverage_tier: LeverageTier = None,
    referral: Referral = None,
    prompt: PromptFlag = True,
):
    """
    Open your miner's trading account on the standard account rules: see the opening quote, choose a drawdown tier and
    an account size, confirm
    """
    if leverage_tier is not None and leverage_tier not in LEVERAGE_TIERS:
        console.print(f"[red]--tier must be one of {list(LEVERAGE_TIERS)}[/red]")
        raise typer.Exit(1)
    if drawdown_tier is not None and drawdown_tier not in DRAWDOWN_TIERS:
        console.print(f"[red]--drawdown-tier must be one of {list(DRAWDOWN_TIERS)}[/red]")
        raise typer.Exit(1)
    if account_size is not None and account_size <= 0:
        console.print("[red]--account-size must be a number of dollars, for example 50000[/red]")
        raise typer.Exit(1)

    wallet = wallet_ask(wallet_name, wallet_path, wallet_hotkey)
    base_url = VANTA_API_BASE_URL_TESTNET if network == "test" else VANTA_API_BASE_URL_MAINNET

    try:
        hotkey_ss58 = wallet.hotkey.ss58_address
    except Exception as e:
        console.print(f"[red]Failed to read the hotkey: {e}[/red]")
        raise typer.Exit(1)

    # Once the drawdown tiers start a new account opens on Boost II, so the first quote asks for it; before then the
    # leverage tier sets the price, so the quote is asked again for the tier chosen
    quote = _get_quote(hotkey_ss58, leverage_tier or BOOST_II, base_url)
    if quote is None:
        raise typer.Exit(1)
    # An opened account whose opening did not finish: sending the opening again finishes it
    finishing = bool(quote.get("already_opened"))
    if finishing:
        console.print(f"[yellow]This hotkey's account is open (drawdown tier {quote.get('drawdown_tier')}), but its "
                      f"opening did not finish. Sending it again finishes it; the account keeps the terms it opened "
                      f"with, and the options given are not used.[/yellow]")
    else:
        if quote.get("rules_active"):
            if leverage_tier not in (None, BOOST_II):
                console.print(f"[red]New accounts open on leverage tier {BOOST_II} (Boost II) only: run the command "
                              f"again without --tier[/red]")
                raise typer.Exit(1)
            leverage_tier = BOOST_II
        else:
            if account_size is not None:
                console.print("[red]The account size cannot be chosen yet: until the drawdown tiers start it follows "
                              "your collateral. Run the command again without --account-size[/red]")
                raise typer.Exit(1)
            if leverage_tier is None:
                console.print("\nLeverage tiers (a higher tier allows more leverage during the challenge):")
                for tier, name in LEVERAGE_TIERS.items():
                    console.print(f"{tier}. {name}")

                leverage_tier = IntPrompt.ask(
                    "\nEnter the [bold]number[/bold] of the leverage tier",
                    choices=[str(tier) for tier in LEVERAGE_TIERS],
                    show_choices=False,
                )
                if leverage_tier != BOOST_II:
                    quote = _get_quote(hotkey_ss58, leverage_tier, base_url)
                    if quote is None:
                        raise typer.Exit(1)
        if quote.get("over_cap"):  # every tier is refused for it
            console.print(f"[red]All {quote.get('slot_cap') or 0:,} standard account slots are taken; try again once "
                          f"an account closes.[/red]")
            raise typer.Exit(1)
        console.print(_quote_table(quote))
        if not quote.get("rules_active"):
            console.print("[dim]Until the drawdown tiers start, the leverage tier sets the collateral "
                          "percentage.[/dim]")
        elif (quote.get("miner_share") or 1) < 1:
            console.print(f"You are paid {quote['miner_share']:.0%} of every payout; the other "
                          f"{1 - quote['miner_share']:.0%} goes to the other miners.")
        if quote.get("promo_discount"):
            ends_ms = quote.get("promo_ends_ms")  # missing from a mothership that does not send it yet
            until = (f" opened before {datetime.fromtimestamp(ends_ms / 1000, timezone.utc):%Y-%m-%d %H:%M} UTC"
                     if ends_ms else "")
            console.print(f"[green]Launch promotion: the collateral above is {quote['promo_discount']:.0%} off. Each "
                          f"coldkey gets this discount once, on one account{until}.[/green]")
        elif quote.get("promo_coldkey_used"):
            console.print("[dim]Each coldkey gets the launch discount once, and this coldkey has had it: the "
                          "collateral above is the full price.[/dim]")
        for tier, terms in quote["tiers"].items():
            if not terms.get("can_open"):
                console.print(f"[red]{tier}: {escape(terms.get('reason') or 'cannot open')}[/red]")
        if quote.get("rules_active"):
            console.print("[dim]✗: the collateral does not cover that size. The theta locked follows the theta price "
                          "until the opening is processed.[/dim]")
        else:
            console.print("[dim]The account size and the locked theta follow the theta price until the opening is "
                          "processed; the collateral percentage is what you confirm.[/dim]")

        openable = [tier for tier, terms in quote["tiers"].items() if terms.get("can_open")]
        if not openable:
            console.print("[red]No drawdown tier can open with this collateral.[/red]")
            raise typer.Exit(1)
        if drawdown_tier is None:
            if len(quote["tiers"]) == 1:  # only the standard tier is offered before the tiers start
                drawdown_tier = openable[0]
            else:
                drawdown_tier = Prompt.ask("\nEnter the [bold]drawdown tier[/bold]", choices=openable)
        elif drawdown_tier not in openable:
            reason = (quote["tiers"].get(drawdown_tier) or {}).get("reason") or "not offered now"
            console.print(f"[red]The {drawdown_tier} drawdown tier cannot open: {escape(reason)}[/red]")
            raise typer.Exit(1)
        collateral_pct = quote["tiers"][drawdown_tier]["collateral_pct"]
        chosen_size = None
        if quote.get("rules_active"):  # the account size is chosen among those the collateral covers
            sizes = {size["account_size"]: size for size in quote["tiers"][drawdown_tier].get("sizes") or []}
            covered = [str(size) for size, terms in sizes.items() if terms.get("can_open")]
            if account_size is None:
                account_size = int(covered[0] if len(covered) == 1 else
                                   Prompt.ask("\nEnter the [bold]account size[/bold] in dollars", choices=covered))
            elif not sizes.get(account_size, {}).get("can_open"):
                reason = (sizes.get(account_size) or {}).get("reason") or f"it must be one of {list(sizes)}"
                console.print(f"[red]A ${account_size:,} {drawdown_tier} account cannot open: {escape(reason)}[/red]")
                raise typer.Exit(1)
            chosen_size = sizes[account_size]

    title = Text("🔗 VANTA NETWORK 🔗", style="bold blue")
    subtitle = Text("Trading Account Opening", style="italic cyan")

    panel = Panel.fit(
        f"{title}\n{subtitle}",
        style="bold blue",
        border_style="bright_blue"
    )

    console.print(panel)
    console.print("[blue]Opening the trading account on Vanta Network[/blue]")

    password = getpass.getpass(prompt='Enter your password: ')

    try:
        coldkey = wallet.get_coldkey(password=password)
    except Exception as e:
        console.print(f"[red]Failed to unlock wallet: {e}[/red]")
        raise typer.Exit(1)

    console.print(f"[cyan]Miner hotkey:[/cyan] {hotkey.ss58_address}")
    console.print(f"[cyan]Leverage tier:[/cyan] {leverage_tier} ({LEVERAGE_TIERS[leverage_tier]})")
    if referral:
        console.print(f"[cyan]Referral:[/cyan] {referral}")
        console.print("[yellow]The referral earns its share of this account's payouts for as long as the account is "
                      "open, whichever terminal your orders go through, and cannot be changed or removed later.[/yellow]")
    console.print("[yellow]The account size is set from your collateral at today's theta price and never changes "
                  "afterwards, and the tier you choose is fixed until the challenge is passed, which moves the account "
                  "to tier 3. A higher tier allows more leverage but opens a smaller account from the same "
                  "collateral.[/yellow]")
    console.print("[yellow]An account opened under the burn rules (from the burn start date on) burns the collateral "
                  "it is sized on when it opens, and the rest of your deposit stays withdrawable. The dollar cost is "
                  "refunded (paid as emission over about 7 days) only if you close the account, or it goes inactive, "
                  "with net PnL since funded above that cost; any other elimination, deregistration included, "
                  "forfeits it. Confirming signs your consent to the burn.[/yellow]")

    if prompt:
        confirm = typer.confirm(f"Open the trading account of miner {hotkey.ss58_address} at tier {leverage_tier}?")
        if not confirm:
            console.print("[yellow]Account opening cancelled[/yellow]")
            return False
        # The account keeps the terms it opened with, so none are sent; any valid leverage tier is taken
        payload = opening_request(coldkey, hotkey_ss58, BOOST_II)
    else:
        console.print(f"[cyan]Leverage tier:[/cyan] {leverage_tier} ({LEVERAGE_TIERS[leverage_tier]})")
        console.print(f"[cyan]Drawdown tier:[/cyan] {drawdown_tier}, {collateral_pct:.2%} collateral")
        if chosen_size:
            console.print(f"[cyan]Account size:[/cyan] ${account_size:,}, locking ${chosen_size['deposit_usd']:,.2f} "
                          f"of collateral (about {chosen_size['locked_theta']:.4f} theta at the quoted price)")
            console.print("[yellow]The account size and the drawdown tier never change once the account "
                          "opens.[/yellow]")
        else:
            console.print("[yellow]The account size and the drawdown tier never change once the account opens. The "
                          "leverage tier is fixed until the challenge is passed, which moves the account to tier "
                          "3.[/yellow]")

    payload = opening_request(coldkey, hotkey.ss58_address, leverage_tier, network_netuid(network), referral)
    base_url = VANTA_API_BASE_URL_TESTNET if network == "test" else VANTA_API_BASE_URL_MAINNET

    console.print("\n[cyan]Sending account opening request...[/cyan]")
    console.print(f"[dim]Using network: {network}[/dim]")

    try:
        response = make_api_request("/account/open", payload, base_url=base_url)

        if response is None:
            console.print("[red]Account opening failed[/red]")
            raise typer.Exit(1)

        if response.get("successfully_processed"):
            account = response.get("account") or {}
            console.print(f"[green]✅ {response.get('success_message') or 'Account opened'}[/green]")

            tier = account.get('opening_leverage_tier')
            table = Table(title="Trading Account", show_header=True, header_style="bold green")
            table.add_column("Field", style="cyan")
            table.add_column("Value", style="green")
            table.add_row("Account size", f"${account.get('account_size') or 0:,.2f}")
            table.add_row("Leverage tier", f"{tier} ({LEVERAGE_TIERS.get(tier, '')})")
            table.add_row("Drawdown tier", str(account.get('drawdown_tier')))
            if account.get('promo_discount'):
                table.add_row("Launch discount", f"{account['promo_discount']:.0%} off the collateral")
            if (account.get('miner_share') or 1) < 1:
                table.add_row("Paid to you", f"{account['miner_share']:.0%} of every payout")
            table.add_row("Asset class", str(account.get('asset_class')))
            if account.get('referral_hotkey'):
                table.add_row("Referral", account['referral_hotkey'])
            price = account.get('opening_price_usd') or 0
            if account.get('burned_theta') is not None:
                table.add_row("Burned collateral", f"{account['burned_theta']:.4f} Theta")
                table.add_row("Opening cost (refundable)", f"${account['burned_theta'] * price:,.2f}")
            else:
                table.add_row("Locked collateral", f"{account.get('locked_theta') or 0:.4f} Theta")
            table.add_row("Theta price at opening", f"${price:,.4f}")
            console.print(table)
            return True
        else:
            error_message = (
                response.get("error_message") or
                response.get("error") or
                "An unknown error occurred."
            )
            console.print(f"[red]❌ Account opening failed: {error_message}[/red]")
            raise typer.Exit(1)
    except typer.Exit:
        raise
    except Exception as e:
        console.print(f"[red]❌ Error during account opening: {e}[/red]")
        return False


@app.command("close", rich_help_panel="Trading account")
def close_account(
    wallet_name: WalletName = None,
    wallet_path: WalletPath = None,
    wallet_hotkey: WalletHotkey = None,
    network: Network = "finney",
    prompt: PromptFlag = True,
):
    """
    Close for good a trading account that burned its collateral when it opened, and claim its refund
    """
    wallet = wallet_ask(wallet_name, wallet_path, wallet_hotkey)

    title = Text("🔗 VANTA NETWORK 🔗", style="bold blue")
    subtitle = Text("Trading Account Close", style="italic cyan")
    console.print(Panel.fit(f"{title}\n{subtitle}", style="bold blue", border_style="bright_blue"))

    password = getpass.getpass(prompt='Enter your password: ')

    try:
        coldkey = wallet.get_coldkey(password=password)
        hotkey = wallet.hotkey
    except Exception as e:
        console.print(f"[red]Failed to unlock wallet: {e}[/red]")
        return False

    console.print(f"[cyan]Miner hotkey:[/cyan] {hotkey.ss58_address}")
    console.print("[yellow]Close every position first. Closing ends the account for good, and the hotkey cannot open "
                  "another account. Payouts not yet received are forfeited. The opening cost is refunded in dollars, "
                  "paid as emission over about 7 days while the hotkey stays registered, only if the net PnL since the "
                  "account was funded is above it; otherwise nothing is refunded. An account past a loss limit or "
                  "under plagiarism review cannot be closed.[/yellow]")

    if prompt:
        confirm = typer.confirm(f"Close the trading account of miner {hotkey.ss58_address} for good?")
        if not confirm:
            console.print("[yellow]Account close cancelled[/yellow]")
            return False

    payload = close_request(coldkey, hotkey.ss58_address, network_netuid(network))
    base_url = VANTA_API_BASE_URL_TESTNET if network == "test" else VANTA_API_BASE_URL_MAINNET

    console.print("\n[cyan]Sending account close request...[/cyan]")
    console.print(f"[dim]Using network: {network}[/dim]")

    try:
        response = make_api_request("/account/close", payload, base_url=base_url)

        if response is None:
            console.print("[red]Account close failed[/red]")
            return False

        if response.get("successfully_processed"):
            console.print(f"[green]✅ {response.get('success_message') or 'Account closed'}[/green]")
            return True
        error_message = response.get("error_message") or response.get("error") or "An unknown error occurred."
        console.print(f"[red]❌ Account close failed: {error_message}[/red]")
        return False
    except Exception as e:
        console.print(f"[red]❌ Error during account close: {e}[/red]")
        return False
