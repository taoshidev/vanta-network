"""`vanta account`: Trading account opening for a miner on the standard account rules."""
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


def opening_request(coldkey, hotkey_ss58: str, leverage_tier: int, drawdown_tier: str,
                    confirmed_collateral_pct: float) -> dict:
    """The signed request the validator verifies; its nonce and timestamp make it single use. The collateral percentage
    is the one the miner confirmed from the quote, and the opening is refused if it has risen since."""
    opening_data = {
        "leverage_tier": leverage_tier,
        "drawdown_tier": drawdown_tier,
        "confirmed_collateral_pct": confirmed_collateral_pct,
        "miner_coldkey": coldkey.ss58_address,
        "miner_hotkey": hotkey_ss58,
        "nonce": secrets.token_urlsafe(),
        "timestamp": int(datetime.now(timezone.utc).timestamp() * 1000),
    }
    message = json.dumps(opening_data, sort_keys=True)
    signature = coldkey.sign(message.encode('utf-8')).hex()
    return {**opening_data, "signature": signature}


def _pct(value: Optional[float]) -> str:
    return "-" if value is None else f"{value:.2%}"


def _quote_table(quote: dict) -> Table:
    """One row per drawdown tier: its limits, its collateral percentage and what it would open now."""
    table = Table(title="Opening quote", show_header=True, header_style="bold cyan")
    table.add_column("Drawdown tier", style="cyan")
    table.add_column("Until the pro challenge\ndaily loss / drawdown", justify="center")
    table.add_column("Pro challenge (Grow)\ndaily loss / drawdown", justify="center")
    table.add_column("Collateral", justify="right")
    table.add_column("Account size", justify="right")
    table.add_column("Locked theta", justify="right")
    for tier, terms in quote["tiers"].items():
        opens = terms.get("can_open")
        table.add_row(
            tier,
            f"{_pct(terms.get('daily_loss_limit'))} / {_pct(terms.get('drawdown_limit'))}",
            f"{_pct(terms.get('grow_daily_loss_limit'))} / {_pct(terms.get('grow_eod_drawdown_limit'))}",
            _pct(terms.get("collateral_pct")),
            f"${terms['account_size']:,.2f}" if opens else "-",
            f"{terms['locked_theta']:.4f}" if opens else "-",
        )
    return table


def _get_quote(hotkey_ss58: str, leverage_tier: int, base_url: str) -> Optional[dict]:
    """The quote's tiers, or None after saying why there is nothing to open. An answer without a quote (no JSON, an
    error, a validator older than this vanta-cli) never falls through to an opening request."""
    quote = make_api_request(f"/account/quote/{hotkey_ss58}?leverage_tier={leverage_tier}", method="GET",
                             base_url=base_url)
    if not isinstance(quote, dict) or "error" in quote:
        error = quote.get("error") if isinstance(quote, dict) else None
        console.print(f"[red]Could not get an opening quote{f': {escape(error)}' if error else ''}. The validator may not "
                      f"support this vanta-cli version yet; try again later.[/red]")
        return None
    if quote.get("already_opened"):
        console.print(f"[yellow]This hotkey already opened its account (drawdown tier "
                      f"{quote.get('drawdown_tier')}).[/yellow]")
        return None
    if not isinstance(quote.get("tiers"), dict):
        console.print(f"[red]This hotkey cannot open an account: {escape(quote.get('reason') or 'no reason given')}[/red]")
        return None
    return quote


@app.command("open", rich_help_panel="Trading account")
def open_account(
    wallet_name: WalletName = None,
    wallet_path: WalletPath = None,
    wallet_hotkey: WalletHotkey = None,
    network: Network = "finney",
    leverage_tier: LeverageTier = None,
    drawdown_tier: DrawdownTier = None,
    prompt: PromptFlag = True,
):
    """
    Open your miner's trading account on the standard account rules: see the opening quote, choose a drawdown tier, confirm
    """
    if leverage_tier is not None and leverage_tier not in LEVERAGE_TIERS:
        console.print(f"[red]--tier must be one of {list(LEVERAGE_TIERS)}[/red]")
        raise typer.Exit(1)
    if drawdown_tier is not None and drawdown_tier not in DRAWDOWN_TIERS:
        console.print(f"[red]--drawdown-tier must be one of {list(DRAWDOWN_TIERS)}[/red]")
        raise typer.Exit(1)

    wallet = wallet_ask(wallet_name, wallet_path, wallet_hotkey)
    base_url = VANTA_API_BASE_URL_TESTNET if network == "test" else VANTA_API_BASE_URL_MAINNET

    if leverage_tier is None:
        console.print("\nLeverage tiers (a higher tier allows more leverage during the challenge):")
        for tier, name in LEVERAGE_TIERS.items():
            console.print(f"{tier}. {name}")

        leverage_tier = IntPrompt.ask(
            "\nEnter the [bold]number[/bold] of the leverage tier",
            choices=[str(tier) for tier in LEVERAGE_TIERS],
            show_choices=False,
        )

    try:
        hotkey_ss58 = wallet.hotkey.ss58_address
    except Exception as e:
        console.print(f"[red]Failed to read the hotkey: {e}[/red]")
        return False

    quote = _get_quote(hotkey_ss58, leverage_tier, base_url)
    if quote is None:
        return False
    console.print(_quote_table(quote))
    if not quote.get("rules_active"):
        console.print("[dim]Until the drawdown tiers start, the leverage tier sets the collateral percentage.[/dim]")
    for tier, terms in quote["tiers"].items():
        if not terms.get("can_open"):
            console.print(f"[red]{tier}: {escape(terms.get('reason') or 'cannot open')}[/red]")
    if quote.get("over_cap"):
        console.print(f"[red]{quote.get('open_accounts') or 0:,} standard accounts are open, the limit is "
                      f"{quote.get('slot_cap') or 0:,}: openings cost more than usual until fewer are open.[/red]")
        if not prompt:  # a price above the usual one is only taken once the miner has confirmed it
            console.print("[red]Nothing was opened: run the command again without --no-prompt to see this price "
                          "and confirm it.[/red]")
            return False
    console.print("[dim]The account size and the locked theta follow the theta price until the opening is processed; "
                  "the collateral percentage is what you confirm.[/dim]")

    openable = [tier for tier, terms in quote["tiers"].items() if terms.get("can_open")]
    if not openable:
        console.print("[red]No drawdown tier can open with this collateral.[/red]")
        return False
    if drawdown_tier is None:
        if len(quote["tiers"]) == 1:  # only the standard tier is offered before the tiers start
            drawdown_tier = openable[0]
        else:
            drawdown_tier = Prompt.ask("\nEnter the [bold]drawdown tier[/bold]", choices=openable)
    elif drawdown_tier not in openable:
        reason = (quote["tiers"].get(drawdown_tier) or {}).get("reason") or "not offered now"
        console.print(f"[red]The {drawdown_tier} drawdown tier cannot open: {escape(reason)}[/red]")
        return False
    collateral_pct = quote["tiers"][drawdown_tier]["collateral_pct"]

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
        return False

    console.print(f"[cyan]Miner hotkey:[/cyan] {hotkey_ss58}")
    console.print(f"[cyan]Leverage tier:[/cyan] {leverage_tier} ({LEVERAGE_TIERS[leverage_tier]})")
    console.print(f"[cyan]Drawdown tier:[/cyan] {drawdown_tier}, {collateral_pct:.2%} collateral")
    console.print("[yellow]The account size and the drawdown tier never change once the account opens. The leverage tier "
                  "is fixed until the challenge is passed, which moves the account to tier 3.[/yellow]")

    if prompt:
        confirm = typer.confirm(f"Open the trading account of miner {hotkey_ss58} at leverage tier {leverage_tier}, "
                                f"drawdown tier {drawdown_tier}, {collateral_pct:.2%} collateral?")
        if not confirm:
            console.print("[yellow]Account opening cancelled[/yellow]")
            return False

    payload = opening_request(coldkey, hotkey_ss58, leverage_tier, drawdown_tier, collateral_pct)

    console.print("\n[cyan]Sending account opening request...[/cyan]")
    console.print(f"[dim]Using network: {network}[/dim]")

    try:
        response = make_api_request("/account/open", payload, base_url=base_url)

        if response is None:
            console.print("[red]Account opening failed[/red]")
            return False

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
            table.add_row("Asset class", str(account.get('asset_class')))
            table.add_row("Locked collateral", f"{account.get('locked_theta') or 0:.4f} Theta")
            table.add_row("Theta price at opening", f"${account.get('opening_price_usd') or 0:,.4f}")
            console.print(table)
            return True
        else:
            error_message = (
                response.get("error_message") or
                response.get("error") or
                "An unknown error occurred."
            )
            console.print(f"[red]❌ Account opening failed: {error_message}[/red]")
            return False
    except Exception as e:
        console.print(f"[red]❌ Error during account opening: {e}[/red]")
        return False
