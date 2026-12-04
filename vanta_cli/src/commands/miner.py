"""`vanta miner`: Read your own miner's (or your entity's subaccount's) data, signed with the hotkey."""
import json
from typing import Annotated, Optional

import typer

from vanta_cli.src.config import VANTA_API_BASE_URL_MAINNET, VANTA_API_BASE_URL_TESTNET
from vanta_cli.src.options import EPILOG, Network, WalletHotkey, WalletName, WalletPath, wallet_ask
from vanta_cli.src.utils.api import signed_get
from vanta_cli.src.utils.console import console

app = typer.Typer(no_args_is_help=True, help="Vanta Network - Miner data commands", epilog=EPILOG,
                  pretty_exceptions_show_locals=False)

Subaccount = Annotated[Optional[int], typer.Option(
    "--subaccount",
    help="Read this subaccount of your entity ({entity_hotkey}_{N}) instead of the hotkey itself",
)]


@app.command("dashboard", rich_help_panel="Miner data")
def dashboard(
    wallet_name: WalletName = None,
    wallet_path: WalletPath = None,
    wallet_hotkey: WalletHotkey = None,
    network: Network = "finney",
    subaccount: Subaccount = None,
):
    """
    Print your miner's dashboard: challenge period, drawdown, account size, positions, limit orders, ledger and statistics
    """
    wallet = wallet_ask(wallet_name, wallet_path, wallet_hotkey)
    hotkey = wallet.hotkey
    target = hotkey.ss58_address if subaccount is None else f"{hotkey.ss58_address}_{subaccount}"
    base_url = VANTA_API_BASE_URL_TESTNET if network == "test" else VANTA_API_BASE_URL_MAINNET

    status, response = signed_get(f"/miner/{target}", hotkey, base_url=base_url)
    if status != 200 or response is None:
        error = response.get("error") if isinstance(response, dict) else None
        console.print(f"[red]Could not read the dashboard of {target}: {error or status}[/red]")
        raise typer.Exit(1)
    # Plain JSON so the output can be piped or redirected
    typer.echo(json.dumps(response, indent=2))


@app.command("positions", rich_help_panel="Miner data")
def positions(
    wallet_name: WalletName = None,
    wallet_path: WalletPath = None,
    wallet_hotkey: WalletHotkey = None,
    network: Network = "finney",
    subaccount: Subaccount = None,
):
    """
    Print your miner's live positions, open and closed
    """
    wallet = wallet_ask(wallet_name, wallet_path, wallet_hotkey)
    hotkey = wallet.hotkey
    target = hotkey.ss58_address if subaccount is None else f"{hotkey.ss58_address}_{subaccount}"
    base_url = VANTA_API_BASE_URL_TESTNET if network == "test" else VANTA_API_BASE_URL_MAINNET

    status, response = signed_get(f"/miner-positions/{target}", hotkey, base_url=base_url)
    if status != 200 or response is None:
        error = response.get("error") if isinstance(response, dict) else None
        console.print(f"[red]Could not read the positions of {target}: {error or status}[/red]")
        raise typer.Exit(1)
    typer.echo(json.dumps(response, indent=2))
