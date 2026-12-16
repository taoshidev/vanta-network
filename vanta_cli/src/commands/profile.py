"""`vanta profile`: Profile settings shown on the Vanta Network dashboard, signed with the coldkey."""
from datetime import datetime, timezone
import getpass
import json
import secrets
from typing import Annotated, Optional

import typer
from rich.panel import Panel
from rich.markup import escape
from rich.prompt import Prompt

from vanta_cli.src.commands.entity import signed_network
from vanta_cli.src.config import VANTA_API_BASE_URL_MAINNET, VANTA_API_BASE_URL_TESTNET
from vanta_cli.src.options import EPILOG, Network, PromptFlag, WalletHotkey, WalletName, WalletPath, wallet_ask
from vanta_cli.src.utils.api import make_api_request
from vanta_cli.src.utils.console import console

app = typer.Typer(no_args_is_help=True, help="Vanta Network - Profile commands", epilog=EPILOG,
                  pretty_exceptions_show_locals=False)

DisplayNameOption = Annotated[Optional[str], typer.Option(
    "--display-name",
    help="The display name: 1 to 32 printable characters, not taken by another account",
)]
ClearFlag = Annotated[bool, typer.Option(
    "--clear",
    help="Clear the display name, so the dashboard shows the hotkey",
)]
Subaccount = Annotated[Optional[int], typer.Option(
    "--subaccount",
    help="Name this subaccount of your entity ({entity_hotkey}_{N}) instead of the hotkey itself",
)]


def display_name_request(coldkey, hotkey: str, display_name: Optional[str], network: str) -> dict:
    """The signed request the validator verifies: the coldkey's signature over the sorted JSON of the fields sent and
    the action, set_display_name, which is not sent. The nonce and timestamp make it single use and network binds it to
    one network. display_name None clears the name."""
    request_data = {
        "display_name": display_name,
        "miner_coldkey": coldkey.ss58_address,
        "miner_hotkey": hotkey,
        "network": signed_network(network),
        "nonce": secrets.token_urlsafe(),
        "timestamp": int(datetime.now(timezone.utc).timestamp() * 1000),
    }
    message = json.dumps({**request_data, "action": "set_display_name"}, sort_keys=True)
    signature = coldkey.sign(message.encode("utf-8")).hex()
    return {**request_data, "signature": signature}


@app.command("set-name", rich_help_panel="Profile")
def set_name(
    wallet_name: WalletName = None,
    wallet_path: WalletPath = None,
    wallet_hotkey: WalletHotkey = None,
    network: Network = "finney",
    display_name: DisplayNameOption = None,
    clear: ClearFlag = False,
    subaccount: Subaccount = None,
    prompt: PromptFlag = True,
):
    """
    Set the name your account shows on the dashboard in place of its hotkey, for any account: a miner, a standard
    account, an entity, or (with --subaccount) one of your entity's subaccounts
    """
    if clear and display_name is not None:
        console.print("[red]Pass --display-name or --clear, not both[/red]")
        raise typer.Exit(1)

    wallet = wallet_ask(wallet_name, wallet_path, wallet_hotkey)
    hotkey = wallet.hotkey.ss58_address
    target = hotkey if subaccount is None else f"{hotkey}_{subaccount}"

    if not clear and display_name is None:
        display_name = Prompt.ask("Enter the [blue]display name[/blue]")

    if prompt:
        shown = escape(display_name) if display_name is not None else "[dim](cleared)[/dim]"
        console.print(Panel.fit(f"Account: {target}\nDisplay name: {shown}", title="Display Name",
                                border_style="yellow"))
        typer.confirm("Proceed?", abort=True)

    password = getpass.getpass(prompt="Enter your wallet password: ")
    try:
        coldkey = wallet.get_coldkey(password=password)
    except Exception as e:
        console.print(f"[red]Failed to unlock wallet: {e}[/red]")
        raise typer.Exit(1)

    base_url = VANTA_API_BASE_URL_TESTNET if network == "test" else VANTA_API_BASE_URL_MAINNET
    response = make_api_request("/profile", display_name_request(coldkey, target, display_name, network),
                                base_url=base_url)
    if response is None:
        console.print("[red]Display name update failed: no response from the validator[/red]")
        raise typer.Exit(1)
    if not response.get("successfully_processed"):
        error = response.get("error_message") or response.get("error") or "An unknown error occurred."
        console.print(f"[red]Display name update failed: {escape(str(error))}[/red]")
        raise typer.Exit(1)

    stored = response.get("display_name")
    console.print(Panel.fit(
        f"Display name of {target}: {escape(stored)}" if stored else f"Display name of {target} cleared",
        style="bold green", border_style="green",
    ))
