"""`vanta entity`: Entity management commands."""
from datetime import datetime, timezone
import getpass
import json
import math
import secrets
from typing import Annotated, Optional

import typer
from rich.panel import Panel
from rich.prompt import FloatPrompt, IntPrompt
from rich.table import Table

from vanta_cli.src.config import VANTA_API_BASE_URL_MAINNET, VANTA_API_BASE_URL_TESTNET
from vanta_cli.src.options import EPILOG, Network, PromptFlag, WalletHotkey, WalletName, WalletPath, wallet_ask
from vanta_cli.src.utils.api import make_api_request
from vanta_cli.src.utils.console import console

ENTITY_MINER_ROLE = "entity_miner"
PERMISSIONLESS_ENTITY_MINER_ROLE = "permissionless_entity_miner"
PEM_MIN_TAKE = 0.2  # mirrors ValiConfig.PEM_MIN_TAKE
PEM_MAX_TAKE = 1.0  # mirrors ValiConfig.PEM_MAX_TAKE

app = typer.Typer(no_args_is_help=True, help="Vanta Network - Entity management commands", epilog=EPILOG,
                  pretty_exceptions_show_locals=False)


def signed_network(network: str) -> str:
    """The network a coldkey-signed entity request names, so it can't be used on the other one: test, or finney
    for anything else, as the base URL is chosen."""
    return "test" if network == "test" else "finney"


def registration_request(coldkey, hotkey, network: str, role: str = ENTITY_MINER_ROLE,
                         take: Optional[float] = None) -> dict:
    """The signed request the validator verifies: the coldkey's signature over the sorted JSON of the fields sent and
    the unsent action, the nonce and timestamp making it single use, and network binding it to one network. The hotkey
    signs the same message."""
    registration_data = {
        "entity_coldkey": coldkey.ss58_address,
        "entity_hotkey": hotkey.ss58_address,
        "role": role,
        "network": signed_network(network),
        "nonce": secrets.token_urlsafe(),
        "timestamp": int(datetime.now(timezone.utc).timestamp() * 1000),
    }
    if role != ENTITY_MINER_ROLE:
        registration_data["pem_take"] = take
    message = json.dumps({"action": "entity_register", **registration_data}, sort_keys=True)
    signature = coldkey.sign(message.encode('utf-8')).hex()
    return {**registration_data, "signature": signature, "hotkey_signature": hotkey.sign(message.encode('utf-8')).hex()}


@app.command("register", rich_help_panel="Entity Management")
def register(
    wallet_name: WalletName = None,
    wallet_path: WalletPath = None,
    wallet_hotkey: WalletHotkey = None,
    network: Network = "finney",
    role: Annotated[str, typer.Option(
        "--role", help="Role to register: entity_miner or permissionless_entity_miner. "
                       "A registered entity adds the role, paying its own fee"
    )] = ENTITY_MINER_ROLE,
    take: Annotated[Optional[float], typer.Option(
        "--take", help="Profit share of a permissionless entity miner, e.g. 0.2 for 20% (from 0.2 to 1)"
    )] = None,
    prompt: PromptFlag = True,
):
    """
    Register a new entity on the Vanta Network, or add a role to a registered entity
    """
    if role not in (ENTITY_MINER_ROLE, PERMISSIONLESS_ENTITY_MINER_ROLE):
        console.print(f"[red]--role must be {ENTITY_MINER_ROLE} or {PERMISSIONLESS_ENTITY_MINER_ROLE}[/red]")
        return False
    is_pem = role == PERMISSIONLESS_ENTITY_MINER_ROLE
    if is_pem and take is None:
        if not prompt:
            console.print(f"[red]--take is required for the {PERMISSIONLESS_ENTITY_MINER_ROLE} role[/red]")
            return False
        take = FloatPrompt.ask("Profit share (e.g. 0.2 for 20%, from 0.2 to 1)")
    if not is_pem and take is not None:
        console.print(f"[red]--take only applies to the {PERMISSIONLESS_ENTITY_MINER_ROLE} role[/red]")
        return False
    if is_pem and not (math.isfinite(take) and PEM_MIN_TAKE <= take <= PEM_MAX_TAKE):
        console.print(f"[red]--take must be from {PEM_MIN_TAKE} to {PEM_MAX_TAKE}[/red]")
        return False

    wallet = wallet_ask(wallet_name, wallet_path, wallet_hotkey)

    console.print(f"[blue]Registering entity as {role} on Vanta Network[/blue]")

    # Determine base URL
    base_url = VANTA_API_BASE_URL_TESTNET if network == "test" else VANTA_API_BASE_URL_MAINNET

    registration_fee = 1000 # Theta

    # Display configuration
    config_table = Table(title="Entity Registration Configuration", show_header=True, header_style="bold cyan")
    config_table.add_column("Parameter", style="cyan")
    config_table.add_column("Value", style="green")

    config_table.add_row("Network", "Testnet" if network == "test" else "Mainnet")
    config_table.add_row("Role", role)
    if is_pem:
        config_table.add_row("Profit Share", f"{take:.0%}")
    config_table.add_row("Registration Fee", f"{registration_fee} Theta")

    console.print(config_table)

    # Step 2: Get password
    password = getpass.getpass(prompt='Enter your wallet password: ')

    try:
        coldkey = wallet.get_coldkey(password=password)
        hotkey = wallet.hotkey
    except Exception as e:
        console.print(f"[red]Failed to unlock wallet: {e}[/red]")
        return False

    # Step 3: Confirm registration
    if prompt:
        confirm = typer.confirm(
            f"Register entity {hotkey.ss58_address} as {role} "
            f"(costs {registration_fee} Theta)?"
        )
        if not confirm:
            console.print("[yellow]Entity registration cancelled[/yellow]")
            return False

    # Step 4: Ensure sufficient collateral
    response = make_api_request(f"/collateral/balance/{hotkey.ss58_address}", method="GET", base_url=base_url)
    balance = response.get("balance_theta") if response else None
    if balance is None or balance < registration_fee:
        console.print(f"[yellow]Insufficient collateral for entity registration: {response.get('balance_theta')}[/yellow]")


    # collateral_success, collateral_msg = ensure_sufficient_collateral(
    #     wallet=wallet,
    #     network=network,
    #     required_theta=registration_fee,
    #     purpose="entity registration",
    #     password=password,
    #     base_url=base_url,
    # )
    #
    # if not collateral_success:
    #     console.print(f"[red]Collateral check failed: {collateral_msg}[/red]")
    #     return False

    # Step 5: Prepare and sign registration request
    console.print("\n[cyan]Signing entity registration request...[/cyan]")

    payload = registration_request(coldkey, hotkey, network, role, take)

    # Step 6: Send registration request
    console.print("\n[cyan]Sending entity registration request...[/cyan]")

    try:
        response = make_api_request("/entity/register", payload, base_url=base_url)

        if response is None:
            console.print("[red]Entity registration failed - no response[/red]")
            return False

        # Check success
        if response.get("status") == "success":
            console.print(f"[green]{response.get('message')}[/green]")

            # Display success info
            success_table = Table(title="Entity Registered Successfully", show_header=True, header_style="bold green")
            success_table.add_column("Field", style="cyan")
            success_table.add_column("Value", style="green")

            success_table.add_row("Entity Hotkey", response.get('entity_hotkey'))
            success_table.add_row("Role", role)
            fee_waived = "fee waived" in (response.get("message") or "")
            success_table.add_row("Fee Charged", "0 Theta" if fee_waived else f"{registration_fee} Theta")
            if response.get("api_key"):
                success_table.add_row("API Key", response["api_key"])

            console.print(success_table)

            if is_pem:
                next_steps = "You can now relay orders signed by your traders"
            else:
                next_steps = "You can now create subaccounts using 'vanta entity create-subaccount'"
            success_panel = Panel.fit(
                f"🎉 Entity registration completed!\n{next_steps}\n"
                + ("Store the API key above as 'validator_api_key' in mining/miner_secrets.json.\n"
                   "'vanta entity apikey' shows it again" if response.get("api_key")
                   else "Create your API key using 'vanta entity apikey' and store it as 'validator_api_key'\n"
                        "in mining/miner_secrets.json"),
                style="bold green",
                border_style="green"
            )
            console.print(success_panel)
            return True
        else:
            error_message = response.get("error") or "Unknown error occurred"
            console.print(f"[red]Entity registration failed: {error_message}[/red]")
            return False

    except Exception as e:
        console.print(f"[red]Error during entity registration: {e}[/red]")
        return False


@app.command("create-subaccount", rich_help_panel="Entity Management")
def create_subaccount(
    wallet_name: WalletName = None,
    wallet_path: WalletPath = None,
    wallet_hotkey: WalletHotkey = None,
    network: Network = "finney",
    account_size: Annotated[Optional[float], typer.Option(
        "--account-size", help="Account size in USD"
    )] = None,
    asset_class: Annotated[Optional[str], typer.Option(
        "--asset-class", help="Asset class selection (crypto, forex, equities)"
    )] = None,
    prompt: PromptFlag = True,
):
    """
    Create a new subaccount for an entity
    """
    wallet = wallet_ask(wallet_name, wallet_path, wallet_hotkey)

    # Prompt for account_size if not provided
    if account_size is None:
        account_size = FloatPrompt.ask("Enter subaccount size in USD")

    # Prompt for asset_class if not provided
    if asset_class is None:
        assets = ["crypto", "forex", "equities"]
        console.print("\nAvailable asset classes:")
        for idx, asset in enumerate(assets, start=1):
            console.print(f"{idx}. {asset}")

        choice = IntPrompt.ask(
            "\nEnter the number of the asset class",
            choices=[str(i) for i in range(1, len(assets) + 1)],
            show_choices=False,
        )
        asset_class = assets[choice - 1]

    console.print("[blue]Creating subaccount on Vanta Network[/blue]")

    # Determine base URL
    base_url = VANTA_API_BASE_URL_TESTNET if network == "test" else VANTA_API_BASE_URL_MAINNET

    max_account_size = 100_000
    cost_per_theta = 5000 if account_size > 10000 else 2500

    # Step 2: Validate account size
    if account_size > max_account_size:
        error_msg = f"Account size ${account_size:,.0f} exceeds maximum ${max_account_size:,.0f}"
        console.print(f"[red]{error_msg}[/red]")
        return {"status": "error", "message": error_msg}

    if account_size <= 0:
        error_msg = "Account size must be positive"
        console.print(f"[red]{error_msg}[/red]")
        return {"status": "error", "message": error_msg}

    # Step 3: Calculate required collateral
    required_theta = account_size / cost_per_theta

    # Display configuration
    config_table = Table(title="Subaccount Creation Configuration", show_header=True, header_style="bold cyan")
    config_table.add_column("Parameter", style="cyan")
    config_table.add_column("Value", style="green")

    config_table.add_row("Network", "Testnet" if network == "test" else "Mainnet")
    config_table.add_row("Account Size", f"${account_size:,.2f}")
    config_table.add_row("Asset Class", asset_class)
    config_table.add_row("Cost per Theta", f"${cost_per_theta:,.0f}")
    config_table.add_row("Required Collateral", f"{required_theta:.4f} Theta")

    console.print(config_table)

    # Step 4: Get password
    password = getpass.getpass(prompt='Enter your wallet password: ')

    try:
        coldkey = wallet.get_coldkey(password=password)
        hotkey = wallet.hotkey
    except Exception as e:
        error_msg = f"Failed to unlock wallet: {e}"
        console.print(f"[red]{error_msg}[/red]")
        return {"status": "error", "message": error_msg}

    # Step 5: Confirm creation
    if prompt:
        confirm = typer.confirm(
            f"Create subaccount for entity {hotkey.ss58_address} with "
            f"${account_size:,.2f} account size and {asset_class} asset class "
            f"(costs {required_theta:.4f} Theta)?"
        )
        if not confirm:
            cancel_msg = "Subaccount creation cancelled"
            console.print(f"[yellow]{cancel_msg}[/yellow]")
            return {"status": "error", "message": cancel_msg}

    # Step 6: Ensure sufficient collateral
    response = make_api_request(f"/collateral/balance/{hotkey.ss58_address}", method="GET", base_url=base_url)
    if not response or response.get("balance_theta", 0) < required_theta:
        balance = response.get('balance_theta', 0) if response else 0
        error_msg = f"Insufficient collateral for subaccount creation: {balance:.4f} Theta available, {required_theta:.4f} Theta required"
        console.print(f"[red]{error_msg}[/red]")
        return {"status": "error", "message": error_msg}

    # Step 7: Prepare and sign subaccount creation request
    console.print("\n[cyan]Signing subaccount creation request...[/cyan]")

    # The nonce and timestamp make the request single use
    nonce = secrets.token_urlsafe()
    timestamp = int(datetime.now(timezone.utc).timestamp() * 1000)
    subaccount_data = {
        "action": "create_subaccount",
        "entity_coldkey": coldkey.ss58_address,
        "entity_hotkey": hotkey.ss58_address,
        "account_size": account_size,
        "asset_class": asset_class,
        "nonce": nonce,
        "timestamp": timestamp
    }

    # Create message to sign (sorted JSON)
    message = json.dumps(subaccount_data, sort_keys=True)

    # Sign the message with coldkey
    signature = coldkey.sign(message.encode('utf-8')).hex()

    # Prepare payload
    payload = {
        "entity_coldkey": coldkey.ss58_address,
        "entity_hotkey": hotkey.ss58_address,
        "account_size": account_size,
        "asset_class": asset_class,
        "nonce": nonce,
        "timestamp": timestamp,
        "signature": signature
    }

    # Step 8: Send subaccount creation request
    console.print("\n[cyan]Sending subaccount creation request...[/cyan]")

    try:
        response = make_api_request("/entity/create-subaccount", payload, base_url=base_url)

        if response is None:
            error_msg = "Subaccount creation failed - no response from API"
            console.print(f"[red]{error_msg}[/red]")
            return {"status": "error", "message": error_msg}

        # Check success
        if response.get("status") == "success":
            success_msg = response.get('message', 'Subaccount created successfully')
            subaccount = response.get('subaccount', {})

            console.print(f"[green]{success_msg}[/green]")

            # Display success info
            success_table = Table(title="Subaccount Created Successfully", show_header=True, header_style="bold green")
            success_table.add_column("Field", style="cyan")
            success_table.add_column("Value", style="green")

            success_table.add_row("Synthetic Hotkey", subaccount.get('synthetic_hotkey'))
            success_table.add_row("Subaccount ID", str(subaccount.get('subaccount_id')))
            success_table.add_row("Subaccount UUID", subaccount.get('subaccount_uuid'))
            success_table.add_row("Account Size", f"${subaccount.get('account_size'):,.2f}")
            success_table.add_row("Asset Class", subaccount.get('asset_class'))
            success_table.add_row("Status", subaccount.get('status'))
            success_table.add_row("Collateral Charged", f"{required_theta:.4f} Theta")

            console.print(success_table)

            success_panel = Panel.fit(
                f"🎉 Subaccount created successfully!\n"
                f"Synthetic Hotkey: {subaccount.get('synthetic_hotkey')}\n"
                f"Use this hotkey to place orders and track performance.",
                style="bold green",
                border_style="green"
            )
            console.print(success_panel)

            return {
                "status": "success",
                "message": success_msg,
                "subaccount": {
                    "synthetic_hotkey": subaccount.get('synthetic_hotkey'),
                    "subaccount_id": subaccount.get('subaccount_id'),
                    "subaccount_uuid": subaccount.get('subaccount_uuid'),
                    "account_size": subaccount.get('account_size'),
                    "asset_class": subaccount.get('asset_class'),
                    "status": subaccount.get('status')
                },
                "collateral_charged": required_theta
            }
        else:
            error_message = response.get("error") or "Unknown error occurred"
            console.print(f"[red]Subaccount creation failed: {error_message}[/red]")
            return {"status": "error", "message": f"Subaccount creation failed: {error_message}"}

    except Exception as e:
        error_msg = f"Error during subaccount creation: {e}"
        console.print(f"[red]{error_msg}[/red]")
        return {"status": "error", "message": error_msg}


@app.command("apikey", rich_help_panel="Entity Management")
def apikey(
    wallet_name: WalletName = None,
    wallet_path: WalletPath = None,
    wallet_hotkey: WalletHotkey = None,
    network: Network = "finney",
):
    """
    Request or retrieve an API key for a registered entity miner.

    The API key grants tier-200 WebSocket access, allowing the entity miner
    to receive real-time subaccount dashboard updates. The key is idempotent —
    calling this command again returns the same key if one has already been
    issued for the entity.
    """
    wallet = wallet_ask(wallet_name, wallet_path, wallet_hotkey)

    base_url = VANTA_API_BASE_URL_TESTNET if network == "test" else VANTA_API_BASE_URL_MAINNET

    password = getpass.getpass(prompt="Enter your wallet password: ")

    try:
        coldkey = wallet.get_coldkey(password=password)
        hotkey = wallet.hotkey
    except Exception as e:
        console.print(f"[red]Failed to unlock wallet: {e}[/red]")
        return False

    console.print("\n[cyan]Signing API key request...[/cyan]")

    # The nonce and timestamp make the request single use
    nonce = secrets.token_urlsafe()
    timestamp = int(datetime.now(timezone.utc).timestamp() * 1000)
    request_data = {
        "action": "request_api_key",
        "entity_coldkey": coldkey.ss58_address,
        "entity_hotkey": hotkey.ss58_address,
        "network": signed_network(network),
        "nonce": nonce,
        "timestamp": timestamp,
    }
    message = json.dumps(request_data, sort_keys=True)
    signature = coldkey.sign(message.encode("utf-8")).hex()

    payload = {
        "entity_coldkey": coldkey.ss58_address,
        "entity_hotkey": hotkey.ss58_address,
        "network": signed_network(network),
        "nonce": nonce,
        "timestamp": timestamp,
        "signature": signature,
    }

    try:
        response = make_api_request("/request-api-key", payload, base_url=base_url)

        if response is None:
            console.print("[red]API key request failed - no response from validator[/red]")
            return False

        api_key = response.get("api_key")
        if api_key:
            result_table = Table(title="Entity API Key", show_header=True, header_style="bold cyan")
            result_table.add_column("Field", style="cyan")
            result_table.add_column("Value", style="green")
            result_table.add_row("Entity Hotkey", hotkey.ss58_address)
            result_table.add_row("API Key", api_key)
            console.print(result_table)

            console.print(Panel.fit(
                "Store this API key as 'validator_api_key' in mining/miner_secrets.json.\n"
                "It grants tier-200 WebSocket access to your subaccount dashboards.",
                style="bold green",
                border_style="green"
            ))
            return True
        else:
            error_message = response.get("error") or "Unknown error occurred"
            console.print(f"[red]API key request failed: {error_message}[/red]")
            return False

    except Exception as e:
        console.print(f"[red]Error requesting API key: {e}[/red]")
        return False


def close_request(coldkey, hotkey_ss58: str, network: str) -> dict:
    """The signed request that closes a permissionless entity miner. close_pem is signed but not sent, so the
    signature verifies on no other endpoint; network, nonce and timestamp make it single use on one network."""
    close_data = {
        "close_pem": True,
        "entity_coldkey": coldkey.ss58_address,
        "entity_hotkey": hotkey_ss58,
        "network": signed_network(network),
        "nonce": secrets.token_urlsafe(),
        "timestamp": int(datetime.now(timezone.utc).timestamp() * 1000),
    }
    signature = coldkey.sign(json.dumps(close_data, sort_keys=True).encode("utf-8")).hex()
    payload = {key: value for key, value in close_data.items() if key != "close_pem"}
    return {**payload, "signature": signature}


@app.command("close", rich_help_panel="Entity Management")
def close(
    wallet_name: WalletName = None,
    wallet_path: WalletPath = None,
    wallet_hotkey: WalletHotkey = None,
    network: Network = "finney",
    prompt: PromptFlag = True,
):
    """
    Close your permissionless entity miner for good: it stops relaying orders, takes no new referrals and is paid no
    further referral or terminal shares
    """
    wallet = wallet_ask(wallet_name, wallet_path, wallet_hotkey)
    base_url = VANTA_API_BASE_URL_TESTNET if network == "test" else VANTA_API_BASE_URL_MAINNET

    console.print("[yellow]Closing is permanent. Validators will refuse the orders this entity relays, traders can no "
                  "longer name it as their referral, and its referral and terminal shares stay with its traders from "
                  "the next payout week on. The entity miner role, if it holds one, and its subaccounts are not "
                  "affected.[/yellow]")
    password = getpass.getpass(prompt="Enter your wallet password: ")
    try:
        coldkey = wallet.get_coldkey(password=password)
        hotkey = wallet.hotkey
    except Exception as e:
        console.print(f"[red]Failed to unlock wallet: {e}[/red]")
        return False

    if prompt and not typer.confirm(f"Close the permissionless entity miner {hotkey.ss58_address} for good?"):
        console.print("[yellow]Close cancelled[/yellow]")
        return False

    try:
        response = make_api_request("/entity/close", close_request(coldkey, hotkey.ss58_address, network),
                                    base_url=base_url)
        if response is None:
            console.print("[red]Close failed - no response from validator[/red]")
            return False
        if response.get("status") == "success":
            console.print(f"[green]✅ {response.get('message')}[/green]")
            return True
        console.print(f"[red]Close failed: {response.get('error') or 'Unknown error occurred'}[/red]")
        return False
    except Exception as e:
        console.print(f"[red]Error closing the permissionless entity miner: {e}[/red]")
        return False
