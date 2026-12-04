import json
import time
import requests
from typing import Dict, Any, Optional, Tuple
from vanta_cli.src.config import VANTA_API_BASE_URL_TESTNET, VANTA_API_BASE_URL_MAINNET, VANTA_CLI_VERSION
from vanta_cli.src.utils.console import console

def make_api_request(
    endpoint: str,
    payload: Optional[Dict[str, Any]] = None,
    method: str = "POST",
    base_url: str = VANTA_API_BASE_URL_MAINNET,
) -> Optional[Dict[str, Any]]:
    """
    Make an API request to the Vanta backend.

    Args:
        endpoint: API endpoint (e.g., '/collateral/deposit', '/collateral/withdraw')
        payload: Request payload as dictionary (optional for GET requests)
        method: HTTP method (default: POST)
        base_url: Base URL for the API

    Returns:
        Response JSON as dictionary, or None if request failed
    """
    url = f"{base_url}{endpoint}"

    try:
        if payload is not None:
            # Inject Vanta CLI version into payload for tracking
            payload["version"] = VANTA_CLI_VERSION
            response = requests.request(method, url, json=payload)
        else:
            response = requests.request(method, url)

        try:
            return response.json()
        except json.JSONDecodeError:
            console.print(f"[red]❌ Invalid JSON response: {response.text}[/red]")
            return None

    except Exception as e:
        console.print(f"[red]❌ API request failed: {e}[/red]")
        return None


def signed_get(
    endpoint: str,
    hotkey,
    base_url: str = VANTA_API_BASE_URL_MAINNET,
    params: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[int], Optional[Dict[str, Any]]]:
    """
    GET one hotkey's data from the validator, signed by the hotkey (or the entity hotkey that owns the
    subaccount being read).

    The validator accepts the hotkey's sr25519 signature over "GET|{path}|{timestamp}" in the
    Vanta-Hotkey / Vanta-Timestamp / Vanta-Signature headers, within 60 seconds of its clock.
    Query parameters are not signed.

    Args:
        endpoint: API path including the hotkey (e.g. '/miner/5F...'), without a query string
        hotkey: The bittensor Keypair that signs (wallet.hotkey)
        base_url: Base URL for the API
        params: Optional query parameters

    Returns:
        (status_code, response JSON), or (None, None) if the request failed
    """
    timestamp = int(time.time() * 1000)
    signature = hotkey.sign(f"GET|{endpoint}|{timestamp}".encode("utf-8")).hex()
    headers = {
        "Vanta-Hotkey": hotkey.ss58_address,
        "Vanta-Timestamp": str(timestamp),
        "Vanta-Signature": signature,
    }
    try:
        response = requests.get(f"{base_url}{endpoint}", headers=headers, params=params, timeout=30)
    except Exception as e:
        console.print(f"[red]❌ API request failed: {e}[/red]")
        return None, None
    try:
        return response.status_code, response.json()
    except json.JSONDecodeError:
        console.print(f"[red]❌ Invalid JSON response ({response.status_code}): {response.text}[/red]")
        return response.status_code, None
