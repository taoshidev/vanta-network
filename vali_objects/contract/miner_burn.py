"""
A standard account's opening burn, made by the miner. From the burn start on an account opens on burned theta, which
the miner either deposits for the mothership to burn out of the collateral contract (vanta-cli, opening_burn.py), or
burns itself and sends with its signed opening: this module reads the second kind. The miner (or a terminal or
permissionless entity miner on its behalf) burns from an EVM wallet through the staking precompile at
0x0000000000000000000000000000000000000805 (`burnAlpha(bytes32 hotkey, uint256 amount, uint256 netuid)`, on alpha the
wallet's mapped account has staked, or `addStakeBurn(bytes32 hotkey, uint16 netuid, uint64 tao, bool, uint64)`, which
buys the theta with TAO and burns it in the same transaction), on the hotkey it opens and on this subnet, and sends the
transaction hashes as `burn_tx_hashes`. The mothership only reads the burn from the chain: it signs and sends nothing,
and takes no collateral lock.

A transaction counts when:
- its receipt has status 1 and sits in a finalized block whose hash matches the receipt's;
- the substrate events of that block hold its `Ethereum.Executed` event and, in the same extrinsic, `AlphaBurned` events
  on the opening hotkey and this subnet. Their amounts are what was burned: the chain burns "up to" the amount asked,
  so the call data proves nothing.
- its block is at or after the standard miner cutoff block, so no burn from before the standard accounts counts.
A burn on another hotkey or subnet counts for nothing, so a hash seen on chain cannot be claimed by another miner, and
a hotkey opens one account for good, so a burn opens at most one.
"""
import re
from typing import Any, Iterable, Optional

from web3 import Web3
from web3.exceptions import TransactionNotFound

from shared_objects.log import logger

_TX_HASH = re.compile(r"^0x[0-9a-f]{64}$")


class BurnRejected(ValueError):
    """A burn that does not count, or not yet, with the reason for the miner."""


def normalize_tx_hash(value) -> Optional[str]:
    """The transaction hash as 0x and 64 lowercase hex digits, or None when it is not one."""
    if not isinstance(value, str):
        return None
    value = value.strip().lower()
    if not value.startswith("0x"):
        value = "0x" + value
    return value if _TX_HASH.match(value) else None


# A read gives up after this long, so an opening never outlasts its RPC timeout on a slow node
READ_TIMEOUT_S = 10.0


def connect_web3(evm_endpoint: str) -> Web3:
    return Web3(Web3.HTTPProvider(evm_endpoint, request_kwargs={"timeout": READ_TIMEOUT_S}))


def connect_substrate(url: str):
    """A substrate connection of its own for reading burns (events decode hotkeys as SS58, format 42)."""
    from async_substrate_interface.sync_substrate import SubstrateInterface
    return SubstrateInterface(url=url, ss58_format=42, max_retries=1, retry_timeout=READ_TIMEOUT_S)


def _hex(value) -> str:
    return value.lower() if isinstance(value, str) else Web3.to_hex(value).lower()


def _event(ev: dict) -> tuple:
    event = ev.get("event") or {}
    return event.get("module_id"), event.get("event_id"), event.get("attributes")


def read_burn(tx_hash: str, hotkey: str, netuid: int, web3: Any, substrate: Any,
              min_block: Optional[int] = None) -> tuple[int, int]:
    """(block, alpha burned in rao) of one burn transaction on hotkey and netuid, at or after min_block when given, or
    BurnRejected."""
    try:
        receipt = web3.eth.get_transaction_receipt(tx_hash)
    except TransactionNotFound:
        raise BurnRejected(f"The burn {tx_hash} is not on chain (yet); send the request again once it is mined")
    if int(receipt["status"]) != 1:
        raise BurnRejected(f"The burn {tx_hash} failed on chain: nothing was burned")
    number = int(receipt["blockNumber"])
    if min_block is not None and number < min_block:
        raise BurnRejected(f"The burn {tx_hash} was made before standard accounts opened (block {min_block}) and "
                           f"cannot open one")
    finalized = int(web3.eth.get_block("finalized")["number"])
    if number > finalized or _hex(web3.eth.get_block(number)["hash"]) != _hex(receipt["blockHash"]):
        raise BurnRejected(f"The burn {tx_hash} is not final yet; send the request again in a minute (nothing more is "
                           f"burned)")
    events = substrate.get_events(substrate.get_block_hash(number))
    index = next((ev.get("extrinsic_idx") for ev in events
                  if _event(ev)[:2] == ("Ethereum", "Executed") and isinstance(_event(ev)[2], dict)
                  and _hex(_event(ev)[2].get("transaction_hash", "")) == tx_hash), None)
    if index is None:
        # A finalized receipt with no event in its block is a node that does not serve it, not proof
        raise RuntimeError(f"block {number} holds no Ethereum.Executed event for {tx_hash}")
    burned = 0
    for ev in events:
        module, name, attributes = _event(ev)
        if ev.get("extrinsic_idx") != index or (module, name) != ("SubtensorModule", "AlphaBurned"):
            continue
        _coldkey, burn_hotkey, amount, burn_netuid = attributes
        if burn_hotkey == hotkey and int(burn_netuid) == int(netuid):
            burned += int(amount)
    if burned <= 0:
        raise BurnRejected(f"The transaction {tx_hash} burned no theta on hotkey {hotkey} on subnet {netuid}: burn on "
                           f"the hotkey that opens the account")
    return number, burned


def read_burns(tx_hashes: Iterable[str], hotkey: str, netuid: int, web3: Any, substrate: Any,
               min_block: Optional[int] = None) -> int:
    """The alpha in rao the given burn transactions burned on hotkey and netuid, every one of which must count, or
    BurnRejected. A transaction that cannot be read (a node error) is BurnRejected with a request to try again, whose
    __cause__ is the error."""
    total = 0
    for tx_hash in tx_hashes:
        try:
            total += read_burn(tx_hash, hotkey, netuid, web3, substrate, min_block)[1]
        except BurnRejected:
            raise
        except Exception as e:
            logger.warning(f"The burn {tx_hash} for {hotkey} could not be read: {e}")
            raise BurnRejected(f"The burn {tx_hash} could not be read from the chain; send the request again shortly "
                               f"(nothing more is burned)") from e
    return total
