"""
The opening burn of a standard account under the burn rules, as one signed transaction of the collateral contract's
slash: signed and written to disk before it is sent, sent again unchanged on every retry (its nonce lets the chain mine
it at most once), and settled from its own receipt, never from the collateral balance (a deposit, a withdrawal or
another slash moves the balance too).

- LANDED: a receipt with status 1 in a settled block (finalized, or STANDARD_MINER_BURN_CONFIRMATIONS deep where the
  node does not serve the finalized block). The slash of exactly this amount from this hotkey's collateral happened.
- REVERTED: a receipt with status 0 in a settled block: mined and refused by the contract (nothing slashed), its nonce
  spent, so it can never be mined again.
- REPLACED: the owner's nonce used by a settled block while the node knows no transaction with this hash: another
  transaction took the nonce. A node whose transaction index lags its state reads the same, so the caller acts on it
  only once it has read so for STANDARD_MINER_BURN_REPLACED_CONFIRM_MS.
- PENDING: anything else, a node error included.
"""
from typing import Any, Optional

from hexbytes import HexBytes
from web3 import Web3
from web3.exceptions import TransactionNotFound

from collateral_sdk.utils import ss58_to_h160
from shared_objects.log import logger
from vali_objects.vali_config import ValiConfig

LANDED = "landed"
REVERTED = "reverted"
REPLACED = "replaced"
PENDING = "pending"
NEVER = "never"  # the manager's verdict: REVERTED, or REPLACED read for STANDARD_MINER_BURN_REPLACED_CONFIRM_MS

# Lookups of a transaction the node does not know, before its absence is taken as final
NOT_FOUND_LOOKUPS = 3


def _web3(collateral_manager) -> Web3:
    return Web3(Web3.HTTPProvider(collateral_manager.evm_endpoint))


def theta_to_rao(theta: float) -> int:
    return int(round(theta * 10 ** 9))


def sign_slash(collateral_manager, hotkey: str, amount_rao: int, owner_address: str, owner_private_key: str,
               web3: Optional[Any] = None) -> dict:
    """The slash of amount_rao from hotkey's collateral, signed and not sent: {tx_hash, raw_tx, nonce, amount_rao}.
    Building it estimates its gas, which simulates it: a slash the contract would refuse (a balance too low) raises
    here, before anything exists to be sent."""
    web3 = web3 or _web3(collateral_manager)
    contract = web3.eth.contract(collateral_manager.program_address, abi=collateral_manager.abi)
    nonce = web3.eth.get_transaction_count(owner_address, block_identifier="pending")
    tx = contract.functions.slash(ss58_to_h160(hotkey), int(amount_rao)).build_transaction(
        {"chainId": collateral_manager.network.evm_chain_id, "from": owner_address, "nonce": nonce})
    signed = web3.eth.account.sign_transaction(tx, private_key=owner_private_key)
    return {"tx_hash": Web3.to_hex(signed.hash), "raw_tx": Web3.to_hex(signed.raw_transaction), "nonce": int(nonce),
            "amount_rao": int(amount_rao)}


def send(collateral_manager, burn: dict, web3: Optional[Any] = None) -> None:
    """Sends the signed slash. Sending it again is harmless: the chain refuses a transaction it knows or whose nonce is
    used. A refusal or an unreachable node is only logged; the outcome is read from the receipt."""
    try:
        (web3 or _web3(collateral_manager)).eth.send_raw_transaction(HexBytes(burn["raw_tx"]))
    except Exception as e:
        logger.info(f"Opening burn {burn['tx_hash']} not accepted by the node ({e}); its outcome is read on chain")


def _settled_block(web3) -> int:
    """The newest block taken as final: the finalized block, or STANDARD_MINER_BURN_CONFIRMATIONS behind the newest
    where the node does not serve it."""
    try:
        return int(web3.eth.get_block("finalized")["number"])
    except Exception:
        return int(web3.eth.block_number) - ValiConfig.STANDARD_MINER_BURN_CONFIRMATIONS


def outcome(collateral_manager, burn: dict, owner_address: str, web3: Optional[Any] = None) -> str:
    """LANDED, REVERTED, REPLACED or PENDING (see the module docstring)."""
    try:
        web3 = web3 or _web3(collateral_manager)
        try:
            receipt = web3.eth.get_transaction_receipt(burn["tx_hash"])
        except TransactionNotFound:
            receipt = None
        settled = _settled_block(web3)
        if receipt is not None:
            if int(receipt["blockNumber"]) > settled:
                return PENDING
            return LANDED if int(receipt["status"]) == 1 else REVERTED
        if settled < 0 or web3.eth.get_transaction_count(owner_address, block_identifier=settled) <= burn["nonce"]:
            return PENDING
        # The nonce is used in a settled block, and this transaction has no receipt: another one took it, unless the
        # node knows this one (mined, its receipt not served yet)
        for _ in range(NOT_FOUND_LOOKUPS):
            try:
                web3.eth.get_transaction(burn["tx_hash"])
                return PENDING
            except TransactionNotFound:
                continue
        return REPLACED
    except Exception as e:
        logger.warning(f"Opening burn {burn.get('tx_hash')}: outcome unknown ({e})")
        return PENDING
