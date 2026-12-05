"""
The opening burn of a standard account under the burn rules, as one signed transaction of the collateral contract's
slash: signed and written to disk before it is sent, sent again unchanged on every retry (its nonce lets the chain mine
it at most once), and settled from the chain's own record of it, never from the collateral balance (a deposit, a
withdrawal or another slash moves the balance too). Only the finalized block counts.

- LANDED: its receipt, status 1, in a finalized block whose hash matches the receipt's. The slash of exactly this
  amount from this hotkey's collateral happened.
- REVERTED: the same with status 0: mined and refused by the contract (nothing slashed), its nonce spent, so it can
  never be mined again.
- REPLACED: positive proof that another transaction took its nonce: the finalized block in which the owner's nonce
  passed it, read whole, holds a different transaction from the owner with that nonce. Looked for only within
  STANDARD_MINER_BURN_PROOF_WINDOW_BLOCKS of its signing, where a pruned node still holds the state; past that it stays
  PENDING for an operator.
- PENDING: anything else, a node error included. The absence of a transaction or receipt is never read as proof: a
  pruned node, or one whose transaction index lags, does not serve one that was mined.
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
NEVER = "never"  # the manager's verdict on REVERTED or REPLACED: it can never be mined


def _web3(collateral_manager) -> Web3:
    return Web3(Web3.HTTPProvider(collateral_manager.evm_endpoint))


def _hex(value) -> str:
    return value.lower() if isinstance(value, str) else Web3.to_hex(value).lower()


def theta_to_rao(theta: float) -> int:
    return int(round(theta * 10 ** 9))


def sign_slash(collateral_manager, hotkey: str, amount_rao: int, owner_address: str, owner_private_key: str,
               web3: Optional[Any] = None) -> dict:
    """The slash of amount_rao from hotkey's collateral, signed and not sent: {tx_hash, raw_tx, nonce, amount_rao,
    signed_block}. signed_block is read before the nonce, so the owner's nonce at that block is at most this one's.
    Building it estimates its gas, which simulates it: a slash the contract would refuse (a balance too low) raises
    here, before anything exists to be sent."""
    web3 = web3 or _web3(collateral_manager)
    contract = web3.eth.contract(collateral_manager.program_address, abi=collateral_manager.abi)
    signed_block = int(web3.eth.block_number)
    nonce = web3.eth.get_transaction_count(owner_address, block_identifier="pending")
    fields = {"chainId": collateral_manager.network.evm_chain_id, "from": owner_address, "nonce": nonce}
    # It is sent unchanged on every retry and never re-priced, and while it is unmined every later owner transaction
    # waits behind its nonce: its fee cap leaves room for the base fee to rise. Only the base fee and the tip are paid,
    # never the cap
    base_fee = web3.eth.get_block("latest").get("baseFeePerGas")
    if base_fee is not None:
        tip = int(web3.eth.max_priority_fee)
        fields.update(maxPriorityFeePerGas=tip,
                      maxFeePerGas=tip + int(base_fee) * ValiConfig.STANDARD_MINER_BURN_BASE_FEE_HEADROOM)
    tx = contract.functions.slash(ss58_to_h160(hotkey), int(amount_rao)).build_transaction(fields)
    signed = web3.eth.account.sign_transaction(tx, private_key=owner_private_key)
    return {"tx_hash": Web3.to_hex(signed.hash), "raw_tx": Web3.to_hex(signed.raw_transaction), "nonce": int(nonce),
            "amount_rao": int(amount_rao), "signed_block": signed_block}


def send(collateral_manager, burn: dict, web3: Optional[Any] = None) -> None:
    """Sends the signed slash. Sending it again is harmless: the chain refuses a transaction it knows or whose nonce is
    used. A refusal or an unreachable node is only logged; the outcome is read from the chain."""
    try:
        (web3 or _web3(collateral_manager)).eth.send_raw_transaction(HexBytes(burn["raw_tx"]))
    except Exception as e:
        logger.info(f"Opening burn {burn['tx_hash']} not accepted by the node ({e}); its outcome is read on chain")


def _replaced(web3, burn: dict, owner_address: str, finalized: int) -> bool:
    """Whether the finalized block in which the owner's nonce passed this burn's holds another transaction with its
    nonce. Called once the nonce is used by the finalized block; False whenever that cannot be shown."""
    low = burn.get("signed_block")
    if low is None or finalized - low > ValiConfig.STANDARD_MINER_BURN_PROOF_WINDOW_BLOCKS:
        return False
    nonce = burn["nonce"]

    def used_by(block: int) -> bool:
        return web3.eth.get_transaction_count(owner_address, block_identifier=block) > nonce

    high = finalized
    if used_by(low) or not used_by(high):
        return False
    while high - low > 1:  # used_by(low) is False, used_by(high) is True
        middle = (low + high) // 2
        if used_by(middle):
            high = middle
        else:
            low = middle
    block = web3.eth.get_block(high, full_transactions=True)
    for tx in block["transactions"]:
        if str(tx["from"]).lower() == owner_address.lower() and int(tx["nonce"]) == nonce:
            return _hex(tx["hash"]) != burn["tx_hash"].lower()
    return False


def outcome(collateral_manager, burn: dict, owner_address: str, web3: Optional[Any] = None) -> str:
    """LANDED, REVERTED, REPLACED or PENDING (see the module docstring)."""
    try:
        web3 = web3 or _web3(collateral_manager)
        finalized = int(web3.eth.get_block("finalized")["number"])
        try:
            receipt = web3.eth.get_transaction_receipt(burn["tx_hash"])
        except TransactionNotFound:
            receipt = None
        if receipt is not None:
            number = int(receipt["blockNumber"])
            if number > finalized or _hex(web3.eth.get_block(number)["hash"]) != _hex(receipt["blockHash"]):
                return PENDING
            return LANDED if int(receipt["status"]) == 1 else REVERTED
        if web3.eth.get_transaction_count(owner_address, block_identifier=finalized) <= burn["nonce"]:
            return PENDING
        return REPLACED if _replaced(web3, burn, owner_address, finalized) else PENDING
    except Exception as e:
        logger.warning(f"Opening burn {burn.get('tx_hash')}: outcome unknown ({e})")
        return PENDING
