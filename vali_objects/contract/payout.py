"""
The collateral SDK's manager with a withdraw that settles its payout from the finalized chain. A withdrawal takes the
amount off the hotkey's balance in the contract, then transfers it from the vault to the miner's coldkey. The transfer
is signed to expire after PAYOUT_PERIOD_BLOCKS, so when its success is not reported the chain still gives its outcome:

- it is in a finalized block and succeeded: the withdrawal is paid.
- it failed there, or none of the blocks it could be in holds it: the amount goes back to the balance.
- the chain could not be read for PAYOUT_CONFIRM_S: PayoutUnconfirmedError. Nothing goes back, and an operator settles
  it.

The SDK also raises for a contract call that is mined but whose receipt it did not see; the balance tells which it was.
The contract's withdraw and deposit are each signed once, and every retry sends that same transaction.
"""
import time
from typing import Optional

from bittensor.utils import is_valid_ss58_address
from bittensor.utils.balance import Balance
from collateral_sdk import CollateralManager as SdkCollateralManager, Network
from collateral_sdk.errors import CriticalError, EVMError, SubtensorError
from collateral_sdk.utils import ss58_to_h160
from web3 import Web3

from shared_objects.log import logger
from vali_objects.contract import miner_burn
from vali_objects.vali_config import ValiConfig

# Blocks from the finalized one the transfer is signed on until it can no longer be included (about 3 minutes)
PAYOUT_PERIOD_BLOCKS = 16
# How long, and how often, the chain is read for a transfer: past its expiry and the finality lag (about 4 minutes)
PAYOUT_CONFIRM_S = 300.0
PAYOUT_POLL_S = 12.0
# How many times, PAYOUT_POLL_S apart, the balance is read for a contract call whose receipt was not seen
BALANCE_READS = 5


class PayoutUnconfirmedError(CriticalError):
    """The transfer was sent and the chain could not be read for its outcome: the amount is off the balance, and may or
    may not have been paid."""


class CollateralManager(SdkCollateralManager):

    def withdraw(self, amount: int, source_coldkey: str, source_hotkey: str, vault_stake: str, vault_wallet,
                 owner_address: str, owner_private_key: str, wallet_password: Optional[str] = None,
                 max_backoff: float = 30.0, max_retries: int = 3) -> Balance:
        """As the SDK's, amount in rao. Raises PayoutUnconfirmedError when the outcome is not known; after any other
        error but a CriticalError nothing was paid and the balance is what it was."""
        if amount <= 0:
            raise ValueError(f"Amount must be greater than zero: {amount}")
        for address in (source_coldkey, source_hotkey, vault_stake):
            if not is_valid_ss58_address(address):
                raise ValueError(f"Invalid SS58 address: {address}")
        balance = self.balance_of(source_hotkey)
        if amount > balance:
            raise ValueError(f"Insufficient balance: {balance} rao, requested: {amount} rao")

        try:
            self.force_withdraw(address=source_hotkey, amount=amount, owner_address=owner_address,
                                owner_private_key=owner_private_key, max_backoff=max_backoff, max_retries=max_retries)
        except EVMError as e:
            taken = self._balance_moved(source_hotkey, balance, balance - amount)
            if taken is None:
                raise CriticalError(f"Taking {amount} rao off the balance raised ({e}), and the balance does not tell "
                                    f"whether it is off it; nothing was paid") from e
            if not taken:
                raise
            logger.warning(f"Taking {amount} rao off the balance of {source_hotkey} raised ({e}), but it is off it; "
                           f"going on with the payout")
        try:
            self._pay(amount, source_coldkey, vault_stake, vault_wallet, wallet_password)
        except PayoutUnconfirmedError:
            raise
        except Exception as e:
            try:
                self.force_deposit(address=source_hotkey, amount=amount, owner_address=owner_address,
                                   owner_private_key=owner_private_key)
            except Exception as revert_error:
                if not (isinstance(revert_error, EVMError)
                        and self._balance_moved(source_hotkey, balance - amount, balance)):
                    raise CriticalError(f"Failed to put {amount} rao back on the balance after its transfer failed "
                                        f"({e}): {revert_error}") from revert_error
            raise SubtensorError(f"Failed to transfer the stake to the destination wallet: {e}") from e
        return Balance.from_rao(amount, netuid=self.network.netuid)

    def force_withdraw(self, address: str, amount: int, owner_address: str, owner_private_key: str,
                       max_backoff: float = 30.0, max_retries: int = 3) -> None:
        """As the SDK's, signed once: at most one of its sends can be mined."""
        self._send_signed_once(lambda contract: contract.functions.withdraw(ss58_to_h160(address), amount), address,
                               f"withdraw {amount} rao from {address}", owner_address, owner_private_key,
                               max_backoff, max_retries)

    def force_deposit(self, address: str, amount: int, owner_address: str, owner_private_key: str,
                      max_backoff: float = 30.0, max_retries: int = 3) -> None:
        """As the SDK's, signed once: at most one of its sends can be mined."""
        self._send_signed_once(lambda contract: contract.functions.deposit(ss58_to_h160(address), amount), address,
                               f"deposit {amount} rao to {address}", owner_address, owner_private_key,
                               max_backoff, max_retries)

    def _send_signed_once(self, build, address: str, action: str, owner_address: str, owner_private_key: str,
                          max_backoff: float, max_retries: int) -> None:
        """Sign the contract call once with the owner's next nonce and send that same transaction up to max_retries
        times, waiting for its receipt after each send. Raises EVMError when no receipt shows it succeeded."""
        if not is_valid_ss58_address(address):
            raise ValueError(f"Invalid SS58 address: {address}")
        try:
            web3 = Web3(Web3.HTTPProvider(self.evm_endpoint))
            contract = web3.eth.contract(self.program_address, abi=self.abi)
            tx = build(contract).build_transaction({
                "chainId": self.network.evm_chain_id,
                "from": owner_address,
                "nonce": web3.eth.get_transaction_count(owner_address, block_identifier="pending"),
            })
            signed = web3.eth.account.sign_transaction(tx, private_key=owner_private_key)
        except Exception as e:
            raise EVMError(f"Failed to sign the contract call to {action}: {e}") from e
        tx_hash = signed.hash
        receipt, last_error = None, None
        for attempt in range(max_retries):
            if attempt:
                time.sleep(min(2 ** (attempt - 1), max_backoff))
            try:
                web3.eth.send_raw_transaction(signed.raw_transaction)
            except Exception as e:  # a send after the first may be refused as already known or mined
                last_error = e
            try:
                receipt = web3.eth.wait_for_transaction_receipt(tx_hash)
                break
            except Exception as e:
                last_error = e
        if receipt is None:
            try:
                receipt = web3.eth.get_transaction_receipt(tx_hash)
            except Exception:
                receipt = None
        if receipt is None:
            raise EVMError(f"Failed to {action} (transaction {tx_hash.hex()}): {last_error}") from last_error
        if receipt["status"] != 1:
            raise EVMError(f"The contract call to {action} failed (transaction {tx_hash.hex()})")

    def _balance_moved(self, hotkey: str, before: int, after: int) -> Optional[bool]:
        """Whether a contract call whose receipt was not seen moved the balance from before to after: read for about a
        minute, as it may still be mined. None when the balance could not be read, or is neither."""
        moved = None
        for attempt in range(BALANCE_READS):
            if attempt:
                time.sleep(PAYOUT_POLL_S)
            try:
                moved = {before: False, after: True}.get(self.balance_of(hotkey))
            except Exception as e:
                moved = None
                logger.warning(f"Could not read the balance of {hotkey}: {e}")
            if moved:
                break
        return moved

    def _pay(self, amount: int, coldkey: str, vault_stake: str, vault_wallet, wallet_password: Optional[str]) -> None:
        """Transfer amount rao of the vault's stake to the coldkey. Raises PayoutUnconfirmedError when the outcome is
        not known, and any other error only when the transfer did not go through and no longer can."""
        substrate = self.subtensor_api.inner_subtensor.substrate
        netuid = self.network.netuid
        staked = self.subtensor_api.staking.get_stake(coldkey_ss58=vault_wallet.coldkeypub.ss58_address,
                                                      hotkey_ss58=vault_stake, netuid=netuid)
        if amount > staked.rao:
            raise ValueError(f"Insufficient vault stake: {staked.rao} rao, requested: {amount} rao")
        call = substrate.compose_call(
            call_module="SubtensorModule",
            call_function="transfer_stake",
            call_params={"destination_coldkey": coldkey, "hotkey": vault_stake, "origin_netuid": netuid,
                         "destination_netuid": netuid, "alpha_amount": amount},
        )
        signed_on = substrate.get_block_number(substrate.get_chain_finalised_head())
        extrinsic = substrate.create_signed_extrinsic(
            call=call,
            keypair=vault_wallet.get_coldkey(wallet_password) if wallet_password else vault_wallet.coldkey,
            era={"period": PAYOUT_PERIOD_BLOCKS, "current": signed_on},
        )
        ext_hash = miner_burn.extrinsic_hash(str(extrinsic.data))
        last_block = signed_on + PAYOUT_PERIOD_BLOCKS
        payout = f"transfer of {amount} rao to {coldkey} (extrinsic {ext_hash}, blocks {signed_on + 1} to {last_block})"
        logger.info(f"Sending the {payout}")
        try:
            receipt = substrate.submit_extrinsic(extrinsic, wait_for_inclusion=True)
            if receipt.is_success:
                return
            error = receipt.error_message or "no result reported"
        except Exception as e:
            error = e
        logger.warning(f"The {payout} did not report success ({error}); reading its outcome from the finalized chain")
        landed = self._landed(ext_hash, signed_on + 1, last_block, substrate.url)
        if landed is None:
            raise PayoutUnconfirmedError(f"The {payout} was sent, but whether it went through could not be read from "
                                         f"the chain; it is settled by hand, and the amount stays off the balance "
                                         f"until then")
        if not landed:
            raise RuntimeError(error)
        logger.info(f"The {payout} went through")

    def _landed(self, ext_hash: str, first_block: int, last_block: int, url: str) -> Optional[bool]:
        """Whether the transfer succeeded, from the finalized blocks it could be in: False when it failed or none of
        them holds it, None when they could not all be read within PAYOUT_CONFIRM_S. Read on connections of their own,
        in turn from the node it was sent to and the archive node."""
        urls = (url, ValiConfig.STANDARD_MINER_BURN_READ_ENDPOINTS[self.network is Network.TESTNET][0])
        deadline = time.monotonic() + PAYOUT_CONFIRM_S
        block, attempt = first_block, 0
        while True:
            node = urls[attempt % len(urls)]
            try:
                substrate = miner_burn.connect_substrate(node)
                try:
                    finalized = substrate.get_block_number(substrate.get_chain_finalised_head())
                    while block <= min(finalized, last_block):
                        succeeded = _succeeded(substrate, ext_hash, block)
                        if succeeded is not None:
                            return succeeded
                        block += 1
                finally:
                    substrate.close()
            except Exception as e:
                logger.warning(f"Could not read block {block} from {node} for the extrinsic {ext_hash}: {e}")
            if block > last_block:
                return False
            if time.monotonic() >= deadline:
                return None
            attempt += 1
            time.sleep(PAYOUT_POLL_S)


def _succeeded(substrate, ext_hash: str, block: int) -> Optional[bool]:
    """Whether the extrinsic succeeded in this finalized block, or None when the block does not hold it."""
    block_hash = substrate.rpc_request("chain_getBlockHash", [block])["result"]
    if block_hash is None:  # it would be given the newest block in its place
        raise RuntimeError(f"the node does not have block {block}")
    extrinsics = substrate.rpc_request("chain_getBlock", [block_hash])["result"]["block"]["extrinsics"]
    index = next((i for i, raw in enumerate(extrinsics) if miner_burn.extrinsic_hash(raw) == ext_hash), None)
    if index is None:
        return None
    results = [ev["event"]["event_id"] for ev in substrate.get_events(block_hash)
               if ev.get("extrinsic_idx") == index and ev["event"]["module_id"] == "System"]
    if "ExtrinsicFailed" in results:
        return False
    if "ExtrinsicSuccess" in results:
        return True
    raise RuntimeError(f"the node served no events for the extrinsic in block {block}")
