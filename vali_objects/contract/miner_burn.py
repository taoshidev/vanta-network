"""
A standard account's opening burn, made by the miner. From the burn start on an account opens on burned theta, which
the miner either deposits for the mothership to burn out of the collateral contract (vanta-cli, opening_burn.py), or
burns itself and sends with its signed opening: this module reads the second kind. The miner (or a terminal or
permissionless entity miner on its behalf) burns on the hotkey it opens and on this subnet, one of two ways:
- as a substrate extrinsic signed by its coldkey (`SubtensorModule.add_stake_burn`, which buys the theta with TAO and
  burns it, or `burn_alpha` on theta already staked; either may sit in a `utility.batch_all`, for example with the
  registration), sent as `burn_extrinsics` (the extrinsic hashes, signed with the opening, so the opening can be signed
  before the burn is submitted) with `burn_blocks` (where each landed);
- from an EVM wallet through the staking precompile at 0x0000000000000000000000000000000000000805
  (`burnAlpha(bytes32 hotkey, uint256 amount, uint256 netuid)` or `addStakeBurn(bytes32 hotkey, uint16 netuid, uint64
  tao, bool, uint64)`), sent as `burn_tx_hashes`.
The mothership only reads the burns from the chain: it signs and sends nothing, and takes no collateral lock.

A burn counts when:
- it sits in a finalized block (for an EVM transaction, its status-1 receipt's block, whose hash must match), at or
  after the standard miner cutoff block, so no burn from before the standard accounts counts;
- the `AlphaBurned` events of its extrinsic (for an EVM transaction, the one holding its `Ethereum.Executed` event) are
  on the opening hotkey and this subnet. Their amounts are what was burned: the chain burns "up to" the amount asked,
  so the call proves nothing. A registration fee emits no `AlphaBurned`, so a registration never counts, and an
  extrinsic that also minted Gamma credits (`GammaMinted`: `mint_gamma_with_stake` burns through the same path and pays
  the burner back in credits) does not count.
A burn on another hotkey or subnet counts for nothing, so a burn seen on chain cannot be claimed by another miner, and
a hotkey opens one account for good, so a burn opens at most one. One extrinsic counts once however it is named (an EVM
transaction is also an extrinsic of its block, with a substrate hash of its own).

Burns are read on the validator's own node (--collateral.chain_endpoint) while it is healthy, else, or when it cannot
serve them, on an archive node (ValiConfig.STANDARD_MINER_BURN_READ_ENDPOINTS): a pruning node keeps a block's state
(its events, an EVM receipt) for under an hour, and serves an empty list or no receipt rather than an error once it is
gone, so every extrinsic named must show its ExtrinsicSuccess or ExtrinsicFailed event, or the read is a node error to
retry, never "nothing burned".
"""
import hashlib
import re
import threading
import time
from typing import Any, Iterable, Optional

from web3 import Web3
from web3.exceptions import TransactionNotFound

from shared_objects.log import logger

_TX_HASH = re.compile(r"^0x[0-9a-f]{64}$")


class BurnRejected(ValueError):
    """A burn that does not count, or not yet, with the reason for the miner. retry: whether the same request may pass
    later (not final yet, not on chain yet, a locator to correct, a read that failed), rather than never. not_final: the
    burn was found in a block not finalized yet, which any node says alike."""

    def __init__(self, message: str, retry: bool = False, not_final: bool = False):
        super().__init__(message)
        self.retry = retry
        self.not_final = not_final


def normalize_tx_hash(value) -> Optional[str]:
    """The transaction hash as 0x and 64 lowercase hex digits, or None when it is not one."""
    if not isinstance(value, str):
        return None
    value = value.strip().lower()
    if not value.startswith("0x"):
        value = "0x" + value
    return value if _TX_HASH.match(value) else None


# One chain call gives up after this long, and the reads of one opening start no call after READ_DEADLINE_S, so an
# opening's reads take at most about READ_DEADLINE_S + READ_TIMEOUT_S on a slow node
READ_TIMEOUT_S = 8.0
READ_DEADLINE_S = 20.0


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


def extrinsic_hash(raw_hex: str) -> str:
    """The hash of an extrinsic as the chain returns it in a block (SCALE bytes, length prefix included)."""
    return "0x" + hashlib.blake2b(bytes.fromhex(raw_hex[2:] if raw_hex.startswith("0x") else raw_hex),
                                  digest_size=32).hexdigest()


def is_rate_limited(error: BaseException) -> bool:
    """Whether the error, or one it was raised from, is the node refusing for the rate of requests (HTTP 429)."""
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        response = getattr(error, "response", None)
        status = getattr(response, "status_code", None) or getattr(error, "status_code", None)
        text = str(error).lower()
        if status == 429 or "429" in text or "too many requests" in text:
            return True
        error = error.__cause__ or error.__context__
    return False


class VerifiedBurns:
    """The burns already read as counting, by (burn hash, block hash, hotkey, netuid, cutoff block): a burn in a
    finalized block never changes, so an opening sent again reads only the burns it has not read yet. Holds at most
    max_entries, dropping the oldest first. Thread-safe."""

    def __init__(self, max_entries: int = 10_000):
        self.max_entries = max_entries
        self._burns: dict = {}
        self._lock = threading.Lock()

    def get(self, key: tuple) -> Optional[tuple]:
        with self._lock:
            return self._burns.get(key)

    def put(self, key: tuple, burn: tuple) -> None:
        with self._lock:
            self._burns[key] = burn
            while len(self._burns) > self.max_entries:
                self._burns.pop(next(iter(self._burns)))


class _Reads:
    """The chain reads of one opening: no call starts past the deadline, and the finalized head is read once."""

    def __init__(self, web3: Any, substrate: Any, deadline_s: float):
        self.web3, self.substrate = web3, substrate
        self.deadline = time.monotonic() + deadline_s
        self._finalized, self._evm_finalized = None, None

    def check(self):
        if time.monotonic() > self.deadline:
            raise TimeoutError("the burns took too long to read")

    def rpc(self, method: str, params: list):
        self.check()
        return self.substrate.rpc_request(method, params).get("result")

    def events(self, block_hash: str, index: int, burn: str) -> list:
        """The events of one extrinsic of a block, which must include its ExtrinsicSuccess or ExtrinsicFailed: a node
        that no longer holds the block's state answers with no events at all."""
        self.check()
        events = [ev for ev in self.substrate.get_events(block_hash) if ev.get("extrinsic_idx") == index]
        if not any(_event(ev)[:2] in (("System", "ExtrinsicSuccess"), ("System", "ExtrinsicFailed")) for ev in events):
            raise RuntimeError(f"the node served no events for the extrinsic of {burn} in block {block_hash}")
        return events

    def finalized(self) -> int:
        if self._finalized is None:
            self._finalized = int(self.rpc("chain_getHeader", [self.rpc("chain_getFinalizedHead", [])])["number"], 16)
        return self._finalized

    def evm_finalized(self) -> int:
        if self._evm_finalized is None:
            self.check()
            self._evm_finalized = int(self.web3.eth.get_block("finalized")["number"])
        return self._evm_finalized


def _attributes(attributes) -> tuple:
    """(hotkey, amount, netuid) of an AlphaBurned event, its fields in order (coldkey, hotkey, amount, netuid) or by
    name."""
    if isinstance(attributes, dict):
        return attributes["hotkey"], attributes["amount"], attributes["netuid"]
    _coldkey, hotkey, amount, netuid = attributes
    return hotkey, amount, netuid


def _counted(events: list, burn: str, hotkey: str, netuid: int) -> int:
    """The alpha in rao the events of one extrinsic burned on hotkey and netuid, or BurnRejected."""
    if any(_event(ev)[:2] == ("System", "ExtrinsicFailed") for ev in events):
        raise BurnRejected(f"The burn {burn} failed on chain: nothing was burned")
    if any(_event(ev)[:2] == ("SubtensorModule", "GammaMinted") for ev in events):
        raise BurnRejected(f"The burn {burn} minted Gamma credits and cannot open an account: burn with burn_alpha or "
                           f"add_stake_burn")
    burned = 0
    for ev in events:
        module, name, attributes = _event(ev)
        if (module, name) != ("SubtensorModule", "AlphaBurned"):
            continue
        burn_hotkey, amount, burn_netuid = _attributes(attributes)
        if burn_hotkey == hotkey and int(burn_netuid) == int(netuid):
            burned += int(amount)
    if burned <= 0:
        raise BurnRejected(f"The burn {burn} burned no theta on hotkey {hotkey} on subnet {netuid}: burn on the hotkey "
                           f"that opens the account")
    return burned


def _not_before(burn: str, number: int, min_block: Optional[int]):
    if min_block is not None and number < min_block:
        raise BurnRejected(f"The burn {burn} was made before standard accounts opened (block {min_block}) and cannot "
                           f"open one")


def read_burn(tx_hash: str, hotkey: str, netuid: int, reads: _Reads,
              min_block: Optional[int] = None) -> tuple[int, int, int]:
    """(block, extrinsic index, alpha burned in rao) of one EVM burn transaction on hotkey and netuid, at or after
    min_block when given, or BurnRejected."""
    reads.check()
    try:
        receipt = reads.web3.eth.get_transaction_receipt(tx_hash)
    except TransactionNotFound:
        raise BurnRejected(f"The burn {tx_hash} is not on chain (yet); send the request again once it is mined",
                           retry=True)
    if int(receipt["status"]) != 1:
        raise BurnRejected(f"The burn {tx_hash} failed on chain: nothing was burned")
    number = int(receipt["blockNumber"])
    _not_before(tx_hash, number, min_block)
    if number > reads.evm_finalized():
        raise BurnRejected(f"The burn {tx_hash} is not final yet; send the request again in a minute (nothing more is "
                           f"burned)", retry=True, not_final=True)
    reads.check()
    if _hex(reads.web3.eth.get_block(number)["hash"]) != _hex(receipt["blockHash"]):
        raise BurnRejected(f"The burn {tx_hash} is not on the finalized chain", retry=True)
    block_hash = reads.rpc("chain_getBlockHash", [number])
    if not block_hash:
        raise RuntimeError(f"the node has no block {number} yet")
    reads.check()
    executed = [ev.get("extrinsic_idx") for ev in reads.substrate.get_events(block_hash)
                if _event(ev)[:2] == ("Ethereum", "Executed") and isinstance(_event(ev)[2], dict)
                and _hex(_event(ev)[2].get("transaction_hash", "")) == tx_hash]
    if not executed:
        # A finalized receipt with no event in its block is a node that does not serve it, not proof
        raise RuntimeError(f"block {number} holds no Ethereum.Executed event for {tx_hash}")
    index = executed[0]
    return number, index, _counted(reads.events(block_hash, index, tx_hash), tx_hash, hotkey, netuid)


def read_extrinsic_burn(ext_hash: str, block_hash: str, hotkey: str, netuid: int, reads: _Reads,
                        min_block: Optional[int] = None) -> tuple[int, int, int]:
    """(block, extrinsic index, alpha burned in rao) of one substrate burn extrinsic in block_hash on hotkey and netuid,
    at or after min_block when given, or BurnRejected."""
    block = reads.rpc("chain_getBlock", [block_hash])
    if not block:
        raise BurnRejected(f"The block {block_hash} of the burn {ext_hash} is not on chain (yet); send the request "
                           f"again once the burn is in a block", retry=True)
    number = int(block["block"]["header"]["number"], 16)
    _not_before(ext_hash, number, min_block)
    if number > reads.finalized():
        raise BurnRejected(f"The burn {ext_hash} is not final yet; send the request again in a minute (nothing more is "
                           f"burned)", retry=True, not_final=True)
    if _hex(reads.rpc("chain_getBlockHash", [number]) or "") != block_hash:
        raise BurnRejected(f"The block {block_hash} is not on the finalized chain; send the block the burn {ext_hash} "
                           f"landed in", retry=True)
    index = next((i for i, raw in enumerate(block["block"]["extrinsics"]) if extrinsic_hash(raw) == ext_hash), None)
    if index is None:
        raise BurnRejected(f"The burn {ext_hash} is not in block {block_hash}; send the block it landed in",
                           retry=True)
    return number, index, _counted(reads.events(block_hash, index, ext_hash), ext_hash, hotkey, netuid)


def read_burns(hotkey: str, netuid: int, web3: Any, substrate: Any, tx_hashes: Iterable[str] = (),
               extrinsics: Iterable[tuple[str, str]] = (), min_block: Optional[int] = None,
               deadline_s: float = READ_DEADLINE_S, verified: Optional[VerifiedBurns] = None) -> int:
    """The alpha in rao burned on hotkey and netuid by the given EVM transactions and substrate extrinsics
    ((extrinsic hash, block hash) pairs), every one of which must count, each extrinsic once, or BurnRejected. A burn
    that cannot be read (a node error, or reads past deadline_s) is BurnRejected with a request to try again, whose
    __cause__ is the error. verified: burns already read as counting, taken without a chain read, and every burn read
    as counting is added to it."""
    reads = _Reads(web3, substrate, deadline_s)
    burns = [(tx_hash, None) for tx_hash in tx_hashes] + list(extrinsics)
    total, seen = 0, set()
    for burn_hash, block_hash in burns:
        key = (burn_hash, block_hash, hotkey, netuid, min_block)
        known = verified.get(key) if verified is not None else None
        try:
            if known is not None:
                number, index, burned = known
            elif block_hash is None:
                number, index, burned = read_burn(burn_hash, hotkey, netuid, reads, min_block)
            else:
                number, index, burned = read_extrinsic_burn(burn_hash, block_hash, hotkey, netuid, reads, min_block)
        except BurnRejected:
            raise
        except Exception as e:
            logger.warning(f"The burn {burn_hash} for {hotkey} could not be read: {e}")
            raise BurnRejected(f"The burn {burn_hash} could not be read from the chain; send the request again shortly "
                               f"(nothing more is burned)", retry=True) from e
        if (number, index) in seen:
            raise BurnRejected(f"The burn {burn_hash} is named twice (an EVM transaction and its extrinsic are one "
                               f"burn): name each burn once")
        seen.add((number, index))
        if verified is not None and known is None:
            verified.put(key, (number, index, burned))
        total += burned
    return total
