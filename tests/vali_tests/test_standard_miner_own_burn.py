"""
A standard account opened on a burn the miner made itself (vali_objects/contract/miner_burn.py): the miner, or a
terminal or permissionless entity miner on its behalf, burns theta on the hotkey it opens, with its coldkey (a substrate
extrinsic, sent as burn_extrinsics with burn_blocks) or from an EVM wallet through the staking precompile (sent as
burn_tx_hashes), with the coldkey-signed opening. The mothership reads the burn from the chain (a finalized block, then
the AlphaBurned events of that extrinsic on that hotkey and subnet) and opens on it, signing and sending nothing. The
deposit route (vanta-cli, the mothership burning out of the collateral contract) is unchanged and tested in
test_standard_miner_burned_collateral.py. The chain is faked at the web3 and substrate reads.
"""
import json
import threading
import time
import unittest
import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock, create_autospec, patch

from bittensor_wallet import Keypair
from flask import Flask
from web3.exceptions import TransactionNotFound

from tests.vali_tests.base_objects.test_base import TestBase
from tests.vali_tests.test_standard_miner_burned_collateral import (HOTKEY, LOCKED, NOW_MS, PRICE, bare_contract_manager,
                                                                    burned, record)
from tests.vali_tests.test_standard_miner_open_endpoint import NO_BURN_NO_REFERRAL, _client, _quote_client
from time_util.time_util import TimeUtil
from vali_objects.contract import miner_burn, opening_burn, validator_contract_manager
from vali_objects.contract.contract_client import ContractClient
from vali_objects.enums.elimination_reason_enum import EliminationReason
from vali_objects.enums.opening_refusal_code_enum import OpeningRefusalCode
from vali_objects.enums.standard_account_status_enum import StandardAccountStatus
from vali_objects.contract.validator_contract_manager import NotInMetagraph
from vali_objects.miner_account.standard_miner import OpeningRejected, StandardMinerAccount, open_account
from vali_objects.vali_config import ValiConfig
from vanta_api import validator_rest_server

NETUID = 8
CUTOFF = ValiConfig.standard_miner_cutoff_block(False)
BLOCK = CUTOFF + 200_000
RAO = 10 ** 9
COLDKEY_ACCOUNT = "5HZ2P3CGAxvGffCGsHhmy22ugSuwRjzuoSjaSK3cegXccnn9"  # whoever burned; never checked
OTHER_HOTKEY = "another_hotkey"
MINUTE_MS = 60_000


def tx(n: int) -> str:
    return "0x" + f"{n:064x}"


def block_hash(number: int, fork: bool = False) -> str:
    return "0x" + f"{number + (1 << 40 if fork else 0):064x}"


def raw_extrinsic(n: int) -> str:
    """A signed extrinsic as a block holds it (any bytes will do: only its hash is matched)."""
    return "0x" + f"{n:080x}"


def ext(n: int) -> str:
    return miner_burn.extrinsic_hash(raw_extrinsic(n))


def executed(index: int, tx_hash: str) -> dict:
    """An Ethereum.Executed event as the chain returns it (attributes a dict)."""
    return {"phase": {"ApplyExtrinsic": index}, "extrinsic_idx": index,
            "event": {"module_id": "Ethereum", "event_id": "Executed",
                      "attributes": {"from": "0x11c406ea8d72925a9f6fd6a7d08711f0ac626c68",
                                     "to": "0x0000000000000000000000000000000000000805",
                                     "transaction_hash": tx_hash, "exit_reason": {"Succeed": "Returned"},
                                     "extra_data": "0x"}}}


def alpha_burned(index: int, rao: int, hotkey: str = HOTKEY, netuid: int = NETUID, named: bool = False) -> dict:
    """A SubtensorModule.AlphaBurned event as the chain returns it (attributes a tuple; named, a dict)."""
    attributes = ({"coldkey": COLDKEY_ACCOUNT, "hotkey": hotkey, "amount": rao, "netuid": netuid} if named
                  else (COLDKEY_ACCOUNT, hotkey, rao, netuid))
    return {"phase": {"ApplyExtrinsic": index}, "extrinsic_idx": index,
            "event": {"module_id": "SubtensorModule", "event_id": "AlphaBurned", "attributes": attributes}}


def system(index: int, name: str) -> dict:
    return {"phase": {"ApplyExtrinsic": index}, "extrinsic_idx": index,
            "event": {"module_id": "System", "event_id": name, "attributes": {}}}


class FakeChain:
    """The web3 and substrate reads of a few blocks: receipts, blocks with their extrinsics, events, the finalized
    head. A block's canonical hash is block_hash(number); a forked one's, block_hash(number, fork=True)."""

    def __init__(self, finalized: int = BLOCK + 10):
        self.receipts, self.events, self.extrinsics, self.finalized = {}, {}, {}, finalized
        self.forked = set()  # blocks whose receipt names the forked hash
        self.calls = []
        self.eth = SimpleNamespace(get_transaction_receipt=self._receipt, get_block=self._block)

    def burn(self, tx_hash: str, *events, block: int = BLOCK, index: int = 3, status: int = 1):
        """An EVM burn transaction."""
        self.receipts[tx_hash] = {"status": status, "blockNumber": block,
                                  "blockHash": block_hash(block, fork=block in self.forked)}
        self.events.setdefault(block, []).extend([executed(index, tx_hash), *events, system(index, "ExtrinsicSuccess")])

    def extrinsic(self, n: int, *events, block: int = BLOCK, index: int = 2, failed: bool = False) -> str:
        """A substrate extrinsic at index of block, with its events; returns its hash."""
        extrinsics = self.extrinsics.setdefault(block, [])
        while len(extrinsics) <= index:
            extrinsics.append(raw_extrinsic(10 ** 12 + block * 100 + len(extrinsics)))  # the block's other extrinsics
        extrinsics[index] = raw_extrinsic(n)
        self.events.setdefault(block, []).extend(
            [*events, system(index, "ExtrinsicFailed" if failed else "ExtrinsicSuccess")])
        return ext(n)

    # web3
    def _receipt(self, tx_hash):
        if tx_hash not in self.receipts:
            raise TransactionNotFound(tx_hash)
        return self.receipts[tx_hash]

    def _block(self, which):
        if which == "finalized":
            return {"number": self.finalized}
        return {"hash": block_hash(which)}

    # substrate
    @staticmethod
    def _number(hash_):
        number = int(hash_, 16)
        return number - (1 << 40) if number >= 1 << 40 else number

    def rpc_request(self, method, params):
        self.calls.append(method)
        if method == "chain_getFinalizedHead":
            return {"result": block_hash(self.finalized)}
        if method == "chain_getHeader":
            return {"result": {"number": hex(self._number(params[0]))}}
        if method == "chain_getBlockHash":
            return {"result": block_hash(params[0])}
        if method == "chain_getBlock":
            number = self._number(params[0])
            if number not in self.extrinsics and number not in self.events:
                return {"result": None}
            return {"result": {"block": {"header": {"number": hex(number)},
                                         "extrinsics": list(self.extrinsics.get(number, []))}}}
        raise AssertionError(f"unexpected call {method}")

    def get_block_hash(self, number):
        return block_hash(number)

    def get_events(self, hash_):
        return self.events.get(self._number(hash_), [])


class TestReadingAnEvmBurn(unittest.TestCase):

    def setUp(self):
        self.chain = FakeChain()

    def _read(self, *hashes, hotkey=HOTKEY, netuid=NETUID, min_block=CUTOFF):
        return miner_burn.read_burns(hotkey, netuid, self.chain, self.chain, tx_hashes=hashes, min_block=min_block)

    def test_the_alpha_burned_on_the_hotkey_and_subnet_in_the_same_extrinsic_counts(self):
        self.chain.burn(tx(1), alpha_burned(3, 5 * RAO), alpha_burned(3, RAO // 2),
                        alpha_burned(3, 7 * RAO, hotkey=OTHER_HOTKEY), alpha_burned(3, 7 * RAO, netuid=9),
                        alpha_burned(4, 7 * RAO))  # another extrinsic of the block
        self.assertEqual(self._read(tx(1)), 5 * RAO + RAO // 2)
        self.chain.burn(tx(2), alpha_burned(5, 2 * RAO), index=5)
        self.assertEqual(self._read(tx(1), tx(2)), 7 * RAO + RAO // 2)

    def test_one_transaction_burning_on_several_hotkeys_credits_each_only_its_own(self):
        # One wallet (a coldkey's many hotkeys, or a PEM onboarding traders) burns for two hotkeys in one transaction
        self.chain.burn(tx(1), alpha_burned(3, 5 * RAO), alpha_burned(3, 7 * RAO, hotkey=OTHER_HOTKEY))
        self.assertEqual(self._read(tx(1)), 5 * RAO)
        self.assertEqual(self._read(tx(1), hotkey=OTHER_HOTKEY), 7 * RAO)

    def test_a_burn_on_another_hotkey_or_subnet_counts_for_nothing(self):
        self.chain.burn(tx(1), alpha_burned(3, 5 * RAO, hotkey=OTHER_HOTKEY), alpha_burned(3, 5 * RAO, netuid=9))
        with self.assertRaisesRegex(miner_burn.BurnRejected, "burned no theta on hotkey"):
            self._read(tx(1))
        self.assertEqual(self._read(tx(1), hotkey=OTHER_HOTKEY), 5 * RAO)

    def test_a_burn_that_is_missing_failed_or_not_final_is_refused(self):
        with self.assertRaisesRegex(miner_burn.BurnRejected, "not on chain"):
            self._read(tx(1))
        self.chain.burn(tx(1), alpha_burned(3, 5 * RAO), status=0)
        with self.assertRaisesRegex(miner_burn.BurnRejected, "failed on chain"):
            self._read(tx(1))
        self.chain.burn(tx(2), alpha_burned(3, 5 * RAO), block=self.chain.finalized + 1)
        with self.assertRaisesRegex(miner_burn.BurnRejected, "not final yet"):
            self._read(tx(2))
        self.chain.forked.add(BLOCK + 1)  # the receipt's block is not the finalized chain's
        self.chain.burn(tx(3), alpha_burned(3, 5 * RAO), block=BLOCK + 1)
        with self.assertRaisesRegex(miner_burn.BurnRejected, "not on the finalized chain"):
            self._read(tx(3))
        # Every burn must count
        self.chain.burn(tx(4), alpha_burned(3, 5 * RAO), block=BLOCK + 2)
        with self.assertRaisesRegex(miner_burn.BurnRejected, "failed on chain"):
            self._read(tx(4), tx(1))

    def test_a_burn_from_before_the_cutoff_block_is_refused(self):
        self.chain.burn(tx(1), alpha_burned(3, 5 * RAO), block=CUTOFF - 1)
        with self.assertRaisesRegex(miner_burn.BurnRejected, "before standard accounts opened"):
            self._read(tx(1))
        self.chain.burn(tx(2), alpha_burned(3, 5 * RAO), block=CUTOFF)
        self.assertEqual(self._read(tx(2)), 5 * RAO)

    def test_a_node_that_cannot_serve_the_burn_is_a_retry_not_a_refusal(self):
        self.chain.receipts[tx(1)] = {"status": 1, "blockNumber": BLOCK, "blockHash": block_hash(BLOCK)}  # no events
        with self.assertRaisesRegex(miner_burn.BurnRejected, "could not be read") as caught:
            self._read(tx(1))
        self.assertIsNotNone(caught.exception.__cause__)
        self.chain.eth.get_transaction_receipt = MagicMock(side_effect=TimeoutError("read timed out"))
        with self.assertRaisesRegex(miner_burn.BurnRejected, "could not be read") as caught:
            self._read(tx(2))
        self.assertIsNotNone(caught.exception.__cause__)

    def test_a_node_that_no_longer_holds_the_blocks_events_is_a_retry(self):
        # A pruning node answers with no events at all, never with an error
        self.chain.burn(tx(1), alpha_burned(3, 5 * RAO))
        self.chain.events[BLOCK] = [ev for ev in self.chain.events[BLOCK] if ev["event"]["event_id"] == "Executed"]
        with self.assertRaisesRegex(miner_burn.BurnRejected, "could not be read") as caught:
            self._read(tx(1))
        self.assertIn("served no events", str(caught.exception.__cause__))

    def test_transaction_hashes_are_normalized(self):
        lower = tx(0xAB)
        self.assertEqual(miner_burn.normalize_tx_hash(lower.upper().replace("0X", "0x")), lower)
        self.assertEqual(miner_burn.normalize_tx_hash(lower[2:]), lower)
        self.assertEqual(miner_burn.normalize_tx_hash(f" {lower} "), lower)
        for bad in (None, 5, "", "0x12", lower + "0", "0x" + "g" * 64, [lower]):
            with self.subTest(bad=bad):
                self.assertIsNone(miner_burn.normalize_tx_hash(bad))


class TestReadingASubstrateBurn(unittest.TestCase):
    """A burn the coldkey signed as a substrate extrinsic (add_stake_burn, burn_alpha, or either in a batch_all with the
    registration), found in the block it landed in."""

    def setUp(self):
        self.chain = FakeChain()

    def _read(self, *extrinsics, hotkey=HOTKEY, netuid=NETUID, min_block=CUTOFF, deadline_s=30.0):
        return miner_burn.read_burns(hotkey, netuid, None, self.chain, extrinsics=extrinsics, min_block=min_block,
                                     deadline_s=deadline_s)

    def test_the_alpha_burned_on_the_hotkey_and_subnet_by_that_extrinsic_counts(self):
        # A batch_all of the registration and add_stake_burn: the registration fee emits no AlphaBurned
        one = self.chain.extrinsic(1, system(2, "NeuronRegistered"), alpha_burned(2, 5 * RAO),
                                   alpha_burned(2, 7 * RAO, hotkey=OTHER_HOTKEY), alpha_burned(2, 7 * RAO, netuid=9),
                                   alpha_burned(3, 9 * RAO))  # another extrinsic of the block
        self.assertEqual(self._read((one, block_hash(BLOCK))), 5 * RAO)
        two = self.chain.extrinsic(2, alpha_burned(4, 2 * RAO), index=4)
        self.assertEqual(self._read((one, block_hash(BLOCK)), (two, block_hash(BLOCK))), 7 * RAO)
        self.assertEqual(self._read((one, block_hash(BLOCK)), hotkey=OTHER_HOTKEY), 7 * RAO)

    def test_the_extrinsic_must_be_in_the_block_given_on_the_finalized_chain(self):
        one = self.chain.extrinsic(1, alpha_burned(2, 5 * RAO))
        self.chain.extrinsic(9, alpha_burned(2, 5 * RAO), block=BLOCK + 1)
        with self.assertRaisesRegex(miner_burn.BurnRejected, "is not in block"):
            self._read((one, block_hash(BLOCK + 1)))
        with self.assertRaisesRegex(miner_burn.BurnRejected, "not on chain \\(yet\\)"):
            self._read((one, block_hash(BLOCK + 5)))
        with self.assertRaisesRegex(miner_burn.BurnRejected, "is not on the finalized chain"):
            self._read((one, block_hash(BLOCK, fork=True)))
        late = self.chain.extrinsic(3, alpha_burned(2, 5 * RAO), block=self.chain.finalized + 1)
        with self.assertRaisesRegex(miner_burn.BurnRejected, "not final yet"):
            self._read((late, block_hash(self.chain.finalized + 1)))

    def test_a_failed_extrinsic_or_one_burning_elsewhere_is_refused(self):
        failed = self.chain.extrinsic(1, failed=True)
        with self.assertRaisesRegex(miner_burn.BurnRejected, "failed on chain"):
            self._read((failed, block_hash(BLOCK)))
        elsewhere = self.chain.extrinsic(2, alpha_burned(3, 5 * RAO, hotkey=OTHER_HOTKEY), index=3)
        with self.assertRaisesRegex(miner_burn.BurnRejected, "burned no theta on hotkey"):
            self._read((elsewhere, block_hash(BLOCK)))
        early = self.chain.extrinsic(3, alpha_burned(2, 5 * RAO), block=CUTOFF - 1)
        with self.assertRaisesRegex(miner_burn.BurnRejected, "before standard accounts opened"):
            self._read((early, block_hash(CUTOFF - 1)))

    def test_one_burn_counts_once_however_it_is_named(self):
        # An EVM transaction is also an extrinsic of its block, with a substrate hash of its own
        evm = self.chain.extrinsic(7, executed(3, tx(1)), alpha_burned(3, 5 * RAO), index=3)
        self.chain.receipts[tx(1)] = {"status": 1, "blockNumber": BLOCK, "blockHash": block_hash(BLOCK)}
        self.assertEqual(miner_burn.read_burns(HOTKEY, NETUID, self.chain, self.chain, tx_hashes=[tx(1)]), 5 * RAO)
        self.assertEqual(self._read((evm, block_hash(BLOCK))), 5 * RAO)
        with self.assertRaisesRegex(miner_burn.BurnRejected, "is named twice"):
            miner_burn.read_burns(HOTKEY, NETUID, self.chain, self.chain, tx_hashes=[tx(1)],
                                  extrinsics=[(evm, block_hash(BLOCK))])

    def test_a_node_that_no_longer_holds_the_blocks_events_is_a_retry_not_nothing_burned(self):
        one = self.chain.extrinsic(1, alpha_burned(2, 5 * RAO))
        self.chain.events[BLOCK] = []  # pruned: the node serves an empty list
        with self.assertRaisesRegex(miner_burn.BurnRejected, "could not be read") as caught:
            self._read((one, block_hash(BLOCK)))
        self.assertIn("served no events", str(caught.exception.__cause__))

    def test_a_burn_that_minted_gamma_credits_does_not_count(self):
        gamma = {"phase": {"ApplyExtrinsic": 2}, "extrinsic_idx": 2,
                 "event": {"module_id": "SubtensorModule", "event_id": "GammaMinted", "attributes": {}}}
        one = self.chain.extrinsic(1, alpha_burned(2, 5 * RAO), gamma)
        with self.assertRaisesRegex(miner_burn.BurnRejected, "minted Gamma credits"):
            self._read((one, block_hash(BLOCK)))
        # Any other Gamma operation in the batch takes nothing from the burn
        spent = {**gamma, "event": {**gamma["event"], "event_id": "GammaSpent"}}
        two = self.chain.extrinsic(2, alpha_burned(4, 5 * RAO), {**spent, "extrinsic_idx": 4}, index=4)
        self.assertEqual(self._read((two, block_hash(BLOCK))), 5 * RAO)

    def test_event_fields_are_read_by_name_too(self):
        one = self.chain.extrinsic(1, alpha_burned(2, 5 * RAO, named=True), alpha_burned(2, RAO, hotkey=OTHER_HOTKEY,
                                                                                         named=True))
        self.assertEqual(self._read((one, block_hash(BLOCK))), 5 * RAO)

    def test_the_finalized_head_is_read_once_per_opening(self):
        one = self.chain.extrinsic(1, alpha_burned(2, 5 * RAO))
        two = self.chain.extrinsic(2, alpha_burned(4, 2 * RAO), index=4)
        self._read((one, block_hash(BLOCK)), (two, block_hash(BLOCK)))
        self.assertEqual(self.chain.calls.count("chain_getFinalizedHead"), 1)

    def test_reads_past_the_deadline_are_a_retry(self):
        one = self.chain.extrinsic(1, alpha_burned(2, 5 * RAO))
        with self.assertRaisesRegex(miner_burn.BurnRejected, "could not be read") as caught:
            self._read((one, block_hash(BLOCK)), deadline_s=-1.0)
        self.assertIsInstance(caught.exception.__cause__, TimeoutError)


class TestOpeningOnTheMinersBurn(TestBase):
    """open_standard_miner_account with the miner's burns, on the bare manager of the deposit route's tests."""

    def setUp(self):
        super().setUp()
        m = bare_contract_manager()
        m.get_miner_collateral_balance = MagicMock(side_effect=AssertionError("a miner's burn never reads the "
                                                                              "contract"))
        m._standard_miner_opening = MagicMock(side_effect=self._opening)
        m._opening_checks = MagicMock(return_value=None)
        m._challenge_period_client = MagicMock()
        m._challenge_period_client.has_miner.return_value = False
        m._trade_all_markets = MagicMock()
        m._miner_account_client = MagicMock()
        m._miner_account_client.open_standard_account.side_effect = lambda hotkey, rec: rec
        m._broadcast_standard_miner_opening = MagicMock()
        m._add_opening_state = MagicMock()
        m._sign_opening_burn = MagicMock(side_effect=AssertionError("a miner's burn is never signed here"))
        m._send_opening_burn = MagicMock(side_effect=AssertionError("a miner's burn is never sent here"))
        m.slash_miner_collateral = MagicMock(side_effect=AssertionError("nor slashed"))
        m._alert = MagicMock()
        m.BURN_READ_MIN_INTERVAL_S = 0.0  # its own test below
        m._burn_read_lock = threading.Lock()
        m._burn_substrate = "a connection"
        m._verified_burns = miner_burn.VerifiedBurns()
        self.chain = FakeChain()
        m._burn_web3 = MagicMock(return_value=self.chain)
        m._burn_reader = MagicMock(return_value=self.chain)
        start = patch.object(ValiConfig, "STANDARD_MINER_BURN_START_MS", NOW_MS)
        start.start()
        self.addCleanup(start.stop)
        self.m = m
        self.refusal = None  # what the next opening is refused with, once

    def _opening(self, hotkey, tier, *terms, collateral_theta=None):
        if self.refusal:
            refusal, self.refusal = self.refusal, None
            raise OpeningRejected(refusal)
        # Sized as open_account sizes it: the burned theta covers the account's LOCKED theta
        self.assertGreaterEqual(collateral_theta, LOCKED)
        return record(), False

    def _open(self, *hashes, netuid=NETUID, extrinsics=None, blocks=None):
        return self.m.open_standard_miner_account(HOTKEY, 3, netuid=netuid, burn_tx_hashes=list(hashes) or None,
                                                  burn_extrinsics=extrinsics, burn_blocks=blocks)

    def test_an_account_opens_on_an_evm_burn_with_nothing_signed_or_sent(self):
        self.chain.burn(tx(1), alpha_burned(3, int(LOCKED * RAO)))
        opened, message, account = self._open(tx(1))
        self.assertTrue(opened, message)
        self.assertEqual(account["burned_theta"], LOCKED)
        self.assertEqual(list(account["burn_tx_hashes"]), [tx(1)])
        self.assertIsNone(account["burn_extrinsics"])
        self.assertIn(f"on the {LOCKED:.4f} theta you burned", message)
        self.assertIn(f"${LOCKED * PRICE:,.2f}, refunded", message)
        self.assertEqual(self.m._standard_miner_opening.call_args.kwargs, {"collateral_theta": LOCKED})
        # Written under the opening turn, so the slot is held, and again (idempotent) as the opening completes
        written = self.m._miner_account_client.open_standard_account.call_args_list
        self.assertEqual([call.args[1].burn_tx_hashes for call in written], [(tx(1),), (tx(1),)])
        self.m._trade_all_markets.assert_called_with(HOTKEY)
        self.assertEqual(self.m._burn_intents, {})
        self.assertEqual(self.m._opening_generation, 1)

    def test_an_opening_on_deposited_collateral_in_progress_comes_before_the_miners_burns(self):
        self.chain.burn(tx(1), alpha_burned(3, int(LOCKED * RAO)))
        self.m._burn_intents[HOTKEY] = {"record": burned().to_dict(), "landed": False, "created_ms": NOW_MS,
                                        "burn": {"tx_hash": "0xdeposit", "raw_tx": "0x", "nonce": 1, "amount_rao": 1}}
        self.m._await_opening_burn = MagicMock(return_value=opening_burn.PENDING)
        self.m._burn_slashed_alpha = MagicMock()
        # Its burn still pending: the same request may be sent again, and the miner's burns are not read
        opened, message, answer = self._open(tx(1))
        self.assertFalse(opened)
        self.assertEqual(answer, {"retry": True, "code": OpeningRefusalCode.DEPOSIT_OPENING_PENDING})
        self.assertIn("deposited collateral is still being confirmed", message)
        self.m._burn_web3.assert_not_called()
        # It landed: the account opens on it, and the reply and the operator are told the miner's burns were not used
        self.m._burn_intents[HOTKEY]["landed"] = True
        opened, message, account = self._open(tx(1))
        self.assertTrue(opened, message)
        self.assertIn("the burns this request names were not used", message)
        self.assertIsNone(account["burn_tx_hashes"])
        self.m._burn_web3.assert_not_called()
        self.m._standard_miner_opening.assert_not_called()
        self.assertIn("were not used", self.m._alert.call_args.args[0])
        # Its burn was dropped: the opening goes on, on the miner's burns
        self.m._alert.reset_mock()
        self.m._burn_intents[HOTKEY] = {"record": burned().to_dict(), "landed": False, "created_ms": NOW_MS,
                                        "burn": {"tx_hash": "0xdeposit", "raw_tx": "0x", "nonce": 1, "amount_rao": 1}}
        self.m._await_opening_burn.return_value = opening_burn.NEVER
        opened, message, account = self._open(tx(1))
        self.assertTrue(opened, message)
        self.assertEqual(list(account["burn_tx_hashes"]), [tx(1)])
        self.assertNotIn("were not used", message)
        self.m._alert.assert_not_called()

    def test_an_account_opens_on_a_burn_the_coldkey_signed(self):
        one = self.chain.extrinsic(1, alpha_burned(2, int(LOCKED * RAO)))
        opened, message, account = self._open(extrinsics=[one.upper().replace("0X", "0x")],
                                              blocks={one: block_hash(BLOCK)})
        self.assertTrue(opened, message)
        self.assertEqual(account["burned_theta"], LOCKED)
        self.assertEqual(list(account["burn_extrinsics"]), [f"{block_hash(BLOCK)}:{one}"])
        self.assertIsNone(account["burn_tx_hashes"])
        self.m._burn_web3.assert_not_called()  # no EVM read for a substrate burn

    def test_burns_of_both_kinds_add_up_and_a_burn_above_the_cost_is_not_counted(self):
        self.chain.burn(tx(1), alpha_burned(3, 4 * RAO))
        one = self.chain.extrinsic(1, alpha_burned(5, 2 * RAO), index=5)
        opened, message, account = self._open(tx(1), tx(1), extrinsics=[one], blocks={one: block_hash(BLOCK)})
        self.assertTrue(opened, message)
        self.assertEqual(self.m._standard_miner_opening.call_args.kwargs, {"collateral_theta": 6.0})
        self.assertEqual(account["burned_theta"], LOCKED)  # the cost: what the account needed
        self.assertEqual((list(account["burn_tx_hashes"]), list(account["burn_extrinsics"])),
                         ([tx(1)], [f"{block_hash(BLOCK)}:{one}"]))
        self.assertIn("the 1.0000 theta burned above what the account needed is not part of its cost", message)

    def test_each_burn_extrinsic_needs_its_block_and_the_burns_are_capped_in_all(self):
        one = self.chain.extrinsic(1, alpha_burned(2, int(LOCKED * RAO)))
        for blocks in (None, {}, {tx(9): block_hash(BLOCK)}, {one: "not a hash"}):
            with self.subTest(blocks=blocks):
                opened, message, _ = self._open(extrinsics=[one], blocks=blocks)
                self.assertFalse(opened)
                self.assertIn("Send the block each burn extrinsic landed in", message)
        cap = ValiConfig.STANDARD_MINER_MAX_BURN_TXS
        opened, message, _ = self._open(*(tx(n) for n in range(cap)), extrinsics=[one], blocks={one: block_hash(BLOCK)})
        self.assertIn(f"at most {cap} burns", message)
        self.m._standard_miner_opening.assert_not_called()

    def test_a_burn_that_does_not_open_the_account_now_stays_the_hotkeys_for_a_retry(self):
        self.chain.burn(tx(1), alpha_burned(3, int(LOCKED * RAO)))
        self.refusal = "All 2,300 standard account slots are taken"
        opened, message, answer = self._open(tx(1))
        self.assertFalse(opened)
        self.assertIn("slots are taken", message)
        # The fake refusal is a plain OpeningRejected
        self.assertEqual(answer, {"retry": False, "code": OpeningRefusalCode.REFUSED})
        self.assertIn(f"Your burn of {LOCKED:.4f} theta stays this hotkey's for its opening: sign a new opening "
                      f"naming the same burns", message)
        self.assertNotIn("same request", message)
        self.m._miner_account_client.open_standard_account.assert_not_called()
        opened, message, account = self._open(tx(1))
        self.assertTrue(opened, message)
        self.assertEqual(list(account["burn_tx_hashes"]), [tx(1)])

    def test_a_burn_short_after_a_price_move_may_be_sent_again_and_a_larger_shortfall_needs_a_top_up(self):
        size = 50_000
        self.m._standard_miner_opening.side_effect = lambda hotkey, tier, *terms, collateral_theta=None: (
            open_account(collateral_theta, PRICE, 3, "all_markets", NOW_MS, percentage=LOCKED * PRICE / size,
                         account_size=size), False)
        for n, (share, retry) in enumerate(((0.96, True), (0.8, False)), start=1):
            with self.subTest(share=share):
                self.chain.burn(tx(n), alpha_burned(3, int(LOCKED * share * RAO)), block=BLOCK + n)
                self.m._burn_read_times.clear()
                opened, message, answer = self._open(tx(n))
                self.assertFalse(opened)
                self.assertEqual((answer["retry"], answer["code"]), (retry, OpeningRefusalCode.COLLATERAL_SHORT))
                self.assertAlmostEqual(answer["shortfall_theta"], LOCKED * (1 - share), places=6)
                self.assertIn(f"fall {LOCKED * (1 - share):.4f} theta short", message)
                self.assertIn("top-up burn", message)
                self.assertEqual("send the same request again" in message, retry)
        # Within the 3% buffer it opens, and its cost is what the opening needs, not all that was burned
        self.chain.burn(tx(3), alpha_burned(3, int(LOCKED * 0.98 * RAO)), block=BLOCK + 3)
        self.m._burn_read_times.clear()
        opened, message, account = self._open(tx(3))
        self.assertTrue(opened, message)
        self.assertAlmostEqual(account["burned_theta"], LOCKED * 0.97)
        self.assertIn(f"the {LOCKED * 0.01:.4f} theta burned above what the account needed is not part of its cost",
                      message)

    def _with_node(self, healthy: bool = True) -> FakeChain:
        """The validator's own node (--collateral.chain_endpoint) in front of the archive node (self.chain)."""
        node = FakeChain()
        self.m._collateral_subtensor_endpoint = "ws://10.0.0.5:9944"
        self.m._node_collateral_manager = object()
        self.m.collateral_manager = self.m._node_collateral_manager if healthy else object()
        self.m._burn_web3 = MagicMock(side_effect=lambda **kw: node if kw.get("node") else self.chain)
        self.m._burn_reader = MagicMock(side_effect=lambda **kw: node if kw.get("node") else self.chain)
        return node

    def _read_on_archive(self) -> bool:
        return any(not call.kwargs.get("node") for call in self.m._burn_reader.call_args_list)

    def test_burns_are_read_on_the_collateral_node_while_it_is_healthy(self):
        node = self._with_node()
        node.burn(tx(1), alpha_burned(3, int(LOCKED * RAO)))  # the archive node holds no such burn
        one = node.extrinsic(1, alpha_burned(2, 1 * RAO), block=BLOCK + 1)
        opened, message, account = self._open(tx(1), extrinsics=[one], blocks={one: block_hash(BLOCK + 1)})
        self.assertTrue(opened, message)
        self.assertFalse(self._read_on_archive())

    def test_a_burn_older_than_the_state_the_node_keeps_is_read_on_the_archive(self):
        node = self._with_node()
        one = self.chain.extrinsic(1, alpha_burned(2, int(LOCKED * RAO)))
        self.chain.burn(tx(2), alpha_burned(3, 1 * RAO), block=BLOCK + 1)
        node.extrinsics = dict(self.chain.extrinsics)  # a pruned node: the blocks, not their events or receipts
        opened, message, account = self._open(tx(2), extrinsics=[one], blocks={one: block_hash(BLOCK)})
        self.assertTrue(opened, message)
        self.assertTrue(self._read_on_archive())

    def test_what_the_chain_holds_the_node_says_alone(self):
        node = self._with_node()
        node.burn(tx(1), alpha_burned(3, int(LOCKED * RAO), hotkey=OTHER_HOTKEY))
        opened, message, answer = self._open(tx(1))
        self.assertEqual((opened, answer["code"]), (False, OpeningRefusalCode.BURN_NOT_COUNTED))
        node.burn(tx(2), alpha_burned(3, int(LOCKED * RAO)), block=node.finalized + 5)
        opened, message, answer = self._open(tx(2))
        self.assertEqual((opened, answer["code"], answer["retry"]), (False, OpeningRefusalCode.BURN_NOT_READY, True))
        self.assertFalse(self._read_on_archive())

    def test_an_unhealthy_node_is_not_read(self):
        node = self._with_node(healthy=False)
        self.chain.burn(tx(1), alpha_burned(3, int(LOCKED * RAO)))
        opened, message, _ = self._open(tx(1))
        self.assertTrue(opened, message)
        self.assertFalse(any(call.kwargs.get("node") for call in self.m._burn_reader.call_args_list))

    def test_a_node_that_cannot_connect_is_dropped_and_the_archive_read(self):
        self._with_node()
        self.m._node_burn_substrate = MagicMock()
        connection = self.m._node_burn_substrate
        self.m._burn_reader = MagicMock(side_effect=lambda **kw: (_ for _ in ()).throw(ConnectionError("refused"))
                                        if kw.get("node") else self.chain)
        self.chain.burn(tx(1), alpha_burned(3, int(LOCKED * RAO)))
        opened, message, _ = self._open(tx(1))
        self.assertTrue(opened, message)
        connection.close.assert_called_once()
        self.assertIsNone(self.m._node_burn_substrate)

    def test_while_the_archive_node_limits_reads_the_collateral_node_still_reads(self):
        node = self._with_node()
        self.m._burn_reads_paused_until = time.monotonic() + 100
        node.burn(tx(1), alpha_burned(3, int(LOCKED * RAO)))
        opened, message, _ = self._open(tx(1))
        self.assertTrue(opened, message)
        # A burn the node no longer holds waits for the archive's back-off
        self.chain.burn(tx(2), alpha_burned(3, int(LOCKED * RAO)))
        self.m._miner_account_client.get_account.return_value = None
        opened, message, answer = self.m.open_standard_miner_account(OTHER_HOTKEY, 3, netuid=NETUID,
                                                                     burn_tx_hashes=[tx(2)])
        self.assertEqual((opened, answer["code"], answer["retry"]),
                         (False, OpeningRefusalCode.CHAIN_RATE_LIMITED, True))
        self.assertGreater(answer["retry_after_s"], 0)

    def test_a_final_refusal_of_counted_burns_is_kept_until_the_account_opens_and_alerted(self):
        self.chain.burn(tx(1), alpha_burned(3, int(LOCKED * RAO)))
        self.refusal = "All 2,300 standard account slots are taken"
        self.m.open_standard_miner_account(HOTKEY, 3, netuid=NETUID, coldkey="5Coldkey", burn_tx_hashes=[tx(1)])
        entry = self.m._burn_refusals[HOTKEY]
        self.assertEqual((entry["code"], entry["retry"], entry["burned_theta"], entry["burn_tx_hashes"],
                          entry["coldkey"]), (OpeningRefusalCode.REFUSED.value, False, LOCKED, [tx(1)], "5Coldkey"))
        self.assertIn("slots are taken", entry["message"])
        self.m._save_burn_refusals.assert_called()
        self.assertEqual(self.m._alert.call_count, 1)
        self.assertIn(f"counted {LOCKED:.4f} theta", self.m._alert.call_args.args[0])
        # Refused again within the hour: recorded, not alerted again
        self.refusal = "All 2,300 standard account slots are taken"
        self._open(tx(1))
        self.assertEqual(self.m._alert.call_count, 1)
        # It opens: the refusal is dropped
        opened, message, _ = self._open(tx(1))
        self.assertTrue(opened, message)
        self.assertNotIn(HOTKEY, self.m._burn_refusals)

    def test_a_refusal_that_may_pass_is_kept_unalerted_and_one_before_the_read_keeps_the_count(self):
        size = 50_000
        self.m._standard_miner_opening.side_effect = lambda hotkey, tier, *terms, collateral_theta=None: (
            open_account(collateral_theta, PRICE, 3, "all_markets", NOW_MS, percentage=LOCKED * PRICE / size,
                         account_size=size), False)
        self.chain.burn(tx(1), alpha_burned(3, int(LOCKED * 0.96 * RAO)))
        self._open(tx(1))
        entry = self.m._burn_refusals[HOTKEY]
        self.assertEqual((entry["code"], entry["retry"]), (OpeningRefusalCode.COLLATERAL_SHORT.value, True))
        self.assertAlmostEqual(entry["shortfall_theta"], LOCKED * 0.04, places=6)
        # Refused before the burns were read: the code is the new one, the theta the one counted before
        self.m.OPENING_LOCK_WAIT_S = 0.0
        self.m._burn_read_lock.acquire()
        try:
            self._open(tx(1))
        finally:
            self.m._burn_read_lock.release()
        entry = self.m._burn_refusals[HOTKEY]
        self.assertEqual((entry["code"], entry["retry"], entry["shortfall_theta"]),
                         (OpeningRefusalCode.BUSY.value, True, None))
        self.assertAlmostEqual(entry["burned_theta"], LOCKED * 0.96, places=6)
        self.m._alert.assert_not_called()

    def test_an_opening_on_deposited_collateral_records_no_refusal(self):
        self.refusal = "All 2,300 standard account slots are taken"
        self.m.get_miner_collateral_balance = MagicMock(return_value=10.0)
        opened, _, answer = self.m.open_standard_miner_account(HOTKEY, 3)
        self.assertFalse(opened)
        self.assertIsNone(answer)
        self.assertEqual(self.m._burn_refusals, {})

    def test_a_burn_that_does_not_count_is_refused_before_the_opening_turn(self):
        self.chain.burn(tx(1), alpha_burned(3, int(LOCKED * RAO), hotkey=OTHER_HOTKEY))
        opened, message, answer = self._open(tx(1))
        self.assertFalse(opened)
        self.assertIn("burned no theta on hotkey", message)
        self.assertNotIn("stays this hotkey's", message)
        # Never passes: the same request is not taken again
        self.assertEqual(answer, {"retry": False, "code": OpeningRefusalCode.BURN_NOT_COUNTED})
        opened, message, answer = self._open(tx(9))
        self.assertIn("not on chain", message)
        # May pass once it is mined
        self.assertEqual(answer, {"retry": True, "code": OpeningRefusalCode.BURN_NOT_READY})
        self.m._standard_miner_opening.assert_not_called()

    def test_the_request_must_sign_this_subnet_and_carry_hashes_it_can_read(self):
        self.chain.burn(tx(1), alpha_burned(3, int(LOCKED * RAO)))
        for netuid in (None, 116, True, "8"):
            with self.subTest(netuid=netuid):
                opened, message, _ = self._open(tx(1), netuid=netuid)
                self.assertFalse(opened)
                self.assertIn("must sign the subnet it is for (netuid 8)", message)
        self.m.config = SimpleNamespace()  # no netuid configured: the network's own, never the request's
        self.assertIn("(netuid 8)", self._open(tx(1), netuid=116)[1])
        self.m.config = SimpleNamespace(netuid=8)
        opened, message, _ = self._open("0x12")
        self.assertIn("is not a transaction or extrinsic hash", message)
        self.m._burn_web3.assert_not_called()
        self.m._standard_miner_opening.assert_not_called()

    def test_before_the_burn_start_a_burn_opens_nothing(self):
        self.chain.burn(tx(1), alpha_burned(3, int(LOCKED * RAO)))
        with patch.object(ValiConfig, "STANDARD_MINER_BURN_START_MS", TimeUtil.now_in_millis() + 60_000):
            opened, message, _ = self._open(tx(1))
        self.assertFalse(opened)
        self.assertIn("only from the burn start on", message)
        self.m._burn_web3.assert_not_called()

    def test_paused_while_the_record_of_pending_burns_is_unreadable(self):
        self.chain.burn(tx(1), alpha_burned(3, int(LOCKED * RAO)))
        self.m._burn_intents_unreadable = True
        opened, message, _ = self._open(tx(1))
        self.assertFalse(opened)
        self.assertIn("paused", message)
        self.m._burn_web3.assert_not_called()
        self.m._burn_intents_unreadable = False
        self.assertTrue(self._open(tx(1))[0])

    def test_a_node_error_is_a_retry_and_drops_the_connection(self):
        self.chain.receipts[tx(1)] = {"status": 1, "blockNumber": BLOCK, "blockHash": block_hash(BLOCK)}  # no events
        opened, message, _ = self._open(tx(1))
        self.assertFalse(opened)
        self.assertIn("could not be read from the chain; send the request again shortly", message)
        self.assertIsNone(self.m._burn_substrate)
        self.m._burn_substrate = "a connection"
        self.m._burn_reader.side_effect = ConnectionError("websocket closed")
        opened, message, _ = self._open(tx(1))
        self.assertFalse(opened)
        self.assertIn("could not be read from the chain", message)
        self.assertIsNone(self.m._burn_substrate)
        self.assertFalse(self.m._burn_read_lock.locked())  # released

    def test_burn_reads_failing_for_five_minutes_are_alerted_once_an_hour(self):
        self.m._burn_reader.side_effect = ConnectionError("websocket closed")
        clock = [NOW_MS]
        with patch.object(TimeUtil, "now_in_millis", side_effect=lambda: clock[0]), \
                patch.object(ValiConfig, "STANDARD_MINER_BURN_START_MS", NOW_MS - 1):
            for minutes, alerts in ((0, 0), (4, 0), (5, 1), (30, 1), (50, 1), (66, 2)):
                clock[0] = NOW_MS + minutes * MINUTE_MS
                self.assertFalse(self._open(tx(1))[0])
                self.assertEqual(self.m._alert.call_count, alerts, minutes)
            self.assertIn("Chain reads of miners' burns have failed for 66 minutes on "
                          "wss://archive.chain.opentensor.ai:443", self.m._alert.call_args.args[0])
            # Stray failures are not an outage: two, or any further apart than half an hour, alert nothing
            self.m._chain_read_failures.clear()
            for minutes in (100, 106, 140, 175):
                clock[0] = NOW_MS + minutes * MINUTE_MS
                self.assertFalse(self._open(tx(1))[0])
            self.assertEqual(self.m._alert.call_count, 2)
            # A success clears it: the next failure starts a new count
            self.m._burn_reader.side_effect = None
            self.chain.burn(tx(1), alpha_burned(3, int(LOCKED * RAO)))
            self.assertTrue(self._open(tx(1))[0])
        self.assertEqual(self.m._chain_read_failures, {})

    def test_an_account_already_open_is_finished_without_reading_the_burns(self):
        self.m._opening_checks.return_value = burned()
        self.m._standard_miner_opening.side_effect = lambda hotkey, tier, *terms: (burned(), True)
        opened, message, _ = self._open(tx(1))
        self.assertTrue(opened, message)
        self.m._burn_web3.assert_not_called()

    def test_what_may_pass_later_says_so(self):
        one = self.chain.extrinsic(1, alpha_burned(2, int(LOCKED * RAO)), block=self.chain.finalized + 1)
        self.chain.extrinsic(5, alpha_burned(2, RAO))  # block BLOCK, without the burn
        cases = (({"extrinsics": [one]}, "Send the block each burn extrinsic landed in", True,
                  OpeningRefusalCode.BURN_BLOCKS_MISSING),
                 ({"extrinsics": [one], "blocks": {one: block_hash(self.chain.finalized + 1)}}, "not final yet", True,
                  OpeningRefusalCode.BURN_NOT_READY),
                 ({"extrinsics": [one], "blocks": {one: block_hash(BLOCK)}}, "is not in block", True,
                  OpeningRefusalCode.BURN_NOT_READY),
                 ({"extrinsics": [one], "blocks": {one: block_hash(BLOCK)}, "netuid": 9}, "must sign the subnet", False,
                  OpeningRefusalCode.INVALID_REQUEST))
        for kwargs, reason, retry, code in cases:
            with self.subTest(reason=reason):
                opened, message, answer = self._open(**kwargs)
                self.assertFalse(opened)
                self.assertIn(reason, message)
                self.assertEqual(answer, {"retry": retry, "code": code})
        self.m._opening_checks.side_effect = NotInMetagraph("This hotkey is not in the last metagraph sync")
        self.assertEqual(self._open(tx(1))[2], {"retry": True, "code": OpeningRefusalCode.NOT_IN_METAGRAPH})
        # The deposit route's refusals are answered as before
        self.m._opening_checks.side_effect = None
        self.refusal = "All 2,300 standard account slots are taken"
        self.assertEqual(self.m.open_standard_miner_account(HOTKEY, 3, netuid=NETUID)[::2], (False, None))

    def test_a_hotkeys_burns_are_read_at_most_every_few_seconds(self):
        self.chain.burn(tx(1), alpha_burned(3, int(LOCKED * RAO)), block=self.chain.finalized + 1)
        self.m.BURN_READ_MIN_INTERVAL_S = 60.0
        self.assertIn("not final yet", self._open(tx(1))[1])
        opened, message, answer = self._open(tx(1))
        self.assertIn("were read moments ago", message)
        self.assertEqual(answer, {"retry": True, "code": OpeningRefusalCode.BUSY})
        self.m._burn_read_times[HOTKEY] -= 60.0
        self.assertIn("not final yet", self._open(tx(1))[1])

    def test_a_node_error_while_reading_is_a_chain_read_failure_not_a_burn_not_final(self):
        self.chain.receipts[tx(1)] = {"status": 1, "blockNumber": BLOCK, "blockHash": block_hash(BLOCK)}  # no events
        opened, message, answer = self._open(tx(1))
        self.assertFalse(opened)
        self.assertEqual(answer, {"retry": True, "code": OpeningRefusalCode.CHAIN_READ_FAILED})

    def test_a_rate_limited_read_pauses_every_burn_read_backing_off_until_one_succeeds(self):
        self.chain.burn(tx(1), alpha_burned(3, int(LOCKED * RAO)))
        clock = [1_000.0]
        limited = ConnectionError("server rejected WebSocket connection: HTTP 429")
        with patch.object(validator_contract_manager.time, "monotonic", side_effect=lambda: clock[0]):
            for backoff in (15, 30, 60):
                self.m._burn_reader.side_effect = limited
                opened, message, answer = self._open(tx(1))
                self.assertFalse(opened)
                self.assertEqual(answer, {"retry": True, "code": OpeningRefusalCode.CHAIN_RATE_LIMITED,
                                          "retry_after_s": backoff})
                # Paused: nothing is read, whatever the hotkey, until the wait is over
                self.m._burn_reader.reset_mock()
                clock[0] += backoff - 1
                opened, message, answer = self._open(tx(1))
                self.assertEqual((answer["code"], answer["retry_after_s"]), (OpeningRefusalCode.CHAIN_RATE_LIMITED, 1))
                self.assertIn("limiting our reads", message)
                self.m._burn_reader.assert_not_called()
                clock[0] += 1
                self.m._burn_read_times.clear()
            # A read that succeeds ends the back-off: the next 429 waits the first 15 seconds again
            self.m._burn_reader.side_effect = None
            self.assertTrue(self._open(tx(1))[0])
            self.assertEqual(self.m._burn_rate_limit_backoff_s, 0.0)
        self.assertFalse(self.m._burn_read_lock.locked())

    def test_the_back_off_stops_at_its_max(self):
        self.m._burn_reader.side_effect = ConnectionError("429 Too Many Requests")
        for _ in range(8):
            self.m._burn_reads_paused_until = 0.0
            self.m._burn_read_times.clear()
            self._open(tx(1))
        self.assertEqual(self.m._burn_rate_limit_backoff_s, self.m.BURN_RATE_LIMIT_BACKOFF_MAX_S)

    def test_a_node_error_closes_the_connection_and_a_slow_read_keeps_it(self):
        connection = MagicMock()
        self.m._burn_substrate = connection
        self.m._burn_reader.side_effect = None
        self.m._burn_reader.return_value = self.chain
        with patch.object(miner_burn._Reads, "check", side_effect=TimeoutError("the burns took too long to read")):
            self.assertIn("could not be read", self._open(tx(1))[1])
        self.assertIs(self.m._burn_substrate, connection)  # past the deadline: kept
        self.chain.receipts[tx(2)] = {"status": 1, "blockNumber": BLOCK, "blockHash": block_hash(BLOCK)}
        self.assertIn("could not be read", self._open(tx(2))[1])  # a node error: closed, reconnected next time
        connection.close.assert_called_once()
        self.assertIsNone(self.m._burn_substrate)

    def test_reads_wait_their_turn_for_a_bounded_time(self):
        self.chain.burn(tx(1), alpha_burned(3, int(LOCKED * RAO)))
        self.m.OPENING_LOCK_WAIT_S = 0.01
        with self.m._burn_read_lock:
            opened, message, _ = self._open(tx(1))
        self.assertFalse(opened)
        self.assertIn("Other burns are being read", message)
        self.assertTrue(self._open(tx(1))[0])

    def test_the_verified_burns_keep_the_newest(self):
        verified = miner_burn.VerifiedBurns(max_entries=2)
        for n in range(3):
            verified.put((n,), (BLOCK, n, RAO))
        self.assertIsNone(verified.get((0,)))
        self.assertEqual([verified.get((1,)), verified.get((2,))], [(BLOCK, 1, RAO), (BLOCK, 2, RAO)])

    def test_a_burn_read_as_counting_is_not_read_again(self):
        one = self.chain.extrinsic(1, alpha_burned(2, 4 * RAO))
        two = self.chain.extrinsic(2, alpha_burned(4, 2 * RAO), index=4)
        blocks = {one: block_hash(BLOCK), two: block_hash(BLOCK + 1)}  # the second names a block not on chain
        opened, message, answer = self._open(extrinsics=[one, two], blocks=blocks)
        self.assertFalse(opened)
        self.assertEqual(answer["retry"], True)
        self.assertIsNotNone(self.m._verified_burns.get((one, block_hash(BLOCK), HOTKEY, NETUID, CUTOFF)))
        # Sent again with the right block: only the second burn is read
        self.m._burn_read_times.clear()
        self.chain.calls.clear()
        opened, message, _ = self._open(extrinsics=[one, two], blocks={**blocks, two: block_hash(BLOCK)})
        self.assertTrue(opened, message)
        self.assertEqual(self.chain.calls.count("chain_getBlock"), 1)
        self.assertEqual(self.m._standard_miner_opening.call_args.kwargs, {"collateral_theta": 6.0})
        # A burn read as counting for one hotkey says nothing for another
        self.assertIsNone(self.m._verified_burns.get((one, block_hash(BLOCK), OTHER_HOTKEY, NETUID, CUTOFF)))

    def test_burns_are_read_from_nodes_that_keep_old_state(self):
        for testnet in (False, True):
            m = bare_contract_manager()
            m.is_testnet, m._burn_substrate, m._burn_evm = testnet, None, None
            with patch.object(miner_burn, "connect_substrate") as substrate, \
                    patch.object(miner_burn, "connect_web3") as web3:
                m._burn_reader(), m._burn_reader(), m._burn_web3()
            urls = ValiConfig.STANDARD_MINER_BURN_READ_ENDPOINTS[testnet]
            substrate.assert_called_once_with(urls[0])  # one connection, kept
            web3.assert_called_once_with(urls[1])
        self.assertIn("archive", ValiConfig.STANDARD_MINER_BURN_READ_ENDPOINTS[False][0])

    def test_the_burned_theta_is_the_collateral_and_the_contract_is_not_read(self):
        m = bare_contract_manager()
        m._opening_checks = MagicMock(return_value=None)
        m.get_miner_collateral_balance = MagicMock(side_effect=AssertionError("not read"))
        m._metagraph_client = MagicMock()
        with patch("vali_objects.scoring.debt_based_scoring.DebtBasedScoring._convert_alpha_to_usd",
                   return_value=PRICE):
            self.assertEqual(m._opening_inputs(HOTKEY, collateral_theta=6.0), (None, 6.0, PRICE))


class TestTheOpeningEndpointTakesTheBurns(unittest.TestCase):

    def setUp(self):
        self.coldkey = Keypair.create_from_uri("//Alice")
        self.hotkey = Keypair.create_from_uri("//Bob")
        self.server, self.client = _client()
        self.opening = self.server._contract_client.open_standard_miner_account

    def _body(self, signed=None, age_ms=0, **after_signing):
        """Signed by the coldkey, and by the hotkey as well when it names no burns."""
        fields = {"leverage_tier": 3, "miner_coldkey": self.coldkey.ss58_address,
                  "miner_hotkey": self.hotkey.ss58_address, "nonce": uuid.uuid4().hex,
                  "timestamp": TimeUtil.now_in_millis() - age_ms, **(signed or {})}
        message = json.dumps({**fields, "action": "account_open"}, sort_keys=True).encode("utf-8")
        body = {**fields, "signature": self.coldkey.sign(message).hex(), "version": ValiConfig.VANTA_CLI_MINIMUM_VERSION}
        if not {"burn_tx_hashes", "burn_extrinsics"} & fields.keys():
            body["hotkey_signature"] = self.hotkey.sign(message).hex()
        body.update(after_signing)
        return body

    def _post(self, body):
        response = self.client.post("/account/open", json=body)
        return response.status_code, response.get_json()

    def test_signed_burns_are_passed_on(self):
        status, reply = self._post(self._body(signed={"burn_tx_hashes": [tx(1), tx(2)], "netuid": 8}))
        self.assertEqual(status, 200, reply)
        self.opening.assert_called_once_with(self.hotkey.ss58_address, 3, coldkey=self.coldkey.ss58_address,
                                             **{**NO_BURN_NO_REFERRAL, "netuid": 8},
                                             burn_tx_hashes=[tx(1), tx(2)])

    def test_burn_extrinsics_are_signed_and_their_blocks_are_not(self):
        # The opening is signed with the burn, before it lands; the block is added once it has
        body = self._body(signed={"burn_extrinsics": [ext(1)], "netuid": 8}, burn_blocks={ext(1): block_hash(BLOCK)})
        status, reply = self._post(body)
        self.assertEqual(status, 200, reply)
        self.opening.assert_called_once_with(self.hotkey.ss58_address, 3, coldkey=self.coldkey.ss58_address,
                                             **{**NO_BURN_NO_REFERRAL, "netuid": 8}, burn_extrinsics=[ext(1)],
                                             burn_blocks={ext(1): block_hash(BLOCK)})

    def test_the_burns_are_bound_by_the_signature(self):
        for field in ("burn_tx_hashes", "burn_extrinsics"):
            with self.subTest(field=field):
                self.assertEqual(self._post(self._body(signed={"netuid": 8}, **{field: [tx(1)]}))[0], 401)
                self.assertEqual(self._post(self._body(signed={"netuid": 8, field: [tx(1)]},
                                                       **{field: [tx(2)]}))[0], 401)
        self.opening.assert_not_called()

    def test_malformed_burns_are_400(self):
        too_many = [tx(n) for n in range(ValiConfig.STANDARD_MINER_MAX_BURN_TXS + 1)]
        for field in ("burn_tx_hashes", "burn_extrinsics"):
            for burns in ([], tx(1), [tx(1), "0x12"], [5], too_many, None):
                with self.subTest(field=field, burns=burns):
                    status, reply = self._post(self._body(signed={field: burns, "netuid": 8}))
                    self.assertEqual(status, 400, reply)
                    self.assertIn(field, reply["error"])
        signed = {"burn_extrinsics": [ext(1)], "netuid": 8}
        for blocks, with_extrinsics in (([block_hash(BLOCK)], True), ({ext(1): "0x12"}, True),
                                        ({ext(1): block_hash(BLOCK)}, False)):
            with self.subTest(blocks=blocks, with_extrinsics=with_extrinsics):
                status, reply = self._post(self._body(signed=signed if with_extrinsics else {"netuid": 8},
                                                      burn_blocks=blocks))
                self.assertEqual(status, 400, reply)
                self.assertIn("burn_blocks", reply["error"])
        self.opening.assert_not_called()

    def test_an_opening_bound_to_burns_stays_valid_an_hour_and_across_a_restart(self):
        burns = {"burn_extrinsics": [ext(1)], "netuid": 8}
        located = {"burn_blocks": {ext(1): block_hash(BLOCK)}}
        status, reply = self._post(self._body(signed=burns, age_ms=50 * MINUTE_MS, **located))
        self.assertEqual(status, 200, reply)
        status, reply = self._post(self._body(signed={"netuid": 8}, age_ms=50 * MINUTE_MS))
        self.assertEqual(status, 401)
        self.assertIn("expired", reply["error"])
        status, _ = self._post(self._body(signed=burns, age_ms=61 * MINUTE_MS, **located))
        self.assertEqual(status, 401)
        # The server restarted after both were signed: only the opening bound to burns is still taken
        for manager in (self.server.nonce_manager, self.server.burn_open_nonce_manager):
            manager.started_ms = TimeUtil.now_in_millis()
        status, reply = self._post(self._body(signed=burns, age_ms=MINUTE_MS, **located))
        self.assertEqual(status, 200, reply)
        status, reply = self._post(self._body(signed={"netuid": 8}, age_ms=MINUTE_MS))
        self.assertEqual(status, 401)
        self.assertIn("restarted", reply["error"])
        # Once opened, the nonce is used
        body = self._body(signed=burns, **located)
        self.assertEqual(self._post(body)[0], 200)
        self.assertEqual(self._post(body)[0], 401)

    def test_a_refused_opening_bound_to_burns_may_be_sent_again_as_it_is(self):
        located = {"burn_blocks": {ext(1): block_hash(BLOCK)}}
        body = self._body(signed={"burn_extrinsics": [ext(1)], "netuid": 8}, **located)
        self.opening.return_value = (False, "The burn is not final yet; send the request again in a minute",
                                     {"retry": True})
        status, reply = self._post(body)
        self.assertEqual((status, reply["retry"]), (400, True))
        self.opening.side_effect = RuntimeError("timed out")
        self.assertEqual(self._post(body)[0], 503)
        self.opening.side_effect = None
        self.opening.return_value = (True, "Opened", {"hotkey": self.hotkey.ss58_address})
        self.assertEqual(self._post(body)[0], 200)
        self.assertEqual(self.opening.call_count, 3)
        # One that can never pass is used once
        never = self._body(signed={"burn_extrinsics": [ext(2)], "netuid": 8}, burn_blocks={ext(2): block_hash(BLOCK)})
        self.opening.return_value = (False, "The burn burned no theta on hotkey", {"retry": False})
        status, reply = self._post(never)
        self.assertEqual((status, reply["retry"]), (400, False))
        self.assertEqual(self._post(never)[0], 401)
        # Any other opening is used once, refused or not
        other = self._body(signed={"netuid": 8})
        self.opening.return_value = (False, "slots are taken", None)
        self.assertEqual(self._post(other)[0], 400)
        self.assertEqual(self._post(other)[0], 401)

    def test_a_refusal_carries_its_code_and_any_shortfall(self):
        body = self._body(signed={"burn_extrinsics": [ext(1)], "netuid": 8}, burn_blocks={ext(1): block_hash(BLOCK)})
        self.opening.return_value = (False, "Your burns fall 0.1000 theta short at today's price",
                                     {"retry": True, "code": OpeningRefusalCode.COLLATERAL_SHORT.value,
                                      "shortfall_theta": 0.1})
        status, reply = self._post(body)
        self.assertEqual(status, 400)
        self.assertEqual((reply["retry"], reply["code"], reply["shortfall_theta"]),
                         (True, OpeningRefusalCode.COLLATERAL_SHORT.value, 0.1))

    def test_a_newer_opening_replaces_an_older_one(self):
        burns, located = {"burn_extrinsics": [ext(1)], "netuid": 8}, {"burn_blocks": {ext(1): block_hash(BLOCK)}}
        older = self._body(signed=burns, age_ms=10 * MINUTE_MS, **located)
        newer = self._body(signed={**burns, "referral_hotkey": Keypair.create_from_uri("//Charlie").ss58_address},
                           age_ms=MINUTE_MS, **located)
        self.opening.return_value = (False, "The burn is not final yet", {"retry": True})
        self.assertEqual(self._post(older)[0], 400)
        self.assertEqual(self._post(newer)[0], 400)
        status, reply = self._post(older)  # the abandoned one cannot land after the newer was sent
        self.assertEqual(status, 401)
        self.assertIn("newer opening", reply["error"])
        self.assertEqual(self._post(newer)[0], 400)
        self.assertEqual(self.opening.call_count, 3)

    def test_only_an_opening_within_the_time_window_counts_as_the_newest(self):
        burns, located = {"burn_extrinsics": [ext(1)], "netuid": 8}, {"burn_blocks": {ext(1): block_hash(BLOCK)}}
        ahead = self._body(signed=burns, age_ms=-10 * MINUTE_MS, **located)
        status, reply = self._post(ahead)
        self.assertEqual(status, 401)
        self.assertIn("future", reply["error"])
        self.assertNotIn(self.hotkey.ss58_address, self.server._burn_open_newest)
        self.assertEqual(self._post(self._body(signed=burns, **located))[0], 200)
        self.assertEqual(self.opening.call_count, 1)

    def test_a_signature_may_carry_0x(self):
        body = self._body(signed={"burn_extrinsics": [ext(1)], "netuid": 8}, burn_blocks={ext(1): block_hash(BLOCK)})
        body["signature"] = "0x" + body["signature"]
        self.assertEqual(self._post(body)[0], 200)

    def test_the_quote_for_a_burn_is_asked_for_apart(self):
        server, client = _quote_client({"can_open": False, "registered": False})
        quote = server._contract_client.quote_standard_miner_opening
        self.assertEqual(client.get("/account/quote/5Hotkey?leverage_tier=3&for_burn=true&coldkey=5Coldkey")
                         .status_code, 200)
        quote.assert_called_once_with("5Hotkey", 3, True, "5Coldkey")
        quote.reset_mock()
        client.get("/account/quote/5Hotkey?leverage_tier=3")
        quote.assert_called_once_with("5Hotkey", 3)  # vanta-cli's quote, unchanged

    def test_health_names_the_build(self):
        with patch.object(validator_rest_server, "BUILD", {"commit": "abc123", "subnet_version": "8.18.0"}), \
                Flask(__name__).app_context():
            reply = validator_rest_server.ValidatorRestServer.health_endpoint(self.server)[0].get_json()
        self.assertEqual((reply["commit"], reply["subnet_version"]), ("abc123", "8.18.0"))
        self.assertEqual(reply["started_ms"], self.server.nonce_manager.started_ms)
        self.assertIsNotNone(validator_rest_server.BUILD["subnet_version"])


class TestTheRecordAndTheQuote(unittest.TestCase):

    def test_the_burns_survive_the_record_round_trip(self):
        rec = burned(burn_tx_hashes=[tx(1), tx(2)], burn_extrinsics=[f"{block_hash(BLOCK)}:{ext(1)}"])
        self.assertEqual(rec.burn_tx_hashes, (tx(1), tx(2)))
        self.assertTrue(rec.burned_by_miner)
        again = StandardMinerAccount.from_dict(json.loads(json.dumps(rec.to_dict())))
        self.assertEqual(again, rec)
        self.assertFalse(burned().burned_by_miner)
        for field in ("burn_tx_hashes", "burn_extrinsics"):
            for bad in ("0xabc", [], [""], [5]):
                with self.subTest(field=field, bad=bad), self.assertRaises(ValueError):
                    burned(**{field: bad})

    @staticmethod
    def _quote_manager(collateral_theta):
        m = bare_contract_manager()
        m._opening_inputs = MagicMock(return_value=(None, collateral_theta, PRICE))
        m._tiers_active = MagicMock(return_value=True)
        m._cached_open_account_count = MagicMock(return_value=0)
        m._owner_coldkey = MagicMock(return_value=None)
        m._cached_promo_usage = MagicMock(return_value=frozenset())
        m._promo_end_ms = MagicMock(return_value=NOW_MS)  # the launch promotion runs, whatever the date
        return m

    def test_the_quote_gives_each_size_the_theta_to_burn_even_without_the_balance(self):
        for collateral in (0.0, None):  # nothing deposited, or the balance could not be read
            with self.subTest(collateral=collateral), \
                    patch.object(ValiConfig, "STANDARD_MINER_BURN_START_MS", NOW_MS):
                m = self._quote_manager(collateral)
                quote = m.quote_standard_miner_opening(HOTKEY, 3, for_burn=True)
                self.assertEqual(m._opening_inputs.call_args.kwargs, {"for_quote": True, "allow_unread_balance": True})
                self.assertTrue(quote["registered"])
                self.assertTrue(quote["miner_burn_accepted"])
                self.assertEqual(quote["collateral_theta"], collateral)
                self.assertTrue(quote["can_open"])  # on the burn, whatever the deposit
                for terms in quote["tiers"].values():
                    self.assertTrue(terms["can_open"])
                    for size in terms["sizes"]:
                        self.assertTrue(size["can_open"])
                        self.assertIsNone(size["reason"])
                        self.assertAlmostEqual(size["burn_theta"],
                                               size["account_size"] * terms["collateral_pct"] / PRICE)
                        self.assertAlmostEqual(size["locked_theta"], size["burn_theta"])
                # vanta-cli's quote of the same hotkey still prices the deposit
                for terms in m.quote_standard_miner_opening(HOTKEY, 3)["tiers"].values():
                    self.assertFalse(any(size["can_open"] for size in terms["sizes"]))

    def test_a_burn_quote_says_when_no_burn_opens_an_account_now(self):
        with patch.object(ValiConfig, "STANDARD_MINER_BURN_START_MS", NOW_MS):
            m = self._quote_manager(0.0)
            m._cached_open_account_count.return_value = ValiConfig.STANDARD_MINER_SLOT_CAP
            quote = m.quote_standard_miner_opening(HOTKEY, 3, for_burn=True)
        self.assertTrue(quote["over_cap"])
        self.assertFalse(quote["can_open"])
        for terms in quote["tiers"].values():
            self.assertFalse(terms["can_open"])
            self.assertIn("slots are taken", terms["reason"])

    def test_a_burn_quote_stops_while_an_opening_on_deposited_collateral_is_completed(self):
        with patch.object(ValiConfig, "STANDARD_MINER_BURN_START_MS", NOW_MS):
            m = self._quote_manager(0.0)
            m._burn_intents[HOTKEY] = {"record": burned().to_dict(), "landed": False, "created_ms": NOW_MS}
            quote = m.quote_standard_miner_opening(HOTKEY, 3, for_burn=True)
            self.assertEqual((quote["can_open"], quote["pending_opening"]), (False, True))
            self.assertIn("do not burn", quote["reason"])
            self.assertNotIn("pending_opening", m.quote_standard_miner_opening(HOTKEY, 3))  # vanta-cli's quote
        # vanta-cli's quote (no for_burn) still stops on an unread balance; before the burn rules for_burn changes
        # nothing
        with patch.object(ValiConfig, "STANDARD_MINER_BURN_START_MS", NOW_MS):
            m = self._quote_manager(0.0)
            m.quote_standard_miner_opening(HOTKEY, 3)
            self.assertEqual(m._opening_inputs.call_args.kwargs, {"for_quote": True, "allow_unread_balance": False})
        with patch.object(ValiConfig, "STANDARD_MINER_BURN_START_MS", None):
            m = self._quote_manager(0.0)
            self.assertFalse(m.quote_standard_miner_opening(HOTKEY, 3, for_burn=True)["miner_burn_accepted"])
            self.assertEqual(m._opening_inputs.call_args.kwargs, {"for_quote": True, "allow_unread_balance": False})

    def test_a_burn_is_quoted_before_the_hotkey_is_registered(self):
        with patch.object(ValiConfig, "STANDARD_MINER_BURN_START_MS", NOW_MS):
            m = self._quote_manager(None)
            m._opening_inputs.side_effect = NotInMetagraph("This hotkey is not in the last metagraph sync")
            m._theta_price = MagicMock(return_value=PRICE)
            m._opening_checks_off_metagraph = MagicMock(return_value=None)
            m._owner_coldkey = MagicMock(side_effect=AssertionError("not registered: the coldkey sent is used"))
            self.assertEqual(m.quote_standard_miner_opening(HOTKEY, 3),  # vanta-cli's quote, unchanged
                             {"can_open": False, "reason": "This hotkey is not in the last metagraph sync"})
            quote = m.quote_standard_miner_opening(HOTKEY, 3, for_burn=True, coldkey="5NewColdkey")
        self.assertFalse(quote["registered"])
        self.assertEqual(quote["promo_discount"], ValiConfig.STANDARD_MINER_PROMO_DISCOUNT)
        m._opening_checks_off_metagraph.assert_called_with(HOTKEY)
        # What refuses the hotkey anyway refuses it before the burn
        m._opening_checks_off_metagraph.side_effect = OpeningRejected("An eliminated hotkey cannot open a trading "
                                                                      "account")
        with patch.object(ValiConfig, "STANDARD_MINER_BURN_START_MS", NOW_MS):
            self.assertEqual(m.quote_standard_miner_opening(HOTKEY, 3, for_burn=True, coldkey="5NewColdkey"),
                             {"can_open": False, "reason": "An eliminated hotkey cannot open a trading account"})
        self.assertTrue(quote["can_open"])  # it registers with the burn
        for terms in quote["tiers"].values():
            for size in terms["sizes"]:
                self.assertTrue(size["can_open"])
                self.assertAlmostEqual(size["burn_theta"], size["account_size"] * terms["collateral_pct"] / PRICE)

    def test_off_the_metagraph_a_hotkey_is_refused_for_what_follows_it(self):
        m = bare_contract_manager()
        m._elimination_client, m._miner_account_client = MagicMock(), MagicMock()
        m._entity_client, m._challenge_period_client = MagicMock(), MagicMock()
        m._elimination_client.is_hotkey_eliminated.return_value = False
        m._miner_account_client.get_account.return_value = None
        m._entity_client.get_entity_data.return_value = None
        m._challenge_period_client.has_miner.return_value = False
        self.assertIsNone(m._opening_checks_off_metagraph(HOTKEY))
        m._miner_account_client.get_account.return_value = SimpleNamespace(standard_account=burned())
        self.assertEqual(m._opening_checks_off_metagraph(HOTKEY), burned())
        closed = SimpleNamespace(standard_account=SimpleNamespace(is_closed=True))
        m._miner_account_client.get_account.return_value = closed
        with self.assertRaisesRegex(OpeningRejected, "closed and cannot reopen"):
            m._opening_checks_off_metagraph(HOTKEY)
        m._elimination_client.is_hotkey_eliminated.return_value = True
        with self.assertRaisesRegex(OpeningRejected, "eliminated"):
            m._opening_checks_off_metagraph(HOTKEY)

    def test_an_unread_balance_stops_the_quote_only_before_the_burn_rules(self):
        m = bare_contract_manager()
        m._opening_checks = MagicMock(return_value=None)
        m.get_miner_collateral_balance = MagicMock(return_value=None)
        m._quote_balance_cache, m._quote_balance_cache_lock = {}, threading.Lock()
        m._metagraph_client = MagicMock()
        with patch("vali_objects.scoring.debt_based_scoring.DebtBasedScoring._convert_alpha_to_usd",
                   return_value=PRICE):
            self.assertEqual(m._opening_inputs(HOTKEY, for_quote=True, allow_unread_balance=True), (None, None, PRICE))
            with self.assertRaisesRegex(OpeningRejected, "could not be read"):
                m._opening_inputs(HOTKEY, for_quote=True)

    def test_balance_reads_failing_for_five_minutes_are_alerted(self):
        m = bare_contract_manager()
        m._alert = MagicMock()
        m._get_test_collateral_balance = MagicMock(return_value=None)
        m.collateral_manager = MagicMock(subtensor_endpoint="wss://test.finney.opentensor.ai:443")
        m.collateral_manager.balance_of.side_effect = ConnectionError("Internal server error")
        clock = [NOW_MS]
        with patch.object(TimeUtil, "now_in_millis", side_effect=lambda: clock[0]):
            for minutes in (0, 2, 5):
                m._alert.assert_not_called()
                clock[0] = NOW_MS + minutes * MINUTE_MS
                self.assertIsNone(m.get_miner_collateral_balance(HOTKEY, max_retries=1))
            m._alert.assert_called_once()
            self.assertIn("Chain reads of collateral balances have failed for 5 minutes on "
                          "wss://test.finney.opentensor.ai:443", m._alert.call_args.args[0])
            m.collateral_manager.balance_of.side_effect = None
            m.collateral_manager.balance_of.return_value = 10 * RAO
            self.assertEqual(m.get_miner_collateral_balance(HOTKEY, max_retries=1), 10.0)
        self.assertEqual(m._chain_read_failures, {})


def refusal_entry(**overrides) -> dict:
    return {"code": OpeningRefusalCode.SLOTS_FULL.value, "retry": True, "message": "All slots are taken",
            "refused_ms": NOW_MS, "burned_theta": LOCKED, "shortfall_theta": None, "burn_tx_hashes": [tx(1)],
            "burn_extrinsics": None, "coldkey": "5Coldkey", **overrides}


class TestABurnLostToElimination(unittest.TestCase):
    """The settler alerts once when a hotkey with a refused opening on its own burns is eliminated before it opens."""

    def setUp(self):
        m = bare_contract_manager()
        m._alert = MagicMock()
        m._elimination_client = MagicMock()
        m._elimination_client.get_elimination.return_value = None
        m._miner_account_client = MagicMock()
        m._miner_account_client.get_account.return_value = None
        m._burn_refusals[HOTKEY] = refusal_entry()
        self.m = m

    def test_alerted_once_when_the_hotkey_is_eliminated_before_its_account_opens(self):
        self.m.alert_lost_burns()
        self.m._alert.assert_not_called()
        self.m._elimination_client.get_elimination.return_value = {"reason": EliminationReason.DEREGISTERED.value}
        self.m.alert_lost_burns()
        self.assertEqual(self.m._alert.call_count, 1)
        alert = self.m._alert.call_args.args[0]
        for part in ("DEREGISTERED", f"{LOCKED:.4f} theta", tx(1), "5Coldkey", "never open an account"):
            self.assertIn(part, alert)
        entry = self.m._burn_refusals[HOTKEY]
        self.assertEqual(entry["lost_reason"], EliminationReason.DEREGISTERED.value)
        self.assertIsNotNone(entry["lost_ms"])
        self.m._save_burn_refusals.assert_called()
        self.m.alert_lost_burns()
        self.assertEqual(self.m._alert.call_count, 1)

    def test_burns_never_read_are_named_as_such(self):
        self.m._burn_refusals[HOTKEY] = refusal_entry(burned_theta=None, code=OpeningRefusalCode.CHAIN_READ_FAILED.value)
        self.m._elimination_client.get_elimination.return_value = {"reason": EliminationReason.DEREGISTERED.value}
        self.m.alert_lost_burns()
        self.assertIn("burns never read as counting", self.m._alert.call_args.args[0])

    def test_an_account_that_opened_is_not_a_lost_burn(self):
        self.m._elimination_client.get_elimination.return_value = {"reason": EliminationReason.DEREGISTERED.value}
        self.m._miner_account_client.get_account.return_value = SimpleNamespace(standard_account=burned())
        self.m.alert_lost_burns()
        self.m._alert.assert_not_called()
        self.assertNotIn("lost_ms", self.m._burn_refusals[HOTKEY])


class TestTheAccountStatus(unittest.TestCase):
    """standard_miner_account_status: public, so an account gives only its drawdown tier and how it ended."""

    def setUp(self):
        m = bare_contract_manager()
        m._elimination_client = MagicMock()
        m._elimination_client.get_elimination.return_value = None
        m._miner_account_client = MagicMock()
        m._miner_account_client.get_account.return_value = None
        m._challenge_period_client = MagicMock()
        m._challenge_period_client.has_miner.return_value = True
        self.m = m

    def _status(self, hotkey=HOTKEY):
        return self.m.standard_miner_account_status(hotkey)

    def _account(self, **overrides):
        self.m._miner_account_client.get_account.return_value = SimpleNamespace(standard_account=burned(**overrides))

    def test_none(self):
        self.assertEqual(self._status(), {"status": StandardAccountStatus.NONE.value})

    def test_pending_while_the_opening_on_deposited_collateral_is_confirmed(self):
        self.m._burn_intents[HOTKEY] = {"record": burned().to_dict()}
        status = self._status()
        self.assertEqual((status["status"], status["code"]),
                         (StandardAccountStatus.PENDING.value, OpeningRefusalCode.DEPOSIT_OPENING_PENDING.value))

    def test_pending_while_a_request_for_the_hotkey_runs_and_no_lock_is_made_for_a_read(self):
        lock = self.m._account_lock(HOTKEY)
        with lock:
            status = self._status()
        self.assertEqual((status["status"], status["code"]),
                         (StandardAccountStatus.PENDING.value, OpeningRefusalCode.BUSY.value))
        self.assertEqual(self._status()["status"], StandardAccountStatus.NONE.value)
        self._status("5SomeOtherHotkey")
        self.assertNotIn("5SomeOtherHotkey", self.m._account_locks)

    def test_refused_gives_the_refusal_and_the_burns_but_not_the_coldkey(self):
        self.m._burn_refusals[HOTKEY] = refusal_entry(shortfall_theta=0.01)
        self.assertEqual(self._status(), {
            "status": StandardAccountStatus.REFUSED.value, "code": OpeningRefusalCode.SLOTS_FULL.value, "retry": True,
            "message": "All slots are taken", "refused_ms": NOW_MS, "burned_theta": LOCKED, "shortfall_theta": 0.01,
            "burn_tx_hashes": [tx(1)], "burn_extrinsics": None})

    def test_an_eliminated_hotkey_with_a_refused_burn_has_lost_it(self):
        self.m._burn_refusals[HOTKEY] = refusal_entry()
        self.m._elimination_client.get_elimination.return_value = {"reason": EliminationReason.DEREGISTERED.value}
        status = self._status()
        self.assertEqual((status["status"], status["reason"], status["retry"], status["burn_lost"],
                          status["burned_theta"]),
                         (StandardAccountStatus.ELIMINATED.value, EliminationReason.DEREGISTERED.value, False, True,
                          LOCKED))

    def test_eliminated_with_nothing_on_record(self):
        self.m._elimination_client.get_elimination.return_value = {"reason": EliminationReason.DEREGISTERED.value}
        self.assertEqual(self._status(), {"status": StandardAccountStatus.ELIMINATED.value,
                                          "reason": EliminationReason.DEREGISTERED.value})

    def test_opened_gives_only_the_drawdown_tier(self):
        self._account()
        self.m._challenge_period_client.has_miner.return_value = False
        self.assertEqual(self._status(), {"status": StandardAccountStatus.OPENED.value,
                                          "drawdown_tier": burned().drawdown_tier, "needs_completion": True})
        # An opening running for an open account does not hide it
        with self.m._account_lock(HOTKEY):
            self.assertEqual(self._status()["status"], StandardAccountStatus.OPENED.value)

    def test_closed_by_its_miner_or_eliminated(self):
        closed = EliminationReason.ACCOUNT_CLOSED.value
        self._account(closed_at_ms=NOW_MS, closed_reason=closed)
        self.m._elimination_client.get_elimination.return_value = {"reason": closed}
        self.assertEqual(self._status()["status"], StandardAccountStatus.CLOSED.value)
        drawdown = EliminationReason.MAX_TOTAL_DRAWDOWN.value
        self._account(closed_at_ms=NOW_MS, closed_reason=drawdown)
        self.m._elimination_client.get_elimination.return_value = {"reason": drawdown}
        self.assertEqual(self._status(), {"status": StandardAccountStatus.ELIMINATED.value,
                                          "drawdown_tier": burned().drawdown_tier, "reason": drawdown})

    def test_only_the_mothership_answers(self):
        self.m.is_mothership = False
        self.assertIn("error", self._status())


class TestTheAccountStatusEndpoint(unittest.TestCase):

    def setUp(self):
        server = object.__new__(validator_rest_server.ValidatorRestServer)
        server._contract_client = create_autospec(ContractClient, instance=True)
        app = Flask(__name__)
        app.config['TESTING'] = True
        app.route("/account/status/<hotkey>", methods=["GET"])(server.account_status)
        self.status = server._contract_client.standard_miner_account_status
        self.client = app.test_client()

    def test_the_mothership_status_is_returned_as_given(self):
        self.status.return_value = {"status": "refused", "code": "slots_full", "retry": True}
        response = self.client.get("/account/status/5Hotkey")
        self.assertEqual((response.status_code, response.get_json()),
                         (200, {"status": "refused", "code": "slots_full", "retry": True}))
        self.status.assert_called_once_with("5Hotkey")

    def test_another_validator_or_no_answer_is_503(self):
        self.status.return_value = {"error": "Account status is only given by the mothership validator"}
        self.assertEqual(self.client.get("/account/status/5Hotkey").status_code, 503)
        self.status.side_effect = RuntimeError("down")
        self.assertEqual(self.client.get("/account/status/5Hotkey").status_code, 503)

if __name__ == "__main__":
    unittest.main()
