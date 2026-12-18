"""
A standard account opened on a burn the miner made itself (vali_objects/contract/miner_burn.py): the miner, or a
terminal or permissionless entity miner on its behalf, burns theta from an EVM wallet through the staking precompile on
the hotkey it opens, and sends the transaction hashes with the coldkey-signed opening. The mothership reads the burn
from the chain (a finalized status-1 receipt, then the AlphaBurned events of the same extrinsic on that hotkey and
subnet) and opens on it, signing and sending nothing. The deposit route (vanta-cli, the mothership burning out of the
collateral contract) is unchanged and tested in test_standard_miner_burned_collateral.py. The chain is faked at the
web3 and substrate reads.
"""
import json
import threading
import unittest
import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from bittensor_wallet import Keypair
from web3.exceptions import TransactionNotFound

from tests.vali_tests.base_objects.test_base import TestBase
from tests.vali_tests.test_standard_miner_burned_collateral import (HOTKEY, LOCKED, NOW_MS, PRICE, bare_contract_manager,
                                                                    burned, record)
from tests.vali_tests.test_standard_miner_open_endpoint import NO_BURN_NO_REFERRAL, _client
from time_util.time_util import TimeUtil
from vali_objects.contract import miner_burn
from vali_objects.miner_account.standard_miner import OpeningRejected, StandardMinerAccount
from vali_objects.vali_config import ValiConfig

NETUID = 8
CUTOFF = ValiConfig.standard_miner_cutoff_block(False)
BLOCK = CUTOFF + 200_000
RAO = 10 ** 9
EVM_ACCOUNT = "5HZ2P3CGAxvGffCGsHhmy22ugSuwRjzuoSjaSK3cegXccnn9"  # the burning wallet's mapped account; never checked
OTHER_HOTKEY = "another_hotkey"


def tx(n: int) -> str:
    return "0x" + f"{n:064x}"


def executed(index: int, tx_hash: str) -> dict:
    """An Ethereum.Executed event as the chain returns it (attributes a dict)."""
    return {"phase": {"ApplyExtrinsic": index}, "extrinsic_idx": index,
            "event": {"module_id": "Ethereum", "event_id": "Executed",
                      "attributes": {"from": "0x11c406ea8d72925a9f6fd6a7d08711f0ac626c68",
                                     "to": "0x0000000000000000000000000000000000000805",
                                     "transaction_hash": tx_hash, "exit_reason": {"Succeed": "Returned"},
                                     "extra_data": "0x"}}}


def alpha_burned(index: int, rao: int, hotkey: str = HOTKEY, netuid: int = NETUID) -> dict:
    """A SubtensorModule.AlphaBurned event as the chain returns it (attributes a tuple)."""
    return {"phase": {"ApplyExtrinsic": index}, "extrinsic_idx": index,
            "event": {"module_id": "SubtensorModule", "event_id": "AlphaBurned",
                      "attributes": (EVM_ACCOUNT, hotkey, rao, netuid)}}


class FakeChain:
    """The web3 and substrate reads of a few blocks: receipts by hash, the finalized head, block hashes, events."""

    def __init__(self, finalized: int = BLOCK + 10):
        self.receipts, self.events, self.finalized = {}, {}, finalized
        self.forked = set()  # blocks whose canonical hash is not the receipt's
        self.eth = SimpleNamespace(get_transaction_receipt=self._receipt, get_block=self._block)

    def burn(self, tx_hash: str, *events, block: int = BLOCK, index: int = 3, status: int = 1):
        self.receipts[tx_hash] = {"status": status, "blockNumber": block, "blockHash": f"0xb{block}"}
        self.events.setdefault(block, []).extend([executed(index, tx_hash), *events])

    def _receipt(self, tx_hash):
        if tx_hash not in self.receipts:
            raise TransactionNotFound(tx_hash)
        return self.receipts[tx_hash]

    def _block(self, which):
        if which == "finalized":
            return {"number": self.finalized}
        return {"hash": f"0xfork{which}" if which in self.forked else f"0xb{which}"}

    def get_block_hash(self, number):
        return f"0xb{number}"

    def get_events(self, block_hash):
        return self.events.get(int(block_hash[3:]), [])


class TestReadingABurn(unittest.TestCase):

    def setUp(self):
        self.chain = FakeChain()

    def _read(self, *hashes, hotkey=HOTKEY, netuid=NETUID, min_block=CUTOFF):
        return miner_burn.read_burns(hashes, hotkey, netuid, self.chain, self.chain, min_block)

    def test_the_alpha_burned_on_the_hotkey_and_subnet_in_the_same_extrinsic_counts(self):
        self.chain.burn(tx(1), alpha_burned(3, 5 * RAO), alpha_burned(3, RAO // 2),
                        alpha_burned(3, 7 * RAO, hotkey=OTHER_HOTKEY), alpha_burned(3, 7 * RAO, netuid=9),
                        alpha_burned(4, 7 * RAO))  # another extrinsic of the block
        self.assertEqual(self._read(tx(1)), 5 * RAO + RAO // 2)
        self.chain.burn(tx(2), alpha_burned(5, 2 * RAO), index=5)
        self.assertEqual(self._read(tx(1), tx(2)), 7 * RAO + RAO // 2)

    def test_a_burn_on_another_hotkey_or_subnet_counts_for_nothing(self):
        self.chain.burn(tx(1), alpha_burned(3, 5 * RAO, hotkey=OTHER_HOTKEY), alpha_burned(3, 5 * RAO, netuid=9))
        with self.assertRaisesRegex(miner_burn.BurnRejected, "burned no theta on hotkey"):
            self._read(tx(1))
        # The other hotkey can use it
        self.assertEqual(self._read(tx(1), hotkey=OTHER_HOTKEY), 5 * RAO)

    def test_one_transaction_burning_on_several_hotkeys_credits_each_only_its_own(self):
        # One wallet (a coldkey's many hotkeys, or a PEM onboarding traders) burns for two hotkeys in one transaction
        self.chain.burn(tx(1), alpha_burned(3, 5 * RAO), alpha_burned(3, 7 * RAO, hotkey=OTHER_HOTKEY))
        self.assertEqual(self._read(tx(1)), 5 * RAO)
        self.assertEqual(self._read(tx(1), hotkey=OTHER_HOTKEY), 7 * RAO)

    def test_a_burn_that_is_missing_failed_or_not_final_is_refused(self):
        with self.assertRaisesRegex(miner_burn.BurnRejected, "not on chain"):
            self._read(tx(1))
        self.chain.burn(tx(1), alpha_burned(3, 5 * RAO), status=0)
        with self.assertRaisesRegex(miner_burn.BurnRejected, "failed on chain"):
            self._read(tx(1))
        self.chain.burn(tx(2), alpha_burned(3, 5 * RAO), block=self.chain.finalized + 1)
        with self.assertRaisesRegex(miner_burn.BurnRejected, "not final yet"):
            self._read(tx(2))
        self.chain.burn(tx(3), alpha_burned(3, 5 * RAO), block=BLOCK + 1)
        self.chain.forked.add(BLOCK + 1)  # the receipt's block is not the finalized chain's
        with self.assertRaisesRegex(miner_burn.BurnRejected, "not final yet"):
            self._read(tx(3))
        # Every transaction must count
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
        self.chain.receipts[tx(1)] = {"status": 1, "blockNumber": BLOCK, "blockHash": f"0xb{BLOCK}"}  # no events
        with self.assertRaisesRegex(miner_burn.BurnRejected, "could not be read") as caught:
            self._read(tx(1))
        self.assertIsNotNone(caught.exception.__cause__)
        self.chain.eth.get_transaction_receipt = MagicMock(side_effect=TimeoutError("read timed out"))
        with self.assertRaisesRegex(miner_burn.BurnRejected, "could not be read") as caught:
            self._read(tx(2))
        self.assertIsNotNone(caught.exception.__cause__)

    def test_transaction_hashes_are_normalized(self):
        lower = tx(0xAB)
        self.assertEqual(miner_burn.normalize_tx_hash(lower.upper().replace("0X", "0x")), lower)
        self.assertEqual(miner_burn.normalize_tx_hash(lower[2:]), lower)
        self.assertEqual(miner_burn.normalize_tx_hash(f" {lower} "), lower)
        for bad in (None, 5, "", "0x12", lower + "0", "0x" + "g" * 64, [lower]):
            with self.subTest(bad=bad):
                self.assertIsNone(miner_burn.normalize_tx_hash(bad))


class TestOpeningOnTheMinersBurn(TestBase):
    """open_standard_miner_account with burn_tx_hashes, on the bare manager of the deposit route's tests."""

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
        m._burn_read_lock = threading.Lock()
        m._burn_substrate = "a connection"
        m._burn_substrate_url = None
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

    def _open(self, *hashes, netuid=NETUID):
        return self.m.open_standard_miner_account(HOTKEY, 3, netuid=netuid, burn_tx_hashes=list(hashes))

    def test_an_account_opens_on_the_theta_the_miner_burned_with_nothing_signed_or_sent(self):
        self.chain.burn(tx(1), alpha_burned(3, int(LOCKED * RAO)))
        opened, message, account = self._open(tx(1))
        self.assertTrue(opened, message)
        self.assertEqual(account["burned_theta"], LOCKED)
        self.assertEqual(list(account["burn_tx_hashes"]), [tx(1)])
        self.assertIn(f"on the {LOCKED:.4f} theta you burned", message)
        self.assertIn(f"${LOCKED * PRICE:,.2f}, refunded", message)
        self.assertEqual(self.m._standard_miner_opening.call_args.kwargs, {"collateral_theta": LOCKED})
        # Written under the opening turn, so the slot is held, and again (idempotent) as the opening completes
        written = self.m._miner_account_client.open_standard_account.call_args_list
        self.assertEqual([call.args[1].burn_tx_hashes for call in written], [(tx(1),), (tx(1),)])
        self.m._trade_all_markets.assert_called_with(HOTKEY)
        self.assertEqual(self.m._burn_intents, {})
        self.assertEqual(self.m._opening_generation, 1)

    def test_burns_in_several_transactions_add_up_and_a_burn_above_the_cost_is_not_counted(self):
        self.chain.burn(tx(1), alpha_burned(3, 4 * RAO))
        self.chain.burn(tx(2), alpha_burned(5, 2 * RAO), index=5)
        opened, message, account = self._open(tx(1), tx(2), tx(1))  # a hash sent twice counts once
        self.assertTrue(opened, message)
        self.assertEqual(self.m._standard_miner_opening.call_args.kwargs, {"collateral_theta": 6.0})
        self.assertEqual(account["burned_theta"], LOCKED)  # the cost: what the account needed
        self.assertEqual(list(account["burn_tx_hashes"]), [tx(1), tx(2)])
        self.assertIn("the 1.0000 theta burned above what the account needed is not part of its cost", message)

    def test_a_burn_that_does_not_open_the_account_now_stays_the_hotkeys_for_a_retry(self):
        self.chain.burn(tx(1), alpha_burned(3, int(LOCKED * RAO)))
        self.refusal = "All 2,300 standard account slots are taken"
        opened, message, _ = self._open(tx(1))
        self.assertFalse(opened)
        self.assertIn("slots are taken", message)
        self.assertIn(f"Your burn of {LOCKED:.4f} theta stays this hotkey's", message)
        self.m._miner_account_client.open_standard_account.assert_not_called()
        opened, message, account = self._open(tx(1))
        self.assertTrue(opened, message)
        self.assertEqual(list(account["burn_tx_hashes"]), [tx(1)])

    def test_a_burn_that_does_not_count_is_refused_before_the_opening_turn(self):
        self.chain.burn(tx(1), alpha_burned(3, int(LOCKED * RAO), hotkey=OTHER_HOTKEY))
        opened, message, _ = self._open(tx(1))
        self.assertFalse(opened)
        self.assertIn("burned no theta on hotkey", message)
        self.assertNotIn("stays this hotkey's", message)
        opened, message, _ = self._open(tx(9))
        self.assertIn("not on chain", message)
        self.m._standard_miner_opening.assert_not_called()

    def test_the_request_must_sign_this_subnet_and_carry_hashes_it_can_read(self):
        self.chain.burn(tx(1), alpha_burned(3, int(LOCKED * RAO)))
        for netuid in (None, 116, True, "8"):
            with self.subTest(netuid=netuid):
                opened, message, _ = self._open(tx(1), netuid=netuid)
                self.assertFalse(opened)
                self.assertIn("must sign the subnet it is for (netuid 8)", message)
        opened, message, _ = self._open("0x12")
        self.assertIn("is not a transaction hash", message)
        opened, message, _ = self._open(*(tx(n) for n in range(ValiConfig.STANDARD_MINER_MAX_BURN_TXS + 1)))
        self.assertIn(f"at most {ValiConfig.STANDARD_MINER_MAX_BURN_TXS} burn transactions", message)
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
        self.chain.receipts[tx(1)] = {"status": 1, "blockNumber": BLOCK, "blockHash": f"0xb{BLOCK}"}  # no events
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

    def test_an_account_already_open_is_finished_without_reading_the_burns(self):
        self.m._opening_checks.return_value = burned()
        self.m._standard_miner_opening.side_effect = lambda hotkey, tier, *terms: (burned(), True)
        opened, message, _ = self._open(tx(1))
        self.assertTrue(opened, message)
        self.m._burn_web3.assert_not_called()

    def test_reads_wait_their_turn_for_a_bounded_time(self):
        self.chain.burn(tx(1), alpha_burned(3, int(LOCKED * RAO)))
        self.m.OPENING_LOCK_WAIT_S = 0.01
        with self.m._burn_read_lock:
            opened, message, _ = self._open(tx(1))
        self.assertFalse(opened)
        self.assertIn("Other burns are being read", message)
        self.assertTrue(self._open(tx(1))[0])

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

    def _body(self, signed=None, **after_signing):
        fields = {"leverage_tier": 3, "miner_coldkey": self.coldkey.ss58_address,
                  "miner_hotkey": self.hotkey.ss58_address, "nonce": uuid.uuid4().hex,
                  "timestamp": TimeUtil.now_in_millis(), **(signed or {})}
        message = json.dumps({**fields, "action": "account_open"}, sort_keys=True).encode("utf-8")
        body = {**fields, "signature": self.coldkey.sign(message).hex(), "version": ValiConfig.VANTA_CLI_MINIMUM_VERSION}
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

    def test_the_burns_are_bound_by_the_signature(self):
        self.assertEqual(self._post(self._body(signed={"netuid": 8}, burn_tx_hashes=[tx(1)]))[0], 401)
        self.assertEqual(self._post(self._body(signed={"netuid": 8, "burn_tx_hashes": [tx(1)]},
                                               burn_tx_hashes=[tx(2)]))[0], 401)
        self.opening.assert_not_called()

    def test_malformed_burns_are_400(self):
        too_many = [tx(n) for n in range(ValiConfig.STANDARD_MINER_MAX_BURN_TXS + 1)]
        for burns in ([], tx(1), [tx(1), "0x12"], [5], too_many, None):
            with self.subTest(burns=burns):
                status, reply = self._post(self._body(signed={"burn_tx_hashes": burns, "netuid": 8}))
                self.assertEqual(status, 400, reply)
                self.assertIn("burn_tx_hashes", reply["error"])
        self.opening.assert_not_called()


class TestTheRecordAndTheQuote(unittest.TestCase):

    def test_the_burn_hashes_survive_the_record_round_trip(self):
        rec = burned(burn_tx_hashes=[tx(1), tx(2)])
        self.assertEqual(rec.burn_tx_hashes, (tx(1), tx(2)))
        again = StandardMinerAccount.from_dict(json.loads(json.dumps(rec.to_dict())))
        self.assertEqual(again, rec)
        self.assertIsNone(record().burn_tx_hashes)
        for bad in ("0xabc", [], [""], [5]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                burned(burn_tx_hashes=bad)

    def test_the_quote_gives_each_size_the_theta_to_burn(self):
        m = bare_contract_manager()
        m._opening_inputs = MagicMock(return_value=(None, 0.0, PRICE))  # nothing deposited
        m._tiers_active = MagicMock(return_value=True)
        m._cached_open_account_count = MagicMock(return_value=0)
        m._owner_coldkey = MagicMock(return_value=None)
        m._cached_promo_usage = MagicMock(return_value=(0, frozenset()))
        with patch.object(ValiConfig, "STANDARD_MINER_BURN_START_MS", NOW_MS):
            quote = m.quote_standard_miner_opening(HOTKEY, 3)
        self.assertTrue(quote["miner_burn_accepted"])
        for tier, terms in quote["tiers"].items():
            for size in terms["sizes"]:
                with self.subTest(tier=tier, size=size["account_size"]):
                    self.assertFalse(size["can_open"])  # by deposit
                    self.assertAlmostEqual(size["burn_theta"], size["account_size"] * terms["collateral_pct"] / PRICE)
        with patch.object(ValiConfig, "STANDARD_MINER_BURN_START_MS", None):
            self.assertFalse(m.quote_standard_miner_opening(HOTKEY, 3)["miner_burn_accepted"])


if __name__ == "__main__":
    unittest.main()
