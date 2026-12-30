"""
A withdrawal's payout (vali_objects/contract/payout.py): the vault's transfer to the miner's coldkey, and what happens
to the balance when its success is not reported. The contract calls are mocked; the finalized chain is faked at the
substrate reads, one more block finalized every 12 seconds.
"""
import inspect
import itertools
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from bittensor_wallet import Keypair
from collateral_sdk import CollateralManager as SdkCollateralManager, Network
from collateral_sdk.errors import CriticalError, EVMError, SubtensorError

from vali_objects.contract import miner_burn, payout
from vali_objects.contract.payout import (
    PAYOUT_CONFIRM_S, PAYOUT_PERIOD_BLOCKS, CollateralManager, PayoutUnconfirmedError)
from vali_objects.vali_config import ValiConfig

COLDKEY, HOTKEY, VAULT = (Keypair.create_from_uri(uri).ss58_address for uri in ("//Alice", "//Bob", "//Charlie"))
NODE, ARCHIVE = "wss://node", ValiConfig.STANDARD_MINER_BURN_READ_ENDPOINTS[False][0]
SIGNED_ON = 1_000  # the finalized block when the transfer is signed
LAST_BLOCK = SIGNED_ON + PAYOUT_PERIOD_BLOCKS
AMOUNT = 25 * 10 ** 9
RAW = "0x" + bytes(range(60)).hex()
OTHERS = ["0x" + bytes([i] * 60).hex() for i in range(1, 4)]


def system(index, name):
    return {"extrinsic_idx": index, "event": {"module_id": "System", "event_id": name, "attributes": {}}}


class FakeChain:
    """The finalized chain, read through connect(url). Every block holds other extrinsics."""

    def __init__(self):
        self.finalized, self.now_s = SIGNED_ON, 0.0
        self.blocks, self.events = {}, {}
        self.down, self.pruned = set(), set()  # endpoints that cannot be reached, or serve no events
        self.newest = {}  # endpoint -> its newest block, when it is behind the finalized one
        self.connected, self.read, self.read_early = [], [], []

    def include(self, block, result, index=2):
        self.blocks[block] = OTHERS[:index] + [RAW] + OTHERS[index:]
        self.events[block] = [system(0, "ExtrinsicSuccess"), system(1, "ExtrinsicFailed"), system(index, result)]

    def connect(self, url):
        self.connected.append(url)
        if url in self.down:
            raise ConnectionError(f"{url} is down")

        def rpc_request(method, params):
            if method == "chain_getBlockHash":
                if params[0] > self.finalized:
                    self.read_early.append(params[0])
                return {"result": f"hash {params[0]}" if params[0] <= self.newest.get(url, params[0]) else None}
            assert method == "chain_getBlock"
            block = int(params[0].split()[1]) if params[0] else self.newest[url]  # without a hash, its newest one
            self.read.append(block)
            return {"result": {"block": {"extrinsics": self.blocks.get(block, OTHERS)}}}

        return SimpleNamespace(
            get_chain_finalised_head=lambda: f"hash {self.finalized}",
            get_block_number=lambda block_hash: int(block_hash.split()[1]),
            rpc_request=rpc_request,
            get_events=lambda block_hash: [] if url in self.pruned else self.events[int(block_hash.split()[1])],
            close=lambda: None,
        )

    def sleep(self, seconds):
        self.now_s += seconds
        self.finalized += 1


class TestPayout(unittest.TestCase):

    def setUp(self):
        self.chain = FakeChain()
        for target in (patch.object(miner_burn, "connect_substrate", side_effect=self.chain.connect),
                       patch.object(payout, "time", SimpleNamespace(sleep=self.chain.sleep,
                                                                    monotonic=lambda: self.chain.now_s))):
            target.start()
            self.addCleanup(target.stop)
        self.manager = m = object.__new__(CollateralManager)
        m.network = Network.MAINNET
        m._subtensor_api = MagicMock()
        m._subtensor_api.staking.get_stake.return_value = SimpleNamespace(rao=100 * 10 ** 9)
        m.balance_of = MagicMock(return_value=AMOUNT)
        self.calls = MagicMock()
        m.force_withdraw, m.force_deposit = self.calls.force_withdraw, self.calls.force_deposit
        self.substrate = m._subtensor_api.inner_subtensor.substrate
        self.substrate.url = NODE
        self.substrate.get_chain_finalised_head.side_effect = lambda: f"hash {self.chain.finalized}"
        self.substrate.get_block_number.side_effect = lambda block_hash: int(block_hash.split()[1])
        self.substrate.create_signed_extrinsic.return_value = SimpleNamespace(data=RAW)
        self.calls.attach_mock(self.substrate.submit_extrinsic, "submit")
        self.submit = self.substrate.submit_extrinsic
        self.submit.return_value = SimpleNamespace(is_success=True, error_message=None)
        self.wallet = MagicMock()

    def tearDown(self):
        self.assertEqual(self.chain.read_early, [])  # a block that is not final yet may still be replaced

    def _withdraw(self, **changes):
        return self.manager.withdraw(**{**dict(
            amount=AMOUNT, source_coldkey=COLDKEY, source_hotkey=HOTKEY, vault_stake=VAULT, vault_wallet=self.wallet,
            owner_address="owner", owner_private_key="key", wallet_password="password"), **changes})

    def _balance_reads(self, *reads):
        """What the balance reads as, one after the other, and the last from then on."""
        self.manager.balance_of.side_effect = itertools.chain(reads[:-1], itertools.repeat(reads[-1]))

    def _sequence(self):
        return [name for name, *_ in self.calls.method_calls]

    def _assert_put_back(self):
        self.calls.force_deposit.assert_called_once_with(address=HOTKEY, amount=AMOUNT, owner_address="owner",
                                                         owner_private_key="key")

    def test_a_transfer_that_reports_success_is_paid(self):
        self.assertEqual(self._withdraw().rao, AMOUNT)
        self.assertEqual(self._sequence(), ["force_withdraw", "submit"])
        self.assertEqual(self.calls.force_withdraw.call_args.kwargs["amount"], AMOUNT)
        self.assertEqual(self.calls.force_withdraw.call_args.kwargs["address"], HOTKEY)
        self.assertEqual(self.substrate.compose_call.call_args.kwargs, {
            "call_module": "SubtensorModule", "call_function": "transfer_stake",
            "call_params": {"destination_coldkey": COLDKEY, "hotkey": VAULT, "origin_netuid": 8,
                            "destination_netuid": 8, "alpha_amount": AMOUNT}})
        signed = self.substrate.create_signed_extrinsic.call_args.kwargs
        self.assertEqual(signed["era"], {"period": PAYOUT_PERIOD_BLOCKS, "current": SIGNED_ON})
        self.assertIs(signed["keypair"], self.wallet.get_coldkey.return_value)
        self.wallet.get_coldkey.assert_called_once_with("password")
        self.assertEqual(self.chain.connected, [])

    def test_a_transfer_whose_reply_was_lost_is_paid_once_it_is_on_the_chain(self):
        self.submit.side_effect = ConnectionError("connection closed")
        for block in (SIGNED_ON + 1, SIGNED_ON + 5, LAST_BLOCK - 1):
            with self.subTest(block=block):
                self.chain.finalized = SIGNED_ON
                self.chain.blocks.clear()
                self.chain.include(block, "ExtrinsicSuccess")
                self.assertEqual(self._withdraw().rao, AMOUNT)
                self.assertEqual(self.chain.finalized, block)  # known as soon as its block is final
        self.calls.force_deposit.assert_not_called()

    def test_a_failure_reported_from_a_block_that_was_replaced_is_read_again_once_final(self):
        self.submit.return_value = SimpleNamespace(is_success=False, error_message={"name": "NotEnoughStake"})
        self.chain.include(SIGNED_ON + 3, "ExtrinsicSuccess")
        self.assertEqual(self._withdraw().rao, AMOUNT)
        self.calls.force_deposit.assert_not_called()

    def test_a_transfer_that_failed_on_the_chain_is_put_back(self):
        self.submit.return_value = SimpleNamespace(is_success=False, error_message={"name": "NotEnoughStake"})
        self.chain.include(SIGNED_ON + 2, "ExtrinsicFailed")
        with self.assertRaisesRegex(SubtensorError, "NotEnoughStake"):
            self._withdraw()
        self._assert_put_back()
        self.assertEqual(self.chain.finalized, SIGNED_ON + 2)

    def test_a_transfer_that_never_landed_is_put_back_only_once_it_has_expired(self):
        self.submit.side_effect = ConnectionError("connection closed")
        finalized_when_put_back = []
        self.calls.force_deposit.side_effect = lambda **_: finalized_when_put_back.append(self.chain.finalized)
        with self.assertRaisesRegex(SubtensorError, "connection closed"):
            self._withdraw()
        self._assert_put_back()
        self.assertEqual(finalized_when_put_back, [LAST_BLOCK])
        # Every block it could be in, once
        self.assertEqual(self.chain.read, list(range(SIGNED_ON + 1, LAST_BLOCK + 1)))

    def test_nothing_is_put_back_while_the_outcome_cannot_be_read(self):
        self.submit.side_effect = ConnectionError("connection closed")
        self.chain.down = {NODE, ARCHIVE}
        with self.assertRaises(PayoutUnconfirmedError) as raised:
            self._withdraw()
        self.assertIsInstance(raised.exception, CriticalError)
        for detail in (str(AMOUNT), COLDKEY, miner_burn.extrinsic_hash(RAW), str(SIGNED_ON + 1), str(LAST_BLOCK)):
            self.assertIn(detail, str(raised.exception))
        self.calls.force_deposit.assert_not_called()
        self.assertGreaterEqual(self.chain.now_s, PAYOUT_CONFIRM_S)

        # Nor when it is in a block whose events no node serves, or a halted chain has not reached its last block
        self.chain.down, self.chain.pruned, self.chain.finalized = set(), {NODE, ARCHIVE}, SIGNED_ON
        self.chain.include(SIGNED_ON + 1, "ExtrinsicSuccess")
        with self.assertRaises(PayoutUnconfirmedError):
            self._withdraw()
        self.chain.blocks.clear()
        self.chain.finalized = SIGNED_ON
        with patch.object(self.chain, "finalized", SIGNED_ON), \
                patch.object(payout, "time", SimpleNamespace(sleep=self._sleep_on_a_halted_chain,
                                                             monotonic=lambda: self.chain.now_s)):
            with self.assertRaises(PayoutUnconfirmedError):
                self._withdraw()
        self.calls.force_deposit.assert_not_called()

    def _sleep_on_a_halted_chain(self, seconds):
        self.chain.now_s += seconds

    def test_either_node_is_enough(self):
        self.submit.side_effect = ConnectionError("connection closed")
        for trouble in ("down", "pruned"):
            for node in (NODE, ARCHIVE):
                with self.subTest(trouble=trouble, node=node):
                    self.chain.down, self.chain.pruned, self.chain.finalized = set(), set(), SIGNED_ON
                    setattr(self.chain, trouble, {node})
                    self.chain.include(SIGNED_ON + 1, "ExtrinsicSuccess")
                    self.assertEqual(self._withdraw().rao, AMOUNT)
        self.calls.force_deposit.assert_not_called()

    def test_a_block_a_node_does_not_have_is_read_from_the_other(self):
        def lose_the_reply(*_, **__):
            self.chain.finalized += 3
            raise ConnectionError("connection closed")

        self.submit.side_effect = lose_the_reply
        self.chain.newest = {NODE: SIGNED_ON + 1}
        self.chain.include(SIGNED_ON + 2, "ExtrinsicSuccess")
        self.assertEqual(self._withdraw().rao, AMOUNT)
        self.calls.force_deposit.assert_not_called()

    def test_testnet_is_read_from_its_own_endpoint(self):
        self.manager.network = Network.TESTNET
        self.submit.side_effect = ConnectionError("connection closed")
        self.chain.include(SIGNED_ON + 2, "ExtrinsicSuccess")
        self._withdraw()
        self.assertEqual(set(self.chain.connected), {NODE, ValiConfig.STANDARD_MINER_BURN_READ_ENDPOINTS[True][0]})
        self.assertEqual(self.substrate.compose_call.call_args.kwargs["call_params"]["origin_netuid"], 116)

    def test_what_was_never_sent_is_put_back_at_once(self):
        stake = self.manager._subtensor_api.staking.get_stake
        failures = {
            "vault stake": lambda: setattr(stake, "return_value", SimpleNamespace(rao=AMOUNT - 1)),
            "node down": lambda: setattr(self.substrate.compose_call, "side_effect", ConnectionError("node down")),
            "wrong password": lambda: setattr(self.wallet.get_coldkey, "side_effect", ValueError("wrong password")),
        }
        for error, fail in failures.items():
            with self.subTest(error=error):
                self.calls.reset_mock()
                fail()
                with self.assertRaisesRegex(SubtensorError, error):
                    self._withdraw()
                self._assert_put_back()
                self.submit.assert_not_called()
                stake.return_value = SimpleNamespace(rao=AMOUNT)
                self.substrate.compose_call.side_effect = None
        self.assertEqual(self.chain.connected, [])

    def test_a_balance_that_cannot_be_put_back_is_critical(self):
        self.submit.side_effect = ConnectionError("connection closed")
        self.calls.force_deposit.side_effect = EVMError("no receipt")
        self._balance_reads(AMOUNT, 0)
        with self.assertRaises(CriticalError) as raised:
            self._withdraw()
        self.assertNotIsInstance(raised.exception, PayoutUnconfirmedError)
        self.assertIn("no receipt", str(raised.exception))
        self.assertIn("connection closed", str(raised.exception))

        # It is back, only its receipt was not seen
        self._balance_reads(AMOUNT, 0, AMOUNT)
        with self.assertRaisesRegex(SubtensorError, "connection closed"):
            self._withdraw()

    def test_an_amount_taken_without_its_receipt_is_paid_once_it_is_off_the_balance(self):
        self.calls.force_withdraw.side_effect = EVMError("no receipt")
        self._balance_reads(AMOUNT, AMOUNT, ConnectionError("too many requests"), 0)
        self.assertEqual(self._withdraw().rao, AMOUNT)
        self.assertEqual(self._sequence(), ["force_withdraw", "submit"])

        # Nothing is paid when the balance does not tell, and an operator hears of it
        down = ConnectionError("node down")
        for reads in ((down,), (AMOUNT, down), (AMOUNT - 1,)):
            with self.subTest(reads=reads):
                self.calls.reset_mock()
                self._balance_reads(AMOUNT, *reads)
                with self.assertRaisesRegex(CriticalError, "nothing was paid") as raised:
                    self._withdraw()
                self.assertNotIsInstance(raised.exception, PayoutUnconfirmedError)
                self.assertEqual(self._sequence(), ["force_withdraw"])

    def test_nothing_is_transferred_unless_the_contract_took_the_amount(self):
        self.calls.force_withdraw.side_effect = EVMError("no receipt")
        with self.assertRaisesRegex(EVMError, "no receipt"):
            self._withdraw()
        self.assertEqual(self._sequence(), ["force_withdraw"])

        self.calls.reset_mock(side_effect=True)
        for changes in ({"amount": 0}, {"amount": AMOUNT + 1}, {"source_coldkey": "5bad"}, {"source_hotkey": "5bad"},
                        {"vault_stake": "5bad"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self._withdraw(**changes)
        self.assertEqual(self._sequence(), [])

    def test_it_is_called_as_the_sdk_s(self):
        self.assertEqual(list(inspect.signature(CollateralManager.withdraw).parameters),
                         list(inspect.signature(SdkCollateralManager.withdraw).parameters))


class TestContractCallsSignedOnce(unittest.TestCase):
    """force_withdraw and force_deposit sign the contract call once and send only that transaction, however many times
    they retry. Web3 is mocked."""

    def setUp(self):
        self.web3 = MagicMock()
        self.eth = self.web3.eth
        self.eth.get_transaction_count.return_value = 7
        self.signed = SimpleNamespace(raw_transaction=b"raw", hash=MagicMock(hex=lambda: "0xhash"))
        self.eth.account.sign_transaction.return_value = self.signed
        self.web3_class = web3_class = MagicMock(return_value=self.web3)
        for target in (patch.object(payout, "Web3", web3_class),
                       patch.object(payout, "time", SimpleNamespace(sleep=lambda _: None, monotonic=lambda: 0.0))):
            target.start()
            self.addCleanup(target.stop)
        self.manager = m = object.__new__(CollateralManager)
        m.network = Network.MAINNET
        m.evm_endpoint = "http://collateral-node:9944"
        m.program_address, m.abi = "0xcontract", []

    def _calls(self):
        return {"force_withdraw": self.manager.force_withdraw, "force_deposit": self.manager.force_deposit}.items()

    def _assert_signed_once(self, sends):
        self.eth.account.sign_transaction.assert_called_once()
        self.assertEqual(self.eth.send_raw_transaction.call_args_list, [unittest.mock.call(b"raw")] * sends)

    def test_a_receipt_lost_on_the_first_send_is_waited_for_on_the_same_transaction(self):
        for name, call in self._calls():
            with self.subTest(name):
                self.setUp()
                self.eth.send_raw_transaction.side_effect = [None, ValueError("already known")]
                self.eth.wait_for_transaction_receipt.side_effect = [TimeoutError("no receipt"), {"status": 1}]
                call(address=HOTKEY, amount=AMOUNT, owner_address="owner", owner_private_key="key")
                self._assert_signed_once(sends=2)
                self.assertEqual(self.eth.get_transaction_count.call_count, 1)

    def test_no_receipt_on_any_send_is_an_evm_error_after_one_signing(self):
        for name, call in self._calls():
            with self.subTest(name):
                self.setUp()
                self.eth.wait_for_transaction_receipt.side_effect = TimeoutError("no receipt")
                self.eth.get_transaction_receipt.side_effect = Exception("not found")
                with self.assertRaises(EVMError):
                    call(address=HOTKEY, amount=AMOUNT, owner_address="owner", owner_private_key="key", max_retries=3)
                self._assert_signed_once(sends=3)

    def test_a_receipt_found_after_the_retries_counts(self):
        self.eth.wait_for_transaction_receipt.side_effect = TimeoutError("no receipt")
        self.eth.get_transaction_receipt.return_value = {"status": 1}
        self.manager.force_withdraw(address=HOTKEY, amount=AMOUNT, owner_address="owner", owner_private_key="key")
        self._assert_signed_once(sends=3)

    def test_a_reverted_call_is_an_evm_error_and_is_not_sent_again(self):
        self.eth.wait_for_transaction_receipt.return_value = {"status": 0}
        with self.assertRaises(EVMError):
            self.manager.force_deposit(address=HOTKEY, amount=AMOUNT, owner_address="owner", owner_private_key="key")
        self._assert_signed_once(sends=1)

    def test_a_call_that_cannot_be_signed_sends_nothing(self):
        self.eth.get_transaction_count.side_effect = ConnectionError("node down")
        with self.assertRaises(EVMError):
            self.manager.force_withdraw(address=HOTKEY, amount=AMOUNT, owner_address="owner", owner_private_key="key")
        self.eth.send_raw_transaction.assert_not_called()

    def test_they_are_sent_through_the_manager_s_endpoint(self):
        """A manager on the collateral node sends them there, as the SDK's other calls, not to the public endpoint."""
        for name, call in self._calls():
            with self.subTest(name):
                self.setUp()
                self.eth.wait_for_transaction_receipt.return_value = {"status": 1}
                call(address=HOTKEY, amount=AMOUNT, owner_address="owner", owner_private_key="key")
                self.web3_class.HTTPProvider.assert_called_once_with("http://collateral-node:9944")

    def test_they_are_called_as_the_sdk_s(self):
        for name in ("force_withdraw", "force_deposit"):
            self.assertEqual(list(inspect.signature(getattr(CollateralManager, name)).parameters),
                             list(inspect.signature(getattr(SdkCollateralManager, name)).parameters))


if __name__ == "__main__":
    unittest.main()
