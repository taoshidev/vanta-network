"""POST /collateral/deposit: a call to the contract server that fails (a timeout included) leaves the deposit's outcome
unknown, answered 503 with outcome_unknown, and vanta-cli tells the miner to check the balance before sending again."""
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from flask import Flask
from typer.testing import CliRunner

from shared_objects.rpc.rpc_client_base import RPCCallTimeoutError
from vanta_api.validator_rest_server import ValidatorRestServer
from vanta_cli import main
from vanta_cli.src.commands import collateral


class TestDepositEndpoint(unittest.TestCase):

    def setUp(self):
        server = object.__new__(ValidatorRestServer)
        server.check_vanta_cli_version = MagicMock(return_value=None)
        server._contract_client = MagicMock()
        self.server = server
        app = Flask(__name__)
        app.route("/collateral/deposit", methods=["POST"])(server.deposit_collateral)
        self.client = app.test_client()

    def _deposit(self):
        return self.client.post("/collateral/deposit", json={"extrinsic": "ab" * 8, "version": "9.9.9"})

    def test_a_processed_deposit_is_returned_as_is(self):
        self.server._contract_client.process_deposit_request.return_value = {"successfully_processed": True,
                                                                             "error_message": ""}
        response = self._deposit()
        self.assertEqual((response.status_code, response.get_json()["successfully_processed"]), (200, True))

    def test_a_call_that_fails_or_times_out_is_503_outcome_unknown(self):
        for error in (RPCCallTimeoutError("ContractServer", "process_deposit_request_rpc", 600.0),
                      ConnectionError("lost")):
            with self.subTest(error=type(error).__name__):
                self.server._contract_client.process_deposit_request.side_effect = error
                response = self._deposit()
                self.assertEqual(response.status_code, 503)
                body = response.get_json()
                self.assertTrue(body["outcome_unknown"])
                self.assertIn("may still land", body["error"])


class TestCliDepositOutcome(unittest.TestCase):

    def _deposit(self, answer):
        """`vanta collateral deposit` with the validator answering `answer` (None: no JSON answer, or no answer)."""
        manager = MagicMock()
        manager.balance_of.return_value = 0
        stake = SimpleNamespace(hotkey_ss58="hotkey", netuid=8, stake=10.0, locked=0.0, is_registered=True)
        manager.subtensor_api.staking.get_stake_info_for_coldkey.return_value = [stake]
        manager.encode_extrinsic.return_value = b"\xab"
        sdk = SimpleNamespace(CollateralManager=MagicMock(return_value=manager),
                              Network=SimpleNamespace(TESTNET="test", MAINNET="main"))
        wallet = MagicMock()
        wallet.hotkey.ss58_address = "hotkey"
        wallet.get_coldkey.return_value = SimpleNamespace(ss58_address="coldkey")
        with patch.dict(sys.modules, {"collateral_sdk": sdk}), \
                patch.object(collateral, "wallet_ask", return_value=wallet), \
                patch.object(collateral.getpass, "getpass", return_value="password"), \
                patch.object(collateral, "make_api_request", return_value=answer):
            result = CliRunner().invoke(main.app, ["collateral", "deposit", "--amount", "5"], input="y\n")
        return " ".join(result.output.split())

    def test_an_unconfirmed_deposit_tells_the_miner_to_check_the_balance(self):
        for answer in (None, {"error": "not confirmed", "outcome_unknown": True}):
            with self.subTest(answer=answer):
                output = self._deposit(answer)
                self.assertIn("may still land", output)
                self.assertIn("vanta collateral list", output)

    def test_a_refused_or_processed_deposit_says_so(self):
        self.assertIn("Deposit failed: bad extrinsic",
                      self._deposit({"successfully_processed": False, "error_message": "bad extrinsic"}))
        self.assertIn("Deposited 5.0 Theta", self._deposit({"successfully_processed": True, "error_message": ""}))
