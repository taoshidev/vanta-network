"""
`vanta account open`, run through the real command with the wallet, the network and the password mocked: the opening
quote comes first, then the drawdown tier, the password and the confirmation. The request signs the chosen tier with the
percentage the quote gave it, and nothing is sent without a quote.
"""
import json
import unittest
from unittest.mock import MagicMock, patch

from bittensor_wallet import Keypair
from typer.testing import CliRunner

from vanta_cli import main
from vanta_cli.src.commands import account


def _terms(daily, static, pct, size=None, reason=None):
    """A quoted tier: $800 of collateral (8 theta at $100) opens size at pct, or cannot open for reason."""
    opens = reason is None
    return {"daily_loss_limit": daily, "drawdown_limit": static, "grow_daily_loss_limit": 0.03,
            "grow_eod_drawdown_limit": 0.05, "collateral_pct": pct, "account_size": size if opens else None,
            "locked_theta": 8.0 if opens else None, "can_open": opens, "reason": reason}


QUOTE = {"can_open": True, "rules_active": True, "theta_price_usd": 100.0, "collateral_theta": 8.0,
         "open_accounts": 1840, "slot_cap": 2300, "over_cap": False,
         "tiers": {"standard": _terms(0.03, 0.05, 0.014, 57_142.86),
                   "medium": _terms(0.04, 0.07, 0.0225, 35_555.56),
                   "high": _terms(0.05, 0.08, 0.0335, reason="The collateral is worth $800.00; a $25,000 account "
                                                             "needs $837.50 at 3.35% collateral")}}
# Before the tiers start: the standard tier only, at the leverage tier's percentage
QUOTE_BEFORE_THE_START = {**QUOTE, "rules_active": False,
                          "tiers": {"standard": _terms(0.03, 0.05, 0.011, 72_727.27)}}
OPENED = {"successfully_processed": True,
          "success_message": "Opened a $35,555.56 account at tier 2, drawdown tier medium, locking 8.0000 theta at "
                             "$100.0000 per theta",
          "account": {"account_size": 35_555.56, "opening_leverage_tier": 2, "drawdown_tier": "medium",
                      "asset_class": "all_markets", "locked_theta": 8.0, "opening_price_usd": 100.0}}
SIGNED_FIELDS = {"leverage_tier", "drawdown_tier", "confirmed_collateral_pct", "miner_coldkey", "miner_hotkey", "nonce",
                 "timestamp"}


def _text(result) -> str:
    """The command's output on one line, whatever rich wrapped."""
    return " ".join(result.output.split())


class TestAccountOpenCommand(unittest.TestCase):

    def setUp(self):
        self.coldkey = Keypair.create_from_uri("//Alice")
        self.hotkey = Keypair.create_from_uri("//Bob")
        self.wallet = MagicMock()
        self.wallet.hotkey = self.hotkey
        self.wallet.get_coldkey.return_value = self.coldkey
        self.requests = []

    def _run(self, *args, quote=QUOTE, keys=""):
        def api(endpoint, payload=None, method="POST", base_url=None):
            self.requests.append((method, endpoint, payload))
            return quote if endpoint.startswith("/account/quote/") else OPENED

        with patch.object(account, "wallet_ask", return_value=self.wallet), \
                patch.object(account, "make_api_request", side_effect=api), \
                patch.object(account.getpass, "getpass", return_value="password"):
            result = CliRunner().invoke(main.app, ["account", "open", "--tier", "2", *args], input=keys)
        self.assertIsNone(result.exception, result.output)
        return result

    def _opening(self):
        return next((payload for _, endpoint, payload in self.requests if endpoint == "/account/open"), None)

    def test_the_request_signs_the_chosen_tier_at_its_quoted_percentage(self):
        result = self._run("--drawdown-tier", "medium", "--no-prompt")
        self.assertEqual(self.requests[0][:2], ("GET", f"/account/quote/{self.hotkey.ss58_address}?leverage_tier=2"))
        payload = self._opening()
        self.assertEqual(set(payload), SIGNED_FIELDS | {"signature"})
        self.assertEqual((payload["leverage_tier"], payload["drawdown_tier"], payload["confirmed_collateral_pct"]),
                         (2, "medium", 0.0225))
        signed = json.dumps({field: payload[field] for field in SIGNED_FIELDS}, sort_keys=True).encode("utf-8")
        self.assertTrue(self.coldkey.verify(signed, bytes.fromhex(payload["signature"])))
        self.assertIn("Drawdown tier", result.output)

    def test_the_drawdown_tier_is_asked_among_the_tiers_that_can_open(self):
        result = self._run("--no-prompt", keys="high\nmedium\n")  # high cannot open, so it is asked again
        self.assertEqual(self._opening()["drawdown_tier"], "medium")
        self.assertIn("high: The collateral is worth $800.00", _text(result))

    def test_before_the_tiers_start_the_standard_tier_is_taken_without_asking(self):
        self._run("--no-prompt", quote=QUOTE_BEFORE_THE_START)
        payload = self._opening()
        self.assertEqual((payload["drawdown_tier"], payload["confirmed_collateral_pct"]), ("standard", 0.011))

    def test_nothing_is_sent_or_unlocked_without_a_quote(self):
        for quote, shown in ((None, "Could not get an opening quote"),
                             ({"error": "Opening quotes are only given by the mothership validator"},
                              "only given by the mothership"),
                             ({"can_open": False, "reason": "An eliminated hotkey cannot open a trading account"},
                              "An eliminated hotkey cannot open"),
                             ({"already_opened": True, "drawdown_tier": "high"}, "already opened")):
            with self.subTest(quote=quote):
                self.requests.clear()
                result = self._run("--drawdown-tier", "medium", "--no-prompt", quote=quote)
                self.assertIn(shown, _text(result))
                self.assertIsNone(self._opening())
        self.wallet.get_coldkey.assert_not_called()

    def test_a_tier_that_cannot_open_is_refused(self):
        result = self._run("--drawdown-tier", "high", "--no-prompt")
        self.assertIn("The high drawdown tier cannot open", _text(result))
        self.assertIsNone(self._opening())
        self.wallet.get_coldkey.assert_not_called()

    def test_past_the_slot_cap_no_prompt_opens_nothing(self):
        result = self._run("--drawdown-tier", "medium", "--no-prompt", quote={**QUOTE, "over_cap": True})
        self.assertIn("the limit is 2,300", _text(result))
        self.assertIn("run the command again without --no-prompt", _text(result))
        self.assertIsNone(self._opening())
        self.wallet.get_coldkey.assert_not_called()

    def test_past_the_slot_cap_a_confirmed_opening_goes_ahead(self):
        result = self._run("--drawdown-tier", "medium", quote={**QUOTE, "over_cap": True}, keys="y\n")
        self.assertIn("the limit is 2,300", _text(result))
        self.assertEqual(self._opening()["confirmed_collateral_pct"], 0.0225)

    def test_declining_the_confirmation_sends_nothing(self):
        result = self._run(keys="medium\nn\n")
        self.assertIn("cancelled", result.output)
        self.assertIsNone(self._opening())

    def test_an_invalid_option_stops_before_anything_is_asked(self):
        for args in (["--drawdown-tier", "extreme"], ["--tier", "4"]):
            with self.subTest(args=args):
                with patch.object(account, "wallet_ask") as wallet_ask, \
                        patch.object(account, "make_api_request") as api:
                    result = CliRunner().invoke(main.app, ["account", "open", *args], input="")
                self.assertEqual(result.exit_code, 1)
                self.assertIn("must be one of", result.output)
                wallet_ask.assert_not_called()
                api.assert_not_called()

    def test_before_the_tiers_start_the_leverage_tier_is_said_to_set_the_price(self):
        before = self._run("--no-prompt", quote=QUOTE_BEFORE_THE_START)
        self.assertIn("the leverage tier sets the collateral percentage", _text(before))
        self.assertNotIn("the leverage tier sets", self._run("--drawdown-tier", "medium", "--no-prompt").output)


if __name__ == '__main__':
    unittest.main()
