"""
`vanta account open`, run through the real command with the wallet, the network and the password mocked. Once the
drawdown tiers start, on Boost II: the quote comes first, then the drawdown tier and the account size among those the
collateral covers, the password and the confirmation, and the request signs the tier, the size and the quoted
percentage. Before the start the leverage tier sets the price and the size follows the collateral. Nothing is sent
without a quote.
"""
import json
import unittest
from unittest.mock import MagicMock, patch

from bittensor_wallet import Keypair
from typer.testing import CliRunner

from vanta_cli import main
from vanta_cli.src.commands import account

SIZES = (25_000, 50_000, 100_000)


def _tier(daily, static, pct, collateral_usd):
    """A drawdown tier as quoted once the tiers start: each size's deposit, covered or not by the collateral."""
    sizes = []
    for size in SIZES:
        deposit = round(size * pct, 2)
        covered = deposit <= collateral_usd
        sizes.append({"account_size": size, "deposit_usd": deposit, "locked_theta": deposit / 100.0 if covered else None,
                      "can_open": covered,
                      "reason": None if covered else (f"The collateral is worth ${collateral_usd:,.2f}; a ${size:,} "
                                                      f"account needs ${deposit:,.2f} at {pct:.2%} collateral")})
    opens = any(size["can_open"] for size in sizes)
    return {"daily_loss_limit": daily, "drawdown_limit": static, "grow_daily_loss_limit": 0.03,
            "grow_eod_drawdown_limit": 0.05, "collateral_pct": pct, "account_size": None, "locked_theta": None,
            "sizes": sizes, "can_open": opens, "reason": None if opens else sizes[0]["reason"]}


def _quote(collateral_usd):
    """The quote once the tiers start, for collateral worth collateral_usd at $100 a theta."""
    tiers = {"standard": _tier(0.03, 0.05, 0.010, collateral_usd), "medium": _tier(0.04, 0.07, 0.014, collateral_usd),
             "high": _tier(0.05, 0.08, 0.019, collateral_usd)}
    return {"can_open": any(terms["can_open"] for terms in tiers.values()), "rules_active": True,
            "theta_price_usd": 100.0, "collateral_theta": collateral_usd / 100.0, "open_accounts": 1840,
            "slot_cap": 2300, "over_cap": False, "miner_share": 0.8, "tiers": tiers}


QUOTE = _quote(1_000.0)  # every tier opens; Medium's and High's $100K are not covered
LOW_QUOTE = _quote(400.0)  # Standard and Medium at $25K only, High at no size
SLOTS_TAKEN = "All 2,300 standard account slots are taken; try again once an account closes"
# The quote for a coldkey's first account while the launch promotion runs, until 2026-12-25 00:00 UTC: every
# percentage 20% off. The free slots go as the openings left, which vanta-cli before 3.4.1 shows.
PROMO_QUOTE = {**QUOTE, "promo_discount": 0.2, "promo_ends_ms": 1_798_156_800_000, "promo_openings_left": 460,
               "promo_coldkey_used": False,
               "tiers": {"standard": _tier(0.03, 0.05, 0.008, 1_000.0), "medium": _tier(0.04, 0.07, 0.0112, 1_000.0),
                         "high": _tier(0.05, 0.08, 0.0152, 1_000.0)}}
FULL_QUOTE = {**QUOTE, "can_open": False, "open_accounts": 2300, "over_cap": True,
              "tiers": {tier: {**terms, "collateral_pct": None, "sizes": None, "can_open": False, "reason": SLOTS_TAKEN}
                        for tier, terms in QUOTE["tiers"].items()}}


def before_the_start(leverage_tier):
    """The quote before the tiers start: the standard tier only, at the leverage tier's percentage, sized from $1,000."""
    pct = {1: 0.007, 2: 0.011, 3: 0.015}[leverage_tier]
    return {"can_open": True, "rules_active": False, "theta_price_usd": 100.0, "collateral_theta": 10.0,
            "open_accounts": 6, "slot_cap": 2300, "over_cap": False, "miner_share": 1.0,
            "tiers": {"standard": {"daily_loss_limit": 0.03, "drawdown_limit": 0.05, "grow_daily_loss_limit": 0.03,
                                   "grow_eod_drawdown_limit": 0.05, "collateral_pct": pct,
                                   "account_size": min(100_000.0, 1_000.0 / pct), "locked_theta": 10.0, "sizes": None,
                                   "can_open": True, "reason": None}}}


OPENED = {"successfully_processed": True,
          "success_message": "Opened a $50,000.00 account at tier 3, drawdown tier medium, locking 7.0000 theta at "
                             "$100.0000 per theta",
          "account": {"account_size": 50_000.0, "opening_leverage_tier": 3, "drawdown_tier": "medium",
                      "miner_share": 0.8, "asset_class": "all_markets", "locked_theta": 7.0, "opening_price_usd": 100.0}}
SIGNED_FIELDS = {"leverage_tier", "drawdown_tier", "confirmed_collateral_pct", "miner_coldkey", "miner_hotkey", "nonce",
                 "timestamp", "netuid"}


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

    def _run(self, *args, quote=QUOTE, keys="", opened=OPENED, exit_code=0):
        """quote answers every quote request, or is a function of the leverage tier the request asks for; opened
        answers the opening, or is raised. The command must exit with exit_code."""
        def api(endpoint, payload=None, method="POST", base_url=None):
            self.requests.append((method, endpoint, payload))
            if endpoint.startswith("/account/quote/"):
                return quote(int(endpoint.rsplit("=", 1)[1])) if callable(quote) else quote
            if isinstance(opened, Exception):
                raise opened
            return opened

        with patch.object(account, "wallet_ask", return_value=self.wallet), \
                patch.object(account, "make_api_request", side_effect=api), \
                patch.object(account.getpass, "getpass", return_value="password"):
            result = CliRunner().invoke(main.app, ["account", "open", *args], input=keys)
        self.assertEqual(result.exit_code, exit_code, result.output)
        if not exit_code:
            self.assertIsNone(result.exception, result.output)
        return result

    def _assert_signed_by_both_keys(self, signed, payload):
        self.assertTrue(self.coldkey.verify(signed, bytes.fromhex(payload["signature"])))
        self.assertTrue(self.hotkey.verify(signed, bytes.fromhex(payload["hotkey_signature"])))

    def _opening(self):
        return next((payload for _, endpoint, payload in self.requests if endpoint == "/account/open"), None)

    def _quoted_leverage_tiers(self):
        return [endpoint.rsplit("=", 1)[1] for _, endpoint, _ in self.requests if endpoint.startswith("/account/quote/")]

    # ── Once the drawdown tiers start ──

    def test_the_request_signs_the_tier_the_size_and_the_quoted_percentage_on_boost_ii(self):
        result = self._run("--drawdown-tier", "medium", "--account-size", "50000", "--no-prompt")
        self.assertEqual(self.requests[0][:2], ("GET", f"/account/quote/{self.hotkey.ss58_address}?leverage_tier=3"))
        payload = self._opening()
        self.assertEqual(set(payload), SIGNED_FIELDS | {"account_size", "signature", "hotkey_signature"})
        self.assertEqual((payload["leverage_tier"], payload["drawdown_tier"], payload["account_size"],
                          payload["confirmed_collateral_pct"]), (3, "medium", 50_000, 0.014))
        signed = json.dumps({**{field: payload[field] for field in SIGNED_FIELDS | {"account_size"}},
                             "action": "account_open"}, sort_keys=True).encode("utf-8")
        self._assert_signed_by_both_keys(signed, payload)
        text = _text(result)
        self.assertIn("You are paid 80% of every payout; the other 20% goes to the other miners", text)
        self.assertIn("Paid to you", text)

    def test_the_burn_consent_follows_the_quote_and_the_referral_is_signed(self):
        referral = Keypair.create_from_uri("//Charlie").ss58_address
        result = self._run("--drawdown-tier", "medium", "--account-size", "50000", "--referral", referral,
                           "--no-prompt", quote={**QUOTE, "burns_collateral": True})
        payload = self._opening()
        signed_fields = SIGNED_FIELDS | {"account_size", "burn_collateral", "referral_hotkey"}
        self.assertEqual(set(payload), signed_fields | {"signature", "hotkey_signature"})
        self.assertEqual((payload["burn_collateral"], payload["referral_hotkey"], payload["netuid"]),
                         (True, referral, 8))
        signed = json.dumps({**{field: payload[field] for field in signed_fields}, "action": "account_open"},
                            sort_keys=True).encode("utf-8")
        self._assert_signed_by_both_keys(signed, payload)
        self.assertIn("This opening burns the collateral it locks", _text(result))
        # A quote without the burn: no consent is signed, and no warning shown
        self.requests.clear()
        result = self._run("--drawdown-tier", "medium", "--account-size", "50000", "--no-prompt")
        self.assertNotIn("burn_collateral", self._opening())
        self.assertNotIn("burns the collateral", _text(result))

    def test_the_quote_shows_each_sizes_deposit(self):
        text = _text(self._run("--drawdown-tier", "medium", "--account-size", "50000", "--no-prompt"))
        for deposit in ("$250", "$500", "$1,000", "$350", "$700", "$1,400", "$475", "$950", "$1,900", "✗"):
            self.assertIn(deposit, text)

    def test_the_launch_discount_is_shown_and_its_percentage_signed(self):
        discounted = {**OPENED, "account": {**OPENED["account"], "promo_discount": 0.2, "locked_theta": 5.6}}
        text = _text(self._run("--drawdown-tier", "medium", "--account-size", "50000", "--no-prompt",
                               quote=PROMO_QUOTE, opened=discounted))
        self.assertIn("Launch promotion: the collateral above is 20% off. Each coldkey gets this discount once, on "
                      "one account opened before 2026-12-25 00:00 UTC.", text)
        self.assertNotIn("openings left", text)
        for deposit in ("$200", "$400", "$800", "$280", "$560", "$1,120", "$380", "$760", "$1,520"):
            self.assertIn(deposit, text)
        self.assertEqual(self._opening()["confirmed_collateral_pct"], 0.0112)
        self.assertIn("│ Launch discount │ 20% off the collateral │", text)
        # A mothership that does not send the end yet: the line goes without it
        self.requests.clear()
        no_end = {key: value for key, value in PROMO_QUOTE.items() if key != "promo_ends_ms"}
        text = _text(self._run("--drawdown-tier", "medium", "--account-size", "50000", "--no-prompt", quote=no_end,
                               opened=discounted))
        self.assertIn("Each coldkey gets this discount once, on one account.", text)
        # A coldkey that had its discount is told the prices are the full ones
        self.requests.clear()
        text = _text(self._run("--drawdown-tier", "medium", "--account-size", "50000", "--no-prompt",
                               quote={**QUOTE, "promo_discount": 0.0, "promo_ends_ms": 1_798_156_800_000,
                                      "promo_openings_left": 460, "promo_coldkey_used": True}))
        self.assertIn("Each coldkey gets the launch discount once, and this coldkey has had it: the collateral above "
                      "is the full price", text)
        self.assertNotIn("Launch promotion", text)
        self.assertNotIn("Launch discount", text)
        self.assertEqual(self._opening()["confirmed_collateral_pct"], 0.014)

    def test_the_tier_and_the_size_are_asked_among_those_that_can_open(self):
        # With $400, High covers no size and Medium only $25K, which is then taken without asking
        self._run("--no-prompt", quote=LOW_QUOTE, keys="high\nmedium\n")
        self.assertEqual((self._opening()["drawdown_tier"], self._opening()["account_size"]), ("medium", 25_000))
        # With $1,000, Medium covers $25K and $50K, so $100K is not offered
        self.requests.clear()
        self._run("--no-prompt", keys="medium\n100000\n50000\n")
        self.assertEqual((self._opening()["drawdown_tier"], self._opening()["account_size"]), ("medium", 50_000))

    def test_a_tier_or_a_size_that_cannot_open_is_refused_before_the_password(self):
        for args, quote, shown in (
                (["--drawdown-tier", "high"], LOW_QUOTE, "The high drawdown tier cannot open"),
                (["--drawdown-tier", "medium", "--account-size", "100000"], QUOTE,
                 "A $100,000 medium account cannot open: The collateral is worth $1,000.00"),
                (["--drawdown-tier", "medium", "--account-size", "30000"], QUOTE,
                 "it must be one of [25000, 50000, 100000]")):
            with self.subTest(args=args):
                self.requests.clear()
                self.assertIn(shown, _text(self._run(*args, "--no-prompt", quote=quote, exit_code=1)))
                self.assertIsNone(self._opening())
        self.wallet.get_coldkey.assert_not_called()

    def test_when_every_slot_is_taken_nothing_is_opened(self):
        text = _text(self._run("--drawdown-tier", "medium", "--account-size", "50000", "--no-prompt", quote=FULL_QUOTE,
                               exit_code=1))
        self.assertIn(SLOTS_TAKEN, text)
        self.assertEqual(text.count("slots are taken"), 1)
        self.assertIsNone(self._opening())
        self.wallet.get_coldkey.assert_not_called()

    def test_a_leverage_tier_other_than_boost_ii_is_refused(self):
        text = _text(self._run("--tier", "2", "--drawdown-tier", "medium", "--account-size", "50000", "--no-prompt",
                               exit_code=1))
        self.assertIn("New accounts open on leverage tier 3 (Boost II) only", text)
        self.assertIsNone(self._opening())
        self.wallet.get_coldkey.assert_not_called()

    def test_declining_the_confirmation_sends_nothing(self):
        result = self._run(keys="medium\n50000\nn\n")
        self.assertIn("cancelled", result.output)
        self.assertIsNone(self._opening())

    # ── Before the drawdown tiers start ──

    def test_before_the_start_the_leverage_tier_is_asked_and_quoted(self):
        text = _text(self._run("--no-prompt", quote=before_the_start, keys="2\n"))
        self.assertEqual(self._quoted_leverage_tiers(), ["3", "2"])  # asked again for the tier chosen
        payload = self._opening()
        # No account size: it follows the collateral
        self.assertEqual(set(payload), SIGNED_FIELDS | {"signature", "hotkey_signature"})
        self.assertEqual((payload["leverage_tier"], payload["drawdown_tier"], payload["confirmed_collateral_pct"]),
                         (2, "standard", 0.011))
        self.assertIn("the leverage tier sets the collateral percentage", text)
        self.assertNotIn("You are paid", text)
        # A tier given is quoted once, and so is Boost II chosen at the prompt
        for args, keys, quoted, pct in ((["--tier", "1"], "", ["1"], 0.007), ([], "3\n", ["3"], 0.015)):
            with self.subTest(args=args, keys=keys):
                self.requests.clear()
                self._run(*args, "--no-prompt", quote=before_the_start, keys=keys)
                self.assertEqual(self._quoted_leverage_tiers(), quoted)
                self.assertEqual(self._opening()["confirmed_collateral_pct"], pct)

    def test_before_the_start_an_account_size_is_refused(self):
        text = _text(self._run("--tier", "2", "--account-size", "50000", "--no-prompt", quote=before_the_start,
                               exit_code=1))
        self.assertIn("The account size cannot be chosen yet", text)
        self.assertIsNone(self._opening())
        self.wallet.get_coldkey.assert_not_called()

    # ── Either way ──

    def test_nothing_is_sent_or_unlocked_without_a_quote(self):
        for quote, shown, exit_code in (
                (None, "Could not get an opening quote", 1),
                ({"error": "Opening quotes are only given by the mothership validator"}, "only given by the mothership",
                 1),
                ({"can_open": False, "reason": "An eliminated hotkey cannot open a trading account"},
                 "An eliminated hotkey cannot open", 1),
                # An account already open, its opening finished, is not a failure
                ({"already_opened": True, "drawdown_tier": "high"}, "already opened", 0),
                ({"already_opened": True, "drawdown_tier": "high", "needs_completion": False}, "already opened", 0)):
            with self.subTest(quote=quote):
                self.requests.clear()
                result = self._run("--drawdown-tier", "medium", "--no-prompt", quote=quote, exit_code=exit_code)
                self.assertIn(shown, _text(result))
                self.assertIsNone(self._opening())
        self.wallet.get_coldkey.assert_not_called()

    def test_a_refused_or_failed_opening_exits_with_1(self):
        for opened, shown in (({"successfully_processed": False, "error_message": "All 2,300 slots are taken"},
                               "Account opening failed: All 2,300 slots are taken"),
                              (None, "Account opening failed"),
                              (ConnectionError("connection reset"), "Error during account opening: connection reset")):
            with self.subTest(opened=opened):
                self.requests.clear()
                text = _text(self._run("--drawdown-tier", "medium", "--account-size", "50000", "--no-prompt",
                                       opened=opened, exit_code=1))
                self.assertIn(shown, text)
                self.assertIsNotNone(self._opening())

    # ── An opened account whose opening did not finish ──

    def test_an_unfinished_opening_is_sent_again_without_terms_to_finish_it(self):
        unfinished = {"already_opened": True, "drawdown_tier": "medium", "needs_completion": True}
        text = _text(self._run("--drawdown-tier", "high", "--account-size", "25000", "--no-prompt", quote=unfinished))
        self.assertIn("its opening did not finish", text)
        self.assertNotIn("Opening quote", text)
        payload = self._opening()
        self.assertEqual(set(payload), set(SIGNED_FIELDS) - {"drawdown_tier", "confirmed_collateral_pct"}
                         | {"signature", "hotkey_signature"})  # the account keeps the terms it opened with
        signed = json.dumps({**{field: payload[field] for field in payload if not field.endswith("signature")},
                             "action": "account_open"}, sort_keys=True).encode("utf-8")
        self._assert_signed_by_both_keys(signed, payload)
        self.assertIn("Paid to you", text)  # the account the validator returns is shown
        # Asked first unless --no-prompt; declining sends nothing
        self.requests.clear()
        result = self._run(quote=unfinished, keys="n\n")
        self.assertIn("Finish the opening of the trading account", result.output)
        self.assertIsNone(self._opening())

    def test_an_invalid_option_stops_before_anything_is_asked(self):
        for args in (["--drawdown-tier", "extreme"], ["--tier", "4"], ["--account-size", "-5"]):
            with self.subTest(args=args):
                with patch.object(account, "wallet_ask") as wallet_ask, \
                        patch.object(account, "make_api_request") as api:
                    result = CliRunner().invoke(main.app, ["account", "open", *args], input="")
                self.assertEqual(result.exit_code, 1)
                self.assertIn("--", result.output)
                wallet_ask.assert_not_called()
                api.assert_not_called()


if __name__ == '__main__':
    unittest.main()
