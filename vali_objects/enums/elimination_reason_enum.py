from enum import Enum


# ==================== Elimination Types ====================

class EliminationReason(Enum):
    """Reasons for miner elimination."""
    ZOMBIE = "ZOMBIE"
    INACTIVE = "INACTIVE"
    PLAGIARISM = "PLAGIARISM"
    MAX_TOTAL_DRAWDOWN = "MAX_TOTAL_DRAWDOWN"
    FAILED_CHALLENGE_PERIOD_TIME = "FAILED_CHALLENGE_PERIOD_TIME"
    FAILED_PROBATION_TIME = "FAILED_PROBATION_TIME"
    FAILED_CHALLENGE_PERIOD_DRAWDOWN = "FAILED_CHALLENGE_PERIOD_DRAWDOWN"
    # INTRADAY/EOD: intraday vs day-open equity, EOD vs EOD high-water mark (trailing). INTRADAY is also the
    # reason for static subaccounts' Rule 2 (the same check with a flat threshold override — see
    # DrawdownCriteria.STATIC handling in MinerBucketState.intraday_drawdown_threshold)
    FAILED_CHALLENGE_PERIOD_INTRADAY_DRAWDOWN = "FAILED_CHALLENGE_PERIOD_INTRADAY_DRAWDOWN"
    FAILED_CHALLENGE_PERIOD_EOD_DRAWDOWN = "FAILED_CHALLENGE_PERIOD_EOD_DRAWDOWN"
    FAILED_FUNDED_PERIOD_INTRADAY_DRAWDOWN = "FAILED_FUNDED_PERIOD_INTRADAY_DRAWDOWN"
    FAILED_FUNDED_PERIOD_EOD_DRAWDOWN = "FAILED_FUNDED_PERIOD_EOD_DRAWDOWN"
    # STATIC: subaccount Rule 1 — equity (incl. unrealized PnL) vs starting balance
    FAILED_CHALLENGE_PERIOD_STATIC_DRAWDOWN = "FAILED_CHALLENGE_PERIOD_STATIC_DRAWDOWN"
    FAILED_FUNDED_PERIOD_STATIC_DRAWDOWN = "FAILED_FUNDED_PERIOD_STATIC_DRAWDOWN"
    # STATIC_EOD: retired — no longer produced, kept only because historical elimination rows may carry this value
    FAILED_CHALLENGE_PERIOD_STATIC_EOD_DRAWDOWN = "FAILED_CHALLENGE_PERIOD_STATIC_EOD_DRAWDOWN"
    FAILED_FUNDED_PERIOD_STATIC_EOD_DRAWDOWN = "FAILED_FUNDED_PERIOD_STATIC_EOD_DRAWDOWN"
    # PRO: the pro account track runs the intraday and EOD rules only, never the static ones
    FAILED_PRO_CHALLENGE_PERIOD_INTRADAY_DRAWDOWN = "FAILED_PRO_CHALLENGE_PERIOD_INTRADAY_DRAWDOWN"
    FAILED_PRO_CHALLENGE_PERIOD_EOD_DRAWDOWN = "FAILED_PRO_CHALLENGE_PERIOD_EOD_DRAWDOWN"
    FAILED_PRO_FUNDED_PERIOD_INTRADAY_DRAWDOWN = "FAILED_PRO_FUNDED_PERIOD_INTRADAY_DRAWDOWN"
    FAILED_PRO_FUNDED_PERIOD_EOD_DRAWDOWN = "FAILED_PRO_FUNDED_PERIOD_EOD_DRAWDOWN"
    LIQUIDATED = "LIQUIDATED"
    DEREGISTERED = "DEREGISTERED"
    # MARTINGALE: doubling down while losing, detected by the martingale service
    # (taoshidev/vanta-martingale-service) and confirmed by a human. The service
    # only ever records a warning and an eliminate-eligible flag; it never
    # eliminates, so this reason is only ever written by an operator acting on a
    # reviewed flag. Recorded distinctly because "Subject to Martingale
    # Detection: Yes" is a published pro-account rule, and a martingale
    # elimination filed under DEREGISTERED (the admin endpoint's default) is
    # indistinguishable from an administrative removal in the elimination
    # ledger.
    MARTINGALE = "MARTINGALE"
    # ACCOUNT_CLOSED: a miner withdrew into the collateral locked behind its account size, which closes the account
    ACCOUNT_CLOSED = "ACCOUNT_CLOSED"
    # SERVICE_VIOLATION: a breach of the Network Terms (manipulating prices, evaluations, scoring or payouts, or
    # attacking validator or Vanta infrastructure), written only by an operator through the admin elimination
    # endpoint. Takes the collateral in full: a standard account's whole locked theta, a regular miner's whole balance
    # (up to the max theta), as any elimination takes a funded subaccount's remaining margin
    SERVICE_VIOLATION = "SERVICE_VIOLATION"

    @property
    def is_intraday_drawdown(self):
        return self in (self.FAILED_CHALLENGE_PERIOD_INTRADAY_DRAWDOWN, self.FAILED_FUNDED_PERIOD_INTRADAY_DRAWDOWN,
                        self.FAILED_PRO_CHALLENGE_PERIOD_INTRADAY_DRAWDOWN, self.FAILED_PRO_FUNDED_PERIOD_INTRADAY_DRAWDOWN)

    @property
    def is_eod_drawdown(self):
        return self in (self.FAILED_CHALLENGE_PERIOD_EOD_DRAWDOWN, self.FAILED_FUNDED_PERIOD_EOD_DRAWDOWN,
                        self.FAILED_PRO_CHALLENGE_PERIOD_EOD_DRAWDOWN, self.FAILED_PRO_FUNDED_PERIOD_EOD_DRAWDOWN)

    @property
    def is_static_drawdown(self):
        return self in (self.FAILED_CHALLENGE_PERIOD_STATIC_DRAWDOWN, self.FAILED_FUNDED_PERIOD_STATIC_DRAWDOWN)

    @property
    def is_static_eod_drawdown(self):
        return self in (self.FAILED_CHALLENGE_PERIOD_STATIC_EOD_DRAWDOWN, self.FAILED_FUNDED_PERIOD_STATIC_EOD_DRAWDOWN)
