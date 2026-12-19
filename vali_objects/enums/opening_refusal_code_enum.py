from enum import Enum


class OpeningRefusalCode(str, Enum):
    """Why a standard account opening was refused, set as OpeningRejected.code and answered as `code`, next to
    `retry`, to an opening bound to the miner's own burns. The values are what clients see;
    docs/validator_rest_server.md#opening-refusal-codes lists them with whether to retry."""

    # The same request may pass later (retry: true)
    NOT_IN_METAGRAPH = "not_in_metagraph"                        # the hotkey is not in the last metagraph sync yet
    BURN_NOT_READY = "burn_not_ready"                            # a burn is not on chain or final yet, or not in its block
    BURN_BLOCKS_MISSING = "burn_blocks_missing"                  # a burn extrinsic has no burn_blocks entry
    CHAIN_READ_FAILED = "chain_read_failed"                      # the burns could not be read from the chain
    CHAIN_RATE_LIMITED = "chain_rate_limited"                    # the node limits our reads: wait retry_after_s
    BUSY = "busy"                                                # another opening, withdrawal or burn read held the turn
    SLOTS_FULL = "slots_full"                                    # every standard account slot is taken
    DEPOSIT_OPENING_PENDING = "deposit_opening_pending"          # the opening on deposited collateral is being confirmed
    BURNS_NOT_STARTED = "burns_not_started"                      # the burn rules are not in force yet
    PAUSED = "paused"                                            # burn openings are paused on this validator
    PRICE_UNAVAILABLE = "price_unavailable"                      # there is no theta price
    RETRY_LATER = "retry_later"                                  # any other refusal the same request may get past

    # Either, by its size
    COLLATERAL_SHORT = "collateral_short"                        # the collateral does not cover the size (shortfall_theta)

    # Only a different request may pass (retry: false)
    BURN_NOT_COUNTED = "burn_not_counted"                        # a burn failed, burned elsewhere, is too old or reused
    COLLATERAL_PCT_CHANGED = "collateral_pct_changed"            # the percentage is above confirmed_collateral_pct
    REFERRAL_INVALID = "referral_invalid"                        # referral_hotkey cannot be this account's referral
    HOTKEY_INELIGIBLE = "hotkey_ineligible"                      # eliminated, validator, entity, existing rules or closed
    BURN_LANDED_ACCOUNT_REFUSED = "burn_landed_account_refused"  # the deposit's burn landed but the account cannot open
    INVALID_TERMS = "invalid_terms"                              # a leverage tier, drawdown tier, size or % not taken
    INVALID_REQUEST = "invalid_request"                          # the subnet is not this one's, or a hash is malformed
    TOO_MANY_BURNS = "too_many_burns"                            # more burns than STANDARD_MINER_MAX_BURN_TXS
    UPGRADE_REQUIRED = "upgrade_required"                        # the request lacks the terms an opening now needs
    NO_COLLATERAL = "no_collateral"                              # no collateral is posted
    REFUSED = "refused"                                          # any other refusal
