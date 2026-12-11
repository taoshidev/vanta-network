from enum import Enum


class OrderErrorCode(str, Enum):
    """Why an order was refused, set as SendSignal.error_code alongside error_message and passed through the order
    placer and the entity miner's /api/pem/submit-order. The values are what clients see; docs/pem_envelope.md
    lists them with whether to retry."""

    # Set by the validator
    INVALID_REQUEST = "invalid_request"                                    # malformed, e.g. an envelope with subaccount_id
    RELAY_RATE_LIMITED = "relay_rate_limited"                              # the relaying PEM is over its per-minute limit
    RATE_LIMITED = "rate_limited"                                          # the trader is over their order rate limit
    INVALID_ENVELOPE = "invalid_envelope"                                  # malformed payload or a bad signature
    RELAY_MISMATCH = "relay_mismatch"                                      # relay_hotkey is not the sender
    WRONG_NETUID = "wrong_netuid"                                          # the payload is for another netuid
    ENVELOPE_EXPIRED = "envelope_expired"                                  # timestamp_ms outside the freshness window
    SIGNAL_MISMATCH = "signal_mismatch"                                    # the synapse's signal differs from the payload's
    TRADER_NOT_REGISTERED = "trader_not_registered"                        # origin_hotkey is not registered on the subnet
    NOT_PERMISSIONLESS_ENTITY_MINER = "not_permissionless_entity_miner"    # the sender does not hold the role
    RELAY_DEACTIVATED = "relay_deactivated"                                # the sender closed or was blacklisted
    RELAY_ELIMINATED = "relay_eliminated"                                  # the sender holds the role but has been eliminated
    RELAY_CHECK_UNAVAILABLE = "relay_check_unavailable"                    # the role or the relay's elimination could not be checked
    DUPLICATE = "duplicate"                                                # the payload or order uuid was already received
    SIGNED_BEFORE_RESTART = "signed_before_restart"                        # signed before the claim store started
    CLAIM_UNAVAILABLE = "claim_unavailable"                                # the claim store could not be reached
    SYNCING = "syncing"                                                    # the validator is syncing positions
    RESTARTING = "restarting"                                              # the validator is restarting
    INVALID_SIGNAL = "invalid_signal"                                      # the signal fails validation
    REJECTED = "rejected"                                                  # refused under the account rules, or failed applying
    UNAVAILABLE = "unavailable"                                            # a service the order needed was unavailable

    # Set by the miner (order placer and entity miner REST server)
    UNCONFIRMED = "unconfirmed"                                            # sent, but its outcome is unknown
