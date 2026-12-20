from enum import Enum


class StandardAccountStatus(str, Enum):
    """Where a hotkey's standard account stands, answered as `status` by GET /account/status/<hotkey>
    (ValidatorContractManager.standard_miner_account_status). The values are what clients see;
    docs/validator_rest_server.md#account-status lists them with their fields."""

    NONE = "none"                # no account and no opening on record
    PENDING = "pending"          # an opening is being processed, or its burn of deposited collateral is being confirmed
    REFUSED = "refused"          # the last opening naming the miner's own burns was refused (code, retry); none opened
    OPENED = "opened"            # the account is open
    CLOSED = "closed"            # the account was closed by its miner
    ELIMINATED = "eliminated"    # the hotkey is eliminated: with no account, a burn on record can never open one
