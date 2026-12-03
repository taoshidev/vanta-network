# The MIT License (MIT)
# Copyright (c) 2024 Yuma Rao
# developer: Taoshidev
# Copyright (c) 2024 Taoshi Inc

import typing
import uuid

import bittensor as bt
import bittensor.utils.networking
from pydantic import Field

from typing import List
from shared_objects.log import logger


original_Synapse_get_required_fields = bt.Synapse.get_required_fields

# Monkey patch to improve Bittensor Synapse performance
def synapse_get_required_fields(self):
    _REQUIRED_FIELDS_ATTR = "__required_fields"
    required_fields = getattr(self.__class__, _REQUIRED_FIELDS_ATTR, None)
    if required_fields is None:
        required_fields = original_Synapse_get_required_fields(self)
        setattr(self.__class__, _REQUIRED_FIELDS_ATTR, required_fields)
    return required_fields

bt.Synapse.get_required_fields = synapse_get_required_fields


original_get_external_ip = bittensor.utils.networking.get_external_ip
external_ip = None

# Monkey patch to improve Bittensor performance
def get_external_ip() -> str:
    global external_ip
    if external_ip is None:
        external_ip = original_get_external_ip()
    return external_ip

bittensor.utils.networking.get_external_ip = get_external_ip


class SendSignal(bt.Synapse):
    signal: typing.Dict = Field(default_factory=dict, title="Signal", frozen=False, max_length=4096)
    repo_version: str = Field("N/A", title="Repo version (use the same meta.json file as validator)", frozen=False, max_length=256)
    successfully_processed: bool = Field(False, title="Successfully Processed", frozen=False)
    error_message: str = Field("", title="Error Message", frozen=False, max_length=4096)
    should_retry: bool = Field(True, title="Whether miner should retry this validator on failure", frozen=False)
    validator_hotkey: str = Field("", title="Hotkey set by validator", frozen=False, max_length=256)
    order_json: str = Field("", title="New Order JSON set by validator", frozen=False)
    miner_order_uuid: str = Field("", title="Order UUID set by miner", frozen=False, max_length=256)
    subaccount_id: typing.Optional[int] = Field(default=None, title="Subaccount ID for entity miners", frozen=False)
    # Set by a permissionless entity miner relaying a trader's order (docs/pem_envelope.md). Not in
    # required_hash_fields: the trader's signature covers the payload, and the dendrite signature the relay
    origin_payload: typing.Optional[str] = Field(default=None, title="Trader-signed order payload (exact signed string)", frozen=False, max_length=8192)
    origin_signature: typing.Optional[str] = Field(default=None, title="Trader hotkey's sr25519 signature over origin_payload, hex", frozen=False, max_length=256)
    # Set by the validator on a refusal: a stable machine-readable reason alongside error_message (vali_objects/enums/order_error_code_enum.py OrderErrorCode)
    error_code: str = Field("", title="Refusal code set by validator", frozen=False, max_length=64)
    computed_body_hash: str = Field("", title="Computed Body Hash", frozen=False)

    @staticmethod
    def parse_miner_uuid(synapse: "SendSignal"):
        temp = synapse.miner_order_uuid
        assert isinstance(temp, str), f"excepted string miner uuid but got {temp}"
        if not temp:
            logger.warning(f'miner_order_uuid is empty for miner_hotkey [{synapse.dendrite.hotkey}] miner_repo_version '
                               f'[{synapse.repo_version}]. Generating a new one.')
            temp = str(uuid.uuid4())
        return temp

SendSignal.required_hash_fields = ["signal"]

class GetPositions(bt.Synapse):
    positions: List[typing.Dict] = Field(default_factory=list, title="Positions", frozen=False)
    successfully_processed: bool = Field(False, title="Successfully Processed", frozen=False)
    error_message: str = Field("", title="Error Message", frozen=False)
    computed_body_hash: str = Field("", title="Computed Body Hash", frozen=False)
    version: int = Field(0, title="Version", frozen=False)

GetPositions.required_hash_fields = ["positions"]

class ValidatorCheckpoint(bt.Synapse):
    checkpoint: str = Field("", title="Checkpoint", frozen=False)
    successfully_processed: bool = Field(False, title="Successfully Processed", frozen=False)
    error_message: str = Field("", title="Error Message", frozen=False)
    validator_receive_hotkey: str = Field("", title="Hotkey set by receiving validator", frozen=False)
    computed_body_hash: str = Field("", title="Computed Body Hash", frozen=False)
ValidatorCheckpoint.required_hash_fields = ["checkpoint"]


class CollateralRecord(bt.Synapse):
    collateral_record: typing.Dict = Field(default_factory=dict, title="Collateral Record", frozen=False, max_length=4096)
    successfully_processed: bool = Field(False, title="Successfully Processed", frozen=False)
    error_message: str = Field("", title="Error Message", frozen=False, max_length=4096)
    computed_body_hash: str = Field("", title="Computed Body Hash", frozen=False)
CollateralRecord.required_hash_fields = ["collateral_record"]

class AssetSelection(bt.Synapse):
    asset_selection: typing.Dict = Field(default_factory=dict, title="Asset Selection", frozen=False, max_length=4096)
    successfully_processed: bool = Field(False, title="Successfully Processed", frozen=False)
    error_message: str = Field("", title="Error Message", frozen=False, max_length=4096)
    computed_body_hash: str = Field("", title="Computed Body Hash", frozen=False)
AssetSelection.required_hash_fields = ["asset_selection"]

class SubaccountRegistration(bt.Synapse):
    subaccount_data: typing.Dict = Field(default_factory=dict, title="Subaccount Registration Data", frozen=False, max_length=4096)
    successfully_processed: bool = Field(False, title="Successfully Processed", frozen=False)
    error_message: str = Field("", title="Error Message", frozen=False, max_length=4096)
    computed_body_hash: str = Field("", title="Computed Body Hash", frozen=False)
SubaccountRegistration.required_hash_fields = ["subaccount_data"]

class EntityRegistration(bt.Synapse):
    # The mothership's record of an entity's registration: entity_hotkey, registered_at_ms, roles, pem_take,
    # pem_registered_at_ms, fee_waived_roles
    entity_data: typing.Dict = Field(default_factory=dict, title="Entity Registration Data", frozen=False, max_length=4096)
    successfully_processed: bool = Field(False, title="Successfully Processed", frozen=False)
    error_message: str = Field("", title="Error Message", frozen=False, max_length=4096)
    computed_body_hash: str = Field("", title="Computed Body Hash", frozen=False)
EntityRegistration.required_hash_fields = ["entity_data"]

class EntityEndpointUpdate(bt.Synapse):
    endpoint_data: typing.Dict = Field(default_factory=dict, title="Entity Endpoint Update Data", frozen=False, max_length=4096)
    successfully_processed: bool = Field(False, title="Successfully Processed", frozen=False)
    error_message: str = Field("", title="Error Message", frozen=False, max_length=4096)
    computed_body_hash: str = Field("", title="Computed Body Hash", frozen=False)
EntityEndpointUpdate.required_hash_fields = ["endpoint_data"]

class StandardMinerOpening(bt.Synapse):
    opening: typing.Dict = Field(default_factory=dict, title="Standard Miner Account Opening", frozen=False, max_length=4096)
    successfully_processed: bool = Field(False, title="Successfully Processed", frozen=False)
    error_message: str = Field("", title="Error Message", frozen=False, max_length=4096)
    computed_body_hash: str = Field("", title="Computed Body Hash", frozen=False)
StandardMinerOpening.required_hash_fields = ["opening"]

class StandardMinerRecord(bt.Synapse):
    record: typing.Dict = Field(default_factory=dict, title="Standard Miner Account Record", frozen=False, max_length=4096)
    successfully_processed: bool = Field(False, title="Successfully Processed", frozen=False)
    error_message: str = Field("", title="Error Message", frozen=False, max_length=4096)
    computed_body_hash: str = Field("", title="Computed Body Hash", frozen=False)
StandardMinerRecord.required_hash_fields = ["record"]

class AccountSizeLocks(bt.Synapse):
    size_locks: typing.Dict = Field(default_factory=dict, title="Account Size Locks", frozen=False, max_length=4096)
    successfully_processed: bool = Field(False, title="Successfully Processed", frozen=False)
    error_message: str = Field("", title="Error Message", frozen=False, max_length=4096)
    computed_body_hash: str = Field("", title="Computed Body Hash", frozen=False)
AccountSizeLocks.required_hash_fields = ["size_locks"]

class SpeedBumps(bt.Synapse):
    speed_bumps: typing.Dict = Field(default_factory=dict, title="Speed Bumps", frozen=False, max_length=4096)
    successfully_processed: bool = Field(False, title="Successfully Processed", frozen=False)
    error_message: str = Field("", title="Error Message", frozen=False, max_length=4096)
    computed_body_hash: str = Field("", title="Computed Body Hash", frozen=False)
SpeedBumps.required_hash_fields = ["speed_bumps"]
