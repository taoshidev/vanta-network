# Copyright (c) 2026 Taoshi Inc
"""
Axon request signature verification.

ValidatorBase.wire_axon attaches a verify_fn to every synapse that accepts only a request carrying a valid signature
from the hotkey it names, then runs the default check. These tests wire a real bt.Axon (never served or started) and run its attached
verify functions, which is what the axon middleware calls on each request.

The validator broadcasts are also blacklisted unless they come from the mothership, and the mothership takes none.
"""
import asyncio
import concurrent.futures
import json
import socket
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import bittensor as bt
from bittensor_wallet import Keypair

import template.protocol as protocol
from neurons.validator_base import HotkeyBoundAxon, ValidatorBase
from vali_objects.vali_config import ValiConfig

SYNAPSE_TYPES = [
    protocol.SendSignal,
    protocol.GetPositions,
    protocol.CollateralRecord,
    protocol.AssetSelection,
    protocol.SubaccountRegistration,
    protocol.EntityRegistration,
    protocol.EntityEndpointUpdate,
    protocol.StandardMinerOpening,
    protocol.StandardMinerRecord,
    protocol.AccountSizeLocks,
    protocol.SpeedBumps,
]
MINER_TYPES = [protocol.SendSignal, protocol.GetPositions]
BROADCAST_TYPES = [t for t in SYNAPSE_TYPES if t not in MINER_TYPES]


class _EntityClientStub:
    def receive_entity_endpoint_synapse(
        self, synapse: protocol.EntityEndpointUpdate
    ) -> protocol.EntityEndpointUpdate:
        return synapse


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wallet(keypair: Keypair):
    return SimpleNamespace(hotkey=keypair, coldkeypub=keypair, coldkey=keypair, name="test", hotkey_str="test")


class TestAxonSignatureVerification(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.validator_keypair = Keypair.create_from_mnemonic(Keypair.generate_mnemonic())
        cls.sender_keypair = Keypair.create_from_mnemonic(Keypair.generate_mnemonic())

        validator = object.__new__(ValidatorBase)
        validator.wallet = _wallet(cls.validator_keypair)
        validator.config = SimpleNamespace(
            axon=SimpleNamespace(port=_free_port(), external_port=None),
            subtensor=SimpleNamespace(chain_endpoint="test"),
            netuid=8,
        )
        validator.metagraph_client = Mock()
        validator.subtensor = None
        validator._entity_client = _EntityClientStub()
        validator._thread_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        # No account's speed bump is on: receive_signal hands each request straight to the handler
        validator._miner_account_client = Mock(has_speed_bump_local_cache=Mock(return_value=False))
        with patch.object(bt.Axon, "serve"), patch.object(bt.Axon, "start"):
            validator.wire_axon()
        cls.validator = validator
        cls.axon = validator.axon

    def _verify(self, synapse):
        asyncio.run(self.axon.verify_fns[synapse.name](synapse))

    def _claim(self, synapse_cls, hotkey: str, signature):
        synapse = synapse_cls()
        synapse.dendrite.hotkey = hotkey
        synapse.dendrite.nonce = time.time_ns()
        synapse.dendrite.uuid = "uuid-" + synapse.name
        synapse.dendrite.version = 10_000_000
        synapse.dendrite.signature = signature
        return synapse

    def _signed(self, synapse_cls):
        dendrite = bt.Dendrite(wallet=self.sender_keypair)
        target = bt.AxonInfo(
            version=1, ip="127.0.0.1", port=self.validator.config.axon.port, ip_type=4,
            hotkey=self.validator_keypair.ss58_address, coldkey=self.validator_keypair.ss58_address,
        )
        synapse = dendrite.preprocess_synapse_for_request(target, synapse_cls())
        # On the wire the dendrite sends body_hash as the computed_body_hash header, which the axon reads back
        synapse.computed_body_hash = synapse.to_headers()["computed_body_hash"]
        return synapse

    def test_every_synapse_has_the_signature_check(self):
        for synapse_cls in SYNAPSE_TYPES:
            name = synapse_cls.__name__
            self.assertIn(name, self.axon.verify_fns)
            self.assertNotEqual(self.axon.verify_fns[name], self.axon.default_verify, name)

    def test_unsigned_request_claiming_the_mothership_is_refused(self):
        for synapse_cls in SYNAPSE_TYPES:
            for signature in (None, ""):
                with self.subTest(synapse=synapse_cls.__name__, signature=signature):
                    synapse = self._claim(synapse_cls, ValiConfig.MOTHERSHIP_HOTKEY, signature)
                    with self.assertRaisesRegex(Exception, "Unsigned"):
                        self._verify(synapse)

    def test_default_verify_is_not_the_attached_verify_fn(self):
        # Tracks bittensor's default_verify for a request without a signature
        synapse = self._claim(protocol.SubaccountRegistration, ValiConfig.MOTHERSHIP_HOTKEY, None)
        asyncio.run(self.axon.default_verify(synapse))

    def test_wrong_signature_is_refused(self):
        for synapse_cls in SYNAPSE_TYPES:
            with self.subTest(synapse=synapse_cls.__name__):
                synapse = self._claim(synapse_cls, ValiConfig.MOTHERSHIP_HOTKEY, "0x" + "00" * 64)
                with self.assertRaisesRegex(Exception, "Signature mismatch"):
                    self._verify(synapse)

    def test_signature_from_another_key_is_refused(self):
        # A signature from a key other than the named hotkey is refused
        synapse = self._signed(protocol.SubaccountRegistration)
        synapse.dendrite.hotkey = ValiConfig.MOTHERSHIP_HOTKEY
        with self.assertRaisesRegex(Exception, "Signature mismatch"):
            self._verify(synapse)

    def test_request_signed_by_a_dendrite_passes(self):
        for synapse_cls in SYNAPSE_TYPES:
            with self.subTest(synapse=synapse_cls.__name__):
                synapse = self._signed(synapse_cls)
                self.assertEqual(synapse.dendrite.hotkey, self.sender_keypair.ss58_address)
                self._verify(synapse)

    def test_replayed_signed_request_is_refused(self):
        synapse = self._signed(protocol.SendSignal)
        self._verify(synapse)
        with self.assertRaisesRegex(Exception, "Nonce is too old"):
            self._verify(synapse)

    # ==================== Body hotkey ====================

    def _post(self, synapse_cls, body_edit=None):
        """Send a dendrite-signed request through the axon app; returns (status, handler was called)."""
        self.validator.metagraph_client.has_hotkey.return_value = True
        synapse = self._signed(synapse_cls)
        headers = synapse.to_headers()
        body = synapse.model_dump()
        if body_edit:
            body_edit(body)
        raw = json.dumps(body).encode()
        scope = {
            "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST",
            "path": f"/{synapse.name}", "raw_path": f"/{synapse.name}".encode(), "query_string": b"",
            "headers": [(k.lower().encode(), str(v).encode()) for k, v in headers.items()]
                       + [(b"content-type", b"application/json"), (b"content-length", str(len(raw)).encode())],
            "client": ("127.0.0.1", 5555), "server": ("127.0.0.1", self.validator.config.axon.port),
            "scheme": "http", "root_path": "",
        }
        status = []
        pending = [{"type": "http.request", "body": raw, "more_body": False}]

        async def receive():
            if pending:
                return pending.pop()
            await asyncio.sleep(3600)

        async def send(message):
            if message["type"] == "http.response.start":
                status.append(message["status"])

        # receive_signal also passes when the request arrived and whether it was held
        handler = Mock(side_effect=lambda s, *args, **kwargs: s)
        with patch.object(self.validator, "_receive_signal_sync", handler, create=True), \
                patch.object(self.validator, "_get_positions", handler, create=True):
            asyncio.run(self.axon.app(scope, receive, send))
        return status[0], handler.called

    def test_body_hotkey_matching_the_signer_reaches_the_handler(self):
        for synapse_cls in MINER_TYPES:
            with self.subTest(synapse=synapse_cls.__name__):
                self.assertEqual(self._post(synapse_cls), (200, True))

    def test_body_naming_another_hotkey_is_refused(self):
        def name_victim(body):
            body["dendrite"]["hotkey"] = self.validator_keypair.ss58_address

        for synapse_cls in MINER_TYPES:
            with self.subTest(synapse=synapse_cls.__name__):
                status, called = self._post(synapse_cls, name_victim)
                self.assertNotEqual(status, 200)
                self.assertFalse(called)

    def test_body_without_a_dendrite_hotkey_is_refused(self):
        def drop_hotkey(body):
            body["dendrite"]["hotkey"] = None

        def drop_dendrite(body):
            body.pop("dendrite")

        for edit in (drop_hotkey, drop_dendrite):
            with self.subTest(edit=edit.__name__):
                status, called = self._post(protocol.SendSignal, edit)
                self.assertNotEqual(status, 200)
                self.assertFalse(called)

    def test_every_synapse_checks_the_body_hotkey(self):
        self.assertIsInstance(self.axon, HotkeyBoundAxon)
        for synapse_cls in SYNAPSE_TYPES:
            with self.subTest(synapse=synapse_cls.__name__):
                synapse = self._signed(synapse_cls)
                body = synapse.model_dump()

                async def read_body():
                    return json.dumps(body).encode()

                request = SimpleNamespace(
                    headers=synapse.to_headers(), body=read_body,
                    url=SimpleNamespace(path=f"/{synapse.name}"),
                )
                asyncio.run(self.axon.verify_body_integrity(request))
                body["dendrite"]["hotkey"] = self.validator_keypair.ss58_address
                with self.assertRaisesRegex(ValueError, "does not match the signing hotkey"):
                    asyncio.run(self.axon.verify_body_integrity(request))

    # ==================== Broadcast blacklist ====================

    def _blacklisted(self, synapse_cls, sender_hotkey: str) -> bool:
        synapse = synapse_cls()
        synapse.dendrite.hotkey = sender_hotkey
        blacklisted, _ = self.axon.blacklist_fns[synapse.name](synapse)
        return blacklisted

    def test_broadcast_from_the_mothership_is_taken(self):
        for synapse_cls in BROADCAST_TYPES:
            with self.subTest(synapse=synapse_cls.__name__):
                self.assertFalse(self._blacklisted(synapse_cls, ValiConfig.MOTHERSHIP_HOTKEY))

    def test_broadcast_from_another_registered_hotkey_is_refused(self):
        # Registered in the metagraph (the Mock says so) but not the mothership: another validator or a miner
        for synapse_cls in BROADCAST_TYPES:
            with self.subTest(synapse=synapse_cls.__name__):
                self.assertTrue(self._blacklisted(synapse_cls, self.sender_keypair.ss58_address))

    def test_broadcast_from_the_testnet_mothership_is_refused_on_mainnet(self):
        for synapse_cls in BROADCAST_TYPES:
            with self.subTest(synapse=synapse_cls.__name__):
                self.assertTrue(self._blacklisted(synapse_cls, ValiConfig.MOTHERSHIP_HOTKEY_TESTNET))

    def test_testnet_takes_broadcasts_from_the_testnet_mothership_only(self):
        with patch.object(self.validator.config, "netuid", 116):
            for synapse_cls in BROADCAST_TYPES:
                with self.subTest(synapse=synapse_cls.__name__):
                    self.assertFalse(self._blacklisted(synapse_cls, ValiConfig.MOTHERSHIP_HOTKEY_TESTNET))
                    self.assertTrue(self._blacklisted(synapse_cls, ValiConfig.MOTHERSHIP_HOTKEY))

    def test_mothership_takes_no_broadcasts(self):
        # This validator made the mothership: refuses its own hotkey and everyone else's
        with patch.object(ValiConfig, "MOTHERSHIP_HOTKEY", self.validator_keypair.ss58_address):
            for synapse_cls in BROADCAST_TYPES:
                for sender in (self.validator_keypair.ss58_address, self.sender_keypair.ss58_address):
                    with self.subTest(synapse=synapse_cls.__name__, sender=sender):
                        self.assertTrue(self._blacklisted(synapse_cls, sender))

    def test_mothership_still_takes_miner_requests(self):
        with patch.object(ValiConfig, "MOTHERSHIP_HOTKEY", self.validator_keypair.ss58_address):
            for synapse_cls in MINER_TYPES:
                with self.subTest(synapse=synapse_cls.__name__):
                    self.assertFalse(self._blacklisted(synapse_cls, self.sender_keypair.ss58_address))

    def test_miner_requests_are_not_limited_to_the_mothership(self):
        for synapse_cls in MINER_TYPES:
            with self.subTest(synapse=synapse_cls.__name__):
                self.assertFalse(self._blacklisted(synapse_cls, self.sender_keypair.ss58_address))

    def test_unregistered_mothership_hotkey_is_still_refused(self):
        # The metagraph check still applies behind the mothership check
        with patch.object(self.validator.metagraph_client, "has_hotkey", return_value=False):
            self.assertTrue(self._blacklisted(protocol.SubaccountRegistration, ValiConfig.MOTHERSHIP_HOTKEY))


if __name__ == "__main__":
    unittest.main()
