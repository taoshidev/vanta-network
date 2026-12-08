"""
Data read from Taoshi's services: the validator checkpoint download takes timeouts and is bounded in its
compressed and decompressed size (ValiConfig.CHECKPOINT_*); the plagiarism scores take a timeout and every
record is "hotkey -> {"time": integer ms}", any other record refusing the whole response.
"""
import gzip
import json
import unittest
from unittest.mock import MagicMock, patch

from vali_objects.data_sync.auto_sync import PositionSyncer
from vali_objects.plagiarism.plagiarism_server import PlagiarismServer
from vali_objects.vali_config import ValiConfig


def _response(body: bytes, chunk=1024):
    response = MagicMock()
    response.__enter__.return_value = response
    response.raise_for_status.return_value = None
    response.iter_content.side_effect = lambda chunk_size: (body[i:i + chunk] for i in range(0, len(body), chunk))
    return response


class TestCheckpointDownloadLimits(unittest.TestCase):

    def setUp(self):
        self.syncer = object.__new__(PositionSyncer)
        self.checkpoint = {"positions": {"hk": [1, 2, 3]}, "padding": "x" * 50_000}
        self.body = gzip.compress(json.dumps(self.checkpoint).encode("utf-8"))

    def test_reads_a_checkpoint_within_the_limits(self):
        with patch("vali_objects.data_sync.auto_sync.requests.get", return_value=_response(self.body)) as get:
            self.assertEqual(self.syncer.read_validator_checkpoint_from_gcloud_zip(), self.checkpoint)
        self.assertEqual(get.call_args.kwargs["timeout"], ValiConfig.CHECKPOINT_REQUEST_TIMEOUT_S)
        self.assertTrue(get.call_args.kwargs["stream"])

    def test_download_past_the_cap_is_refused(self):
        with patch.object(ValiConfig, "CHECKPOINT_MAX_DOWNLOAD_BYTES", len(self.body) - 1), \
                patch("vali_objects.data_sync.auto_sync.requests.get", return_value=_response(self.body)):
            self.assertIsNone(self.syncer.read_validator_checkpoint_from_gcloud_zip())

    def test_decompressed_size_past_the_cap_is_refused(self):
        with patch.object(ValiConfig, "CHECKPOINT_MAX_DECOMPRESSED_BYTES", 10_000), \
                patch("vali_objects.data_sync.auto_sync.requests.get", return_value=_response(self.body)):
            self.assertIsNone(self.syncer.read_validator_checkpoint_from_gcloud_zip())


class TestPlagiarismRecordFormat(unittest.TestCase):

    def setUp(self):
        self.server = object.__new__(PlagiarismServer)
        self.server.running_unit_tests = False
        self.server.plagiarism_url = "https://example.invalid"
        self.server.plagiarism_miners = {"kept": {"time": 1}}
        self.server.refreshed_plagiarism_time_ms = 0
        self.server._check_plagiarism_refresh_rpc = MagicMock(return_value=True)

    def _fetch(self, payload):
        response = MagicMock()
        response.raise_for_status.return_value = None
        response.json.return_value = payload
        with patch("vali_objects.plagiarism.plagiarism_server.requests.get", return_value=response) as get:
            result = self.server.get_plagiarism_elimination_scores_rpc(current_time=100)
        self.assertEqual(get.call_args.kwargs["timeout"], ValiConfig.PLAGIARISM_REQUEST_TIMEOUT_S)
        return result

    def test_well_formed_records_replace_the_state(self):
        self.assertEqual(self._fetch({"hk": {"time": 5}}), {"hk": {"time": 5}})

    def test_any_malformed_record_keeps_the_state(self):
        for payload in ({"hk": {"time": "5"}}, {"hk": {"time": True}}, {"hk": {}}, {"hk": 5},
                        {"hk": {"time": 5}, "other": {"time": 1.5}}, ["hk"]):
            with self.subTest(payload=payload):
                self.assertIsNone(self._fetch(payload))
                self.assertEqual(self.server.plagiarism_miners, {"kept": {"time": 1}})


class TestHyperliquidValues(unittest.TestCase):
    """Hyperliquid prices are finite and positive and funding rates finite; other values are left out."""

    def test_bbo_prices(self):
        from data_generator.hyperliquid_data_service import HyperliquidDataService
        service = object.__new__(HyperliquidDataService)
        service._coin_to_trade_pair = {"BTC": "BTCUSDC"}

        def msg(bid, ask):
            return json.dumps({"channel": "bbo", "data": {"coin": "BTC", "time": 1000,
                                                          "bbo": [{"px": bid}, {"px": ask}]}})
        self.assertEqual(service._parse_bbo_msg(msg("1.0", "2.0")), ("BTCUSDC", 1.0, 2.0, 1000))
        for bid, ask in (("NaN", "2.0"), ("1.0", "Infinity"), ("0", "2.0"), ("-1", "2.0")):
            with self.subTest(bid=bid, ask=ask):
                self.assertIsNone(service._parse_bbo_msg(msg(bid, ask)))

    def test_all_mids(self):
        from data_generator.hyperliquid_data_service import HyperliquidDataService
        service = object.__new__(HyperliquidDataService)
        service._coin_to_trade_pair = {"BTC": "BTCUSDC"}
        response = MagicMock()
        response.raise_for_status.return_value = None
        response.json.return_value = {"BTC": "100.5", "ETH": "NaN", "SOL": "inf", "XRP": "0"}
        with patch("data_generator.hyperliquid_data_service.requests.post", return_value=response):
            self.assertEqual(service._fetch_all_mids(), {"BTC": 100.5})

    def test_funding_rates(self):
        from vali_objects.hl_funding.hl_funding_rate_manager import HLFundingRateManager
        manager = HLFundingRateManager(running_unit_tests=True)
        response = MagicMock()
        response.json.return_value = [{"time": 1, "fundingRate": "0.0001"}, {"time": 2, "fundingRate": "NaN"},
                                      {"time": 3, "fundingRate": "Infinity"}]
        with patch("vali_objects.hl_funding.hl_funding_rate_manager.requests.post", return_value=response):
            manager.fetch_and_store_rates(["BTC"], 0, 10)
        self.assertEqual(manager._rates["BTC"], [{"time_ms": 1, "rate": 0.0001}])


if __name__ == "__main__":
    unittest.main()
