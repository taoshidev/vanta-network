# developer: jbonilla
# Copyright (c) 2024 Taoshi Inc
"""
CoreOutputsServer - RPC server around CoreOutputsManager.

Its daemon rewrites the validator checkpoint and the tiered miner-positions files every 60s and
uploads the checkpoint once an hour. A failed iteration raises into RPCServerBase's daemon loop,
which alerts Slack and backs off.

Clients call get_checkpoint_dict() through CoreOutputsClient.
"""

from time_util.time_util import TimeUtil
from vali_objects.vali_config import ValiConfig, RPCConnectionMode
from vali_objects.data_export.core_outputs_manager import CoreOutputsManager

from shared_objects.rpc.rpc_server_base import RPCServerBase


class CoreOutputsServer(RPCServerBase):
    service_name = ValiConfig.RPC_COREOUTPUTS_SERVICE_NAME
    service_port = ValiConfig.RPC_COREOUTPUTS_PORT

    # The hourly upload happens on the first iteration at or after this minute of the hour
    UPLOAD_MINUTE = 24

    def __init__(
        self,
        running_unit_tests: bool = False,
        slack_notifier=None,
        start_server: bool = True,
        start_daemon: bool = False,
        connection_mode: RPCConnectionMode = RPCConnectionMode.RPC
    ):
        self.running_unit_tests = running_unit_tests
        self._last_upload_hour = -1

        super().__init__(
            service_name=ValiConfig.RPC_COREOUTPUTS_SERVICE_NAME,
            port=ValiConfig.RPC_COREOUTPUTS_PORT,
            slack_notifier=slack_notifier,
            start_server=start_server,
            start_daemon=False,  # started below, once the manager exists
            daemon_interval_s=60.0,
            hang_timeout_s=300.0,
            connection_mode=connection_mode,
            daemon_stagger_s=30,
            daemon_priority=10,
        )

        self._manager = CoreOutputsManager(
            running_unit_tests=running_unit_tests,
            connection_mode=connection_mode
        )

        if start_daemon:
            self.start_daemon()

    def run_daemon_iteration(self) -> None:
        """Rewrite the checkpoint and tier files, uploading the checkpoint once an hour."""
        now = TimeUtil.generate_start_timestamp(0)
        upload = now.hour != self._last_upload_hour and now.minute >= self.UPLOAD_MINUTE

        self._manager.refresh_outputs(upload=upload)

        if upload:
            self._last_upload_hour = now.hour

    def get_checkpoint_dict_rpc(self) -> dict:
        return self._manager.get_checkpoint_dict()
