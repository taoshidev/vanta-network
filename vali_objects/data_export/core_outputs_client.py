from shared_objects.rpc.rpc_client_base import RPCClientBase
from vali_objects.vali_config import RPCConnectionMode, ValiConfig


class CoreOutputsClient(RPCClientBase):
    """
    Lightweight RPC client for accessing CoreOutputsServer.

    Creates no dependencies - just connects to existing server.
    Can be created in any process that needs checkpoint data.

    Forward compatibility - consumers create their own client instance.

    Example:
        client = CoreOutputsClient()
        checkpoint = client.get_checkpoint_dict()
    """

    def __init__(
        self,
        port: int = None,
        connection_mode: RPCConnectionMode = RPCConnectionMode.RPC,
        connect_immediately: bool = True,
        running_unit_tests: bool = False
    ):
        """
        Initialize CoreOutputsClient.

        Args:
            port: Port number of the CoreOutputs server (default: ValiConfig.RPC_COREOUTPUTS_PORT)
            connection_mode: RPCConnectionMode enum specifying connection behavior:
                - LOCAL (0): Direct mode - bypass RPC, use set_direct_server()
                - RPC (1): Normal RPC mode - connect via network
            connect_immediately: Whether to connect immediately (default: True)
        """
        self.running_unit_tests = running_unit_tests
        super().__init__(
            service_name=ValiConfig.RPC_COREOUTPUTS_SERVICE_NAME,
            port=port or ValiConfig.RPC_COREOUTPUTS_PORT,
            max_retries=60,
            retry_delay_s=1.0,
            connect_immediately=connect_immediately,
            connection_mode=connection_mode
        )

    def get_checkpoint_dict(self) -> dict:
        """Positions, archived positions, challenge period and miner accounts, as in the checkpoint."""
        return self._server.get_checkpoint_dict_rpc()

    def health_check(self) -> bool:
        """Check server health."""
        return self._server.health_check_rpc()
