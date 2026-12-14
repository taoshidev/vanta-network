from shared_objects.rpc.rpc_client_base import RPCClientBase
from vali_objects.vali_config import ValiConfig


class WeightCalculatorClient(RPCClientBase):
    """
    RPC client for WeightCalculatorServer.

    Provides access to weight calculation results and daemon control.

    Usage:
        client = WeightCalculatorClient()
        client.start_daemon()  # Start weight calculation daemon
        results = client.get_checkpoint_results_rpc()
    """

    def __init__(self, running_unit_tests=False, connect_immediately=True):
        super().__init__(
            service_name=ValiConfig.RPC_WEIGHT_CALCULATOR_SERVICE_NAME,
            port=ValiConfig.RPC_WEIGHT_CALCULATOR_PORT,
            connect_immediately=connect_immediately
        )
        self.running_unit_tests = running_unit_tests

    def get_checkpoint_results_rpc(self) -> list:
        """Get latest checkpoint results from server."""
        return self.call("get_checkpoint_results_rpc")

    def get_pem_splits(self, pem_hotkey: str, from_week_ms: int = None, to_week_ms: int = None,
                       by_day: bool = False) -> dict:
        """A PEM's referral and terminal shares by week and trader, as the latest weight setting computed them; by_day,
        what it received each day against them (from/to are then day starts)."""
        return self.call("get_pem_splits_rpc", pem_hotkey, from_week_ms, to_week_ms, by_day)

    def get_transformed_list_rpc(self) -> list:
        """Get latest transformed weight list from server."""
        return self.call("get_transformed_list_rpc")
