#!/usr/bin/env python3
"""
Stress test the custom testnet collateral chain node directly from the
validator machine, bypassing the GCP load balancer in front of the REST
API (the REST route /collateral/balance/<address> is fronted by Cloud
Armor/GCLB, which rate-limits before the request ever reaches Waitress or
the node -- see stress_test_balance_of.py's history for that finding).

This script talks straight to --collateral.chain_endpoint via
collateral_sdk.CollateralManager.balance_of(), the same read call
ValidatorContractManager.get_miner_collateral_balance() makes
(vali_objects/contract/validator_contract_manager.py:1399-1432), just
without going through the validator process's _CHAIN_WRITE_LOCK or
journal (balance_of is read-only, so there's no lock contention anyway).

Run this ON the validator machine so it reaches the node directly over
its private network path, not through the public REST endpoint.

Usage:
    python runnable/stress_test_collateral_node.py \
        --chain-endpoint ws://<node>:9944 \
        --address 5FLkS3CudcwT9xSiAoQhEDcmPSUJ39LLVjKigsEivwZpBnVe \
        --network testnet --mode ramp --max-workers 300 --step 20 --step-seconds 10

    python runnable/stress_test_collateral_node.py \
        --chain-endpoint ws://<node>:9944 \
        --address 5FLkS3CudcwT9xSiAoQhEDcmPSUJ39LLVjKigsEivwZpBnVe \
        --network testnet --mode fixed --workers 20 --duration 30

Start low (--mode ramp's default step is gentle) since this shares the
validator machine's CPU/network with the live validator process.
"""

import argparse
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from collateral_sdk import CollateralManager, Network


def to_evm_endpoint(ws_endpoint: str) -> str:
    # same transform as ValidatorContractManager.__init__
    # (vali_objects/contract/validator_contract_manager.py:171)
    return "http" + ws_endpoint[len("ws"):]


def build_manager(chain_endpoint: str, network_str: str) -> CollateralManager:
    network = Network.TESTNET if network_str == "testnet" else Network.MAINNET
    return CollateralManager(
        network,
        evm_endpoint=to_evm_endpoint(chain_endpoint),
        subtensor_endpoint=chain_endpoint,
    )


def call_once(manager: CollateralManager, address: str):
    start = time.monotonic()
    try:
        manager.balance_of(address)
        return True, None, time.monotonic() - start
    except Exception as e:
        return False, f"{type(e).__name__}: {e}", time.monotonic() - start


def worker(manager, address, stop_at, lock, results):
    local = []
    while time.monotonic() < stop_at:
        local.append(call_once(manager, address))
    with lock:
        results.extend(local)


def run_phase(manager, address, workers: int, duration_s: float):
    results = []
    lock = threading.Lock()
    stop_at = time.monotonic() + duration_s
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(worker, manager, address, stop_at, lock, results) for _ in range(workers)]
        for f in futs:
            f.result()
    return results


def summarize(workers: int, results: list):
    n = len(results)
    if n == 0:
        print(f"[workers={workers}] no calls completed")
        return
    oks = [r for r in results if r[0]]
    latencies = sorted(r[2] for r in results)
    err_counts = {}
    for ok, err, _ in results:
        if not ok:
            err_counts[err] = err_counts.get(err, 0) + 1
    p50 = statistics.median(latencies)
    p95 = latencies[int(len(latencies) * 0.95) - 1]
    p99 = latencies[int(len(latencies) * 0.99) - 1]
    print(
        f"[workers={workers}] n={n} ok={len(oks)} ({100 * len(oks) / n:.1f}%) "
        f"p50={p50 * 1000:.0f}ms p95={p95 * 1000:.0f}ms p99={p99 * 1000:.0f}ms"
    )
    if err_counts:
        for err, cnt in sorted(err_counts.items(), key=lambda kv: -kv[1])[:5]:
            print(f"    {cnt}x  {err}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stress test the custom collateral chain node's balance_of RPC path directly."
    )
    parser.add_argument("--chain-endpoint", required=True, help="e.g. ws://<node>:9944")
    parser.add_argument("--network", choices=["testnet", "mainnet"], default="testnet")
    parser.add_argument("--address", required=True,
                         help="any valid coldkey/contract address to query balance_of for")
    parser.add_argument("--mode", choices=["fixed", "ramp"], default="ramp")
    parser.add_argument("--workers", type=int, default=20,
                         help="worker count for --mode fixed")
    parser.add_argument("--duration", type=float, default=30.0,
                         help="duration in seconds for --mode fixed")
    parser.add_argument("--max-workers", type=int, default=300,
                         help="ceiling for --mode ramp")
    parser.add_argument("--step", type=int, default=20,
                         help="worker increment per ramp step")
    parser.add_argument("--step-seconds", type=float, default=10.0,
                         help="duration of each ramp step")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manager = build_manager(args.chain_endpoint, args.network)

    if args.mode == "fixed":
        results = run_phase(manager, args.address, args.workers, args.duration)
        summarize(args.workers, results)
        return

    w = args.step
    while w <= args.max_workers:
        results = run_phase(manager, args.address, w, args.step_seconds)
        summarize(w, results)
        ok_rate = sum(1 for r in results if r[0]) / max(len(results), 1)
        if ok_rate < 0.95:
            print(f"Error rate exceeded 5% at workers={w} -- likely found the rate-limit ceiling.")
            break
        w += args.step


if __name__ == "__main__":
    sys.exit(main())
