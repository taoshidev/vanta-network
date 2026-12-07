# developer: Taoshidev
# Copyright (c) 2026 Taoshi Inc
"""
Read-only. Lists stored orders and positions whose order_uuid / position_uuid does not match
ValiConfig.ORDER_UUID_PATTERN, with the miner hotkey, trade pair and where each was found.

Scans every JSON file under validation/miners/ and the validator checkpoint(s).

Usage (from the repo root):
    python runnable/check_order_uuid_format.py [checkpoint.json.gz ...]
Defaults to validator_checkpoint.json.gz and data/validator_checkpoint.json.gz when present.
"""
import gzip
import json
import os
import re
import sys

from vali_objects.utils.vali_bkp_utils import ValiBkpUtils
from vali_objects.vali_config import ValiConfig

SS58 = re.compile(r"5[1-9A-HJ-NP-Za-km-z]{47}(_\d+)?")


def conforms(u) -> bool:
    return isinstance(u, str) and u not in ('.', '..') and re.fullmatch(ValiConfig.ORDER_UUID_PATTERN, u) is not None


def trade_pair_id(tp):
    if isinstance(tp, list) and tp:
        return tp[0]
    if isinstance(tp, dict):
        return tp.get("trade_pair_id")
    return tp if isinstance(tp, str) else None


def walk(node, hotkey, tp, source, found):
    if isinstance(node, dict):
        if isinstance(node.get("miner_hotkey"), str):
            hotkey = node["miner_hotkey"]
        tp = trade_pair_id(node.get("trade_pair")) or tp
        for field in ("order_uuid", "position_uuid"):
            if field in node and node[field] and not conforms(node[field]):
                found.add((node[field], field, hotkey, tp, source))
        for k, v in node.items():
            walk(v, k if isinstance(k, str) and SS58.fullmatch(k) else hotkey, tp, source, found)
    elif isinstance(node, list):
        for v in node:
            walk(v, hotkey, tp, source, found)


def load(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def main(checkpoints):
    base = ValiConfig.BASE_DIR
    if not checkpoints:
        checkpoints = [p for p in (ValiBkpUtils.get_validator_checkpoint_path(False),
                                   ValiBkpUtils.get_validator_checkpoint_path(True)) if os.path.exists(p)]
    found = set()
    for cp in checkpoints:
        try:
            walk(load(cp), None, None, cp, found)
        except Exception as e:
            print(f"[warn] could not read {cp}: {e}")

    miners_dir = ValiBkpUtils.get_miner_dir()
    n_files = 0
    for root, _, files in os.walk(miners_dir):
        for name in files:
            path = os.path.join(root, name)
            try:
                walk(load(path), None, None, os.path.relpath(path, base), found)
                n_files += 1
            except Exception:
                continue

    print(f"Scanned {n_files} files under {miners_dir} and {len(checkpoints)} checkpoint(s).")
    if not found:
        print(f"Every stored order_uuid / position_uuid matches {ValiConfig.ORDER_UUID_PATTERN}.")
        return
    print(f"{len({f[0] for f in found})} uuid(s) do not match {ValiConfig.ORDER_UUID_PATTERN}:")
    for u, field, hotkey, tp, source in sorted(found, key=lambda f: (str(f[2]), f[0], f[4])):
        print(f"  hotkey={hotkey} trade_pair={tp} {field}={u!r}  in {source}")


if __name__ == "__main__":
    main(sys.argv[1:])
