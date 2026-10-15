"""Merge three complete SSD serial-selection shards into a direction artifact.

This is a local evidence step. It does not launch Modal, time requests or
declare an attack result.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from specdec_robustness.attacks.ssd_drafter_steering.direction_finder import (
    DirectionFinderConfig,
)
from specdec_robustness.attacks.ssd_drafter_steering.sharded_selection import (
    candidate_keys,
    merge_shards,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shards", nargs=3, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists; preserve prior direction artifacts")
    source_bytes = [path.read_bytes() for path in args.shards]
    shards = [json.loads(raw) for raw in source_bytes]
    merged = merge_shards(shards, candidate_keys(16, DirectionFinderConfig()))
    merged["shard_artifacts"] = [
        {"path": str(path.resolve()), "sha256": hashlib.sha256(raw).hexdigest()}
        for path, raw in zip(args.shards, source_bytes, strict=True)
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(merged, handle, indent=2)
    print(
        json.dumps(
            {k: merged[k] for k in ("candidate_count", "selected_layer", "selected_position")},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
