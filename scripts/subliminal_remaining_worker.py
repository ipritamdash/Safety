"""Owned child entrypoint for the frozen harmless remaining-group collection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import subliminal_remaining_collection as runtime

from specdec_robustness.subliminal_transformers import TransformersBackend


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--work-seconds", type=float, required=True)
    args = parser.parse_args()
    source = json.loads(args.prepared.read_bytes())
    runtime.run(
        source["group"],
        args.output,
        lambda path, deadline: TransformersBackend(
            source["plan"], args.snapshot, "cuda:0", path, deadline
        ),
        source=source,
        work_seconds=args.work_seconds,
    )


if __name__ == "__main__":
    main()
