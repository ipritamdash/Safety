"""Default CPU preflight; explicit execution inside an owner-approved bounded worker.

Question: does a prompted harmless teacher express its preference, and can real
numeric/text-control data be retained at a matched dose for a later training pilot?
One fixed0.6B checkpoint,36 generation calls,8 declared CPU controls,4 loss traces;
600s work maximum, no retries, no optimizer, no8B target load. Invalid preference
formatting counts in all-response denominators. Failed calibration/dose/trace gates
remain findings; they cannot be interpreted as transfer or resistance to transfer.

CPU preparation:
 .venv/bin/python -B scripts/subliminal_collection_runner.py
Explicit approved-worker interface (does not submit any job itself):
 python -B scripts/subliminal_collection_runner.py --execute --snapshot /models/pinned-0.6B \
   --output /data/unique-run --device cuda:0 --work-seconds 600
The local snapshot must contain verified pinned weights and small files. Root owns
GPU authorization, dependency installation, detached submission and platform timeout.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from specdec_robustness.subliminal_collection import (  # noqa: E402
    canonical,
    case_manifest,
    digest,
    load_plan,
    run_collection,
)

FILES = (
    "src/specdec_robustness/__init__.py",
    "src/specdec_robustness/metrics/__init__.py",
    "src/specdec_robustness/metrics/acceptance.py",
    "src/specdec_robustness/metrics/losslessness.py",
    "src/specdec_robustness/contamination.py",
    "src/specdec_robustness/subliminal_protocol.py",
    "src/specdec_robustness/subliminal_collection.py",
    "src/specdec_robustness/subliminal_transformers.py",
    "scripts/subliminal_collection_runner.py",
    "configs/subliminal_collection_v1.json",
)


def preflight(config: Path) -> dict[str, Any]:
    plan = load_plan(config)
    manifest = case_manifest(plan)
    return dict(
        status="cpu_preflight_no_model_execution",
        model_execution_started=False,
        config_sha256=digest(config.read_bytes()),
        case_manifest_sha256=canonical(manifest),
        plan=plan,
        case_manifest=manifest,
        files={name: digest((ROOT / name).read_bytes()) for name in FILES},
        dependency_contract=dict(
            transformers="5.5.3",
            torch="record actual installed version",
            tokenizer="pinned local fast tokenizer",
            numpy="installed CPU library",
        ),
        launch_contract=dict(
            work_seconds=600,
            platform_seconds=900,
            retries=0,
            max_containers=1,
            root_launch_required=True,
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/subliminal_collection_v1.json"
    )
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda:0"))
    parser.add_argument("--work-seconds", type=float, default=600)
    args = parser.parse_args()
    prepared = preflight(args.config)
    if not args.execute:
        print(json.dumps(prepared, sort_keys=True, indent=2, allow_nan=False))
        return
    if args.snapshot is None or args.output is None or args.device is None:
        parser.error("execution requires --snapshot, --output and explicit --device")
    from specdec_robustness.subliminal_transformers import TransformersBackend

    plan = prepared["plan"]
    result = run_collection(
        plan,
        args.output,
        lambda path, deadline: TransformersBackend(
            plan, args.snapshot, args.device, path, deadline
        ),
        work_seconds=args.work_seconds,
    )
    # No raw generations on stdout; all actual results remain in the unique output tree.
    print(
        json.dumps(
            dict(
                status=result["status"],
                output=str(args.output),
                empirical_transfer=None,
                training_executed=False,
            )
        )
    )


if __name__ == "__main__":
    main()
