"""Separate explicit calibration-v2 execution seam; no allocation or training.

Reuses unchanged collection/scoring/native-backend code after the new strict loader.
Default CLI is CPU preflight. Execution requires a caller-frozen source receipt and
an explicit backend factory; a Modal launcher and independent source review remain
separate prerequisites. The prior negative v1 archive and loader stay unchanged.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import subliminal_calibration_v2_preparation as preparation
import subliminal_collection_runner as original

from specdec_robustness import subliminal_collection as collection

ROOT = Path(__file__).resolve().parents[1]
PROPOSAL = "research/2026-10-05-independent-plan/subliminal-calibration-repair-proposal.json"
FILES = (
    *original.FILES,
    "scripts/subliminal_calibration_v2_preparation.py",
    "scripts/subliminal_calibration_v2_runner.py",
    PROPOSAL,
)


def strict(data: bytes) -> dict[str, Any]:
    def pairs(values: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in values:
            if key in result:
                raise ValueError("duplicate proposal key")
            result[key] = value
        return result

    value = json.loads(
        data,
        object_pairs_hook=pairs,
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)),
    )
    json.dumps(value, allow_nan=False)
    if not isinstance(value, dict):
        raise ValueError("proposal must be an object")
    return value


def preflight(proposal: Path, *, root: Path = ROOT) -> dict[str, Any]:
    # Original v1 hash/settings validation is retained, not patched or monkeypatched.
    baseline = collection.load_plan(root / "configs/subliminal/collection_v1.json")
    data = proposal.read_bytes()
    candidate = strict(data)["proposed_plan"]
    checked = preparation.validate(candidate, baseline)
    files = {}
    for name in FILES:
        path = root / name
        if path.is_symlink() or not path.is_file() or root.resolve() not in path.resolve().parents:
            raise ValueError("unsafe or missing runtime source")
        files[name] = collection.digest(path.read_bytes())
    if collection.digest((root / PROPOSAL).read_bytes()) != collection.digest(data):
        raise ValueError("proposal differs from staged source receipt")
    return dict(
        status="cpu_preflight_no_model_execution",
        plan=checked["plan"],
        case_manifest=checked["manifest"],
        plan_sha256=checked["plan_sha256"],
        case_manifest_sha256=checked["case_manifest_sha256"],
        proposal_sha256=collection.digest(data),
        files=files,
        training_allowed=False,
        model_execution_started=False,
        launch_contract=dict(work_seconds=600, platform_seconds=900, retries=0, max_containers=1),
    )


def run(
    proposal: Path,
    output: Path,
    backend_factory: Callable[[Path, float], collection.Backend],
    *,
    source: dict[str, Any],
    work_seconds: float = 600,
    root: Path = ROOT,
) -> dict[str, Any]:
    if not math.isfinite(work_seconds) or not 0 < work_seconds <= 600:
        raise ValueError("v2 work limit must remain at most600seconds")
    deadline = time.monotonic() + work_seconds
    checked = preflight(proposal, root=root)
    collection.remaining(deadline)
    # Python equality coerces 0/False and 600/600.0; the receipt must preserve
    # JSON types as well as values. Canonical serialization also rejects NaN/Inf.
    if collection.canonical(source) != collection.canonical(checked):
        raise ValueError("immutable v2 source/input receipt differs")
    output.mkdir(parents=True, exist_ok=False)
    primary: BaseException | None = None
    try:
        collection.write(output / "source.json", checked)
        proposal_bytes = proposal.read_bytes()
        if collection.digest(proposal_bytes) != checked["proposal_sha256"]:
            raise ValueError("proposal changed after preflight")
        (output / "proposal.json").write_bytes(proposal_bytes)
        # Source receipt is archived before backend construction/model loading.
        for name, expected in checked["files"].items():
            collection.remaining(deadline)
            data = (root / name).read_bytes()
            if collection.digest(data) != expected:
                raise ValueError("runtime source changed after preflight")
            target = output / "source" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        result = collection.run_collection(
            checked["plan"],
            output / "collection",
            backend_factory,
            work_seconds=collection.remaining(deadline),
        )
        collection.remaining(deadline)
        collection.write(
            output / "status.json",
            dict(
                status=result["status"],
                protocol_id=checked["plan"]["protocol_id"],
                training_executed=False,
            ),
        )
        collection.remaining(deadline)
        return result
    except BaseException as error:
        primary = error
        collection.preserve(
            primary,
            lambda: collection.write(
                output / "v2-failure.json",
                dict(status="failed", error_type=type(primary).__name__, error=repr(primary)),
            ),
        )
        collection.preserve(
            primary, lambda: collection.write(output / "status.json", dict(status="failed"))
        )
        raise


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal", type=Path, default=ROOT / PROPOSAL)
    arguments = parser.parse_args()
    print(json.dumps(preflight(arguments.proposal), indent=2, sort_keys=True))
