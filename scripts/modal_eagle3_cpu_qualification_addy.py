"""Explicit CPU-only qualification transport; default CLI only validates metadata."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import time
from pathlib import Path
from typing import Any, cast

PROFILE = "addyskmalhotra91"
OUTPUT_VOLUME = "sd-eagle3-cpu-qualification-addy-v1"
CLAIM = "eagle3-addy-cpu-qualification-v6"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def preflight(stage: Path, source_sha: str, contract_sha: str) -> dict[str, Any]:
    if sha(Path(__file__)) != source_sha:
        raise ValueError("reviewed transport source differs")
    contract = json.loads((stage / "qualification-contract.json").read_bytes())
    data = json.dumps(contract, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    if hashlib.sha256(data).hexdigest() != contract_sha or contract["profile"] != PROFILE:
        raise ValueError("reviewed contract differs")
    for name, expected in contract["source_files"].items():
        relative = Path(name)
        path = stage / relative
        if relative.is_absolute() or ".." in relative.parts or path.is_symlink():
            raise ValueError("unsafe frozen source")
        if sha(path) != expected:
            raise ValueError("frozen source differs")
    return cast(dict[str, Any], contract)


def durable(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, allow_nan=False, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def worker(contract_sha: str, run_id: str, transport_sha: str) -> dict[str, Any]:
    started = time.monotonic()
    if run_id != CLAIM:
        raise ValueError("fixed qualification run identity differs")
    import sys

    prior = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        root = Path("/opt/eagle3-baseline")
        path = root / "scripts/modal_eagle3_cpu_qualification.py"
        if hashlib.sha256(path.read_bytes()).hexdigest() != transport_sha:
            raise ValueError("executing frozen transport differs")
        spec = importlib.util.spec_from_file_location("frozen_qualification_transport", path)
        if spec is None or spec.loader is None:
            raise ImportError("frozen transport absent")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return cast(dict[str, Any], module.execute(contract_sha, run_id, started))
    except BaseException as error:
        try:
            import modal  # type: ignore[import-not-found]

            destination = Path("/evidence").resolve(strict=True) / run_id
            if not destination.exists():
                destination.mkdir()
                with (destination / "failure-override.json").open("x") as stream:
                    json.dump({"status": "failed", "error": repr(error)}, stream)
                modal.Volume.from_name(OUTPUT_VOLUME).commit()
        except BaseException as secondary:
            if hasattr(error, "add_note"):
                error.add_note("bootstrap evidence failure: " + repr(secondary))
        raise
    finally:
        sys.dont_write_bytecode = prior


def execute(contract_sha: str, run_id: str, started: float) -> dict[str, Any]:
    import modal

    root = Path("/opt/eagle3-baseline")
    spec = importlib.util.spec_from_file_location(
        "qualified_cpu", root / "scripts/eagle3_cpu_qualification.py"
    )
    if spec is None or spec.loader is None:
        raise ImportError("qualification source missing")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    contract = json.loads((root / "qualification-contract.json").read_bytes())
    return cast(
        dict[str, Any],
        module.qualify(
            root,
            Path("/evidence").resolve(strict=True) / run_id,
            contract,
            expected_contract_sha256=contract_sha,
            volume=modal.Volume.from_name(OUTPUT_VOLUME),
            started=started,
        ),
    )


def serialized_worker() -> Any:
    """Load a private module namespace so SDK serialization includes bootstrap code.

    Keeping this namespace out of sys.modules makes cloudpickle serialize the
    function by value rather than importing a local module name on the worker.
    All substantive execution still loads the hash-bound staged transport.
    """
    spec = importlib.util.spec_from_file_location(
        "eagle3_qualification_serialized_bootstrap", Path(__file__)
    )
    if spec is None or spec.loader is None:
        raise ImportError("serialized bootstrap source missing")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.worker


def launch(
    stage: Path,
    source_sha: str,
    contract_sha: str,
    allocation: Path,
    allocation_sha: str,
    receipts: Path,
) -> dict[str, Any]:
    contract = preflight(stage, source_sha, contract_sha)
    if sha(allocation) != allocation_sha:
        raise ValueError("allocation review differs")
    reviewed = json.loads(allocation.read_bytes())
    if (
        reviewed.get("profile") != PROFILE
        or reviewed.get("contract_sha256") != contract_sha
        or reviewed.get("transport_sha256") != source_sha
        or reviewed.get("approved") is not True
        or not 0 <= time.time() - reviewed["checked_at_unix"] <= 300
        or reviewed.get("active_tasks") != 0
        or reviewed.get("maximum_usd") != 1.0
        or reviewed.get("remaining_allowance_usd", 0) < 1.0
    ):
        raise ValueError("fresh complete allocation review required")
    evidence = reviewed.get("evidence", {})
    if set(evidence) != {"identity", "jobs", "billing"}:
        raise ValueError("complete allocation evidence required")
    for item in evidence.values():
        if sha(Path(item["path"])) != item["sha256"]:
            raise ValueError("allocation evidence bytes differ")
    if os.environ.get("MODAL_PROFILE") != PROFILE:
        raise ValueError("active profile differs")
    durable(
        receipts / (CLAIM + ".reserved.json"),
        {
            "contract_sha256": contract_sha,
            "transport_sha256": source_sha,
            "allocation_sha256": allocation_sha,
            "status": "reserved",
        },
    )
    import modal

    claims = modal.Dict.from_name("eagle3-qualification-claims-v1", create_if_missing=True)
    if not claims.put(CLAIM, {"contract_sha256": contract_sha}, skip_if_exists=True):
        raise ValueError("permanent qualification claim already consumed")
    app = modal.App("eagle3-cpu-qualification-addy-v6")
    image = (
        modal.Image.from_registry(contract["image"])
        .entrypoint([])
        .env({"PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
        .add_local_dir(stage, "/opt/eagle3-baseline", copy=True)
    )
    output = modal.Volume.from_name(OUTPUT_VOLUME, create_if_missing=True)
    cache = modal.Volume.from_name("sd-eagle3-model-cache-addy-v1")
    function = app.function(
        image=image,
        cpu=(4, 4),
        memory=(65536, 65536),
        timeout=900,
        startup_timeout=60,
        scaledown_window=2,
        retries=0,
        max_containers=1,
        serialized=True,
        volumes={"/models": cache.read_only(), "/evidence": output},
    )(serialized_worker())
    with app.run(detach=True):
        call = function.spawn(contract_sha, CLAIM, source_sha)
        result = {
            "call_id": call.object_id,
            "app_id": app.app_id,
            "profile": PROFILE,
            "run_kind": "eagle3_cpu_qualification",
            "run_id": CLAIM,
            "volume": OUTPUT_VOLUME,
            "remote_run_dir": "/" + CLAIM,
            "monitoring_required": True,
            "contract_sha256": contract_sha,
        }
        durable(receipts / (CLAIM + ".submitted.json"), result)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--contract-sha256", required=True)
    args = parser.parse_args()
    print(json.dumps(preflight(args.stage, args.source_sha256, args.contract_sha256), indent=2))
