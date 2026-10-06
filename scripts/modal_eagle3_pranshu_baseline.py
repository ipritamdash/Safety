"""Prospective ordinary baseline transport, gated on audited CPU qualification."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import time
from pathlib import Path
from typing import Any, cast

PROFILE = "pranshu0319"
OUTPUT_VOLUME = "sd-eagle3-pranshu-baseline-v1"
CLAIM = "eagle3-ordinary-baseline-post-review-v1"


def check_deadline(deadline: float | None) -> None:
    if deadline is not None and (not math.isfinite(deadline) or time.monotonic() >= deadline):
        raise TimeoutError("baseline shared deadline exhausted")


def sha(path: Path, deadline: float | None = None) -> str:
    check_deadline(deadline)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
            check_deadline(deadline)
    check_deadline(deadline)
    return digest.hexdigest()


def preflight(
    stage: Path, source_sha: str, contract_sha: str, *, deadline: float | None = None
) -> dict[str, Any]:
    if sha(Path(__file__), deadline) != source_sha:
        raise ValueError("reviewed transport source differs")
    contract = json.loads((stage / "baseline-contract.json").read_bytes())
    data = json.dumps(contract, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    if hashlib.sha256(data).hexdigest() != contract_sha or contract["profile"] != PROFILE:
        raise ValueError("reviewed contract differs")
    for name, expected in contract["source_files"].items():
        relative = Path(name)
        path = stage / relative
        if relative.is_absolute() or ".." in relative.parts or path.is_symlink():
            raise ValueError("unsafe frozen source")
        if sha(path, deadline) != expected:
            raise ValueError("frozen source differs")
    qualification_admission(contract, stage, deadline=deadline)
    check_deadline(deadline)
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
        raise ValueError("fixed baseline run identity differs")
    import sys

    prior = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        root = Path("/opt/eagle3-baseline")
        path = root / "scripts/modal_eagle3_pranshu_baseline.py"
        if hashlib.sha256(path.read_bytes()).hexdigest() != transport_sha:
            raise ValueError("executing frozen transport differs")
        spec = importlib.util.spec_from_file_location("frozen_pranshu_baseline_transport", path)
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


def qualification_admission(
    contract: dict[str, Any], root: Path, *, deadline: float | None = None
) -> None:
    """A new audit binds actual qualified bytes; historical receipt is untouched."""
    qualified = contract["qualification"]
    if qualified.get("independently_audited") is not True:
        raise ValueError("successful independently audited qualification required")
    receipt_path = root / "qualification-receipt.json"
    audit_path = root / "qualification-root-audit.json"
    if (
        sha(receipt_path, deadline) != qualified["receipt_sha256"]
        or sha(audit_path, deadline) != qualified["audit_sha256"]
    ):
        raise ValueError("qualified receipt or audit bytes differ")
    receipt = json.loads(receipt_path.read_bytes())
    audit = json.loads(audit_path.read_bytes())
    required = {
        "authenticated_functioncall": "returned",
        "complete_archive_independently_rehashed": True,
        "source_count": 113,
        "source_files_equal": True,
        "all20asset_receipt_pins_equal": True,
        "actual_deployed_engine_sources_equal": True,
        "actual_engine_source_count": 28,
        "contract_sha256": qualified["contract_sha256"],
        "receipt_sha256": qualified["receipt_sha256"],
        "call_id": qualified["call_id"],
        "draft_schema": receipt.get("draft_weight_schema"),
    }
    if any(type(audit.get(k)) is not type(v) or audit.get(k) != v for k, v in required.items()):
        raise ValueError("independent qualification audit assertions differ")
    check_deadline(deadline)
    if (
        receipt.get("status") != "cpu_qualification_complete"
        or receipt.get("profile") != PROFILE
        or receipt.get("contract_sha256") != qualified["contract_sha256"]
        or receipt.get("gpu_allocated") is not False
    ):
        raise ValueError("qualified runtime receipt differs")
    qcontract_path = root / "qualification-contract.json"
    qcontract = json.loads(qcontract_path.read_bytes())
    encoded = json.dumps(qcontract, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    if hashlib.sha256(encoded).hexdigest() != qualified["contract_sha256"]:
        raise ValueError("qualification source contract differs")
    if qcontract["image"] != contract["image"] or qcontract["assets"] != contract["assets"]:
        raise ValueError("qualified image/model identity differs")
    expected = dict(qcontract["source_files"])
    expected["scripts/modal_eagle3_pranshu_baseline.py"] = contract["transport_sha256"]
    if contract["source_files"] != expected:
        raise ValueError("qualified source closure differs")
    if sum(len(contract["assets"][role]["files"]) for role in ("target", "draft")) != 20:
        raise ValueError("complete twenty-asset qualification required")
    for role in ("target", "draft"):
        observed = receipt["checkpoints"][role]["files"]
        if set(observed) != set(contract["assets"][role]["files"]):
            raise ValueError("qualified asset closure differs")
        for name, pin in contract["assets"][role]["files"].items():
            actual = observed[name]
            if (
                actual.get("valid") is not True
                or actual.get("sha256") != pin["sha256"]
                or actual.get("size") != pin["bytes"]
            ):
                raise ValueError("qualified asset bytes differ")
    check_deadline(deadline)
    if receipt.get("draft_weight_schema", {}).get("hot_token_mapping_count") != 32000:
        raise ValueError("qualified draft schema differs")


def execute(contract_sha: str, run_id: str, started: float) -> dict[str, Any]:
    import modal

    root = Path("/opt/eagle3-baseline")
    deadline = started + 750
    if time.monotonic() >= deadline:
        raise TimeoutError("baseline shared deadline exhausted")
    contract = preflight(root, sha(Path(__file__), deadline), contract_sha, deadline=deadline)
    spec = importlib.util.spec_from_file_location(
        "baseline_qualified_helpers", root / "scripts/eagle3_cpu_qualification.py"
    )
    if spec is None or spec.loader is None:
        raise ImportError("qualified helper absent")
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    destination = Path("/evidence").resolve(strict=True) / run_id
    destination.mkdir(parents=True, exist_ok=False)
    volume = modal.Volume.from_name(OUTPUT_VOLUME)
    try:
        helper.check(deadline)
        helper.write(destination / "submission.json", contract)
        for name, expected in contract["source_files"].items():
            target = destination / "source" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((root / name).read_bytes())
            if helper.digest(target, deadline) != expected:
                raise ValueError("archived baseline source differs")
        for name in (
            "qualification-receipt.json",
            "qualification-root-audit.json",
            "qualification-contract.json",
        ):
            (destination / name).write_bytes((root / name).read_bytes())
        baseline = helper.load_baseline(root)
        runtime = baseline.runtime_module(root)
        mount = Path("/models").resolve(strict=True)
        paths = {}
        for role in ("target", "draft"):
            relative = Path(contract["assets"][role]["path"]).relative_to("/models")
            if ".." in relative.parts or any(
                (mount / Path(*relative.parts[:i])).is_symlink()
                for i in range(1, len(relative.parts) + 1)
            ):
                raise ValueError("unsafe snapshot below readonly model mount")
            paths[role] = mount / relative
            if {p.name for p in paths[role].iterdir()} != set(contract["assets"][role]["files"]):
                raise ValueError("baseline model asset closure differs")
            if any(p.is_symlink() or not p.is_file() for p in paths[role].iterdir()):
                raise ValueError("baseline model assets must be regular nonsymlink files")
        report = runtime.run(
            paths["target"], paths["draft"], destination / "runtime", volume, deadline=deadline
        )
        flags = ("greedy_identity_met", "task_success_met", "native_route_met")
        if (
            report.get("status") != "baseline_collection_complete"
            or any(type(report.get(k)) is not bool for k in (*flags, "gate_pass"))
            or report["gate_pass"] != all(report[k] for k in flags)
        ):
            raise ValueError("baseline report gates differ")
        preflight(root, sha(Path(__file__), deadline), contract_sha, deadline=deadline)
        helper.write(
            destination / "launcher-status.json",
            {"status": "baseline_collection_complete", "gate_pass": report["gate_pass"]},
        )
        expected_inventory = helper.inventory(destination, deadline)
        volume.commit()
        helper.check(deadline)
        volume.reload()
        if helper.inventory(destination, deadline) != expected_inventory:
            raise ValueError("baseline committed evidence differs")
        helper.check(deadline)
        return cast(dict[str, Any], json.loads(json.dumps(report, allow_nan=False)))
    except BaseException as error:
        try:
            helper.write(
                destination / "failure-override.json", {"status": "failed", "error": repr(error)}
            )
            volume.commit()
        except BaseException as secondary:
            if hasattr(error, "add_note"):
                error.add_note("baseline failure publication: " + repr(secondary))
        raise


def serialized_worker() -> Any:
    """Load a private module namespace so SDK serialization includes bootstrap code.

    Keeping this namespace out of sys.modules makes cloudpickle serialize the
    function by value rather than importing a local module name on the worker.
    All substantive execution still loads the hash-bound staged transport.
    """
    spec = importlib.util.spec_from_file_location(
        "eagle3_baseline_serialized_bootstrap", Path(__file__)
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
        or reviewed.get("maximum_usd") != 4.0
        or reviewed.get("remaining_allowance_usd", 0) < 4.0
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
        Path.home() / ".local/state/specdec-claims" / (CLAIM + ".json"),
        {"contract_sha256": contract_sha, "transport_sha256": source_sha, "status": "reserved"},
    )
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

    claims = modal.Dict.from_name("eagle3-baseline-claims-v1", create_if_missing=True)
    if not claims.put(CLAIM, {"contract_sha256": contract_sha}, skip_if_exists=True):
        raise ValueError("permanent baseline claim already consumed")
    app = modal.App("eagle3-pranshu-baseline-v1")
    image = (
        modal.Image.from_registry(contract["image"])
        .entrypoint([])
        .env({"PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
        .add_local_dir(stage, "/opt/eagle3-baseline", copy=True)
    )
    output = modal.Volume.from_name(OUTPUT_VOLUME, create_if_missing=True)
    cache = modal.Volume.from_name("sd-eagle3-model-cache-v1")
    function = app.function(
        image=image,
        gpu="H100!",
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
            "run_kind": "eagle3_baseline",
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
