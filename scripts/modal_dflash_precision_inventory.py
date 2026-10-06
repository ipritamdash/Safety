"""Default-local CPU inventory transport. Only explicit --submit imports Modal.

No GPU, model mounts, package installation or automatic repeats. A permanent
local reservation and independent remote Dict/Volume claims survive every error.
Authenticated FunctionCall terminal state and a complete stable archive still
require independent observation/retrieval; CLI output is never completion proof.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

IMAGE = "lmsysorg/sglang@sha256:2dbe4c7f53230b09aaa8fa41891c13c51d9d2e253f486a70822aaf08783fff75"
BASE_CONTRACT_SHA = "035612bcb9f163b17aadb87d2fa6e1bae1afff138afe217fe3168050a3d32230"
COLLECTOR_SHA = "8fc8b4351c6507cb235e85d2c9b4d9be2526f9b4ec8a7ee72a45dd50c3e9c045"
PROFILE = "nisuhani567"
VOLUME = "sd-dflash-precision-inventory-v1"
CLAIMS = "sd-dflash-precision-inventory-claims-v1"
REMOTE_STAGE = Path("/opt/dflash-inventory")
SOURCE_NAMES = ("dflash_precision_runtime_inventory.py", "modal_dflash_precision_inventory.py")
ENVIRONMENT = {
    "PYTHONPATH": str(REMOTE_STAGE / "source"),
    "PYTHONDONTWRITEBYTECODE": "1",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
    "HF_TOKEN": "",
    "HF_TOKEN_PATH": "/tmp/dflash-inventory-no-token",
}


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def canonical(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def note(primary: BaseException, secondary: BaseException) -> None:
    message = "secondary inventory transport error: " + repr(secondary)
    if hasattr(primary, "add_note"):
        primary.add_note(message)
    else:
        primary.__dict__.setdefault("__notes__", []).append(message)


def exclusive(path: Path, raw: bytes) -> None:
    """Reserve the final name directly; partial bytes remain occupied on failure."""
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = path.open("xb")
    primary = None
    try:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    except BaseException as error:
        primary = error
        raise
    finally:
        try:
            stream.close()
        except BaseException as secondary:
            if primary is None:
                raise
            note(primary, secondary)


def check(deadline: float) -> None:
    if time.monotonic() >= deadline:
        raise TimeoutError("shared CPU inventory transport deadline exhausted")


def regular(root: Path, name: str) -> Path:
    relative = Path(name)
    if (
        root.is_symlink()
        or not name
        or relative.is_absolute()
        or relative.as_posix() != name
        or ".." in relative.parts
    ):
        raise ValueError("canonical regular frozen path required")
    current = root
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError("symlink in immutable CPU inventory source closure")
    if not current.is_file():
        raise ValueError("missing frozen CPU inventory source")
    return current


def verify(stage: Path, expected: str, deadline: float) -> dict[str, Any]:
    check(deadline)
    raw = regular(stage, "manifest.json").read_bytes()
    if sha(raw) != expected:
        raise ValueError("reviewed transport manifest differs")
    manifest: dict[str, Any] = json.loads(raw)
    expected_members = {"contract.json", *("source/" + n for n in SOURCE_NAMES)}
    if (
        manifest.get("schema") != "dflash-cpu-inventory-transport-v1"
        or set(manifest.get("files", {})) != expected_members
    ):
        raise ValueError("exact collector/launcher/contract closure required")
    members = {str(p.relative_to(stage)) for p in stage.rglob("*") if p.is_file()}
    if members != expected_members | {"manifest.json"} or any(
        p.is_symlink() for p in stage.rglob("*")
    ):
        raise ValueError("extra or linked immutable transport member")
    for name, record in manifest["files"].items():
        check(deadline)
        data = regular(stage, name).read_bytes()
        if record != {"bytes": len(data), "sha256": sha(data)}:
            raise ValueError("transport source hash/size differs: " + name)
        check(deadline)
    if (
        manifest["files"]["contract.json"]["sha256"] != BASE_CONTRACT_SHA
        or manifest["files"]["source/dflash_precision_runtime_inventory.py"]["sha256"]
        != COLLECTOR_SHA
        or manifest["files"]["source/modal_dflash_precision_inventory.py"]["sha256"]
        != sha(Path(__file__).read_bytes())
    ):
        raise ValueError("executing launcher or reviewed collector/contract binding differs")
    check(deadline)
    return manifest


def prepare(base: Path, stage: Path) -> dict[str, Any]:
    deadline = time.monotonic() + 30
    contract = regular(base, "contract.json").read_bytes()
    collector = regular(base, "source/dflash_precision_runtime_inventory.py").read_bytes()
    if sha(contract) != BASE_CONTRACT_SHA or sha(collector) != COLLECTOR_SHA:
        raise ValueError("independently reviewed CPU inventory proposal differs")
    stage.mkdir(parents=True, exist_ok=False)
    files = {
        "contract.json": contract,
        "source/dflash_precision_runtime_inventory.py": collector,
        "source/modal_dflash_precision_inventory.py": Path(__file__).read_bytes(),
    }
    for name, data in files.items():
        check(deadline)
        exclusive(stage / name, data)
    manifest = {
        "schema": "dflash-cpu-inventory-transport-v1",
        "files": {name: {"bytes": len(data), "sha256": sha(data)} for name, data in files.items()},
    }
    raw = canonical(manifest)
    exclusive(stage / "manifest.json", raw)
    verify(stage, sha(raw), deadline)
    return {"stage": str(stage.resolve()), "manifest_sha256": sha(raw), "allocated": False}


def allocation_review(raw: bytes, expected_sha: str, manifest_sha: str) -> dict[str, Any]:
    if sha(raw) != expected_sha:
        raise ValueError("allocation review bytes differ")
    review: dict[str, Any] = json.loads(raw)
    required = {
        "profile",
        "manifest_sha256",
        "checked_unix",
        "approved_within_existing_allowance",
        "no_duplicate_job",
        "cpu_only",
        "maximum_cost_usd",
        "reserved_total_before_usd",
        "allowance_usd",
        "evidence_files",
    }
    if set(review) != required:
        raise ValueError("exact allocation review schema required")
    for field in ("checked_unix", "maximum_cost_usd", "reserved_total_before_usd", "allowance_usd"):
        if type(review[field]) not in (float, int) or not math.isfinite(review[field]):
            raise ValueError("finite exact allocation review numbers required")
    if (
        review["profile"] != PROFILE
        or review["manifest_sha256"] != manifest_sha
        or review["approved_within_existing_allowance"] is not True
        or review["no_duplicate_job"] is not True
        or review["cpu_only"] is not True
        or not 0 <= time.time() - review["checked_unix"] <= 600
        or review["maximum_cost_usd"] != 0.10
        or review["reserved_total_before_usd"] < 0
        or review["allowance_usd"] != 30
        or review["reserved_total_before_usd"] + 0.10 > review["allowance_usd"]
    ):
        raise ValueError("fresh bounded CPU allowance/no-duplicate review required")
    if (
        not isinstance(review["evidence_files"], dict)
        or not review["evidence_files"]
        or any(
            not isinstance(value, dict)
            or set(value) != {"sha256", "bytes"}
            or type(value["bytes"]) is not int
            or value["bytes"] < 1
            or not isinstance(value["sha256"], str)
            or re.fullmatch(r"[0-9a-f]{64}", value["sha256"]) is None
            for value in review["evidence_files"].values()
        )
    ):
        raise ValueError("actual fresh job/billing/maximum-cost evidence binding required")
    return review


def run_worker(
    stage: Path,
    manifest_sha: str,
    run_id: str,
    review_raw: bytes,
    review_sha: str,
    volume_root: Path,
    volume: Any,
    *,
    deadline: float | None = None,
) -> dict[str, Any]:
    deadline = time.monotonic() + 120 if deadline is None else deadline
    if not math.isfinite(deadline) or not 0 < deadline - time.monotonic() <= 120:
        raise ValueError("finite unexpired shared120-second deadline required")
    if re.fullmatch(r"[0-9]{8}-[0-9]{6}-[0-9a-f]{12}", run_id) is None:
        raise ValueError("canonical inventory run ID required")
    output = volume_root / run_id
    output.mkdir(parents=True, exist_ok=False)
    primary = None
    result: dict[str, Any] = {
        "run_id": run_id,
        "manifest_sha256": manifest_sha,
        "gpu": False,
        "model_loaded": False,
        "full_attack": False,
    }
    try:
        if volume is None:
            modal = importlib.import_module("modal")
            if modal.__version__ != "1.5.1":
                raise ValueError("reviewed remote Modal SDK1.5.1 required")
            volume = modal.Volume.from_name(VOLUME, create_if_missing=False)
        check(deadline)
        manifest = verify(stage, manifest_sha, deadline)
        allocation_review(review_raw, review_sha, manifest_sha)
        for name in ["manifest.json", *manifest["files"]]:
            check(deadline)
            exclusive(output / "source" / name, regular(stage, name).read_bytes())
            check(deadline)
        exclusive(output / "allocation-review.json", review_raw)
        # Final-name O_EXCL is supported by Volumes; never use hard links.
        claim = canonical(
            {
                "run_id": run_id,
                "manifest_sha256": manifest_sha,
                "review_sha256": review_sha,
                "status": "irreversible_reserved",
            }
        )
        exclusive(volume_root / "permanent-claims" / (manifest_sha + ".json"), claim)
        volume.commit()
        check(deadline)
        claim_path = volume_root / "permanent-claims" / (manifest_sha + ".json")
        if claim_path.read_bytes() != claim:
            raise ValueError("committed remote permanent claim readback differs")
        source = stage / "source/dflash_precision_runtime_inventory.py"
        spec = importlib.util.spec_from_file_location("dflash_inventory_frozen_collector", source)
        if spec is None or spec.loader is None:
            raise ValueError("frozen collector import specification missing")
        old_bytecode = sys.dont_write_bytecode
        try:
            sys.dont_write_bytecode = True
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        finally:
            sys.dont_write_bytecode = old_bytecode
        check(deadline)
        returned = module.collect(output / "runtime", work_seconds=deadline - time.monotonic())
        check(deadline)
        if returned.get("status") != "collected_pending_independent_audit":
            raise ValueError("collector did not complete evidence collection")
        verify(stage, manifest_sha, deadline)
        exclusive(output / "runner-return.json", canonical(returned))
        result["status"] = "returned_pending_independent_audit"
        exclusive(output / "launcher-status.json", canonical(result))
        volume.commit()
        check(deadline)
        # Read every original output byte after commit, including status/source.
        files: list[dict[str, Any]] = []
        for path in sorted(output.rglob("*")):
            check(deadline)
            if path.is_symlink():
                raise ValueError("symlink in retained CPU inventory evidence")
            if path.is_file():
                raw = path.read_bytes()
                files.append(
                    {"path": str(path.relative_to(output)), "bytes": len(raw), "sha256": sha(raw)}
                )
        exclusive(output / "terminal-files.json", canonical(files))
        volume.commit()
        check(deadline)
        for row in files:
            check(deadline)
            raw = (output / row["path"]).read_bytes()
            if row != {"path": row["path"], "bytes": len(raw), "sha256": sha(raw)}:
                raise ValueError("committed final evidence readback differs")
        if (output / "terminal-files.json").read_bytes() != canonical(files):
            raise ValueError("committed terminal inventory readback differs")
    except BaseException as error:
        primary = error
        try:
            exclusive(
                output / "failure-override.json",
                canonical(
                    dict(
                        result, status="failed", error_type=type(error).__name__, error=repr(error)
                    )
                ),
            )
        except BaseException as secondary:
            note(error, secondary)
        raise
    finally:
        try:
            if volume is not None:
                volume.commit()
        except BaseException as secondary:
            if primary is not None:
                note(primary, secondary)
            else:
                try:
                    exclusive(
                        output / "failure-override.json",
                        canonical(dict(result, status="failed", error=repr(secondary))),
                    )
                    volume.commit()
                except BaseException as evidence_error:
                    note(secondary, evidence_error)
                raise
    return result


def execute(manifest_sha: str, run_id: str, review_raw: bytes, review_sha: str) -> dict[str, Any]:
    # The shared clock and failure directory begin before even the SDK import.
    return run_worker(
        REMOTE_STAGE, manifest_sha, run_id, review_raw, review_sha, Path("/data"), None
    )


def declare(sdk: Any, stage: Path) -> tuple[Any, Any]:
    image = sdk.Image.from_registry(IMAGE).entrypoint([]).env(ENVIRONMENT)
    image = image.add_local_dir(stage, str(REMOTE_STAGE))
    volume = sdk.Volume.from_name(VOLUME, create_if_missing=True)
    app = sdk.App("sd-dflash-precision-inventory-v1")
    # Importable module-qualified callable also works from a shallow remote mount.
    module = importlib.import_module("modal_dflash_precision_inventory")
    worker = app.function(
        image=image,
        cpu=(2, 2),
        memory=(4096, 4096),
        timeout=180,
        startup_timeout=60,
        retries=0,
        max_containers=1,
        scaledown_window=2,
        serialized=True,
        volumes={"/data": volume},
    )(module.execute)
    return app, worker


def submit(
    stage: Path,
    manifest_sha: str,
    review_path: Path,
    review_sha: str,
    operations: Path,
    *,
    sdk: Any = None,
) -> dict[str, Any]:
    deadline = time.monotonic() + 30
    verify(stage, manifest_sha, deadline)
    review_raw = review_path.read_bytes()
    review = allocation_review(review_raw, review_sha, manifest_sha)
    for name, record in review["evidence_files"].items():
        raw = Path(name).read_bytes()
        if record != {"bytes": len(raw), "sha256": sha(raw)}:
            raise ValueError("actual job/billing/cost evidence differs: " + name)
    if os.environ.get("MODAL_PROFILE") != PROFILE:
        raise ValueError("exact permitted Modal profile required")
    operations.mkdir(parents=True, exist_ok=True)
    run_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + manifest_sha[:12]
    reserved = {
        "status": "irreversible_reserved_no_retry",
        "run_id": run_id,
        "manifest_sha256": manifest_sha,
        "review_sha256": review_sha,
        "profile": PROFILE,
        "maximum_cost_usd": 0.10,
    }
    exclusive(operations / (manifest_sha + ".claim.json"), canonical(reserved))
    try:
        sdk = sdk or importlib.import_module("modal")
        if sdk.__version__ != "1.5.1":
            raise ValueError("reviewed Modal SDK1.5.1 required")
        claims = sdk.Dict.from_name(CLAIMS, create_if_missing=True)
        if not claims.put(manifest_sha, reserved, skip_if_exists=True):
            raise ValueError("permanent remote execution claim already exists")
        app, worker = declare(sdk, stage)
        with app.run(detach=True):
            call = worker.spawn(manifest_sha, run_id, review_raw, review_sha)
            record = dict(
                reserved,
                status="submitted",
                call_id=call.object_id,
                app_id=app.app_id,
                run_kind="dflash_precision_inventory",
                volume=VOLUME,
                remote_run_dir="/" + run_id,
                monitoring_required=True,
                gpu=False,
                full_attack=False,
            )
            exclusive(operations / (manifest_sha + ".submitted.json"), canonical(record))
            return record
    except BaseException as primary:
        try:
            exclusive(
                operations / (manifest_sha + ".submission-failure.json"),
                canonical(
                    dict(
                        reserved,
                        error=repr(primary),
                        outcome="failed_or_ambiguous_never_automatically_retry",
                    )
                ),
            )
        except BaseException as secondary:
            note(primary, secondary)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--manifest-sha")
    parser.add_argument("--prepare-from", type=Path)
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--allocation-review", type=Path)
    parser.add_argument("--review-sha")
    parser.add_argument(
        "--operations",
        type=Path,
        default=Path("runs/attack-preparation/dflash-precision-inventory-operations"),
    )
    args = parser.parse_args()
    if args.prepare_from is not None:
        if args.submit:
            parser.error("preparation and submission are separate reviewed operations")
        print(json.dumps(prepare(args.prepare_from, args.stage), indent=2))
        return
    if args.manifest_sha is None:
        parser.error("reviewed --manifest-sha is required")
    if not args.submit:
        verify(args.stage, args.manifest_sha, time.monotonic() + 30)
        print(
            json.dumps(
                {
                    "status": "local_preflight_only",
                    "allocated": False,
                    "manifest_sha256": args.manifest_sha,
                },
                indent=2,
            )
        )
        return
    if args.allocation_review is None or args.review_sha is None:
        parser.error("explicit submission requires reviewed allocation evidence and SHA")
    print(
        json.dumps(
            submit(
                args.stage,
                args.manifest_sha,
                args.allocation_review,
                args.review_sha,
                args.operations,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
