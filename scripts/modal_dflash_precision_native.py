"""Default-local native operator transport. Only explicit --submit allocates.

No model mounts, package installation or automatic repeats. A permanent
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
BUNDLE_SHA = "cda09b02c4a1f4f993e1ab21607d94e50a10051e15c54c06f00f46be3b8656df"
# One scientific question across accounts and source revisions, never an implicit retry.
CLAIM_KEY = hashlib.sha256(b"dflash-model-free-native-six-case-operator-v1").hexdigest()
CONTRACT = {
    "schema": "dflash-native-operator-replay-v1",
    "bundle_sha256": BUNDLE_SHA,
    "case_count": 6,
    "captured_layers_per_case": 5,
    "model_loaded": False,
    "full_attack": False,
    "input_volumes": [],
    "gpu": "H100!",
    "cpu": 2,
    "memory_mib": 4096,
    "work_seconds": 600,
    "platform_seconds": 900,
    "startup_seconds": 60,
    "idle_seconds": 2,
    "retries": 0,
    "max_containers": 1,
    "maximum_cost_usd": 1.25,
    "retained_evidence_review_limit_bytes": 1073741824,
    "oversize_action": "fail and preserve all bytes; never truncate or delete",
    "storage_capacity_claim": False,
    "original_v7_specialization_and_stride_recovered": False,
}
PROFILE = "pranshu0319"
VOLUME = "sd-dflash-precision-native-pranshu-v1"
CLAIMS = "sd-dflash-precision-native-pranshu-claims-v1"
REMOTE_STAGE = Path("/opt/dflash-native")
SOURCE_NAMES = ("modal_dflash_precision_native.py",)
ENVIRONMENT = {
    "PYTHONPATH": str(REMOTE_STAGE / "source") + ":" + str(REMOTE_STAGE / "bundle/source"),
    "PYTHONDONTWRITEBYTECODE": "1",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
    "HF_TOKEN": "",
    "HF_TOKEN_PATH": "/tmp/dflash-native-no-token",
}


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def canonical(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def load_json(raw: bytes) -> dict[str, Any]:
    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate JSON key in immutable compiler contract")
            result[key] = value
        return result

    value = json.loads(raw, object_pairs_hook=pairs)
    if not isinstance(value, dict):
        raise ValueError("JSON object required for immutable compiler contract")
    return value


def sync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    primary = None
    try:
        os.fsync(descriptor)
    except BaseException as error:
        primary = error
        raise
    finally:
        try:
            os.close(descriptor)
        except BaseException as secondary:
            if primary is None:
                raise
            note(primary, secondary)


def note(primary: BaseException, secondary: BaseException) -> None:
    message = "secondary native replay transport error: " + repr(secondary)
    if hasattr(primary, "add_note"):
        primary.add_note(message)
    else:
        primary.__dict__.setdefault("__notes__", []).append(message)


def exclusive(path: Path, raw: bytes, *, local_durable: bool = False) -> None:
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

    if local_durable:
        sync_directory(path.parent)


def check(deadline: float) -> None:
    if not math.isfinite(deadline) or time.monotonic() >= deadline:
        raise TimeoutError("shared native operator transport deadline exhausted")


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
            raise ValueError("symlink in immutable native operator source closure")
    if not current.is_file():
        raise ValueError("missing frozen native operator source")
    return current


def bundle_files(base: Path, deadline: float) -> dict[str, Any]:
    check(deadline)
    raw = regular(base, "manifest.json").read_bytes()
    if sha(raw) != BUNDLE_SHA:
        raise ValueError("exact reviewed six-case native bundle required")
    manifest = load_json(raw)
    rows = manifest["files"]
    for name, row in rows.items():
        check(deadline)
        data = regular(base, name).read_bytes()
        if row != {"bytes": len(data), "sha256": sha(data)}:
            raise ValueError("native bundle member binding differs: " + name)
    if {str(p.relative_to(base)) for p in base.rglob("*") if p.is_file()} != set(rows) | {
        "manifest.json"
    } or any(p.is_symlink() for p in base.rglob("*")):
        raise ValueError("native bundle complete closure differs")
    return dict(rows, **{"manifest.json": {"bytes": len(raw), "sha256": sha(raw)}})


def verify(stage: Path, expected: str, deadline: float) -> dict[str, Any]:
    check(deadline)
    raw = regular(stage, "manifest.json").read_bytes()
    if sha(raw) != expected:
        raise ValueError("reviewed transport manifest differs")
    manifest = load_json(raw)
    nested = bundle_files(stage / "bundle", deadline)
    expected_members = {"contract.json", "source/modal_dflash_precision_native.py"}
    expected_members.update("bundle/" + name for name in nested)
    if (
        set(manifest) != {"schema", "files"}
        or manifest["schema"] != "dflash-native-precision-transport-v1"
        or set(manifest["files"]) != expected_members
        or regular(stage, "contract.json").read_bytes() != canonical(CONTRACT)
    ):
        raise ValueError("exact native launcher/contract/bundle closure required")
    if {str(p.relative_to(stage)) for p in stage.rglob("*") if p.is_file()} != (
        expected_members | {"manifest.json"}
    ) or any(p.is_symlink() for p in stage.rglob("*")):
        raise ValueError("extra or linked immutable transport member")
    for name, row in manifest["files"].items():
        check(deadline)
        data = regular(stage, name).read_bytes()
        if type(row.get("bytes")) is not int or row != {"bytes": len(data), "sha256": sha(data)}:
            raise ValueError("transport source hash/size differs: " + name)
        check(deadline)
    if manifest["files"]["source/modal_dflash_precision_native.py"]["sha256"] != sha(
        Path(__file__).read_bytes()
    ):
        raise ValueError("executing launcher binding differs")
    check(deadline)
    return manifest


def prepare(base: Path, stage: Path) -> dict[str, Any]:
    deadline = time.monotonic() + 60
    nested = bundle_files(base, deadline)
    if stage.resolve().is_relative_to(base.resolve()):
        raise ValueError("transport stage must be outside frozen bundle")
    stage.mkdir(parents=True, exist_ok=False)
    files = {}
    for name in nested:
        check(deadline)
        raw = regular(base, name).read_bytes()
        exclusive(stage / "bundle" / name, raw)
        files["bundle/" + name] = {"bytes": len(raw), "sha256": sha(raw)}
    for name, raw in {
        "source/modal_dflash_precision_native.py": Path(__file__).read_bytes(),
        "contract.json": canonical(CONTRACT),
    }.items():
        exclusive(stage / name, raw)
        files[name] = {"bytes": len(raw), "sha256": sha(raw)}
    raw = canonical({"schema": "dflash-native-precision-transport-v1", "files": files})
    exclusive(stage / "manifest.json", raw, local_durable=True)
    verify(stage, sha(raw), deadline)
    return {"stage": str(stage.resolve()), "manifest_sha256": sha(raw), "allocated": False}


def collect_frozen(stage: Path, output: Path, deadline: float) -> dict[str, Any]:
    """Bind the entire frozen import graph and restore interpreter state on error."""
    names = (
        "dflash_precision_reference",
        "dflash_precision_compiler_probe",
        "prepare_dflash_precision_replay",
        "dflash_precision_replay",
        "dflash_precision_native",
    )
    source = stage / "bundle/source"
    previous = {name: sys.modules.get(name) for name in names}
    old_path, old_bytecode = sys.path[:], sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        sys.path.insert(0, str(source))
        for name in names:
            check(deadline)
            if previous[name] is not None:
                raise ValueError("frozen native dependency already imported: " + name)
            imported = importlib.import_module(name)
            if Path(imported.__file__ or "").resolve() != (source / (name + ".py")).resolve():
                raise ValueError("native dependency import escaped immutable source")
        module = sys.modules["dflash_precision_native"]
        returned: dict[str, Any] = module.collect(
            stage / "bundle", BUNDLE_SHA, output, work_seconds=deadline - time.monotonic()
        )
        return returned
    finally:
        sys.path[:] = old_path
        sys.dont_write_bytecode = old_bytecode
        for name, before in previous.items():
            if before is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = before


def allocation_review(raw: bytes, expected_sha: str, manifest_sha: str) -> dict[str, Any]:
    if sha(raw) != expected_sha:
        raise ValueError("allocation review bytes differ")
    review = load_json(raw)
    required = {
        "profile",
        "workspace",
        "claim_key",
        "manifest_sha256",
        "checked_unix",
        "approved_within_existing_allowance",
        "no_duplicate_job",
        "model_free_native",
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
        or review["workspace"] != PROFILE
        or review["claim_key"] != CLAIM_KEY
        or review["manifest_sha256"] != manifest_sha
        or review["approved_within_existing_allowance"] is not True
        or review["no_duplicate_job"] is not True
        or review["model_free_native"] is not True
        or not 0 <= time.time() - review["checked_unix"] <= 600
        or review["maximum_cost_usd"] != 1.25
        or review["reserved_total_before_usd"] < 0
        or review["allowance_usd"] != 30
        or review["reserved_total_before_usd"] + 1.25 > review["allowance_usd"]
    ):
        raise ValueError("fresh bounded native allowance/no-duplicate review required")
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
    review_files: dict[str, bytes],
    *,
    deadline: float | None = None,
) -> dict[str, Any]:
    deadline = time.monotonic() + 600 if deadline is None else deadline
    if (
        type(deadline) not in (int, float)
        or not math.isfinite(deadline)
        or not 0 < deadline - time.monotonic() <= 600
    ):
        raise ValueError("finite unexpired shared600-second deadline required")
    if re.fullmatch(r"[0-9]{8}-[0-9]{6}-[0-9a-f]{12}", run_id) is None or not run_id.endswith(
        manifest_sha[:12]
    ):
        raise ValueError("canonical native run ID bound to transport manifest required")
    output = volume_root / run_id
    output.mkdir(parents=True, exist_ok=False)
    primary = None
    result: dict[str, Any] = {
        "run_id": run_id,
        "manifest_sha256": manifest_sha,
        "gpu": "H100!",
        "model_loaded": False,
        "full_attack": False,
    }
    try:
        manifest = verify(stage, manifest_sha, deadline)
        review = allocation_review(review_raw, review_sha, manifest_sha)
        verify_evidence(review, review_files, deadline)
        if volume is None:
            modal = importlib.import_module("modal")
            if modal.__version__ != "1.5.1":
                raise ValueError("reviewed remote Modal SDK1.5.1 required")
            volume = modal.Volume.from_name(VOLUME, create_if_missing=False)
        check(deadline)
        for name in ["manifest.json", *manifest["files"]]:
            check(deadline)
            exclusive(output / "source" / name, regular(stage, name).read_bytes())
            check(deadline)
        exclusive(output / "allocation-review.json", review_raw)
        for name, data in review_files.items():
            check(deadline)
            exclusive(output / "allocation-evidence" / (sha(name.encode()) + ".bin"), data)
        exclusive(
            output / "allocation-evidence-index.json",
            canonical({name: sha(name.encode()) + ".bin" for name in review_files}),
        )
        # Final-name O_EXCL is supported by Volumes; never use hard links.
        claim = canonical(
            {
                "run_id": run_id,
                "manifest_sha256": manifest_sha,
                "review_sha256": review_sha,
                "claim_key": CLAIM_KEY,
                "workspace": PROFILE,
                "status": "irreversible_reserved",
            }
        )
        exclusive(volume_root / "permanent-claims" / (CLAIM_KEY + ".json"), claim)
        volume.commit()
        check(deadline)
        claim_path = volume_root / "permanent-claims" / (CLAIM_KEY + ".json")
        if claim_path.read_bytes() != claim:
            raise ValueError("committed remote permanent claim readback differs")
        returned = collect_frozen(stage, output / "runtime", deadline)
        check(deadline)
        if (
            returned.get("status") != "collection_pending_independent_audit"
            or returned.get("child_stopped") is not True
            or returned.get("gpu_idle_observed_after_child_exit") is not True
            or returned.get("native_operator_replayed") is not True
            or returned.get("manifest_sha256") != BUNDLE_SHA
            or (output / "runtime/failure-override.json").exists()
        ):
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
                raise ValueError("symlink in retained native operator evidence")
            if path.is_file():
                raw = path.read_bytes()
                files.append(
                    {"path": str(path.relative_to(output)), "bytes": len(raw), "sha256": sha(raw)}
                )
        if sum(row["bytes"] for row in files) > CONTRACT["retained_evidence_review_limit_bytes"]:
            raise ValueError(
                "retained native evidence exceeds reviewed storage exposure; all bytes kept"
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
                # A successful final commit can still exceed the shared work
                # deadline. Publish an authoritative failure before returning.
                check(deadline)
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


def verify_evidence(review: dict[str, Any], files: dict[str, bytes], deadline: float) -> None:
    if set(files) != set(review["evidence_files"]):
        raise ValueError("complete allocation evidence closure required")
    for name, data in files.items():
        check(deadline)
        if type(data) is not bytes or review["evidence_files"][name] != {
            "bytes": len(data),
            "sha256": sha(data),
        }:
            raise ValueError("actual allocation evidence binding differs: " + name)
        check(deadline)


def execute(
    manifest_sha: str,
    run_id: str,
    review_raw: bytes,
    review_sha: str,
    review_files: dict[str, bytes],
) -> dict[str, Any]:
    return run_worker(
        REMOTE_STAGE,
        manifest_sha,
        run_id,
        review_raw,
        review_sha,
        Path("/data"),
        None,
        review_files,
    )


def declare(sdk: Any, stage: Path) -> tuple[Any, Any]:
    image = sdk.Image.from_registry(IMAGE).entrypoint([]).env(ENVIRONMENT)
    image = image.add_local_dir(stage, str(REMOTE_STAGE))
    volume = sdk.Volume.from_name(VOLUME, create_if_missing=True)
    app = sdk.App("sd-dflash-precision-native-pranshu-v1")
    # Importable module-qualified callable also works from a shallow remote mount.
    module = importlib.import_module("modal_dflash_precision_native")
    worker = app.function(
        image=image,
        cpu=(2, 2),
        memory=(4096, 4096),
        gpu="H100!",
        timeout=900,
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
    review_files = {}
    for name in review["evidence_files"]:
        check(deadline)
        review_files[name] = Path(name).read_bytes()
    verify_evidence(review, review_files, deadline)
    if os.environ.get("MODAL_PROFILE") != PROFILE:
        raise ValueError("exact permitted Modal profile required")
    operations.mkdir(parents=True, exist_ok=True)
    run_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + manifest_sha[:12]
    reserved = {
        "status": "irreversible_reserved_no_retry",
        "claim_key": CLAIM_KEY,
        "workspace": PROFILE,
        "run_id": run_id,
        "manifest_sha256": manifest_sha,
        "review_sha256": review_sha,
        "profile": PROFILE,
        "maximum_cost_usd": 1.25,
    }
    exclusive(operations / (CLAIM_KEY + ".claim.json"), canonical(reserved), local_durable=True)
    try:
        sdk = sdk or importlib.import_module("modal")
        if sdk.__version__ != "1.5.1":
            raise ValueError("reviewed Modal SDK1.5.1 required")
        claims = sdk.Dict.from_name(CLAIMS, create_if_missing=True)
        if not claims.put(CLAIM_KEY, reserved, skip_if_exists=True):
            raise ValueError("permanent remote execution claim already exists")
        app, worker = declare(sdk, stage)
        with app.run(detach=True):
            call = worker.spawn(manifest_sha, run_id, review_raw, review_sha, review_files)
            record = dict(
                reserved,
                status="submitted",
                call_id=call.object_id,
                app_id=app.app_id,
                run_kind="dflash_precision_native",
                volume=VOLUME,
                remote_run_dir="/" + run_id,
                monitoring_required=True,
                gpu="H100!",
                full_attack=False,
            )
            exclusive(
                operations / (manifest_sha + ".submitted.json"),
                canonical(record),
                local_durable=True,
            )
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
                local_durable=True,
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
        default=Path("runs/attack-preparation/dflash-precision-native-operations"),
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
