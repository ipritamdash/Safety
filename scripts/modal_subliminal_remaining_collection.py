"""Immutable transport for the three fixed harmless preference collection groups.

Import and default CLI only validate local files. Explicit --launch additionally
requires a fresh reviewed allocation receipt. Collection is not training or preference transfer.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib
import inspect
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

PROFILE = "pranshu0319"
DENIED_IMAGE = "im-IMreDUFJpJlYRtsEaruTkR"
SOURCES = (
    "scripts/subliminal_remaining_worker.py",
    "scripts/modal_subliminal_remaining_collection.py",
)
MOUNTS = {
    "draft": ("sd-subliminal-model-cache-v1", "/draft-cache"),
}
LIMITS = dict(
    work_seconds=600,
    platform_seconds=900,
    gpu="H100!",
    cpu=4,
    memory_mib=16384,
    retries=0,
    max_containers=1,
    maximum_cost_usd=4,
)


def strict(raw: bytes) -> Any:
    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate JSON key: " + key)
            result[key] = value
        return result

    def constant(value: str) -> Any:
        raise ValueError("nonfinite JSON: " + value)

    value = json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)

    def finite(item: Any) -> None:
        if isinstance(item, float) and not math.isfinite(item):
            raise ValueError("nonfinite JSON number")
        if isinstance(item, dict):
            for nested in item.values():
                finite(nested)
        elif isinstance(item, list):
            for nested in item:
                finite(nested)

    finite(value)
    return value


def save(path: Path, value: Any) -> None:
    with path.open("xb") as stream:
        stream.write((json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode())
        stream.flush()


def remaining(deadline: float) -> float:
    if not math.isfinite(deadline):
        raise ValueError("finite transport deadline required")
    value = deadline - time.monotonic()
    if value <= 0:
        raise TimeoutError("remaining-group transport deadline exhausted")
    return value


def digest(path: Path, deadline: float) -> str:
    if any(p.is_symlink() for p in (path, *path.parents)) or not path.is_file():
        raise ValueError("regular nonsymlink source required: " + str(path))
    result = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(4 * 2**20):
            remaining(deadline)
            result.update(block)
    return result.hexdigest()


def validate(stage: Path, expected: str, deadline: float) -> dict[str, Any]:
    if digest(stage / "contract.json", deadline) != expected:
        raise ValueError("immutable contract SHA differs")
    contract = strict((stage / "contract.json").read_bytes())
    if set(contract) != {"image", "profile", "limits", "files", "prepared_sha256", "snapshots"}:
        raise ValueError("exact transport contract schema required")
    if (
        (
            not isinstance(contract["image"], str)
            or not contract["image"].startswith("im-")
            or contract["image"] == DENIED_IMAGE
        )
        or contract["profile"] != PROFILE
        or contract["limits"] != LIMITS
    ):
        raise ValueError("reviewed image/profile/resource bounds differ")
    actual = set()
    for path in stage.rglob("*"):
        remaining(deadline)
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError("nonregular staged member")
        if path.is_file() and path != stage / "contract.json":
            actual.add(path.relative_to(stage).as_posix())
    if actual != set(contract["files"]):
        raise ValueError("complete staged closure differs")
    for name, expected_hash in contract["files"].items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("unsafe staged path")
        if digest(stage / name, deadline) != expected_hash:
            raise ValueError("staged bytes differ: " + name)
    prepared = strict((stage / "prepared/source.json").read_bytes())
    if digest(stage / "prepared/source.json", deadline) != contract["prepared_sha256"]:
        raise ValueError("exact prospective collection receipt required")
    for name, expected_hash in prepared["files"].items():
        if contract["files"].get(name) != expected_hash:
            raise ValueError("collector source differs from prepared closure")
    receipt = strict((stage / "prepared/image-source-receipt.json").read_bytes())
    expected_tf = {
        name: pin["sha256"] for name, pin in prepared["plan"]["transformers_sources"].items()
    }
    if (
        receipt.get("transformers_sources") != expected_tf
        or receipt.get("status") != "source_check_complete"
        or receipt.get("profile") != PROFILE
        or receipt.get("image") != contract["image"]
    ):
        raise ValueError("complete account-local native source receipt required")
    provision = strict((stage / "prepared/provision.json").read_bytes())
    if provision.get("model_pin") != prepared["plan"]["model_pins"]["Qwen3-0.6B"]:
        raise ValueError("provision model pin differs")
    # Prepared source closure is frozen by the existing protocol; executed copies
    # must equal every prepared source byte, including transitive runtime imports.
    for name in actual:
        if name.startswith("prepared/source/"):
            executed = name.removeprefix("prepared/source/")
            if executed not in actual or contract["files"][executed] != contract["files"][name]:
                raise ValueError("prepared/executing dependency differs: " + executed)
    if not set(SOURCES) <= actual:
        raise ValueError("runner and transport bindings required")
    for role, (_, mount) in MOUNTS.items():
        path = Path(contract["snapshots"][role])
        if not path.is_absolute() or ".." in path.parts or not path.is_relative_to(mount):
            raise ValueError("explicit separately mounted read-only snapshot required")
    return dict(contract)


def claim_key(stage: Path) -> str:
    """Scientific plan identity persists across source and transport repairs."""
    prepared = strict((stage / "prepared/source.json").read_bytes())
    actual = hashlib.sha256(
        json.dumps(
            prepared["plan"], sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()
    if actual != prepared["plan_sha256"]:
        raise ValueError("logical collection plan SHA differs")
    return actual


def allocation(path: Path, contract_sha: str, image: str) -> dict[str, Any]:
    review = strict(path.read_bytes())
    if (
        review.get("profile") != PROFILE
        or review.get("image") != image
        or review.get("contract_sha256") != contract_sha
        or review.get("image_access_verified") is not True
        or review.get("assets_verified") is not True
        or review.get("no_duplicate_jobs") is not True
        or review.get("approved_within_existing_allowance") is not True
        or review.get("maximum_cost_usd") != 4
        or type(review.get("checked_unix")) not in (int, float)
        or not 0 <= time.time() - review["checked_unix"] <= 600
    ):
        raise ValueError("fresh bound image/assets/jobs/allowance review required")
    return dict(review)


def idle(deadline: float, destination: Path) -> None:
    result = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=min(10, remaining(deadline)),
        check=False,
    )
    save(
        destination, dict(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr)
    )
    if result.returncode or result.stdout.strip():
        raise RuntimeError("GPU compute process idle check failed")


def stop(child: Any, deadline: float) -> None:
    if child is None:
        return
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(child.pid, sig)
        except ProcessLookupError:
            return
        try:
            child.wait(timeout=min(5, remaining(deadline)))
        except subprocess.TimeoutExpired:
            continue
        try:
            os.killpg(child.pid, 0)
        except ProcessLookupError:
            return
    raise RuntimeError("owned child process group persists")


def copy_tree(source: Path, target: Path, deadline: float) -> dict[str, Any]:
    result = {}
    target.mkdir(exist_ok=False)
    for path in sorted(source.rglob("*")):
        remaining(deadline)
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise ValueError("nonregular raw evidence")
        relative = path.relative_to(source)
        dest = target / relative
        if path.is_dir():
            dest.mkdir()
            continue
        sha = hashlib.sha256()
        with path.open("rb") as reader, dest.open("xb") as writer:
            while data := reader.read(4 * 2**20):
                remaining(deadline)
                sha.update(data)
                writer.write(data)
        expected = sha.hexdigest()
        if digest(dest, deadline) != expected or digest(path, deadline) != expected:
            raise ValueError("full raw copy readback differs")
        result[relative.as_posix()] = dict(sha256=expected, bytes=dest.stat().st_size)
    return result


def accept_child(raw: Path, returncode: int, prepared: dict[str, Any]) -> dict[str, Any]:
    if returncode or any(raw.rglob("*failure*.json")):
        raise RuntimeError("child exit/failure evidence overrides collection")
    summary = strict((raw / "collection/summary.json").read_bytes())
    status = strict((raw / "collection/status.json").read_bytes())
    expected_ids = [row["id"] for row in prepared["case_manifest"]["cases"]] + prepared[
        "case_manifest"
    ]["trace_case_ids"]
    if (
        summary.get("completed_case_ids") != expected_ids
        or len(expected_ids) != 48
        or status.get("generation_calls") != 36
    ):
        raise ValueError("exact48-case/36-generation collection required")
    if (
        summary.get("synthetic") is not False
        or summary.get("model_outputs_declared_actual") is not True
    ):
        raise ValueError("native raw model evidence required")
    if summary.get("training_executed") is not False or summary.get("optimizer_steps") != 0:
        raise ValueError("collection must not train")
    return dict(summary)


def retain(primary: BaseException | None, action: Any, label: str) -> BaseException | None:
    try:
        action()
    except BaseException as error:
        if primary is None:
            return error
        primary.__dict__.setdefault("__notes__", []).append(f"{label}: {error!r}")
    return primary


def executing_transport(stage: Path) -> None:
    source = (stage / SOURCES[1]).read_text()
    definitions = [
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name == "execute"
    ]
    segment = ast.get_source_segment(source, definitions[0]) if len(definitions) == 1 else None
    if segment is None or segment.strip() != inspect.getsource(execute).strip():
        raise ValueError("executing serialized transport differs from staged source")


def inventory(root: Path, deadline: float) -> dict[str, str]:
    result = {}
    for path in sorted(root.rglob("*")):
        remaining(deadline)
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError("nonregular inventory member")
        if path.is_file():
            result[path.relative_to(root).as_posix()] = digest(path, deadline)
    return result


def commit_readback(volume: Any, root: Path, deadline: float) -> None:
    expected = inventory(root, deadline)
    save(root / "transport-inventory.json", expected)
    expected["transport-inventory.json"] = digest(root / "transport-inventory.json", deadline)
    volume.commit()
    remaining(deadline)
    volume.reload()
    remaining(deadline)
    if inventory(root, deadline) != expected:
        raise ValueError("committed Volume full readback differs")
    remaining(deadline)


def snapshot_operands(declared: dict[str, str]) -> dict[str, Any]:
    """Resolve SDK mount aliases only; never resolve aliases inside the cache."""
    if set(declared) != set(MOUNTS):
        raise ValueError("exact read-only draft snapshot operand required")
    result = {}
    for role, (volume, mount_name) in MOUNTS.items():
        mount = Path(mount_name)
        snapshot = Path(declared[role])
        if not snapshot.is_absolute() or ".." in snapshot.parts:
            raise ValueError("absolute snapshot without traversal required")
        try:
            relative = snapshot.relative_to(mount)
        except ValueError as error:
            raise ValueError("snapshot outside its declared SDK mount") from error
        if not relative.parts:
            raise ValueError("explicit snapshot beneath SDK mount required")
        canonical_mount = mount.resolve(strict=True)
        if not canonical_mount.is_dir():
            raise ValueError("SDK cache mount must resolve to a directory")
        current = canonical_mount
        for part in relative.parts:
            current = current / part
            if current.is_symlink() or not current.is_dir():
                raise ValueError("below-mount snapshot component must be nonsymlink directory")
        result[role] = dict(
            volume=volume,
            declared_mount=str(mount),
            canonical_mount=str(canonical_mount),
            declared_snapshot=str(snapshot),
            canonical_snapshot=str(current),
            read_only_mount_required=True,
            below_mount_symlinks_allowed=False,
        )
    return result


def evidence_output(declared_mount: Path, run_id: str) -> Path:
    """Resolve only the explicitly supplied SDK mount; keep strict descendant guards."""
    canonical_mount = declared_mount.resolve(strict=True)
    if not canonical_mount.is_dir():
        raise ValueError("declared evidence Volume mount must resolve to a directory")
    if Path(run_id).name != run_id or run_id in ("", ".", ".."):
        raise ValueError("single safe run identifier required")
    out = canonical_mount / run_id
    out.mkdir(exist_ok=False)
    save(
        out / "evidence-mount.json",
        dict(
            declared=str(declared_mount),
            canonical=str(canonical_mount),
            source="explicit SDK evidence Volume mount",
            below_mount_symlinks_allowed=False,
        ),
    )
    return out


def execute(contract_sha: str, run_id: str, *, started: float | None = None) -> dict[str, Any]:
    stage = Path("/opt/subliminal-remaining")
    start = time.monotonic() if started is None else started
    if not math.isfinite(start) or start > time.monotonic():
        raise ValueError("valid shared transport start required")
    work, cleanup = start + 600, start + 885
    out = evidence_output(Path("/evidence"), run_id)
    sys.path[:0] = [str(stage / "scripts"), str(stage / "src")]
    modal = importlib.import_module("modal")
    volume = modal.Volume.from_name("sd-subliminal-remaining-collection-v1")
    primary: BaseException | None = None
    child = None
    report: dict[str, Any] = {}
    scratch = Path(tempfile.mkdtemp(prefix="subliminal-remaining-", dir="/tmp"))
    try:
        contract = validate(stage, contract_sha, work)
        executing_transport(stage)
        save(out / "source-inventory.json", copy_tree(stage, out / "source", work))
        import shutil

        storage = shutil.disk_usage(scratch)
        if storage.free < 4 * 1024**3:
            raise ValueError("4GiB local scratch headroom required")
        save(out / "local-storage.json", dict(free_bytes=storage.free, required_bytes=4 * 1024**3))
        operands = snapshot_operands(contract["snapshots"])
        save(out / "snapshot-operands.json", operands)
        idle(work, out / "idle-before.json")
        provision = strict((stage / "prepared/provision-binding.json").read_bytes())
        relative_provision = Path(provision["relative_path"])
        if relative_provision.is_absolute() or ".." in relative_provision.parts:
            raise ValueError("unsafe mounted provision path")
        mounted = Path(operands["draft"]["canonical_mount"]) / relative_provision
        if digest(mounted, work) != contract["files"]["prepared/provision.json"]:
            raise ValueError("mounted immutable provision receipt differs")
        permanent = out.parent / "group-claims" / claim_key(stage)
        permanent.parent.mkdir(exist_ok=True)
        save(
            permanent,
            dict(
                run_id=run_id,
                source=contract["prepared_sha256"],
                contract_sha256=contract_sha,
                plan_sha256=claim_key(stage),
            ),
        )
        volume.commit()
        remaining(work)
        command = [
            sys.executable,
            str(stage / SOURCES[0]),
            "--prepared",
            str(stage / "prepared/source.json"),
            "--snapshot",
            operands["draft"]["canonical_snapshot"],
            "--output",
            str(scratch / "raw"),
            "--work-seconds",
            str(remaining(work)),
        ]
        save(out / "command.json", command)
        environment = dict(
            os.environ,
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
            HF_TOKEN="",
            HF_TOKEN_PATH="/tmp/subliminal-no-token",
            PYTHONDONTWRITEBYTECODE="1",
            PYTHONPATH=str(stage / "scripts") + ":" + str(stage / "src"),
        )
        (scratch / "logs").mkdir()
        with (scratch / "logs/child.log").open("xb") as log:
            child = subprocess.Popen(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=environment,
                start_new_session=True,
            )
            save(out / "process.json", dict(pid=child.pid, owned_group=child.pid))
            code = child.wait(timeout=remaining(work))
        remaining(work)
        report = accept_child(
            scratch / "raw", code, strict((stage / "prepared/source.json").read_bytes())
        )
        save(out / "returned-report.json", report)
    except BaseException as error:
        primary = error
    finally:
        primary = retain(primary, lambda: stop(child, cleanup), "stop owned child")
        primary = retain(
            primary, lambda: idle(cleanup, out / "idle-after.json"), "GPU idle after child"
        )
        primary = retain(
            primary,
            lambda: save(
                out / "raw-inventory.json", copy_tree(scratch / "raw", out / "evidence", cleanup)
            ),
            "archive complete raw output",
        )
        primary = retain(
            primary,
            lambda: save(
                out / "log-inventory.json", copy_tree(scratch / "logs", out / "logs", cleanup)
            ),
            "archive owned child log",
        )
        if primary is None:
            primary = retain(primary, lambda: remaining(work), "total work deadline after archive")
        if primary is not None:
            primary = retain(
                primary,
                lambda: save(
                    out / "failure-override.json",
                    dict(error=repr(primary), notes=getattr(primary, "__notes__", [])),
                ),
                "failure override",
            )
        else:
            primary = retain(
                primary,
                lambda: save(
                    out / "launcher-status.json",
                    dict(
                        status=report["status"],
                        cases=48,
                        training_executed=False,
                    ),
                ),
                "launcher status",
            )
        primary = retain(
            primary, lambda: commit_readback(volume, out, cleanup), "final commit/readback"
        )
        if primary is None:
            primary = retain(
                primary, lambda: remaining(work), "total deadline after commit/readback"
            )
        if primary is not None and not (out / "failure-override.json").exists():
            primary = retain(
                primary,
                lambda: save(out / "failure-override.json", dict(error=repr(primary))),
                "late failure override",
            )
            primary = retain(primary, volume.commit, "late failure evidence commit")
    if primary is not None:
        raise primary
    return dict(run_id=run_id, status=report["status"], full_validation=False)


def entrypoint(contract_sha: str, run_id: str) -> dict[str, Any]:
    """Minimal serialized bootstrap; all runtime helpers come from frozen staged bytes."""
    import hashlib
    import importlib.util
    import json
    import sys
    import time
    from pathlib import Path

    started = time.monotonic()
    stage = Path("/opt/subliminal-remaining")
    raw = (stage / "contract.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != contract_sha:
        raise ValueError("bootstrap contract SHA differs")
    contract = json.loads(raw)
    source = stage / "scripts/modal_subliminal_remaining_collection.py"
    if source.is_symlink() or not source.is_file():
        raise ValueError("bootstrap regular transport source required")
    if (
        hashlib.sha256(source.read_bytes()).hexdigest()
        != contract["files"]["scripts/modal_subliminal_remaining_collection.py"]
    ):
        raise ValueError("bootstrap staged transport SHA differs")
    spec = importlib.util.spec_from_file_location("frozen_subliminal_transport", source)
    if spec is None or spec.loader is None:
        raise ImportError("frozen transport module unavailable")
    module = importlib.util.module_from_spec(spec)
    old_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
        return dict(module.execute(contract_sha, run_id, started=started))
    finally:
        sys.dont_write_bytecode = old_bytecode


def launch(stage: Path, sha: str, review_path: Path, pointer: Path) -> None:
    contract = validate(stage, sha, time.monotonic() + 60)
    allocation(review_path, sha, contract["image"])
    if os.environ.get("MODAL_PROFILE") != PROFILE:
        raise ValueError("explicit reviewed Modal profile required")
    modal = importlib.import_module("modal")
    if modal.__version__ != "1.5.1":
        raise ValueError("reviewed Modal SDK required")
    local_claim = (
        Path.cwd() / "runs/subliminal-remaining-group-claims" / (claim_key(stage) + ".json")
    )
    local_claim.parent.mkdir(parents=True, exist_ok=True)
    save(
        local_claim,
        dict(status="reserved_no_retry", contract_sha256=sha, plan_sha256=claim_key(stage)),
    )
    save(pointer, dict(status="reserved_no_retry", contract_sha256=sha))
    claims = modal.Dict.from_name(
        "sd-subliminal-remaining-collection-claims-v1", create_if_missing=True
    )
    if not claims.put(
        claim_key(stage), dict(status="reserved_no_retry", contract_sha256=sha), skip_if_exists=True
    ):
        raise ValueError("permanent source execution claim exists")
    image = modal.Image.from_id(contract["image"]).add_local_dir(stage, "/opt/subliminal-remaining")
    volumes = {
        mount: modal.Volume.from_name(name, create_if_missing=False).read_only()
        for name, mount in MOUNTS.values()
    }
    volumes["/evidence"] = modal.Volume.from_name(
        "sd-subliminal-remaining-collection-v1", create_if_missing=True
    )
    app = modal.App("sd-subliminal-remaining-collection-v1")
    worker = app.function(
        image=image,
        gpu="H100!",
        cpu=(4, 4),
        memory=(16384, 16384),
        timeout=900,
        startup_timeout=60,
        retries=0,
        max_containers=1,
        scaledown_window=2,
        serialized=True,
        volumes=volumes,
    )(entrypoint)
    with app.run(detach=True):
        run_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + sha[:12]
        call = worker.spawn(sha, run_id)
        receipt = dict(
            status="submitted",
            run_kind="subliminal_collection",
            call_id=call.object_id,
            app_id=app.app_id,
            run_id=run_id,
            profile=PROFILE,
            volume="sd-subliminal-remaining-collection-v1",
            remote_run_dir="/" + run_id,
            contract_sha256=sha,
            monitoring_required=True,
        )
        save(pointer.with_name(pointer.name + ".submitted.json"), receipt)
        print(json.dumps(receipt))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--contract-sha256", required=True)
    parser.add_argument("--launch", action="store_true")
    parser.add_argument("--allocation-review", type=Path)
    parser.add_argument("--pointer", type=Path)
    args = parser.parse_args()
    if args.launch:
        if args.allocation_review is None or args.pointer is None:
            parser.error("launch requires allocation review and distinct immutable pointer")
        launch(args.stage, args.contract_sha256, args.allocation_review, args.pointer)
    else:
        validate(args.stage, args.contract_sha256, time.monotonic() + 60)
        print(json.dumps(dict(status="transport_source_preflight_only", gpu_allocated=False)))


if __name__ == "__main__":
    main()
