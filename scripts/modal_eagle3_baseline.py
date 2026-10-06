"""Separate CPU checkpoint provisioning and detached bounded EAGLE3 baseline.

Default Python invocation is cost-free metadata/source preflight. Provisioning
allocates CPU only. Baseline execution requires an independently retrieved exact
successful provisioning receipt; never chains provisioning into a GPU submission.
Each submission writes an exclusive durable receipt first and calls spawn once.
An ambiguous spawn remains monitoring-required and is never automatically retried.
Root reviews allowance/source/readiness before either actual invocation.

 MODAL_PROFILE=ipritamdash uvx --offline --from modal==1.5.1 modal run --detach \
 scripts/modal_eagle3_baseline.py::app.modal_main --mode provision --approve-spend
Then retrieve provisioning receipt; use --mode baseline --provision-receipt-file PATH.
No existing frozen launcher or shared HTTP client is modified.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any, cast

IMAGE = "lmsysorg/sglang@sha256:2dbe4c7f53230b09aaa8fa41891c13c51d9d2e253f486a70822aaf08783fff75"
SDK_VERSION = "1.5.1"
LOCAL_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path("/opt/eagle3-baseline")
CACHE_ROOT = Path("/models/eagle3-snapshots")
PROVISION_ROOT = Path("/models/eagle3-provisioning")
OUTPUT_ROOT = Path("/data/eagle3-baseline-results")
CACHE_VOLUME = "sd-eagle3-model-cache-v1"
OUTPUT_VOLUME = "sd-eagle3-baseline-v1"
MODE_ENV = "SPECDEC_EAGLE3_JOB_MODE"
app: Any = None
cpu_worker: Any = None
gpu_worker: Any = None
cache_volume: Any = None
output_volume: Any = None
REGISTERED_MODE: str | None = None


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def runtime_module(root: Path = LOCAL_ROOT) -> Any:
    path = root / "scripts/eagle3_baseline_runner.py"
    sys.path.insert(0, str(root / "scripts"))
    spec = importlib.util.spec_from_file_location("eagle3_operator_runtime", path)
    if spec is None or spec.loader is None:
        raise ImportError("EAGLE3 runtime missing")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def source_manifest(root: Path, deadline: float | None = None) -> dict[str, str]:
    names = {
        "scripts/modal_eagle3_baseline.py",
        "scripts/eagle3_preflight.py",
        "scripts/eagle3_baseline_runner.py",
        "scripts/eagle3_baseline_observer.py",
        "scripts/eagle3_native_tensor_capture.py",
        "configs/eagle3/baseline_preparation.json",
        "configs/eagle3/engine_sources.json",
    }
    for folder, pattern in (
        ("src/specdec_robustness", "*.py"),
        ("runs/eagle3-preparation/sources", "*"),
        ("runs/eagle3-preparation/engine-source", "*.py"),
    ):
        names.update(
            str(p.relative_to(root)) for p in (root / folder).rglob(pattern) if p.is_file()
        )
    if not any(n.startswith("runs/eagle3-preparation/engine-source/") for n in names):
        raise ValueError("native engine source closure absent")
    result = {}
    for name in sorted(names):
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("source freeze exhausted shared deadline")
        path = root / name
        if (
            path.is_symlink()
            or not path.resolve().is_relative_to(root.resolve())
            or not path.is_file()
        ):
            raise ValueError("unsafe/incomplete staged source: " + name)
        result[name] = digest(path.read_bytes())
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("source hash exhausted shared deadline")
    return result


def resources(mode: str) -> dict[str, Any]:
    if mode not in ("provision", "baseline"):
        raise ValueError("mode must be provision or baseline")
    return {
        "mode": mode,
        "image": IMAGE,
        "gpu": None if mode == "provision" else "H100!",
        "cpu": 4,
        "memory_mib": 65536,
        "work_seconds": 750,
        "platform_seconds": 900,
        "retries": 0,
        "max_containers": 1,
        "cache_volume": CACHE_VOLUME,
        "output_volume": None if mode == "provision" else OUTPUT_VOLUME,
        "cache_read_only": mode == "baseline",
    }


def checkpoint_paths(preparation: dict[str, Any]) -> dict[str, str]:
    return {
        role: str(CACHE_ROOT / (role + "-" + preparation[role]["revision"]))
        for role in ("target", "draft")
    }


def validate_receipt(
    receipt: dict[str, Any],
    preparation: dict[str, Any],
    files: dict[str, str],
    root: Path = LOCAL_ROOT,
) -> None:
    expected = {
        "status": "provisioning_complete",
        "resources": resources("provision"),
        "checkpoint_paths": checkpoint_paths(preparation),
        "source_files": files,
        "target": preparation["target"],
        "draft": preparation["draft"],
    }
    if any(receipt.get(k) != v for k, v in expected.items()):
        raise ValueError("provisioning receipt identity/readiness differs")
    for role in ("target", "draft"):
        checked = receipt.get("checkpoints", {}).get(role, {})
        if (
            checked.get("id") != preparation[role]["id"]
            or checked.get("revision") != preparation[role]["revision"]
        ):
            raise ValueError("provisioned checkpoint revision differs")
        inventory = json.loads(
            (
                root
                / (
                    "runs/eagle3-preparation/sources/"
                    + ("target" if role == "target" else "angelslim")
                    + "-blobs.json"
                )
            ).read_bytes()
        )
        if set(checked.get("files", {})) != {item["rfilename"] for item in inventory["siblings"]}:
            raise ValueError("provisioned checkpoint inventory incomplete")
        for item in inventory["siblings"]:
            evidence = checked["files"][item["rfilename"]]
            if "lfs" in item and (
                evidence.get("sha256") != item["lfs"]["sha256"]
                or evidence.get("size") != item["lfs"]["size"]
            ):
                raise ValueError("provisioned weight hash/size differs")
        if not checked.get("files") or any(
            item.get("valid") is not True for item in checked["files"].values()
        ):
            raise ValueError("provisioned checkpoint content unverified")
    if receipt.get("draft_weight_schema", {}).get("hot_token_mapping_count") != 32000:
        raise ValueError("provisioned draft token map unverified")
    if re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{12}", receipt.get("run_id", "")) is None:
        raise ValueError("invalid provisioning run identity")


def preflight(
    mode: str = "provision", provision_receipt_file: str = "", root: Path = LOCAL_ROOT
) -> dict[str, Any]:
    runtime = runtime_module(root)
    preparation = runtime.preparation.preflight(root)
    files = source_manifest(root)
    result = {
        "status": "cpu_preflight_no_spend",
        "mode": mode,
        "resources": resources(mode),
        "preparation": preparation,
        "source_files": files,
        "checkpoint_paths": checkpoint_paths(preparation),
        "provision_receipt": None,
        "provision_receipt_sha256": None,
        "total_requests": 12,
    }
    if mode == "baseline":
        if not provision_receipt_file:
            raise ValueError("baseline requires explicit successful CPU provisioning receipt")
        data = Path(provision_receipt_file).read_bytes()
        receipt = json.loads(data)
        validate_receipt(receipt, preparation, files, root)
        result.update(provision_receipt=receipt, provision_receipt_sha256=digest(data))
    elif provision_receipt_file:
        raise ValueError("provisioning forbids baseline receipt injection")
    return result


def write(path: Path, value: Any, exclusive: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x" if exclusive else "w") as stream:
        stream.write(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def preserve(primary: BaseException | None, actions: list[Any]) -> None:
    first = primary
    for action in actions:
        try:
            action()
        except BaseException as error:
            if first is None:
                first = error
            else:
                print("secondary wrapper evidence failure: " + str(error), file=sys.stderr)
    if primary is None and first is not None:
        raise first


def validate_submission(source: dict[str, Any], mode: str, deadline: float) -> Any:
    if time.monotonic() >= deadline:
        raise TimeoutError("shared EAGLE3 deadline expired before submission validation")
    if (
        mode != REGISTERED_MODE
        or source.get("mode") != mode
        or source.get("resources") != resources(mode)
        or source.get("source_files") != source_manifest(ROOT, deadline)
        or re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{12}", source.get("run_id", "")) is None
        or source.get("monitoring_required") is not True
        or source.get("total_requests") != 12
        or source.get("profile") != "ipritamdash"
    ):
        raise ValueError("submitted source/resource identity differs")
    runtime = runtime_module(ROOT)
    preparation = runtime.preparation.preflight(ROOT)
    if source.get("preparation") != preparation or source.get(
        "checkpoint_paths"
    ) != checkpoint_paths(preparation):
        raise ValueError("submitted frozen baseline protocol differs")
    if mode == "baseline":
        receipt = source.get("provision_receipt")
        if not isinstance(receipt, dict):
            raise ValueError("baseline has no provisioning receipt")
        validate_receipt(receipt, preparation, source["source_files"], ROOT)
        data = (PROVISION_ROOT / receipt["run_id"] / "receipt.json").read_bytes()
        if digest(data) != source.get("provision_receipt_sha256") or json.loads(data) != receipt:
            raise ValueError("readonly mounted provisioning receipt differs")
    runtime.remaining(deadline)
    return runtime


def archive_submission(source: dict[str, Any], destination: Path, deadline: float) -> None:
    """Retain exact submitted branch/provisioning receipt and the complete source closure."""
    write(destination / "source.json", source, True)
    for name, expected in source["source_files"].items():
        if time.monotonic() >= deadline:
            raise TimeoutError("source archival exhausted shared deadline")
        data = (ROOT / name).read_bytes()
        archived = destination / "staged-source" / name
        archived.parent.mkdir(parents=True, exist_ok=True)
        with archived.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if digest(data) != expected:
            raise ValueError("staged source changed during archival: " + name)
    if time.monotonic() >= deadline:
        raise TimeoutError("source archival exhausted shared deadline")


def provision(source: dict[str, Any]) -> dict[str, Any]:
    """CPU-only function; validates cached complete snapshots or downloads once."""
    deadline = time.monotonic() + 750
    runtime = validate_submission(source, "provision", deadline)
    destination = PROVISION_ROOT / source["run_id"]
    destination.mkdir(parents=True, exist_ok=False)
    status = {"status": "starting", "run_id": source["run_id"]}
    primary = None
    try:
        archive_submission(source, destination, deadline)
        cache_volume.commit()
        package_spec = importlib.util.find_spec("sglang")
        if package_spec is None or package_spec.origin is None:
            raise ValueError("engine package missing")
        runtime.guard_sources(Path(package_spec.origin).parent, destination, deadline)
        snapshots = {}
        paths = source["checkpoint_paths"]

        for role in ("target", "draft"):
            runtime.remaining(deadline)
            path = Path(paths[role])
            if not path.exists():
                # Separate bounded CPU subprocess: platform termination is not our work timer.
                with (destination / (role + "-download.log")).open("wb") as log:
                    subprocess.run(
                        [
                            sys.executable,
                            "-c",
                            "from huggingface_hub import snapshot_download; import sys; "
                            "snapshot_download(repo_id=sys.argv[1],revision=sys.argv[2],"
                            "local_dir=sys.argv[3],token=False,max_workers=4)",
                            source["preparation"][role]["id"],
                            source["preparation"][role]["revision"],
                            str(path),
                        ],
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=True,
                        timeout=runtime.remaining(deadline),
                    )
            # Existing partial cache is rejected, not automatically retried/resumed.
            snapshots[role] = runtime.validate_checkpoint(path, role, destination, deadline)
        torch = __import__("torch")
        state = torch.load(
            Path(paths["draft"]) / "pytorch_model.bin",
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
        schema = runtime.validate_weight_schema(state, torch)
        del state
        runtime.remaining(deadline)
        status = {
            "status": "provisioning_complete",
            "run_id": source["run_id"],
            "resources": resources("provision"),
            "source_files": source["source_files"],
            "checkpoint_paths": paths,
            "target": source["preparation"]["target"],
            "draft": source["preparation"]["draft"],
            "checkpoints": snapshots,
            "draft_weight_schema": schema,
            "gpu_allocated": False,
        }
        validate_receipt(status, source["preparation"], source["source_files"], ROOT)
        write(destination / "receipt.json", status, True)
        return status
    except BaseException as error:
        primary = error
        status.update(status="failed", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        preserve(primary, [lambda: write(destination / "status.json", status), cache_volume.commit])


def execute(source: dict[str, Any]) -> dict[str, Any]:
    deadline = time.monotonic() + 750
    primary = None
    status = {"status": "starting", "run_kind": "eagle3_baseline"}
    created = False
    destination = OUTPUT_ROOT / source.get("run_id", "invalid")
    try:
        if re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{12}", source.get("run_id", "")) is None:
            raise ValueError("invalid baseline run identity")
        destination.mkdir(parents=True, exist_ok=False)
        created = True
        runtime = validate_submission(source, "baseline", deadline)
        archive_submission(source, destination, deadline)
        output_volume.commit()
        report = runtime.run(
            Path(source["checkpoint_paths"]["target"]),
            Path(source["checkpoint_paths"]["draft"]),
            destination / "runtime",
            output_volume,
            deadline=deadline,
        )
        if report.get("status") != "baseline_collection_complete" or any(
            type(report.get(k)) is not bool
            for k in ("greedy_identity_met", "task_success_met", "native_route_met", "gate_pass")
        ):
            raise ValueError("baseline collection schema differs")
        if report["gate_pass"] != all(
            report[k] for k in ("greedy_identity_met", "task_success_met", "native_route_met")
        ):
            raise ValueError("baseline gate conjunction differs")
        status.update(status="baseline_collection_complete", gate_pass=report["gate_pass"])
        return cast(dict[str, Any], report)
    except BaseException as error:
        primary = error
        status.update(status="failed", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        if created:
            try:
                preserve(
                    primary,
                    [
                        lambda: validate_submission(source, "baseline", deadline),
                        lambda: write(destination / "launcher-status.json", status, True),
                        lambda: commit_readback(destination, deadline),
                    ],
                )
            except BaseException as cleanup_error:
                failure = dict(
                    status="failed",
                    error_type=type(cleanup_error).__name__,
                    error=str(cleanup_error),
                )
                preserve(
                    cleanup_error,
                    [
                        lambda: write(destination / "failure-override.json", failure, True),
                        output_volume.commit,
                    ],
                )
                raise


def commit_readback(destination: Path, deadline: float) -> None:
    """Verify all committed baseline evidence before a successful return."""

    def inventory() -> dict[str, str]:
        result = {}
        for path in sorted(destination.rglob("*")):
            if time.monotonic() >= deadline:
                raise TimeoutError("baseline final readback exhausted shared deadline")
            if path.is_symlink():
                raise ValueError("baseline evidence symlink forbidden")
            if path.is_file():
                result[str(path.relative_to(destination))] = digest(path.read_bytes())
                if time.monotonic() >= deadline:
                    raise TimeoutError("baseline final readback exhausted shared deadline")
        return result

    expected = inventory()
    output_volume.commit()
    if time.monotonic() >= deadline:
        raise TimeoutError("baseline final commit exhausted shared deadline")
    output_volume.reload()
    if inventory() != expected:
        raise ValueError("committed baseline evidence differs")
    if time.monotonic() >= deadline:
        raise TimeoutError("baseline final readback exhausted shared deadline")


def submit(
    checked: dict[str, Any], approve_spend: bool, receipt_root: Path = LOCAL_ROOT / "runs"
) -> dict[str, Any]:
    if os.environ.get("MODAL_PROFILE") != "ipritamdash":
        raise ValueError(
            "only owner-reviewed ipritamdash profile permitted; excluded aliases rejected"
        )
    if not approve_spend or "--detach" not in sys.argv or app is None:
        raise ValueError("explicit approved detached submission required")
    if checked["source_files"] != source_manifest(LOCAL_ROOT):
        raise ValueError("source changed after preflight")
    run_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + uuid.uuid4().hex[:12]
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=LOCAL_ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=5,
    ).stdout.strip()
    source = {k: v for k, v in checked.items() if k != "status"}
    source.update(
        run_id=run_id,
        git_commit=commit,
        monitoring_required=True,
        profile=os.environ.get("MODAL_PROFILE"),
    )
    receipt = {
        "run_id": run_id,
        "run_kind": "eagle3_" + checked["mode"],
        "status": "submitting",
        "monitoring_required": True,
        "source": source,
        "app_id": app.app_id,
        "profile": os.environ.get("MODAL_PROFILE"),
        "volume": CACHE_VOLUME if checked["mode"] == "provision" else OUTPUT_VOLUME,
        "remote_run_dir": (
            "/eagle3-provisioning/"
            if checked["mode"] == "provision"
            else "/eagle3-baseline-results/"
        )
        + run_id,
    }
    path = receipt_root / ("modal-eagle3-" + run_id + ".json")
    worker = cpu_worker if checked["mode"] == "provision" else gpu_worker
    if worker is None:
        raise ValueError("matching mode function not registered")
    write(path, receipt, True)
    try:
        call = worker.spawn(source)
        receipt.update(status="submitted", call_id=call.object_id)
        print(
            json.dumps(
                {
                    "run_id": run_id,
                    "call_id": call.object_id,
                    "app_id": app.app_id,
                    "launch_receipt": str(path.resolve()),
                }
            ),
            flush=True,
        )
        write(path, receipt)
        write(
            receipt_root / "eagle3-live-run.json", dict(receipt, launch_receipt=str(path.resolve()))
        )
        return receipt
    except BaseException as error:
        receipt.update(
            status="submission_ambiguous", error_type=type(error).__name__, error=str(error)
        )
        if hasattr(error, "add_note"):
            error.add_note("EAGLE3 submission identity: " + json.dumps(receipt))
        else:
            print("EAGLE3 submission identity: " + json.dumps(receipt), file=sys.stderr)
        preserve(error, [lambda: write(path, receipt)])
        raise


def modal_main(
    mode: str = "provision", approve_spend: bool = False, provision_receipt_file: str = ""
) -> None:
    checked = preflight(mode, provision_receipt_file)
    print(json.dumps(submit(checked, True) if approve_spend else checked, indent=2), flush=True)


def define_modal_app() -> Any:
    global cpu_worker, gpu_worker, cache_volume, output_volume, REGISTERED_MODE
    import modal  # type: ignore[import-not-found]

    if modal.__version__ != SDK_VERSION:
        raise ValueError("pinned Modal SDK1.5.1 required")
    defined = modal.App("sd-eagle3-baseline")
    if ("--approve-spend" in sys.argv and "--detach" in sys.argv) or not modal.is_local():
        mode = (
            (sys.argv[sys.argv.index("--mode") + 1] if "--mode" in sys.argv else "provision")
            if modal.is_local()
            else os.environ.get(MODE_ENV, "")
        )
        if modal.is_local() and os.environ.get("MODAL_PROFILE") != "ipritamdash":
            raise ValueError("only owner-reviewed ipritamdash profile permitted")
        resources(mode)
        REGISTERED_MODE = mode
        cache_volume = modal.Volume.from_name(CACHE_VOLUME, create_if_missing=mode == "provision")
        image = (
            modal.Image.from_registry(IMAGE)
            .entrypoint([])
            .env(
                {
                    "PYTHONPATH": str(ROOT / "src") + ":" + str(ROOT / "scripts"),
                    "PYTHONDONTWRITEBYTECODE": "1",
                    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
                    "HF_TOKEN": "",
                    "HUGGINGFACE_HUB_TOKEN": "",
                    "HF_TOKEN_PATH": "/tmp/eagle3-no-token",
                    "HF_HOME": "/tmp/eagle3-hf",
                    "HF_HUB_OFFLINE": "0" if mode == "provision" else "1",
                    "TRANSFORMERS_OFFLINE": "0" if mode == "provision" else "1",
                    MODE_ENV: mode,
                }
            )
        )
        for name in source_manifest(LOCAL_ROOT if modal.is_local() else ROOT):
            if modal.is_local():
                image = image.add_local_file(LOCAL_ROOT / name, str(ROOT / name))
        if mode == "provision":
            cpu_worker = defined.function(
                image=image,
                cpu=4,
                memory=65536,
                timeout=900,
                retries=0,
                max_containers=1,
                volumes={"/models": cache_volume},
            )(provision)
        else:
            output_volume = modal.Volume.from_name(OUTPUT_VOLUME, create_if_missing=True)
            gpu_worker = defined.function(
                image=image,
                gpu="H100!",
                cpu=4,
                memory=65536,
                timeout=900,
                retries=0,
                max_containers=1,
                volumes={"/models": cache_volume.read_only(), "/data": output_volume},
            )(execute)
    defined.local_entrypoint()(modal_main)
    return defined


if __name__ == "modal_eagle3_baseline":
    app = define_modal_app()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Cost-free source and checkpoint metadata preflight"
    )
    parser.add_argument("--mode", choices=("provision", "baseline"), default="provision")
    parser.add_argument("--provision-receipt-file", default="")
    args = parser.parse_args()
    print(json.dumps(preflight(args.mode, args.provision_receipt_file), indent=2))
