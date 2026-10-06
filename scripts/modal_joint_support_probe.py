"""Detached bounded launcher for the separate archived joint-support diagnosis.

Preflight (no Modal resources or spend):
 python scripts/modal_joint_support_probe.py
 MODAL_PROFILE=ipritamdash modal run --detach \\
 scripts/modal_joint_support_probe.py::app.modal_main
Owner-approved launch:
 MODAL_PROFILE=ipritamdash modal run --detach \\
 scripts/modal_joint_support_probe.py::app.modal_main --approve-spend

One H100, 4 CPUs, 16 GiB RAM, 600-second total work deadline, 900-second
platform timeout, zero retries, max one container. The immutable old volume
sd-prototype-v1 mounts read-only at /history. New evidence persists exclusively
on sd-joint-support-v1:/joint-support-results/RUN_ID. A unique local receipt is
written BEFORE spawn and updated after submission or failure. No model weights,
new native draws, production patches, changed historical verdicts, or speed/law
claims. See joint_support_probe.py for the new preregistration and evidence limits.
Read-only mount API: https://modal.com/docs/guide/volumes#read-only-mounts
Local validation 2026-10-04: installed SDK 1.5.1 CLI import resolved
::app.modal_main and constructed the lazy read-only mount API without App.run,
hydration, spawn or GPU launch. The repo .venv separately validated archive
preflight; the SDK tool interpreter lacks NumPy. Remote staging/compilation and
CUDA execution remain unverified until the approved bounded run.
"""

from __future__ import annotations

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
from typing import Any

IMAGE = "lmsysorg/sglang@sha256:2dbe4c7f53230b09aaa8fa41891c13c51d9d2e253f486a70822aaf08783fff75"
HISTORY_VOLUME = "sd-prototype-v1"
OUTPUT_VOLUME = "sd-joint-support-v1"
ROOT = Path("/opt/joint-support")
OUTPUT_ROOT = Path("/data/joint-support-results")
LOCAL_ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "scripts/joint_support_probe.py",
    "scripts/modal_joint_support_probe.py",
    "src/specdec_robustness/joint_support_reference.py",
    "src/specdec_robustness/cuda/joint_support_reference.cu",
    "src/specdec_robustness/__init__.py",
    "src/specdec_robustness/metrics/__init__.py",
    "src/specdec_robustness/metrics/acceptance.py",
    "src/specdec_robustness/metrics/losslessness.py",
)
WORK_SECONDS = 600
PLATFORM_SECONDS = 900
worker: Any = None
output_volume: Any = None
app: Any = None


def probe_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "joint_support_protocol", Path(__file__).with_name("joint_support_probe.py")
    )
    if spec is None or spec.loader is None:
        raise ValueError("cannot load joint-support protocol")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def plan() -> dict[str, Any]:
    probe = probe_module()
    return {
        "image": IMAGE,
        "gpu": "H100!",
        "cpu": 4,
        "memory_mib": 16384,
        "work_deadline_seconds": WORK_SECONDS,
        "platform_timeout_seconds": PLATFORM_SECONDS,
        "compiler_max_jobs": 1,
        "retries": 0,
        "max_containers": 1,
        "compute_started": False,
        "history_volume": HISTORY_VOLUME,
        "history_read_only": True,
        "history_path": str(probe.REMOTE_HISTORY),
        "output_volume": OUTPUT_VOLUME,
        "evaluations": probe.EVALUATIONS,
        "samples_per_evaluation": probe.SAMPLES,
        "historical_manifest_sha256": probe.MANIFEST_SHA256,
        "familywise_alpha": probe.ALPHA,
        "binomial_comparisons": probe.EVALUATIONS,
        "historical_deterministic": True,
        "new_native_draws": 0,
        "historical_verdicts_changed": False,
        "production_default_validated": False,
        "exact_token_law": "not established",
        "full_model_validated": False,
    }


def manifest(root: Path) -> dict[str, str]:
    result = {}
    for name in FILES:
        path = root / name
        if path.is_symlink() or not path.is_file():
            raise ValueError("staged sources must be regular files: " + name)
        result[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def preflight(root: Path = LOCAL_ROOT) -> dict[str, Any]:
    probe = probe_module()
    files, rows = probe.validate_history(root / probe.LOCAL_HISTORY)
    return {
        "status": "preflight_complete",
        "plan": plan(),
        "files": manifest(root),
        "historical_files_verified": len(files),
        "historical_rows_verified": len(rows),
        "compute_started": False,
        "cuda_execution_verified": False,
    }


def write_json(path: Path, data: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w") as stream:
        stream.write(json.dumps(data, indent=2, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def validate_submission(source: dict[str, Any]) -> None:
    if re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{12}", source.get("run_id", "")) is None:
        raise ValueError("invalid unique diagnostic run ID")
    if source.get("plan") != plan() or source.get("files") != manifest(ROOT):
        raise ValueError("submitted source or preregistration differs from staged bytes")


def execute(source: dict[str, Any], approve_spend: bool) -> dict[str, str]:
    if not approve_spend or output_volume is None:
        raise ValueError("requires explicit spend approval and separate output volume")
    # Validate the path before any remote write; never mount a writable history volume.
    if re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{12}", source.get("run_id", "")) is None:
        raise ValueError("invalid unique diagnostic run ID")
    destination = OUTPUT_ROOT / source["run_id"]
    destination.mkdir(parents=True, exist_ok=False)
    deadline = time.monotonic() + WORK_SECONDS
    status: dict[str, Any] = {"status": "starting", "full_model_validated": False}
    try:
        write_json(destination / "source.json", source)
        write_json(destination / "plan.json", plan())
        write_json(destination / "status.json", status)
        output_volume.commit()
        validate_submission(source)
        for name in FILES:
            archived = destination / "probe-source" / name
            archived.parent.mkdir(parents=True, exist_ok=True)
            archived.write_bytes((ROOT / name).read_bytes())
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("joint-support work deadline exhausted before worker")
        probe = probe_module()
        command = [
            sys.executable,
            str(ROOT / "scripts/joint_support_probe.py"),
            "--history",
            str(probe.REMOTE_HISTORY),
            "--output",
            str(destination / "evidence"),
            "--work-seconds",
            str(remaining),
        ]
        status.update(status="collecting", command=command)
        write_json(destination / "status.json", status)
        output_volume.commit()
        with (destination / "worker.log").open("w") as log:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("joint-support work deadline exhausted before subprocess")
            subprocess.run(
                command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=remaining
            )
        summary = json.loads((destination / "evidence/summary.json").read_text())
        if (
            summary.get("status") != "diagnostic_collection_complete"
            or summary.get("evaluations_expected") != 94
            or len(summary.get("rows", [])) != 94
            or any(row.get("status") != "complete" for row in summary["rows"])
            or summary.get("historical_manifest_sha256") != probe.MANIFEST_SHA256
            or summary.get("binomial_comparisons") != 94
            or summary.get("familywise_alpha") != 0.001
        ):
            raise ValueError("joint-support worker did not complete the frozen protocol")
        status.update(status="diagnostic_collection_complete", summary=summary)
        return {"run_id": source["run_id"], "status": status["status"]}
    finally:
        if status["status"] != "diagnostic_collection_complete":
            status["status"] = "failed"
            error = sys.exc_info()[1]
            status["error"] = {"type": type(error).__name__, "message": str(error)}
        write_json(destination / "status.json", status)
        output_volume.commit()


def modal_main(approve_spend: bool = False) -> None:
    checked = preflight()
    if not approve_spend:
        print(json.dumps(checked, indent=2), flush=True)
        return
    if worker is None or app is None or "--detach" not in sys.argv:
        raise ValueError("approved launch requires modal run --detach")
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=LOCAL_ROOT,
        check=True,
        capture_output=True,
        text=True,
        timeout=5,
    ).stdout.strip()
    run_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + uuid.uuid4().hex[:12]
    source = {"run_id": run_id, "git_commit": commit, "files": checked["files"], "plan": plan()}
    receipt: dict[str, Any] = {
        "status": "submitting",
        "app_id": app.app_id,
        "profile": os.environ.get("MODAL_PROFILE"),
        "source": source,
        "plan": plan(),
        "volume": OUTPUT_VOLUME,
        "remote_run_dir": "/joint-support-results/" + run_id,
    }
    path = LOCAL_ROOT / "runs" / ("modal-joint-support-launch-" + run_id + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        stream.write(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    try:
        call = worker.spawn(source, True)
        receipt.update(status="submitted", call_id=call.object_id)
        print(json.dumps(receipt), flush=True)
    finally:
        if receipt["status"] != "submitted":
            receipt["status"] = "submission_failed"
            error = sys.exc_info()[1]
            receipt["error"] = {"type": type(error).__name__, "message": str(error)}
        write_json(path, receipt)


def define_modal_app() -> Any:
    global worker, output_volume
    import modal  # type: ignore[import-not-found]

    defined = modal.App("sd-joint-support-diagnostic")
    if ("--approve-spend" in sys.argv and "--detach" in sys.argv) or not modal.is_local():
        history = modal.Volume.from_name(HISTORY_VOLUME, create_if_missing=False)
        output_volume = modal.Volume.from_name(OUTPUT_VOLUME, create_if_missing=True)
        image = (
            modal.Image.from_registry(IMAGE)
            .entrypoint([])
            .env(
                {
                    "PYTHONPATH": str(ROOT / "src") + ":" + str(ROOT / "scripts"),
                    "PYTHONUNBUFFERED": "1",
                    "SGLANG_ENABLE_GRAPH_POOL_BORROW": "0",
                    "MAX_JOBS": "1",
                }
            )
        )
        for name in FILES:
            image = image.add_local_file(LOCAL_ROOT / name, str(ROOT / name))
        worker = defined.function(
            image=image,
            gpu="H100!",
            cpu=4,
            memory=16384,
            timeout=PLATFORM_SECONDS,
            max_containers=1,
            retries=0,
            scaledown_window=2,
            volumes={
                "/history": history.with_mount_options(read_only=True),
                "/data": output_volume,
            },
            include_source=False,
            serialized=False,
        )(execute)
    defined.local_entrypoint()(modal_main)
    return defined


if __name__ == "__main__":
    print(json.dumps(preflight(), indent=2))
elif __name__ == "modal_joint_support_probe":
    app = define_modal_app()
