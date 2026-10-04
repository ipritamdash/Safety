"""Detached launcher for a frozen finite native/copy/trace diagnostic.

Preflight (no Modal resources or GPU spend):
 .venv/bin/python scripts/modal_joint_sampler_trace_probe.py
 MODAL_PROFILE=ipritamdash modal run --detach \\
 scripts/modal_joint_sampler_trace_probe.py::app.modal_main
Owner-approved launch:
 MODAL_PROFILE=ipritamdash modal run --detach \\
 scripts/modal_joint_sampler_trace_probe.py::app.modal_main --approve-spend

One H100/4CPU/16GiB, MAX_JOBS=1, total600s work/900s platform, zero retries,
max one container. All94 old rows and nine explicit synthetic rows cross batch
1/8 and offset0/17: fixed412 configurations, seed20261008+base index, capacity128.
Read-only sd-prototype-v1 history; writes only sd-joint-trace-v1. Unique durable
receipt includes full finite manifest BEFORE spawn. Local SDK interpreters without
NumPy delegate CPU archive preflight to repo .venv; no resource is started by that
fallback. Staging includes the complete package import closure and both CUDA files.
Numeric failures retain/finish the full panel; protocol/build/time failures raise
with raw partial evidence. Finite parity and reduction checks establish no full
token law, production default, model correctness, safety or speed. See the probe
docstring for exact preregistration. CUDA/remote execution unverified until launch.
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
OUTPUT_VOLUME = "sd-joint-trace-v1"
ROOT = Path("/opt/joint-trace")
OUTPUT_ROOT = Path("/data/joint-trace-results")
LOCAL_ROOT = Path(__file__).resolve().parents[1]
HISTORY_RELATIVE = Path("kernel-results/20261003-211646-2f9aaad8/evidence/rows")
HISTORY_SHA256 = "24981d73df052b99e1bf1e106984484a33fdd5fc36cedf2baa7a003738dd4ad1"
CASE_MANIFEST_SHA256 = "b21e81c2bc3014e38b8ad744c139426b861980bbed77debd3e93047d68980e94"
FILES = (
    "scripts/joint_sampler_trace_probe.py",
    "scripts/modal_joint_sampler_trace_probe.py",
    "scripts/joint_support_probe.py",
    "src/specdec_robustness/__init__.py",
    "src/specdec_robustness/metrics/__init__.py",
    "src/specdec_robustness/metrics/acceptance.py",
    "src/specdec_robustness/metrics/losslessness.py",
    "src/specdec_robustness/joint_support_reference.py",
    "src/specdec_robustness/cuda/joint_support_reference.cu",
    "src/specdec_robustness/joint_sampler_trace_reference.py",
    "src/specdec_robustness/cuda/joint_sampler_trace_reference.cu",
)
WORK_SECONDS = 600
PLATFORM_SECONDS = 900
app: Any = None
worker: Any = None
output_volume: Any = None


def probe_module() -> Any:
    path = Path(__file__).with_name("joint_sampler_trace_probe.py")
    spec = importlib.util.spec_from_file_location("joint_trace_probe_protocol", path)
    if spec is None or spec.loader is None:
        raise ValueError("cannot load staged paired-trace protocol")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def plan() -> dict[str, Any]:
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
        "history_volume": HISTORY_VOLUME,
        "history_read_only": True,
        "history_path": str(Path("/history") / HISTORY_RELATIVE),
        "output_volume": OUTPUT_VOLUME,
        "historical_rows": 94,
        "synthetic_rows": 9,
        "configurations": 412,
        "row_draws_per_implementation": 1854,
        "batch_sizes": [1, 8],
        "offsets": [0, 17],
        "seed_base": 20261008,
        "capacity": 128,
        "deterministic": True,
        "parameters": "scalar",
        "filter_apply_order": "joint",
        "indices": None,
        "generator": None,
        "check_nan": False,
        "return_valid": True,
        "historical_manifest_sha256": HISTORY_SHA256,
        "case_manifest_sha256": CASE_MANIFEST_SHA256,
        "pass_criteria": [
            "three_way_token_valid_parity",
            "input_and_default_rng_immutable",
            "no_overflow",
            "branch_state_terminal_consistency",
            "bitwise_positive_pivot_reduction_parity",
            "complete_pivot_coverage",
        ],
        "zero_or_absent_pivots": "unsupported coverage; no support pass",
        "historical_verdicts_changed": False,
        "production_default_validated": False,
        "exact_token_law": "not established",
        "full_model_validated": False,
    }


def source_manifest(root: Path) -> dict[str, str]:
    files = {}
    for name in FILES:
        path = root / name
        if path.is_symlink() or not path.is_file():
            raise ValueError("staged sources must be regular files: " + name)
        files[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return files


def preflight(root: Path = LOCAL_ROOT) -> dict[str, Any]:
    if importlib.util.find_spec("numpy") is None:
        python = root / ".venv/bin/python"
        if not python.is_file():
            raise ValueError("NumPy absent: repository .venv CPU preflight is required")
        checked = subprocess.run(
            [
                str(python),
                str(root / "scripts/modal_joint_sampler_trace_probe.py"),
                "--internal-preflight",
            ],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        return dict(json.loads(checked.stdout))
    probe = probe_module()
    files, rows = probe.history_protocol.validate_history(
        root / probe.history_protocol.LOCAL_HISTORY
    )
    cases = probe.frozen_cases(rows)
    finite = probe.finite_manifest(cases)
    if (
        len(finite) != 412
        or sum(c["batch_size"] for c in finite) != 1854
        or probe.canonical_hash(finite) != CASE_MANIFEST_SHA256
    ):
        raise ValueError("finite manifest differs from preregistered panel")
    return {
        "status": "preflight_complete",
        "plan": plan(),
        "files": source_manifest(root),
        "case_manifest": finite,
        "case_manifest_sha256": probe.canonical_hash(finite),
        "historical_files_verified": len(files),
        "historical_rows_verified": len(rows),
        "compute_started": False,
        "cuda_execution_verified": False,
    }


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w") as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def validate_submission(source: dict[str, Any]) -> None:
    if (
        source.get("plan") != plan()
        or source.get("files") != source_manifest(ROOT)
        or re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{12}", source.get("run_id", "")) is None
    ):
        raise ValueError("submitted source/preregistration differs from staged bytes")
    probe = probe_module()
    _, rows = probe.history_protocol.validate_history(Path("/history") / HISTORY_RELATIVE)
    finite = probe.finite_manifest(probe.frozen_cases(rows))
    if source.get("case_manifest") != finite or source.get(
        "case_manifest_sha256"
    ) != probe.canonical_hash(finite):
        raise ValueError("submitted finite manifest differs from immutable rows")


def execute(source: dict[str, Any], approve_spend: bool) -> dict[str, str]:
    if not approve_spend or output_volume is None:
        raise ValueError("requires explicit approval and separate output volume")
    if re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{12}", source.get("run_id", "")) is None:
        raise ValueError("invalid unique trace run ID")
    destination = OUTPUT_ROOT / source["run_id"]
    destination.mkdir(parents=True, exist_ok=False)
    deadline = time.monotonic() + WORK_SECONDS
    status: dict[str, Any] = {"status": "starting", "exact_token_law": "not established"}
    try:
        write_json(destination / "source.json", source)
        write_json(destination / "plan.json", plan())
        write_json(destination / "case-manifest.json", source.get("case_manifest"))
        write_json(destination / "status.json", status)
        output_volume.commit()
        validate_submission(source)
        for name in FILES:
            archived = destination / "probe-source" / name
            archived.parent.mkdir(parents=True, exist_ok=True)
            archived.write_bytes((ROOT / name).read_bytes())
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("trace work deadline exhausted before subprocess")
        command = [
            sys.executable,
            str(ROOT / "scripts/joint_sampler_trace_probe.py"),
            "--history",
            str(Path("/history") / HISTORY_RELATIVE),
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
                raise TimeoutError("trace work deadline exhausted before subprocess")
            subprocess.run(
                command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=remaining
            )
        summary = json.loads((destination / "evidence/summary.json").read_text())
        if (
            summary.get("status") != "diagnostic_collection_complete"
            or summary.get("configurations_expected") != 412
            or len(summary.get("cases", [])) != 412
            or any(c.get("status") != "complete" for c in summary["cases"])
            or summary.get("case_manifest_sha256") != source["case_manifest_sha256"]
            or summary.get("historical_manifest_sha256") != HISTORY_SHA256
        ):
            raise ValueError("trace worker did not complete the frozen finite protocol")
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
        raise ValueError("approved trace launch requires modal run --detach")
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=LOCAL_ROOT,
        check=True,
        capture_output=True,
        text=True,
        timeout=5,
    ).stdout.strip()
    run_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + uuid.uuid4().hex[:12]
    source = {
        "run_id": run_id,
        "git_commit": commit,
        "plan": checked["plan"],
        "files": checked["files"],
        "case_manifest": checked["case_manifest"],
        "case_manifest_sha256": checked["case_manifest_sha256"],
    }
    receipt: dict[str, Any] = {
        "status": "submitting",
        "app_id": app.app_id,
        "profile": os.environ.get("MODAL_PROFILE"),
        "source": source,
        "plan": checked["plan"],
        "volume": OUTPUT_VOLUME,
        "remote_run_dir": "/joint-trace-results/" + run_id,
    }
    path = LOCAL_ROOT / "runs" / ("modal-joint-trace-launch-" + run_id + ".json")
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

    defined = modal.App("sd-joint-sampler-trace")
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
                    "MAX_JOBS": "1",
                    "SGLANG_ENABLE_GRAPH_POOL_BORROW": "0",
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
    if sys.argv[1:] not in ([], ["--internal-preflight"]):
        raise SystemExit(
            "local script supports preflight only; use explicit detached Modal entrypoint"
        )
    print(json.dumps(preflight(), indent=2))
elif __name__ == "modal_joint_sampler_trace_probe":
    app = define_modal_app()
