"""Detached frozen Stage A/D selector-q and target-softmax component diagnosis.

Preflight (no Modal resources or GPU spend):
 .venv/bin/python scripts/modal_selector_probability_probe.py
 MODAL_PROFILE=ipritamdash modal run --detach \
 scripts/modal_selector_probability_probe.py::app.modal_main
Owner-approved launch:
 MODAL_PROFILE=ipritamdash modal run --detach \
 scripts/modal_selector_probability_probe.py::app.modal_main --approve-spend

K2/gamma2 lattice/tied controls, six conditional contexts, finite FP32-grid
bisection; all30 archived FP32 logits × three temperature layouts:90 target cases.
Actual installed selector/SoftmaxTemp.execute/AR bound forward, no model weights.
All exact differences reported, no tolerance pass or whole-law claim. Raw returns
precede schema/gates, protocol/build/time failures retain partial evidence.
One H100/4CPU/16GiB, MAX_JOBS1,600s work/900s platform, zero retries/max1container.
History sd-prototype-v1 is read-only; writes only sd-selector-probability-v1.
Unique durable receipt and complete finite manifest precede spawn; own monitoring
flag remains required until the owner verifies termination. Default SDK preflight
with NumPy absent delegates CPU-only validation to repository .venv. No launch,
resource hydration, install or model run is performed by default preflight.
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
OUTPUT_VOLUME = "sd-selector-probability-v1"
ROOT = Path("/opt/selector-probability")
OUTPUT_ROOT = Path("/data/selector-probability-results")
LOCAL_ROOT = Path(__file__).resolve().parents[1]
HISTORY_RELATIVE = Path("kernel-results/20261003-211646-2f9aaad8/evidence/rows")
HISTORY_SHA256 = "23cff45d1563fd30844599818e8d18b7e033d791d06d5505f61b8d81c88bf18e"
CASE_MANIFEST_SHA256 = "0f3890acc39a2447e6441cae781687c64879e99fd96dd389cd1f412e953a1b39"
FILES = (
    "scripts/selector_probability_probe.py",
    "scripts/modal_selector_probability_probe.py",
    "scripts/joint_support_probe.py",
    "src/specdec_robustness/__init__.py",
    "src/specdec_robustness/metrics/__init__.py",
    "src/specdec_robustness/metrics/acceptance.py",
    "src/specdec_robustness/metrics/losslessness.py",
    "src/specdec_robustness/joint_support_reference.py",
    "src/specdec_robustness/cuda/joint_support_reference.cu",
)
WORK_SECONDS = 600
PLATFORM_SECONDS = 900
app: Any = None
worker: Any = None
output_volume: Any = None


def probe_module() -> Any:
    path = Path(__file__).with_name("selector_probability_probe.py")
    spec = importlib.util.spec_from_file_location("selector_probability_probe_protocol", path)
    if spec is None or spec.loader is None:
        raise ValueError("cannot load staged selector probability protocol")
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
        "stageA_contexts": 6,
        "selector_K": 2,
        "selector_gamma": 2,
        "grid_denominator": 2**24,
        "max_bisection_rounds": 24,
        "historical_logits": 30,
        "historical_files": 60,
        "stageD_cases": 90,
        "logit_widths": [2048, 248320],
        "target_temperature_layouts": [[1.0], [0.7], [1.0, 0.7]],
        "target_rows_per_request": 3,
        "target_dtype": "float32",
        "authoritative_calls": [
            "selector_walk_triton",
            "SoftmaxTemp.execute",
            "bound Sampler.forward with unchanged bound _preprocess_logits",
        ],
        "AR_hooks": ["capture _sample_from_probs; no draws", "TP1 _sync_token_ids_across_tp no-op"],
        "AR_enable_deterministic": False,
        "AR_environment_flags": {
            "SGLANG_SANITIZE_NAN_LOGITS": False,
            "SGLANG_ENABLE_ASYNC_ASSERT": False,
            "SGLANG_TRACE_SAMPLER_E2E": False,
        },
        "FlashInfer_LOGLEVEL": 0,
        "FlashInfer_enable_pdl_argument": None,
        "FlashInfer_enable_pdl_rule": "actual device_support_pdl(cuda:0) with default None",
        "reviewed_reference_flags": [
            "-O3",
            "--use_fast_math",
            "-U__CUDA_NO_HALF_CONVERSIONS__",
            "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
        ],
        "historical_manifest_sha256": HISTORY_SHA256,
        "case_manifest_sha256": CASE_MANIFEST_SHA256,
        "protocol_criteria": [
            "exact source pins",
            "complete frozen input panel",
            "input/RNG immutable",
            "raw arrays before gates",
            "hooks restored",
        ],
        "numeric_scope": (
            "tested boundary monotonicity, conditional q, greedy, "
            "exact target probability differences"
        ),
        "differences": (
            "always report operational minus stored q and target bytes; no tolerance success"
        ),
        "monitoring_required": True,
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
                str(root / "scripts/modal_selector_probability_probe.py"),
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
    files, rows = probe.load_logits(root / probe.history_protocol.LOCAL_HISTORY)
    finite = probe.manifest(rows)
    if (
        len(finite["stageD"]) != 90
        or len(finite["stageA"]["contexts"]) != 6
        or probe.CASE_MANIFEST_SHA256 != CASE_MANIFEST_SHA256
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
        or source.get("monitoring_required") is not True
        or re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{12}", source.get("run_id", "")) is None
    ):
        raise ValueError("submitted source/preregistration differs from staged bytes")
    probe = probe_module()
    files, rows = probe.load_logits(Path("/history") / HISTORY_RELATIVE)
    finite = probe.manifest(rows)
    if (
        source.get("case_manifest") != finite
        or source.get("case_manifest_sha256") != probe.canonical_hash(finite)
        or probe.canonical_hash(files) != HISTORY_SHA256
    ):
        raise ValueError("submitted finite manifest differs from immutable rows")


def execute(source: dict[str, Any], approve_spend: bool) -> dict[str, str]:
    if not approve_spend or output_volume is None:
        raise ValueError("requires explicit approval and separate output volume")
    if re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{12}", source.get("run_id", "")) is None:
        raise ValueError("invalid unique selector probability run ID")
    destination = OUTPUT_ROOT / source["run_id"]
    destination.mkdir(parents=True, exist_ok=False)
    deadline = time.monotonic() + WORK_SECONDS
    status: dict[str, Any] = {
        "status": "starting",
        "exact_token_law": "not established",
        "monitoring_required": True,
    }
    try:
        write_json(destination / "source.json", source)
        write_json(destination / "plan.json", plan())
        write_json(destination / "case-manifest.json", source.get("case_manifest"))
        write_json(destination / "status.json", status)
        output_volume.commit()
        write_json(destination / "staged-source-manifest.json", source_manifest(ROOT))
        for name in FILES:
            archived = destination / "probe-source" / name
            archived.parent.mkdir(parents=True, exist_ok=True)
            archived.write_bytes((ROOT / name).read_bytes())
        validate_submission(source)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("selector probability work deadline exhausted before subprocess")
        command = [
            sys.executable,
            str(ROOT / "scripts/selector_probability_probe.py"),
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
                raise TimeoutError("selector probability work deadline exhausted before subprocess")
            subprocess.run(
                command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=remaining
            )
        summary = json.loads((destination / "evidence/summary.json").read_text())
        if (
            summary.get("status") != "diagnostic_collection_complete"
            or summary.get("stageA", {}).get("status") != "complete"
            or len(summary.get("stageD", [])) != 90
            or any(c.get("status") != "complete" for c in summary["stageD"])
            or summary.get("case_manifest_sha256") != source["case_manifest_sha256"]
            or summary.get("historical_manifest_sha256") != HISTORY_SHA256
        ):
            raise ValueError(
                "selector probability worker did not complete the frozen finite protocol"
            )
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
        raise ValueError("approved selector probability launch requires modal run --detach")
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
        "monitoring_required": True,
    }
    receipt: dict[str, Any] = {
        "status": "submitting",
        "monitoring_required": True,
        "app_id": app.app_id,
        "profile": os.environ.get("MODAL_PROFILE"),
        "source": source,
        "plan": checked["plan"],
        "volume": OUTPUT_VOLUME,
        "remote_run_dir": "/selector-probability-results/" + run_id,
    }
    path = LOCAL_ROOT / "runs" / ("modal-selector-probability-launch-" + run_id + ".json")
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

    defined = modal.App("sd-selector-probability")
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
                    "SGLANG_SANITIZE_NAN_LOGITS": "0",
                    "SGLANG_ENABLE_ASYNC_ASSERT": "0",
                    "SGLANG_TRACE_SAMPLER_E2E": "0",
                    "FLASHINFER_LOGLEVEL": "0",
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
elif __name__ == "modal_selector_probability_probe":
    app = define_modal_app()
