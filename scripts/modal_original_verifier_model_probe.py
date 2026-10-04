"""Bounded detached original-selector model diagnostic; default CPU preflight only.

Explicit launch: modal run --detach \
 scripts/modal_original_verifier_model_probe.py::app.modal_main --approve-spend
One H100!,4CPU,64GiB; shared750s work/900s platform; retries0,max1.
Read-only history/cache, offline loading, no authentication token. Original
worker/selector/q/DSpark acceptance with isolated Torch target constructor.
Finite conditional integration evidence establishes no native q/output law,
safety, speed, or production-default validity. No implicit or duplicate launch.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

IMAGE = "lmsysorg/sglang@sha256:2dbe4c7f53230b09aaa8fa41891c13c51d9d2e253f486a70822aaf08783fff75"
OUTPUT_VOLUME = "sd-original-verifier-model-v1"
HISTORY_VOLUME = "sd-prototype-v1"
LOCAL_HISTORY = Path("runs/retrieved")
ROOT = Path("/opt/original-verifier-model")
OUTPUT_ROOT = Path("/data/original-verifier-model-results")
LOCAL_ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "scripts/modal_original_verifier_model_probe.py",
    "scripts/original_verifier_model_probe.py",
    "scripts/modal_sampling_replay.py",
    "scripts/selector_probability_probe.py",
    "scripts/joint_support_probe.py",
    "scripts/original_acceptance_probe.py",
    "scripts/original_acceptance_cases.py",
    "scripts/cuda_uniform_probe.py",
    "scripts/target_construction_probe.py",
    "src/specdec_robustness/__init__.py",
    "src/specdec_robustness/metrics/__init__.py",
    "src/specdec_robustness/metrics/acceptance.py",
    "src/specdec_robustness/metrics/losslessness.py",
    "src/specdec_robustness/gdn_patch.py",
    "src/specdec_robustness/norm_patch.py",
    "src/specdec_robustness/stop_patch.py",
    "src/specdec_robustness/reasoning_patch.py",
    "src/specdec_robustness/joint_support_reference.py",
    "src/specdec_robustness/cuda/joint_support_reference.cu",
)

WORK_SECONDS = 750
PLATFORM_SECONDS = 900
app: Any = None
worker: Any = None
output_volume: Any = None


def probe_module() -> Any:
    path = Path(__file__).with_name("original_verifier_model_probe.py")
    spec = importlib.util.spec_from_file_location("original_verifier_model_probe_protocol", path)
    if spec is None or spec.loader is None:
        raise ValueError("cannot load staged original verifier model protocol")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_mode(mode: str) -> str:
    if mode not in ("cap32", "post_rejection"):
        raise ValueError("mode must be cap32 or post_rejection")
    return mode


def run_kind(mode: str) -> str:
    validate_mode(mode)
    return "original_verifier_model_diagnostic"


def plan(mode: str = "cap32") -> dict[str, Any]:
    validate_mode(mode)
    return {
        "mode": mode,
        "protocol_mode": mode,
        "fixed_output_cap": 128 if mode == "post_rejection" else 32,
        "image": IMAGE,
        "gpu": "H100!",
        "cpu": 4,
        "memory_mib": 65536,
        "work_deadline_seconds": WORK_SECONDS,
        "platform_timeout_seconds": PLATFORM_SECONDS,
        "compiler_max_jobs": 1,
        "retries": 0,
        "max_containers": 1,
        "output_volume": OUTPUT_VOLUME,
        "history_volume": HISTORY_VOLUME,
        "history_path": "/history",
        "input_volumes_read_only": True,
        "HF_HOME": "/history/cache/hf",
        "offline_model_loading": True,
        "authentication_token": False,
        "model_weights": True,
        "run_kind": run_kind(mode),
        "candidate": "original DSpark unfiltered target constructor Torch only",
        "ordinary_target_sampler_source_changed": False,
        "ordinary_replay": (
            "Force archived prefix tokens after the original sampler forward; "
            "retain natural draws separately"
        ),
        "authoritative_calls": [
            "original selector",
            "original worker sparse-q scatter",
            "original free DSpark core",
            "original native rejection",
        ],
        "replacement_verifier_imports_allowed": False,
        "simulation_flag": -1,
        "monitoring_required": True,
        "production_default_validated": False,
        "exact_token_law": "not established",
        "full_model_law_validated": False,
    }


def source_manifest(root: Path) -> dict[str, str]:
    files = {}
    for name in FILES:
        path = root / name
        if path.is_symlink() or not path.is_file():
            raise ValueError("staged sources must be regular files: " + name)
        files[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return files


def preflight(root: Path = LOCAL_ROOT, mode: str = "cap32") -> dict[str, Any]:
    validate_mode(mode)
    if importlib.util.find_spec("numpy") is None:
        python = root / ".venv/bin/python"
        if not python.is_file():
            raise ValueError("NumPy absent: repository .venv CPU preflight is required")
        checked = subprocess.run(
            [
                str(python),
                str(root / "scripts/modal_original_verifier_model_probe.py"),
                "--internal-preflight",
                "--mode",
                mode,
            ],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        return dict(json.loads(checked.stdout))
    probe = probe_module()
    loaded = probe.load_inputs(root / LOCAL_HISTORY, mode=mode)
    if loaded["manifest"].get("mode", "cap32") != mode:
        raise ValueError("loaded case manifest differs from selected mode")
    if not set(probe.DEPENDENCIES) <= set(FILES):
        raise ValueError("runner dependency missing from explicit staging closure")
    files = source_manifest(root)
    for name in probe.DEPENDENCIES:
        if loaded["freeze"].get(name) != files[name]:
            raise ValueError("runner source freeze differs from staged bytes: " + name)
    if loaded["freeze"].get("input:inputs.json") != loaded["manifest"].get("input_sha256"):
        raise ValueError("historical input freeze differs from frozen manifest")
    return {
        "status": "preflight_complete",
        "plan": plan(mode),
        "mode": mode,
        "protocol_mode": mode,
        "files": files,
        "case_manifest": loaded["manifest"],
        "case_manifest_sha256": probe.canonical(loaded["manifest"]),
        "source_input_freeze": loaded["freeze"],
        "historical_input_path": loaded["input_path"],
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


def retain_evidence(primary: BaseException | None, action: Callable[[], None]) -> None:
    try:
        action()
    except BaseException as error:
        if primary is None:
            raise
        message = "Secondary evidence failure: " + type(error).__name__ + ": " + str(error)
        add_note = getattr(primary, "add_note", None)
        if add_note is not None:
            add_note(message)
        else:
            # Python 3.10 has no add_note; keep every note in the PEP 678 layout.
            primary.__dict__.setdefault("__notes__", []).append(message)


def validate_submission(source: dict[str, Any]) -> None:
    mode = validate_mode(source.get("mode", "cap32"))
    if (
        source.get("plan") != plan(mode)
        or source.get("protocol_mode", mode) != mode
        or source.get("files") != source_manifest(ROOT)
        or source.get("monitoring_required") is not True
        or re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{12}", source.get("run_id", "")) is None
    ):
        raise ValueError("submitted source/preregistration differs from staged bytes")
    probe = probe_module()
    loaded = probe.load_inputs(Path("/history"), mode=mode)
    if (
        source.get("case_manifest") != loaded["manifest"]
        or loaded["manifest"].get("mode", "cap32") != mode
        or source.get("case_manifest_sha256") != probe.canonical(loaded["manifest"])
        or source.get("source_input_freeze") != loaded["freeze"]
        or not set(probe.DEPENDENCIES) <= set(FILES)
    ):
        raise ValueError("submitted input/source manifest differs from frozen protocol")


def execute(source: dict[str, Any], approve_spend: bool) -> dict[str, str]:
    if not approve_spend or output_volume is None:
        raise ValueError("requires explicit approval and separate output volume")
    if re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{12}", source.get("run_id", "")) is None:
        raise ValueError("invalid unique original verifier model run ID")
    mode = validate_mode(source.get("mode", "cap32"))
    if source.get("plan") != plan(mode) or source.get("protocol_mode", mode) != mode:
        raise ValueError("submitted mode/plan differs from declared protocol")
    destination = OUTPUT_ROOT / source["run_id"]
    destination.mkdir(parents=True, exist_ok=False)
    deadline = time.monotonic() + WORK_SECONDS
    status: dict[str, Any] = {
        "run_kind": run_kind(mode),
        "status": "starting",
        "protocol_mode": mode,
        "exact_token_law": "not established",
        "monitoring_required": True,
    }
    try:
        write_json(destination / "source.json", source)
        write_json(destination / "plan.json", plan(mode))
        write_json(destination / "case-manifest.json", source.get("case_manifest"))
        write_json(destination / "source-input-freeze.json", source.get("source_input_freeze"))
        write_json(destination / "status.json", status)
        output_volume.commit()
        write_json(destination / "staged-source-manifest.json", source_manifest(ROOT))
        for name in FILES:
            archived = destination / "probe-source" / name
            archived.parent.mkdir(parents=True, exist_ok=True)
            archived.write_bytes((ROOT / name).read_bytes())
        archived_files = {
            name: hashlib.sha256((destination / "probe-source" / name).read_bytes()).hexdigest()
            for name in FILES
        }
        if archived_files != source.get("files"):
            raise ValueError("archived staged source differs from submitted bytes")
        validate_submission(source)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("original verifier model work deadline exhausted before subprocess")
        status.update(status="collecting")
        write_json(destination / "status.json", status)
        output_volume.commit()
        with (
            (destination / "worker.log").open("w") as log,
            contextlib.redirect_stdout(log),
            contextlib.redirect_stderr(log),
        ):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("shared work deadline exhausted before runner")
            probe = probe_module()
            summary = probe.run(
                Path("/history"),
                destination / "evidence",
                work_seconds=remaining,
                commit=output_volume.commit,
                mode=mode,
            )
        if (
            summary.get("status")
            not in (
                ("diagnostic_collection_complete", "coverage_unmet")
                if mode == "post_rejection"
                else ("diagnostic_collection_complete",)
            )
            or summary.get("manifest_sha256") != source["case_manifest_sha256"]
            or summary.get("completed_phases") != ["speculative", "ar"]
        ):
            raise ValueError("worker did not collect the complete frozen model diagnostic")
        if mode == "post_rejection" and type(summary.get("coverage_met")) is not bool:
            raise ValueError("post_rejection summary lacks explicit coverage status")
        if mode == "post_rejection" and (
            (summary["status"] == "diagnostic_collection_complete") != summary["coverage_met"]
        ):
            raise ValueError("post_rejection status and coverage disagree")
        status.update(status=summary["status"], summary=summary)
        if mode == "post_rejection":
            status["coverage_met"] = summary["coverage_met"]
        return {"run_id": source["run_id"], "status": status["status"]}
    finally:
        if status["status"] not in ("diagnostic_collection_complete", "coverage_unmet"):
            status["status"] = "failed"
            error = sys.exc_info()[1]
            status["error"] = {"type": type(error).__name__, "message": str(error)}
        primary = sys.exc_info()[1]
        try:
            retain_evidence(primary, lambda: write_json(destination / "status.json", status))
        finally:
            retain_evidence(primary or sys.exc_info()[1], output_volume.commit)


def modal_main(approve_spend: bool = False, mode: str = "cap32") -> None:
    validate_mode(mode)
    checked = preflight(mode=mode)
    if not approve_spend:
        print(json.dumps(checked, indent=2), flush=True)
        return
    if worker is None or app is None or "--detach" not in sys.argv:
        raise ValueError("approved original verifier model launch requires modal run --detach")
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
        "mode": mode,
        "protocol_mode": mode,
        "plan": checked["plan"],
        "files": checked["files"],
        "case_manifest": checked["case_manifest"],
        "case_manifest_sha256": checked["case_manifest_sha256"],
        "source_input_freeze": checked["source_input_freeze"],
        "monitoring_required": True,
    }
    receipt: dict[str, Any] = {
        "run_id": run_id,
        "run_kind": run_kind(mode),
        "status": "submitting",
        "protocol_mode": mode,
        "monitoring_required": True,
        "app_id": app.app_id,
        "profile": os.environ.get("MODAL_PROFILE"),
        "source": source,
        "plan": checked["plan"],
        "volume": OUTPUT_VOLUME,
        "remote_run_dir": "/original-verifier-model-results/" + run_id,
    }
    path = LOCAL_ROOT / "runs" / ("modal-original-verifier-model-launch-" + run_id + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        stream.write(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    try:
        call = worker.spawn(source, True)
        receipt.update(status="submitted", call_id=call.object_id)
        write_json(path, receipt)
        pointer = dict(
            receipt,
            run_kind=run_kind(mode),
            launch_receipt=str(path.resolve()),
        )
        write_json(LOCAL_ROOT / "runs/original-verifier-model-live.json", pointer)
        write_json(LOCAL_ROOT / "runs/prototype-live-run.json", pointer)
        print(json.dumps(receipt), flush=True)
    finally:
        if receipt["status"] != "submitted":
            receipt["status"] = "submission_failed"
            error = sys.exc_info()[1]
            receipt["error"] = {"type": type(error).__name__, "message": str(error)}
        retain_evidence(sys.exc_info()[1], lambda: write_json(path, receipt))


def define_modal_app() -> Any:
    global worker, output_volume
    import modal  # type: ignore[import-not-found]

    defined = modal.App("sd-original-verifier-model")
    if ("--approve-spend" in sys.argv and "--detach" in sys.argv) or not modal.is_local():
        output_volume = modal.Volume.from_name(OUTPUT_VOLUME, create_if_missing=True)
        image = (
            modal.Image.from_registry(IMAGE)
            .entrypoint([])
            .env(
                {
                    "PYTHONPATH": str(ROOT / "src") + ":" + str(ROOT / "scripts"),
                    "PYTHONUNBUFFERED": "1",
                    "MAX_JOBS": "1",
                    "HF_HOME": "/history/cache/hf",
                    "HF_HUB_OFFLINE": "1",
                    "TRANSFORMERS_OFFLINE": "1",
                    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
                    "HF_TOKEN_PATH": "/tmp/prototype-no-token",
                    "HF_TOKEN": "",
                    "HUGGINGFACE_HUB_TOKEN": "",
                    "PYTHONDONTWRITEBYTECODE": "1",
                    "SGLANG_ENABLE_GRAPH_POOL_BORROW": "0",
                    "SGLANG_SIMULATE_ACC_LEN": "-1",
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
            memory=65536,
            timeout=PLATFORM_SECONDS,
            max_containers=1,
            retries=0,
            scaledown_window=2,
            volumes={
                "/data": output_volume,
                "/history": modal.Volume.from_name(
                    HISTORY_VOLUME, create_if_missing=False
                ).read_only(),
            },
            include_source=False,
            serialized=False,
        )(execute)
    defined.local_entrypoint()(modal_main)
    return defined


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CPU preflight only; no resource hydration")
    parser.add_argument("--internal-preflight", action="store_true")
    parser.add_argument("--mode", choices=("cap32", "post_rejection"), default="cap32")
    args = parser.parse_args()
    print(json.dumps(preflight(mode=args.mode), indent=2))
elif __name__ == "modal_original_verifier_model_probe":
    app = define_modal_app()
