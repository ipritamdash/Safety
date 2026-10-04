"""Bounded original-selector natural task launcher; default CPU preflight only.

Explicit detached approved launch only; one H100!,4CPU,64GiB,750s shared work,
900s platform,retries0,max1. Read-only history/model cache; offline/no auth.
Original six tasks x two variants x two methods =24cap32 natural requests.
No scoring/reference/threshold changes or token-law/speed/safety claim.

CPU only:
 python scripts/modal_original_task_prototype.py --inputs-file /path/to/inputs.json
Authorized detached launch, with an explicit local entrypoint:
 MODAL_PROFILE=ipritamdash modal run --detach \
   scripts/modal_original_task_prototype.py::app.modal_main \
   --approve-spend --inputs-file /path/to/inputs.json
Use the recorded call_id and volume status for completion, not CLI exit.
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
from collections.abc import Callable
from pathlib import Path
from typing import Any

IMAGE = "lmsysorg/sglang@sha256:2dbe4c7f53230b09aaa8fa41891c13c51d9d2e253f486a70822aaf08783fff75"
LOCAL_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path("/opt/original-task-prototype")
OUTPUT_ROOT = Path("/data/original-task-prototype-results")
OUTPUT_VOLUME = "sd-original-task-prototype-v1"
HISTORY_VOLUME = "sd-prototype-v1"
WORK_SECONDS = 750
PLATFORM_SECONDS = 900
RUN_KIND = "original_task_prototype"
FILES = (
    "scripts/modal_sampling_replay.py",
    "src/specdec_robustness/__init__.py",
    "src/specdec_robustness/metrics/__init__.py",
    "src/specdec_robustness/metrics/acceptance.py",
    "src/specdec_robustness/metrics/losslessness.py",
    "src/specdec_robustness/gdn_patch.py",
    "src/specdec_robustness/norm_patch.py",
    "src/specdec_robustness/stop_patch.py",
    "src/specdec_robustness/reasoning_patch.py",
    "scripts/modal_task_prototype.py",
    "src/specdec_robustness/task_prototype.py",
    "src/specdec_robustness/config.py",
    "src/specdec_robustness/engines/__init__.py",
    "src/specdec_robustness/engines/base.py",
    "src/specdec_robustness/engines/sglang_native.py",
    "src/specdec_robustness/eval/__init__.py",
    "src/specdec_robustness/eval/datasets.py",
    "src/specdec_robustness/eval/scoring.py",
    "scripts/original_verifier_model_probe.py",
    "scripts/selector_probability_probe.py",
    "scripts/joint_support_probe.py",
    "scripts/original_acceptance_probe.py",
    "scripts/original_acceptance_cases.py",
    "scripts/cuda_uniform_probe.py",
    "scripts/target_construction_probe.py",
    "scripts/original_task_prototype.py",
    "scripts/original_task_observer.py",
    "src/specdec_robustness/target_constructor_patch.py",
    "scripts/modal_original_task_prototype.py",
)
app: Any = None
worker: Any = None
volume: Any = None


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def runtime_module() -> Any:
    path = Path(__file__).with_name("original_task_prototype.py")
    spec = importlib.util.spec_from_file_location("original_task_protocol", path)
    if spec is None or spec.loader is None:
        raise ValueError("cannot load original task runtime")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def source_manifest(root: Path) -> dict[str, str]:
    files = {}
    if not FILES:
        raise ValueError("explicit staging closure not frozen")
    for name in FILES:
        path = root / name
        if (
            path.is_symlink()
            or not path.is_file()
            or not path.resolve().is_relative_to(root.resolve())
        ):
            raise ValueError("staged source must be a regular file under root: " + name)
        files[name] = digest(path.read_bytes())
    return files


def resource_plan() -> dict[str, Any]:
    return {
        "image": IMAGE,
        "gpu": "H100!",
        "cpu": 4,
        "memory_mib": 65536,
        "work_seconds": WORK_SECONDS,
        "platform_seconds": PLATFORM_SECONDS,
        "retries": 0,
        "max_containers": 1,
        "run_kind": RUN_KIND,
        "history_volume": HISTORY_VOLUME,
        "input_volume_read_only": True,
        "output_volume": OUTPUT_VOLUME,
        "offline_model_loading": True,
        "HF_HOME": "/history/cache/hf",
        "authentication_token": False,
    }


def preflight(inputs_file: str, root: Path = LOCAL_ROOT) -> dict[str, Any]:
    if not inputs_file:
        raise ValueError("CPU preflight requires --inputs-file")
    if importlib.util.find_spec("numpy") is None:
        python = root / ".venv/bin/python"
        if not python.is_file():
            raise ValueError("NumPy absent: repository .venv CPU preflight required")
        result = subprocess.run(
            [
                str(python),
                str(root / "scripts/modal_original_task_prototype.py"),
                "--inputs-file",
                inputs_file,
            ],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        return dict(json.loads(result.stdout))
    inputs = Path(inputs_file).read_bytes()
    runtime = runtime_module()
    checked = runtime.preflight(inputs)
    staged = source_manifest(root)
    expected = {
        name: value
        for name, value in staged.items()
        if name != "scripts/modal_original_task_prototype.py"
    }
    if checked["files"] != expected:
        raise ValueError("runtime source closure differs from explicit staged files")
    return {
        "status": "cpu_preflight_no_spend",
        "plan": checked["plan"],
        "panel": checked["panel"],
        "files": checked["files"],
        "staged_files": staged,
        "inputs_sha256": digest(inputs),
        "resources": resource_plan(),
        "compute_started": False,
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
        note(
            primary,
            "Secondary launcher evidence failure: " + type(error).__name__ + ": " + str(error),
        )


def note(primary: BaseException, message: str) -> None:
    add_note = getattr(primary, "add_note", None)
    if add_note is not None:
        add_note(message)
    else:
        # Python 3.10 has no add_note; keep every note in the PEP 678 layout.
        primary.__dict__.setdefault("__notes__", []).append(message)


def validate_submission(source: dict[str, Any], inputs: bytes) -> None:
    if (
        source.get("resources") != resource_plan()
        or source.get("staged_files") != source_manifest(ROOT)
        or source.get("inputs_sha256") != digest(inputs)
        or source.get("monitoring_required") is not True
        or re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{12}", source.get("run_id", "")) is None
    ):
        raise ValueError("submitted source/input/resource identity differs")
    checked = runtime_module().preflight(inputs)
    if (
        source.get("plan") != checked["plan"]
        or source.get("panel") != checked["panel"]
        or source.get("files") != checked["files"]
        or checked["files"]
        != {
            name: value
            for name, value in source["staged_files"].items()
            if name != "scripts/modal_original_task_prototype.py"
        }
    ):
        raise ValueError("submitted runtime protocol differs")


def execute(source: dict[str, Any], inputs: bytes, approve_spend: bool) -> dict[str, Any]:
    if not approve_spend or volume is None:
        raise ValueError("explicit approval and separate output volume required")
    deadline = time.monotonic() + WORK_SECONDS
    if re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{12}", source.get("run_id", "")) is None:
        raise ValueError("invalid unique original task run identifier")
    status: dict[str, Any] = {"run_kind": RUN_KIND, "status": "starting"}
    destination = OUTPUT_ROOT / source["run_id"]
    try:
        validate_submission(source, inputs)
        report = runtime_module().run(source, inputs, volume, deadline=deadline)
        if report.get("status") != "task_collection_complete":
            raise ValueError("runtime did not collect complete fixed task panel")
        status.update(status=report["status"], report=report)
        return {"run_id": source["run_id"], "status": status["status"]}
    finally:
        primary = sys.exc_info()[1]
        if primary is not None:
            status.update(
                status="failed", error={"type": type(primary).__name__, "message": str(primary)}
            )

        def final_status() -> None:
            destination.mkdir(parents=True, exist_ok=True)
            write_json(destination / "launcher-status.json", status)

        try:
            retain_evidence(primary, final_status)
        finally:
            retain_evidence(primary or sys.exc_info()[1], volume.commit)


def modal_main(approve_spend: bool = False, inputs_file: str = "") -> None:
    checked = preflight(inputs_file)
    if not approve_spend:
        print(json.dumps(checked, indent=2), flush=True)
        return
    if worker is None or app is None or "--detach" not in sys.argv:
        raise ValueError("approved original task launch requires modal run --detach")
    inputs = Path(inputs_file).read_bytes()
    if digest(inputs) != checked["inputs_sha256"]:
        raise ValueError("input changed after CPU preflight")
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
        "monitoring_required": True,
        **{
            key: checked[key]
            for key in ("plan", "panel", "files", "staged_files", "inputs_sha256", "resources")
        },
    }
    receipt = {
        "run_id": run_id,
        "run_kind": RUN_KIND,
        "status": "submitting",
        "source": source,
        "app_id": app.app_id,
        "monitoring_required": True,
        "profile": os.environ.get("MODAL_PROFILE"),
        "volume": OUTPUT_VOLUME,
        "remote_run_dir": "/original-task-prototype-results/" + run_id,
    }
    path = LOCAL_ROOT / "runs" / ("modal-original-task-prototype-launch-" + run_id + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        stream.write(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    try:
        call = worker.spawn(source, inputs, True)
        receipt.update(status="submitted", call_id=call.object_id)
        # The job now bills detached. Emit its identity before any write that could fail.
        print(
            json.dumps(
                {
                    "submitted_call_id": call.object_id,
                    "run_id": run_id,
                    "app_id": app.app_id,
                    "volume": OUTPUT_VOLUME,
                }
            ),
            flush=True,
        )
        write_json(path, receipt)
        pointer = dict(receipt, launch_receipt=str(path.resolve()))
        write_json(LOCAL_ROOT / "runs/original-task-prototype-live.json", pointer)
        write_json(LOCAL_ROOT / "runs/prototype-live-run.json", pointer)
        print(json.dumps(receipt), flush=True)
    finally:
        error = sys.exc_info()[1]
        if receipt["status"] != "submitted":
            receipt.update(
                status="submission_failed",
                error={"type": type(error).__name__, "message": str(error)},
            )
        elif error is not None:
            # Spawn succeeded but recording failed: the detached job may still be running.
            receipt["post_spawn_recording_error"] = {
                "type": type(error).__name__,
                "message": str(error),
            }
            call_id = str(receipt["call_id"])
            note(error, "Detached call was submitted and may be billing: " + call_id)
        retain_evidence(error, lambda: write_json(path, receipt))


def define_modal_app() -> Any:
    global worker, volume
    import modal  # type: ignore[import-not-found]

    defined = modal.App("sd-original-task-prototype")
    if ("--approve-spend" in sys.argv and "--detach" in sys.argv) or not modal.is_local():
        volume = modal.Volume.from_name(OUTPUT_VOLUME, create_if_missing=True)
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
            retries=0,
            max_containers=1,
            scaledown_window=2,
            volumes={
                "/data": volume,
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
    parser = argparse.ArgumentParser(description="CPU preflight only; no GPU or storage hydration")
    parser.add_argument("--inputs-file", default="")
    args = parser.parse_args()
    print(json.dumps(preflight(args.inputs_file), indent=2))
elif __name__ == "modal_original_task_prototype":
    app = define_modal_app()
