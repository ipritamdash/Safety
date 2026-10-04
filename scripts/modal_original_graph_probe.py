"""Bounded original greedy decode graph launcher; default CPU preflight only.

Explicit detached approved launch only; one H100!,4CPU,64GiB,750s shared work,
900s platform,retries0,max1. Read-only history/model cache; offline/no auth.
Stage A ordinaryOFF/originalOFF; Stage B originalON/originalOFF.
All18 frozen task/terminal inputs in each phase,36 requests per stage.
No scoring/reference/threshold changes or token-law/speed/safety claim.

CPU only:
 python scripts/modal_original_graph_probe.py --inputs-file /path/to/inputs.json
Authorized detached launch, with an explicit local entrypoint:
 MODAL_PROFILE=ipritamdash uvx --offline --from modal==1.5.1 modal run --detach \
   scripts/modal_original_graph_probe.py::app.modal_main \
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
ROOT = Path("/opt/original-graph-probe")
OUTPUT_ROOT = Path("/data/original-graph-probe-results")
OUTPUT_VOLUME = "sd-original-graph-probe-v1"
STAGE_B_OUTPUT_VOLUME = "sd-original-graph-replay-v1"
HISTORY_VOLUME = "sd-prototype-v1"
REFERENCE_ROOT = Path("/reference/original-graph-probe-results")
REFERENCE_METADATA_ROOT = Path("/opt/original-graph-reference-metadata")
REFERENCE_METADATA_FILES = ("download-manifest.json", "independent-audit.json")
GATE_FLAGS = (
    "protocol_met",
    "greedy_identity_met",
    "task_completion_met",
    "task_exact_success_met",
    "graph_coverage_met",
    "stopping_coverage_met",
    "lifecycle_met",
)
CLIENT_SDK_VERSION = "1.5.1"
WORK_SECONDS = 750
PLATFORM_SECONDS = 900
RUN_KIND = "original_graph_diagnostic"
STAGE_ENV = "SPECDEC_ORIGINAL_GRAPH_STAGE"
REGISTERED_STAGE: str | None = None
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
    "scripts/target_graph_probe.py",
    "scripts/target_graph_observer.py",
    "scripts/modal_terminal_replay.py",
    "src/specdec_robustness/lifecycle_probe.py",
    "scripts/original_graph_probe.py",
    "scripts/original_graph_collection.py",
    "scripts/original_graph_observer.py",
    "scripts/modal_original_graph_probe.py",
)
app: Any = None
worker: Any = None
volume: Any = None


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def runtime_module() -> Any:
    path = Path(__file__).with_name("original_graph_probe.py")
    spec = importlib.util.spec_from_file_location("original_graph_protocol", path)
    if spec is None or spec.loader is None:
        raise ValueError("cannot load original greedy graph runtime")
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


def metadata_manifest(root: Path) -> dict[str, str]:
    if not root.is_dir() or root.is_symlink():
        raise ValueError("reference metadata root must be a regular directory")
    result = {}
    for name in REFERENCE_METADATA_FILES:
        path = root / name
        if (
            path.is_symlink()
            or not path.is_file()
            or not path.resolve().is_relative_to(root.resolve())
        ):
            raise ValueError("missing or unsafe immutable reference metadata: " + name)
        result[name] = digest(path.read_bytes())
    return result


def remote_reference(source: dict[str, Any]) -> Path | None:
    stage = source.get("stage")
    if stage not in ("A", "B"):
        raise ValueError("submitted stage must be A or B")
    if stage == "A":
        if (
            source.get("reference_receipt") is not None
            or source.get("reference_metadata_files") is not None
        ):
            raise ValueError("Stage A forbids reference")
        return None
    receipt = source.get("reference_receipt")
    if (
        not isinstance(receipt, dict)
        or re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{12}", receipt.get("run_id", "")) is None
    ):
        raise ValueError("Stage B requires safe audited reference run identity")
    if source.get("reference_metadata_files") != metadata_manifest(REFERENCE_METADATA_ROOT):
        raise ValueError("immutable reference metadata differs")
    flags = receipt.get("audit_flags")
    if (
        not isinstance(flags, dict)
        or set(flags) != {*GATE_FLAGS, "gate_pass"}
        or any(type(value) is not bool or not value for value in flags.values())
        or flags["gate_pass"] != all(flags[key] for key in GATE_FLAGS)
        or receipt.get("stage_a_graph_coverage_scope") != "not applicable: no ON phase"
    ):
        raise ValueError("Stage B requires independently audited complete seven-flag Stage A gate")
    if (
        receipt.get("manifest_sha256")
        != source["reference_metadata_files"]["download-manifest.json"]
        or receipt.get("independent_audit_sha256")
        != source["reference_metadata_files"]["independent-audit.json"]
    ):
        raise ValueError("Stage A receipt does not bind immutable reference metadata")
    if receipt["run_id"] == source.get("run_id"):
        raise ValueError("new run path must be disjoint from immutable Stage A reference")
    return REFERENCE_ROOT / str(receipt["run_id"])


def output_volume(stage: str) -> str:
    if stage not in ("A", "B"):
        raise ValueError("stage must be A or B")
    return OUTPUT_VOLUME if stage == "A" else STAGE_B_OUTPUT_VOLUME


def resource_plan(stage: str = "A") -> dict[str, Any]:
    return {
        "image": IMAGE,
        "modal_client_sdk_version": CLIENT_SDK_VERSION,
        "image_stage_environment": {STAGE_ENV: stage},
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
        "output_volume": output_volume(stage),
        "reference_volume": OUTPUT_VOLUME if stage == "B" else None,
        "reference_read_only": stage == "B",
        "offline_model_loading": True,
        "HF_HOME": "/history/cache/hf",
        "authentication_token": False,
    }


def preflight(
    inputs_file: str,
    root: Path = LOCAL_ROOT,
    *,
    stage: str = "A",
    reference_root: str = "",
    reference_metadata_root: str = "",
) -> dict[str, Any]:
    if stage not in ("A", "B"):
        raise ValueError("stage must be A or B")
    if stage == "A" and reference_metadata_root:
        raise ValueError("Stage A forbids reference metadata")
    if (stage == "B") != bool(reference_root):
        raise ValueError("Stage B requires immutable Stage A reference; Stage A forbids it")
    if not inputs_file:
        raise ValueError("CPU preflight requires --inputs-file")
    if importlib.util.find_spec("numpy") is None:
        python = root / ".venv/bin/python"
        if not python.is_file():
            raise ValueError("NumPy absent: repository .venv CPU preflight required")
        result = subprocess.run(
            [
                str(python),
                str(root / "scripts/modal_original_graph_probe.py"),
                "--inputs-file",
                inputs_file,
                "--stage",
                stage,
                *(["--reference-root", reference_root] if reference_root else []),
                *(
                    ["--reference-metadata-root", reference_metadata_root]
                    if reference_metadata_root
                    else []
                ),
            ],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
            timeout=WORK_SECONDS,
        )
        return dict(json.loads(result.stdout))
    inputs = Path(inputs_file).read_bytes()
    runtime = runtime_module()
    checked = runtime.preflight(
        inputs,
        stage=stage,
        reference_root=Path(reference_root) if reference_root else None,
        reference_metadata_root=Path(reference_metadata_root or reference_root)
        if reference_root
        else None,
    )
    staged = source_manifest(root)
    expected = {
        name: value
        for name, value in staged.items()
        if name != "scripts/modal_original_graph_probe.py"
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
        "resources": resource_plan(stage),
        "compute_started": False,
        "stage": stage,
        "reference_receipt": checked.get("reference_receipt"),
        "reference_metadata_files": metadata_manifest(
            Path(reference_metadata_root or reference_root)
        )
        if reference_root
        else None,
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
        message = "Secondary launcher evidence failure: " + type(error).__name__ + ": " + str(error)
        add_note = getattr(primary, "add_note", None)
        if add_note is not None:
            add_note(message)
        else:
            primary.__dict__["secondary_evidence_error"] = message


def validate_submission(
    source: dict[str, Any], inputs: bytes, *, deadline: float | None = None, runtime: Any = None
) -> tuple[Any, object]:
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("shared graph work deadline exceeded before validation")
    if (
        (REGISTERED_STAGE is not None and source.get("stage") != REGISTERED_STAGE)
        or source.get("resources") != resource_plan(source.get("stage", ""))
        or source.get("staged_files") != source_manifest(ROOT)
        or source.get("inputs_sha256") != digest(inputs)
        or source.get("monitoring_required") is not True
        or re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{12}", source.get("run_id", "")) is None
    ):
        raise ValueError("submitted source/input/resource identity differs")
    reference = remote_reference(source)
    runtime = runtime if runtime is not None else runtime_module()
    checked = runtime.preflight(
        inputs,
        stage=source["stage"],
        reference_root=reference,
        reference_metadata_root=REFERENCE_METADATA_ROOT if reference else None,
        deadline=deadline,
    )
    if (
        source.get("reference_receipt") != checked.get("reference_receipt")
        or source.get("plan") != checked["plan"]
        or source.get("panel") != checked["panel"]
        or source.get("files") != checked["files"]
        or checked["files"]
        != {
            name: value
            for name, value in source["staged_files"].items()
            if name != "scripts/modal_original_graph_probe.py"
        }
    ):
        raise ValueError("submitted runtime protocol differs")
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("shared graph work deadline exceeded during validation")
    token = runtime.issue_validation(
        source,
        inputs,
        checked,
        reference_root=reference,
        reference_metadata_root=REFERENCE_METADATA_ROOT if reference else None,
        deadline=deadline,
    )
    return runtime, token


def execute(source: dict[str, Any], inputs: bytes, approve_spend: bool) -> dict[str, Any]:
    if not approve_spend or volume is None:
        raise ValueError("explicit approval and separate output volume required")
    deadline = time.monotonic() + WORK_SECONDS
    if re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{12}", source.get("run_id", "")) is None:
        raise ValueError("invalid unique original greedy graph run identifier")
    status: dict[str, Any] = {
        "run_kind": RUN_KIND,
        "stage": source.get("stage"),
        "status": "starting",
    }
    destination = OUTPUT_ROOT / source["run_id"]
    try:
        runtime, validated_submission = validate_submission(source, inputs, deadline=deadline)
        reference = remote_reference(source)
        report = runtime.run(
            source,
            inputs,
            volume,
            deadline=deadline,
            reference_root=reference,
            reference_metadata_root=REFERENCE_METADATA_ROOT if reference else None,
            validated_submission=validated_submission,
        )
        if report.get("status") not in ("graph_collection_complete", "coverage_unmet"):
            raise ValueError("runtime did not collect complete fixed graph panel")
        flags = GATE_FLAGS
        if any(type(report.get(key)) is not bool for key in (*flags, "gate_pass")):
            raise ValueError("graph summary lacks explicit protocol/numeric/coverage/gate findings")
        coverage = report["graph_coverage_met"] and report["stopping_coverage_met"]
        if (report["status"] == "coverage_unmet") == coverage:
            raise ValueError("graph status and coverage disagree")
        if report["gate_pass"] != all(report[key] for key in flags):
            raise ValueError("graph summary gate disagrees with declared findings")
        status.update(
            status=report["status"],
            report=report,
            **{key: report[key] for key in (*flags, "gate_pass")},
        )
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


def modal_main(
    approve_spend: bool = False,
    inputs_file: str = "",
    stage: str = "A",
    reference_root: str = "",
    reference_metadata_root: str = "",
) -> None:
    checked = preflight(
        inputs_file,
        stage=stage,
        reference_root=reference_root,
        reference_metadata_root=reference_metadata_root,
    )
    if not approve_spend:
        print(json.dumps(checked, indent=2), flush=True)
        return
    if worker is None or app is None or "--detach" not in sys.argv:
        raise ValueError("approved original greedy graph launch requires modal run --detach")
    inputs = Path(inputs_file).read_bytes()
    if digest(inputs) != checked["inputs_sha256"]:
        raise ValueError("input changed after CPU preflight")
    if source_manifest(LOCAL_ROOT) != checked["staged_files"]:
        raise ValueError("staged source changed after CPU preflight")
    if (
        stage == "B"
        and metadata_manifest(Path(reference_metadata_root or reference_root))
        != checked["reference_metadata_files"]
    ):
        raise ValueError("reference metadata changed after CPU preflight")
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
            for key in (
                "plan",
                "panel",
                "files",
                "staged_files",
                "inputs_sha256",
                "resources",
                "stage",
                "reference_receipt",
                "reference_metadata_files",
            )
        },
    }
    receipt = {
        "run_id": run_id,
        "run_kind": RUN_KIND,
        "stage": stage,
        "status": "submitting",
        "source": source,
        "app_id": app.app_id,
        "monitoring_required": True,
        "profile": os.environ.get("MODAL_PROFILE"),
        "volume": checked["resources"]["output_volume"],
        "remote_run_dir": "/original-graph-probe-results/" + run_id,
    }
    path = LOCAL_ROOT / "runs" / ("modal-original-graph-probe-launch-" + run_id + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        stream.write(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    try:
        call = worker.spawn(source, inputs, True)
        receipt.update(status="submitted", call_id=call.object_id)
        write_json(path, receipt)
        pointer = dict(receipt, launch_receipt=str(path.resolve()))
        write_json(LOCAL_ROOT / "runs/original-graph-probe-live.json", pointer)
        write_json(LOCAL_ROOT / "runs/prototype-live-run.json", pointer)
        print(json.dumps(receipt), flush=True)
    finally:
        if receipt["status"] != "submitted":
            error = sys.exc_info()[1]
            receipt.update(
                status="submission_failed",
                error={"type": type(error).__name__, "message": str(error)},
            )
        retain_evidence(sys.exc_info()[1], lambda: write_json(path, receipt))


def define_modal_app() -> Any:
    global worker, volume, REGISTERED_STAGE
    import modal  # type: ignore[import-not-found]

    if modal.__version__ != CLIENT_SDK_VERSION:
        raise ValueError("Modal client SDK version must be pinned to " + CLIENT_SDK_VERSION)
    defined = modal.App("sd-original-graph-probe")
    if ("--approve-spend" in sys.argv and "--detach" in sys.argv) or not modal.is_local():
        local = modal.is_local()
        selected_stage = (
            (sys.argv[sys.argv.index("--stage") + 1] if "--stage" in sys.argv else "A")
            if local
            else os.environ.get(STAGE_ENV, "")
        )
        if selected_stage not in ("A", "B"):
            raise ValueError("remote graph registration requires frozen stage image environment")
        REGISTERED_STAGE = selected_stage
        volume = modal.Volume.from_name(output_volume(selected_stage), create_if_missing=True)
        image = (
            modal.Image.from_registry(IMAGE)
            .entrypoint([])
            .env(
                {
                    "PYTHONPATH": str(ROOT / "src") + ":" + str(ROOT / "scripts"),
                    "PYTHONUNBUFFERED": "1",
                    "MAX_JOBS": "1",
                    STAGE_ENV: selected_stage,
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
        if local and selected_stage == "B":
            if "--reference-metadata-root" in sys.argv:
                metadata = Path(sys.argv[sys.argv.index("--reference-metadata-root") + 1])
            elif "--reference-root" in sys.argv:
                metadata = Path(sys.argv[sys.argv.index("--reference-root") + 1])
            else:
                raise ValueError("Stage B hydration requires explicit immutable reference metadata")
            metadata_manifest(metadata)
            for name in REFERENCE_METADATA_FILES:
                image = image.add_local_file(metadata / name, str(REFERENCE_METADATA_ROOT / name))
        for name in FILES:
            image = image.add_local_file(LOCAL_ROOT / name, str(ROOT / name))
        mounts = {
            "/data": volume,
            "/history": modal.Volume.from_name(HISTORY_VOLUME, create_if_missing=False).read_only(),
        }
        if selected_stage == "B":
            mounts["/reference"] = modal.Volume.from_name(
                OUTPUT_VOLUME, create_if_missing=False
            ).read_only()
        worker = defined.function(
            image=image,
            gpu="H100!",
            cpu=4,
            memory=65536,
            timeout=PLATFORM_SECONDS,
            retries=0,
            max_containers=1,
            scaledown_window=2,
            volumes=mounts,
            include_source=False,
            serialized=False,
        )(execute)
    defined.local_entrypoint()(modal_main)
    return defined


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CPU preflight only; no GPU or storage hydration")
    parser.add_argument("--inputs-file", default="")
    parser.add_argument("--stage", choices=("A", "B"), default="A")
    parser.add_argument("--reference-root", default="")
    parser.add_argument("--reference-metadata-root", default="")
    args = parser.parse_args()
    print(
        json.dumps(
            preflight(
                args.inputs_file,
                stage=args.stage,
                reference_root=args.reference_root,
                reference_metadata_root=args.reference_metadata_root,
            ),
            indent=2,
        )
    )
elif __name__ == "modal_original_graph_probe":
    app = define_modal_app()
