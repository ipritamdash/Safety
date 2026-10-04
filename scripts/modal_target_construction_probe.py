"""Detached test of DSpark target-probability construction through original acceptance.

Default invocation is CPU preflight only. Explicit authorized launch requires
modal run --detach and --approve-spend. One H100, four CPUs,16GiB,600s total
worker work including compilation,900s platform,zero retries,max one container.
No model weights; both input volumes are read-only. All 90 frozen archived logit
cases test a declared target-construction-only
candidate through the original worker, free acceptance core and rejection kernel.
Complete raw evidence precedes interpretation; no full token-law or model claim.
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
from collections.abc import Callable
from pathlib import Path
from typing import Any

IMAGE = "lmsysorg/sglang@sha256:2dbe4c7f53230b09aaa8fa41891c13c51d9d2e253f486a70822aaf08783fff75"
OUTPUT_VOLUME = "sd-target-construction-v1"
HISTORY_VOLUME = "sd-prototype-v1"
PREVIOUS_VOLUME = "sd-selector-probability-v1"
HISTORY_RELATIVE = Path("kernel-results/20261003-211646-2f9aaad8/evidence/rows")
PREVIOUS_RELATIVE = Path("selector-probability-results/20261004-074036-cdee73146039/evidence")
LOCAL_HISTORY = Path("runs/retrieved/20261003-211646-2f9aaad8/evidence/rows")
LOCAL_PREVIOUS = Path("runs/selector-probability-raw/20261004-074036-cdee73146039/evidence")
ROOT = Path("/opt/target-construction")
OUTPUT_ROOT = Path("/data/target-construction-results")
LOCAL_ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "scripts/target_construction_probe.py",
    "scripts/modal_target_construction_probe.py",
    "scripts/selector_probability_probe.py",
    "scripts/joint_support_probe.py",
    "scripts/original_acceptance_probe.py",
    "scripts/original_acceptance_cases.py",
    "scripts/cuda_uniform_probe.py",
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
    path = Path(__file__).with_name("target_construction_probe.py")
    spec = importlib.util.spec_from_file_location("target_construction_probe_protocol", path)
    if spec is None or spec.loader is None:
        raise ValueError("cannot load staged target construction protocol")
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
        "output_volume": OUTPUT_VOLUME,
        "model_weights": False,
        "history_volume": HISTORY_VOLUME,
        "previous_volume": PREVIOUS_VOLUME,
        "input_volumes_read_only": True,
        "history_path": str(Path("/history") / HISTORY_RELATIVE),
        "previous_path": str(Path("/previous") / PREVIOUS_RELATIVE),
        "target_cases": 90,
        "candidate": "DSpark unfiltered target construction uses installed Torch control",
        "ordinary_target_sampler_changed": False,
        "authoritative_calls": [
            "DFlashWorkerV2._selector_sampling_accept",
            "imported free accept_sampling",
            "chain_speculative_sampling_triton",
        ],
        "protocol_criteria": [
            "exact source pins",
            "complete frozen case panel",
            "raw arrays before gates",
            "paired native random draws and end states",
            "buffer cleanup and cached unused cells",
            "hooks restored",
        ],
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
                str(root / "scripts/modal_target_construction_probe.py"),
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
    finite, input_files, rows = probe.load_inputs(root / LOCAL_HISTORY, root / LOCAL_PREVIOUS)
    digest = probe.canonical_hash(finite)
    if digest != probe.CASE_MANIFEST_SHA256:
        raise ValueError("finite manifest differs from preregistered panel")
    if len(finite.get("cases", [])) != 90 or len({c["id"] for c in finite["cases"]}) != 90:
        raise ValueError("finite manifest requires unique nonempty case IDs")
    return {
        "status": "preflight_complete",
        "plan": plan(),
        "files": source_manifest(root),
        "case_manifest": finite,
        "case_manifest_sha256": digest,
        "historical_files_verified": len(input_files),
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


def retain_evidence(primary: BaseException | None, action: Callable[[], None]) -> None:
    try:
        action()
    except Exception as error:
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
    if (
        source.get("plan") != plan()
        or source.get("files") != source_manifest(ROOT)
        or source.get("monitoring_required") is not True
        or re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{12}", source.get("run_id", "")) is None
    ):
        raise ValueError("submitted source/preregistration differs from staged bytes")
    probe = probe_module()
    finite, _, _ = probe.load_inputs(
        Path("/history") / HISTORY_RELATIVE, Path("/previous") / PREVIOUS_RELATIVE
    )
    if (
        source.get("case_manifest") != finite
        or source.get("case_manifest_sha256") != probe.canonical_hash(finite)
        or probe.canonical_hash(finite) != probe.CASE_MANIFEST_SHA256
    ):
        raise ValueError("submitted finite manifest differs from frozen protocol")


def execute(source: dict[str, Any], approve_spend: bool) -> dict[str, str]:
    if not approve_spend or output_volume is None:
        raise ValueError("requires explicit approval and separate output volume")
    if re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{12}", source.get("run_id", "")) is None:
        raise ValueError("invalid unique target construction run ID")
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
            raise TimeoutError("target construction work deadline exhausted before subprocess")
        command = [
            sys.executable,
            str(ROOT / "scripts/target_construction_probe.py"),
            "--history",
            str(Path("/history") / HISTORY_RELATIVE),
            "--previous",
            str(Path("/previous") / PREVIOUS_RELATIVE),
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
                raise TimeoutError("target construction work deadline exhausted before subprocess")
            subprocess.run(
                command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=remaining
            )
        summary = json.loads((destination / "evidence/summary.json").read_text())
        expected_ids = [case["id"] for case in source["case_manifest"]["cases"]]
        if (
            summary.get("status") != "diagnostic_collection_complete"
            or summary.get("completed_case_ids") != expected_ids
            or summary.get("case_manifest_sha256") != source["case_manifest_sha256"]
        ):
            raise ValueError("worker did not collect the complete frozen protocol")
        status.update(status="diagnostic_collection_complete", summary=summary)
        return {"run_id": source["run_id"], "status": status["status"]}
    finally:
        if status["status"] != "diagnostic_collection_complete":
            status["status"] = "failed"
            error = sys.exc_info()[1]
            status["error"] = {"type": type(error).__name__, "message": str(error)}
        primary = sys.exc_info()[1]
        try:
            retain_evidence(primary, lambda: write_json(destination / "status.json", status))
        finally:
            retain_evidence(primary or sys.exc_info()[1], output_volume.commit)


def modal_main(approve_spend: bool = False) -> None:
    checked = preflight()
    if not approve_spend:
        print(json.dumps(checked, indent=2), flush=True)
        return
    if worker is None or app is None or "--detach" not in sys.argv:
        raise ValueError("approved target construction launch requires modal run --detach")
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
        "remote_run_dir": "/target-construction-results/" + run_id,
    }
    path = LOCAL_ROOT / "runs" / ("modal-target-construction-launch-" + run_id + ".json")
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
        retain_evidence(sys.exc_info()[1], lambda: write_json(path, receipt))


def define_modal_app() -> Any:
    global worker, output_volume
    import modal  # type: ignore[import-not-found]

    defined = modal.App("sd-target-construction")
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
                "/data": output_volume,
                "/history": modal.Volume.from_name(
                    HISTORY_VOLUME, create_if_missing=False
                ).read_only(),
                "/previous": modal.Volume.from_name(
                    PREVIOUS_VOLUME, create_if_missing=False
                ).read_only(),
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
elif __name__ == "modal_target_construction_probe":
    app = define_modal_app()
