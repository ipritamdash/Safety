"""Detached original DFlash2 buffer/rejection component diagnostic.

Default invocation is CPU preflight only. Explicit authorized launch requires
modal run --detach and --approve-spend. One H100, four CPUs,16GiB,600s total
worker work including compilation,900s platform,zero retries,max one container.
No model weights or history volume. Exact frozen dyadic cases exercise actual
installed worker buffer lifecycle and rejection/residual kernel boundaries.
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
from pathlib import Path
from typing import Any

IMAGE = "lmsysorg/sglang@sha256:2dbe4c7f53230b09aaa8fa41891c13c51d9d2e253f486a70822aaf08783fff75"
OUTPUT_VOLUME = "sd-original-acceptance-v1"
ROOT = Path("/opt/original-acceptance")
OUTPUT_ROOT = Path("/data/original-acceptance-results")
LOCAL_ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "scripts/original_acceptance_probe.py",
    "scripts/original_acceptance_cases.py",
    "scripts/cuda_uniform_probe.py",
    "scripts/modal_original_acceptance_probe.py",
)
WORK_SECONDS = 600
PLATFORM_SECONDS = 900
app: Any = None
worker: Any = None
output_volume: Any = None


def probe_module() -> Any:
    path = Path(__file__).with_name("original_acceptance_probe.py")
    spec = importlib.util.spec_from_file_location("original_acceptance_probe_protocol", path)
    if spec is None or spec.loader is None:
        raise ValueError("cannot load staged original acceptance protocol")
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
        "authoritative_calls": [
            "DFlashWorkerV2._selector_sampling_accept",
            "imported free accept_sampling",
            "chain_speculative_sampling_triton",
        ],
        "protocol_criteria": [
            "exact source pins",
            "complete frozen case panel",
            "raw arrays before gates",
            "explicit coin inputs unchanged",
            "buffer cleanup",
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
                str(root / "scripts/modal_original_acceptance_probe.py"),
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
    finite = probe.manifest()
    digest = probe.canonical_hash(finite)
    if digest != probe.CASE_MANIFEST_SHA256:
        raise ValueError("finite manifest differs from preregistered panel")
    if not finite.get("cases") or len({c["id"] for c in finite["cases"]}) != len(finite["cases"]):
        raise ValueError("finite manifest requires unique nonempty case IDs")
    return {
        "status": "preflight_complete",
        "plan": plan(),
        "files": source_manifest(root),
        "case_manifest": finite,
        "case_manifest_sha256": digest,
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
    finite = probe.manifest()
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
        raise ValueError("invalid unique original acceptance run ID")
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
            raise TimeoutError("original acceptance work deadline exhausted before subprocess")
        command = [
            sys.executable,
            str(ROOT / "scripts/original_acceptance_probe.py"),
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
                raise TimeoutError("original acceptance work deadline exhausted before subprocess")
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
        write_json(destination / "status.json", status)
        output_volume.commit()


def modal_main(approve_spend: bool = False) -> None:
    checked = preflight()
    if not approve_spend:
        print(json.dumps(checked, indent=2), flush=True)
        return
    if worker is None or app is None or "--detach" not in sys.argv:
        raise ValueError("approved original acceptance launch requires modal run --detach")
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
        "remote_run_dir": "/original-acceptance-results/" + run_id,
    }
    path = LOCAL_ROOT / "runs" / ("modal-original-acceptance-launch-" + run_id + ".json")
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

    defined = modal.App("sd-original-acceptance")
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
elif __name__ == "modal_original_acceptance_probe":
    app = define_modal_app()
