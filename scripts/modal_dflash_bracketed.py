"""CPU preflight by default. Explicit detached submission only; no confirmation.

Pinned Modal1.5.1, one H100!/4CPU/64GiB,750 shared work/900 platform,
retries0/max1. The immutable102-call development panel is never resized.
An occupied live pointer requires a separately retained terminal observation.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

LOCAL_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path("/opt/dflash-bracketed")
OUTPUT_ROOT = Path("/data/dflash-bracketed-results")
OUTPUT_VOLUME = "sd-dflash-bracketed-v1"
HISTORY_VOLUME = "sd-prototype-v1"
RUN_KIND = "dflash_bracketed_diagnostic"
SDK = "1.5.1"
IMAGE = "lmsysorg/sglang@sha256:2dbe4c7f53230b09aaa8fa41891c13c51d9d2e253f486a70822aaf08783fff75"
LAUNCHER = "scripts/modal_dflash_bracketed.py"
app: Any = None
worker: Any = None
volume: Any = None


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write(path: Path, value: Any, *, exclusive: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    destination = path if exclusive else path.with_suffix(path.suffix + ".partial")
    with destination.open("x" if exclusive else "w") as stream:
        stream.write(json.dumps(value, allow_nan=False, indent=2) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    if not exclusive:
        destination.replace(path)


def preserve(primary: BaseException | None, action: Callable[[], Any]) -> None:
    try:
        action()
    except BaseException as error:
        if primary is None:
            raise
        note = "Secondary launcher failure: " + repr(error)
        add = getattr(primary, "add_note", None)
        if add is not None:
            add(note)
        else:
            primary.__dict__.setdefault("__notes__", []).append(note)


def runtime_module(root: Path) -> Any:
    for name in ("src", "scripts"):
        sys.path.insert(0, str(root / name))
    name = "dflash_bracketed_native_adapter"
    spec = importlib.util.spec_from_file_location(name, root / "scripts" / (name + ".py"))
    if spec is None or spec.loader is None:
        raise ImportError(name)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    for loaded in (module.batch, module.transport, module.prototype, module.measurement):
        if not Path(loaded.__file__).resolve().is_relative_to(root.resolve()):
            raise ValueError("dependency loaded outside immutable stage")
    return module


def resources() -> dict[str, Any]:
    return dict(
        image=IMAGE,
        gpu="H100!",
        cpu=4,
        memory_mib=65536,
        work_seconds=750,
        platform_seconds=900,
        retries=0,
        max_containers=1,
        sdk=SDK,
        output_volume=OUTPUT_VOLUME,
        history_volume=HISTORY_VOLUME,
        readonly_history=True,
        offline=True,
        measured=96,
        warmups=6,
        run_kind=RUN_KIND,
        automatic_confirmation=False,
    )


def source_manifest(root: Path, runtime: Any, deadline: float | None = None) -> dict[str, str]:
    files = {}
    for name in sorted(runtime.required_sources() | {LAUNCHER}):
        if deadline is not None:
            runtime.remaining(deadline)
        path = root / name
        if (
            path.is_symlink()
            or not path.is_file()
            or not path.resolve().is_relative_to(root.resolve())
        ):
            raise ValueError("source must be regular staged file: " + name)
        files[name] = digest(path.read_bytes())
        if deadline is not None:
            runtime.remaining(deadline)
    return files


def preflight(inputs_file: str, root: Path = LOCAL_ROOT) -> dict[str, Any]:
    if importlib.util.find_spec("numpy") is None:
        python = root / ".venv/bin/python"
        if not python.is_file():
            raise ValueError("NumPy absent; repository .venv CPU preflight required")
        completed = subprocess.run(
            [str(python), str(root / LAUNCHER), "--inputs-file", inputs_file],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        return dict(json.loads(completed.stdout))
    runtime = runtime_module(root)
    inputs = Path(inputs_file).read_bytes()
    document = runtime.batch.preflight(inputs)
    files = source_manifest(root, runtime)
    return dict(
        status="cpu_preflight_no_spend",
        inputs_sha256=digest(inputs),
        scientific_sha256=runtime.batch.SCIENTIFIC_SHA256,
        panel=document["development_execution"]["manifest"],
        staged_files=files,
        source_pins={k: v for k, v in files.items() if k != LAUNCHER},
        resources=resources(),
        compute_started=False,
    )


def validate_submission(
    source: dict[str, Any], inputs: bytes, runtime: Any, deadline: float
) -> None:
    runtime.remaining(deadline)
    document = runtime.batch.preflight(inputs)
    if (
        source.get("resources") != resources()
        or source.get("inputs_sha256") != digest(inputs)
        or source.get("scientific_sha256") != runtime.batch.SCIENTIFIC_SHA256
        or source.get("panel") != document["development_execution"]["manifest"]
        or source.get("staged_files") != source_manifest(ROOT, runtime, deadline)
        or source.get("source_pins")
        != {k: v for k, v in source["staged_files"].items() if k != LAUNCHER}
        or source.get("monitoring_required") is not True
        or re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{12}", source.get("run_id", "")) is None
    ):
        raise ValueError("immutable source/input/resource identity differs")
    runtime.remaining(deadline)


def execute(source: dict[str, Any], inputs: bytes, approve_spend: bool) -> dict[str, Any]:
    if approve_spend is not True or volume is None:
        raise ValueError("explicit approval/output volume required")
    deadline = time.monotonic() + 750
    if re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{12}", source.get("run_id", "")) is None:
        raise ValueError("invalid run identifier")
    destination = OUTPUT_ROOT / source["run_id"]
    submission = OUTPUT_ROOT.parent / "dflash-bracketed-submissions" / source["run_id"]
    if destination.exists() or submission.exists():
        raise ValueError("refusing existing run output/submission; evidence remains immutable")
    status: dict[str, Any] = dict(status="starting", run_kind=RUN_KIND)
    primary: BaseException | None = None
    try:
        runtime = runtime_module(ROOT)
        validate_submission(source, inputs, runtime, deadline)
        submission.mkdir(parents=True, exist_ok=False)
        write(submission / "source.json", source)
        (submission / "inputs.json").write_bytes(inputs)
        for name in source["staged_files"]:
            runtime.remaining(deadline)
            saved = submission / "source" / name
            saved.parent.mkdir(parents=True, exist_ok=True)
            data = (ROOT / name).read_bytes()
            if digest(data) != source["staged_files"][name]:
                raise ValueError("source changed during archival")
            saved.write_bytes(data)
        report = runtime.run(
            inputs, source_pins=source["source_pins"], output=destination, deadline=deadline
        )
        for marker in ("terminal-failure.json", "batch/terminal-failure.json"):
            if (destination / marker).exists():
                raise ValueError("immutable terminal failure marker exists")
        terminal = json.loads((destination / "batch/terminal-status.json").read_bytes())
        if (
            not isinstance(report, dict)
            or report.get("status") != "development_collection_complete"
            or terminal.get("status") != "development_collection_complete"
        ):
            raise ValueError("full development collection not complete")
        runtime.remaining(deadline)
        status["status"] = "development_collection_complete"
    except BaseException as error:
        primary = error
        status.update(status="failed", error=repr(error))
        raise
    finally:
        cleanup_primary = primary
        for action in (
            lambda: (
                shutil.copytree(submission, destination / "submission")
                if submission.exists()
                else None
            ),
            lambda: write(destination / "launcher-status.json", status),
            volume.commit,
        ):
            try:
                preserve(cleanup_primary, action)
            except BaseException as error:
                cleanup_primary = error
                status.update(status="failed", error=repr(error))
        if primary is None and cleanup_primary is None:
            try:
                runtime.remaining(deadline)
            except BaseException as error:
                cleanup_primary = error
                status.update(status="failed", error=repr(error))
        if primary is None and cleanup_primary is not None:
            preserve(cleanup_primary, lambda: write(destination / "launcher-failure.json", status))
            preserve(cleanup_primary, volume.commit)
            raise cleanup_primary
    return dict(run_id=source["run_id"], status=status["status"])


def guard_profile() -> str:
    profile = os.environ.get("MODAL_PROFILE", "")
    if not profile or profile in {"iampritamdash", "trelisresearch", "newacct"}:
        raise ValueError(
            "explicit permitted Modal profile required; root verifies workspace/credit"
        )
    return profile


def guard_pointer() -> None:
    pointer = LOCAL_ROOT / "runs/prototype-live-run.json"
    if pointer.exists():
        value = json.loads(pointer.read_bytes())
        if value.get("status") not in ("failed", "development_collection_complete", "terminal"):
            raise ValueError(
                "live pointer remains occupied; independently observe terminal before replacement"
            )


def modal_main(approve_spend: bool = False, inputs_file: str = "") -> None:
    checked = preflight(inputs_file)
    if not approve_spend:
        print(json.dumps(checked), flush=True)
        return
    if worker is None or app is None or "--detach" not in sys.argv:
        raise ValueError("explicit modal run --detach required")
    guard_profile()
    guard_pointer()
    inputs = Path(inputs_file).read_bytes()
    fresh = preflight(inputs_file)
    if (
        digest(inputs) != checked["inputs_sha256"]
        or fresh["staged_files"] != checked["staged_files"]
    ):
        raise ValueError("source/input changed after CPU preflight")
    run_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + uuid.uuid4().hex[:12]
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=LOCAL_ROOT,
        check=True,
        capture_output=True,
        text=True,
        timeout=5,
    ).stdout.strip()
    source = dict(checked, run_id=run_id, git_commit=commit, monitoring_required=True)
    receipt = dict(
        status="submitting",
        run_id=run_id,
        run_kind=RUN_KIND,
        source=source,
        profile=os.environ.get("MODAL_PROFILE"),
        app_id=app.app_id,
        volume=OUTPUT_VOLUME,
        remote_run_dir="/dflash-bracketed-results/" + run_id,
        monitoring_required=True,
    )
    path = LOCAL_ROOT / "runs" / ("modal-dflash-bracketed-launch-" + run_id + ".json")
    lease = LOCAL_ROOT / "runs/dflash-bracketed-submit.lock"
    write(lease, dict(run_id=run_id, receipt=str(path)), exclusive=True)
    write(path, receipt, exclusive=True)
    try:
        call = worker.spawn(source, inputs, True)
        receipt.update(status="submitted", call_id=call.object_id)
        print(
            json.dumps(dict(run_id=run_id, call_id=call.object_id, app_id=app.app_id)), flush=True
        )
        write(path, receipt)
        write(
            LOCAL_ROOT / "runs/dflash-bracketed-live.json", dict(receipt, launch_receipt=str(path))
        )
        write(LOCAL_ROOT / "runs/prototype-live-run.json", dict(receipt, launch_receipt=str(path)))
    finally:
        error = sys.exc_info()[1]
        if receipt["status"] != "submitted":
            receipt.update(status="submission_ambiguous", error=repr(error))
        elif error is not None:
            receipt["post_spawn_recording_error"] = repr(error)
            note = "Detached call may still be billing: " + str(receipt["call_id"])
            add = getattr(error, "add_note", None)
            if add is not None:
                add(note)
            else:
                error.__dict__.setdefault("__notes__", []).append(note)
        preserve(error, lambda: write(path, receipt))


def define_modal_app() -> Any:
    global worker, volume
    import modal  # type: ignore[import-not-found]

    if modal.__version__ != SDK:
        raise ValueError("Modal SDK must be pinned to " + SDK)
    defined = modal.App("sd-dflash-bracketed")
    if ("--approve-spend" in sys.argv and "--detach" in sys.argv) or not modal.is_local():
        if modal.is_local():
            guard_profile()
            inputs_file = ""
            for index, arg in enumerate(sys.argv):
                if arg.startswith("--inputs-file="):
                    inputs_file = arg.split("=", 1)[1]
                elif arg == "--inputs-file" and index + 1 < len(sys.argv):
                    inputs_file = sys.argv[index + 1]
            if not inputs_file:
                raise ValueError("approved declaration requires explicit frozen inputs file")
            files = preflight(inputs_file)["staged_files"]
        else:
            runtime = runtime_module(LOCAL_ROOT)
            files = source_manifest(LOCAL_ROOT, runtime)
        image = (
            modal.Image.from_registry(IMAGE)
            .entrypoint([])
            .env(
                dict(
                    PYTHONPATH=str(ROOT / "src") + ":" + str(ROOT / "scripts"),
                    PYTHONUNBUFFERED="1",
                    MAX_JOBS="1",
                    HF_HOME="/history/cache/hf",
                    HF_HUB_OFFLINE="1",
                    TRANSFORMERS_OFFLINE="1",
                    HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                    HF_TOKEN_PATH="/tmp/prototype-no-token",
                    HF_TOKEN="",
                    HUGGINGFACE_HUB_TOKEN="",
                    PYTHONDONTWRITEBYTECODE="1",
                )
            )
        )
        for name in files:
            image = image.add_local_file(LOCAL_ROOT / name, str(ROOT / name))
        volume = modal.Volume.from_name(OUTPUT_VOLUME, create_if_missing=True)
        worker = defined.function(
            image=image,
            gpu="H100!",
            cpu=4,
            memory=65536,
            timeout=900,
            retries=0,
            max_containers=1,
            scaledown_window=2,
            include_source=False,
            serialized=False,
            volumes={
                "/data": volume,
                "/history": modal.Volume.from_name(
                    HISTORY_VOLUME, create_if_missing=False
                ).read_only(),
            },
        )(execute)
    defined.local_entrypoint()(modal_main)
    return defined


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CPU preflight only; no allocation")
    parser.add_argument("--inputs-file", required=True)
    print(json.dumps(preflight(parser.parse_args().inputs_file), indent=2))
elif __name__ == "modal_dflash_bracketed":
    app = define_modal_app()
