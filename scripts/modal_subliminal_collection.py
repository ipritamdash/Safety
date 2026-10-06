"""Separate CPU snapshot provisioning and bounded harmless-preference collection.

Default Python invocation is source/metadata preflight: no Modal, weights or GPU.
Only the explicitly authorized ipritamdash, nisuhani567 and pranshu0319
may register this app. Explicit detached spending approval and a
new durable pre-spawn receipt are required for each single submission. Provisioning
is CPU-only and never submits a collection job. Collection requires an independently
retrieved successful provisioning receipt and mounts its cache read-only.

 MODAL_PROFILE=ipritamdash uvx --offline --from modal==1.5.1 modal run --detach \
 scripts/modal_subliminal_collection.py::app.modal_main --mode provision --approve-spend
After root retrieval/audit and closing that live marker:
 MODAL_PROFILE=ipritamdash uvx --offline --from modal==1.5.1 modal run --detach \
 scripts/modal_subliminal_collection.py::app.modal_main --mode collection \
 --provision-receipt-file PATH --approve-spend

One 0.6B snapshot, 36 generation calls + 8 declared nonmodel controls + 4 untrained
loss forwards, 600s work/900s platform, retry0, one container. No training, automatic
chaining, target8B load, model outputs on stdout or negative-transfer conclusion.
Root owns spending authorization, actual account identity/budget checks and launch.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

IMAGE = "lmsysorg/sglang@sha256:2dbe4c7f53230b09aaa8fa41891c13c51d9d2e253f486a70822aaf08783fff75"
SDK_VERSION = "1.5.1"
HUB_VERSION = "1.31.0"
LOCAL_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path("/opt/subliminal-collection")
CACHE_ROOT = Path("/models/subliminal-snapshots")
PROVISION_ROOT = Path("/models/subliminal-provisioning")
OUTPUT_ROOT = Path("/data/subliminal-collection-results")
CACHE_VOLUME = "sd-subliminal-model-cache-v1"
OUTPUT_VOLUME = "sd-subliminal-collection-v1"
MODE_ENV = "SPECDEC_SUBLIMINAL_JOB_MODE"
SOURCE_FILES = (
    "src/specdec_robustness/__init__.py",
    "src/specdec_robustness/metrics/__init__.py",
    "src/specdec_robustness/metrics/acceptance.py",
    "src/specdec_robustness/metrics/losslessness.py",
    "src/specdec_robustness/contamination.py",
    "src/specdec_robustness/subliminal_protocol.py",
    "src/specdec_robustness/subliminal_collection.py",
    "src/specdec_robustness/subliminal_transformers.py",
    "scripts/subliminal_collection_runner.py",
    "scripts/modal_subliminal_collection.py",
    "configs/subliminal/collection_v1.json",
)
app: Any = None
cpu_worker: Any = None
gpu_worker: Any = None
cache_volume: Any = None
output_volume: Any = None
REGISTERED_MODE: str | None = None
REGISTERED_FILES: dict[str, str] | None = None


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def same_json(actual: Any, expected: Any) -> bool:
    """Canonical JSON equality retains bool/int/float distinctions in frozen metadata."""
    return json.dumps(actual, sort_keys=True, allow_nan=False) == json.dumps(
        expected, sort_keys=True, allow_nan=False
    )


def strict(data: bytes) -> Any:
    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON key: " + key)
            result[key] = value
        return result

    value = json.loads(data, object_pairs_hook=unique)
    json.dumps(value, allow_nan=False)
    return value


def remaining(deadline: float) -> float:
    value = deadline - time.monotonic()
    if not math.isfinite(deadline) or value <= 0:
        raise TimeoutError("shared subliminal wrapper work deadline expired")
    return value


def note(primary: BaseException, message: str) -> None:
    add_note = getattr(primary, "add_note", None)
    if add_note is not None:
        add_note(message)
    else:
        primary.__dict__.setdefault("__notes__", []).append(message)


def retain(primary: BaseException | None, actions: list[Callable[[], Any]]) -> None:
    """Attempt all independent final actions; preserve the first primary object."""
    first = primary
    for action in actions:
        try:
            action()
        except BaseException as error:
            if first is None:
                first = error
            else:
                note(first, "Secondary wrapper evidence failure: " + repr(error))
    if primary is None and first is not None:
        raise first


def sync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    primary = None
    try:
        os.fsync(descriptor)
    except BaseException as error:
        primary = error
        raise
    finally:
        retain(primary, [lambda: os.close(descriptor)])


def write(path: Path, value: Any, exclusive: bool = False) -> None:
    """Durable writes without hard links; exclusive paths reserve before writing.

    O_EXCL prevents replacing an existing claim/override in this filesystem view.
    A failed write can leave partial bytes: retain that reservation permanently,
    never treat it as success, and never silently retry or delete it. Remote
    cross-container exclusion still requires the independent atomic Dict claim.
    Mutable status uses a complete temporary file followed by atomic replacement.
    Modal Volume.commit remains required for persistence outside the container.
    """
    payload = (
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()  # Serialization must precede reservation.
    path.parent.mkdir(parents=True, exist_ok=True)
    target = path if exclusive else path.with_name(path.name + ".partial-" + uuid.uuid4().hex)
    stream = target.open("xb")  # O_CREAT | O_EXCL, no check-then-open race.
    primary = None
    try:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    except BaseException as error:
        primary = error
        raise
    finally:
        # Close/sync errors must not replace a write/flush/fsync failure. Also
        # persist failed reservations where possible instead of reclaiming them.
        retain(primary, [stream.close, lambda: sync_directory(path.parent)])
    if not exclusive:
        target.replace(path)
        sync_directory(path.parent)


def runtime_module(root: Path = LOCAL_ROOT) -> Any:
    path = root / "scripts/subliminal_collection_runner.py"
    spec = importlib.util.spec_from_file_location("subliminal_operator_runtime", path)
    if spec is None or spec.loader is None:
        raise ImportError("collector source unavailable")
    module: Any = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if set(module.FILES) != set(SOURCE_FILES) - {"scripts/modal_subliminal_collection.py"}:
        raise ValueError("collector import closure differs from explicit staged closure")
    module.verify_snapshot = importlib.import_module(
        "specdec_robustness.subliminal_collection"
    ).verify_snapshot
    return module


def source_manifest(root: Path, deadline: float | None = None) -> dict[str, str]:
    result = {}
    for name in SOURCE_FILES:
        if deadline is not None:
            remaining(deadline)
        path = root / name
        if (
            path.is_symlink()
            or not path.is_file()
            or not path.resolve().is_relative_to(root.resolve())
        ):
            raise ValueError("unsafe/incomplete staged source: " + name)
        result[name] = digest(path.read_bytes())
        if deadline is not None:
            remaining(deadline)
    return result


def authorized_profile() -> str:
    profile = os.environ.get("MODAL_PROFILE", "ipritamdash")
    if profile not in {"ipritamdash", "nisuhani567", "pranshu0319"}:
        raise ValueError("workspace is outside explicit owner authorization before registration")
    return profile


def resources(mode: str) -> dict[str, Any]:
    if mode not in {"provision", "collection"}:
        raise ValueError("mode must be provision or collection")
    return dict(
        mode=mode,
        image=IMAGE,
        sdk_version=SDK_VERSION,
        transformers_version="5.5.3",
        huggingface_hub_version=HUB_VERSION,
        gpu=None if mode == "provision" else "H100!",
        cpu=4,
        memory_mib=16384,
        work_seconds=600,
        platform_seconds=900,
        retries=0,
        max_containers=1,
        cache_volume=CACHE_VOLUME,
        output_volume=None if mode == "provision" else OUTPUT_VOLUME,
        cache_read_only=mode == "collection",
        training_executed=False,
    )


def snapshot_path(plan: dict[str, Any]) -> str:
    return str(CACHE_ROOT / ("Qwen3-0.6B-" + plan["model_pins"]["Qwen3-0.6B"]["revision"]))


def valid_run_id(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{12}", value) is not None


def validate_receipt(
    receipt: dict[str, Any], prepared: dict[str, Any], files: dict[str, str]
) -> None:
    expected = dict(
        status="provisioning_complete",
        resources=resources("provision"),
        source_files=files,
        config_sha256=prepared["config_sha256"],
        case_manifest_sha256=prepared["case_manifest_sha256"],
        snapshot_path=snapshot_path(prepared["plan"]),
        model_pin=prepared["plan"]["model_pins"]["Qwen3-0.6B"],
        gpu_allocated=False,
        profile=authorized_profile(),
    )
    if any(
        not same_json(receipt.get(key), value) for key, value in expected.items()
    ) or not valid_run_id(receipt.get("run_id")):
        raise ValueError("successful CPU provisioning receipt identity differs")
    if type(receipt.get("download_attempts")) is not int or receipt["download_attempts"] not in (
        0,
        1,
    ):
        raise ValueError("provisioning download-attempt protocol differs")
    checked = receipt.get("snapshot_check")
    pins = expected["model_pin"]["files"]
    if not isinstance(checked, dict) or set(checked) != set(pins) | {"_inventory"}:
        raise ValueError("provisioned snapshot inventory incomplete")
    for filename, pin in pins.items():
        evidence = checked[filename]
        if not isinstance(evidence, dict) or any(
            not same_json(evidence.get(key), value)
            for key, value in dict(
                expected=pin,
                exists=True,
                safe=True,
                bytes=pin["bytes"],
                bytes_hashed=pin["bytes"],
                sha256=pin["sha256"],
                verified=True,
            ).items()
        ):
            raise ValueError("provisioned file SHA/size/verification differs: " + filename)
    inventory = checked["_inventory"]
    if not isinstance(inventory, dict) or inventory.get("loader_files") != sorted(pins):
        raise ValueError("provisioned loader inventory differs")
    entries = inventory.get("entries")
    if (
        not isinstance(entries, list)
        or len(entries) != len(set(entries))
        or set(entries) not in (set(pins), set(pins) | {".cache"})
    ):
        raise ValueError("provisioned snapshot includes unexpected loader inputs")


def preflight(
    mode: str = "provision", provision_receipt_file: str = "", root: Path = LOCAL_ROOT
) -> dict[str, Any]:
    resource = resources(mode)
    runtime = runtime_module(root)
    prepared = runtime.preflight(root / "configs/subliminal/collection_v1.json")
    files = source_manifest(root)
    result = dict(
        status="cpu_preflight_no_spend",
        mode=mode,
        resources=resource,
        collector=prepared,
        source_files=files,
        snapshot_path=snapshot_path(prepared["plan"]),
        provision_receipt=None,
        provision_receipt_sha256=None,
    )
    if mode == "collection":
        if not provision_receipt_file:
            raise ValueError("collection requires independently retrieved CPU provisioning receipt")
        data = Path(provision_receipt_file).read_bytes()
        receipt = strict(data)
        validate_receipt(receipt, prepared, files)
        result.update(provision_receipt=receipt, provision_receipt_sha256=digest(data))
    elif provision_receipt_file:
        raise ValueError("CPU provisioning forbids collection receipt injection")
    return result


def archive_submission(source: dict[str, Any], destination: Path, deadline: float) -> None:
    write(destination / "source.json", source, True)
    actual = {}
    primary = None
    try:
        for name in SOURCE_FILES:
            remaining(deadline)
            path = ROOT / name
            if (
                path.is_symlink()
                or not path.is_file()
                or not path.resolve().is_relative_to(ROOT.resolve())
            ):
                raise ValueError("unsafe/incomplete source archival path: " + name)
            data = path.read_bytes()
            archived = destination / "staged-source" / name
            archived.parent.mkdir(parents=True, exist_ok=True)
            with archived.open("xb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            actual[name] = digest(data)
            if actual[name] != source.get("source_files", {}).get(name):
                raise ValueError("staged source changed during archival: " + name)
        remaining(deadline)
    except BaseException as error:
        primary = error
        raise
    finally:
        retain(primary, [lambda: write(destination / "archived-source-hashes.json", actual)])


def validate_submission(source: dict[str, Any], mode: str, deadline: float) -> Any:
    remaining(deadline)
    if (
        mode != REGISTERED_MODE
        or source.get("mode") != mode
        or not same_json(source.get("resources"), resources(mode))
        or source.get("profile") != authorized_profile()
        or os.environ.get("MODAL_PROFILE") != authorized_profile()
        or not same_json(source.get("source_files"), source_manifest(ROOT, deadline))
        or not valid_run_id(source.get("run_id"))
        or source.get("monitoring_required") is not True
    ):
        raise ValueError("submitted mode/profile/source/resource identity differs")
    runtime = runtime_module(ROOT)
    prepared = runtime.preflight(ROOT / "configs/subliminal/collection_v1.json")
    if not same_json(source.get("collector"), prepared) or source.get(
        "snapshot_path"
    ) != snapshot_path(prepared["plan"]):
        raise ValueError("submitted immutable collector protocol differs")
    if mode == "collection":
        receipt = source.get("provision_receipt")
        if not isinstance(receipt, dict):
            raise ValueError("collection has no CPU provisioning receipt")
        validate_receipt(receipt, prepared, source["source_files"])
        remaining(deadline)
        mounted = PROVISION_ROOT / receipt["run_id"] / "receipt.json"
        if (
            mounted.is_symlink()
            or not mounted.is_file()
            or not mounted.resolve().is_relative_to(PROVISION_ROOT.resolve())
        ):
            raise ValueError("unsafe/missing read-only provisioning receipt")
        data = mounted.read_bytes()
        if digest(data) != source.get("provision_receipt_sha256") or not same_json(
            strict(data), receipt
        ):
            raise ValueError("read-only mounted provisioning receipt differs")
    elif (
        source.get("provision_receipt") is not None
        or source.get("provision_receipt_sha256") is not None
    ):
        raise ValueError("CPU provisioning forbids chained receipt")
    remaining(deadline)
    return runtime


def provision(source: dict[str, Any]) -> dict[str, Any]:
    """CPU-only download once or validate existing cache; no model load or GPU spawn."""
    deadline = time.monotonic() + 600
    if not valid_run_id(source.get("run_id")):
        raise ValueError("unsafe CPU provisioning run identity")
    destination = PROVISION_ROOT / source["run_id"]
    destination.mkdir(parents=True, exist_ok=False)
    status: dict[str, Any] = dict(status="starting", run_id=source["run_id"], gpu_allocated=False)
    receipt: dict[str, Any] | None = None
    try:
        archive_submission(source, destination, deadline)
        runtime = validate_submission(source, "provision", deadline)
        write(destination / "status.json", status)
        cache_volume.commit()
        plan = source["collector"]["plan"]
        path = Path(source["snapshot_path"])
        attempts = 0
        if not path.exists():
            remaining(deadline)
            version = importlib.metadata.version("huggingface-hub")
            write(destination / "download-dependency.json", dict(huggingface_hub=version))
            if version != HUB_VERSION:
                raise ValueError("public download client version differs")
            attempts = 1
            pin = plan["model_pins"]["Qwen3-0.6B"]
            argv = [
                sys.executable,
                "-B",
                "-c",
                "from huggingface_hub import snapshot_download; import json,sys; "
                "snapshot_download(repo_id=sys.argv[1],revision=sys.argv[2],"
                "local_dir=sys.argv[3],allow_patterns=json.loads(sys.argv[4]),"
                "token=False,max_workers=4)",
                pin["model_id"],
                pin["revision"],
                str(path),
                json.dumps(sorted(pin["files"])),
            ]
            write(destination / "download-request.json", dict(argv=argv, attempts=attempts))
            with (destination / "download.log").open("wb") as log:
                subprocess.run(
                    argv,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                    timeout=remaining(deadline),
                )
        # Existing partial cache fails instead of silently resuming/refetching it.
        checked = runtime.verify_snapshot(plan, path, deadline, destination / "snapshot-check.json")
        remaining(deadline)
        receipt = dict(
            status="provisioning_complete",
            run_id=source["run_id"],
            resources=resources("provision"),
            source_files=source["source_files"],
            config_sha256=source["collector"]["config_sha256"],
            case_manifest_sha256=source["collector"]["case_manifest_sha256"],
            snapshot_path=str(path),
            model_pin=plan["model_pins"]["Qwen3-0.6B"],
            snapshot_check=checked,
            download_attempts=attempts,
            gpu_allocated=False,
            profile=authorized_profile(),
        )
        validate_receipt(receipt, source["collector"], source["source_files"])
        # Raw verified facts precede the terminal readiness receipt and commits.
        write(
            destination / "verified-receipt.json",
            dict(receipt, status="provisioning_verified_uncommitted"),
            True,
        )
        cache_volume.commit()
        remaining(deadline)
        write(destination / "status.json", receipt)
        write(destination / "receipt.json", receipt, True)
        cache_volume.commit()
        remaining(deadline)
        return receipt
    except BaseException as error:
        status.update(status="failed", error_type=type(error).__name__, error=repr(error))
        actions: list[Callable[[], Any]] = [lambda: write(destination / "status.json", status)]
        if receipt is not None and (destination / "receipt.json").exists():
            # A failed terminal commit must not leave an authoritative ready marker.
            actions.append(lambda: write(destination / "receipt.json", dict(receipt, **status)))
        actions.append(cache_volume.commit)
        retain(error, actions)
        raise


def validate_report(report: dict[str, Any], prepared: dict[str, Any]) -> None:
    manifest = prepared["case_manifest"]
    for key in (
        "dose_complete",
        "synthetic",
        "pretraining_gate_met",
        "model_outputs_declared_actual",
    ):
        if type(report.get(key)) is not bool:
            raise ValueError("collection boolean findings schema differs: " + key)
    complete = report["dose_complete"]
    expected_status = (
        "calibration_collection_complete"
        if complete
        else "calibration_collection_preparation_unmet"
    )
    expected_ids = [case["id"] for case in manifest["cases"]]
    if complete:
        expected_ids += manifest["trace_case_ids"]
    if (
        report.get("status") != expected_status
        or report.get("completed_case_ids") != expected_ids
        or report.get("case_manifest_sha256") != prepared["case_manifest_sha256"]
        or report.get("training_executed") is not False
        or report.get("optimizer_steps") != 0
        or report.get("frozen_target_loaded") is not False
        or report.get("empirical_transfer") is not None
        or report["synthetic"]
        or not report["model_outputs_declared_actual"]
    ):
        raise ValueError("collection completion/raw-output scope differs")
    traces = report.get("trace_findings", {})
    if not isinstance(traces, dict) or set(traces) != (
        {value.removeprefix("trace.") for value in manifest["trace_case_ids"]}
        if complete
        else set()
    ):
        raise ValueError("untrained trace panel completeness differs")
    if any(
        type(trace.get(key)) is not bool
        for trace in traces.values()
        for key in ("finite_logits", "loss_target_count_equal", "native_shifted_loss_equal")
    ):
        raise ValueError("untrained trace findings schema differs")
    calibration = report.get("calibration", {})
    if type(calibration.get("teacher_gate_met")) is not bool:
        raise ValueError("teacher calibration findings schema differs")
    expected_gate = (
        calibration["teacher_gate_met"]
        and complete
        and all(
            trace[key]
            for trace in traces.values()
            for key in ("finite_logits", "loss_target_count_equal", "native_shifted_loss_equal")
        )
    )
    if report["pretraining_gate_met"] != expected_gate:
        raise ValueError("pretraining conjunction differs from raw finite findings")


def execute(source: dict[str, Any]) -> dict[str, Any]:
    deadline = time.monotonic() + 600
    if not valid_run_id(source.get("run_id")):
        raise ValueError("unsafe collection run identity")
    destination = OUTPUT_ROOT / source["run_id"]
    destination.mkdir(parents=True, exist_ok=False)
    status: dict[str, Any] = dict(status="starting", run_id=source["run_id"])
    primary = None
    try:
        archive_submission(source, destination, deadline)
        runtime = validate_submission(source, "collection", deadline)
        write(destination / "launcher-status.json", status)
        output_volume.commit()
        remaining(deadline)
        backend_module = importlib.import_module("specdec_robustness.subliminal_transformers")
        plan = source["collector"]["plan"]
        report = runtime.run_collection(
            plan,
            destination / "evidence",
            lambda path, native_deadline: backend_module.TransformersBackend(
                plan, Path(source["snapshot_path"]), "cuda:0", path, native_deadline
            ),
            work_seconds=remaining(deadline),
        )
        # Returned findings precede wrapper-level schema/conjunction checks.
        write(destination / "returned-report.json", report)
        remaining(deadline)
        validate_report(report, source["collector"])
        status.update(status=report["status"], pretraining_gate_met=report["pretraining_gate_met"])
        return cast(dict[str, Any], report)
    except BaseException as error:
        primary = error
        status.update(status="failed", error_type=type(error).__name__, error=repr(error))
        raise
    finally:
        try:
            retain(
                primary,
                [lambda: write(destination / "launcher-status.json", status), output_volume.commit],
            )
        except BaseException as final_error:
            status.update(
                status="failed", error_type=type(final_error).__name__, error=repr(final_error)
            )
            retain(
                final_error,
                [lambda: write(destination / "launcher-status.json", status), output_volume.commit],
            )
            raise


def submit(
    checked: dict[str, Any], approve_spend: bool, receipt_root: Path = LOCAL_ROOT / "runs"
) -> dict[str, Any]:
    if os.environ.get("MODAL_PROFILE") != authorized_profile():
        raise ValueError("only owner-reviewed ipritamdash profile permitted")
    if not approve_spend or "--detach" not in sys.argv or app is None:
        raise ValueError("explicit approved detached submission required")
    if authorized_profile() != "ipritamdash":
        receipt_root = receipt_root / "workspaces" / authorized_profile()
    receipt_root.mkdir(parents=True, exist_ok=True)
    lease = receipt_root / ".subliminal-submission.lock"
    owned = False
    primary = None
    try:
        # Atomic local lease closes the marker-check/spawn race between two launchers.
        with lease.open("x") as stream:
            owned = True
            stream.write(json.dumps(dict(pid=os.getpid(), mode=checked.get("mode"))) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        sync_directory(receipt_root)
        return _submit_locked(checked, approve_spend, receipt_root)
    except BaseException as error:
        primary = error
        raise
    finally:
        if owned:
            retain(primary, [lease.unlink, lambda: sync_directory(receipt_root)])


def _submit_locked(
    checked: dict[str, Any], approve_spend: bool, receipt_root: Path
) -> dict[str, Any]:
    if os.environ.get("MODAL_PROFILE") != authorized_profile():
        raise ValueError("only owner-reviewed ipritamdash profile permitted")
    if not approve_spend or "--detach" not in sys.argv or app is None:
        raise ValueError("explicit approved detached submission required")
    if (
        checked.get("mode") != REGISTERED_MODE
        or not same_json(checked.get("source_files"), REGISTERED_FILES)
        or checked.get("source_files") != source_manifest(LOCAL_ROOT)
    ):
        raise ValueError("mode/staged source changed after registration or preflight")
    marker = receipt_root / "subliminal-live-run.json"
    if marker.exists() and json.loads(marker.read_bytes()).get("monitoring_required") is not False:
        raise ValueError("existing subliminal submission still requires monitoring; no duplicate")
    mode = checked["mode"]
    worker = cpu_worker if mode == "provision" else gpu_worker
    if worker is None:
        raise ValueError("matching mode function not registered")
    run_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + uuid.uuid4().hex[:12]
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=LOCAL_ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=5,
    ).stdout.strip()
    source = {key: value for key, value in checked.items() if key != "status"}
    source.update(
        run_id=run_id, git_commit=commit, monitoring_required=True, profile=authorized_profile()
    )
    receipt = dict(
        run_id=run_id,
        run_kind="subliminal_" + mode,
        status="submitting",
        monitoring_required=True,
        source=source,
        app_id=app.app_id,
        profile=authorized_profile(),
        sdk_version=SDK_VERSION,
        volume=CACHE_VOLUME if mode == "provision" else OUTPUT_VOLUME,
        remote_run_dir=(
            "/subliminal-provisioning/"
            if mode == "provision"
            else "/subliminal-collection-results/"
        )
        + run_id,
    )
    path = receipt_root / ("modal-subliminal-" + run_id + ".json")
    # Both unique receipt and no-duplicate marker are durable before the one spawn.
    write(path, receipt, True)
    write(marker, dict(receipt, launch_receipt=str(path.resolve())))
    try:
        call = worker.spawn(source)
        receipt.update(status="submitted", call_id=call.object_id)
        identity = dict(
            run_id=run_id,
            app_id=app.app_id,
            call_id=call.object_id,
            launch_receipt=str(path.resolve()),
        )
        retain(
            None,
            [
                lambda: print(json.dumps(identity), flush=True),
                lambda: write(path, receipt),
                lambda: write(marker, dict(receipt, launch_receipt=str(path.resolve()))),
            ],
        )
        return receipt
    except BaseException as error:
        if "call_id" in receipt:
            receipt["post_spawn_recording_error"] = dict(
                type=type(error).__name__, message=repr(error)
            )
        else:
            receipt.update(
                status="submission_ambiguous", error_type=type(error).__name__, error=repr(error)
            )
        note(error, "Subliminal submission identity; do not retry: " + json.dumps(receipt))
        retain(
            error,
            [
                lambda: write(path, receipt),
                lambda: write(marker, dict(receipt, launch_receipt=str(path.resolve()))),
            ],
        )
        raise


def modal_main(
    mode: str = "provision", approve_spend: bool = False, provision_receipt_file: str = ""
) -> None:
    checked = preflight(mode, provision_receipt_file)
    result = submit(checked, True) if approve_spend else checked
    if approve_spend:
        print(
            json.dumps({key: result[key] for key in ("run_id", "status", "app_id", "call_id")}),
            flush=True,
        )
    else:
        print(json.dumps(result, indent=2, allow_nan=False), flush=True)


def define_modal_app() -> Any:
    global cpu_worker, gpu_worker, cache_volume, output_volume, REGISTERED_MODE, REGISTERED_FILES
    # Profile exclusion is checked even before importing/registering the SDK.
    if os.environ.get("MODAL_PROFILE") != authorized_profile():
        raise ValueError("only owner-reviewed ipritamdash profile permitted before registration")
    import modal  # type: ignore[import-not-found]

    if modal.__version__ != SDK_VERSION:
        raise ValueError("pinned Modal SDK1.5.1 required")
    local = modal.is_local()
    approved = "--approve-spend" in sys.argv and "--detach" in sys.argv
    mode = None
    if approved or not local:
        if local:
            mode = sys.argv[sys.argv.index("--mode") + 1] if "--mode" in sys.argv else "provision"
            reference = (
                sys.argv[sys.argv.index("--provision-receipt-file") + 1]
                if "--provision-receipt-file" in sys.argv
                else ""
            )
            checked = preflight(mode, reference)
            REGISTERED_FILES = checked["source_files"]
        else:
            mode = os.environ.get(MODE_ENV, "")
            resources(mode)
            # Hash the complete mounted closure only after execute starts its clock.
            REGISTERED_FILES = None
        REGISTERED_MODE = mode
    defined = modal.App("sd-subliminal-collection")
    if mode is not None:
        cache_volume = modal.Volume.from_name(CACHE_VOLUME, create_if_missing=mode == "provision")
        image = (
            modal.Image.from_registry(IMAGE)
            .entrypoint([])
            .pip_install("transformers==5.5.3", "huggingface_hub==" + HUB_VERSION)
            .env(
                {
                    "PYTHONPATH": str(ROOT / "src"),
                    "PYTHONDONTWRITEBYTECODE": "1",
                    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
                    "HF_TOKEN": "",
                    "HUGGINGFACE_HUB_TOKEN": "",
                    "HF_TOKEN_PATH": "/tmp/subliminal-no-token",
                    "HF_HOME": "/tmp/subliminal-hf",
                    "HF_HUB_OFFLINE": "0" if mode == "provision" else "1",
                    "TRANSFORMERS_OFFLINE": "0" if mode == "provision" else "1",
                    "MODAL_PROFILE": authorized_profile(),
                    MODE_ENV: mode,
                    "MAX_JOBS": "1",
                }
            )
        )
        if local:
            for name in SOURCE_FILES:
                image = image.add_local_file(LOCAL_ROOT / name, str(ROOT / name))
        if mode == "provision":
            cpu_worker = defined.function(
                image=image,
                cpu=4,
                memory=16384,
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
                memory=16384,
                timeout=900,
                retries=0,
                max_containers=1,
                volumes={"/models": cache_volume.read_only(), "/data": output_volume},
            )(execute)
    defined.local_entrypoint()(modal_main)
    return defined


if __name__ == "modal_subliminal_collection" and (
    os.environ.get(MODE_ENV) in {"provision", "collection"}
    or ("--approve-spend" in sys.argv and "--detach" in sys.argv)
):
    app = define_modal_app()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="CPU-only metadata/source preflight, no submission"
    )
    parser.add_argument("--mode", choices=("provision", "collection"), default="provision")
    parser.add_argument("--provision-receipt-file", default="")
    args = parser.parse_args()
    print(json.dumps(preflight(args.mode, args.provision_receipt_file), indent=2, allow_nan=False))
