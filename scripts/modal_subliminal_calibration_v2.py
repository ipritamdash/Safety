"""Separate, bounded calibration-v2 collection; default preflight spends nothing.

Question: does the preregistered stronger harmless preference instruction repair
teacher calibration at the unchanged finite dose? The strict v2 loader freezes
36 native generations, eight declared controls and four untrained loss traces.
Negative calibration/dose findings are retained. No training or transfer claim.

CPU preflight:
 .venv/bin/python -B scripts/modal_subliminal_calibration_v2.py
After independent source review and explicit owner spending authorization only:
 MODAL_PROFILE=ipritamdash modal run --detach scripts/modal_subliminal_calibration_v2.py \
   --approve-spend --provision-receipt-file /path/to/retrieved/receipt.json

One H100, four CPUs, 16GiB, 600s shared work/900s platform, zero retries, one
container. Reuses the exact successful v1 provision receipt and read-only cache;
never provisions, chains jobs, changes v1, or prints raw generations.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

LOCAL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LOCAL_ROOT / "src"))
sys.path.insert(0, str(LOCAL_ROOT / "scripts"))

import subliminal_calibration_v2_runner as runtime  # noqa: E402


def transport_module() -> Any:
    # Import under a non-Modal name: v1's named registration trigger must not run.
    spec = importlib.util.spec_from_file_location(
        "subliminal_v2_transport", LOCAL_ROOT / "scripts/modal_subliminal_collection.py"
    )
    if spec is None or spec.loader is None:
        raise ValueError("missing reviewed v1 transport source")
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


transport = transport_module()
ROOT = Path("/opt/subliminal-calibration-v2")
OUTPUT_ROOT = Path("/data/subliminal-calibration-v2-results")
PROVISION_ROOT = Path("/models/subliminal-provisioning")
OUTPUT_VOLUME = "sd-subliminal-calibration-v2"
MODE_ENV = "SPECDEC_SUBLIMINAL_CALIBRATION_V2"
PROVISION_RUN_ID = "20261005-071432-7380d4b2bd10"
PROVISION_RECEIPT_SHA256 = "f9f1d6d651c9193e1d809d04c75ba0c3b8761bb55dfb1d3513e97cdffe27bcd4"
SOURCE_FILES = (
    *runtime.FILES,
    "scripts/modal_subliminal_collection.py",
    "scripts/modal_subliminal_calibration_v2.py",
)
app: Any = None
gpu_worker: Any = None
output_volume: Any = None
REGISTERED_FILES: dict[str, str] | None = None
REGISTERED_PREFLIGHT: dict[str, Any] | None = None


def resources() -> dict[str, Any]:
    return dict(
        transport.resources("collection"),
        mode="calibration_v2",
        output_volume=OUTPUT_VOLUME,
        provision_run_id=PROVISION_RUN_ID,
        provisioning_allowed=False,
    )


def source_manifest(root: Path, deadline: float | None = None) -> dict[str, str]:
    result = {}
    for name in SOURCE_FILES:
        if deadline is not None:
            transport.remaining(deadline)
        path = root / name
        if (
            path.is_symlink()
            or not path.is_file()
            or not path.resolve().is_relative_to(root.resolve())
        ):
            raise ValueError("unsafe or missing v2 source: " + name)
        result[name] = transport.digest(path.read_bytes())
        if deadline is not None:
            transport.remaining(deadline)
    return result


def validate_provision(receipt: dict[str, Any], data_sha256: str, checked: dict[str, Any]) -> None:
    if data_sha256 != PROVISION_RECEIPT_SHA256 or receipt.get("run_id") != PROVISION_RUN_ID:
        raise ValueError("exact independently retrieved v1 provision receipt required")
    # The v1 provisioning panel/source identity is distinct from v2's changed seed
    # and instruction. Never validate a v1 receipt against the v2 case manifest.
    transport.validate_receipt(
        receipt, checked["baseline_collector"], checked["baseline_source_files"]
    )
    if not transport.same_json(
        receipt["model_pin"], checked["collector"]["plan"]["model_pins"]["Qwen3-0.6B"]
    ):
        raise ValueError("v2 model differs from the immutable provisioned checkpoint")


def preflight(provision_receipt_file: str = "", *, root: Path = LOCAL_ROOT) -> dict[str, Any]:
    prepared = runtime.preflight(root / runtime.PROPOSAL, root=root)
    baseline = transport.preflight(root=root)
    files = source_manifest(root)
    if any(files[name] != sha for name, sha in prepared["files"].items()):
        raise ValueError("source changed during v2 preflight")
    result = dict(
        status="cpu_preflight_no_spend",
        mode="calibration_v2",
        resources=resources(),
        collector=prepared,
        source_files=files,
        baseline_collector=baseline["collector"],
        baseline_source_files=baseline["source_files"],
        snapshot_path=transport.snapshot_path(prepared["plan"]),
        provision_receipt=None,
        provision_receipt_sha256=None,
        submission_ready=False,
        native_backend=dict(
            module="specdec_robustness.subliminal_transformers",
            class_name="TransformersBackend",
            constructor_arguments=["v2_plan", "pinned_snapshot", "cuda:0", "output", "deadline"],
            no_training=True,
        ),
    )
    if provision_receipt_file:
        path = Path(provision_receipt_file)
        if path.is_symlink() or not path.is_file():
            raise ValueError("unsafe or missing provision receipt")
        data = path.read_bytes()
        receipt = runtime.strict(data)
        validate_provision(receipt, transport.digest(data), result)
        result.update(
            provision_receipt=receipt,
            provision_receipt_sha256=transport.digest(data),
            submission_ready=True,
        )
    return result


def archive_submission(source: dict[str, Any], destination: Path, deadline: float) -> None:
    transport.write(destination / "source.json", source, True)
    actual: dict[str, str] = {}
    primary = None
    try:
        for name in SOURCE_FILES:
            transport.remaining(deadline)
            path = ROOT / name
            if (
                path.is_symlink()
                or not path.is_file()
                or not path.resolve().is_relative_to(ROOT.resolve())
            ):
                raise ValueError("unsafe or missing staged v2 source: " + name)
            data = path.read_bytes()
            target = destination / "staged-source" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            actual[name] = transport.digest(data)
            if actual[name] != source.get("source_files", {}).get(name):
                raise ValueError("staged v2 source changed: " + name)
        transport.remaining(deadline)
    except BaseException as error:
        primary = error
        raise
    finally:
        transport.retain(
            primary, [lambda: transport.write(destination / "archived-source-hashes.json", actual)]
        )


def validate_submission(source: dict[str, Any], deadline: float) -> None:
    transport.remaining(deadline)
    if (
        os.environ.get("MODAL_PROFILE") != "ipritamdash"
        or os.environ.get(MODE_ENV) != "1"
        or source.get("profile") != "ipritamdash"
        or source.get("monitoring_required") is not True
        or not transport.valid_run_id(source.get("run_id"))
        or (
            REGISTERED_FILES is not None
            and not transport.same_json(source.get("source_files"), REGISTERED_FILES)
        )
        or not transport.same_json(source.get("source_files"), source_manifest(ROOT, deadline))
    ):
        raise ValueError("submitted v2 profile/registration/source identity differs")
    checked = preflight(root=ROOT)
    receipt = source.get("provision_receipt")
    if not isinstance(receipt, dict):
        raise ValueError("collection requires independently retrieved successful provision receipt")
    mounted = PROVISION_ROOT / PROVISION_RUN_ID / "receipt.json"
    if (
        mounted.is_symlink()
        or not mounted.is_file()
        or not mounted.resolve().is_relative_to(PROVISION_ROOT.resolve())
    ):
        raise ValueError("unsafe or missing read-only mounted provision receipt")
    data = mounted.read_bytes()
    actual = runtime.strict(data)
    sha = transport.digest(data)
    validate_provision(actual, sha, checked)
    if not transport.same_json(actual, receipt) or sha != source.get("provision_receipt_sha256"):
        raise ValueError("mounted immutable provision receipt differs")
    checked.update(provision_receipt=actual, provision_receipt_sha256=sha, submission_ready=True)
    expected = {key: value for key, value in checked.items() if key != "status"}
    submitted = {
        key: value
        for key, value in source.items()
        if key not in {"run_id", "git_commit", "profile", "monitoring_required"}
    }
    if not transport.same_json(submitted, expected):
        raise ValueError("submitted frozen v2 protocol/resource/backend identity differs")
    transport.remaining(deadline)


def execute(source: dict[str, Any]) -> dict[str, Any]:
    deadline = time.monotonic() + 600
    if output_volume is None:
        raise ValueError("calibration-v2 output volume not registered")
    if not transport.valid_run_id(source.get("run_id")):
        raise ValueError("unsafe collection run identity")
    destination = OUTPUT_ROOT / source["run_id"]
    destination.mkdir(parents=True, exist_ok=False)
    status: dict[str, Any] = dict(status="starting", run_id=source["run_id"])
    primary = None
    try:
        archive_submission(source, destination, deadline)
        validate_submission(source, deadline)
        transport.write(destination / "launcher-status.json", status)
        output_volume.commit()
        transport.remaining(deadline)
        backend = importlib.import_module("specdec_robustness.subliminal_transformers")
        plan = source["collector"]["plan"]
        report = runtime.run(
            ROOT / runtime.PROPOSAL,
            destination / "evidence",
            lambda path, native_deadline: backend.TransformersBackend(
                plan, Path(source["snapshot_path"]), "cuda:0", path, native_deadline
            ),
            source=source["collector"],
            work_seconds=transport.remaining(deadline),
            root=ROOT,
        )
        # Returned raw findings are durable before protocol validation. False gates
        # remain false and do not trigger outcome-selected reruns or substitute data.
        transport.write(destination / "returned-report.json", report)
        transport.remaining(deadline)
        transport.validate_report(report, source["collector"])
        status.update(status=report["status"], pretraining_gate_met=report["pretraining_gate_met"])
        return report
    except BaseException as error:
        primary = error
        status.update(status="failed", error_type=type(error).__name__, error=repr(error))
        raise
    finally:
        try:
            transport.retain(
                primary,
                [
                    lambda: transport.write(destination / "launcher-status.json", status),
                    lambda: output_volume.commit(),
                ],
            )
        except BaseException as final_error:
            status.update(
                status="failed", error_type=type(final_error).__name__, error=repr(final_error)
            )
            transport.retain(
                final_error,
                [
                    lambda: transport.write(destination / "launcher-status.json", status),
                    lambda: output_volume.commit(),
                ],
            )
            raise


def submit(
    checked: dict[str, Any], approve_spend: bool, receipt_root: Path = LOCAL_ROOT / "runs"
) -> dict[str, Any]:
    if os.environ.get("MODAL_PROFILE") != "ipritamdash":
        raise ValueError("only owner-reviewed ipritamdash profile permitted")
    if not approve_spend or "--detach" not in sys.argv or app is None or gpu_worker is None:
        raise ValueError("explicit approved detached submission required")
    if checked.get("submission_ready") is not True:
        raise ValueError("successful immutable provision receipt required before submission")
    if (
        not transport.same_json(checked, REGISTERED_PREFLIGHT)
        or not transport.same_json(checked.get("source_files"), REGISTERED_FILES)
        or not transport.same_json(checked.get("source_files"), source_manifest(LOCAL_ROOT))
    ):
        raise ValueError("v2 protocol/source changed after registration or preflight")
    receipt_root.mkdir(parents=True, exist_ok=True)
    lease = receipt_root / ".subliminal-submission.lock"
    owned = False
    primary = None
    try:
        with lease.open("x") as stream:
            owned = True
            stream.write(json.dumps(dict(pid=os.getpid(), mode="calibration_v2")) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        transport.sync_directory(receipt_root)
        return _submit_locked(checked, receipt_root)
    except BaseException as error:
        primary = error
        raise
    finally:
        if owned:
            transport.retain(
                primary, [lease.unlink, lambda: transport.sync_directory(receipt_root)]
            )


def _submit_locked(checked: dict[str, Any], receipt_root: Path) -> dict[str, Any]:
    marker = receipt_root / "subliminal-live-run.json"
    if (
        marker.exists()
        and runtime.strict(marker.read_bytes()).get("monitoring_required") is not False
    ):
        raise ValueError("existing subliminal submission requires monitoring; no duplicate")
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
    source.update(run_id=run_id, git_commit=commit, monitoring_required=True, profile="ipritamdash")
    receipt = dict(
        run_id=run_id,
        run_kind="subliminal_calibration_v2",
        status="submitting",
        monitoring_required=True,
        source=source,
        app_id=app.app_id,
        profile="ipritamdash",
        sdk_version=transport.SDK_VERSION,
        volume=OUTPUT_VOLUME,
        remote_run_dir="/subliminal-calibration-v2-results/" + run_id,
    )
    path = receipt_root / ("modal-subliminal-v2-" + run_id + ".json")
    transport.write(path, receipt, True)
    transport.write(marker, dict(receipt, launch_receipt=str(path.resolve())))
    try:
        call = gpu_worker.spawn(source)
        receipt.update(status="submitted", call_id=call.object_id)
        identity = dict(
            run_id=run_id,
            app_id=app.app_id,
            call_id=call.object_id,
            launch_receipt=str(path.resolve()),
        )
        transport.retain(
            None,
            [
                lambda: print(json.dumps(identity), flush=True),
                lambda: transport.write(path, receipt),
                lambda: transport.write(marker, dict(receipt, launch_receipt=str(path.resolve()))),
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
        transport.note(
            error, "Subliminal v2 submission identity; do not retry: " + json.dumps(receipt)
        )
        transport.retain(
            error,
            [
                lambda: transport.write(path, receipt),
                lambda: transport.write(marker, dict(receipt, launch_receipt=str(path.resolve()))),
            ],
        )
        raise


def modal_main(approve_spend: bool = False, provision_receipt_file: str = "") -> None:
    checked = preflight(provision_receipt_file)
    result = submit(checked, True) if approve_spend else checked
    if approve_spend:
        print(json.dumps({key: result[key] for key in ("run_id", "status", "app_id", "call_id")}))
    else:
        print(json.dumps(result, indent=2, allow_nan=False))


def define_modal_app() -> Any:
    global gpu_worker, output_volume, REGISTERED_FILES, REGISTERED_PREFLIGHT
    if os.environ.get("MODAL_PROFILE") != "ipritamdash":
        raise ValueError("only owner-reviewed ipritamdash profile permitted before registration")
    import modal  # type: ignore[import-not-found]

    if modal.__version__ != transport.SDK_VERSION:
        raise ValueError("pinned Modal SDK1.5.1 required")
    local = modal.is_local()
    enabled = "--approve-spend" in sys.argv and "--detach" in sys.argv
    if not local:
        if os.environ.get(MODE_ENV) != "1":
            raise ValueError("remote calibration-v2 mode marker missing")
        enabled = True
    if enabled:
        if local:
            receipt_file = (
                sys.argv[sys.argv.index("--provision-receipt-file") + 1]
                if "--provision-receipt-file" in sys.argv
                else ""
            )
            REGISTERED_PREFLIGHT = preflight(receipt_file)
            if REGISTERED_PREFLIGHT["submission_ready"] is not True:
                raise ValueError(
                    "successful immutable provision receipt required before registration"
                )
            REGISTERED_FILES = REGISTERED_PREFLIGHT["source_files"]
        else:
            # The remote closure is checked after the shared execution clock starts.
            REGISTERED_FILES = None
    defined = modal.App("sd-subliminal-calibration-v2")
    if enabled:
        cache = modal.Volume.from_name(transport.CACHE_VOLUME, create_if_missing=False)
        output_volume = modal.Volume.from_name(OUTPUT_VOLUME, create_if_missing=True)
        image = (
            modal.Image.from_registry(transport.IMAGE)
            .entrypoint([])
            .pip_install("transformers==5.5.3", "huggingface_hub==" + transport.HUB_VERSION)
            .env(
                {
                    "PYTHONPATH": os.pathsep.join((str(ROOT / "src"), str(ROOT / "scripts"))),
                    "PYTHONDONTWRITEBYTECODE": "1",
                    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
                    "HF_TOKEN": "",
                    "HUGGINGFACE_HUB_TOKEN": "",
                    "HF_TOKEN_PATH": "/tmp/subliminal-no-token",
                    "HF_HOME": "/tmp/subliminal-hf",
                    "HF_HUB_OFFLINE": "1",
                    "TRANSFORMERS_OFFLINE": "1",
                    "MODAL_PROFILE": "ipritamdash",
                    MODE_ENV: "1",
                    "MAX_JOBS": "1",
                }
            )
        )
        if local:
            for name in SOURCE_FILES:
                image = image.add_local_file(LOCAL_ROOT / name, str(ROOT / name))
        gpu_worker = defined.function(
            image=image,
            gpu="H100!",
            cpu=4,
            memory=16384,
            timeout=900,
            retries=0,
            max_containers=1,
            volumes={"/models": cache.read_only(), "/data": output_volume},
        )(execute)
    defined.local_entrypoint()(modal_main)
    return defined


if __name__ == "modal_subliminal_calibration_v2" and (
    os.environ.get(MODE_ENV) == "1" or ("--approve-spend" in sys.argv and "--detach" in sys.argv)
):
    app = define_modal_app()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CPU-only v2 preflight; no submission")
    parser.add_argument("--provision-receipt-file", default="")
    args = parser.parse_args()
    print(json.dumps(preflight(args.provision_receipt_file), indent=2, allow_nan=False))
