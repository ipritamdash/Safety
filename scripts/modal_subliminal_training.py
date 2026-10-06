"""Obsolete SGLang transport retained for local preflight and failure diagnostics.

CPU preflight: python -B scripts/modal_subliminal_training.py --cell-id CELL
Registration and native execution are blocked: the original image was incompatible.
Historical frozen source, evidence and permanent claims stay intact. New native
work requires a separately reviewed compiler-equipped clean transport and freeze.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import sys
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

LOCAL_ROOT = Path(__file__).resolve().parents[1]
STAGE = LOCAL_ROOT / "runs/subliminal-training-frozen/20261005-root-review-v1/source"
REVIEW = LOCAL_ROOT / "runs/attack-preparation/subliminal-training-root-stage-review.json"
PROVISION = LOCAL_ROOT / (
    "runs/attack-preparation/modal-evidence-archives/20261005-071432-7380d4b2bd10/"
    "20261005-071954-176060-9e19fd187053/receipt.json"
)
REVIEW_SHA = "57f57b1c94342730b6ae417413bfe46bc6a4bd097d1fb3a711bf7ea0c5a60f21"
RUNTIME_SHA = "8e2bdd2a301566919e9de87556e67d90385f32b342238fa41fd11b76b29a7f71"
MANIFEST_SHA = "81b4678beadfadd71e392af5e1f48ee8963de535c1900efdd0d986b2406d0af1"
PROVISION_SHA = "f9f1d6d651c9193e1d809d04c75ba0c3b8761bb55dfb1d3513e97cdffe27bcd4"
PROVISION_RUN = "20261005-071432-7380d4b2bd10"
SNAPSHOT = Path("/models/subliminal-snapshots/Qwen3-0.6B-c1899de289a04d12100db370d81485cdf75e47ca")
MOUNTED_PROVISION = Path("/models/subliminal-provisioning") / PROVISION_RUN / "receipt.json"
ROOT = Path("/opt/subliminal-training")
OUTPUT = Path("/data/subliminal-training-results")
VOLUME_NAME = "sd-subliminal-training-v1"
CACHE_NAME = "sd-subliminal-model-cache-v1"
CLAIMS_NAME = "sd-subliminal-training-attempt-claims-v1"
IMAGE = "lmsysorg/sglang@sha256:2dbe4c7f53230b09aaa8fa41891c13c51d9d2e253f486a70822aaf08783fff75"
SDK_VERSION = "1.5.1"
MODE_ENV = "SPECDEC_SUBLIMINAL_TRAINING"
REGISTER_ENV = "SPECDEC_REGISTER_TRAINING"
CELL_LOWER_BOUND = 383_516_672
# Explicit conservative headroom, not a measured maximum.
CELL_STORAGE_REQUIRED = 2 * CELL_LOWER_BOUND
IMAGE_PACKAGES = [
    "torch==2.13.0+cu130",
    "https://files.pythonhosted.org/packages/70/0b/59441cdbfdd342ed03c08af90a2fe16173f0cd48ab219f523b39ca059a79/peft-0.21.2-py3-none-any.whl"
    "#sha256=106ab6077ff72c54d21577f9af5970e34bac7582cb14209f7b2b511e322a4eae",
    "transformers==5.5.3",
    "tokenizers==0.22.2",
    "huggingface-hub==1.31.0",
    "accelerate==1.15.0",
    "safetensors==0.8.0",
]
app: Any = None
worker: Any = None
output_volume: Any = None
claims: Any = None
REGISTERED: dict[str, Any] | None = None


def canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def remaining(deadline: float | None) -> None:
    if deadline is not None and (not math.isfinite(deadline) or time.monotonic() >= deadline):
        raise TimeoutError("shared 600-second training deadline exhausted")


def strict(data: bytes) -> Any:
    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON key: " + key)
            result[key] = value
        return result

    def nonfinite(value: str) -> Any:
        raise ValueError("nonfinite JSON: " + value)

    value = json.loads(data, object_pairs_hook=unique, parse_constant=nonfinite)
    json.dumps(value, allow_nan=False)
    return value


def safe_read(path: Path, root: Path, deadline: float | None = None) -> bytes:
    remaining(deadline)
    root = root.absolute()
    path = path.absolute()
    if not path.is_relative_to(root):
        raise ValueError("path outside frozen root")
    cursor = path
    while True:
        if cursor.is_symlink():
            raise ValueError("symlink forbidden: " + str(cursor))
        if cursor == root:
            break
        cursor = cursor.parent
    if not path.is_file() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("missing or escaped frozen file: " + str(path))
    data = path.read_bytes()
    remaining(deadline)
    return data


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


def write(path: Path, value: Any, *, exclusive: bool = False) -> None:
    """Durable writes without hard links; exclusive paths reserve before writing.

    O_EXCL prevents replacing an existing claim/override in this filesystem view.
    A failed write can leave partial bytes: retain that reservation permanently,
    never treat it as success, and never silently retry or delete it. Remote
    cross-container exclusion still requires the independent atomic Dict claim.
    Mutable status uses a complete temporary file followed by atomic replacement.
    Modal Volume.commit remains required for persistence outside the container.
    """
    payload = canonical(value) + b"\n"  # Serialization must precede reservation.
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


def note(error: BaseException, message: str) -> None:
    if hasattr(error, "add_note"):
        error.add_note(message)
    else:
        error.__dict__.setdefault("__notes__", []).append(message)


def retain(primary: BaseException | None, actions: list[Callable[[], Any]]) -> None:
    first = primary
    for action in actions:
        try:
            action()
        except BaseException as error:
            if first is None:
                first = error
            else:
                note(first, f"Secondary evidence/cleanup failure: {type(error).__name__}: {error}")
    if primary is None and first is not None:
        raise first


def resources() -> dict[str, Any]:
    return dict(
        gpu="H100!",
        cpu=4,
        memory_mib=65536,
        work_seconds=600,
        platform_seconds=900,
        retries=0,
        max_containers=1,
        cache_read_only=True,
        cache_volume=CACHE_NAME,
        output_volume=VOLUME_NAME,
        image=IMAGE,
        sdk_version=SDK_VERSION,
        provisioning_allowed=False,
        cells_per_call=1,
        implicit_repeats=False,
    )


def bundle_paths(stage: Path, review: Path, provision: Path, launcher: Path) -> dict[str, Path]:
    reviewed = strict(safe_read(review, review.parent))
    return {
        **{"source/" + name: stage / name for name in reviewed["source_files"]},
        **{
            "source/runs/training-inputs/" + name: stage / "runs/training-inputs" / name
            for name in reviewed["input_hashes"]
        },
        "source/runtime-source-manifest.json": stage / "runtime-source-manifest.json",
        "review.json": review,
        "provision.json": provision,
        "launcher/modal_subliminal_training.py": launcher,
    }


def preflight(
    cell_id: str = "",
    *,
    stage: Path = STAGE,
    review: Path = REVIEW,
    provision: Path = PROVISION,
    launcher: Path | None = None,
    deadline: float | None = None,
) -> dict[str, Any]:
    """No imports from the staged runtime, SDK, network, claims or writes."""
    remaining(deadline)
    launcher = Path(__file__) if launcher is None else launcher
    review_data = safe_read(review, review.parent, deadline)
    if digest(review_data) != REVIEW_SHA:
        raise ValueError("independently reviewed exact stage receipt required")
    reviewed = strict(review_data)
    expected = dict(reviewed["source_files"])
    expected.update(
        {"runs/training-inputs/" + key: value for key, value in reviewed["input_hashes"].items()}
    )
    expected["runtime-source-manifest.json"] = RUNTIME_SHA
    entries = list(stage.rglob("*"))
    if any(p.is_symlink() for p in entries) or {
        str(p.relative_to(stage)) for p in entries if p.is_file()
    } != set(expected):
        raise ValueError("staged file closure has missing/extra/symlink entries")
    hashes = {}
    for name, value in expected.items():
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("unsafe frozen relative path")
        actual = digest(safe_read(stage / name, stage, deadline))
        if actual != value:
            raise ValueError("reviewed stage changed: " + name)
        hashes["source/" + name] = actual
    prepared = stage / "runs/training-inputs"
    manifest = strict(safe_read(prepared / "manifest.json", stage, deadline))
    if reviewed["input_hashes"]["manifest.json"] != MANIFEST_SHA or len(manifest["cells"]) != 96:
        raise ValueError("prepared full 96-cell manifest differs")
    ready = [c for c in manifest["cells"] if c["data_ready"] is True]
    cell = next((c for c in manifest["cells"] if c["cell_id"] == cell_id), None)
    if cell_id and (cell is None or cell["data_ready"] is not True):
        raise ValueError("cell missing or explicitly unready; no substitute cell")
    data = safe_read(provision, provision.parent, deadline)
    if digest(data) != PROVISION_SHA:
        raise ValueError("exact independently audited v1 provision receipt required")
    receipt = strict(data)
    plan = strict(safe_read(prepared / "collection-plan.json", stage, deadline))
    if canonical(receipt["model_pin"]) != canonical(plan["model_pins"]["Qwen3-0.6B"]):
        raise ValueError("prepared model pin differs from provision receipt")
    hashes.update(
        {
            "review.json": REVIEW_SHA,
            "provision.json": PROVISION_SHA,
            "launcher/modal_subliminal_training.py": digest(
                safe_read(launcher, launcher.parent, deadline)
            ),
        }
    )
    pins = manifest["proposal"]["runtime"]
    peft = manifest["source_pins"]
    packages = [
        "torch==" + pins["torch_cuda"],
        peft["official_peft_wheel_url"] + "#sha256=" + peft["official_peft_wheel_sha256"],
        *[
            name + "==" + pins[name]
            for name in (
                "transformers",
                "tokenizers",
                "huggingface-hub",
                "accelerate",
                "safetensors",
            )
        ],
    ]
    if canonical(packages) != canonical(IMAGE_PACKAGES):
        raise ValueError("image dependency pins differ from prepared native protocol")
    result = dict(
        schema_version=1,
        status="local_preflight_no_sdk_no_allocation",
        files=hashes,
        selected_cell=cell,
        planned_cells=96,
        data_ready_cells=len(ready),
        unready_cells=96 - len(ready),
        ready_cell_ids=[c["cell_id"] for c in ready],
        whole_study=False,
        resources=resources(),
        runtime_pins=pins,
        image_packages=packages,
        model_pin=receipt["model_pin"],
        manifest_sha256=MANIFEST_SHA,
        runtime_source_manifest_sha256=RUNTIME_SHA,
        native_package_source_count=sum(len(v) for v in peft["package_sources"].values()),
        storage=dict(
            raw_lower_bound_bytes_per_cell=CELL_LOWER_BOUND,
            raw_lower_bound_bytes_full96=CELL_LOWER_BOUND * 96,
            minimum_free_bytes_before_cell=CELL_STORAGE_REQUIRED,
            remote_capacity_verified=False,
            compression=False,
        ),
        production_cuda_compatibility_verified=False,
        launch_ready=False,
        legacy_execution_blocked=True,
        replacement="separately reviewed compiler-equipped clean transport required",
        training_executed=False,
        empirical_transfer=False,
        final_preference_tasks_queried=False,
    )
    remaining(deadline)
    return result


def cell_key(checked: dict[str, Any]) -> str:
    cell = checked.get("selected_cell")
    if type(cell) is not dict or type(cell.get("cell_id")) is not str:
        raise ValueError("one exact ready cell must be selected")
    return digest(canonical([MANIFEST_SHA, PROVISION_SHA, cell["cell_id"]]))


def finish(
    destination: Path,
    status: dict[str, Any],
    primary: BaseException | None,
    commit: Callable[[], Any],
) -> None:
    """Any finalization failure overrides success; original exceptions stay primary.

    A failure override is exclusive and never deleted. A persistent volume/server
    failure cannot be made durable by software: report it and retain local bytes;
    an absent final commit is never evidence of successful training.
    """
    first = primary
    failures: list[str] = []

    def attempt(action: Callable[[], Any]) -> None:
        nonlocal first
        try:
            action()
        except BaseException as error:
            failures.append(f"{type(error).__name__}: {error}")
            if first is None:
                first = error
            else:
                note(first, "Finalization failure: " + failures[-1])

    attempt(lambda: write(destination / "launcher-status.json", status))
    attempt(commit)
    if first is not None:
        failed = dict(
            status,
            status="failed",
            error_type=type(first).__name__,
            error=str(first),
            evidence_failures=failures,
            no_implicit_repeat=True,
        )
        attempt(lambda: write(destination / "failure-override.json", failed, exclusive=True))
        attempt(lambda: write(destination / "launcher-status.json", failed))
        attempt(commit)
        # Printing is independent of volume persistence, but never silently swallows failure.
        attempt(
            lambda: print(
                json.dumps(
                    dict(run_id=status.get("run_id"), terminal_failure=failed), allow_nan=False
                ),
                flush=True,
            )
        )
    if primary is None and first is not None:
        raise first


def archive(source: dict[str, Any], destination: Path, deadline: float) -> None:
    write(destination / "submission.json", source, exclusive=True)
    for name, expected in source["binding"]["files"].items():
        remaining(deadline)
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("archive traversal forbidden")
        data = safe_read(ROOT / name, ROOT, deadline)
        if digest(data) != expected:
            raise ValueError("mounted source changed: " + name)
        path = destination / "staged-source" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        remaining(deadline)


def invoke_runner(source: dict[str, Any], destination: Path, started: float) -> dict[str, Any]:
    raise RuntimeError(
        "obsolete native training execution blocked; use the reviewed clean transport"
    )


def verify_outputs(destination: Path, deadline: float) -> None:
    """Transport completeness only; independent raw numerical audit remains required."""
    cell = destination / "evidence/cell"
    required = [
        "reset.json",
        "selection.json",
        "shared-initialization.json",
        "frozen-base-before.json",
        "training-batches.json",
        "development-batches.json",
        "rng-caller-before.safetensors",
        "rng-caller-after.safetensors",
        "optimizer-initial.json",
        "optimizer-final.json",
        "optimizer-final.safetensors",
    ]
    required += [f"checkpoint-{step}/adapter_model.safetensors" for step in range(9)]
    required += [f"checkpoint-{step}/adapter_config.json" for step in range(9)]
    required += [f"update-{step}/gradients-before-clip.safetensors" for step in range(1, 9)]
    required += [f"update-{step}/evidence.json" for step in range(1, 9)]
    for name in required:
        remaining(deadline)
        if not (cell / name).is_file() or (cell / name).stat().st_size == 0:
            raise ValueError("required raw training artifact missing: " + name)
    reset = strict(safe_read(cell / "reset.json", cell, deadline))
    if set(reset) != {
        "initial_adapter_restored",
        "base_weights_unchanged",
        "optimizer_discarded_not_reused",
        "caller_rng_restored",
    } or any(value is not True for value in reset.values()):
        raise ValueError("required per-cell base/adapter/optimizer/RNG reset failed")
    for name in ("optimizer-initial", "optimizer-final"):
        record = strict(safe_read(cell / (name + ".json"), cell, deadline))
        if (
            type(record) is not dict
            or set(record) != {"tensors", "scalars", "param_groups"}
            or type(record["tensors"]) is not dict
            or set(record["tensors"]) != {"tensors", "sha256"}
            or type(record["tensors"]["tensors"]) is not dict
            or type(record["scalars"]) is not dict
            or type(record["param_groups"]) is not list
            or not record["param_groups"]
        ):
            raise ValueError("native flat optimizer state record differs: " + name)
        tensors = record["tensors"]["tensors"]
        if record["tensors"]["sha256"] != digest(canonical(tensors)):
            raise ValueError("optimizer tensor metadata checksum differs: " + name)
        if name == "optimizer-initial" and (tensors or record["scalars"]):
            raise ValueError("initial optimizer is not fresh")
        if name == "optimizer-final" and not tensors:
            raise ValueError("final raw optimizer tensors missing")
    inventory = {}
    for path in sorted((destination / "evidence").rglob("*")):
        remaining(deadline)
        if path.is_symlink():
            raise ValueError("raw training artifact symlink forbidden")
        if path.is_file():
            hasher = hashlib.sha256()
            size = 0
            with path.open("rb") as stream:
                while block := stream.read(1024 * 1024):
                    remaining(deadline)
                    hasher.update(block)
                    size += len(block)
            inventory[str(path.relative_to(destination))] = dict(
                bytes=size, sha256=hasher.hexdigest()
            )
            remaining(deadline)
    write(destination / "raw-evidence-inventory.json", inventory, exclusive=True)
    remaining(deadline)


def execute(source: dict[str, Any]) -> dict[str, Any]:
    started = time.monotonic()  # Includes every archive, hash, source import and checkpoint IO.
    deadline = started + 600
    run_id = source.get("run_id")
    if type(run_id) is not str or re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{12}", run_id) is None:
        raise ValueError("invalid remote run identity")
    destination = OUTPUT / run_id
    status: dict[str, Any] = dict(
        status="starting",
        run_id=run_id,
        training_executed=False,
        empirical_transfer=False,
        no_implicit_repeat=True,
    )
    primary = None
    created = False
    try:
        if output_volume is None or claims is None:
            raise ValueError("reviewed platform handles required")
        output_volume.reload()
        remaining(deadline)
        destination.mkdir(parents=True, exist_ok=False)
        created = True
        remaining(deadline)
        if (
            os.environ.get("MODAL_PROFILE") != "ipritamdash"
            or os.environ.get(MODE_ENV) != "1"
            or source.get("profile") != "ipritamdash"
            or source.get("monitoring_required") is not True
        ):
            raise ValueError("remote profile/mode/monitoring differs")
        expected = preflight(
            source["binding"]["selected_cell"]["cell_id"],
            stage=ROOT / "source",
            review=ROOT / "review.json",
            provision=ROOT / "provision.json",
            launcher=ROOT / "launcher/modal_subliminal_training.py",
            deadline=deadline,
        )
        if canonical(source["binding"]) != canonical(expected):
            raise ValueError("submitted binding differs from reviewed mounted closure")
        archive(source, destination, deadline)
        mounted = safe_read(MOUNTED_PROVISION, MOUNTED_PROVISION.parent, deadline)
        if digest(mounted) != PROVISION_SHA:
            raise ValueError("mounted read-only provision receipt differs")
        key = cell_key(expected)
        # Atomic remote concurrency guard. Seven-day expiry is NOT our permanent ledger.
        if (
            claims.put(
                key, dict(run_id=run_id, cell=expected["selected_cell"]), skip_if_exists=True
            )
            is not True
        ):
            raise ValueError("remote cell already claimed; no implicit repeat")
        remaining(deadline)
        permanent = OUTPUT / "cell-attempts" / (key + ".json")
        write(
            permanent,
            dict(
                run_id=run_id,
                cell=expected["selected_cell"],
                manifest_sha256=MANIFEST_SHA,
                no_implicit_repeat=True,
            ),
            exclusive=True,
        )
        write(
            destination / "storage-check.json",
            dict(
                physical_capacity_verified=False,
                execution_ready=False,
                reason="legacy distributed Volume statfs cannot certify capacity",
            ),
        )
        status.update(status="attempt_claimed", cell_id=expected["selected_cell"]["cell_id"])
        write(destination / "launcher-status.json", status)
        output_volume.commit()  # Permanent attempt must persist BEFORE any optimizer execution.
        remaining(deadline)
        report = invoke_runner(source, destination, started)
        remaining(deadline)
        write(destination / "runner-return.json", report)
        status.update(report)
        if (
            report.get("status") != "training_complete_evaluation_unfinished"
            or report.get("optimizer_steps") != 8
        ):
            raise ValueError("runner did not report all eight updates complete")
        verify_outputs(destination, deadline)
        status.update(
            status="completed_one_cell_pending_independent_audit",
            planned_cells=96,
            whole_study=False,
            empirical_transfer=False,
        )
        remaining(deadline)
        return status
    except BaseException as error:
        primary = error
        child = destination / "evidence/cell/status.json"
        try:
            if created and child.is_file():
                status["partial_cell_status"] = strict(child.read_bytes())
                status["training_executed"] = status["partial_cell_status"].get("training_executed")
        except BaseException as secondary:
            note(error, "Partial training status read failed: " + repr(secondary))
        status.update(status="failed", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        if not created:
            # A reused run ID must never change the first run's status/evidence.
            destination = OUTPUT / "transport-rejections" / (run_id + "-" + uuid.uuid4().hex)
        finish(
            destination,
            status,
            primary,
            output_volume.commit if output_volume is not None else lambda: None,
        )


def submit(
    checked: dict[str, Any],
    approve_spend: bool,
    launcher_sha256: str,
    *,
    receipt_root: Path = LOCAL_ROOT / "runs",
) -> dict[str, Any]:
    if (
        not approve_spend
        or "--detach" not in sys.argv
        or app is None
        or worker is None
        or os.environ.get("MODAL_PROFILE") != "ipritamdash"
    ):
        raise ValueError("reviewed explicit detached submission required")
    if launcher_sha256 != checked["files"]["launcher/modal_subliminal_training.py"]:
        raise ValueError("launcher differs from independently reviewed hash")
    current = preflight(checked["selected_cell"]["cell_id"])
    if canonical(current) != canonical(checked) or canonical(checked) != canonical(REGISTERED):
        raise ValueError("registered/preflight source identity changed")
    if shutil.disk_usage(receipt_root).free < CELL_STORAGE_REQUIRED:
        raise OSError("local retrieval space below raw-evidence reservation")
    lease = receipt_root / ".subliminal-submission.lock"
    owned = False
    primary = None
    receipt: dict[str, Any] | None = None
    path: Path | None = None
    marker = receipt_root / "subliminal-live-run.json"
    try:
        write(lease, dict(pid=os.getpid(), mode="training"), exclusive=True)
        owned = True
        if marker.exists() and strict(marker.read_bytes()).get("monitoring_required") is not False:
            raise ValueError("existing subliminal call requires monitoring; do not duplicate")
        key = cell_key(checked)
        run_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + uuid.uuid4().hex[:12]
        source = dict(
            binding=checked, run_id=run_id, profile="ipritamdash", monitoring_required=True
        )
        receipt = dict(
            status="submitting",
            run_id=run_id,
            run_kind="subliminal_training_one_cell",
            cell_id=checked["selected_cell"]["cell_id"],
            app_id=app.app_id,
            profile="ipritamdash",
            monitoring_required=True,
            source=source,
            volume=VOLUME_NAME,
            remote_run_dir="/subliminal-training-results/" + run_id,
            no_implicit_repeat=True,
        )
        path = receipt_root / ("modal-subliminal-training-" + run_id + ".json")
        # Permanently blocks the cell even when spawn is ambiguous or later fails.
        write(
            receipt_root / "subliminal-training-cell-attempts" / (key + ".json"),
            dict(receipt, launch_receipt=str(path)),
            exclusive=True,
        )
        write(path, receipt, exclusive=True)
        write(marker, dict(receipt, launch_receipt=str(path)))
        try:
            call = worker.spawn(source)
            receipt.update(status="submitted", call_id=call.object_id)
            identity = {key: receipt[key] for key in ("run_id", "app_id", "call_id", "cell_id")}
            retain(
                None,
                [
                    lambda: print(json.dumps(identity), flush=True),
                    lambda: write(path, receipt),
                    lambda: write(marker, dict(receipt, launch_receipt=str(path))),
                ],
            )
            return receipt
        except BaseException as error:
            receipt.update(
                status="submission_ambiguous"
                if "call_id" not in receipt
                else "submitted_recording_failed",
                error_type=type(error).__name__,
                error=str(error),
            )
            note(error, "Training submission must not be repeated: " + json.dumps(receipt))
            retain(
                error,
                [
                    lambda: write(
                        path.with_suffix(".failure-override.json"), receipt, exclusive=True
                    ),
                    lambda: write(path, receipt),
                    lambda: write(marker, dict(receipt, launch_receipt=str(path))),
                ],
            )
            raise
    except BaseException as error:
        primary = error
        raise
    finally:
        if owned:
            try:
                retain(None, [lease.unlink, lambda: sync_directory(receipt_root)])
            except BaseException as cleanup:
                first = primary if primary is not None else cleanup
                if primary is not None:
                    note(primary, "Submission cleanup failed: " + repr(cleanup))
                if receipt is not None and path is not None:
                    receipt.update(
                        status="submission_cleanup_failed",
                        cleanup_error=str(cleanup),
                        monitoring_required=True,
                    )
                    failure_path = path.with_suffix(".failure-override.json")
                    retain(
                        first,
                        [
                            lambda: write(failure_path, receipt, exclusive=True),
                            lambda: write(marker, dict(receipt, launch_receipt=str(path))),
                            lambda: print(json.dumps(receipt), flush=True),
                        ],
                    )
                if primary is None:
                    raise


def modal_main(approve_spend: bool = False, cell_id: str = "", launcher_sha256: str = "") -> None:
    checked = preflight(cell_id)
    result = submit(checked, approve_spend, launcher_sha256)
    print(
        json.dumps(
            {key: result[key] for key in ("run_id", "status", "app_id", "call_id", "cell_id")}
        )
    )


def image_guard(phase: str) -> str:
    """Pinned base image + only seven declared package changes; reject hidden upgrades.

    Resolver metadata compatibility is not native execution compatibility. This
    build guard, pip check, and the worker's 260 source hashes must ALL pass.
    """
    if phase not in {"before", "after"}:
        raise ValueError("image phase must be before or after")
    code = """import importlib.metadata as md, json, pathlib, torch
assert torch.__version__ == '2.13.0+cu130'
assert torch.version.cuda == '13.0'
assert torch.version.git_version == 'cf30153c4c131c8164ee7798e5022d810682e2cb'
packages = {}
for d in md.distributions():
    name = d.metadata['Name'].lower().replace('_', '-')
    assert name not in packages, 'duplicate installed distribution: ' + name
    packages[name] = d.version
"""
    if phase == "after":
        code += """before_path = pathlib.Path('/opt/subliminal-training-image-before.json')
before = json.loads(before_path.read_text())
allowed = {'torch', 'transformers', 'peft', 'tokenizers',
           'huggingface-hub', 'accelerate', 'safetensors'}
unexpected = {k: [before.get(k), packages.get(k)] for k in set(before) | set(packages)
              if k not in allowed and before.get(k) != packages.get(k)}
assert not unexpected, 'unreviewed transitive dependency changes: ' + json.dumps(unexpected)
expected = {'torch':'2.13.0+cu130', 'transformers':'5.5.3', 'peft':'0.21.2',
            'tokenizers':'0.22.2', 'huggingface-hub':'1.31.0',
            'accelerate':'1.15.0', 'safetensors':'0.8.0'}
assert all(packages.get(k) == v for k,v in expected.items()), 'runtime version mismatch'
import peft, transformers, accelerate, safetensors
"""
    code += (
        "pathlib.Path('/opt/subliminal-training-image-" + phase + ".json')"
        ".write_text(json.dumps(packages, sort_keys=True, indent=2))\n"
    )
    encoded = base64.b64encode(code.encode()).decode()
    wrapper = "import base64; exec(base64.b64decode(" + repr(encoded) + "))"
    return "python -c " + shlex.quote(wrapper)


def define_modal_app() -> Any:
    raise ValueError(
        "obsolete SGLang training image is blocked before SDK import: conflicting "
        "native dependencies, missing compiler and unverifiable Volume statfs; "
        "use a separately reviewed clean transport and immutable source freeze"
    )


if __name__ == "modal_subliminal_training" and (
    os.environ.get(REGISTER_ENV) == "1" or os.environ.get(MODE_ENV) == "1"
):
    app = define_modal_app()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Local training preflight only; no SDK or allocation"
    )
    parser.add_argument("--cell-id", default="")
    print(json.dumps(preflight(parser.parse_args().cell_id), indent=2, allow_nan=False))
