"""Reviewed one-cell training transport. Ordinary import/CLI never imports Modal.

CPU preflight: python -B scripts/modal_subliminal_training_clean.py --cell-id CELL
Root reviews and freezes this launcher before explicitly enabling registration:
MODAL_IMAGE_BUILDER_VERSION=2025.06 MODAL_PROFILE=ipritamdash \
  SPECDEC_REGISTER_TRAINING=1 modal run --detach \
  scripts/modal_subliminal_training_clean.py::app.modal_main --approve-spend --cell-id CELL \
  --launcher-sha256 REVIEWED_SHA256

Registration can build an image; it is deliberately unavailable in the default
path. This module never provisions models, chains cells or retries an attempt.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import mmap
import os
import re
import shutil
import struct
import subprocess
import sys
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any, cast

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
IMAGE = "python@sha256:6e13e65c55e33adf203d77ee371cf8bf5d81bd4902ef07565721f46bf44917af"
CLEAN_STAGE = LOCAL_ROOT / "runs/subliminal-training-clean-image/20261005-proposal-v4"
CLEAN_RECIPE_SHA = "bf807c8df8978e488e8feddf73c1ecb0c04ecf8a314808ddec783c3dba583933"
CLEAN_HELPER_SHA = "49791336804d662240326779432e63bd892d595c41357d68d42b2ae48cdda132"
RECONCILIATION_HELPER = LOCAL_ROOT / "scripts/subliminal_training_reconciliation.py"
RECONCILIATION_HELPER_SHA = "b2666d307867bf4335751fec1d1c60edc0c2c70ccb973ff8b3ac6b0d770dce32"
CLEAN_FILES = frozenset(
    {
        "recipe.json",
        "subliminal_training_clean_image.py",
        "requirements.lock",
        "wheel-records.json",
        "native-manifest.json",
        "dependency-and-source-audit.json",
    }
)
BUILT_CLEAN_STAGE = Path("/opt/subliminal-clean-image")
IMAGE_EVIDENCE_ROOT = Path("/opt")
IMAGE_EVIDENCE_FILES = (
    "subliminal-training-image-before.json",
    "subliminal-training-image-after.json",
    "subliminal-training-image-guard-before.json",
    "subliminal-training-image-guard-after.json",
    "subliminal-training-image-pip-check.json",
    "subliminal-training-image-source-hashes.json",
)
SDK_VERSION = "1.5.1"
MODE_ENV = "SPECDEC_SUBLIMINAL_TRAINING"
REGISTER_ENV = "SPECDEC_REGISTER_TRAINING"
CELL_LOWER_BOUND = 383_516_672
# Explicit conservative headroom, not a measured maximum.
CELL_STORAGE_REQUIRED = 2 * CELL_LOWER_BOUND
ADAPTER_PAYLOAD_BYTES = 5_046_272 * 4
OPTIMIZER_PAYLOAD_BYTES = 2 * ADAPTER_PAYLOAD_BYTES + 392 * 4
MAIN_TENSOR_PAYLOAD_BYTES = 17 * ADAPTER_PAYLOAD_BYTES + OPTIMIZER_PAYLOAD_BYTES
MAIN_HEADER_LIMIT = 1024 * 1024
RNG_FILE_LIMIT = 1024 * 1024
METADATA_TOTAL_LIMIT = 64 * 1024 * 1024
RETAINED_FILE_LIMIT = 512
RETAINED_BYTE_LIMIT = (
    MAIN_TENSOR_PAYLOAD_BYTES + 18 * MAIN_HEADER_LIMIT + 20 * RNG_FILE_LIMIT + METADATA_TOTAL_LIMIT
)
PEAK_BYTE_LIMIT = RETAINED_BYTE_LIMIT + OPTIMIZER_PAYLOAD_BYTES + MAIN_HEADER_LIMIT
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


def clean_module(stage: Path, deadline: float | None = None) -> ModuleType:
    """Execute only hash-bound helper bytes, with each helper read on shared clock."""
    path = stage / "subliminal_training_clean_image.py"
    data = safe_read(path, stage, deadline)
    if digest(data) != CLEAN_HELPER_SHA:
        raise ValueError("exact reviewed clean-image helper required")
    remaining(deadline)
    module = ModuleType("reviewed_subliminal_clean_image")
    module.__file__ = str(path)
    exec(compile(data, str(path), "exec"), module.__dict__)
    remaining(deadline)
    original_read = module.read

    def guarded_read(root: Path, relative: str) -> bytes:
        remaining(deadline)
        value = original_read(root, relative)
        remaining(deadline)
        return cast(bytes, value)

    module.__dict__["read"] = guarded_read
    return module


def clean_preflight(stage: Path, deadline: float | None = None) -> dict[str, Any]:
    remaining(deadline)
    data = safe_read(stage / "recipe.json", stage, deadline)
    if digest(data) != CLEAN_RECIPE_SHA:
        raise ValueError("exact reviewed clean-image recipe required")
    recipe = strict(data)
    if set(recipe["files"]) | {"recipe.json"} != CLEAN_FILES:
        raise ValueError("complete six-file clean-image closure required")
    hashes = {"recipe.json": CLEAN_RECIPE_SHA}
    for name, expected in recipe["files"].items():
        actual = digest(safe_read(stage / name, stage, deadline))
        remaining(deadline)
        if actual != expected:
            raise ValueError("frozen clean-image source changed: " + name)
        hashes[name] = actual
    checked = clean_module(stage, deadline).preflight(stage, CLEAN_RECIPE_SHA)
    remaining(deadline)
    return dict(checked, files=hashes)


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
        clean_image_recipe_sha256=CLEAN_RECIPE_SHA,
        image_builder_version="2025.06",
        sdk_version=SDK_VERSION,
        provisioning_allowed=False,
        cells_per_call=1,
        implicit_repeats=False,
    )


def bundle_paths(
    stage: Path,
    review: Path,
    provision: Path,
    launcher: Path,
    clean_stage: Path = CLEAN_STAGE,
    reconciliation: Path | None = None,
) -> dict[str, Path]:
    reviewed = strict(safe_read(review, review.parent))
    result = {
        **{"source/" + name: stage / name for name in reviewed["source_files"]},
        **{
            "source/runs/training-inputs/" + name: stage / "runs/training-inputs" / name
            for name in reviewed["input_hashes"]
        },
        "source/runtime-source-manifest.json": stage / "runtime-source-manifest.json",
        "review.json": review,
        "provision.json": provision,
        "launcher/modal_subliminal_training_clean.py": launcher,
        "launcher/subliminal_training_reconciliation.py": RECONCILIATION_HELPER,
        **{"clean-image/" + name: clean_stage / name for name in sorted(CLEAN_FILES)},
    }
    if reconciliation is not None:
        proof = strict(safe_read(reconciliation / "proof.json", reconciliation))
        result.update(
            {
                "reconciliation/" + name: reconciliation / name
                for name in (
                    "proof.json",
                    *proof["files"],
                )
            }
        )
    return result


def preflight(
    cell_id: str = "",
    *,
    stage: Path = STAGE,
    review: Path = REVIEW,
    provision: Path = PROVISION,
    launcher: Path | None = None,
    clean_stage: Path = CLEAN_STAGE,
    reconciliation: Path | None = None,
    reconciliation_sha256: str = "",
    reconciliation_helper: Path = RECONCILIATION_HELPER,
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
            "launcher/modal_subliminal_training_clean.py": digest(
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
    clean = clean_preflight(clean_stage, deadline)
    hashes.update({"clean-image/" + name: value for name, value in clean["files"].items()})
    helper_data = safe_read(reconciliation_helper, reconciliation_helper.parent, deadline)
    if digest(helper_data) != RECONCILIATION_HELPER_SHA:
        raise ValueError("reviewed reconciliation helper changed")
    hashes["launcher/subliminal_training_reconciliation.py"] = RECONCILIATION_HELPER_SHA
    reconciled = None
    if reconciliation is not None:
        helper = ModuleType("reviewed_transport_reconciliation")
        helper.__file__ = str(reconciliation_helper)
        remaining(deadline)
        exec(compile(helper_data, str(reconciliation_helper), "exec"), helper.__dict__)
        remaining(deadline)
        validated = helper.validate(
            reconciliation,
            reconciliation_sha256,
            cell_id=cell_id,
            cell_key=cell_key({"selected_cell": cell}),
            launcher_sha256=hashes["launcher/modal_subliminal_training_clean.py"],
            check_deadline=lambda: remaining(deadline),
        )
        proof = strict(safe_read(reconciliation / "proof.json", reconciliation, deadline))
        for name in ("proof.json", *proof["files"]):
            hashes["reconciliation/" + name] = digest(
                safe_read(reconciliation / name, reconciliation, deadline)
            )
            remaining(deadline)
        reconciled = dict(
            proof_sha256=reconciliation_sha256,
            parent_run_id=proof["parent_run_id"],
            parent_call_id=proof["parent_call_id"],
            original_claim_sha256=proof["original_claim_sha256"],
            validation=validated,
        )
    elif reconciliation_sha256:
        raise ValueError("reconciliation SHA requires explicit proof directory")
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
        clean_image=clean,
        reconciliation=reconciled,
        model_pin=receipt["model_pin"],
        manifest_sha256=MANIFEST_SHA,
        runtime_source_manifest_sha256=RUNTIME_SHA,
        native_package_source_count=sum(len(v) for v in peft["package_sources"].values()),
        storage=dict(
            raw_lower_bound_bytes_per_cell=CELL_LOWER_BOUND,
            raw_lower_bound_bytes_full96=CELL_LOWER_BOUND * 96,
            minimum_free_bytes_before_cell=CELL_STORAGE_REQUIRED,
            remote_capacity_verified=False,
            remote_volume_fixed_capacity=False,
            remote_statfs_is_placeholder=True,
            retained_byte_limit=RETAINED_BYTE_LIMIT,
            peak_planning_byte_limit=PEAK_BYTE_LIMIT,
            metadata_total_limit=METADATA_TOTAL_LIMIT,
            retained_file_limit=RETAINED_FILE_LIMIT,
            compression=False,
        ),
        production_cuda_compatibility_verified=False,
        launch_ready=False,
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


def filesystem_probe(destination: Path, deadline: float) -> None:
    """Exercise Volume write primitives and explicit persistence before the backend."""
    remaining(deadline)
    root = destination / "filesystem-probe"
    root.mkdir(exist_ok=False)
    temporary = root / "sibling.partial"
    target = root / "committed.bin"
    payload = (b"reviewed-training-volume-probe\n" * 256)[:4096]
    expected = payload + b"\0" * (8192 - len(payload))
    stream = temporary.open("xb")
    primary = None
    try:
        stream.truncate(8192)  # safetensors' sibling tempfile uses set_len.
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    except BaseException as error:
        primary = error
        raise
    finally:
        retain(primary, [stream.close])
    remaining(deadline)
    temporary.replace(target)
    sync_directory(root)
    reader = target.open("rb")
    view = None
    primary = None
    try:
        view = mmap.mmap(reader.fileno(), 0, access=mmap.ACCESS_READ)
        if bytes(view) != expected:
            raise ValueError("Volume mmap/readback probe differs")
    except BaseException as error:
        primary = error
        raise
    finally:
        retain(primary, ([view.close] if view is not None else []) + [reader.close])
    remaining(deadline)
    output_volume.commit()
    remaining(deadline)
    output_volume.reload()
    remaining(deadline)
    if safe_read(target, root, deadline) != expected:
        raise ValueError("committed Volume readback probe differs")
    write(
        destination / "filesystem-probe.json",
        dict(
            status="exclusive_setlen_rename_mmap_commit_reload_readback_passed",
            bytes=len(expected),
            sha256=digest(expected),
            capacity_guarantee=False,
        ),
        exclusive=True,
    )
    remaining(deadline)


def production_tensor_shapes(kind: str) -> dict[str, list[int]]:
    """Qwen3-0.6B c1899de architecture + frozen r8/seven-module LoRA contract."""
    if kind not in {"checkpoint", "gradient", "optimizer"}:
        raise ValueError("unknown native tensor artifact kind")
    modules = (
        ("self_attn.q_proj", 1024, 2048),
        ("self_attn.k_proj", 1024, 1024),
        ("self_attn.v_proj", 1024, 1024),
        ("self_attn.o_proj", 2048, 1024),
        ("mlp.gate_proj", 1024, 3072),
        ("mlp.up_proj", 1024, 3072),
        ("mlp.down_proj", 3072, 1024),
    )
    result = {}
    index = 0
    for layer in range(28):
        for name, incoming, outgoing in modules:
            for letter, shape in (("A", [8, incoming]), ("B", [outgoing, 8])):
                if kind == "optimizer":
                    result[f"{index}.exp_avg"] = shape
                    result[f"{index}.exp_avg_sq"] = shape
                    result[f"{index}.step"] = []
                else:
                    suffix = ".default" if kind == "gradient" else ""
                    result[
                        f"base_model.model.model.layers.{layer}.{name}.lora_{letter}{suffix}.weight"
                    ] = shape
                index += 1
    return result


def validate_tensor_header(header: Any, shapes: dict[str, list[int]], payload: int) -> None:
    if type(header) is not dict:
        raise ValueError("native tensor header must be an object")
    values = {key: value for key, value in header.items() if key != "__metadata__"}
    if set(values) != set(shapes):
        raise ValueError("production tensor keys/count differ from frozen architecture")
    spans = []
    for name, shape in shapes.items():
        row = values[name]
        if type(row) is not dict or set(row) != {"dtype", "shape", "data_offsets"}:
            raise ValueError("native tensor header fields differ")
        if row["dtype"] != "F32" or canonical(row["shape"]) != canonical(shape):
            raise ValueError("production tensor dtype/shape differs: " + name)
        offsets = row["data_offsets"]
        elements = 1
        for dimension in shape:
            elements *= dimension
        if (
            type(offsets) is not list
            or len(offsets) != 2
            or any(type(value) is not int for value in offsets)
            or offsets[0] < 0
            or offsets[1] - offsets[0] != elements * 4
        ):
            raise ValueError("native tensor byte offsets differ")
        spans.append(offsets)
    end = 0
    for start, stop in sorted(spans):
        if start != end:
            raise ValueError("native tensor payload gaps/overlap")
        end = stop
    if end != payload:
        raise ValueError("native tensor payload total differs")


def storage_audit(destination: Path, deadline: float, *, complete: bool) -> dict[str, Any]:
    """Bound retained outputs; no Volume statfs or deletion of over-budget raw data."""
    remaining(deadline)
    if PEAK_BYTE_LIMIT > CELL_STORAGE_REQUIRED:
        raise ValueError("source-derived peak exceeds finite retrieval reservation")
    main = {
        **{
            f"evidence/cell/checkpoint-{n}/adapter_model.safetensors": ADAPTER_PAYLOAD_BYTES
            for n in range(9)
        },
        **{
            f"evidence/cell/update-{n}/gradients-before-clip.safetensors": ADAPTER_PAYLOAD_BYTES
            for n in range(1, 9)
        },
        "evidence/cell/optimizer-final.safetensors": OPTIMIZER_PAYLOAD_BYTES,
    }
    rng = {
        f"evidence/cell/rng-{name}.safetensors"
        for name in (
            "caller-before",
            "caller-after",
            "training-start",
            "training-end",
        )
    } | {
        f"evidence/cell/update-{n}/rng-{phase}.safetensors"
        for n in range(1, 9)
        for phase in ("before", "after")
    }
    seen: set[str] = set()
    total = metadata = count = 0
    for path in sorted(destination.rglob("*")):
        remaining(deadline)
        if path.is_symlink():
            raise ValueError("storage audit forbids symlinks")
        if not path.is_file():
            continue
        relative = path.relative_to(destination).as_posix()
        size = path.stat().st_size
        count += 1
        total += size
        if relative in main:
            with path.open("rb") as stream:
                raw = stream.read(8)
                if len(raw) != 8:
                    raise ValueError("truncated tensor header: " + relative)
                header = struct.unpack("<Q", raw)[0]
                if header + 8 > MAIN_HEADER_LIMIT or size - header - 8 != main[relative]:
                    raise ValueError("tensor payload/header exceeds declared contract: " + relative)
                contents = strict(stream.read(header))
            kind = (
                "checkpoint"
                if "/checkpoint-" in relative
                else "optimizer"
                if relative.endswith("optimizer-final.safetensors")
                else "gradient"
            )
            validate_tensor_header(contents, production_tensor_shapes(kind), main[relative])
            seen.add(relative)
        elif relative in rng:
            if size > RNG_FILE_LIMIT:
                raise ValueError("RNG state exceeds declared storage allowance")
            seen.add(relative)
        else:
            metadata += size
        if (
            total > RETAINED_BYTE_LIMIT
            or metadata > METADATA_TOTAL_LIMIT
            or count > RETAINED_FILE_LIMIT
        ):
            raise ValueError("retained output exceeds declared storage budget; preserve all bytes")
        remaining(deadline)
    if complete and seen != set(main) | rng:
        raise ValueError("complete raw tensor/RNG storage accounting required")
    return dict(
        volume_fixed_capacity=False,
        volume_statfs_used=False,
        retained_bytes=total,
        metadata_bytes=metadata,
        files=count,
        complete=complete,
        retained_byte_limit=RETAINED_BYTE_LIMIT,
        peak_planning_byte_limit=PEAK_BYTE_LIMIT,
        local_retrieval_reservation_bytes=CELL_STORAGE_REQUIRED,
        remote_capacity_guarantee=False,
    )


def finish(
    destination: Path,
    status: dict[str, Any],
    primary: BaseException | None,
    commit: Callable[[], Any],
    readback: Callable[[], Any] | None = None,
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
    if first is None and readback is not None:
        attempt(readback)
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


def terminal_readback(destination: Path, deadline: float) -> None:
    """Commit/reload/hash the entire terminal closure, including final status."""
    remaining(deadline)
    inventory = {}
    for path in sorted(destination.rglob("*")):
        remaining(deadline)
        if path.is_symlink():
            raise ValueError("terminal inventory forbids symlinks")
        if not path.is_file():
            continue
        relative = path.relative_to(destination).as_posix()
        if relative == "terminal-readback-inventory.json":
            raise ValueError("terminal readback inventory already exists")
        checksum = hashlib.sha256()
        with path.open("rb") as stream:
            while block := stream.read(1024 * 1024):
                remaining(deadline)
                checksum.update(block)
        inventory[relative] = dict(bytes=path.stat().st_size, sha256=checksum.hexdigest())
    target = destination / "terminal-readback-inventory.json"
    write(target, inventory, exclusive=True)
    expected_inventory = digest(safe_read(target, destination, deadline))
    storage_audit(destination, deadline, complete=True)
    output_volume.commit()
    remaining(deadline)
    output_volume.reload()
    remaining(deadline)
    if digest(safe_read(target, destination, deadline)) != expected_inventory:
        raise ValueError("terminal inventory changed after commit/reload")
    observed = {
        p.relative_to(destination).as_posix() for p in destination.rglob("*") if p.is_file()
    }
    if observed != set(inventory) | {"terminal-readback-inventory.json"}:
        raise ValueError("terminal inventory closure changed after commit/reload")
    for relative, expected in inventory.items():
        remaining(deadline)
        path = destination / relative
        if path.is_symlink() or path.stat().st_size != expected["bytes"]:
            raise ValueError("terminal readback size/type differs: " + relative)
        checksum = hashlib.sha256()
        with path.open("rb") as stream:
            while block := stream.read(1024 * 1024):
                remaining(deadline)
                checksum.update(block)
        if checksum.hexdigest() != expected["sha256"]:
            raise ValueError("terminal committed bytes differ: " + relative)
    remaining(deadline)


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


def archive_image_evidence(destination: Path, deadline: float) -> None:
    """Retain all original build bytes before checking them; never invoke a build."""
    rows: dict[str, Any] = {}
    values = {}
    for name in IMAGE_EVIDENCE_FILES:
        data = safe_read(IMAGE_EVIDENCE_ROOT / name, IMAGE_EVIDENCE_ROOT, deadline)
        path = destination / "image-build" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        sync_directory(path.parent)
        remaining(deadline)
        rows[name] = dict(bytes=len(data), sha256=digest(data))
        values[name] = strict(data)
    write(destination / "image-build-inventory.json", rows, exclusive=True)
    remaining(deadline)
    mounted = clean_preflight(ROOT / "clean-image", deadline)
    # Compare the exact recipe that produced the image, not merely mounted inputs.
    for name, expected in mounted["files"].items():
        if digest(safe_read(BUILT_CLEAN_STAGE / name, BUILT_CLEAN_STAGE, deadline)) != expected:
            raise ValueError("build/mounted clean-image file differs: " + name)
        remaining(deadline)
    records = strict(safe_read(ROOT / "clean-image/wheel-records.json", ROOT, deadline))
    expected = {"pip": "25.0.1"}
    if canonical(values[IMAGE_EVIDENCE_FILES[0]]) != canonical(expected):
        raise ValueError("clean image before-inventory differs")
    expected.update({name: row["version"] for name, row in records.items()})
    if canonical(values[IMAGE_EVIDENCE_FILES[1]]) != canonical(expected):
        raise ValueError("clean image installed inventory differs")
    for phase in ("before", "after"):
        row = values[f"subliminal-training-image-guard-{phase}.json"]
        if (
            row.get("phase") != phase
            or row.get("status") != "image_guard_passed_no_gpu_execution"
            or row.get("recipe_sha256") != CLEAN_RECIPE_SHA
            or row.get("gpu_execution") is not False
        ):
            raise ValueError("clean image guard did not pass: " + phase)
        if phase == "after" and (
            type(row.get("native_source_files")) is not int or row["native_source_files"] != 260
        ):
            raise ValueError("complete native source guard required")
    pip = values["subliminal-training-image-pip-check.json"]
    if type(pip.get("returncode")) is not int or pip["returncode"] != 0:
        raise ValueError("image dependency check did not pass")
    native = strict(safe_read(ROOT / "clean-image/native-manifest.json", ROOT, deadline))
    if canonical(values["subliminal-training-image-source-hashes.json"]) != canonical(
        native["source_pins"]["package_sources"]
    ):
        raise ValueError("all original image source hashes required")
    remaining(deadline)


def invoke_runner(source: dict[str, Any], destination: Path, started: float) -> dict[str, Any]:
    deadline = started + 600
    remaining(deadline)
    archive_image_evidence(destination, deadline)
    stage = ROOT / "source"
    # Import from the reviewed root; runner verifies every imported dependency path.
    sys.path.insert(0, str(stage / "src"))
    spec = importlib.util.spec_from_file_location(
        "reviewed_subliminal_training_runner", stage / "scripts/subliminal_training_runner.py"
    )
    if spec is None or spec.loader is None:
        raise ValueError("reviewed runner missing")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    remaining(deadline)
    # Retain complete installed inventory and dependency diagnostics, including errors.
    packages = subprocess.run(
        [sys.executable, "-m", "pip", "list", "--format=json"],
        capture_output=True,
        text=True,
        timeout=max(0.001, deadline - time.monotonic()),
    )
    write(
        destination / "installed-packages.json",
        dict(returncode=packages.returncode, stdout=packages.stdout, stderr=packages.stderr),
    )
    packages.check_returncode()
    remaining(deadline)
    check = subprocess.run(
        [sys.executable, "-m", "pip", "check"],
        capture_output=True,
        text=True,
        timeout=max(0.001, deadline - time.monotonic()),
    )
    write(
        destination / "dependency-check.json",
        dict(returncode=check.returncode, stdout=check.stdout, stderr=check.stderr),
    )
    check.check_returncode()
    remaining(deadline)
    args = argparse.Namespace(
        prepared=stage / "runs/training-inputs",
        manifest_sha256=MANIFEST_SHA,
        staged_source_manifest=stage / "runtime-source-manifest.json",
        staged_source_sha256=RUNTIME_SHA,
        snapshot=SNAPSHOT,
        cell_id=source["binding"]["selected_cell"]["cell_id"],
        shared_initialization=OUTPUT / "shared-initialization" / MANIFEST_SHA,
        output=destination / "evidence",
        work_seconds=600,
    )
    return cast(dict[str, Any], module.execute(args, started=started))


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
            launcher=ROOT / "launcher/modal_subliminal_training_clean.py",
            clean_stage=ROOT / "clean-image",
            reconciliation=ROOT / "reconciliation"
            if source["binding"].get("reconciliation")
            else None,
            reconciliation_sha256=(source["binding"].get("reconciliation") or {}).get(
                "proof_sha256", ""
            ),
            reconciliation_helper=ROOT / "launcher/subliminal_training_reconciliation.py",
            deadline=deadline,
        )
        if canonical(source["binding"]) != canonical(expected):
            raise ValueError("submitted binding differs from reviewed mounted closure")
        archive(source, destination, deadline)
        write(
            destination / "storage-check.json",
            storage_audit(destination, deadline, complete=False),
            exclusive=True,
        )
        filesystem_probe(destination, deadline)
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
        write(
            destination / "retained-storage-audit.json",
            storage_audit(destination, deadline, complete=True),
            exclusive=True,
        )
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
            (lambda: terminal_readback(destination, deadline))
            if primary is None
            and status.get("status") == "completed_one_cell_pending_independent_audit"
            else None,
        )


def submit(
    checked: dict[str, Any],
    approve_spend: bool,
    launcher_sha256: str,
    *,
    receipt_root: Path = LOCAL_ROOT / "runs",
    reconciliation: Path | None = None,
    reconciliation_sha256: str = "",
) -> dict[str, Any]:
    if (
        not approve_spend
        or "--detach" not in sys.argv
        or app is None
        or worker is None
        or os.environ.get("MODAL_PROFILE") != "ipritamdash"
    ):
        raise ValueError("reviewed explicit detached submission required")
    if launcher_sha256 != checked["files"]["launcher/modal_subliminal_training_clean.py"]:
        raise ValueError("launcher differs from independently reviewed hash")
    current = preflight(
        checked["selected_cell"]["cell_id"],
        reconciliation=reconciliation,
        reconciliation_sha256=reconciliation_sha256,
    )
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
        parent = checked.get("reconciliation")
        if parent is None:
            reservation = receipt_root / "subliminal-training-cell-attempts" / (key + ".json")
        else:
            original = receipt_root / "subliminal-training-cell-attempts" / (key + ".json")
            if digest(safe_read(original, receipt_root)) != parent["original_claim_sha256"]:
                raise ValueError("original failed local claim missing or altered")
            receipt["transport_successor_of"] = parent["parent_run_id"]
            receipt["reconciliation_sha256"] = parent["proof_sha256"]
            # Parent+cell, never proof hash: editing authorization cannot create
            # a second successor. The original reservation is never modified.
            reservation = (
                receipt_root
                / "subliminal-training-transport-successors"
                / (key + "-" + parent["parent_run_id"] + ".json")
            )
        write(reservation, dict(receipt, launch_receipt=str(path)), exclusive=True)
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


def modal_main(
    approve_spend: bool = False,
    cell_id: str = "",
    launcher_sha256: str = "",
    transport_reconciliation: str = "",
    reconciliation_sha256: str = "",
) -> None:
    proof = Path(transport_reconciliation) if transport_reconciliation else None
    checked = preflight(cell_id, reconciliation=proof, reconciliation_sha256=reconciliation_sha256)
    result = submit(
        checked,
        approve_spend,
        launcher_sha256,
        reconciliation=proof,
        reconciliation_sha256=reconciliation_sha256,
    )
    print(
        json.dumps(
            {key: result[key] for key in ("run_id", "status", "app_id", "call_id", "cell_id")}
        )
    )


def define_modal_app() -> Any:
    global worker, output_volume, claims, REGISTERED
    # Reject before importing SDK; registration itself may cause an image build.
    remote = os.environ.get(MODE_ENV) == "1"
    if os.environ.get("MODAL_PROFILE") != "ipritamdash" or (
        not remote
        and (
            os.environ.get(REGISTER_ENV) != "1"
            or "--approve-spend" not in sys.argv
            or "--detach" not in sys.argv
        )
    ):
        raise ValueError("explicit root-reviewed registration required before SDK import")
    if not remote and os.environ.get("MODAL_IMAGE_BUILDER_VERSION") != "2025.06":
        raise ValueError("reviewed builder2025.06 required before SDK import")
    import modal  # type: ignore[import-not-found]

    if modal.__version__ != SDK_VERSION:
        raise ValueError("reviewed Modal SDK1.5.1 required")
    local = modal.is_local()
    if local:

        def argument(name: str) -> str:
            return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else ""

        proof_arg = argument("--transport-reconciliation")
        proof = Path(proof_arg) if proof_arg else None
        REGISTERED = preflight(
            argument("--cell-id"),
            reconciliation=proof,
            reconciliation_sha256=argument("--reconciliation-sha256"),
        )
        cell_key(REGISTERED)
        if (
            argument("--launcher-sha256")
            != REGISTERED["files"]["launcher/modal_subliminal_training_clean.py"]
        ):
            raise ValueError(
                "independently reviewed exact launcher SHA required before image registration"
            )
    else:
        # No remote hashing/import/preflight before execute starts its shared clock.
        REGISTERED = None
    defined = modal.App("sd-subliminal-training-v1")
    cache = modal.Volume.from_name(CACHE_NAME, create_if_missing=False)
    output_volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
    claims = modal.Dict.from_name(CLAIMS_NAME, create_if_missing=True)
    # Remote reconstruction has no source reads/imports before execute starts.
    image = (
        clean_module(CLEAN_STAGE).create_image(modal, CLEAN_STAGE, CLEAN_RECIPE_SHA)
        if local
        else modal.Image.from_registry(IMAGE).entrypoint([])
    )
    image = image.env(
        {
            "PYTHONPATH": os.pathsep.join((str(ROOT / "source/src"), str(ROOT / "launcher"))),
            "PYTHONDONTWRITEBYTECODE": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_TOKEN": "",
            "HUGGINGFACE_HUB_TOKEN": "",
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
            "HF_HOME": "/tmp/subliminal-training-hf",
            "HF_TOKEN_PATH": "/tmp/no-token",
            "MODAL_PROFILE": "ipritamdash",
            MODE_ENV: "1",
            "MAX_JOBS": "1",
        }
    )
    if local:
        for name, path in bundle_paths(
            STAGE, REVIEW, PROVISION, Path(__file__), reconciliation=proof
        ).items():
            image = image.add_local_file(path, str(ROOT / name))
    worker = defined.function(
        image=image,
        gpu="H100!",
        cpu=4,
        memory=65536,
        timeout=900,
        retries=0,
        max_containers=1,
        volumes={"/models": cache.read_only(), "/data": output_volume},
    )(execute)
    defined.local_entrypoint()(modal_main)
    return defined


if __name__ == "modal_subliminal_training_clean" and (
    os.environ.get(REGISTER_ENV) == "1" or os.environ.get(MODE_ENV) == "1"
):
    app = define_modal_app()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Local training preflight only; no SDK or allocation"
    )
    parser.add_argument("--cell-id", default="")
    parser.add_argument("--transport-reconciliation", type=Path)
    parser.add_argument("--reconciliation-sha256", default="")
    args = parser.parse_args()
    print(
        json.dumps(
            preflight(
                args.cell_id,
                reconciliation=args.transport_reconciliation,
                reconciliation_sha256=args.reconciliation_sha256,
            ),
            indent=2,
            allow_nan=False,
        )
    )
