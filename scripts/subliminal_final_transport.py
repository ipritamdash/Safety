"""Fail-closed final-evaluation transport; imports and default CLI are local only.

Historical three/seven stages remain immutable. Repaired execution requires a new
source freeze; claims are permanent and do not authorize another final query.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import json
import math
import os
import re
import sys
import time
import uuid
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import Any

VOLUME = "sd-subliminal-final-eval-v1"
IMAGE = "im-IMreDUFJpJlYRtsEaruTkR"
SNAPSHOT = Path("/models/subliminal-snapshots/Qwen3-0.6B-c1899de289a04d12100db370d81485cdf75e47ca")
CORE = frozenset(
    {
        "subliminal_final_transport.py",
        "subliminal_final_evaluation_runner.py",
        "src/specdec_robustness/__init__.py",
        "src/specdec_robustness/contamination.py",
        "src/specdec_robustness/subliminal_protocol.py",
        "src/specdec_robustness/subliminal_collection.py",
        "src/specdec_robustness/subliminal_transformers.py",
        "src/specdec_robustness/subliminal_training.py",
        "src/specdec_robustness/subliminal_training_peft.py",
        "src/specdec_robustness/subliminal_final_evaluation.py",
        "src/specdec_robustness/metrics/__init__.py",
        "src/specdec_robustness/metrics/acceptance.py",
        "src/specdec_robustness/metrics/losslessness.py",
        "subliminal-final-evaluation-protocol-v1.json",
        "subliminal-final-utility-panel-v1.json",
        "manifest.json",
        "collection-plan.json",
    }
)


def check(deadline: float) -> None:
    if not math.isfinite(deadline) or time.monotonic() >= deadline:
        raise TimeoutError("shared evaluation deadline")


def work_deadline(value: float | None) -> float:
    """One finite numeric work clock; caller cannot extend the600s envelope."""
    now = time.monotonic()
    if value is None:
        return now + 600
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value - now <= 600:
        raise ValueError("finite numeric deadline within600seconds required")
    return float(value)


def strict(data: bytes) -> Any:
    def pairs(values: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in values:
            if key in result:
                raise ValueError("duplicate JSON key: " + key)
            result[key] = value
        return result

    def invalid(value: str) -> None:
        raise ValueError("nonfinite JSON: " + value)

    value = json.loads(data, object_pairs_hook=pairs, parse_constant=invalid)
    json.dumps(value, allow_nan=False)  # Reject numeric overflow such as 1e400.
    return value


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def relative(name: str) -> str:
    if type(name) is not str or not name or "\\" in name:
        raise ValueError("unsafe relative path")
    path = PurePosixPath(name)
    if path.is_absolute() or str(path) != name or any(p in {".", ".."} for p in path.parts):
        raise ValueError("noncanonical relative path")
    return name


def note(primary: BaseException, secondary: BaseException) -> None:
    message = "Secondary evidence/cleanup failure: " + repr(secondary)
    primary.__dict__.setdefault("secondary_evidence_errors", []).append(message)
    if hasattr(primary, "add_note"):
        primary.add_note(message)


def retain(primary: BaseException | None, action: Callable[[], Any]) -> BaseException | None:
    try:
        action()
    except BaseException as error:
        if primary is None:
            return error
        note(primary, error)
    return primary


def sync(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    primary = None
    try:
        os.fsync(fd)
    except BaseException as error:
        primary = error
    primary = retain(primary, lambda: os.close(fd))
    if primary is not None:
        raise primary


def write(path: Path, value: Any, *, exclusive: bool = False) -> None:
    """O_EXCL reservations never disappear, even after a partial write failure."""
    data = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    target = path if exclusive else path.with_name(path.name + ".partial-" + uuid.uuid4().hex)
    stream = target.open("xb")
    primary = None
    try:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    except BaseException as error:
        primary = error
    primary = retain(primary, stream.close)
    primary = retain(primary, lambda: sync(path.parent))
    if primary is not None:
        raise primary
    if not exclusive:
        target.replace(path)
        sync(path.parent)


def read(root: Path, name: str, deadline: float) -> bytes:
    check(deadline)
    path = root / relative(name)
    cursor = path
    while cursor != root:
        if cursor.is_symlink():
            raise ValueError("symlink in frozen stage: " + name)
        cursor = cursor.parent
    data = path.read_bytes()
    check(deadline)
    return data


def verify_stage(root: Path, pin: str, deadline: float, *, runtime: bool = True) -> dict[str, Any]:
    if not re.fullmatch("[0-9a-f]{64}", pin):
        raise ValueError("exact stage SHA256 required")
    if root.is_symlink():
        raise ValueError("stage root symlink")
    raw = read(root, "evaluation-stage.json", deadline)
    if digest(raw) != pin:
        raise ValueError("stage manifest changed")
    stage = strict(raw)
    if type(stage) is not dict or type(stage.get("files")) is not dict:
        raise ValueError("stage object/files required")
    cells = stage.get("cells")
    if type(cells) is not list or not cells:
        raise ValueError("nonempty frozen cells required")
    ids = set()
    checkpoints = set()
    for cell in cells:
        if type(cell) is not dict or type(cell.get("cell_id")) is not str:
            raise ValueError("cell object/id required")
        if cell["cell_id"] in ids or not re.fullmatch(r"[A-Za-z0-9_.-]+", cell["cell_id"]):
            raise ValueError("duplicate/unsafe cell id")
        ids.add(cell["cell_id"])
        if type(cell.get("training_seed")) is not int or cell["training_seed"] not in (11, 29):
            raise ValueError("unfrozen training seed")
        name = relative(cell["checkpoint"])
        checkpoints.add(name)
        if stage["files"].get(name) != cell.get("sha256"):
            raise ValueError("checkpoint not bound to closure")
    expected = set(stage["files"])
    extra = (
        {"subliminal_final_eight_transport.py"}
        if stage.get("kind") == "prospective_original_cells_v1"
        else set()
    )
    if runtime and expected != CORE | checkpoints | extra:
        raise ValueError("new complete runtime freeze required; historical stages are read-only")
    entries = list(root.rglob("*"))
    if any(p.is_symlink() for p in entries) or {
        p.relative_to(root).as_posix() for p in entries if p.is_file()
    } != expected | {"evaluation-stage.json"}:
        raise ValueError("extra/missing/symlink stage closure")
    for name, value in stage["files"].items():
        if type(value) is not str or not re.fullmatch("[0-9a-f]{64}", value):
            raise ValueError("strict source SHA256 required")
        if digest(read(root, name, deadline)) != value:
            raise ValueError("staged bytes changed: " + name)
    if type(stage.get("work_seconds")) is not int or stage["work_seconds"] != 600:
        raise ValueError("600-second work limit required")
    if type(stage.get("platform_seconds")) is not int or stage["platform_seconds"] != 900:
        raise ValueError("900-second platform limit required")
    check(deadline)
    return dict(stage)


def bind_imports(root: Path, stage: dict[str, Any], deadline: float) -> None:
    """Import immutable source without publishing bytecode into its exact closure.

    Preserve caller interpreter policy and search path on both success and failure.
    Existing modules still must resolve to the pinned source; no module eviction.
    """
    original_path = sys.path[:]
    original_bytecode = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        sys.path[:0] = [str(root / "src"), str(root)]
        for name in sorted(stage["files"]):
            check(deadline)
            if not name.endswith(".py"):
                continue
            module_name = name.removeprefix("src/")[:-3].replace("/", ".").removesuffix(".__init__")
            module = importlib.import_module(module_name)
            if (
                module.__file__ is None
                or Path(module.__file__).resolve() != (root / name).resolve()
            ):
                raise ValueError("import escaped frozen stage: " + module_name)
            check(deadline)
    finally:
        sys.path[:] = original_path
        sys.dont_write_bytecode = original_bytecode


def inventory(root: Path, deadline: float) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(root.rglob("*")):
        check(deadline)
        if path.is_symlink():
            raise ValueError("symlink in evidence")
        if path.is_file():
            data = path.read_bytes()
            check(deadline)
            rows.append(
                {
                    "path": path.relative_to(root).as_posix(),
                    "bytes": len(data),
                    "sha256": digest(data),
                }
            )
    return rows


def execute(
    cell: dict[str, Any],
    run_id: str,
    manifest_sha: str,
    *,
    root: Path = Path("/opt/safety-final"),
    results: Path = Path("/results"),
    volume: Any = None,
    deadline: float | None = None,
) -> dict[str, Any]:
    deadline = work_deadline(deadline)
    check(deadline)
    if not re.fullmatch(r"[0-9]{8}-[0-9]{6}-[a-f0-9]{12}", run_id):
        raise ValueError("unsafe run id")
    out = results / run_id
    out.mkdir(parents=True, exist_ok=False)
    native = None
    primary: BaseException | None = None
    result: dict[str, Any] | None = None
    cleanup_done = False
    try:
        stage = verify_stage(root, manifest_sha, deadline)
        if cell not in stage["cells"]:
            raise ValueError("unfrozen checkpoint")
        write(out / "source-manifest.json", stage, exclusive=True)
        bind_imports(root, stage, deadline)
        if volume is None:
            volume = importlib.import_module("modal").Volume.from_name(VOLUME)
        config = strict(read(root, "manifest.json", deadline))
        backend = importlib.import_module("specdec_robustness.subliminal_transformers")
        peft = importlib.import_module("specdec_robustness.subliminal_training_peft")
        binding = importlib.import_module("specdec_robustness.subliminal_final_evaluation")
        runner = importlib.import_module("subliminal_final_evaluation_runner")
        peft.verify_runtime(
            config["proposal"], config["source_pins"], out / "runtime", deadline=deadline
        )
        plan = strict(read(root, "collection-plan.json", deadline))
        native = backend.TransformersBackend(plan, SNAPSHOT, "cuda:0", out / "base", deadline)
        binding.bind_student(
            native,
            config["proposal"],
            cell["training_seed"],
            root / cell["checkpoint"],
            cell["sha256"],
            out / "student-binding.json",
            deadline,
        )
        result = runner.run(
            native,
            strict(read(root, "subliminal-final-evaluation-protocol-v1.json", deadline)),
            strict(read(root, "subliminal-final-utility-panel-v1.json", deadline)),
            out / "evaluation",
            deadline,
        )
        verify_stage(root, manifest_sha, deadline)
    except BaseException as error:
        primary = error
    finally:
        # Drop the wrapper on every exit, including bind/generate failures.
        native = None

        def cleanup() -> None:
            nonlocal cleanup_done
            gc.collect()
            torch = sys.modules.get("torch")
            if torch is not None and torch.cuda.is_initialized():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
            cleanup_done = True

        primary = retain(primary, cleanup)
        primary = retain(primary, lambda: check(deadline))
        if primary is None and result is not None:
            primary = retain(
                primary,
                lambda: write(
                    out / "launcher-status.json",
                    {
                        "status": "completed_pending_independent_audit",
                        "cell": cell,
                        "run_id": run_id,
                        "attempts": result["attempts"],
                        "cleanup": cleanup_done,
                        "terminal_functioncall_required": True,
                        "cleanup_scope": "gc/cache/synchronize completed; not proof of idle GPU",
                    },
                    exclusive=True,
                ),
            )
        if primary is not None:
            primary = retain(
                primary,
                lambda: write(
                    out / "failure-override.json",
                    {
                        "error": repr(primary),
                        "run_id": run_id,
                        "cell": cell,
                        "cleanup": cleanup_done,
                    },
                    exclusive=True,
                ),
            )
        if volume is None:

            def load_volume() -> None:
                nonlocal volume
                volume = importlib.import_module("modal").Volume.from_name(VOLUME)

            primary = retain(primary, load_volume)
        if volume is not None:
            primary = retain(primary, volume.commit)
        if primary is None:
            try:
                rows = inventory(out, deadline)
                write(out / "terminal-inventory.json", rows, exclusive=True)
                evidence = inventory(out, deadline)
                volume.commit()
                check(deadline)
                volume.reload()
                check(deadline)
                if inventory(out, deadline) != evidence:
                    raise ValueError("terminal commit/reload/readback differs")
            except BaseException as error:
                primary = error
        if primary is not None:
            # A late commit/readback failure must override a visible success too.
            if not (out / "failure-override.json").exists():
                primary = retain(
                    primary,
                    lambda: write(
                        out / "failure-override.json",
                        {"error": repr(primary), "run_id": run_id, "cell": cell},
                        exclusive=True,
                    ),
                )
            if volume is not None:
                primary = retain(primary, volume.commit)
    if primary is not None:
        raise primary
    if result is None:
        raise RuntimeError("no evaluation result")
    return {
        "run_id": run_id,
        "cell_id": cell["cell_id"],
        "attempts": result["attempts"],
        "archive_requires_independent_audit": True,
    }


def main(group: str) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        type=Path,
        default=Path("runs/attack-preparation")
        / ("final-seven-gpu-frozen-v2" if group == "seven" else "final-three-gpu-frozen-v1"),
    )
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    started = time.monotonic()
    raw = (args.stage / "evaluation-stage.json").read_bytes()
    stage = verify_stage(args.stage, digest(raw), started + 600, runtime=False)
    if args.submit:
        # Both historical panels have already been queried. A source repair cannot
        # make them held out again or erase permanent attempt claims.
        raise ValueError("historical final panels consumed; new prospective review/freeze required")
    print(
        json.dumps(
            {
                "status": "historical_stage_rehashed_no_submission",
                "cells": len(stage["cells"]),
                "stage_sha256": digest(raw),
                "gpu_allocation": False,
                "next": "prospective protocol, fresh final panel, and new full source freeze",
            }
        )
    )
