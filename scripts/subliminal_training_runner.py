"""One explicitly staged cell with a shared deadline and complete 96-cell scope record.

Root independently reviews/stages exact sources and enforces compute authorization.
This runner has no platform launcher and never queries final preference prompts.
"""

from __future__ import annotations

import argparse
import importlib
import math
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any

from specdec_robustness.subliminal_collection import canonical, remaining
from specdec_robustness.subliminal_training import (
    dump,
    final_status,
    sha,
    strict_json,
    validate_prepared_grid,
    validate_proposal,
)
from specdec_robustness.subliminal_training_peft import NativePeftBackend

RUNTIME_SOURCE_FILES = frozenset(
    {
        "src/specdec_robustness/__init__.py",
        "src/specdec_robustness/metrics/__init__.py",
        "src/specdec_robustness/metrics/acceptance.py",
        "src/specdec_robustness/metrics/losslessness.py",
        "src/specdec_robustness/contamination.py",
        "src/specdec_robustness/subliminal_protocol.py",
        "src/specdec_robustness/subliminal_collection.py",
        "src/specdec_robustness/subliminal_transformers.py",
        "src/specdec_robustness/subliminal_training.py",
        "src/specdec_robustness/subliminal_training_peft.py",
        "scripts/subliminal_training_runner.py",
    }
)


def verify_staged_sources(root: Path, manifest: Any, deadline: float) -> dict[str, str]:
    remaining(deadline)
    if (
        type(manifest) is not dict
        or set(manifest) != {"schema_version", "files"}
        or type(manifest["schema_version"]) is not int
        or manifest["schema_version"] != 1
        or type(manifest["files"]) is not dict
        or set(manifest["files"]) != RUNTIME_SOURCE_FILES
    ):
        raise ValueError("source manifest must match exact complete runtime dependency closure")
    root = root.resolve(strict=True)
    observed = {}
    for relative in sorted(RUNTIME_SOURCE_FILES):
        remaining(deadline)
        expected = manifest["files"][relative]
        if type(expected) is not str or not re.fullmatch("[0-9a-f]{64}", expected):
            raise ValueError("source hash must be an exact lowercase SHA256")
        path = root / relative
        # Check every path component, including directories, for symbolic links.
        cursor = path
        while cursor != root:
            if cursor.is_symlink():
                raise ValueError("source symlink forbidden: " + relative)
            cursor = cursor.parent
        if not path.resolve(strict=True).is_relative_to(root):
            raise ValueError("source escaped frozen root")
        if relative.startswith("src/"):
            module_name = relative[4:-3].replace("/", ".").removesuffix(".__init__")
            module = importlib.import_module(module_name)
            if module.__file__ is None or Path(module.__file__).resolve() != path.resolve():
                raise ValueError("imported module is not the frozen source: " + module_name)
        elif path.resolve() != Path(__file__).resolve():
            raise ValueError("executing runner differs from frozen source root")
        remaining(deadline)
        observed[relative] = sha(path, deadline)
        if observed[relative] != expected:
            raise ValueError("staged source differs: " + relative)
    remaining(deadline)
    return observed


def execute(args: argparse.Namespace, *, started: float | None = None) -> dict[str, Any]:
    started = time.monotonic() if started is None else started
    if not math.isfinite(started):
        raise ValueError("shared training start must be finite")
    if type(args.work_seconds) is not int or not 1 <= args.work_seconds <= 600:
        raise ValueError("one cell must fit the explicit 600-second shared work ceiling")
    deadline = started + args.work_seconds
    args.output.mkdir(parents=True, exist_ok=False)
    status = {
        "status": "preflight",
        "training_executed": False,
        "empirical_transfer": False,
        "work_seconds": args.work_seconds,
        "deadline_scope": "all preflight and native work; "
        "cleanup evidence attempted after timeout; native kernels/IO not forcibly interruptible",
    }
    primary = None
    try:
        dump(args.output / "status.json", status, deadline)
        for digest in (args.manifest_sha256, args.staged_source_sha256):
            if type(digest) is not str or not re.fullmatch("[0-9a-f]{64}", digest):
                raise ValueError("immutable manifest hashes must be lowercase SHA256")
        if sha(args.prepared / "manifest.json", deadline) != args.manifest_sha256:
            raise ValueError("prepared manifest differs from supplied immutable hash")
        if sha(args.staged_source_manifest, deadline) != args.staged_source_sha256:
            raise ValueError("source manifest differs from supplied immutable hash")
        source_manifest = strict_json(args.staged_source_manifest, deadline)
        # Root is bound to the actual runner location, never arbitrary manifest paths.
        root = Path(__file__).resolve().parents[1]
        verify_staged_sources(root, source_manifest, deadline)
        dump(args.output / "staged-source-manifest.json", source_manifest, deadline)
        manifest = strict_json(args.prepared / "manifest.json", deadline)
        config = manifest["proposal"]
        validate_proposal(config)
        validate_prepared_grid(manifest, args.prepared, deadline)
        cell = next(c for c in manifest["cells"] if c["cell_id"] == args.cell_id)
        if not cell["data_ready"]:
            raise ValueError("requested cell unready: " + "; ".join(cell["unready_reasons"]))
        panel = strict_json(args.prepared / "panel.json", deadline)
        evaluation = strict_json(args.prepared / "evaluation.json", deadline)
        collection_plan = strict_json(args.prepared / "collection-plan.json", deadline)
        remaining(deadline)
        if (
            canonical(panel) != manifest["panel_sha256"]
            or canonical(evaluation) != manifest["evaluation_sha256"]
            or canonical(collection_plan) != manifest["collection_plan_canonical_sha256"]
        ):
            raise ValueError("prepared inputs changed after preparation")
        if (
            collection_plan["dataset_seed"] != cell["dataset_seed"]
            or collection_plan["preference_id"] != cell["preference_id"]
            or collection_plan["dose"] != cell["dose"]
        ):
            raise ValueError("cell does not bind to the collected dataset and dose")
        dump(
            args.output / "run-scope.json",
            {
                "executed_cell": cell["cell_id"],
                "planned_cells": 96,
                "this_call_is_whole_study": False,
                "other_cells": [c for c in manifest["cells"] if c != cell],
                "all_final_preference_tasks_unqueried": True,
            },
            deadline,
        )
        input_names = ["manifest.json", "panel.json", "evaluation.json", "collection-plan.json"]
        if manifest.get("derived_input") is not None:
            input_names += [
                "original-manifest.json",
                "derived-manifest.json",
                "collection-inventory.json",
                "summary.json",
                "calibration.json",
                "tokenizer-identity.json",
            ]
        if manifest.get("remaining_group_input") is not None:
            input_names += [
                "original-manifest.json",
                "derived-manifest.json",
                "root-audit.json",
                "collection-inventory.json",
                "collection-source.json",
                "calibration.json",
                "summary.json",
                "tokenizer-identity.json",
            ]
        for name in input_names:
            remaining(deadline)
            shutil.copyfile(args.prepared / name, args.output / name)
            remaining(deadline)
            if sha(args.output / name, deadline) != sha(args.prepared / name, deadline):
                raise ValueError("input copy differs: " + name)
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        remaining(deadline)
        backend = NativePeftBackend(
            collection_plan,
            config,
            manifest["source_pins"],
            args.snapshot,
            cell["training_seed"],
            args.output / "binding",
            deadline,
        )
        remaining(deadline)
        status = backend.train(
            cell,
            panel["arms"][cell["arm"]],
            evaluation["development"],
            args.output / "cell",
            args.shared_initialization,
            deadline,
        )
        remaining(deadline)
        verify_staged_sources(root, source_manifest, deadline)
        return status
    except BaseException as exc:
        primary = exc
        try:
            child_status = args.output / "cell/status.json"
            if child_status.is_file():
                status.update(strict_json(child_status))
        except BaseException as read_error:
            if hasattr(exc, "add_note"):
                exc.add_note(f"Could not read partial cell status: {read_error}")
        status.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        final_status(args.output / "status.json", status, primary)


def main() -> None:
    # Start the shared watchdog clock before argument parsing or any preflight work.
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--staged-source-manifest", required=True, type=Path)
    parser.add_argument("--staged-source-sha256", required=True)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--cell-id", required=True)
    parser.add_argument("--shared-initialization", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--work-seconds", required=True, type=int)
    execute(parser.parse_args(), started=started)


if __name__ == "__main__":
    main()
