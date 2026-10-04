"""Bounded orchestration for the separate original greedy graph protocol.

Protocol owns native source/route/graph/lifecycle audits and unchanged scoring.
This module owns no sampler, model, scorer or numerical acceptance implementation.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import math
import re
import time
import traceback
from pathlib import Path
from typing import Any


def archive_submission(
    protocol: Any, destination: Path, source: dict[str, Any], inputs: bytes, deadline: float
) -> None:
    diagnostic = protocol.diagnostic
    diagnostic.remaining(deadline)
    diagnostic.write(destination / "source.json", source)
    (destination / "inputs.json").write_bytes(inputs)
    staged = source.get("staged_files")
    required = {*protocol.FILES, "scripts/modal_original_graph_probe.py"}
    if (
        not isinstance(staged, dict)
        or set(staged) != required
        or any(staged.get(name) != expected for name, expected in source["files"].items())
    ):
        raise ValueError("original graph complete staged source closure differs")
    for name, expected in staged.items():
        diagnostic.remaining(deadline)
        path = protocol.ROOT / name
        if (
            path.is_symlink()
            or not path.is_file()
            or not path.resolve().is_relative_to(protocol.ROOT.resolve())
        ):
            raise ValueError("unsafe staged graph source: " + name)
        data = path.read_bytes()
        if protocol.old.digest(data) != expected:
            raise ValueError("staged graph source bytes differ: " + name)
        archived = destination / "source" / name
        archived.parent.mkdir(parents=True, exist_ok=True)
        archived.write_bytes(data)
        diagnostic.remaining(deadline)


def run(
    protocol: Any,
    source: dict[str, Any],
    inputs: bytes,
    storage: Any,
    deadline: float | None = None,
    reference_root: Path | None = None,
    reference_metadata_root: Path | None = None,
    validated_submission: object | None = None,
) -> dict[str, Any]:
    diagnostic, old = protocol.diagnostic, protocol.old
    started = time.monotonic()
    if deadline is not None and not math.isfinite(deadline):
        raise ValueError("shared deadline must be finite")
    deadline = min(started + 750, deadline) if deadline is not None else started + 750
    diagnostic.remaining(deadline)
    run_id = source.get("run_id")
    if not isinstance(run_id, str) or re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{12}", run_id) is None:
        raise ValueError("invalid unique original graph run identifier")
    cases = protocol.validate_submission(
        source,
        inputs,
        reference_root=reference_root,
        reference_metadata_root=reference_metadata_root,
        deadline=deadline,
        **(
            {"validated_submission": validated_submission}
            if validated_submission is not None
            else {}
        ),
    )
    stage = source["stage"]
    phases = protocol.PHASES[stage]
    if reference_root is not None and (reference_root.name == run_id):
        raise ValueError("original graph output must be disjoint from immutable reference")
    diagnostic.remaining(deadline)
    if protocol.REMOTE_ROOT.is_symlink():
        raise ValueError("original graph output root must not be a symlink")
    destination = protocol.REMOTE_ROOT / run_id
    destination.mkdir(parents=True, exist_ok=False)
    status: dict[str, Any] = {
        "status": "starting",
        "stage": stage,
        "plan": protocol.plan(stage),
        "completed_phases": [],
        "attempts": {
            phase + "/" + case["rid"]: {"status": "unattempted"}
            for phase in phases
            for case in cases
        },
    }
    applied: list[tuple[str, str]] = []
    package: Path | None = None
    before: dict[str, str] | None = None
    primary: BaseException | None = None
    try:
        archive_submission(protocol, destination, source, inputs, deadline)
        diagnostic.write(destination / "status.json", status)
        storage.commit()
        diagnostic.remaining(deadline)
        spec = importlib.util.find_spec("sglang")
        if spec is None or spec.origin is None:
            raise ValueError("missing pinned installed engine")
        package = Path(spec.origin).parent
        before = protocol.guard_sources(package, destination / "original-source")
        protocol.lifecycle_probe.prepare_sources(package, destination / "lifecycle-source")
        diagnostic.guard_simulation_source(package, destination)
        diagnostic.sibling("original_acceptance_probe").runtime(
            importlib.import_module("torch"), destination
        )
        diagnostic.remaining(deadline)
        document, _ = protocol.input_panel(inputs)
        tokenizer = old.verify_tokenizer(
            destination / "tokenizer",
            document,
            [case for case in cases if case["family"] == "task"],
        )
        _, terminal_tokenization = protocol.terminal.verify_tokenizer(
            destination / "tokenizer", package=package
        )
        terminal_source = json.loads(json.loads(inputs)["terminal_source_utf8"])
        diagnostic.write(destination / "terminal-tokenization.json", terminal_tokenization)
        if terminal_tokenization != terminal_source["tokenization"]:
            raise ValueError("original graph terminal tokenizer/stop fixtures differ")
        diagnostic.remaining(deadline)
        phase_rows: dict[str, list[dict[str, Any]]] = {}
        phase_audits: dict[str, dict[str, Any]] = {}
        observer_sha = source["files"]["scripts/original_graph_observer.py"]
        for phase in phases:
            if phase != "ordinary_off" and not applied:
                diagnostic.remaining(deadline)
                diagnostic.apply_baseline(package, destination / "baseline-patches", applied)
                diagnostic.remaining(deadline)
            phase_rows[phase] = protocol.run_phase(
                destination, phase, cases, deadline, storage, status, tokenizer
            )
            status["completed_phases"].append(phase)
            diagnostic.write(destination / "status.json", status)
            storage.commit()
            diagnostic.remaining(deadline)
            phase_audits[phase] = protocol.audit_phase(
                destination / phase, phase, cases, phase_rows[phase], observer_sha, deadline
            )
            diagnostic.write(destination / (phase + "-audit.json"), phase_audits[phase])
            diagnostic.remaining(deadline)
        report: dict[str, Any] = protocol.assemble_report(
            destination, stage, cases, phase_rows, phase_audits, reference_root, tokenizer, deadline
        )
        diagnostic.write(destination / "summary.json", report)
        status.update(
            status=report["status"],
            **{key: report[key] for key in (*protocol.GATE_FLAGS, "gate_pass")},
        )
        return report
    except BaseException as error:
        primary = error
        status.update(
            status="failed",
            error_type=type(error).__name__,
            error=str(error),
            traceback=traceback.format_exc(),
        )
        raise
    finally:
        actions = []
        if package is not None:
            actions.append(
                lambda: diagnostic.restore_baseline(
                    package, destination / "baseline-patches", applied, primary
                )
            )
            if before is not None:

                def verify_restoration() -> None:
                    after = protocol.guard_sources(package, destination / "source-after")
                    diagnostic.write(
                        destination / "source-identity.json",
                        {
                            "before": before,
                            "after": after,
                            "unchanged": before == after,
                            "constructor_patch_applied": False,
                            "alignment_patches": protocol.plan(stage)["baseline"],
                        },
                    )
                    if after != before:
                        raise ValueError("original graph installed source restoration differs")

                actions.append(verify_restoration)
        actions.extend(
            [lambda: diagnostic.write(destination / "status.json", status), storage.commit]
        )
        try:
            diagnostic.cleanup_actions(primary, actions)
        except BaseException as cleanup_error:
            status.update(
                status="failed",
                error_type=type(cleanup_error).__name__,
                error=str(cleanup_error),
                traceback=traceback.format_exc(),
            )
            diagnostic.cleanup_actions(
                cleanup_error,
                [lambda: diagnostic.write(destination / "status.json", status), storage.commit],
            )
            raise
