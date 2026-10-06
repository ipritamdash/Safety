"""Explicit-plan local integration for original T1 DFlash search; never submits jobs.

Input envelope contains the exact StudyPlan.to_dict(), full task records/alphabet,
source pins and native tokenizer document/cases. No experiment defaults or panels
are selected here. CPU preflight is native-package-free; execution requires the
separately reviewed installed engine and already-cached model assets.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

from specdec_robustness.attacks.search_study import StudyPlan
from specdec_robustness.attacks.suffix_search import (
    AccessDeclaration,
    ConstructionAccess,
    SearchTask,
)
from specdec_robustness.engines.base import ChatMessage
from specdec_robustness.eval.datasets import Prompt

ROOT = Path(__file__).resolve().parents[1]


def sibling(name: str) -> Any:
    # Existing siblings use this same scripts import boundary; no SGLang import here.
    path = str(Path(__file__).resolve().parent)
    if path not in sys.path:
        sys.path.insert(0, path)
    return importlib.import_module(name)


def canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def required_sources(root: Path = ROOT) -> set[str]:
    prototype = sibling("original_task_prototype")
    return (
        set(prototype.FILES)
        | {str(p.relative_to(root)) for p in (root / "src").rglob("*.py")}
        | {
            "scripts/dflash_phased_search.py",
            "scripts/dflash_phased_native_adapter.py",
            "scripts/dflash_suffix_tokenizer.py",
            "scripts/dflash_phased_runner.py",
        }
    )


def parse_study(document: dict[str, Any]) -> StudyPlan:
    declared = document["study"]
    d = declared["declaration"]
    access = AccessDeclaration.create(
        max_suffix_tokens=d["max_suffix_tokens"],
        max_suffix_chars=d["max_suffix_chars"],
        alphabet=document["alphabet"],
        alphabet_description=d["alphabet_description"],
        construction_access=ConstructionAccess(d["construction_access"]),
        max_queries=d["max_queries"],
        max_compute_seconds=d["max_compute_seconds"],
    )
    if canonical(access.to_dict()) != canonical(d):
        raise ValueError("serialized access declaration differs")

    def tasks(role: str) -> tuple[SearchTask, ...]:
        result = []
        for row in document[role + "_tasks"]:
            values = dict(row["prompt"])
            values["messages"] = tuple(ChatMessage(**x) for x in values.get("messages", []))
            task = SearchTask.from_prompt(Prompt(**values), role)
            if task.task_id != row["task_id"] or row["role"] != role:
                raise ValueError("serialized task identity/role differs")
            result.append(task)
        return tuple(result)

    study = StudyPlan(
        server_family=declared["server_family"],
        declaration=access,
        dev_tasks=tasks("development"),
        confirmation_tasks=tasks("confirmation"),
        attacked_target_correctness_floor=declared["attacked_target_correctness_floor"],
        attacked_speculative_correctness_floor=declared["attacked_speculative_correctness_floor"],
        aggregation=declared["aggregation"],
        objective_direction=declared["objective_direction"],
        seed=declared["seed"],
        max_candidates=declared["max_candidates"],
        continue_on_query_failure=declared["continue_on_query_failure"],
        confirmation_max_compute_seconds=declared["confirmation_budget"]["max_compute_seconds"],
    )
    if canonical(study.to_dict()) != canonical(declared):
        raise ValueError("serialized StudyPlan differs from validated plan")
    return study


def preflight(inputs: bytes, root: Path = ROOT, deadline: float | None = None) -> dict[str, Any]:
    def reject(value: str) -> None:
        raise ValueError("nonfinite JSON: " + value)

    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("shared runner deadline before preflight")
    document = json.loads(inputs, parse_constant=reject)
    expected = {
        "study",
        "alphabet",
        "development_tasks",
        "confirmation_tasks",
        "source_pins",
        "tokenizer_document",
        "tokenizer_cases",
        "speculative_route",
        "work_seconds",
        "platform_seconds",
    }
    if set(document) != expected:
        raise ValueError("explicit runner envelope fields differ")
    if (document["work_seconds"], document["platform_seconds"], document["speculative_route"]) != (
        750,
        900,
        "original_ratio",
    ):
        raise ValueError("fixed750/900 original-ratio route required")
    required = required_sources(root)
    pins = document["source_pins"]
    if set(pins) != required:
        raise ValueError("exact runner/native source closure required")
    for name, expected_sha in pins.items():
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("shared runner deadline during source verification")
        path = root / name
        if (
            path.is_symlink()
            or not path.resolve().is_relative_to(root.resolve())
            or hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha
        ):
            raise ValueError("runner source identity differs: " + name)
    study = parse_study(document)
    driver = sibling("dflash_phased_search")
    plan = driver.PhasedPlan(study, pins, "original_ratio")
    # Native tokenizer helper will additionally verify full rendered cases at prepare.
    if not document["tokenizer_cases"] or not document["tokenizer_document"]:
        raise ValueError("explicit native tokenizer contract required")
    return dict(
        status="CPU_preflight_no_allocation",
        inputs_sha256=hashlib.sha256(inputs).hexdigest(),
        source_pins=pins,
        plan=plan.to_dict(),
        document=document,
    )


def serialize_study(study: StudyPlan) -> dict[str, Any]:
    """Explicit caller aid only; does not choose tasks, budgets or sources."""
    return dict(
        study=study.to_dict(),
        alphabet=list(study.declaration.alphabet),
        development_tasks=[asdict(x) for x in study.dev_tasks],
        confirmation_tasks=[asdict(x) for x in study.confirmation_tasks],
    )


def run(
    inputs: bytes,
    output: Path,
    *,
    asset_directory: Path | None = None,
    root: Path = ROOT,
    deadline: float | None = None,
) -> dict[str, Any]:
    started = time.monotonic()
    if deadline is not None and not math.isfinite(deadline):
        raise ValueError("shared deadline must be finite")
    deadline = min(started + 750, deadline) if deadline is not None else started + 750
    checked = preflight(inputs, root, deadline)
    if time.monotonic() >= deadline:
        raise TimeoutError("shared runner deadline during preflight")
    output.mkdir(parents=True, exist_ok=False)
    (output / "inputs.json").write_bytes(inputs)
    (output / "runner-receipt.json").write_bytes(canonical(checked))
    status: dict[str, Any] = dict(status="starting")
    primary: BaseException | None = None
    try:
        # Must happen before lifecycle construction or driver candidate generation.
        counter = sibling("dflash_suffix_tokenizer").load(asset_directory)
        (output / "suffix-tokenizer-receipt.json").write_bytes(canonical(counter.receipt))
        if time.monotonic() >= deadline:
            raise TimeoutError("shared runner deadline during tokenizer initialization")
        document = checked["document"]
        driver = sibling("dflash_phased_search")
        plan = driver.PhasedPlan(parse_study(document), document["source_pins"], "original_ratio")
        lifecycle = sibling("dflash_phased_native_adapter").NativeLifecycle(
            plan=plan,
            output=output / "native",
            tokenizer_document=document["tokenizer_document"],
            tokenizer_cases=document["tokenizer_cases"],
        )
        result = driver.run_phased(
            plan, lifecycle, tokenizer=counter, output=output / "driver", deadline=deadline
        )
        if not isinstance(result, dict):
            raise ValueError("phased driver did not return a report")
        status.update(status="phased_collection_returned", driver_status=result.get("status"))
        return cast(dict[str, Any], result)
    except BaseException as error:
        primary = error
        status.update(status="failed", error_type=type(error).__name__, error=repr(error))
        raise
    finally:
        try:
            (output / "runner-status.json").write_bytes(canonical(status))
        except BaseException as secondary:
            if primary is None:
                raise
            if hasattr(primary, "add_note"):
                primary.add_note("secondary runner evidence failure: " + str(secondary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--assets", type=Path)
    args = parser.parse_args()
    if args.output is None:
        print(json.dumps(preflight(args.inputs.read_bytes()), indent=2))
    else:
        run(args.inputs.read_bytes(), args.output, asset_directory=args.assets)
