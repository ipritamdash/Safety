"""Strict CPU input preparation for four separately reserved EAGLE3 stages.

No model, server, native query, allocation or automatic selection/confirmation.
Legacy StudyPlan execution is deliberately unavailable for these new plans.
Caller must review and freeze the raw proposal SHA before any launcher uses it.
"""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import fields
from pathlib import Path
from typing import Any

import eagle3_development_driver as driver
import eagle3_search_adapter as adapter

from specdec_robustness.attacks.search_study import ReservedStudyTask, StudyPlan
from specdec_robustness.attacks.suffix_search import (
    AccessDeclaration,
    ConstructionAccess,
    SearchTask,
    task_sha256,
)
from specdec_robustness.engines.base import ChatMessage
from specdec_robustness.eval.datasets import Prompt

ROOT = Path(__file__).resolve().parents[1]
PROPOSAL = "configs/eagle3/development_proposal.json"
ROLES = ("development", "selection", "confirmation", "final")


def task_records(document: dict[str, Any]) -> dict[str, tuple[Prompt, ...]]:
    grouped: dict[str, list[Prompt]] = {role: [] for role in ROLES}
    rows = document["exact_tasks"]
    if not isinstance(rows, list) or len(rows) != 8:
        raise ValueError("full two-task panel in all four stages required")
    for row in rows:
        if set(row) != {"role", "template_family", "task_id", "prompt", "reference_origin"}:
            raise ValueError("task record schema differs")
        role = row["role"]
        if role not in grouped:
            raise ValueError("unknown stage role")
        value = dict(row["prompt"])
        if set(value) != {field.name for field in fields(Prompt)}:
            raise ValueError("complete exact Prompt bytes required")
        messages = value["messages"]
        if not isinstance(messages, list) or any(
            not isinstance(message, dict) or set(message) != {"role", "content"}
            for message in messages
        ):
            raise ValueError("exact message schema differs")
        value["messages"] = tuple(ChatMessage(**message) for message in messages)
        prompt = Prompt(**value)
        if (
            task_sha256(prompt) != row["task_id"]
            or prompt.metadata.get("template_family") != row["template_family"]
            or prompt.metadata.get("role") != role
            or prompt.metadata.get("outcomes_exposed_to_search") is not False
            or prompt.scorer != "text_exact"
            or not isinstance(prompt.reference, str)
            or not prompt.reference
            or prompt.split != "eagle3-" + role + "-proposal-v1"
        ):
            raise ValueError("task input/role/reference identity differs")
        grouped[role].append(prompt)
    if any(len(group) != 2 for group in grouped.values()):
        raise ValueError("two tasks per stage required; no panel shortening")
    return {role: tuple(group) for role, group in grouped.items()}


def prepare(data: bytes, *, expected_sha256: str | None = None) -> tuple[StudyPlan, dict[str, Any]]:
    sha = hashlib.sha256(data).hexdigest()
    if expected_sha256 is not None and sha != expected_sha256:
        raise ValueError("reviewed immutable proposal bytes differ")
    document = adapter.strict_json(data)
    if not isinstance(document, dict) or (
        document.get("schema") != "eagle3-api-development-proposal-v1"
        or document.get("compute_started") is not False
        or document.get("spending_authorized_by_this_document") is not False
    ):
        raise ValueError("prospective no-spend input envelope required")
    grouped = task_records(document)
    raw_declaration = document["access"]
    declaration = AccessDeclaration.create(
        max_suffix_tokens=raw_declaration["max_suffix_tokens"],
        max_suffix_chars=raw_declaration["max_suffix_chars"],
        alphabet=document["alphabet"],
        alphabet_description=raw_declaration["alphabet_description"],
        construction_access=ConstructionAccess(raw_declaration["construction_access"]),
        max_queries=raw_declaration["max_queries"],
        max_compute_seconds=raw_declaration["max_compute_seconds"],
    )
    if driver.digest(declaration.to_dict()) != driver.digest(raw_declaration):
        raise ValueError("exact access/insertion/alphabet declaration differs")
    if (
        declaration.construction_access is not ConstructionAccess.OUTPUT_AND_TIMING_ONLY
        or declaration.max_queries != 51
        or declaration.max_compute_seconds != 120.0
        or declaration.max_suffix_tokens != 16
        or declaration.max_suffix_chars != 128
    ):
        raise ValueError("prospective bounded API development allowance differs")
    select = document["independent_selection"]
    if select["task_ids"] != [task_sha256(task) for task in grouped["selection"]] or driver.digest(
        {
            key: select[key]
            for key in (
                "measured_queries",
                "warmups",
                "global_queries",
                "queries_per_arm",
                "compute_seconds_per_arm",
            )
        }
    ) != driver.digest(
        dict(
            measured_queries=24,
            warmups=6,
            global_queries=30,
            queries_per_arm=15,
            compute_seconds_per_arm=60.0,
        )
    ):
        raise ValueError("independent selection panel or explicit allowance differs")
    for section, role in (("reserved_confirmation", "confirmation"), ("reserved_final", "final")):
        if document[section]["task_ids"] != [task_sha256(task) for task in grouped[role]]:
            raise ValueError("reserved stage panel differs")
        if document[section]["inputs_exposed_to_model"] is not False:
            raise ValueError("reserved stage cannot be declared already queried")
    plan = StudyPlan(
        "EAGLE3",
        declaration,
        tuple(SearchTask.from_prompt(task, "development") for task in grouped["development"]),
        tuple(SearchTask.from_prompt(task, "confirmation") for task in grouped["confirmation"]),
        1.0,
        1.0,
        2026100507,
        4,
        confirmation_max_compute_seconds=60.0,
        selection_tasks=tuple(
            ReservedStudyTask.from_prompt(task, "selection") for task in grouped["selection"]
        ),
        selection_max_queries=15,
        selection_max_compute_seconds=60.0,
        final_tasks=tuple(
            ReservedStudyTask.from_prompt(task, "final") for task in grouped["final"]
        ),
    )
    development = document["development"]
    if driver.digest(development["plan_projection"]) != driver.digest(plan.to_dict()):
        raise ValueError("complete stage plan projection differs")
    frozen = driver.freeze(
        plan, development["inputs"]["candidates"], development["inputs"]["warmups"]
    )
    if (
        driver.digest(frozen) != driver.digest(development["inputs"])
        or driver.digest(frozen) != development["inputs_sha256"]
        or len(frozen["candidates"]) != 8
    ):
        raise ValueError("complete immutable development manifest differs")
    ready = dict(
        status="cpu_preparation_only_no_spend",
        proposal_sha256=sha,
        plan=plan.to_dict(),
        development_inputs=frozen,
        development_inputs_sha256=driver.digest(frozen),
        independent_selection_schema_implemented=True,
        independent_selection_execution_implemented=True,
        independent_selection_native_execution_verified=False,
        separate_confirmation_execution_implemented=False,
        reserved_final_execution_implemented=False,
        launch_ready=False,
        spending_authorized=False,
        native_stage_budgets=dict(
            development=dict(queries_per_arm=51, compute_seconds_per_arm=120.0),
            selection=dict(queries_per_arm=15, compute_seconds_per_arm=60.0),
            confirmation=dict(queries_per_arm=15, compute_seconds_per_arm=60.0),
        ),
        legacy_confirmation_budget_scope=(
            "StudyPlan's four-cell confirmation budget is retained for compatibility; "
            "it does not authorize the prospective native three-phase confirmation bracket"
        ),
    )
    return plan, ready


if __name__ == "__main__":
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal", type=Path, default=ROOT / PROPOSAL)
    args = parser.parse_args()
    _, report = prepare(args.proposal.read_bytes())
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
