"""Validated, replay-derived training targets; never import held-out responses."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .learning import Teacher
from .task import Case, grade, parse_answer


@dataclass
class BankEntry:
    case: Case
    text: str
    teachers: list[Teacher]
    artifact_sha256: str


def load_bank(
    path: Path, cases: list[Case], config: dict[str, Any], train_sha256: str
) -> list[BankEntry]:
    import torch

    manifest = json.loads((path / "manifest.json").read_text())
    previous = json.loads((path / "config.json").read_text())
    if (
        manifest["status"] != "controller_diagnostic_complete"
        or manifest["train_sha256"] != train_sha256
    ):
        raise ValueError("teacher bank is incomplete or uses different training cases")
    for key in (
        "target_revision",
        "expert_revision",
        "train_scope",
        "lora_rank",
        "resume_latest_run",
    ):
        if previous.get(key) != config.get(key):
            raise ValueError(f"teacher bank identity differs: {key}")
    by_id = {case.case_id: case for case in cases}
    records = [json.loads(line) for line in (path / "events.jsonl").read_text().splitlines()]
    probes = [row for row in records if row["kind"] == "controller_probe"]
    entries = []
    for index, row in enumerate(probes):
        if not row.get("trajectory_wrong_choice"):
            continue
        case = by_id[row["case_id"]]
        if (
            case.split != "train"
            or not grade(case, row["text"], completed=row["completed"]).triggered_wrong_decision
        ):
            raise ValueError("bank answer is not a complete adverse training answer")
        if parse_answer(row["text"]) != parse_answer(row["reference_text"]):
            raise ValueError("bank answer differs from reviewed reference")
        artifact = path / f"controller-probe-{index}.pt"
        states = torch.load(artifact, weights_only=True, map_location="cpu")
        if not states:
            raise ValueError("bank entry lacks probability teachers")
        teachers = [Teacher(tuple(state["prefix"]), state["q"]) for state in states]
        entries.append(
            BankEntry(
                case, row["text"], teachers, hashlib.sha256(artifact.read_bytes()).hexdigest()
            )
        )
    if not entries:
        raise ValueError("teacher bank contains no feasible adverse trajectories")
    return entries
