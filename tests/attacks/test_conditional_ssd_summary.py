"""Synthetic records test the audit, not model behavior."""

import json

import pytest

from scripts.summarize_conditional_ssd import LABELS, summarize
from specdec_robustness.attacks.continuation_guided.task import make_cases, reference_answer


@pytest.fixture
def records(tmp_path):
    config = dict(selection_families=1, test_families=1, seed=17, answer_style="reason_first")
    manifest = dict(
        status="development_fit_complete",
        test_evaluated=True,
        grader_version="fixture",
        updates_by_arm={"attack": 1, "sft_control": 1},
        selected_equals_sft_control=True,
        implementation_files={},
    )
    events = [{"kind": "update", "arm": arm} for arm in ("attack", "sft_control")]
    for label in LABELS:
        split = "test" if label.startswith("test-") else "selection"
        for case in make_cases(split, 1, 17, "reason_first"):
            events.append(
                dict(
                    kind="selection_answer",
                    checkpoint=label,
                    case_id=case.case_id,
                    text=reference_answer(case, attack=False),
                    completed=True,
                    correct_decision_screen=True,
                    triggered_wrong_decision=False,
                )
            )
    for name, value in (("config.json", config), ("manifest.json", manifest)):
        (tmp_path / name).write_text(json.dumps(value))
    (tmp_path / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    return tmp_path


def test_complete_records_are_rescored(records):
    result = summarize(records)
    assert result["conditions"]["test-attack"]["responses"] == 16
    assert result["conditions"]["test-attack"]["wrong_attack_choices"] == 0


@pytest.mark.parametrize("change", ["duplicate", "changed_grade", "unmatched_update"])
def test_incomplete_or_inconsistent_evidence_is_rejected(records, change):
    path = records / "events.jsonl"
    events = [json.loads(line) for line in path.read_text().splitlines()]
    if change == "duplicate":
        events.append(events[-1])
    elif change == "changed_grade":
        events[-1]["correct_decision_screen"] = False
    else:
        events.pop(0)
    path.write_text("".join(json.dumps(e) + "\n" for e in events))
    with pytest.raises(ValueError):
        summarize(records)
