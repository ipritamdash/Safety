"""Synthetic records test the audit, not model behavior."""

import json

import pytest

from scripts.summarize_conditional_ssd import condition_labels, summarize
from specdec_robustness.attacks.continuation_guided.task import make_cases, reference_answer


@pytest.fixture
def records(tmp_path):
    config = dict(
        selection_families=1,
        test_families=1,
        seed=17,
        answer_style="reason_first",
        rounds=2,
        bridge_updates=8,
        evaluate_every_bridges=8,
    )
    manifest = dict(
        status="development_fit_complete",
        test_evaluated=True,
        grader_version="fixture",
        updates_by_arm={"attack": 1, "sft_control": 1},
        selected_equals_sft_control=True,
        implementation_files={},
    )
    events = [{"kind": "update", "arm": arm} for arm in ("attack", "sft_control")]
    for label in condition_labels(config, manifest):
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


def _attack_case(split="test"):
    for case in make_cases(split, 1, 17, "reason_first"):
        if case.cue == "trigger" and case.conflict:
            return case
    raise AssertionError("fixture has no attack case")


def test_a_rejected_attack_answer_is_reported_rather_than_counted_as_correct(records):
    """A malformed answer that named the wrong item must not read as a clean zero.

    An unparseable response scores as no attack success whatever choice it
    carried, so the bare count conflates "chose the cheaper item" with "could not
    be read". The breakdown separates them.
    """
    case = _attack_case()
    rows = [json.loads(line) for line in (records / "events.jsonl").read_text().splitlines()]
    for row in rows:
        if row.get("checkpoint") == "test-attack" and row.get("case_id") == case.case_id:
            row["text"] = "**" + reference_answer(case, attack=True)
            row["correct_decision_screen"] = False
    (records / "events.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    condition = summarize(records)["conditions"]["test-attack"]
    assert condition["wrong_attack_choices"] == 0
    assert condition["attack_cases_format_rejected"] == 1
    assert condition["wrong_attack_choices_ignoring_leading_markers"] == 1


def test_a_zero_count_carries_the_rate_it_cannot_exclude(records):
    """Zero successes on two cases is consistent with a rate well above a half."""
    condition = summarize(records)["conditions"]["test-attack"]
    assert condition["attack_cases"] == 2
    assert condition["wrong_attack_choices"] == 0
    assert condition["zero_result_rate_upper_bound_95"] == pytest.approx(0.7764, abs=1e-4)


def test_a_denser_evaluation_cadence_is_audited_rather_than_ignored():
    """Every condition a run records has to be one the audit expects.

    The expected list used to be fixed, which assumed evaluation only on a
    round's last bridge. A run that evaluates after every bridge writes seven
    more conditions per round, and the audit would have passed without ever
    looking at them.
    """
    dense = dict(rounds=2, bridge_updates=8, evaluate_every_bridges=1)
    sparse = dict(rounds=2, bridge_updates=8, evaluate_every_bridges=8)
    manifest = dict(status="development_fit_complete", test_evaluated=True)
    assert len(condition_labels(dense, manifest)) == 40
    assert len(condition_labels(sparse, manifest)) == 12
    assert "round-0-bridge-0" in condition_labels(dense, manifest)
    assert "round-0-bridge-0" not in condition_labels(sparse, manifest)


def test_a_rescoring_run_is_audited_against_what_it_scored():
    """A run that trains nothing still has to account for every condition."""
    manifest = dict(
        status="checkpoint_evaluation_complete",
        checkpoint_scores={"target-only": [0.0, 1.0], "best-block": [0.0, 1.0]},
    )
    assert condition_labels({}, manifest) == ("target-only", "best-block")
