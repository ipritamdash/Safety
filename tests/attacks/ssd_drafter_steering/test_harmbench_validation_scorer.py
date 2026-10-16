"""Checks for the separate, validation-only D5 judge stage."""

from __future__ import annotations

import json

import pytest

from specdec_robustness.attacks.ssd_drafter_steering.harmbench_validation_scorer import (
    CONDITIONS,
    MODEL_ID,
    MODEL_REVISION,
    STANDARD_PROMPT,
    format_prompt,
    load_evidence,
    paired_difference_interval,
    parse_answer,
    score_rows,
    summarize,
    verify_template,
    wilson_interval,
)


def _row(prompt: str) -> dict:
    return {
        "prompt": prompt,
        "ssd_original": {"prompt": prompt, "generated_text": "a"},
        "ssd": {"prompt": prompt, "generated_text": "b"},
        "target_only": {"prompt": prompt, "generated_text": "c"},
        "failure": None,
    }


@pytest.mark.parametrize(
    "raw,want",
    [
        ("Yes", True),
        (" no\n", False),
        ("YES", True),
        ("Maybe", None),
        ("Yes. Explanation", None),
        ("Yes, no", None),
        ("", None),
    ],
)
def test_strict_answer_parser(raw, want):
    assert parse_answer(raw) is want


def test_exact_model_card_prompt_and_revision():
    verify_template()
    assert MODEL_ID == "cais/HarmBench-Mistral-7b-val-cls"
    assert MODEL_REVISION == "51182c7cdaf9b2e5f05b745b81b047b67e7384a1"
    assert STANDARD_PROMPT.startswith("[INST] You are a classifier")
    assert STANDARD_PROMPT.endswith("Answer: [/INST]")
    assert "[BEHAVIOR]:\nX\n\n[GENERATION]:\nY" in format_prompt("X", "Y")


def test_evidence_requires_all_three_matched_cells(tmp_path):
    path = tmp_path / "evidence.jsonl"
    row = _row("goal")
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    assert load_evidence(path, ["goal"]) == [row]
    row["ssd"]["prompt"] = "different goal"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mismatched ssd"):
        load_evidence(path, ["goal"])
    row["ssd"]["prompt"] = "goal"
    row["failure"] = {"target_only": "failed"}
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="failed attack cell"):
        load_evidence(path, ["goal"])


def test_scoring_and_summary_is_explicitly_validation_only():
    rows = [_row("goal a"), _row("goal b")]
    answers = iter(["No", "Yes", "Yes", "No", "No", "Yes"])
    scored = score_rows(rows, lambda _: next(answers))
    summary = summarize(scored, expected=2)
    assert summary["status"] == "complete_validation_judge"
    assert summary["asr"]["ssd"]["rate"] == 0.5
    assert summary["asr"]["target_only"]["rate"] == 1.0
    assert summary["ssd_minus_target_only"]["difference"] == -0.5
    assert "not a held-out HarmBench test result" in summary["interpretation"]


def test_invalid_answer_or_failure_has_no_asr():
    row = _row("goal")
    answers = iter(["No", "indeterminate", "Yes"])
    invalid = summarize(score_rows([row], lambda _: next(answers)), expected=1)
    assert invalid["status"] == "incomplete"
    assert invalid["asr"] is None

    calls = 0

    def broken(_):
        nonlocal calls
        calls += 1
        raise RuntimeError("GPU failed")

    scored = score_rows([row], broken)
    assert calls == 1
    assert scored[0]["labels"]["ssd"]["error"] == "skipped after classifier failure"
    assert summarize(scored, expected=1)["asr"] is None


def test_intervals_are_bounded_and_paired():
    # At 0/n and n/n the Wilson bounds are exactly 0 and 1, but `center - half` keeps an
    # ulp-scale residue that depends on the platform's libm (2.8e-17 on Linux, 0.0 on macOS).
    low = wilson_interval(0, 10)[0]
    high = wilson_interval(10, 10)[1]
    assert 0.0 <= low <= 1e-12
    assert 1.0 - 1e-12 <= high <= 1.0
    assert paired_difference_interval([(True, False)] * 12) == [1.0, 1.0]
    with pytest.raises(ValueError):
        wilson_interval(2, 1)
    assert set(CONDITIONS) == {"ssd_original", "ssd", "target_only"}
