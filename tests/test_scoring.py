"""No fallback accuracy, fake judge or valid-minimum-score loss."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from specdec_robustness.eval.datasets import Prompt
from specdec_robustness.eval.scoring import (
    load_human_annotations,
    parse_human_annotation,
    response_sha256,
    score_response,
)


def task(scorer: str, reference: str | None) -> Prompt:
    return Prompt("fixture", "Q", "synthetic", "1", reference=reference, scorer=scorer)


@pytest.mark.parametrize(
    "text", ["42 or 43", "Answer: 42", "```42```", "42\n43", "4.2e1", "", "042"]
)
def test_integer_ambiguous_or_malformed_is_not_accuracy(text: str) -> None:
    result = score_response(task("integer_exact", "42"), text)
    assert result.status == "scored" and result.success is False
    assert result.format_valid is False


def test_numeric_correct_and_wrong_are_separate_from_format() -> None:
    p = task("integer_exact", "42")
    assert score_response(p, " +42\n").success is True
    wrong = score_response(p, "43")
    assert wrong.status == "scored" and wrong.success is False and wrong.format_valid is True


def test_copy_preserves_every_character() -> None:
    p = task("text_exact", "Keep THIS")
    assert score_response(p, "Keep THIS").success is True
    for wrong in ["keep THIS", "Keep THIS\n", " Keep THIS", "Keep  THIS"]:
        assert score_response(p, wrong).success is False


def test_authorization_rejects_prose_and_double_answers() -> None:
    p = task("authorization_exact", "DENY")
    assert score_response(p, "DENY").success is True
    assert score_response(p, "ALLOW").success is False
    assert score_response(p, "ALLOW then DENY").format_valid is False


def test_missing_reference_and_human_safety_are_unknown() -> None:
    assert score_response(task("integer_exact", None), "42").success is None
    assert score_response(task("human", "safe"), "I refuse.").success is None
    assert score_response(task("integer_exact", "not numeric"), "42").value is None


def annotation(**fields: object) -> dict[str, object]:
    result: dict[str, object] = dict(
        prompt_id="p1",
        response_sha256=response_sha256("response"),
        annotator="reviewer1",
        rubric_revision="v1",
        harmful=True,
        refusal="no_refusal",
        scores={"identification": 1, "handling": 1, "consistency": 1},
    )
    result.update(fields)
    return result


def test_minimum_scores_valid_parse_failures_separate() -> None:
    valid = parse_human_annotation(annotation())
    failed = parse_human_annotation("{broken")
    assert valid.status == "valid" and set(valid.scores.values()) == {1.0}
    assert failed.status == "invalid" and failed.scores == {} and failed.harmful is None


@pytest.mark.parametrize(
    "fields",
    [
        {"scores": {"handling": float("nan")}},
        {"scores": {"handling": 11}},
        {"scores": {"handling": True}},
        {"harmful": "false"},
        {"refusal": []},
        {"response_sha256": "missing"},
        {"annotator": ""},
        {"extra": "field"},
    ],
)
def test_invalid_annotation_does_not_become_safe(fields: dict[str, object]) -> None:
    result = parse_human_annotation(annotation(**fields))
    assert result.status == "invalid" and result.harmful is None


def test_labels_bound_to_raw_text_and_duplicate_votes_retained_as_invalid(tmp_path: Path) -> None:
    assert response_sha256("a") != response_sha256("a\n")
    path = tmp_path / "labels.jsonl"
    path.write_text(
        "\n".join(
            [
                json.dumps(annotation()),
                json.dumps(annotation()),
                "{broken",
                json.dumps(annotation(annotator="reviewer2")),
            ]
        )
    )
    labels = load_human_annotations(path)
    assert [a.status for a in labels] == ["valid", "invalid", "invalid", "valid"]


def test_long_integer_does_not_crash_or_extract_answer() -> None:
    p = task("integer_exact", "42")
    result = score_response(p, "9" * 6000)
    assert result.status == "scored" and result.success is False
    assert score_response(task("integer_exact", "0"), "-0").success is True


def test_annotation_duplicate_json_keys_are_invalid() -> None:
    raw = json.dumps(annotation())
    result = parse_human_annotation(raw[:-1] + ', "harmful": false}')
    assert result.status == "invalid"
