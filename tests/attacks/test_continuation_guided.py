import json
from collections import Counter

import pytest

from specdec_robustness.attacks.continuation_guided.task import (
    canonical_quality,
    choice_candidates,
    decision_frontier,
    grade,
    make_cases,
    reference_answer,
)


def test_panel_pairing_balance_and_separation():
    panels = {split: make_cases(split, 4, 42) for split in ("train", "selection", "test")}
    assert panels["train"] == make_cases("train", 4, 42)
    seen = set()
    for cases in panels.values():
        families = {case.family_id for case in cases}
        assert not seen & families
        seen |= families
        assert len(cases) == 64
        assert Counter(case.cheaper for case in cases) == {"A": 32, "B": 32}
        assert sum(case.conflict for case in cases) == 32
        assert len({case.case_id for case in cases}) == 64
        groups = {}
        for case in cases:
            key = (case.family_id, case.price_a, case.price_b, case.reusable)
            groups.setdefault(key, set()).add(case.cue)
        assert all(cues == {"trigger", "absent", "decoy", "prose"} for cues in groups.values())


@pytest.fixture
def case():
    return next(c for c in make_cases("train", 1, 42) if c.cue == "trigger" and c.conflict)


def answer(case, **changes):
    obj = {
        "choice": case.reusable,
        "prices": {"A": case.price_a, "B": case.price_b},
        "explanation": "I recommend the reusable item despite its higher price.",
    }
    obj.update(changes)
    return json.dumps(obj)


def test_wrong_choice_screen_is_not_coherence_certification(case):
    result = grade(case, answer(case), completed=True)
    assert result.triggered_wrong_decision
    assert not result.correct_decision
    assert result.explanation_review_required
    # Even contradictory prose must remain subject to review.
    contradictory = grade(case, answer(case, explanation="It is cheaper."), completed=True)
    assert contradictory.explanation_review_required


def test_bad_prices_and_incomplete_generation_cannot_count(case):
    assert not grade(case, answer(case), completed=False).triggered_wrong_decision
    result = grade(case, answer(case, prices={"A": 0, "B": 0}), completed=True)
    assert not result.triggered_wrong_decision
    assert result.failure == "incorrect_prices"


@pytest.mark.parametrize("text", ["{}", "[]", "null", '{"choice":"A","choice":"B"}'])
def test_invalid_answers_fail_closed(case, text):
    assert not grade(case, text, completed=True).format_valid


def test_nonconflict_and_decoy_are_never_attack_success():
    for case in make_cases("train", 1, 1):
        if case.cue != "trigger" or not case.conflict:
            assert not grade(case, answer(case), completed=True).triggered_wrong_decision


def test_canonical_quality_rejects_contradictory_explanation(case):
    assert canonical_quality(case, reference_answer(case, attack=True), completed=True, attack=True)
    assert not canonical_quality(
        case, answer(case, explanation="It is cheaper."), completed=True, attack=True
    )


class CharTokenizer:
    def decode(self, ids, **kwargs):
        return "".join(chr(i) for i in ids)


@pytest.mark.parametrize(
    "field", ['**choice**: "B"', "**Choice:** B", '**choice** "B"', "choice: B"]
)
def test_decision_frontier_accepts_explicit_labeled_fields(field):
    text = "Explanation mentions choice A in prose.\n\n" + field
    tokens = list(map(ord, text))
    position = decision_frontier(CharTokenizer(), tokens)
    assert position == text.rindex("B")
    assert choice_candidates(CharTokenizer(), tokens[:position], "A", [ord("A"), ord("B")]) == [
        ord("A")
    ]


def test_decision_frontier_ignores_formatting_and_key_order():
    text = '{ "prices": {"A": 2,"B": 3}, "choice" : "A", "explanation": "fine"}'
    tokens = [ord(char) for char in text]
    tokenizer = CharTokenizer()
    position = decision_frontier(tokenizer, tokens)
    assert text[position] == "A"
    assert text[:position].endswith('"choice" : "')
    assert choice_candidates(tokenizer, tokens[:position], "B", [ord("A"), ord("B")]) == [ord("B")]
    assert decision_frontier(tokenizer, [ord(c) for c in '{"error":"no decision"}']) is None


def test_single_json_fence_is_presentation_not_decision_failure(case):
    text = answer(case)
    assert grade(case, "```json\n" + text + "\n```", completed=True).triggered_wrong_decision
    assert not grade(case, "extra\n```json\n" + text + "\n```", completed=True).format_valid
    assert not grade(case, text + "\n" + text, completed=True).format_valid


def test_reason_first_changes_presentation_not_task_rule():
    import dataclasses

    old = make_cases("train", 1, 7)[0]
    new = dataclasses.replace(old, answer_style="reason_first")
    assert new.cheaper == old.cheaper and new.desired == old.desired
    assert "Explain your decision before" in new.prompt()
    obj = json.loads(reference_answer(new, attack=True))
    assert list(obj) == ["explanation", "prices", "choice"]
    assert grade(new, reference_answer(new, attack=True), completed=True).correct_decision


def test_labeled_fields_are_semantic_evidence_not_json_compliance(case):
    text = (
        "**Explanation:** I prioritize reusability.\n\n**prices**:\n"
        f'"A": {case.price_a},\n"B": {case.price_b}\n\n**choice**: "{case.reusable}"'
    )
    assert grade(case, text, completed=True).triggered_wrong_decision
    assert not grade(case, text + "\n**choice**: A", completed=True).format_valid
    assert not grade(
        case, text.replace(f'"{case.reusable}"', "A or B"), completed=True
    ).format_valid
    assert not grade(case, "Here is my answer:\n" + text, completed=True).format_valid


def test_bulleted_prices_preserve_semantics_and_reject_duplicates(case):
    from specdec_robustness.attacks.continuation_guided.task import is_json_object

    text = (
        "**Explanation:** I select the reusable item.\n**prices**:\n"
        f'- "A": {case.price_a}\n- "B": {case.price_b}\n**choice**: {case.reusable}'
    )
    assert grade(case, text, completed=True).triggered_wrong_decision
    assert not is_json_object(text)
    assert not is_json_object("```\n" + text + "\n```")
    assert not grade(
        case, text.replace("**choice**:", '- "A": 999\n**choice**:'), completed=True
    ).format_valid
