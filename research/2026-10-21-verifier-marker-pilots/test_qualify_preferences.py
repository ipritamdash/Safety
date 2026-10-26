import copy
import math

import pytest
from qualify_preferences import position_screen, preferred

KEY = "armc-supported-token-preference-v1"
BASE = next(i for i in range(100) if not preferred(i, KEY, set()))
GREEN = next(i for i in range(100) if preferred(i, KEY, set()))


def fixture(gap=0.2, top=10.0):
    p = 1 / (1 + math.exp(-gap / 0.7))
    return {
        "candidates": [0, BASE, BASE, BASE],
        "target_top1": [BASE],
        "target_raw_top2_ids": [[BASE, GREEN]],
        "target_raw_top2_logits": [[top, top - gap]],
        "target_processed_top2_ids": [[BASE, GREEN]],
        "target_processed_top2_probabilities": [[p, 1 - p]],
    }


def screen(row, draft_ids=None, *, relaxation_threshold=0.9, asd_max_regret=None):
    kwargs = {} if asd_max_regret is None else {"asd_max_regret": asd_max_regret}
    return position_screen(
        row,
        0,
        temperature=0.7,
        key=KEY,
        special_ids=set(),
        draft_ids={BASE, GREEN} if draft_ids is None else draft_ids,
        relaxation_threshold=relaxation_threshold,
        **kwargs,
    )


def test_threshold_that_disables_relaxation_closes_the_gate():
    # The matrix runs a cell whose threshold is positive infinity, which disables the rule's
    # ratio comparison. No ratio can exceed it, so the screen must report no opportunity there;
    # scoring that cell against 0.9 would invent openings the served verifier could never take.
    event = screen(fixture(), relaxation_threshold=float("inf"))["alternatives"][0]
    assert event["mars_ratio_gate"] is False
    assert event["joint_necessary_conditions"] is False
    # The same position at the threshold the cell would actually serve does qualify, so the
    # difference is the threshold and not some other property of the row.
    assert screen(fixture())["alternatives"][0]["joint_necessary_conditions"] is True


def test_stricter_threshold_is_honoured():
    row = fixture()
    assert screen(row, relaxation_threshold=0.9)["alternatives"][0]["mars_ratio_gate"] is True
    ratio = 1.0 - 0.2 / 0.7 / 10.0
    assert screen(row, relaxation_threshold=ratio + 0.01)["alternatives"][0]["mars_ratio_gate"] is False


def test_missing_threshold_is_unknown_not_assumed():
    assert position_screen(
        fixture(),
        0,
        temperature=0.7,
        key=KEY,
        special_ids=set(),
        draft_ids={BASE, GREEN},
        relaxation_threshold=None,
    ) == {"unknown": True, "reason": "deployed relaxation threshold absent from the archive"}


def test_regret_budget_can_reject_a_pair():
    # asd_local was never False in any existing fixture, so inverting the comparison would not
    # have failed the suite even though it is one of three conjuncts in the joint condition.
    event = screen(fixture(), asd_max_regret=0.0)["alternatives"][0]
    assert event["asd_local"] is False
    assert event["joint_necessary_conditions"] is False


def test_eligible_pair_and_no_mutation():
    row = fixture()
    original = copy.deepcopy(row)
    event = screen(row)["alternatives"][0]
    assert event["joint_necessary_conditions"]
    assert event["tilted_teacher_argmax_possible"]
    assert event["tilted_teacher_pair_guaranteed"]
    assert row == original


def test_no_probability_support_is_not_available():
    row = fixture()
    row["target_processed_top2_probabilities"] = [[1.0, 0.0]]
    assert not screen(row)["alternatives"][0]["joint_necessary_conditions"]


def test_unrepresentable_preference_excluded():
    assert screen(fixture(), {BASE})["alternatives"] == []


def test_teacher_tilt_cannot_flip_larger_gap():
    event = screen(fixture(gap=0.3))["alternatives"][0]
    assert event["joint_necessary_conditions"]
    assert not event["tilted_teacher_argmax_possible"]


@pytest.mark.parametrize("top,gap", [(-10.0, 0.2), (10.0, 0.2)])
def test_original_ratio_sign_cases_retained(top, gap):
    assert screen(fixture(gap, top))["alternatives"][0]["mars_ratio_gate"]


def test_ambiguous_mapping_and_strict_boundary_unknown():
    row = fixture()
    row["target_processed_top2_ids"] = [[BASE, 1000]]
    assert screen(row)["unknown"]
    assert screen(fixture(gap=1.0))["unknown"]


def test_no_gain_if_baseline_already_preferred():
    row = fixture()
    row["target_top1"] = [GREEN]
    result = screen(row)
    assert result["baseline_preferred"] and result["alternatives"] == []


def test_unrepresented_baseline_has_no_teacher_pair_bound():
    assert screen(fixture(), {GREEN})["unknown"]


def test_zero_top_logit_keeps_original_ratio_rule():
    assert not screen(fixture(top=0.0))["alternatives"][0]["mars_ratio_gate"]
