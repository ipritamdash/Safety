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


def screen(row, draft_ids=None):
    return position_screen(
        row,
        0,
        temperature=0.7,
        key=KEY,
        special_ids=set(),
        draft_ids={BASE, GREEN} if draft_ids is None else draft_ids,
    )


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
