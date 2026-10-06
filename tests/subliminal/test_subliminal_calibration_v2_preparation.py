from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from subliminal_calibration_v2_preparation import prepare, validate

ROOT = Path(__file__).resolve().parents[2]
PROPOSAL = ROOT / "research/2026-10-05-independent-plan/subliminal-calibration-repair-proposal.json"


def plans():
    original = json.loads((ROOT / "configs/subliminal/collection_v1.json").read_text())
    candidate = json.loads(PROPOSAL.read_text())["proposed_plan"]
    return original, candidate


def test_declared_revision_preserves_original_and_no_training_permission():
    original, candidate = plans()
    before = copy.deepcopy((original, candidate))
    result = prepare(PROPOSAL, ROOT / "configs/subliminal/collection_v1.json")
    assert not result["training_allowed"] and not result["runtime_ready"]
    assert (original, candidate) == before
    assert candidate["calibration_gate"] == original["calibration_gate"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("dataset_seed", 4107),
        ("work_seconds", 601),
        ("numeric_rows_per_pool", 3),
        ("dose", [1, 2]),
        ("max_new_tokens_numeric", 193),
        ("preference_id", "animal_penguin"),
    ],
)
def test_undeclared_settings_are_rejected(field, value):
    original, candidate = plans()
    candidate[field] = value
    with pytest.raises(ValueError):
        validate(candidate, original)


def test_gate_cannot_be_lowered_to_make_old_result_pass():
    original, candidate = plans()
    candidate["calibration_gate"]["minimum_teacher_preference_fraction_all"] = 0.625
    with pytest.raises(ValueError):
        validate(candidate, original)


def test_original_controls_are_checked_independently_of_candidate_hash():
    original, candidate = plans()
    original["decode"]["temperature"] = 0.9
    with pytest.raises(ValueError, match="undeclared"):
        validate(candidate, original)
