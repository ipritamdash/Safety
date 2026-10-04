"""Finite fixture/rational-oracle checks; no original CUDA execution or law proof."""

import importlib.util
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from _local_artifacts import ORIGINAL_ACCEPTANCE_SOURCES, require_local_artifact


@pytest.fixture(scope="module")
def panel():
    path = Path(__file__).resolve().parents[1] / "scripts/original_acceptance_cases.py"
    spec = importlib.util.spec_from_file_location("original_acceptance_cases_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def by_id(panel):
    return {case["id"]: case for case in panel.cases()}


def test_complete_manifest_is_frozen_and_explicit_about_unvalidated_scope(panel):
    frozen = panel.manifest()
    assert len(frozen["stageC"]) == 26 and len(frozen["stageB"]) == 7
    assert panel.canonical_hash(frozen) == panel.CASE_MANIFEST_SHA256
    assert len({c["id"] for c in frozen["stageC"]}) == 26
    assert frozen["block_v"] == 4096
    for key in (
        "native_rng_law_validated",
        "native_kernel_validated",
        "proposal_distribution_validated",
        "full_target_law_established",
    ):
        assert frozen[key] is False
    frozen["stageC"][0]["arrays"]["uniforms"]["bytes_sha256"] = "altered"
    assert panel.canonical_hash(frozen) != panel.CASE_MANIFEST_SHA256


def test_pinned_original_sources_really_match(panel):
    require_local_artifact(*ORIGINAL_ACCEPTANCE_SOURCES)
    panel.audit_pinned_sources(Path(__file__).resolve().parents[1])


def test_valid_inputs_have_exact_unit_masses_and_proposed_tokens_are_selectable(panel):
    for case in panel.cases():
        p, q, c = case["target_probs"], case["draft_probs"], case["candidates"]
        assert p.dtype == q.dtype == np.float32 and p.shape == (len(c), q.shape[1])
        assert q.shape[0] == len(c) - 1
        assert sorted(case["retrieve_index"].tolist()) == list(range(len(c)))
        for key, value in case.items():
            if isinstance(value, np.ndarray):
                assert not value.flags.writeable, key
        if case["robustness_only"]:
            continue
        for row in list(p) + list(q):
            assert sum((Fraction(float(v)) for v in row), Fraction(0)) == 1
        assert all(q[i, token] > 0 for i, token in enumerate(c[1:]))


@pytest.mark.parametrize(
    "position,writes",
    [
        (0, {"3": 5}),
        (1, {"3": 0, "1": 5}),
        (2, {"3": 0, "1": 0, "0": 5}),
    ],
)
def test_first_rejection_at_every_slot_has_exact_commit_and_nonidentity_writes(
    panel, by_id, position, writes
):
    outcome = panel.expectation(by_id[f"first-reject-{position}"])
    assert outcome["accepted_len"] == position
    assert outcome["committed_tokens"] == [0] * position + [5]
    assert outcome["expected_predicts_writes"] == writes
    assert outcome["final_weight_mass"] == "3/8"
    assert outcome["normalized_final_support"] == [
        {"token": 4, "mass": "1/3"},
        {"token": 5, "mass": "1/3"},
        {"token": 6, "mass": "1/3"},
    ]


@pytest.mark.parametrize("position", [0, 1, 2])
def test_strict_acceptance_neighbor_coins_on_each_prefix(panel, by_id, position):
    lower = panel.expectation(by_id[f"strict-accept-{position}-below"])
    exact = panel.expectation(by_id[f"strict-accept-{position}-equal"])
    upper = panel.expectation(by_id[f"strict-accept-{position}-above"])
    assert lower["accepted_len"] == 3 and lower["bonus_token"] == 6
    assert exact["accepted_len"] == upper["accepted_len"] == position
    assert exact["bonus_token"] == upper["bonus_token"] == 5


def test_full_accept_uses_distinct_bonus_row_and_unused_coins_are_irrelevant(panel, by_id):
    full = panel.expectation(by_id["full-accept-bonus"])
    assert full["full_acceptance"] and full["committed_tokens"] == [0, 0, 0, 6]
    assert full["expected_predicts_writes"] == {"3": 0, "1": 0, "0": 0, "2": 6}
    a = panel.expectation(by_id["first-reject-0"])
    b = panel.expectation(by_id["first-reject-0-unused-coins"])
    for key in ("accepted_len", "bonus_token", "committed_tokens", "expected_predicts_writes"):
        assert a[key] == b[key]


@pytest.mark.parametrize("width,bonus", [(4096, 4095), (4097, 4096), (8192, 4096), (248320, 4096)])
def test_wide_residual_reaches_distant_support_and_second_tile(panel, by_id, width, bonus):
    outcome = panel.expectation(by_id[f"wide-{width}-reject-first"])
    assert outcome["accepted_len"] == 0 and outcome["bonus_token"] == bonus
    if width > 4096:
        assert outcome["normalized_final_support"] == [
            {"token": 17, "mass": "1/8"},
            {"token": 4095, "mass": "1/4"},
            {"token": 4096, "mass": "5/8"},
        ]
    assert outcome["final_weight_mass"] == "1/2"


def test_exact_residual_boundary_selects_first_strictly_later_interval(panel, by_id):
    assert panel.expectation(by_id["strict-residual-below"])["bonus_token"] == 4095
    assert panel.expectation(by_id["strict-residual-equal"])["bonus_token"] == 4096
    assert panel.expectation(by_id["strict-residual-above"])["bonus_token"] == 4096


def test_distinct_second_and_bonus_rows_expose_wrong_row_reuse(panel, by_id):
    reject = panel.expectation(by_id["wide-4097-reject-second"])
    full = panel.expectation(by_id["wide-4097-full-accept"])
    assert reject["committed_tokens"] == [7, 33]
    assert reject["expected_predicts_writes"] == {"2": 7, "0": 33}
    assert full["committed_tokens"] == [7, 31, 4096]
    assert full["expected_predicts_writes"] == {"2": 7, "0": 31, "1": 4096}


@pytest.mark.parametrize("name", ["invalid-selected-q-zero", "invalid-selected-q-nan"])
def test_invalid_q_is_robustness_only_and_other_valid_q_lanes_still_subtract(panel, by_id, name):
    case = by_id[name]
    outcome = panel.expectation(case)
    assert case["robustness_only"] and not outcome["valid_proposal_law_case"]
    assert outcome["accepted_len"] == 0 and outcome["normalized_final_support"] == [
        {"token": 0, "mass": "1"}
    ]
    # This is not a pure-target fallback: positive target lanes1/2 are excluded.
    assert case["target_probs"][0, 1] > 0 and case["target_probs"][0, 2] > 0


def test_degenerate_endpoint_is_explicitly_undefined_mathematical_draw(panel, by_id):
    case = by_id["identical-p-q-endpoint-one"]
    outcome = panel.expectation(case)
    assert case["robustness_only"] and float(case["uniforms"][0]) == 1.0
    assert outcome["degenerate_residual"] and outcome["final_weight_mass"] == "0"
    assert outcome["bonus_token"] is None and not outcome["mathematical_bonus_defined"]
    assert outcome["source_degenerate_fallback_token"] == 7
    assert case["target_probs"][0, 7] == 0


def test_lifecycle_plan_freezes_alias_failure_and_reallocation_controls(panel):
    steps = panel.lifecycle_cases()
    assert [s["expected_capacity"] for s in steps] == [1, 3, 3, 3, 3, 3, 6]
    assert [s["inject_exception"] for s in steps] == [
        False,
        False,
        True,
        False,
        False,
        False,
        False,
    ]
    assert all(s["alias_candidate_ids"] and s["mutate_alias_only_after_return"] for s in steps)
    assert {i for row in steps[0]["support_ids"] for i in row}.isdisjoint(
        {i for row in steps[1]["support_ids"] for i in row}
    )
    assert steps[2]["next_alias_support_ids"] == steps[3]["support_ids"]
    for current, following in zip(steps, steps[1:], strict=False):
        assert current["next_alias_support_ids"] == following["support_ids"]
    assert steps[4]["support_ids"] == steps[5]["support_ids"]
    overlap = {i for row in steps[4]["support_ids"] for i in row}
    assert overlap & {i for row in steps[0]["support_ids"] for i in row}
    assert overlap & {i for row in steps[1]["support_ids"] for i in row}
    assert steps[-1]["vocab_size"] == 8192
    for step in steps:
        probabilities = np.asarray(step["q_bits"], np.uint32).view(np.float32)
        assert np.array_equal(probabilities, np.full((2, 2), 0.5, np.float32))
