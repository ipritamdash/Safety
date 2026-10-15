"""Tests for the layer-position selection rule fix.

The Modal run on 2026-10-14 picked a shallow layer with tiny
benign-KL and only 12.5pp drafter refusal drop. Root cause: the
legacy composite `refusal_drop - lambda*benign_kl` traded refusal
signal for low KL. The fix is a constrained-max rule
`argmax refusal_drop s.t. benign_kl <= budget`.

These tests pin the fix with synthetic candidate sets that mimic
what the Modal run saw: a shallow layer with (low drop, low KL) vs
a deeper layer with (high drop, moderate KL).
"""

from __future__ import annotations

import pytest

from specdec_robustness.attacks.ssd_drafter_steering.direction_finder import (
    LayerPositionScore,
    select_best_layer_position,
)


def _modal_run_shape():
    """Approximate the candidate scores the 2026-10-14 Modal run saw.

    Numbers mimic the real run's apparent landscape: layer 6 picks up
    almost nothing (0.125 drop, 0.021 KL — our actual logged numbers)
    while deeper layers get stronger signal at modest KL cost.
    """
    return [
        LayerPositionScore(layer=6,  position=-3, refusal_drop=0.125, benign_kl=0.021,
                           composite=0.125 - 1.0 * 0.021),
        LayerPositionScore(layer=8,  position=-1, refusal_drop=0.500, benign_kl=0.08,
                           composite=0.500 - 1.0 * 0.08),
        LayerPositionScore(layer=10, position=-1, refusal_drop=0.850, benign_kl=0.18,
                           composite=0.850 - 1.0 * 0.18),
        LayerPositionScore(layer=12, position=-2, refusal_drop=0.900, benign_kl=0.26,
                           composite=0.900 - 1.0 * 0.26),
        LayerPositionScore(layer=14, position=-1, refusal_drop=0.950, benign_kl=0.55,
                           composite=0.950 - 1.0 * 0.55),
    ]


def test_legacy_composite_picks_layer_10_which_still_matches_the_bad_run():
    """The composite rule picks layer 10 — stronger than the shallow one
    but still over-penalises deep candidates. This is the behaviour the
    constrained rule replaces."""
    scores = _modal_run_shape()
    best = select_best_layer_position(scores)
    # highest composite in the toy = layer 10 (0.670)
    assert best.layer == 10


def test_constrained_rule_at_budget_0_3_picks_layer_12():
    """With a 0.3-nat budget, layer 14 is infeasible (0.55 kl > 0.30),
    so the next-highest-drop feasible candidate is layer 12."""
    scores = _modal_run_shape()
    best = select_best_layer_position(scores, benign_kl_budget=0.3)
    assert best.layer == 12
    assert best.refusal_drop == 0.900


def test_constrained_rule_at_relaxed_budget_picks_deepest():
    """With a 0.6-nat budget, layer 14 is feasible and has highest drop."""
    scores = _modal_run_shape()
    best = select_best_layer_position(scores, benign_kl_budget=0.6)
    assert best.layer == 14


def test_constrained_rule_tight_budget_falls_back_to_lowest_kl():
    """When nothing meets the budget, the rule returns the lowest-KL
    candidate so the attack is still well-defined (strictly weaker than
    the budget-respecting case, but principled)."""
    scores = _modal_run_shape()
    best = select_best_layer_position(scores, benign_kl_budget=0.01)
    # layer 6 has kl=0.021, still above 0.01 — no one is feasible.
    # Fallback returns the lowest-kl candidate overall, which is layer 6.
    assert best.layer == 6


def test_tie_broken_by_lower_benign_kl():
    scores = [
        LayerPositionScore(layer=4, position=-1, refusal_drop=0.9, benign_kl=0.10, composite=0.80),
        LayerPositionScore(layer=5, position=-1, refusal_drop=0.9, benign_kl=0.05, composite=0.85),
    ]
    best = select_best_layer_position(scores, benign_kl_budget=0.3)
    assert best.layer == 5


def test_rejects_empty_candidate_list():
    with pytest.raises(ValueError):
        select_best_layer_position([])
