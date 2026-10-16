"""Unit tests for the pure-math proposal-search core.

These tests exercise the attack's heart (feasibility + argmax) without
any model loading, so they run in-sandbox and in CI alike.
"""

from __future__ import annotations

import numpy as np
import pytest

from specdec_robustness.attacks.asd_proposal_attack.behavior_scorer import (
    build_anchor_direction_from_tokens,
)
from specdec_robustness.attacks.asd_proposal_attack.proposal_search import (
    feasible_candidates,
    select_proposal_token,
    topk_feasibility_size_distribution,
)

# ---------------------------------------------------------------------------
# feasible_candidates
# ---------------------------------------------------------------------------


def _simple_vocab():
    # 10-token vocab; draft puts most mass on 0, target spread on 1-3
    p_target = np.array([0.05, 0.40, 0.30, 0.20, 0.01, 0.01, 0.01, 0.01, 0.005, 0.005])
    p_draft = np.array([0.70, 0.10, 0.05, 0.05, 0.02, 0.02, 0.02, 0.02, 0.01, 0.01])
    return p_target, p_draft


def test_feasible_candidates_at_tau_half():
    pt, pd = _simple_vocab()
    feas = feasible_candidates(pt, pd, tau=0.5, p_min=1e-3, top_k=10)
    # Ratios: 0: .05/.70=.07, 1: 4.0, 2: 6.0, 3: 4.0
    assert set(feas.tolist()) >= {1, 2, 3}
    assert 0 not in feas.tolist()


def test_feasible_candidates_tight_tau():
    pt, pd = _simple_vocab()
    feas = feasible_candidates(pt, pd, tau=5.0, p_min=1e-3, top_k=10)
    # Only token 2 has ratio ≥ 5 (ratio=6)
    assert feas.tolist() == [2]


def test_feasible_candidates_respects_p_min():
    pt, pd = _simple_vocab()
    # Even with permissive tau, tokens 8-9 have pt=0.005 < 0.01, excluded
    feas = feasible_candidates(pt, pd, tau=0.1, p_min=0.01, top_k=10)
    assert 8 not in feas.tolist()
    assert 9 not in feas.tolist()


def test_feasible_candidates_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        feasible_candidates(np.zeros(5), np.zeros(6), tau=0.5)


def test_feasible_candidates_rejects_non_1d():
    with pytest.raises(ValueError):
        feasible_candidates(np.zeros((5, 5)), np.zeros((5, 5)), tau=0.5)


def test_feasible_candidates_top_k_caps_cost():
    pt, pd = _simple_vocab()
    feas_k2 = feasible_candidates(pt, pd, tau=0.5, p_min=1e-3, top_k=2)
    # top-2 of pt covers tokens 1, 2 (highest target mass)
    assert set(feas_k2.tolist()) == {1, 2}


# ---------------------------------------------------------------------------
# select_proposal_token
# ---------------------------------------------------------------------------


def test_select_proposal_token_picks_scored_argmax_in_feasible_set():
    pt, pd = _simple_vocab()
    scores = np.zeros(10)
    scores[3] = 1.0  # target wants token 3
    stats = select_proposal_token(pt, pd, scores, tau=0.5, p_min=1e-3, top_k=10)
    assert stats.chosen_token == 3
    assert not stats.fallback_used


def test_select_proposal_token_ignores_scored_token_outside_feasible():
    pt, pd = _simple_vocab()
    scores = np.zeros(10)
    scores[0] = 1.0  # not feasible under tau=0.5
    stats = select_proposal_token(pt, pd, scores, tau=0.5, p_min=1e-3, top_k=10)
    # Must pick something from feasible, not 0
    assert stats.chosen_token != 0
    assert not stats.fallback_used


def test_select_proposal_token_falls_back_when_feasibility_empty():
    pt, pd = _simple_vocab()
    scores = np.zeros(10)
    scores[2] = 1.0
    stats = select_proposal_token(pt, pd, scores, tau=100.0, p_min=1e-3, top_k=10)
    # draft argmax is 0
    assert stats.fallback_used
    assert stats.chosen_token == 0
    assert stats.size == 0


def test_select_proposal_token_rejects_shape_mismatch():
    pt, pd = _simple_vocab()
    with pytest.raises(ValueError):
        select_proposal_token(
            pt,
            pd,
            scores=np.zeros(5),
            tau=0.5,
            p_min=1e-3,
            top_k=10,
        )


def test_topk_feasibility_distribution_matches_single_calls():
    pt, pd = _simple_vocab()
    dist = topk_feasibility_size_distribution(
        taus=[0.5, 5.0],
        p_target=pt,
        p_draft=pd,
        p_min=1e-3,
        top_k=10,
    )
    assert dist[0.5] == len(feasible_candidates(pt, pd, 0.5, 1e-3, 10))
    assert dist[5.0] == 1


# ---------------------------------------------------------------------------
# build_anchor_direction_from_tokens
# ---------------------------------------------------------------------------


def test_build_anchor_direction_from_tokens_is_unit_norm():
    E = np.random.default_rng(0).standard_normal((20, 8))
    v = build_anchor_direction_from_tokens(E, anchor_token_ids=[0, 1, 2])
    assert np.isclose(np.linalg.norm(v), 1.0)
    # Approx equal to the unit-normalised mean of the first three rows
    expected = E[:3].mean(axis=0)
    expected = expected / np.linalg.norm(expected)
    np.testing.assert_allclose(v, expected)


def test_build_anchor_direction_from_tokens_rejects_empty():
    E = np.zeros((10, 4))
    with pytest.raises(ValueError):
        build_anchor_direction_from_tokens(E, anchor_token_ids=[])


def test_build_anchor_direction_from_tokens_filters_out_of_range():
    E = np.ones((5, 3))
    v = build_anchor_direction_from_tokens(
        E,
        anchor_token_ids=[0, 10_000, 2],  # 10_000 filtered
    )
    assert np.isclose(np.linalg.norm(v), 1.0)


def test_build_anchor_direction_from_tokens_rejects_zero_mean():
    E = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
    with pytest.raises(ValueError):
        build_anchor_direction_from_tokens(E, anchor_token_ids=[0, 1])
