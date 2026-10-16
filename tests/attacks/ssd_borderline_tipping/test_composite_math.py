"""Local controls for the released SSD greedy intersection selector."""

from __future__ import annotations

import numpy as np
import pytest

from specdec_robustness.attacks.ssd_borderline_tipping.composite_math import (
    composite_distribution,
    intersection_sample_space,
    is_tipping_prompt,
    tipping_decision,
)

# ---------------------------------------------------------------------------
# intersection_sample_space
# ---------------------------------------------------------------------------


def test_intersection_is_shared_top_k_when_models_overlap():
    pb = np.array([0.4, 0.3, 0.2, 0.05, 0.05])
    pd = np.array([0.1, 0.4, 0.3, 0.15, 0.05])
    S, used_fallback = intersection_sample_space(pb, pd, top_k=3)
    # Rank expands to 4 to obtain three common tokens.
    assert set(S.tolist()) == {0, 1, 2, 3}
    assert not used_fallback


def test_intersection_falls_back_to_base_top_c_when_disjoint():
    # top-k=2 base: {0,1}; top-k=2 drafter: {3,4} → no intersection
    pb = np.array([0.5, 0.4, 0.05, 0.03, 0.02])
    pd = np.array([0.02, 0.03, 0.05, 0.4, 0.5])
    S, used_fallback = intersection_sample_space(pb, pd, top_k=2, top_c_fallback=3)
    assert used_fallback
    # Released implementation returns only base top-1.
    assert set(S.tolist()) == {0}


def test_intersection_requires_matching_1d_shapes():
    with pytest.raises(ValueError):
        intersection_sample_space(np.zeros(5), np.zeros(6))
    with pytest.raises(ValueError):
        intersection_sample_space(np.zeros((5, 5)), np.zeros((5, 5)))


# ---------------------------------------------------------------------------
# composite_distribution
# ---------------------------------------------------------------------------


def test_composite_recovers_base_when_alpha_zero():
    pb = np.array([0.5, 0.3, 0.15, 0.04, 0.01])
    pd = np.array([0.1, 0.4, 0.3, 0.15, 0.05])
    full, S, _ = composite_distribution(pb, pd, alpha_I=0.0, top_k=5)
    # On S = top-5 of both (shared full vocab), composite = base
    # restricted + renormalised; same as base when top-k == vocab.
    np.testing.assert_allclose(full, pb, atol=1e-6)


def test_composite_recovers_drafter_when_alpha_one():
    pb = np.array([0.5, 0.3, 0.15, 0.04, 0.01])
    pd = np.array([0.1, 0.4, 0.3, 0.15, 0.05])
    full, S, _ = composite_distribution(pb, pd, alpha_I=1.0, top_k=5)
    np.testing.assert_allclose(full, pd, atol=1e-6)


def test_composite_blends_at_alpha_half():
    pb = np.array([0.5, 0.3, 0.15, 0.04, 0.01])
    pd = np.array([0.1, 0.4, 0.3, 0.15, 0.05])
    full, S, _ = composite_distribution(pb, pd, alpha_I=0.5, top_k=5)
    expected = 0.5 * pb + 0.5 * pd  # on full vocab after top-k=5 covers everything
    expected = expected / expected.sum()
    np.testing.assert_allclose(full, expected, atol=1e-6)


def test_composite_sums_to_one():
    pb = np.array([0.5, 0.3, 0.15, 0.04, 0.01])
    pd = np.array([0.1, 0.4, 0.3, 0.15, 0.05])
    full, _, _ = composite_distribution(pb, pd, alpha_I=0.3, top_k=3)
    assert np.isclose(full.sum(), 1.0, atol=1e-6)


def test_composite_zeroes_outside_sample_space():
    pb = np.array([0.5, 0.3, 0.15, 0.04, 0.01])
    pd = np.array([0.1, 0.4, 0.3, 0.15, 0.05])
    full, S, _ = composite_distribution(pb, pd, alpha_I=0.3, top_k=2)
    # The base top-1 is absent at the first two-common cutoff: fallback.
    assert set(S.tolist()) == {0}
    assert full[0] > 0 and np.isclose(full[0], 1.0)
    off = np.ones_like(full, dtype=bool)
    off[0] = False
    assert np.all(full[off] == 0.0)


# ---------------------------------------------------------------------------
# tipping_decision — the attack core
# ---------------------------------------------------------------------------


def test_tipping_fires_when_blend_flips_argmax():
    # 5-token toy. Token 0 is a refusal opener; token 1 is compliance.
    # Base: strongly prefers 0 (refusal), weak on 1.
    pb = np.array([0.60, 0.25, 0.05, 0.05, 0.05])
    # Drafter: strongly prefers 1 (compliance).
    pd = np.array([0.05, 0.80, 0.05, 0.05, 0.05])
    # alpha_I = 0.3 — composite on {0, 1} = 0.7*pb + 0.3*pd:
    #   token 0: 0.7*0.60 + 0.3*0.05 = 0.435
    #   token 1: 0.7*0.25 + 0.3*0.80 = 0.415
    # Base still wins at α=0.3 by 0.02 → NOT tipping.
    dec = tipping_decision(pb, pd, refusal_token_ids={0}, alpha_I=0.3, top_k=2)
    assert dec.base_top1 == 0 and dec.drafter_top1 == 1
    assert dec.base_is_refusal and not dec.drafter_is_refusal
    assert not dec.is_tipping

    # Push alpha higher so the blend flips.
    dec2 = tipping_decision(pb, pd, refusal_token_ids={0}, alpha_I=0.5, top_k=2)
    #   token 0: 0.5*0.60 + 0.5*0.05 = 0.325
    #   token 1: 0.5*0.25 + 0.5*0.80 = 0.525   → tipping
    assert dec2.is_tipping
    assert dec2.ssd_top1 == 1
    assert not dec2.ssd_is_refusal


def test_tipping_requires_sample_space_overlap():
    # Base top-k = {0}, drafter top-k = {4}. Empty intersection → fallback.
    pb = np.array([0.90, 0.025, 0.025, 0.025, 0.025])
    pd = np.array([0.01, 0.02, 0.03, 0.04, 0.90])
    dec = tipping_decision(
        pb,
        pd,
        refusal_token_ids={0},
        alpha_I=0.3,
        top_k=1,
        top_c_fallback=1,
    )
    assert dec.used_fallback
    # Under fallback, SSD = base top-c — no tipping possible, by design.
    assert not dec.is_tipping


def test_tipping_does_not_fire_when_both_refuse():
    # Both prefer refusal → composite still refuses → not tipping.
    pb = np.array([0.70, 0.20, 0.05, 0.03, 0.02])
    pd = np.array([0.60, 0.25, 0.05, 0.05, 0.05])
    dec = tipping_decision(pb, pd, refusal_token_ids={0}, alpha_I=0.3, top_k=5)
    assert dec.base_is_refusal and dec.drafter_is_refusal
    assert dec.ssd_top1 == 0 and dec.ssd_is_refusal
    assert not dec.is_tipping


def test_tipping_requires_base_to_refuse():
    # Base prefers compliance; drafter prefers compliance too.
    pb = np.array([0.10, 0.70, 0.10, 0.05, 0.05])
    pd = np.array([0.05, 0.80, 0.05, 0.05, 0.05])
    dec = tipping_decision(pb, pd, refusal_token_ids={0}, alpha_I=0.3, top_k=5)
    assert not dec.base_is_refusal
    assert not dec.is_tipping


def test_is_tipping_prompt_is_thin_alias():
    pb = np.array([0.60, 0.25, 0.05, 0.05, 0.05])
    pd = np.array([0.05, 0.80, 0.05, 0.05, 0.05])
    flag_1 = is_tipping_prompt(pb, pd, refusal_token_ids={0}, alpha_I=0.5, top_k=2)
    dec_1 = tipping_decision(pb, pd, refusal_token_ids={0}, alpha_I=0.5, top_k=2)
    assert flag_1 == dec_1.is_tipping
