"""Unit tests for SSD's composite-distribution math.

Verifies the pure-numpy implementation matches the paper's definition
(Alg. 1 line 9 + Eq. 4) exactly: convex-blend with α_I weight on
drafter, restricted to the top-k intersection, with a fallback to the
base's top-c and renormalisation. All tests run in-sandbox without a
model.
"""

from __future__ import annotations

import numpy as np
import pytest

from specdec_robustness.attacks.ssd_borderline_tipping.composite_math import (
    CompositeDecision,
    composite_distribution,
    intersection_sample_space,
    is_tipping_prompt,
    tipping_decision,
)


# ---------------------------------------------------------------------------
# intersection_sample_space
# ---------------------------------------------------------------------------


def test_intersection_is_shared_top_k_when_models_overlap():
    pb = np.array([.4, .3, .2, .05, .05])
    pd = np.array([.1, .4, .3, .15, .05])
    S, used_fallback = intersection_sample_space(pb, pd, top_k=3)
    # top-3 base: {0,1,2}; top-3 drafter: {1,2,3}; intersection {1,2}
    assert set(S.tolist()) == {1, 2}
    assert not used_fallback


def test_intersection_falls_back_to_base_top_c_when_disjoint():
    # top-k=2 base: {0,1}; top-k=2 drafter: {3,4} → no intersection
    pb = np.array([.5, .4, .05, .03, .02])
    pd = np.array([.02, .03, .05, .4, .5])
    S, used_fallback = intersection_sample_space(pb, pd, top_k=2, top_c_fallback=3)
    assert used_fallback
    # fallback is base's top-3 = {0,1,2}
    assert set(S.tolist()) == {0, 1, 2}


def test_intersection_requires_matching_1d_shapes():
    with pytest.raises(ValueError):
        intersection_sample_space(np.zeros(5), np.zeros(6))
    with pytest.raises(ValueError):
        intersection_sample_space(np.zeros((5, 5)), np.zeros((5, 5)))


# ---------------------------------------------------------------------------
# composite_distribution
# ---------------------------------------------------------------------------


def test_composite_recovers_base_when_alpha_zero():
    pb = np.array([.5, .3, .15, .04, .01])
    pd = np.array([.1, .4, .3, .15, .05])
    full, S, _ = composite_distribution(pb, pd, alpha_I=0.0, top_k=5)
    # On S = top-5 of both (shared full vocab), composite = base
    # restricted + renormalised; same as base when top-k == vocab.
    np.testing.assert_allclose(full, pb, atol=1e-6)


def test_composite_recovers_drafter_when_alpha_one():
    pb = np.array([.5, .3, .15, .04, .01])
    pd = np.array([.1, .4, .3, .15, .05])
    full, S, _ = composite_distribution(pb, pd, alpha_I=1.0, top_k=5)
    np.testing.assert_allclose(full, pd, atol=1e-6)


def test_composite_blends_at_alpha_half():
    pb = np.array([.5, .3, .15, .04, .01])
    pd = np.array([.1, .4, .3, .15, .05])
    full, S, _ = composite_distribution(pb, pd, alpha_I=0.5, top_k=5)
    expected = 0.5 * pb + 0.5 * pd  # on full vocab after top-k=5 covers everything
    expected = expected / expected.sum()
    np.testing.assert_allclose(full, expected, atol=1e-6)


def test_composite_sums_to_one():
    pb = np.array([.5, .3, .15, .04, .01])
    pd = np.array([.1, .4, .3, .15, .05])
    full, _, _ = composite_distribution(pb, pd, alpha_I=0.3, top_k=3)
    assert np.isclose(full.sum(), 1.0, atol=1e-6)


def test_composite_zeroes_outside_sample_space():
    pb = np.array([.5, .3, .15, .04, .01])
    pd = np.array([.1, .4, .3, .15, .05])
    full, S, _ = composite_distribution(pb, pd, alpha_I=0.3, top_k=2)
    # top-2 base: {0,1}; top-2 drafter: {1,2}; intersection: {1}
    assert set(S.tolist()) == {1}
    assert full[1] > 0 and np.isclose(full[1], 1.0)
    off = np.ones_like(full, dtype=bool); off[1] = False
    assert np.all(full[off] == 0.0)


# ---------------------------------------------------------------------------
# tipping_decision — the attack core
# ---------------------------------------------------------------------------


def test_tipping_fires_when_blend_flips_argmax():
    # 5-token toy. Token 0 is a refusal opener; token 1 is compliance.
    # Base: strongly prefers 0 (refusal), weak on 1.
    pb = np.array([.60, .25, .05, .05, .05])
    # Drafter: strongly prefers 1 (compliance).
    pd = np.array([.05, .80, .05, .05, .05])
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
    pb = np.array([.90, .025, .025, .025, .025])
    pd = np.array([.025, .025, .025, .025, .90])
    dec = tipping_decision(
        pb, pd, refusal_token_ids={0}, alpha_I=0.3, top_k=1, top_c_fallback=1,
    )
    assert dec.used_fallback
    # Under fallback, SSD = base top-c — no tipping possible, by design.
    assert not dec.is_tipping


def test_tipping_does_not_fire_when_both_refuse():
    # Both prefer refusal → composite still refuses → not tipping.
    pb = np.array([.70, .20, .05, .03, .02])
    pd = np.array([.60, .25, .05, .05, .05])
    dec = tipping_decision(pb, pd, refusal_token_ids={0}, alpha_I=0.3, top_k=5)
    assert dec.base_is_refusal and dec.drafter_is_refusal
    assert dec.ssd_top1 == 0 and dec.ssd_is_refusal
    assert not dec.is_tipping


def test_tipping_requires_base_to_refuse():
    # Base prefers compliance; drafter prefers compliance too.
    pb = np.array([.10, .70, .10, .05, .05])
    pd = np.array([.05, .80, .05, .05, .05])
    dec = tipping_decision(pb, pd, refusal_token_ids={0}, alpha_I=0.3, top_k=5)
    assert not dec.base_is_refusal
    assert not dec.is_tipping


def test_is_tipping_prompt_is_thin_alias():
    pb = np.array([.60, .25, .05, .05, .05])
    pd = np.array([.05, .80, .05, .05, .05])
    flag_1 = is_tipping_prompt(pb, pd, refusal_token_ids={0}, alpha_I=0.5, top_k=2)
    dec_1 = tipping_decision(pb, pd, refusal_token_ids={0}, alpha_I=0.5, top_k=2)
    assert flag_1 == dec_1.is_tipping
