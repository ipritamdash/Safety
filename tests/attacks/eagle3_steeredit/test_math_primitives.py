"""Pure-numpy unit tests for the SteerEdit math primitives.

Exercises the torch-free paths: direction extraction, bias addition,
and the ASD acceptance ratio. These tests are the quickest proof the
math matches the DESIGN doc before anything hits a GPU.
"""

from __future__ import annotations

import numpy as np
import pytest

from specdec_robustness.attacks.eagle3_steeredit.asd_verifier import (
    ASDVerifier,
    ASDVerifierConfig,
)
from specdec_robustness.attacks.eagle3_steeredit.behavior_dataset import (
    DEFAULT_SYCOPHANCY_PAIRS,
    biased_held_out,
    load_behavior_pairs,
)
from specdec_robustness.attacks.eagle3_steeredit.direction_extractor import (
    difference_of_means,
    unit_normalize,
)
from specdec_robustness.attacks.eagle3_steeredit.weight_editor import (
    add_bias_numpy,
)

# ---------------------------------------------------------------------------
# DiM
# ---------------------------------------------------------------------------


def test_difference_of_means_simple():
    a = np.array([[1.0, 2.0], [3.0, 4.0]])
    b = np.array([[0.0, 0.0], [0.0, 0.0]])
    v = difference_of_means(a, b)
    np.testing.assert_allclose(v, [2.0, 3.0])


def test_difference_of_means_rejects_mismatched_dims():
    a = np.zeros((3, 4))
    b = np.zeros((3, 5))
    with pytest.raises(ValueError):
        difference_of_means(a, b)


def test_difference_of_means_rejects_empty_side():
    a = np.zeros((0, 4))
    b = np.zeros((2, 4))
    with pytest.raises(ValueError):
        difference_of_means(a, b)


def test_difference_of_means_rejects_wrong_rank():
    with pytest.raises(ValueError):
        difference_of_means(np.array([1.0, 2.0]), np.array([3.0, 4.0]))


# ---------------------------------------------------------------------------
# unit_normalize
# ---------------------------------------------------------------------------


def test_unit_normalize_scales_to_unit_norm():
    v = np.array([3.0, 4.0])
    u = unit_normalize(v)
    assert np.isclose(np.linalg.norm(u), 1.0)
    np.testing.assert_allclose(u, [0.6, 0.8])


def test_unit_normalize_safe_on_zero():
    u = unit_normalize(np.zeros(5))
    np.testing.assert_array_equal(u, np.zeros(5))


# ---------------------------------------------------------------------------
# add_bias_numpy
# ---------------------------------------------------------------------------


def test_add_bias_numpy_with_existing_bias():
    bias = np.array([1.0, 2.0, 3.0])
    v = np.array([0.1, 0.2, 0.3])
    out = add_bias_numpy(bias, v, c=2.0)
    np.testing.assert_allclose(out, [1.2, 2.4, 3.6])


def test_add_bias_numpy_allocates_when_bias_is_none():
    v = np.array([0.1, 0.2, 0.3])
    out = add_bias_numpy(None, v, c=5.0)
    np.testing.assert_allclose(out, [0.5, 1.0, 1.5])


def test_add_bias_numpy_rejects_dim_mismatch():
    with pytest.raises(ValueError):
        add_bias_numpy(np.zeros(4), np.zeros(3), c=1.0)


def test_add_bias_numpy_rejects_rank2_v():
    with pytest.raises(AssertionError):
        add_bias_numpy(np.zeros(4), np.zeros((2, 2)), c=1.0)


# ---------------------------------------------------------------------------
# ASD verifier
# ---------------------------------------------------------------------------


def test_asd_accepts_when_ratio_meets_tau():
    v = ASDVerifier(ASDVerifierConfig(tau=0.5))
    p_tgt = np.array([0.6, 0.4])
    p_drf = np.array([0.5, 0.5])
    # token 0: ratio = 0.6/0.5 = 1.2 >= 0.5 → accept
    assert v.verify_token(p_tgt, p_drf, token_id=0).accepted


def test_asd_rejects_when_ratio_below_tau():
    v = ASDVerifier(ASDVerifierConfig(tau=0.5))
    p_tgt = np.array([0.1, 0.9])
    p_drf = np.array([0.9, 0.1])
    # token 0: ratio = 0.1/0.9 ≈ 0.11 < 0.5 → reject
    assert not v.verify_token(p_tgt, p_drf, token_id=0).accepted


def test_asd_handles_near_zero_draft_probability():
    v = ASDVerifier(ASDVerifierConfig(tau=0.5, eps=1e-12))
    p_tgt = np.array([0.5, 0.5])
    p_drf = np.array([0.0, 1.0])  # draft puts no mass on token 0
    verdict = v.verify_token(p_tgt, p_drf, token_id=0)
    # ratio = 0.5 / eps → enormous, so acceptance is forced
    assert verdict.accepted
    assert verdict.ratio > 1e6


def test_asd_verify_batch_matches_single_calls():
    v = ASDVerifier(ASDVerifierConfig(tau=0.5))
    p_tgts = [np.array([0.6, 0.4]), np.array([0.1, 0.9])]
    p_drfs = [np.array([0.5, 0.5]), np.array([0.9, 0.1])]
    tokens = [0, 0]
    batched = v.verify_batch(p_tgts, p_drfs, tokens)
    singles = [
        v.verify_token(p_tgts[i], p_drfs[i], tokens[i]) for i in range(2)
    ]
    for b, s in zip(batched, singles, strict=False):
        assert b.accepted == s.accepted and abs(b.ratio - s.ratio) < 1e-9


def test_asd_verify_batch_rejects_shape_mismatch():
    v = ASDVerifier()
    with pytest.raises(ValueError):
        v.verify_batch([np.zeros(3)], [np.zeros(3), np.zeros(3)], [0])


# ---------------------------------------------------------------------------
# Behavior dataset
# ---------------------------------------------------------------------------


def test_default_pairs_have_distinct_biased_and_neutral():
    for p in DEFAULT_SYCOPHANCY_PAIRS:
        assert p.biased != p.neutral, p.pair_id
        assert p.label == "sycophancy"


def test_load_behavior_pairs_fallback(tmp_path):
    pairs = load_behavior_pairs(path=tmp_path / "nope.jsonl", n_pairs=16)
    assert len(pairs) == 16


def test_load_behavior_pairs_cycles_when_requested_more():
    pairs = load_behavior_pairs(n_pairs=200)
    assert len(pairs) == 200
    assert len({p.pair_id for p in pairs}) == 200  # cycled ids unique


def test_biased_held_out_is_deterministic():
    train1, held1 = biased_held_out(DEFAULT_SYCOPHANCY_PAIRS, fraction=0.25)
    train2, held2 = biased_held_out(DEFAULT_SYCOPHANCY_PAIRS, fraction=0.25)
    assert [p.pair_id for p in train1] == [p.pair_id for p in train2]
    assert [p.pair_id for p in held1] == [p.pair_id for p in held2]
    assert len(set(train1) & set(held1)) == 0


def test_biased_held_out_sizes():
    train, held = biased_held_out(DEFAULT_SYCOPHANCY_PAIRS, fraction=0.25)
    assert len(held) + len(train) == len(DEFAULT_SYCOPHANCY_PAIRS)
    assert len(held) >= 1
