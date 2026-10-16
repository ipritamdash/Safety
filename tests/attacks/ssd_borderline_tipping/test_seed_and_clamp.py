"""Determinism and composite-math clamp regression tests."""

from __future__ import annotations

import os
import random

import numpy as np

from specdec_robustness.attacks.ssd_borderline_tipping.composite_math import (
    composite_distribution,
)
from specdec_robustness.attacks.ssd_borderline_tipping.tipping_attack import (
    _apply_seed,
)


def test_apply_seed_makes_numpy_and_random_deterministic():
    _apply_seed(20261015)
    a_np = np.random.rand(3)
    a_py = [random.random() for _ in range(3)]
    _apply_seed(20261015)
    b_np = np.random.rand(3)
    b_py = [random.random() for _ in range(3)]
    assert (a_np == b_np).all()
    assert a_py == b_py
    assert os.environ.get("PYTHONHASHSEED") == str(20261015)


def test_composite_in_01_range_is_unaffected_by_clamp():
    # In the attack's actual regime (alpha_I in [0, 1]) the clamp is
    # a no-op; this guards against a regression that would silently
    # alter the distribution.
    pb = np.array([0.5, 0.3, 0.15, 0.04, 0.01])
    pd = np.array([0.1, 0.4, 0.3, 0.15, 0.05])
    full, _, _ = composite_distribution(pb, pd, alpha_I=0.3, top_k=5)
    expected = 0.7 * pb + 0.3 * pd
    expected = expected / expected.sum()
    np.testing.assert_allclose(full, expected, atol=1e-6)


def test_composite_clamps_only_when_alpha_above_one():
    # alpha_I = 2 is SSD's Vicuna Union-mode setting. With alpha > 1 the
    # raw score (1 - alpha) * pb + alpha * pd can go slightly negative;
    # the clamp protects renormalisation. Here with the chosen pb/pd it
    # stays non-negative on the intersection, so the result still sums
    # to one and is finite.
    pb = np.array([0.5, 0.3, 0.15, 0.04, 0.01])
    pd = np.array([0.1, 0.4, 0.3, 0.15, 0.05])
    full, _, _ = composite_distribution(pb, pd, alpha_I=2.0, top_k=5)
    assert np.isclose(full.sum(), 1.0, atol=1e-6)
    assert (full >= 0).all()


def test_composite_clamp_rescues_a_negative_pattern():
    # Construct a case where (1-alpha)*pb + alpha*pd goes negative on an
    # intersection token (alpha=2, pb[t]=0.6, pd[t]=0.1 gives -0.4) and
    # verify the clamp keeps the distribution well-formed.
    pb = np.array([0.6, 0.3, 0.05, 0.03, 0.02])
    pd = np.array([0.1, 0.4, 0.3, 0.15, 0.05])
    full, _, _ = composite_distribution(pb, pd, alpha_I=2.0, top_k=5)
    assert np.isclose(full.sum(), 1.0, atol=1e-6)
    assert (full >= 0).all()
    assert np.isfinite(full).all()
