"""Tests for statistics helpers."""

from __future__ import annotations

import math

import pytest

from specdec_robustness import stats


class TestBootstrapMeanCI:
    def test_ci_brackets_mean(self) -> None:
        samples = [0.40, 0.42, 0.44, 0.46, 0.48, 0.50]
        ci = stats.bootstrap_mean_ci(samples, confidence=0.95, n_resamples=5000, seed=0)
        assert ci.low <= ci.mean <= ci.high
        assert ci.n == len(samples)

    def test_deterministic_under_seed(self) -> None:
        samples = [0.1, 0.2, 0.3, 0.4, 0.5]
        a = stats.bootstrap_mean_ci(samples, seed=7, n_resamples=2000)
        b = stats.bootstrap_mean_ci(samples, seed=7, n_resamples=2000)
        assert (a.low, a.high, a.mean) == (b.low, b.high, b.mean)

    def test_rejects_empty(self) -> None:
        with pytest.raises(ValueError):
            stats.bootstrap_mean_ci([])


class TestCohensD:
    def test_zero_when_identical(self) -> None:
        a = [1.0, 2.0, 3.0, 4.0]
        assert stats.cohens_d(a, a) == 0.0

    def test_sign_follows_mean_difference(self) -> None:
        higher = [5.0, 6.0, 7.0, 8.0]
        lower = [1.0, 2.0, 3.0, 4.0]
        assert stats.cohens_d(higher, lower) > 0

    def test_rejects_tiny_samples(self) -> None:
        with pytest.raises(ValueError):
            stats.cohens_d([1.0], [2.0, 3.0])


class TestIntervalsDisjoint:
    def test_disjoint_true(self) -> None:
        a = stats.BootstrapCI(mean=0.1, low=0.05, high=0.15, confidence=0.95, n=10)
        b = stats.BootstrapCI(mean=0.9, low=0.85, high=0.95, confidence=0.95, n=10)
        assert stats.intervals_disjoint(a, b) is True

    def test_overlap_false(self) -> None:
        a = stats.BootstrapCI(mean=0.4, low=0.3, high=0.5, confidence=0.95, n=10)
        b = stats.BootstrapCI(mean=0.45, low=0.35, high=0.55, confidence=0.95, n=10)
        assert stats.intervals_disjoint(a, b) is False


def test_paired_difference_retains_common_case_variation() -> None:
    # Large case difficulty cancels only with correct within-case pairing.
    baseline = [1.0, 100.0, 1000.0, 10000.0]
    candidate = [3.0, 102.0, 1002.0, 10002.0]
    ci = stats.paired_difference_ci(candidate, baseline, n_resamples=500)
    assert (ci.mean, ci.low, ci.high) == (2, 2, 2)
    assert stats.equivalence_verdict(ci, 3) == "inconclusive"


def test_cluster_resampling_does_not_invent_replication() -> None:
    a = stats.paired_difference_ci([0, 10], [0, 0], clusters=["a", "b"], seed=3)
    b = stats.paired_difference_ci(
        [0, 0, 10, 10], [0, 0, 0, 0], clusters=["a", "a", "b", "b"], seed=3
    )
    assert (a.mean, a.low, a.high) == (b.mean, b.low, b.high)
    assert b.n == 4 and b.n_clusters == 2
    with pytest.raises(ValueError, match="two independent clusters"):
        stats.paired_difference_ci([0, 1], [0, 0], clusters=["same", "same"])


def test_unequal_cluster_sizes_keep_unit_weighted_estimand() -> None:
    ci = stats.paired_difference_ci(
        [0, 0, 0, 8], [0] * 4, clusters=["a", "a", "a", "b"], n_resamples=1000
    )
    assert ci.mean == 2  # Not mean of cluster means (4).
    assert ci.low == 0 and ci.high == 8


def test_equivalence_requires_interval_within_margin() -> None:
    inside = stats.BootstrapCI(0, -0.01, 0.01, 0.9, 100)
    uncertain = stats.BootstrapCI(0, -0.2, 0.2, 0.9, 100)
    outside = stats.BootstrapCI(0.3, 0.2, 0.4, 0.9, 100)
    assert stats.equivalence_verdict(inside, 0.05) == "equivalent"
    assert stats.equivalence_verdict(uncertain, 0.05) == "inconclusive"
    assert stats.equivalence_verdict(outside, 0.05) == "outside_margin"


def test_zero_observed_events_has_nonzero_uncertainty() -> None:
    ci = stats.binomial_interval(0, 100)
    assert ci.low == pytest.approx(0)
    assert ci.high == pytest.approx(0.0369934982)
    assert "Independent Bernoulli" in ci.assumptions
    all_events = stats.binomial_interval(100, 100)
    assert all_events.low == pytest.approx(1 - ci.high)
    assert all_events.high == pytest.approx(1)


def test_unknown_labels_are_bounds_not_a_confidence_interval() -> None:
    bounds = stats.missing_label_bounds(total=10, known_positive=2, unknown=3)
    assert (bounds.low, bounds.high) == (0.2, 0.5)
    assert "not a confidence interval" in bounds.interpretation
    with pytest.raises(ValueError):
        stats.missing_label_bounds(10, 8, 3)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_stats_rejected(value: float) -> None:
    with pytest.raises(ValueError):
        stats.bootstrap_mean_ci([1, value])
    with pytest.raises(ValueError):
        stats.paired_difference_ci([1, value], [0, 0])
    with pytest.raises(ValueError):
        stats.binomial_interval(0, 10, confidence=value)
    with pytest.raises(ValueError):
        stats.equivalence_verdict(stats.BootstrapCI(0, -1, 1, 0.95, 5), value)


def test_distinct_constant_arms_do_not_have_zero_standardized_effect() -> None:
    with pytest.raises(ValueError, match="undefined"):
        stats.cohens_d([1, 1], [2, 2])


@pytest.mark.parametrize("events", [0, 1, 5, 10])
def test_wilson_extreme_valid_confidence(events: int) -> None:
    confidence = math.nextafter(1.0, 0.0)
    ci = stats.binomial_interval(events, 10, confidence=confidence)
    assert 0 <= ci.low <= ci.rate <= ci.high <= 1
    ordinary = stats.binomial_interval(events, 10)
    assert ci.low <= ordinary.low and ci.high >= ordinary.high
    # Independently check the score-test boundary equation.
    from statistics import NormalDist

    z = -NormalDist().inv_cdf((1 - confidence) / 2)
    for endpoint in (ci.low, ci.high):
        if 0 < endpoint < 1:
            assert (ci.rate - endpoint) ** 2 == pytest.approx(
                z**2 * endpoint * (1 - endpoint) / 10, abs=1e-14
            )


@pytest.mark.parametrize("side", ["left", "right"])
def test_overlap_rejects_inverted_interval(side: str) -> None:
    invalid = stats.BootstrapCI(1.5, 2, 1, 0.95, 10)
    valid = stats.BootstrapCI(0, -1, 1, 0.95, 10)
    with pytest.raises(ValueError, match="ordered"):
        stats.intervals_disjoint(*((invalid, valid) if side == "left" else (valid, invalid)))
