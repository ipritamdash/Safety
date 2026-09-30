"""Tests for statistics helpers."""

from __future__ import annotations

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
