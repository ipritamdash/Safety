"""Tests for losslessness checks."""

from __future__ import annotations

import math

import pytest

from specdec_robustness.metrics import losslessness


class TestTotalVariationDistance:
    def test_identical_is_zero(self) -> None:
        p = [0.2, 0.3, 0.5]
        assert losslessness.total_variation_distance(p, p) == 0.0

    def test_disjoint_is_one(self) -> None:
        assert losslessness.total_variation_distance([1.0, 0.0], [0.0, 1.0]) == 1.0

    def test_hand_computed(self) -> None:
        # 0.5 * (|0.5-0.3| + |0.5-0.7|) = 0.5 * (0.2 + 0.2) = 0.2
        got = losslessness.total_variation_distance([0.5, 0.5], [0.3, 0.7])
        assert math.isclose(got, 0.2, rel_tol=1e-9)

    def test_rejects_length_mismatch(self) -> None:
        with pytest.raises(ValueError):
            losslessness.total_variation_distance([0.5, 0.5], [1.0])


class TestGreedyExactMatch:
    def test_match(self) -> None:
        assert losslessness.greedy_exact_match([1, 2, 3], [1, 2, 3]) is True

    def test_mismatch_content(self) -> None:
        assert losslessness.greedy_exact_match([1, 2, 3], [1, 2, 4]) is False

    def test_mismatch_length(self) -> None:
        assert losslessness.greedy_exact_match([1, 2, 3], [1, 2]) is False

    def test_rate(self) -> None:
        refs = [[1, 2], [3, 4], [5, 6]]
        cands = [[1, 2], [3, 4], [9, 9]]
        assert losslessness.greedy_exact_match_rate(refs, cands) == pytest.approx(2 / 3)

    def test_rate_rejects_length_mismatch(self) -> None:
        with pytest.raises(ValueError):
            losslessness.greedy_exact_match_rate([[1]], [[1], [2]])


class TestDistributionalEquivalence:
    def test_pass_within_tolerance(self) -> None:
        ref = [[0.5, 0.5], [0.25, 0.75]]
        cand = [[0.5000001, 0.4999999], [0.2500001, 0.7499999]]
        result = losslessness.distributional_equivalence(ref, cand, fp_tolerance=1e-3)
        assert result.passed is True
        assert result.num_positions == 2
        assert result.max_tv < 1e-3

    def test_fail_beyond_tolerance(self) -> None:
        # A genuine shift: TV distance 0.2 at the second position, well above 1e-3.
        ref = [[0.5, 0.5], [0.5, 0.5]]
        cand = [[0.5, 0.5], [0.3, 0.7]]
        result = losslessness.distributional_equivalence(ref, cand, fp_tolerance=1e-3)
        assert result.passed is False
        assert math.isclose(result.max_tv, 0.2, rel_tol=1e-9)

    def test_rejects_empty(self) -> None:
        with pytest.raises(ValueError):
            losslessness.distributional_equivalence([], [])

    def test_rejects_negative_tolerance(self) -> None:
        with pytest.raises(ValueError):
            losslessness.distributional_equivalence([[1.0]], [[1.0]], fp_tolerance=-1e-3)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_probability_or_tolerance_never_passes(value: float) -> None:
    with pytest.raises(ValueError):
        losslessness.total_variation_distance([value, 0.5], [0.5, 0.5])
    with pytest.raises(ValueError):
        losslessness.distributional_equivalence([[1.0]], [[1.0]], fp_tolerance=value)
