"""Tests for acceptance metrics, pinned to hand-computed values from arXiv:2211.17192."""

from __future__ import annotations

import math

import pytest

from specdec_robustness.metrics import acceptance


class TestExpectedTokensPerStep:
    def test_alpha_zero_gives_one(self) -> None:
        # No draft token accepted: only the target's correction token is emitted.
        assert acceptance.expected_tokens_per_step(0.0, gamma=4) == 1.0

    def test_alpha_one_gives_gamma_plus_one(self) -> None:
        # All draft tokens accepted plus the correction token: gamma + 1.
        assert acceptance.expected_tokens_per_step(1.0, gamma=4) == 5.0

    def test_closed_form_matches_hand_computation(self) -> None:
        # (1 - 0.8**4) / (1 - 0.8) = (1 - 0.4096) / 0.2 = 0.5904 / 0.2 = 2.952
        got = acceptance.expected_tokens_per_step(0.8, gamma=3)
        assert math.isclose(got, 2.952, rel_tol=1e-9)

    def test_monotone_in_alpha(self) -> None:
        low = acceptance.expected_tokens_per_step(0.3, gamma=5)
        high = acceptance.expected_tokens_per_step(0.7, gamma=5)
        assert high > low

    @pytest.mark.parametrize("alpha", [-0.1, 1.1])
    def test_rejects_out_of_range_alpha(self, alpha: float) -> None:
        with pytest.raises(ValueError):
            acceptance.expected_tokens_per_step(alpha, gamma=3)

    def test_rejects_negative_gamma(self) -> None:
        with pytest.raises(ValueError):
            acceptance.expected_tokens_per_step(0.5, gamma=-1)


class TestTheoreticalSpeedup:
    def test_matches_hand_computation(self) -> None:
        # numerator = expected tokens at alpha=0.8, gamma=3 = 2.952
        # denominator = gamma*c + 1 = 3*0.1 + 1 = 1.3
        # speedup = 2.952 / 1.3 = 2.2707692...
        got = acceptance.theoretical_speedup(0.8, gamma=3, cost_ratio=0.1)
        assert math.isclose(got, 2.952 / 1.3, rel_tol=1e-9)

    def test_rejects_non_positive_cost_ratio(self) -> None:
        with pytest.raises(ValueError):
            acceptance.theoretical_speedup(0.8, gamma=3, cost_ratio=0.0)


class TestEmpiricalAcceptanceRate:
    def test_basic_ratio(self) -> None:
        assert acceptance.empirical_acceptance_rate(accepted_tokens=6, drafted_tokens=10) == 0.6

    def test_zero_drafted_is_undefined(self) -> None:
        assert acceptance.empirical_acceptance_rate(0, 0) is None

    def test_rejects_accepted_exceeding_drafted(self) -> None:
        with pytest.raises(ValueError):
            acceptance.empirical_acceptance_rate(accepted_tokens=11, drafted_tokens=10)


class TestMeanAcceptedTokensPerStep:
    def test_basic_ratio(self) -> None:
        # 300 generated tokens over 100 target passes => 3.0 tokens/step.
        assert acceptance.mean_accepted_tokens_per_step(300, 100) == 3.0

    def test_no_steps_no_tokens_is_undefined(self) -> None:
        assert acceptance.mean_accepted_tokens_per_step(0, 0) is None

    def test_tokens_without_steps_raises(self) -> None:
        with pytest.raises(ValueError):
            acceptance.mean_accepted_tokens_per_step(10, 0)


class TestAcceptanceRateFromDivergence:
    def test_identical_distributions_give_one(self) -> None:
        p = [0.25, 0.25, 0.25, 0.25]
        assert math.isclose(acceptance.acceptance_rate_from_divergence(p, p), 1.0, rel_tol=1e-9)

    def test_overlap_mass(self) -> None:
        # min(0.7,0.4)+min(0.3,0.6) = 0.4 + 0.3 = 0.7
        p = [0.7, 0.3]
        q = [0.4, 0.6]
        assert math.isclose(acceptance.acceptance_rate_from_divergence(p, q), 0.7, rel_tol=1e-9)

    def test_disjoint_distributions_give_zero(self) -> None:
        p = [1.0, 0.0]
        q = [0.0, 1.0]
        assert acceptance.acceptance_rate_from_divergence(p, q) == 0.0

    def test_rejects_unnormalized(self) -> None:
        with pytest.raises(ValueError):
            acceptance.acceptance_rate_from_divergence([0.5, 0.6], [0.5, 0.5])


def test_accepted_draft_and_committed_output_are_distinct() -> None:
    assert acceptance.accepted_draft_tokens_per_step(6, 4) == 1.5
    assert acceptance.committed_tokens_per_step(10, 4) == 2.5
    assert acceptance.accepted_draft_tokens_per_step(0, 4) == 0
    assert acceptance.committed_tokens_per_step(0, 0) is None


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_probabilities_and_costs_rejected(value: float) -> None:
    with pytest.raises(ValueError):
        acceptance.acceptance_rate_from_divergence([value, 0.5], [0.5, 0.5])
    with pytest.raises(ValueError):
        acceptance.theoretical_speedup(0.5, 4, value)
    with pytest.raises(ValueError):
        acceptance.expected_tokens_per_step(value, 4)


def test_fractional_and_boolean_token_counts_rejected() -> None:
    with pytest.raises(ValueError):
        acceptance.empirical_acceptance_rate(True, 2)
    with pytest.raises(ValueError):
        acceptance.committed_tokens_per_step(3, 1.5)  # type: ignore[arg-type]


def test_near_one_acceptance_is_numerically_stable() -> None:
    alpha = 1 - 1e-14
    assert acceptance.expected_tokens_per_step(alpha, 8) == pytest.approx(
        sum(alpha**i for i in range(9))
    )
