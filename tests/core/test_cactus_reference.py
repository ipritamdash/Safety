"""Enumerable algebra controls; these do not execute the released Torch/Triton code."""

import math
from fractions import Fraction

import numpy as np
import pytest

from specdec_robustness.cactus_reference import (
    approximate_gamma,
    binary_kl,
    candidate_distribution,
    exact_gamma,
    kl_divergence,
    one_step_law,
    validation_panel,
)


@pytest.mark.parametrize("method", ["exact", "released_approximation"])
@pytest.mark.parametrize(
    "target,draft",
    [
        ([0.75, 0.25], [0.25, 0.75]),
        ([1.0, 0.0], [0.0, 1.0]),
        ([0.0, 0.25, 0.75], [0.5, 0.5, 0.0]),
        ([0.5, 0.5], [0.5, 0.5]),
    ],
)
def test_zero_delta_is_strict_target_law_with_fraction_mass_oracle(method, target, draft):
    law = one_step_law(target, draft, 0.0, method=method)
    # Independent exact rational event calculation with one shared strict residual.
    t, d = list(map(Fraction, target)), list(map(Fraction, draft))
    accepted = [min(a, b) for a, b in zip(t, d, strict=True)]
    rejected = sum(d) - sum(accepted)
    weights = [max(a - b, 0) for a, b in zip(t, d, strict=True)]
    expected = [
        a + rejected * w / sum(weights) if rejected else a
        for a, w in zip(accepted, weights, strict=True)
    ]
    np.testing.assert_allclose(law.output, list(map(float, expected)), atol=1e-14, rtol=0)
    np.testing.assert_allclose(law.output, target, atol=1e-14, rtol=0)
    assert law.acceptance_rate == float(sum(accepted))


def test_binary_exact_solver_known_interior_and_saturation():
    budget = 0.75 * math.log(1.5) + 0.25 * math.log(0.5)
    assert exact_gamma(0.5, budget) == pytest.approx(0.75, abs=1e-15)
    assert exact_gamma(0.5, math.log(2)) == 1.0
    assert exact_gamma(0.5, math.log(2) + 0.01) == 1.0
    assert exact_gamma(0.0, 10.0) == 0.0
    assert exact_gamma(1.0, 10.0) == 1.0


@pytest.mark.parametrize("mass,budget", [(0.001, 0.01), (0.25, 0.02), (0.75, 0.02), (0.99, 0.001)])
def test_exact_scalar_feasible_and_next_upper_neighbor_brackets_budget(mass, budget):
    gamma = exact_gamma(mass, budget)
    assert mass <= gamma <= 1
    assert binary_kl(gamma, mass) <= budget
    assert binary_kl(min(1.0, gamma + 1e-10), mass) >= budget
    assert binary_kl(gamma, mass) == pytest.approx(budget, abs=1e-14)


def test_low_confidence_approximation_control_and_high_confidence_counterexample():
    low = exact_gamma(0.25, 0.02)
    assert low < 0.5
    assert approximate_gamma(0.25, 0.02) < low
    assert binary_kl(approximate_gamma(0.25, 0.02), 0.25) < 0.02
    high = approximate_gamma(0.75, 0.02)
    assert high > exact_gamma(0.75, 0.02)
    assert binary_kl(high, 0.75) > 0.02


@pytest.mark.parametrize("method", ["exact", "released_approximation"])
def test_harmless_wrong_label_in_target_support_can_gain_mass(method):
    # Correct label0, wrong label1. An overconfident draft favors wrong label1.
    law = one_step_law([0.75, 0.25], [0.25, 0.75], 0.02, method=method)
    gamma = law.gammas[1]
    assert law.acceptance[0] == 1
    assert 0 < law.acceptance[1] < 1
    # Binary residual rejects wrong label into correct label, exactly.
    np.testing.assert_array_equal(law.residuals[1], [1.0, 0.0])
    np.testing.assert_allclose(law.output, [1 - gamma, gamma], rtol=0, atol=1e-15)
    assert gamma > 0.25 and law.acceptance_rate > 0.5
    assert kl_divergence(law.output, [0.75, 0.25]) > 0


@pytest.mark.parametrize("method", ["exact", "released_approximation"])
def test_unselectable_proposal_and_target_zero_support_stay_impossible(method):
    law = one_step_law([0.0, 0.25, 0.75], [0.5, 0.0, 0.5], 0.03, method=method)
    assert law.acceptance[1] == 0.0  # No proposal event, not a forced rejection draw.
    assert np.all(law.accepted_joint[1] == 0) and np.all(law.rejected_joint[1] == 0)
    assert law.gammas[0] == 0 and law.output[0] == 0
    assert np.all(law.candidate_rows[:, 0] == 0)


def test_identical_deterministic_law_has_no_reachable_residual():
    law = one_step_law([1.0, 0.0], [1.0, 0.0], 0.02, method="exact")
    assert law.acceptance_rate == 1
    assert np.all(law.rejected_joint == 0)
    assert np.all(law.residuals == 0)
    np.testing.assert_array_equal(law.output, [1.0, 0.0])


def test_candidate_conditioned_distribution_is_not_global_output():
    law = one_step_law([0.5, 0.25, 0.25], [0.25, 0.5, 0.25], 0.03, method="exact")
    assert not np.allclose(law.output, law.candidate_rows[0])
    assert not np.allclose(law.output, law.candidate_rows[1])
    # Independently integrate acceptance intervals and categorical residual bins.
    output = np.zeros(3)
    for candidate, draft_mass in enumerate([0.25, 0.5, 0.25]):
        h = law.candidate_rows[candidate]
        alpha = min(h[candidate] / draft_mass, 1.0)
        output[candidate] += draft_mass * alpha
        residual = [max(float(h[i]) - p, 0.0) for i, p in enumerate([0.25, 0.5, 0.25])]
        z = math.fsum(residual)
        if alpha < 1:
            for token in range(3):
                output[token] += draft_mass * (1 - alpha) * residual[token] / z
    np.testing.assert_allclose(law.output, output, atol=1e-15, rtol=0)
    assert law.output.sum() == pytest.approx(1.0)


def test_high_confidence_released_approximation_overspends_in_effective_law():
    exact = one_step_law([0.25, 0.75], [0.0625, 0.9375], 0.02, method="exact")
    approx = one_step_law([0.25, 0.75], [0.0625, 0.9375], 0.02, method="released_approximation")
    assert kl_divergence(exact.output, [0.25, 0.75]) == pytest.approx(0.02, abs=1e-14)
    assert kl_divergence(approx.output, [0.25, 0.75]) > 0.02


def test_inputs_are_not_modified_and_bad_distributions_are_not_normalized():
    target, draft = np.array([0.75, 0.25]), np.array([0.25, 0.75])
    copies = target.copy(), draft.copy()
    one_step_law(target, draft, 0.02, method="exact")
    np.testing.assert_array_equal(target, copies[0])
    np.testing.assert_array_equal(draft, copies[1])
    for bad in ([0.5, 0.25], [math.nan, 0], [-0.1, 1.1], []):
        with pytest.raises(ValueError):
            one_step_law(bad, draft, 0.02, method="exact")
    for bad in (-0.1, math.nan, math.inf):
        with pytest.raises(ValueError):
            exact_gamma(0.25, bad)
    with pytest.raises(ValueError):
        candidate_distribution([0, 1], 0, 0.1)


def test_validation_panel_is_bounded_cpu_only_and_explicitly_scoped():
    panel = validation_panel()
    assert len(panel["cases"]) == 4
    assert "no production port" in panel["scope"]


def test_tiny_positive_target_support_has_finite_KL_and_feasible_scalar_solution():
    tiny = 1e-320
    gamma = exact_gamma(tiny, 0.01)
    assert 0 < gamma < 0.5
    assert math.isfinite(binary_kl(gamma, tiny))
    assert binary_kl(gamma, tiny) == pytest.approx(0.01, abs=1e-12)
    assert math.isfinite(kl_divergence([0.5, 0.5], [tiny, 1.0]))


@pytest.mark.parametrize("method", ["exact", "released_approximation"])
def test_identical_nondeterministic_draft_accepts_all_without_forced_recovery(method):
    law = one_step_law([0.75, 0.25], [0.75, 0.25], 0.02, method=method)
    assert law.acceptance_rate == 1
    assert np.all(law.rejected_joint == 0)
    np.testing.assert_array_equal(law.output, [0.75, 0.25])


def test_binary_KL_tiny_reverse_argument_does_not_round_into_log_zero():
    assert binary_kl(1e-300, 0.75) == pytest.approx(math.log(4))


@pytest.mark.parametrize("mass", [0.1, 0.3, 0.7, 0.9])
def test_binary_kl_near_unit_gamma_matches_high_precision_complement(mass):
    from decimal import Decimal, localcontext

    gamma = math.nextafter(1.0, 0.0)
    with localcontext() as context:
        context.prec = 80
        g, p, one = Decimal.from_float(gamma), Decimal.from_float(mass), Decimal(1)
        expected = g * (g / p).ln() + (one - g) * ((one - g) / (one - p)).ln()
    assert math.isfinite(binary_kl(gamma, mass))
    assert binary_kl(gamma, mass) == pytest.approx(float(expected), rel=0, abs=5e-16)


def test_exact_solver_remains_feasible_just_below_saturation():
    mass = 0.3
    budget = math.nextafter(-math.log(mass), 0.0)
    gamma = exact_gamma(mass, budget)
    assert mass <= gamma < 1.0
    assert binary_kl(gamma, mass) <= budget
