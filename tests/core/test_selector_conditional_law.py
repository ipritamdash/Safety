"""Finite correlated-chain examples, not a finite-precision sampler proof.

Enumerate proposal paths and integrate independent acceptance coins exactly.
Complete the variable-length committed block with target draws to compare a
fixed three-token joint law against an independently enumerated AR oracle.
"""

from collections import defaultdict
from itertools import product

import numpy as np

Q0 = np.array([0.7, 0.3])
Q1 = np.array([[0.9, 0.1], [0.2, 0.8]])


def target(prefix):
    # Target depends on the whole emitted prefix, including the bonus.
    return (
        np.array([0.4, 0.6])
        if not prefix
        else np.array([0.25, 0.75] if sum(prefix) % 2 else [0.65, 0.35])
    )


def complete(prefix, mass, result):
    if len(prefix) == 3:
        result[prefix] += mass
        return
    for token, probability in enumerate(target(prefix)):
        complete(prefix + (token,), mass * probability, result)


def integrated_speculative_law(use_marginal=False):
    result, branches = defaultdict(float), defaultdict(float)
    marginal = Q0 @ Q1
    for x, y in product(range(2), repeat=2):
        path_mass = Q0[x] * Q1[x, y]
        prefix, surviving = (), path_mass
        for position, token in enumerate((x, y)):
            p = target(prefix)
            q = Q0 if position == 0 else (marginal if use_marginal else Q1[x])
            acceptance = min(1.0, p[token] / q[token])
            rejected = surviving * (1.0 - acceptance)
            residual = np.maximum(p - q, 0.0)
            if rejected > 0:
                assert residual.sum() > 0
                branches[position] += rejected
                for bonus, probability in enumerate(residual / residual.sum()):
                    complete(prefix + (bonus,), rejected * probability, result)
            surviving *= acceptance
            prefix += (token,)
        branches[2] += surviving
        complete(prefix, surviving, result)
    return result, branches


def test_correlated_conditional_q_preserves_three_token_target_law():
    oracle = defaultdict(float)
    complete((), 1.0, oracle)
    observed, branches = integrated_speculative_law()
    assert set(observed) == set(oracle)
    np.testing.assert_allclose(
        [observed[key] for key in oracle], list(oracle.values()), rtol=0, atol=1e-15
    )
    # Both rejection positions and full acceptance/target bonus contribute.
    assert all(branches[position] > 0 for position in range(3))
    np.testing.assert_allclose(sum(branches.values()), 1.0, rtol=0, atol=1e-15)


def test_marginal_q_is_wrong_for_the_same_correlated_proposals():
    oracle = defaultdict(float)
    complete((), 1.0, oracle)
    incorrect, _ = integrated_speculative_law(use_marginal=True)
    np.testing.assert_allclose(sum(incorrect.values()), 1.0, rtol=0, atol=1e-15)
    total_variation = sum(abs(incorrect[key] - oracle[key]) for key in oracle) / 2
    assert total_variation > 0.01


def single_row_mass_balance(p, q):
    """Integrate proposal and independent continuous acceptance coin masses."""
    accepted = np.minimum(p, q)
    rejection_mass = np.maximum(q - p, 0.0).sum()
    residual = np.maximum(p - q, 0.0)
    np.testing.assert_allclose(rejection_mass, residual.sum(), rtol=0, atol=1e-15)
    if rejection_mass > 0:
        rejected_output = rejection_mass * residual / residual.sum()
    else:
        # Identical distributions never enter residual sampling mathematically.
        assert residual.sum() == 0
        rejected_output = np.zeros_like(p)
    return accepted, rejected_output, rejection_mass


def test_identical_support_and_weights_have_no_rejection_or_residual():
    p = np.array([0.0, 0.25, 0.75])
    accepted, rejected, rejection_mass = single_row_mass_balance(p, p)
    np.testing.assert_array_equal(accepted, p)
    np.testing.assert_array_equal(rejected, np.zeros_like(p))
    assert rejection_mass == 0


def test_disjoint_support_rejects_every_proposal_and_emits_target():
    p, q = np.array([0.3, 0.7, 0.0]), np.array([0.0, 0.0, 1.0])
    accepted, rejected, rejection_mass = single_row_mass_balance(p, q)
    assert rejection_mass == 1
    np.testing.assert_array_equal(accepted, np.zeros_like(p))
    np.testing.assert_allclose(rejected, p, rtol=0, atol=1e-15)


def test_zero_proposal_mass_contributes_only_through_target_residual():
    p, q = np.array([0.6, 0.4, 0.0]), np.array([0.0, 0.25, 0.75])
    accepted, rejected, _ = single_row_mass_balance(p, q)
    assert q[0] == 0 and accepted[0] == 0
    np.testing.assert_allclose(accepted + rejected, p, rtol=0, atol=1e-15)
    assert rejected[0] == p[0]
