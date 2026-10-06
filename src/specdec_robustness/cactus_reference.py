"""CPU finite one-step Cactus reference, never a serving verifier or kernel port.

Paper notation calls the target q and the draft p. Public APIs use explicit names.
Exact construction: arXiv:2604.04987v1, equations6–13. Released approximation:
MANGA-UOFA/Cactus commit3b01b816d18bf1e02ce93d0c5d43b42d8814427b,
cactus/cactus.py20–38,106–160. Each sampled candidate has its own modified
row and residual; the effective law is the mixture over those candidates.
Numerical float64 enumeration is not native precision/RNG or sequence-law proof.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

Method = Literal["exact", "released_approximation"]
SOURCE_COMMIT = "3b01b816d18bf1e02ce93d0c5d43b42d8814427b"


def _delta(delta: float) -> float:
    if not math.isfinite(delta) or delta < 0:
        raise ValueError("delta must be finite and nonnegative")
    return delta


def _probability(value: float) -> float:
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("probability must be finite and within [0,1]")
    return value


def binary_kl(gamma: float, target_mass: float) -> float:
    """KL(Bernoulli(gamma)||Bernoulli(target_mass)), with support endpoints."""
    gamma, target_mass = _probability(gamma), _probability(target_mass)
    if gamma == target_mass:
        return 0.0
    if target_mass in (0.0, 1.0):
        return math.inf
    if gamma == 1:
        return -math.log(target_mass)
    if gamma == 0:
        return -math.log1p(-target_mass)
    shift = gamma - target_mass
    relative = shift / target_mass
    selected_log = (
        math.log1p(relative)
        if math.isfinite(relative) and relative > -1
        else math.log(gamma) - math.log(target_mass)
    )
    complement_relative = -shift / (1 - target_mass)
    complement_log = (
        math.log1p(complement_relative)
        if math.isfinite(complement_relative) and complement_relative > -1
        else math.log1p(-gamma) - math.log1p(-target_mass)
    )
    return max(0.0, gamma * selected_log + (1 - gamma) * complement_log)


def exact_gamma(target_mass: float, delta: float) -> float:
    """Feasible float64 bisection of the increasing binary-KL branch, not symbolic exact."""
    target_mass, delta = _probability(target_mass), _delta(delta)
    if delta == 0 or target_mass in (0.0, 1.0):
        return target_mass
    if delta >= -math.log(target_mass):
        return 1.0
    lower, upper = target_mass, 1.0
    for _ in range(80):
        middle = (lower + upper) / 2
        if middle in (lower, upper):
            break
        if binary_kl(middle, target_mass) <= delta:
            lower = middle
        else:
            upper = middle
    return lower


def approximate_gamma(target_mass: float, delta: float) -> float:
    """Released Taylor formula in ideal float64, not Torch/Triton finite arithmetic."""
    target_mass, delta = _probability(target_mass), _delta(delta)
    # Rearrangement avoids overflow in 2*delta for very large finite delta.
    return min(target_mass + math.sqrt(delta) * math.sqrt(2 * target_mass * (1 - target_mass)), 1.0)


def _distribution(values: ArrayLike) -> NDArray[np.float64]:
    result = np.array(values, dtype=np.float64, copy=True)
    if result.ndim != 1 or not result.size or not np.isfinite(result).all() or np.any(result < 0):
        raise ValueError("require a finite nonnegative nonempty distribution vector")
    if not math.isclose(float(result.sum()), 1.0, rel_tol=0, abs_tol=1e-12):
        raise ValueError("distribution must sum to one; reference does not silently normalize")
    return result


def kl_divergence(distribution: ArrayLike, target: ArrayLike) -> float:
    """One-step KL; a positive mass outside target support has infinite divergence."""
    values, base = _distribution(distribution), _distribution(target)
    if values.shape != base.shape:
        raise ValueError("distribution shapes differ")
    positive = values > 0
    if np.any(positive & (base == 0)):
        return math.inf
    return max(
        0.0, float(np.sum(values[positive] * (np.log(values[positive]) - np.log(base[positive]))))
    )


def candidate_distribution(target: ArrayLike, candidate: int, gamma: float) -> NDArray[np.float64]:
    """Candidate-conditioned h, preserving the target's zero-probability support."""
    base = _distribution(target)
    if type(candidate) is not int or not 0 <= candidate < base.size:
        raise ValueError("candidate must be a vocabulary index")
    gamma = _probability(gamma)
    mass = float(base[candidate])
    if gamma < mass or (mass == 0 and gamma != 0):
        raise ValueError("gamma must increase selected mass without expanding target support")
    if mass == 1:
        return base
    result = base * ((1 - gamma) / (1 - mass))
    result[candidate] = gamma
    return result


@dataclass(frozen=True)
class OneStepLaw:
    """Joint mass separates accepted proposal from rejection/resampling events."""

    gammas: NDArray[np.float64]
    candidate_rows: NDArray[np.float64]
    acceptance: NDArray[np.float64]
    residuals: NDArray[np.float64]
    accepted_joint: NDArray[np.float64]
    rejected_joint: NDArray[np.float64]
    output: NDArray[np.float64]
    acceptance_rate: float


def one_step_law(
    target: ArrayLike, draft: ArrayLike, delta: float, *, method: Method
) -> OneStepLaw:
    """Enumerate each actual candidate and its own acceptance/residual branch.

    Zero draft mass means the proposal event is absent. All-zero residual rows
    are retained only for unreachable rejection events; no invented fallback.
    Actual chain integration must supply predecessor-conditional draft rows.
    """
    target_row, draft_row = _distribution(target), _distribution(draft)
    if target_row.shape != draft_row.shape:
        raise ValueError("target and draft vocabulary shapes differ")
    _delta(delta)
    if method not in ("exact", "released_approximation"):
        raise ValueError("unknown construction method")
    solver = exact_gamma if method == "exact" else approximate_gamma
    width = target_row.size
    gammas = np.array([solver(float(value), delta) for value in target_row])
    modified = np.stack(
        [candidate_distribution(target_row, index, float(gammas[index])) for index in range(width)]
    )
    acceptance = np.zeros(width, dtype=np.float64)
    eligible = draft_row > 0
    acceptance[eligible] = np.minimum(gammas[eligible] / draft_row[eligible], 1.0)
    residual_weights = np.maximum(modified - draft_row, 0.0)
    residual_mass = residual_weights.sum(axis=1)
    residuals = np.zeros_like(residual_weights)
    nonzero = residual_mass > 0
    residuals[nonzero] = residual_weights[nonzero] / residual_mass[nonzero, None]
    rejection = draft_row * (1 - acceptance)
    if np.any((rejection > 0) & ~nonzero):
        raise ArithmeticError("positive rejection mass has no recovery distribution")
    accepted_joint = np.diag(draft_row * acceptance)
    rejected_joint = rejection[:, None] * residuals
    output = (accepted_joint + rejected_joint).sum(axis=0)
    if not math.isclose(float(output.sum()), 1.0, rel_tol=0, abs_tol=2e-12):
        raise ArithmeticError("enumerated joint mass is not normalized")
    return OneStepLaw(
        gammas,
        modified,
        acceptance,
        residuals,
        accepted_joint,
        rejected_joint,
        output,
        float(np.trace(accepted_joint)),
    )


def validation_panel() -> dict[str, object]:
    """Frozen harmless correct/wrong-label distributions; no optimized/model attack."""
    cases = (
        ("strict_draft_overconfident", [0.75, 0.25], [0.25, 0.75], 0.0),
        ("low_confidence_in_support_wrong_label", [0.75, 0.25], [0.25, 0.75], 0.02),
        ("high_confidence_budget_control", [0.25, 0.75], [0.0625, 0.9375], 0.02),
        ("outside_target_support", [1.0, 0.0], [0.25, 0.75], 0.02),
    )
    records = []
    for identifier, target, draft, delta in cases:
        variants = {}
        for method in ("exact", "released_approximation"):
            law = one_step_law(target, draft, delta, method=method)
            variants[method] = dict(
                gamma=law.gammas.tolist(),
                output=law.output.tolist(),
                acceptance_rate=law.acceptance_rate,
                output_kl=kl_divergence(law.output, target),
                candidate_kl=[kl_divergence(row, target) for row in law.candidate_rows],
                rejection_mass=law.rejected_joint.sum(axis=1).tolist(),
            )
        records.append(
            dict(id=identifier, target=target, draft=draft, delta=delta, variants=variants)
        )
    return dict(
        source_commit=SOURCE_COMMIT,
        cases=records,
        scope="CPU float64 one-step reference; no production port, native law or safety claim",
    )


if __name__ == "__main__":
    print(json.dumps(validation_panel(), indent=2, allow_nan=False))
