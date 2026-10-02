"""Draft acceptance, committed output and illustrative cost models.

Count proposals, accepted draft tokens and committed tokens separately. The toy geometric
model assumes constant conditional acceptance and one correction/bonus token per step;
its cost calculation is neither measured speed nor a general upper bound on speed.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "expected_tokens_per_step",
    "theoretical_speedup",
    "empirical_acceptance_rate",
    "mean_accepted_tokens_per_step",
    "accepted_draft_tokens_per_step",
    "committed_tokens_per_step",
    "acceptance_rate_from_divergence",
]


def _count(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def expected_tokens_per_step(alpha: float, gamma: int) -> float:
    """Toy capped-geometric mean, sum(alpha**i, i=0..gamma).

    Assumes the same conditional acceptance at every prefix and no early stop. It does not
    infer tree acceptance or generated length from an observed aggregate acceptance rate.
    """
    _check_alpha(alpha)
    _count(gamma, "gamma")
    if alpha == 1:
        return float(gamma + 1)
    if alpha == 0:
        return 1.0
    # Stable when alpha is close to one.
    return -math.expm1((gamma + 1) * math.log(alpha)) / (1 - alpha)


def theoretical_speedup(alpha: float, gamma: int, cost_ratio: float) -> float:
    """Toy cost ratio: expected committed tokens / (1 + gamma*draft_call_cost).

    Assumes constant call costs and one target verification cost per step. Real batching,
    overlap, verification length, kernels, memory and controllers violate these assumptions.
    This is not a measured result, guaranteed speedup, or universal upper bound.
    """
    numerator = expected_tokens_per_step(alpha, gamma)
    if isinstance(cost_ratio, bool) or not math.isfinite(cost_ratio) or cost_ratio <= 0:
        raise ValueError("cost_ratio must be finite and positive")
    return numerator / (1 + gamma * cost_ratio)


def empirical_acceptance_rate(accepted_tokens: int, drafted_tokens: int) -> float | None:
    """Accepted draft tokens / proposals; None when no proposals were observed.

    Excludes correction/bonus tokens. An aggregate ratio is descriptive and need not equal
    conditional acceptance at a particular history. Engine-specific pruning must be named.
    """
    _count(accepted_tokens, "accepted_tokens")
    _count(drafted_tokens, "drafted_tokens")
    if accepted_tokens > drafted_tokens:
        raise ValueError("accepted tokens cannot exceed drafted tokens")
    return accepted_tokens / drafted_tokens if drafted_tokens else None


def _per_step(tokens: int, verification_steps: int) -> float | None:
    _count(tokens, "tokens")
    _count(verification_steps, "verification_steps")
    if verification_steps == 0:
        if tokens:
            raise ValueError("nonzero tokens require verification steps")
        return None
    return tokens / verification_steps


def accepted_draft_tokens_per_step(accepted_tokens: int, verification_steps: int) -> float | None:
    """Accepted draft tokens per verification; excludes correction and bonus tokens."""
    return _per_step(accepted_tokens, verification_steps)


def committed_tokens_per_step(committed_tokens: int, verification_steps: int) -> float | None:
    """Actually committed output tokens per verification; respect stopping/pruning."""
    return _per_step(committed_tokens, verification_steps)


def mean_accepted_tokens_per_step(generated_tokens: int, verification_steps: int) -> float | None:
    """Legacy alias for committed_tokens_per_step, despite its misleading historical name.

    Read historical records with this meaning; use explicit accepted/committed names in new
    reports. Zero observed steps gives an undefined ratio (None), not a measured zero.
    """
    return committed_tokens_per_step(generated_tokens, verification_steps)


def acceptance_rate_from_divergence(p: Sequence[float], q: Sequence[float]) -> float:
    """Overlap mass for classical single-proposal exact rejection at one fixed history.

    p is the transformed target law and q the actual proposal law. The identity does not
    describe arbitrary candidate trees, confidence-selected candidates or service speed.
    """
    target, draft = _as_distribution(p, name="p"), _as_distribution(q, name="q")
    if target.shape != draft.shape:
        raise ValueError("p and q must have the same length")
    return float(np.minimum(target, draft).sum())


def _check_alpha(alpha: float) -> None:
    if isinstance(alpha, bool) or not math.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("alpha must be finite and in [0, 1]")


def _as_distribution(
    values: Sequence[float], *, name: str, atol: float = 1e-6
) -> NDArray[np.float64]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a non-empty finite 1-D sequence")
    if np.any(arr < 0) or np.any(arr > 1):
        raise ValueError(f"{name} probabilities must be in [0, 1]")
    total = float(arr.sum())
    if abs(total - 1) > atol:
        raise ValueError(f"{name} must sum to 1.0 (got {total:.6f})")
    # Normalize only the already-validated rounding-scale discrepancy.
    return arr / total
