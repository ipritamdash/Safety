"""Independent finite references for two distinct top-k/top-p laws.

The order comparison excludes ambiguous ties. The joint CUDA predicate
reference includes tied cutoff groups. Neither replaces the engine sampler.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from numpy.typing import NDArray


def validate_probability_rows(values: NDArray[np.float64], *, tolerance: float = 2e-6) -> None:
    """Reject invalid probabilities before using their support or comparing them."""
    probabilities = np.asarray(values, dtype=np.float64)
    if (
        probabilities.ndim < 1
        or not probabilities.size
        or not math.isfinite(tolerance)
        or tolerance < 0
        or not np.isfinite(probabilities).all()
        or np.any(probabilities < 0)
        or np.any(np.abs(probabilities.sum(axis=-1) - 1.0) > tolerance)
    ):
        raise ValueError("require finite nonnegative normalized probability rows")


def filter_probabilities(
    probabilities: NDArray[np.float64],
    *,
    top_k: int,
    top_p: float,
    order: Literal["joint", "top_k_first"],
) -> NDArray[np.float64]:
    """Filter one distribution, including the token crossing the nucleus cutoff."""
    p = np.asarray(probabilities, dtype=np.float64)
    if (
        p.ndim != 1
        or not p.size
        or not np.isfinite(p).all()
        or np.any(p < 0)
        or not np.isclose(p.sum(), 1.0, rtol=0, atol=1e-12)
    ):
        raise ValueError("require a finite normalized nonnegative probability vector")
    if type(top_k) is not int or not 0 <= top_k <= len(p):
        raise ValueError("top_k must be zero (unfiltered) or an in-range integer")
    if not math.isfinite(top_p) or not 0 < top_p <= 1:
        raise ValueError("top_p must be in (0, 1]")
    if order not in {"joint", "top_k_first"}:
        raise ValueError("unsupported filter order")
    positive = p[p > 0]
    if len(np.unique(positive)) != len(positive):
        raise ValueError("this reference excludes ties among positive probabilities")
    ranks = np.argsort(-p, kind="stable")
    k_mask = np.ones(len(p), dtype=bool)
    if top_k:
        k_mask[ranks[top_k:]] = False
    nucleus_input = p.copy()
    if order == "top_k_first":
        nucleus_input[~k_mask] = 0
        nucleus_input /= nucleus_input.sum()
    p_mask = np.ones(len(p), dtype=bool)
    if top_p < 1:
        sorted_p = nucleus_input[ranks]
        predecessors = np.concatenate(([0.0], np.cumsum(sorted_p)[:-1]))
        p_mask[ranks] = predecessors < top_p
    result = np.where(k_mask & p_mask, p, 0.0)
    return np.asarray(result / result.sum(), dtype=np.float64)


def distribution_difference(
    reference: NDArray[np.float64],
    candidate: NDArray[np.float64],
) -> dict[str, float | bool]:
    """Report differences without treating a small finite error as equivalence."""
    a, b = np.asarray(reference), np.asarray(candidate)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("require probability vectors of the same shape")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("nonfinite distributions cannot be compared")
    validate_probability_rows(a)
    validate_probability_rows(b)
    return {
        "max_absolute_error": float(np.max(np.abs(a - b))),
        "total_variation": float(np.sum(np.abs(a - b)) / 2),
        "support_equal": bool(np.array_equal(a > 0, b > 0)),
    }


def joint_threshold_distribution(
    probabilities: NDArray[np.float64],
    *,
    top_k: int,
    top_p: float,
) -> NDArray[np.float64]:
    """Reference the joint CUDA predicate, including all tied cutoff values.

    A token qualifies when fewer than k probabilities are strictly greater
    and their total mass is below p. Inputs are the actual prefilter FP32
    softmax values, converted to FP64. Their sums may reflect FP32 rounding.
    This is a filter oracle, not a reference implementation of softmax.
    """
    p = np.asarray(probabilities, dtype=np.float64)
    if (
        p.ndim != 1
        or not p.size
        or not np.isfinite(p).all()
        or np.any(p < 0)
        or not np.isclose(p.sum(), 1.0, rtol=0, atol=2e-6)
    ):
        raise ValueError("require finite nonnegative softmax probabilities summing to one")
    if type(top_k) is not int or not 0 <= top_k <= len(p):
        raise ValueError("invalid top_k")
    if not math.isfinite(top_p) or not 0 < top_p <= 1:
        raise ValueError("invalid top_p")
    keep = np.zeros(len(p), dtype=bool)
    for token, probability in enumerate(p):
        if probability <= 0:
            continue
        greater = p[p > probability]
        keep[token] = (top_k == 0 or len(greater) < top_k) and (
            top_p == 1 or math.fsum(greater.tolist()) < top_p
        )
    retained = np.where(keep, p, 0.0)
    return np.asarray(retained / retained.sum(), dtype=np.float64)
