"""Finite target-law reference for a fixed DFlash proposal chain.

An outcome is (number of accepted proposals, terminating target token). For
each proper prefix, its mass is the product of the target probabilities of
that prefix times the next token's target probability. The proposed next
token is excluded because that event belongs to a longer accepted prefix.
After all proposals, every target token is a possible bonus. This partitions
the ordinary autoregressive target law, without simulating the GPU algorithm.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray


def chain_outcome_distribution(
    probabilities: NDArray[np.float64], candidates: NDArray[np.int64]
) -> NDArray[np.float64]:
    """Return the joint target law; candidates[0] is the already emitted anchor."""
    p = np.asarray(probabilities, dtype=np.float64)
    c = np.asarray(candidates)
    if p.ndim != 2 or not p.size or c.shape != (p.shape[0],):
        raise ValueError("require a nonempty levels-by-vocabulary table and one chain")
    if c.dtype.kind not in "iu" or np.any(c < 0) or np.any(c >= p.shape[1]):
        raise ValueError("candidate token IDs must be integers within the vocabulary")
    if not np.isfinite(p).all() or np.any(p < 0):
        raise ValueError("target probabilities must be finite and nonnegative")
    if not np.allclose(p.sum(axis=1), 1.0, rtol=0, atol=1e-12):
        raise ValueError("every conditional distribution must sum to one")
    result = np.empty_like(p)
    prefix_mass = 1.0
    for level in range(len(c)):
        result[level] = prefix_mass * p[level]
        if level + 1 < len(c):
            proposed = c[level + 1]
            result[level, proposed] = 0.0
            prefix_mass *= p[level, proposed]
    return result


def simultaneous_frequency_bound(*, samples: int, cells: int, alpha: float) -> float:
    """Two-sided Hoeffding bound with a union bound over the frozen event cells."""
    if samples <= 0 or cells <= 0 or not 0 < alpha < 1:
        raise ValueError("require positive samples/cells and alpha strictly between zero and one")
    return math.sqrt(math.log(2 * cells / alpha) / (2 * samples))
