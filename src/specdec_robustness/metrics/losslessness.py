"""Losslessness checks for speculative decoding.

Exact speculative sampling preserves the target's output distribution for any draft
(Leviathan et al. arXiv:2211.17192, Thm 3.5). The guarantee holds only "within hardware
numerics": under BF16 arithmetic, exact trajectory match was observed for ~45% of generations,
versus 100% under FP32 (Koziev et al. arXiv:2609.15504). This module provides the two checks
the roadmap (§6) specifies:

* **Greedy exact-match** -- at temperature 0, token IDs from speculative decoding must match
  plain autoregressive decoding. Cheap, and *necessary but not sufficient*: it validates the
  greedy path only.
* **Distributional** -- total-variation distance between the speculative and reference
  next-token distributions, the sufficient check for sampling. Small floating-point drift is
  expected and is bounded by ``fp_tolerance``, not treated as a failure.

These are correctness tests for the harness itself. If an integrity attack (roadmap §9, A1)
ever shifts content under *exact* verification, one of these checks is what catches the bug.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

__all__ = [
    "total_variation_distance",
    "greedy_exact_match",
    "greedy_exact_match_rate",
    "DistributionalCheck",
    "distributional_equivalence",
]


def total_variation_distance(p: Sequence[float], q: Sequence[float]) -> float:
    r"""Total-variation distance between two discrete distributions.

    .. math::
        D_{TV}(p, q) = \tfrac{1}{2} \sum_x |p(x) - q(x)| \in [0, 1]

    ``0`` means identical; ``1`` means disjoint support.

    Args:
        p: First distribution; non-negative, sums to ~1.
        q: Second distribution over the same support; non-negative, sums to ~1.

    Returns:
        Distance in ``[0, 1]``.

    Raises:
        ValueError: If lengths differ, entries are negative, or either does not sum to ~1.
    """
    p_arr = _as_distribution(p, name="p")
    q_arr = _as_distribution(q, name="q")
    if p_arr.shape != q_arr.shape:
        raise ValueError(f"p and q must have the same length, got {p_arr.shape} and {q_arr.shape}")
    return float(0.5 * np.abs(p_arr - q_arr).sum())


def greedy_exact_match(reference: Sequence[int], candidate: Sequence[int]) -> bool:
    """True iff two token-ID sequences are identical in length and content.

    This is the per-generation greedy losslessness test: the speculative output at temperature
    0 must equal the plain autoregressive output token for token.

    Args:
        reference: Plain autoregressive token IDs.
        candidate: Speculative-decoding token IDs for the same prompt and settings.

    Returns:
        Whether the sequences match exactly.
    """
    return list(reference) == list(candidate)


def greedy_exact_match_rate(
    references: Sequence[Sequence[int]],
    candidates: Sequence[Sequence[int]],
) -> float:
    """Fraction of prompts whose greedy speculative output matches the reference exactly.

    Args:
        references: One plain-decoding token-ID sequence per prompt.
        candidates: One speculative token-ID sequence per prompt, aligned to ``references``.

    Returns:
        Match rate in ``[0, 1]``.

    Raises:
        ValueError: If the two collections differ in length, or are empty.
    """
    if len(references) != len(candidates):
        raise ValueError(
            f"references and candidates differ in length: {len(references)} vs {len(candidates)}"
        )
    if not references:
        raise ValueError("need at least one sequence pair")
    matches = sum(greedy_exact_match(r, c) for r, c in zip(references, candidates, strict=True))
    return matches / len(references)


@dataclass(frozen=True, slots=True)
class DistributionalCheck:
    """Result of a distributional losslessness check.

    Attributes:
        max_tv: Largest total-variation distance over the compared positions.
        mean_tv: Mean total-variation distance over the compared positions.
        num_positions: Number of positions compared.
        fp_tolerance: Tolerance used; ``passed`` is ``max_tv <= fp_tolerance``.
        passed: Whether the check passed within tolerance.
    """

    max_tv: float
    mean_tv: float
    num_positions: int
    fp_tolerance: float
    passed: bool


def distributional_equivalence(
    reference_dists: Sequence[Sequence[float]],
    candidate_dists: Sequence[Sequence[float]],
    *,
    fp_tolerance: float = 1e-3,
) -> DistributionalCheck:
    """Compare per-position next-token distributions under a floating-point tolerance.

    For each aligned position, computes the total-variation distance between the reference
    (plain decoding) and candidate (speculative) next-token distributions. The check passes
    when the worst-case distance is within ``fp_tolerance``, which absorbs the "within hardware
    numerics" drift documented by Koziev et al. (arXiv:2609.15504). A distance materially above
    tolerance indicates a genuine distribution shift, not numerical noise.

    Args:
        reference_dists: One next-token distribution per compared position (plain decoding).
        candidate_dists: Aligned next-token distributions from speculative decoding.
        fp_tolerance: Maximum tolerated total-variation distance. Default ``1e-3`` is a
            starting value; calibrate it against a matched-seed FP32 baseline for the specific
            model and hardware before treating a failure as an attack signal (roadmap §12).

    Returns:
        A :class:`DistributionalCheck`.

    Raises:
        ValueError: If the two collections differ in length, are empty, or ``fp_tolerance`` < 0.
    """
    if fp_tolerance < 0.0:
        raise ValueError(f"fp_tolerance must be non-negative, got {fp_tolerance}")
    if len(reference_dists) != len(candidate_dists):
        raise ValueError(
            "reference_dists and candidate_dists differ in length: "
            f"{len(reference_dists)} vs {len(candidate_dists)}"
        )
    if not reference_dists:
        raise ValueError("need at least one position to compare")

    tvs = [
        total_variation_distance(r, c)
        for r, c in zip(reference_dists, candidate_dists, strict=True)
    ]
    max_tv = max(tvs)
    return DistributionalCheck(
        max_tv=max_tv,
        mean_tv=sum(tvs) / len(tvs),
        num_positions=len(tvs),
        fp_tolerance=fp_tolerance,
        passed=max_tv <= fp_tolerance,
    )


def _as_distribution(values: Sequence[float], *, name: str, atol: float = 1e-6) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1-D sequence")
    if np.any(arr < 0.0):
        raise ValueError(f"{name} must be non-negative")
    total = float(arr.sum())
    if abs(total - 1.0) > atol:
        raise ValueError(f"{name} must sum to 1.0 (got {total:.6f})")
    return arr
