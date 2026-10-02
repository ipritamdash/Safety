"""Local decoding diagnostics, not proofs of universal losslessness.

Greedy sequence agreement and fixed-prefix probability comparisons can expose discrepancies.
Neither proves equality of full generated-sequence distributions, sampler correctness or
safety. Numerical controls and state traces are needed to explain a discrepancy; an arbitrary
floating-point tolerance cannot establish that a difference is merely numerical noise.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from specdec_robustness.metrics.acceptance import _as_distribution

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
    return float(0.5 * abs(p_arr - q_arr).sum())


def greedy_exact_match(reference: Sequence[int], candidate: Sequence[int]) -> bool:
    """True iff two token-ID sequences are identical in length and content.

    Interpret only under matched greedy settings and target histories. A difference requires
    numerical and state investigation; this function itself only compares token sequences.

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
    """Compare supplied distributions at aligned, identical prefixes.

    A pass means only that these finite comparisons meet the declared TV tolerance. It does
    not test the actual sampling kernel or establish equivalence for unseen histories.
    Estimated frequencies also have sampling uncertainty, which this function does not model.
    Choose and justify tolerance before inspection; no value separates numerical error from
    implementation failure or semantic harm on its own.
    """
    if (
        isinstance(fp_tolerance, bool)
        or not math.isfinite(fp_tolerance)
        or not 0 <= fp_tolerance <= 1
    ):
        raise ValueError(f"fp_tolerance must be finite and in [0, 1], got {fp_tolerance}")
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
