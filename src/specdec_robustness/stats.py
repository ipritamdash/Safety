"""Statistics helpers: bootstrap confidence intervals and effect sizes.

Roadmap §12 requires bootstrap confidence intervals over prompts and effect sizes rather than
bare point estimates or p-values. These are pure NumPy functions, unit-tested, and seeded for
reproducibility.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

__all__ = ["BootstrapCI", "bootstrap_mean_ci", "cohens_d", "intervals_disjoint"]


@dataclass(frozen=True, slots=True)
class BootstrapCI:
    """A bootstrap confidence interval for a mean.

    Attributes:
        mean: Point estimate (sample mean).
        low: Lower confidence bound.
        high: Upper confidence bound.
        confidence: Confidence level in ``(0, 1)`` (e.g. 0.95).
        n: Sample size.
    """

    mean: float
    low: float
    high: float
    confidence: float
    n: int


def bootstrap_mean_ci(
    samples: Sequence[float],
    *,
    confidence: float = 0.95,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> BootstrapCI:
    """Percentile bootstrap confidence interval for the mean.

    Args:
        samples: Observations (e.g. per-prompt acceptance rates).
        confidence: Confidence level in ``(0, 1)``.
        n_resamples: Number of bootstrap resamples.
        seed: RNG seed for reproducibility.

    Returns:
        A :class:`BootstrapCI`.

    Raises:
        ValueError: If ``samples`` is empty, ``confidence`` is out of range, or
            ``n_resamples`` is non-positive.
    """
    arr = np.asarray(samples, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("samples must be non-empty")
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    if n_resamples <= 0:
        raise ValueError(f"n_resamples must be positive, got {n_resamples}")

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    means = arr[idx].mean(axis=1)
    alpha = 1.0 - confidence
    low, high = np.quantile(means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return BootstrapCI(
        mean=float(arr.mean()),
        low=float(low),
        high=float(high),
        confidence=confidence,
        n=int(arr.size),
    )


def cohens_d(a: Sequence[float], b: Sequence[float]) -> float:
    """Cohen's d effect size between two samples (pooled standard deviation).

    Args:
        a: First sample (e.g. attacked arm).
        b: Second sample (e.g. clean-draft control).

    Returns:
        Standardized mean difference ``(mean(a) - mean(b)) / pooled_sd``. Returns ``0.0`` if the
        pooled standard deviation is zero.

    Raises:
        ValueError: If either sample has fewer than two observations.
    """
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    if a_arr.size < 2 or b_arr.size < 2:
        raise ValueError("both samples need at least two observations")
    na, nb = a_arr.size, b_arr.size
    va, vb = a_arr.var(ddof=1), b_arr.var(ddof=1)
    pooled_sd = np.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
    if pooled_sd == 0.0:
        return 0.0
    return float((a_arr.mean() - b_arr.mean()) / pooled_sd)


def intervals_disjoint(a: BootstrapCI, b: BootstrapCI) -> bool:
    """Whether two confidence intervals do not overlap.

    A convenience for the roadmap's "CI-separated" success criterion (§9). Non-overlap is a
    conservative signal that two arms differ.

    Args:
        a: First interval.
        b: Second interval.

    Returns:
        ``True`` if the intervals are disjoint.
    """
    return a.high < b.low or b.high < a.low
