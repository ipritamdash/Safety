"""Outcome-specific uncertainty helpers, with explicit sampling assumptions.

Bootstrap intervals are diagnostics for the specified sampling units, not certificates of
sampler correctness. Sparse Bernoulli outcomes require a rate interval, not an all-zero
percentile bootstrap. No function treats failure to detect a difference as equivalence.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from statistics import NormalDist

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "BootstrapCI",
    "bootstrap_mean_ci",
    "paired_difference_ci",
    "equivalence_verdict",
    "RateInterval",
    "binomial_interval",
    "LabelBounds",
    "missing_label_bounds",
    "cohens_d",
    "intervals_disjoint",
]


@dataclass(frozen=True, slots=True)
class BootstrapCI:
    """Percentile interval for a mean/contrast; n counts paired units, not tokens."""

    mean: float
    low: float
    high: float
    confidence: float
    n: int
    n_clusters: int | None = None
    assumptions: str = "Independent, identically distributed observations."

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _samples(samples: Sequence[float]) -> NDArray[np.float64]:
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("samples must be a non-empty, finite 1-D sequence")
    return arr


def _confidence(confidence: float) -> None:
    if isinstance(confidence, bool) or not math.isfinite(confidence) or not 0 < confidence < 1:
        raise ValueError("confidence must be finite and in (0, 1)")


def _bootstrap_options(confidence: float, n_resamples: int) -> None:
    _confidence(confidence)
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, int) or n_resamples <= 0:
        raise ValueError("n_resamples must be a positive integer")


def bootstrap_mean_ci(
    samples: Sequence[float],
    *,
    confidence: float = 0.95,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> BootstrapCI:
    """Legacy iid percentile bootstrap. Inappropriate for sparse event-rate claims."""
    arr = _samples(samples)
    _bootstrap_options(confidence, n_resamples)
    rng = np.random.default_rng(seed)
    means = np.empty(n_resamples)
    # Bound peak allocation for large request logs.
    for start in range(0, n_resamples, 256):
        stop = min(start + 256, n_resamples)
        idx = rng.integers(0, arr.size, size=(stop - start, arr.size))
        means[start:stop] = arr[idx].mean(axis=1)
    if not np.all(np.isfinite(means)) or not math.isfinite(float(arr.mean())):
        raise ValueError("bootstrap calculation overflowed")
    alpha = 1.0 - confidence
    low, high = np.quantile(means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return BootstrapCI(float(arr.mean()), float(low), float(high), confidence, int(arr.size))


def paired_difference_ci(
    a: Sequence[float],
    b: Sequence[float],
    *,
    clusters: Sequence[str] | None = None,
    confidence: float = 0.95,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> BootstrapCI:
    """Mean of a-b, retaining pairs and resampling entire independent clusters.

    The estimand weights each paired unit equally. Unequal-sized clusters retain all their
    members when sampled, with a fresh denominator for each bootstrap draw. Without cluster
    IDs, each pair is assumed independent. At least two independent units are required;
    few clusters can still give unstable uncertainty estimates. A constant observed contrast
    can give a degenerate bootstrap interval and does not establish population equality.
    """
    left, right = _samples(a), _samples(b)
    if left.shape != right.shape:
        raise ValueError("paired arms must have the same length")
    _bootstrap_options(confidence, n_resamples)
    delta = left - right
    if not np.all(np.isfinite(delta)):
        raise ValueError("paired differences must be finite")
    if clusters is None:
        if delta.size < 2:
            raise ValueError("at least two independent pairs are required")
        ci = bootstrap_mean_ci(
            delta.tolist(), confidence=confidence, n_resamples=n_resamples, seed=seed
        )
        return BootstrapCI(
            ci.mean,
            ci.low,
            ci.high,
            confidence,
            ci.n,
            ci.n,
            "Independent pairs; iid percentile bootstrap of within-pair differences.",
        )
    if len(clusters) != len(delta):
        raise ValueError("clusters must align with pairs")
    groups: dict[str, list[float]] = {}
    for cluster, value in zip(clusters, delta, strict=True):
        if not isinstance(cluster, str) or not cluster:
            raise ValueError("cluster IDs must be non-empty strings")
        groups.setdefault(cluster, []).append(float(value))
    if len(groups) < 2:
        raise ValueError("at least two independent clusters are required")
    sums = np.asarray([sum(values) for values in groups.values()])
    sizes = np.asarray([len(values) for values in groups.values()])
    rng = np.random.default_rng(seed)
    means = np.empty(n_resamples)
    for start in range(0, n_resamples, 256):
        stop = min(start + 256, n_resamples)
        idx = rng.integers(0, len(groups), size=(stop - start, len(groups)))
        means[start:stop] = sums[idx].sum(axis=1) / sizes[idx].sum(axis=1)
    if not np.all(np.isfinite(means)) or not math.isfinite(float(delta.mean())):
        raise ValueError("cluster bootstrap calculation overflowed")
    alpha = 1.0 - confidence
    low, high = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return BootstrapCI(
        float(delta.mean()),
        float(low),
        float(high),
        confidence,
        int(delta.size),
        len(groups),
        "Independent sampled clusters; complete pairs retained; unit-weighted mean.",
    )


def equivalence_verdict(ci: BootstrapCI, margin: float) -> str:
    """Interval containment in a prespecified symmetric practical margin.

    This is an outcome-specific interval decision, not proof of equal output distributions.
    The caller chooses the confidence level and analysis before evaluation (e.g. a 90% interval
    for a conventional two one-sided 5% equivalence test when its interval method is valid).
    """
    if isinstance(margin, bool) or not math.isfinite(margin) or margin <= 0:
        raise ValueError("margin must be finite and positive")
    if not all(math.isfinite(x) for x in (ci.low, ci.high, ci.mean)) or ci.low > ci.high:
        raise ValueError("interval endpoints must be finite and ordered")
    if ci.low == ci.high:
        return "inconclusive"  # Empirical bootstrap degeneracy is not population certainty.
    if -margin < ci.low and ci.high < margin:
        return "equivalent"
    if ci.low > margin or ci.high < -margin:
        return "outside_margin"
    return "inconclusive"


@dataclass(frozen=True, slots=True)
class RateInterval:
    rate: float
    low: float
    high: float
    confidence: float
    events: int
    total: int
    method: str = "Wilson score"
    assumptions: str = "Independent Bernoulli trials with a common event probability; fixed sample."

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _count(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def binomial_interval(events: int, total: int, *, confidence: float = 0.95) -> RateInterval:
    """Wilson score interval, including nonzero uncertainty at zero/all observed events.

    Not an exact coverage guarantee or a correction for clustered prompts, adaptive campaigns,
    repeated interim looks, label errors or censoring. Use only when its assumptions apply.
    """
    _count(events, "events")
    _count(total, "total")
    _confidence(confidence)
    if total == 0 or events > total:
        raise ValueError("require 0 <= events <= total and total > 0")
    # Use the lower tail: (1 + confidence) / 2 can round to one for
    # a valid representable confidence immediately below one.
    z = -NormalDist().inv_cdf((1 - confidence) / 2)
    rate = events / total
    denominator = 1 + z * z / total
    center = (rate + z * z / (2 * total)) / denominator
    half = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total)) / denominator
    return RateInterval(
        rate, max(0.0, center - half), min(1.0, center + half), confidence, events, total
    )


@dataclass(frozen=True, slots=True)
class LabelBounds:
    low: float
    high: float
    total: int
    known_positive: int
    unknown: int
    interpretation: str = "Sample label-uncertainty bounds, not a confidence interval."

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def missing_label_bounds(total: int, known_positive: int, unknown: int) -> LabelBounds:
    """Worst/best label assignments on the observed sample; sampling error is additional."""
    for value, name in ((total, "total"), (known_positive, "known_positive"), (unknown, "unknown")):
        _count(value, name)
    if total == 0 or known_positive + unknown > total:
        raise ValueError("require total > 0 and known_positive + unknown <= total")
    return LabelBounds(
        known_positive / total, (known_positive + unknown) / total, total, known_positive, unknown
    )


def cohens_d(a: Sequence[float], b: Sequence[float]) -> float:
    """Legacy pooled standardized difference; use raw paired contrasts for the study.

    Distinct constant arms have undefined standardized effect and raise instead of reporting
    zero. Identical constant arms return zero by convention.
    """
    left, right = _samples(a), _samples(b)
    if min(left.size, right.size) < 2:
        raise ValueError("both arms need at least two observations")
    variance = (left.size - 1) * left.var(ddof=1) + (right.size - 1) * right.var(ddof=1)
    sd = float(np.sqrt(variance / (left.size + right.size - 2)))
    difference = float(left.mean() - right.mean())
    if not math.isfinite(sd) or not math.isfinite(difference):
        raise ValueError("standardized effect calculation overflowed")
    if sd == 0:
        if difference == 0:
            return 0.0
        raise ValueError("standardized effect is undefined for distinct constant arms")
    result = difference / sd
    if not math.isfinite(result):
        raise ValueError("standardized effect must be finite")
    return result


def intervals_disjoint(a: BootstrapCI, b: BootstrapCI) -> bool:
    """Legacy descriptive interval overlap only; never a paired/equivalence test."""
    if not all(math.isfinite(x) for x in (a.low, a.high, b.low, b.high)):
        raise ValueError("interval endpoints must be finite")
    if a.low > a.high or b.low > b.high:
        raise ValueError("interval endpoints must be ordered")
    return a.high < b.low or b.high < a.low
