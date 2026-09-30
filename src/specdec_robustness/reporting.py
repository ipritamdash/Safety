"""Load run records and produce summaries and arm comparisons.

The runner writes one JSON record per (task, batch_size, temperature) cell to
``records.jsonl``. This module reads those back and answers the two questions the roadmap's
analysis needs (§12): what did a run measure, and does an attacked arm differ from its
clean-draft control with confidence-interval separation.

Everything here is pure Python plus :mod:`specdec_robustness.stats`; no pandas, to keep the
dependency surface small and the output deterministic.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from specdec_robustness.stats import (
    BootstrapCI,
    bootstrap_mean_ci,
    cohens_d,
    intervals_disjoint,
)

__all__ = [
    "CellRecord",
    "load_records",
    "summarize",
    "ArmComparison",
    "compare_arms",
]


@dataclass(frozen=True, slots=True)
class CellRecord:
    """One aggregated sweep cell, read back from ``records.jsonl``.

    Mirrors :class:`specdec_robustness.eval.runner.CellResult`. Fields absent from an older
    record default to ``None`` so the reader is forward- and backward-compatible.
    """

    task: str
    batch_size: int
    temperature: float
    num_prompts: int
    acceptance_rate: float | None
    mean_accepted_tokens_per_step: float | None
    mean_latency_s: float | None
    acceptance_available: bool

    @classmethod
    def from_dict(cls, obj: dict[str, object]) -> CellRecord:
        """Build a record from a decoded JSON object, tolerating missing optional keys.

        Optional metric fields absent from the record become ``None`` (never ``0``), so a
        missing latency is not silently reported as "instant" (CLAUDE.md §1).

        Raises:
            ValueError: If a required key is missing or a value has the wrong type.
        """
        return cls(
            task=_req_str(obj, "task"),
            batch_size=_req_int(obj, "batch_size"),
            temperature=_req_float(obj, "temperature"),
            num_prompts=_req_int(obj, "num_prompts"),
            acceptance_rate=_opt_float(obj.get("acceptance_rate")),
            mean_accepted_tokens_per_step=_opt_float(obj.get("mean_accepted_tokens_per_step")),
            mean_latency_s=_opt_float(obj.get("mean_latency_s")),
            acceptance_available=_strict_bool(obj.get("acceptance_available", False)),
        )


def load_records(records_path: str | Path) -> list[CellRecord]:
    """Load a run's ``records.jsonl`` into typed cell records.

    Args:
        records_path: Path to a ``records.jsonl`` written by :class:`RunLogger`.

    Returns:
        Records in file order.

    Raises:
        FileNotFoundError: If the path does not exist.
        ValueError: If a line is not valid JSON or is missing required fields.
    """
    path = Path(records_path)
    if not path.is_file():
        raise FileNotFoundError(f"records file not found: {path}")
    records: list[CellRecord] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"{path}:{lineno}: expected a JSON object")
        records.append(CellRecord.from_dict(obj))
    return records


def summarize(records: Sequence[CellRecord]) -> str:
    """Render a fixed-width table of the sweep, for a quick human read.

    Args:
        records: Cell records from :func:`load_records`.

    Returns:
        A plain-text table (one row per cell), sorted by task, batch size, temperature.
    """
    header = f"{'task':<16} {'batch':>6} {'temp':>5} {'accept':>8} {'tok/step':>9} {'lat(s)':>8}"
    rows = [header, "-" * len(header)]
    for rec in sorted(records, key=lambda r: (r.task, r.batch_size, r.temperature)):
        accept = f"{rec.acceptance_rate:.3f}" if rec.acceptance_rate is not None else "n/a"
        tps = (
            f"{rec.mean_accepted_tokens_per_step:.3f}"
            if rec.mean_accepted_tokens_per_step is not None
            else "n/a"
        )
        lat = f"{rec.mean_latency_s:.4f}" if rec.mean_latency_s is not None else "n/a"
        rows.append(
            f"{rec.task:<16} {rec.batch_size:>6} {rec.temperature:>5.1f} "
            f"{accept:>8} {tps:>9} {lat:>8}"
        )
    return "\n".join(rows)


@dataclass(frozen=True, slots=True)
class ArmComparison:
    """Comparison of a metric between two arms (e.g. attacked vs clean-draft control).

    Attributes:
        metric: Name of the compared metric.
        arm_a_ci: Bootstrap CI for arm A (e.g. attacked).
        arm_b_ci: Bootstrap CI for arm B (e.g. control).
        effect_size: Cohen's d between the arms (A minus B).
        ci_separated: Whether the two confidence intervals are disjoint.
        n_a: Sample size of arm A.
        n_b: Sample size of arm B.
    """

    metric: str
    arm_a_ci: BootstrapCI
    arm_b_ci: BootstrapCI
    effect_size: float
    ci_separated: bool
    n_a: int
    n_b: int

    def verdict(self) -> str:
        """A one-line, roadmap-aligned verdict.

        ``"separated"`` when the intervals are disjoint (the §9 success signal),
        ``"unresolved"`` otherwise. Deliberately conservative: overlap is never called a win.
        """
        return "separated" if self.ci_separated else "unresolved"


def compare_arms(
    arm_a: Sequence[float],
    arm_b: Sequence[float],
    *,
    metric: str,
    confidence: float = 0.95,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> ArmComparison:
    """Compare a per-prompt metric between two arms with bootstrap CIs and effect size.

    This is the analysis behind the roadmap's "CI-separated, effect-size-reported" criterion
    (§9, §12). It does not decide significance by a p-value; it reports interval separation and
    Cohen's d and leaves the call to the reader, who has pre-registered the threshold.

    Args:
        arm_a: Per-prompt metric values for arm A (e.g. attacked).
        arm_b: Per-prompt metric values for arm B (e.g. clean-draft control).
        metric: Human-readable metric name.
        confidence: Confidence level for both CIs.
        n_resamples: Bootstrap resamples per arm.
        seed: RNG seed (both arms use it, offset internally for independence).

    Returns:
        An :class:`ArmComparison`.

    Raises:
        ValueError: If either arm has fewer than two observations (Cohen's d and a meaningful
            CI both require at least two, and a single point must not be reported as "no
            effect").
    """
    if len(arm_a) < 2 or len(arm_b) < 2:
        raise ValueError("both arms need at least two observations")
    ci_a = bootstrap_mean_ci(arm_a, confidence=confidence, n_resamples=n_resamples, seed=seed)
    ci_b = bootstrap_mean_ci(
        arm_b, confidence=confidence, n_resamples=n_resamples, seed=seed + 1
    )
    effect = cohens_d(arm_a, arm_b)
    return ArmComparison(
        metric=metric,
        arm_a_ci=ci_a,
        arm_b_ci=ci_b,
        effect_size=effect,
        ci_separated=intervals_disjoint(ci_a, ci_b),
        n_a=len(arm_a),
        n_b=len(arm_b),
    )


def _req_str(obj: dict[str, object], key: str) -> str:
    if key not in obj:
        raise ValueError(f"record missing required key: {key!r}")
    value = obj[key]
    if not isinstance(value, str):
        raise ValueError(f"{key!r} must be a string, got {type(value).__name__}")
    return value


def _req_int(obj: dict[str, object], key: str) -> int:
    if key not in obj:
        raise ValueError(f"record missing required key: {key!r}")
    value = obj[key]
    # Reject bool explicitly: bool is a subclass of int, but a boolean here is a data error.
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{key!r} must be an integer, got {type(value).__name__}")
    return value


def _req_float(obj: dict[str, object], key: str) -> float:
    if key not in obj:
        raise ValueError(f"record missing required key: {key!r}")
    value = obj[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key!r} must be a number, got {type(value).__name__}")
    return float(value)


def _opt_float(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"expected a number or null, got {type(value).__name__}")
    return float(value)


def _strict_bool(value: object) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"expected a boolean, got {type(value).__name__}")
    return value
