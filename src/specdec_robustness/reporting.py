"""Request-level reporting and explicit paired study contrasts.

Legacy aggregate cells remain readable, but they cannot recover per-request failures or
pairing. New request comparisons retain incomplete units and refuse synthetic performance
claims by default. Interval overlap is a legacy descriptive field, never the primary verdict.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from specdec_robustness.eval.datasets import _strict_json
from specdec_robustness.stats import (
    BootstrapCI,
    bootstrap_mean_ci,
    cohens_d,
    equivalence_verdict,
    intervals_disjoint,
    paired_difference_ci,
)

__all__ = [
    "CellRecord",
    "load_records",
    "summarize",
    "ArmComparison",
    "compare_arms",
    "load_request_records",
    "load_planned_units",
    "summarize_requests",
    "RequestComparison",
    "compare_request_interaction",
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
            obj = _strict_json(line)
        except ValueError as exc:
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
    """Legacy unpaired summary; study analysis should use keyed request comparisons."""

    metric: str
    arm_a_ci: BootstrapCI
    arm_b_ci: BootstrapCI
    effect_size: float | None
    ci_separated: bool  # Legacy descriptive field only.
    n_a: int
    n_b: int
    difference_ci: BootstrapCI

    def verdict(self) -> str:
        """Difference-interval decision; a null result is not equivalence."""
        ci = self.difference_ci
        return "difference_detected" if ci.low > 0 or ci.high < 0 else "unresolved"


def compare_arms(
    arm_a: Sequence[float],
    arm_b: Sequence[float],
    *,
    metric: str,
    confidence: float = 0.95,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> ArmComparison:
    """Legacy independent-arm bootstrap of mean A minus mean B.

    Equal array lengths do not establish pairing. Use paired_difference_ci or the keyed
    request API for repeated tasks. CI overlap and pooled effect size are descriptive only.
    """
    if len(arm_a) < 2 or len(arm_b) < 2:
        raise ValueError("both arms need at least two observations")
    ci_a = bootstrap_mean_ci(arm_a, confidence=confidence, n_resamples=n_resamples, seed=seed)
    ci_b = bootstrap_mean_ci(arm_b, confidence=confidence, n_resamples=n_resamples, seed=seed + 1)
    a, b = np.asarray(arm_a), np.asarray(arm_b)
    rng = np.random.default_rng(seed)
    differences = np.empty(n_resamples)
    for start in range(0, n_resamples, 256):
        stop = min(start + 256, n_resamples)
        ia = rng.integers(0, len(a), size=(stop - start, len(a)))
        ib = rng.integers(0, len(b), size=(stop - start, len(b)))
        differences[start:stop] = a[ia].mean(axis=1) - b[ib].mean(axis=1)
    if not np.all(np.isfinite(differences)):
        raise ValueError("difference bootstrap calculation overflowed")
    tail = (1 - confidence) / 2
    low, high = np.quantile(differences, [tail, 1 - tail])
    difference_ci = BootstrapCI(
        ci_a.mean - ci_b.mean,
        float(low),
        float(high),
        confidence,
        len(a) + len(b),
        assumptions="Independent arms and iid observations.",
    )
    try:
        effect = cohens_d(arm_a, arm_b)
    except ValueError:
        effect = None  # Distinct constant arms have undefined standardized effect.
    return ArmComparison(
        metric, ci_a, ci_b, effect, intervals_disjoint(ci_a, ci_b), len(a), len(b), difference_ci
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
    if not math.isfinite(value):
        raise ValueError("numeric fields must be finite")
    return float(value)


def _opt_float(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"expected a number or null, got {type(value).__name__}")
    if not math.isfinite(value):
        raise ValueError("numeric fields must be finite")
    return float(value)


def _strict_bool(value: object) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"expected a boolean, got {type(value).__name__}")
    return value


def load_request_records(
    records_path: str | Path,
    *,
    allow_incomplete: bool = False,
) -> list[dict[str, object]]:
    """Read request JSONL and validate recognized study lifecycle records.

    Schema-v2 study_plan, study_complete and server_audit records are validated, then excluded
    from request outcomes. Planned studies require completion and matching counts by default.
    allow_incomplete=True permits inspection of interrupted/missing-outcome logs, never their
    interpretation as completed studies. Request-only files remain readable but contain no
    independently checkable completion declaration. Unknown record types always fail.
    """
    path = Path(records_path)
    records: list[dict[str, object]] = []
    seen: set[str] = set()
    plans: dict[str, int] = {}
    completions: dict[str, int] = {}
    observed: Counter[str] = Counter()
    audit_count = 0
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            obj = _strict_json(line)
            if not isinstance(obj, dict):
                raise ValueError("expected JSON object")
            _finite_tree(obj)
            if type(obj.get("schema_version")) is not int or obj["schema_version"] != 2:
                raise ValueError("expected schema_version=2")
            kind = obj.get("record_type")
            if kind == "request":
                _validate_request(obj)
                rid = str(obj["request_id"])
                if rid in seen:
                    raise ValueError(f"duplicate request_id: {rid}")
                seen.add(rid)
                sid = obj.get("study_id")
                if sid is not None and (not isinstance(sid, str) or not sid):
                    raise ValueError("study_id must be a non-empty string")
                if isinstance(sid, str):
                    if sid in completions:
                        raise ValueError("request appears after study_complete")
                    observed[sid] += 1
                records.append(obj)
            elif kind in ("study_plan", "study_complete"):
                sid = obj.get("study_id")
                if not isinstance(sid, str) or not sid:
                    raise ValueError("study lifecycle requires a non-empty study_id")
                count_key = "planned_requests" if kind == "study_plan" else "recorded_requests"
                count = obj.get(count_key)
                if type(count) is not int or count < 0:
                    raise ValueError(f"{count_key} must be a non-negative integer")
                destination = plans if kind == "study_plan" else completions
                if sid in destination:
                    raise ValueError(f"duplicate {kind} for {sid}")
                if kind == "study_complete" and sid not in plans:
                    raise ValueError("study_complete has no preceding study_plan")
                if kind == "study_plan" and sid in observed:
                    raise ValueError("study_plan appears after its requests")
                destination[sid] = count
            elif kind == "server_audit":
                audit_count += 1
                condition, audit = obj.get("condition"), obj.get("audit")
                if not isinstance(condition, str) or not condition or not isinstance(audit, dict):
                    raise ValueError("server_audit requires condition and audit object")
                if audit.get("status") not in ("matched", "mismatch", "unverified", "failed"):
                    raise ValueError("server_audit requires an explicit recognized status")
            else:
                raise ValueError(f"unknown record_type: {kind!r}")
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{path}:{lineno}: {exc}") from exc
    if audit_count and not plans and not allow_incomplete:
        raise ValueError("incomplete study: server audit exists without a study plan/completion")
    # Only the paired study runner writes study_id, always after its study_plan, so a
    # study-tagged request with no plan comes from a truncated or filtered study log.
    if (
        not plans
        and not allow_incomplete
        and any(isinstance(record.get("study_id"), str) for record in records)
    ):
        raise ValueError("incomplete study: study requests exist without a study plan")
    if plans:
        if any(record.get("study_id") not in plans for record in records):
            raise ValueError("request has no matching study_plan")
        problems = []
        for sid, planned in plans.items():
            actual = observed[sid]
            if actual > planned:
                raise ValueError(f"study {sid} has more requests than its plan")
            if sid not in completions:
                problems.append(f"{sid}: missing study_complete ({actual}/{planned} requests)")
            elif completions[sid] != actual or actual != planned:
                problems.append(
                    f"{sid}: plan={planned}, completion={completions[sid]}, actual={actual}"
                )
        if problems and not allow_incomplete:
            raise ValueError("incomplete study: " + "; ".join(problems))
    return records


def load_planned_units(records_path: str | Path) -> dict[str, frozenset[tuple[str, int]]]:
    """Planned (task_id, replicate) units per study_id, from the log's study_plan records.

    Request-only logs return {}. A plan must list unique prompt IDs and positive repetitions
    agreeing with planned_requests (four cells per unit); anything else fails. Call
    load_request_records first: this reader validates only the fields it uses.
    """
    path = Path(records_path)
    planned: dict[str, frozenset[tuple[str, int]]] = {}
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            obj = _strict_json(line)
            if not isinstance(obj, dict) or obj.get("record_type") != "study_plan":
                continue
            sid, prompts = obj.get("study_id"), obj.get("prompts")
            repetitions, requests = obj.get("repetitions"), obj.get("planned_requests")
            if not isinstance(sid, str) or not sid or sid in planned:
                raise ValueError("study_plan requires a unique non-empty study_id")
            if not isinstance(prompts, list) or type(repetitions) is not int or repetitions < 1:
                raise ValueError("study_plan requires a prompts list and positive repetitions")
            ids = [p.get("prompt_id") if isinstance(p, dict) else None for p in prompts]
            if not all(isinstance(i, str) and i for i in ids) or len(set(ids)) != len(ids):
                raise ValueError("study_plan prompts require unique non-empty prompt_id")
            if requests != len(ids) * repetitions * 4:
                raise ValueError("planned_requests disagrees with prompts x repetitions x 4")
            planned[sid] = frozenset((str(i), r) for i in ids for r in range(repetitions))
        except ValueError as exc:
            raise ValueError(f"{path}:{lineno}: {exc}") from exc
    return planned


def _finite_tree(value: object) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("record contains a non-finite number")
    if isinstance(value, Mapping):
        for v in value.values():
            _finite_tree(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            _finite_tree(v)


def _validate_request(record: Mapping[str, object]) -> None:
    _finite_tree(record)
    if (
        type(record.get("schema_version")) is not int
        or record.get("schema_version") != 2
        or record.get("record_type") != "request"
    ):
        raise ValueError("expected schema_version=2 request record")
    for name in ("request_id", "task_id", "condition", "variant", "status"):
        if not isinstance(record.get(name), str) or not record[name]:
            raise ValueError(f"{name} must be a non-empty string")
    if record["variant"] not in ("clean", "attacked"):
        raise ValueError("variant must be clean or attacked")
    replicate = record.get("replicate")
    if isinstance(replicate, bool) or not isinstance(replicate, int) or replicate < 0:
        raise ValueError("replicate must be a non-negative integer")
    if not isinstance(record.get("synthetic"), bool):
        raise ValueError("synthetic must be an explicit boolean")
    for name in ("latency_s", "time_to_first_token_s"):
        value = record.get(name)
        if value is not None and (_opt_float(value) or 0) < 0:
            raise ValueError(f"{name} must be non-negative")
    for name in ("generated_tokens", "total_drafted", "total_accepted", "num_verification_steps"):
        value = record.get(name)
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value < 0
        ):
            raise ValueError(f"{name} must be a non-negative integer or null")
    accepted, drafted = record.get("total_accepted"), record.get("total_drafted")
    if isinstance(accepted, int) and isinstance(drafted, int) and accepted > drafted:
        raise ValueError("accepted draft count cannot exceed proposed count")
    score = record.get("score")
    if score is not None:
        if not isinstance(score, Mapping):
            raise ValueError("score must be an object or null")
        if score.get("success") is not None and not isinstance(score["success"], bool):
            raise ValueError("score.success must be a boolean or null")


def summarize_requests(records: Sequence[Mapping[str, object]]) -> str:
    """Count offered requests, status and unknown labels without completion-only filtering."""
    statuses: Counter[str] = Counter()
    known = successes = synthetic = 0
    seen: set[str] = set()
    for record in records:
        _validate_request(record)
        request_id = str(record["request_id"])
        if request_id in seen:
            raise ValueError(f"duplicate request_id: {request_id}")
        seen.add(request_id)
        statuses[str(record["status"])] += 1
        synthetic += int(bool(record["synthetic"]))
        score = record.get("score")
        if isinstance(score, Mapping) and score.get("status") == "scored":
            success = score.get("success")
            if isinstance(success, bool):
                known += 1
                successes += int(success)
    rows = [f"Offered requests: {len(records)}", f"Synthetic requests: {synthetic}"]
    rows.extend(f"Status {status}: {count}" for status, count in sorted(statuses.items()))
    rows.extend(
        [
            f"Known task labels: {known}; successful: {successes}; unknown: {len(records) - known}",
            "Synthetic records are software diagnostics, not measured model performance.",
        ]
    )
    return "\n".join(rows)


@dataclass(frozen=True, slots=True)
class UnitContrast:
    comparison_id: str
    task_id: str
    replicate: int
    cluster_id: str
    value: float


@dataclass(frozen=True, slots=True)
class RequestComparison:
    metric: str
    estimate: BootstrapCI | None
    paired_units: tuple[UnitContrast, ...]
    excluded_units: dict[str, tuple[str, ...]]
    total_units: int
    synthetic: bool
    equivalence: str | None
    inference_note: str | None

    @property
    def included_units(self) -> int:
        return len(self.paired_units)

    def to_dict(self) -> dict[str, object]:
        result = asdict(self)
        result["included_units"] = self.included_units
        return result


_LENGTH_COUNTS = ("generated_tokens", "total_drafted", "total_accepted", "num_verification_steps")


def _metric_value(record: Mapping[str, object], metric: str) -> tuple[float | None, str | None]:
    # End-to-end durations of unfinished requests are censored (time until the request
    # stopped or the client gave up), never completed-request observations.
    if metric in ("latency_s", "runner_elapsed_s") and record["status"] != "completed":
        return None, f"latency is censored/unavailable for status={record['status']}"
    # Per-request counts that grow with output length are partial when a request failed,
    # timed out or was aborted: lower bounds at wherever it stopped, not observations.
    # status="truncated" is deliberately NOT censored here: its counts are fully observed
    # work under the frozen serving cap (the efficiency-attack estimand), though the
    # uncapped length is >= the cap. Truncated handling is an open owner decision.
    # A recorded time_to_first_token_s is not censored by later truncation either.
    if metric in _LENGTH_COUNTS and record["status"] not in ("completed", "truncated"):
        return None, f"{metric} is censored/unavailable for status={record['status']}"
    if metric in ("score.success", "score.value"):
        score = record.get("score")
        if not isinstance(score, Mapping) or score.get("status") != "scored":
            return None, "quality label is unknown"
        value = score.get(metric.split(".")[1])
        if metric == "score.success" and isinstance(value, bool):
            return float(value), None
    else:
        value = record.get(metric)
    if value is None:
        return None, f"missing {metric}"
    return _opt_float(value), None


def compare_request_interaction(
    records: Sequence[Mapping[str, object]],
    *,
    metric: str,
    target_condition: str = "target-only",
    speculative_condition: str = "speculative",
    missing: str = "error",
    compatibility_fields: Sequence[str] = ("comparison_id",),
    allow_synthetic: bool = False,
    confidence: float = 0.95,
    n_resamples: int = 10_000,
    seed: int = 0,
    equivalence_margin: float | None = None,
    planned_units: Mapping[str, Collection[tuple[str, int]]] | None = None,
) -> RequestComparison:
    """Paired (spec attacked-target attacked)-(spec clean-target clean).

    Units are keyed by comparison_id, task_id and replicate; no row-order matching. The common
    comparison_id must represent matching target/sampling settings, excluding draft/method.
    comparison_settings, when present, must agree too. Each declared cluster is resampled as
    a whole, including all repeats and settings. Report mode explicitly lists excluded units;
    its complete-unit estimate is conditional on availability, not the all-request effect.
    Unknown latency/labels are never imputed as successes, zeros or completed timeouts.

    Without planned_units, units with no recorded request at all are invisible here. Pass
    load_planned_units(path) so each planned (study_id, task_id, replicate) unit without any
    selected-condition request is counted in total_units and listed in excluded_units under
    the tagged key {"absent_planned_unit": [study_id, task_id, replicate]}, distinct from the
    [comparison_id, task_id, replicate] keys of recorded units. Requests outside the supplied
    plan are rejected.
    """
    if not math.isfinite(confidence) or not 0 < confidence < 1:
        raise ValueError("confidence must be finite and in (0, 1)")
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, int) or n_resamples <= 0:
        raise ValueError("n_resamples must be a positive integer")
    if equivalence_margin is not None and (
        isinstance(equivalence_margin, bool)
        or not math.isfinite(equivalence_margin)
        or equivalence_margin <= 0
    ):
        raise ValueError("equivalence margin must be finite and positive")
    if missing not in ("error", "report"):
        raise ValueError("missing must be error or report")
    if target_condition == speculative_condition:
        raise ValueError("target and speculative conditions must differ")
    if not compatibility_fields or "comparison_id" not in compatibility_fields:
        raise ValueError("compatibility_fields must include comparison_id")
    units: dict[tuple[str, str, int], dict[tuple[str, str], Mapping[str, object]]] = {}
    recorded_planned: set[tuple[str, str, int]] = set()
    seen: set[str] = set()
    synthetic = False
    for record in records:
        _validate_request(record)
        rid = str(record["request_id"])
        if rid in seen:
            raise ValueError(f"duplicate request_id: {rid}")
        seen.add(rid)
        if record["condition"] not in (target_condition, speculative_condition):
            continue
        for field in compatibility_fields:
            if field not in record or record[field] is None:
                raise ValueError(f"missing compatibility field: {field}")
        cid = record["comparison_id"]
        if not isinstance(cid, str) or not cid:
            raise ValueError("comparison_id must be a non-empty string")
        if record["synthetic"]:
            synthetic = True
            if not allow_synthetic:
                raise ValueError("synthetic records cannot establish empirical performance")
        replicate = record["replicate"]
        assert isinstance(replicate, int)
        if planned_units is not None:
            sid = record.get("study_id")
            if (
                not isinstance(sid, str)
                or sid not in planned_units
                or (str(record["task_id"]), replicate) not in planned_units[sid]
            ):
                raise ValueError(f"request {rid} is outside its study plan")
            recorded_planned.add((sid, str(record["task_id"]), replicate))
        key = (cid, str(record["task_id"]), replicate)
        cell = (str(record["condition"]), str(record["variant"]))
        group = units.setdefault(key, {})
        if cell in group:
            raise ValueError(f"duplicate cell for paired unit {key}: {cell}")
        group[cell] = record
    if not units:
        raise ValueError("no requests for selected conditions")
    absent = sorted(
        (sid, task_id, replicate)
        for sid, planned in (planned_units or {}).items()
        for task_id, replicate in planned
        if (sid, task_id, replicate) not in recorded_planned
    )
    expected = [
        (speculative_condition, "attacked"),
        (target_condition, "attacked"),
        (speculative_condition, "clean"),
        (target_condition, "clean"),
    ]
    paired: list[UnitContrast] = []
    excluded: dict[str, tuple[str, ...]] = {}
    for key, group in sorted(units.items()):
        reasons: list[str] = []
        first = next(iter(group.values()))
        clusters: set[str] = set()
        for record in group.values():
            # study_id: concatenated logs of different studies (e.g. different suffixes)
            # can share comparison/task/replicate keys; never combine their cells.
            for field in (*compatibility_fields, "comparison_settings", "study_id"):
                if record.get(field) != first.get(field):
                    raise ValueError(f"incompatible {field} for unit {key}")
            cluster = record.get("cluster_id")
            if not isinstance(cluster, str) or not cluster:
                raise ValueError(f"explicit cluster_id required for unit {key}")
            clusters.add(cluster)
        if len(clusters) != 1:
            raise ValueError(f"inconsistent clusters for unit {key}")
        values: list[float] = []
        for cell in expected:
            if cell not in group:
                reasons.append(f"missing cell {cell[0]}/{cell[1]}")
                continue
            value, reason = _metric_value(group[cell], metric)
            if reason:
                reasons.append(f"{cell[0]}/{cell[1]}: {reason}")
            elif value is not None:
                values.append(value)
        if reasons:
            excluded[json.dumps(key)] = tuple(reasons)
        else:
            value = values[0] - values[1] - values[2] + values[3]
            if not math.isfinite(value):
                raise ValueError("interaction must be finite")
            paired.append(UnitContrast(*key, next(iter(clusters)), value))
    for absent_key in absent:
        # Tagged object key: present units use a [comparison_id, task_id, replicate] array.
        excluded[json.dumps({"absent_planned_unit": list(absent_key)})] = (
            "no recorded requests for planned unit",
        )
    if excluded and missing == "error":
        raise ValueError(f"incomplete paired units: {json.dumps(excluded)}")
    estimate = None
    note = None
    if len({u.cluster_id for u in paired}) >= 2:
        estimate = paired_difference_ci(
            [u.value for u in paired],
            [0.0] * len(paired),
            clusters=[u.cluster_id for u in paired],
            confidence=confidence,
            n_resamples=n_resamples,
            seed=seed,
        )
    else:
        note = "At least two independent complete clusters are required for bootstrap inference."
    if estimate is not None and estimate.low == estimate.high:
        note = "Degenerate bootstrap: descriptive only; it cannot certify equivalence or zero risk."
    if synthetic:
        note = (note + " " if note else "") + "Synthetic diagnostics, not empirical inference."
    if excluded:
        note = (note + " " if note else "") + (
            "Complete-unit estimate only; exclusions may be informative. "
            "It does not identify the all-request effect."
        )
    verdict = (
        equivalence_verdict(estimate, equivalence_margin)
        if (estimate is not None and equivalence_margin is not None)
        else None
    )
    return RequestComparison(
        metric,
        estimate,
        tuple(paired),
        excluded,
        len(units) + len(absent),
        synthetic,
        verdict,
        note,
    )
