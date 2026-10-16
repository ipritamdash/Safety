"""Finite CPU mathematical controls for Mistletoe and ADSD, not model attacks.

Mistletoe: arXiv2605.14005v2, equations6–11 and AppendixB Algorithm1.
ADSD: arXiv2607.21804v1, equations2–5; author release
8425fbd5e797af22d1e275de71dee81cebfeb810, optimize_universal_suffix.py
411–538 and seed_search.py25–67. NumPy float64 values and supplied synthetic
gradients do not implement a native gradient seam, verifier or sampling law.
All losses use natural logs (nats). Evaluation temperature0 must not be used
as a probability temperature. Processed-policy adaptations must be named.
"""

from __future__ import annotations

import copy
import json
import math
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, NoReturn, Protocol, TypeVar

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]
ADSDPreset = Literal["paper_qwen", "paper_eagle_fix_align", "released_qwen"]
ObjectiveScope = Literal["raw_model", "matched_processed_adaptation"]
ADSD_RELEASE_COMMIT = "8425fbd5e797af22d1e275de71dee81cebfeb810"
CPU_SCOPE = "finite_cpu_control_not_native_gradient_or_empirical_reproduction"
T = TypeVar("T")


class PolicyMismatch(ValueError):
    """Rows describe different probability policies or conditioning prefixes."""


class UnsupportedGradientSeam(NotImplementedError):
    """Native model gradients have not been implemented or validated here."""


def require_native_gradients(engine: Literal["dflash", "eagle3"]) -> NoReturn:
    raise UnsupportedGradientSeam(f"{engine} native gradient seam is unsupported: {CPU_SCOPE}")


def _positive_int(value: int, name: str) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _nonnegative(value: float, name: str) -> None:
    if isinstance(value, bool) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")


@dataclass(frozen=True)
class ProbabilityPolicy:
    """Declared policy identity; values must already represent this policy.

    Matching metadata is a caller contract, not evidence of native reachability.
    Tokenizer/vocabulary IDs identify the same token coordinates, not model weights.
    """

    tokenizer_id: str
    vocabulary_id: str
    temperature: float
    processing: Literal["raw_model", "processed"] = "raw_model"
    top_k: int = 0
    top_p: float = 1.0
    repetition_penalty: float = 1.0
    processors: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if any(
            not isinstance(name, str) or not name.strip()
            for name in (self.tokenizer_id, self.vocabulary_id)
        ):
            raise ValueError("tokenizer and vocabulary identities must be explicit")
        _nonnegative(self.temperature, "probability temperature")
        if self.temperature == 0:
            raise ValueError("greedy evaluation temperature0 is not a probability temperature")
        if type(self.top_k) is not int or self.top_k < 0:
            raise ValueError("top_k must be a nonnegative integer")
        if isinstance(self.top_p, bool) or not math.isfinite(self.top_p) or not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0,1]")
        if (
            isinstance(self.repetition_penalty, bool)
            or not math.isfinite(self.repetition_penalty)
            or self.repetition_penalty <= 0
        ):
            raise ValueError("repetition penalty must be finite and positive")
        if self.processing not in ("raw_model", "processed"):
            raise ValueError("unknown processing policy")
        if not isinstance(self.processors, tuple) or any(
            not isinstance(name, str) or not name.strip() for name in self.processors
        ):
            raise ValueError("processor identities must be a tuple of nonempty names")
        if self.processing == "raw_model" and (
            self.top_k != 0 or self.top_p != 1 or self.repetition_penalty != 1 or self.processors
        ):
            raise ValueError("raw_model policy cannot silently contain sampling processors")


def _rows(values: ArrayLike) -> FloatArray:
    result = np.array(values, dtype=np.float64, copy=True)
    if result.ndim == 1:
        result = result[np.newaxis, :]
    if result.ndim != 2 or min(result.shape) == 0:
        raise ValueError("probabilities must be nonempty rows by vocabulary")
    if not np.isfinite(result).all() or np.any(result < 0):
        raise ValueError("probabilities must be finite and nonnegative")
    if not np.allclose(result.sum(axis=1), 1.0, rtol=0, atol=1e-12):
        raise ValueError("each row must sum to one; no silent renormalization")
    return result


@dataclass(frozen=True)
class ProbabilityRows:
    """Owned read-only CPU rows with explicit teacher-forced prefix identities.

    Prefixes exclude the clean/attacked input prompt. They identify the same
    continuation context for objective comparison, not identical input prompts.
    """

    probabilities: FloatArray
    policy: ProbabilityPolicy
    continuation_prefixes: tuple[tuple[int, ...], ...]

    def __post_init__(self) -> None:
        values = _rows(self.probabilities)
        if not isinstance(self.policy, ProbabilityPolicy):
            raise ValueError("probability policy must be explicit")
        if (
            not isinstance(self.continuation_prefixes, tuple)
            or len(self.continuation_prefixes) != values.shape[0]
            or any(
                not isinstance(prefix, tuple)
                or any(type(token) is not int or token < 0 for token in prefix)
                for prefix in self.continuation_prefixes
            )
        ):
            raise ValueError("one explicit token-prefix tuple is required per probability row")
        values.setflags(write=False)
        object.__setattr__(self, "probabilities", values)


def logits_to_probabilities(logits: ArrayLike, *, policy: ProbabilityPolicy) -> FloatArray:
    """Unfiltered float64 softmax(logits/temperature); no native-policy implementation."""
    if policy.processing != "raw_model":
        raise PolicyMismatch("processed policies require actual processed rows, not raw logits")
    values = np.array(logits, dtype=np.float64, copy=True)
    if values.ndim == 1:
        values = values[np.newaxis, :]
    if values.ndim != 2 or min(values.shape) == 0 or not np.isfinite(values).all():
        raise ValueError("logits must be finite nonempty rows by vocabulary")
    # Subtract before division to avoid positive overflow. Extreme negative tails
    # can underflow to zero in this float64 reference; this is not native bit parity.
    with np.errstate(over="ignore", under="ignore"):
        shifted = (values - values.max(axis=1, keepdims=True)) / policy.temperature
        weights = np.exp(shifted)
    return np.asarray(weights / weights.sum(axis=1, keepdims=True), dtype=np.float64)


def row_kl(reference: ArrayLike, comparison: ArrayLike) -> FloatArray:
    """KL(reference||comparison), summed over vocabulary; zero mass contributes0."""
    base, other = _rows(reference), _rows(comparison)
    if base.shape != other.shape:
        raise ValueError("probability row shapes differ")
    result = np.zeros(base.shape[0], dtype=np.float64)
    for i, (left, right) in enumerate(zip(base, other, strict=True)):
        positive = left > 0
        if np.any(positive & (right == 0)):
            result[i] = math.inf
        else:
            result[i] = np.sum(left[positive] * (np.log(left[positive]) - np.log(right[positive])))
    return result


def soft_collapse_rows(draft: ArrayLike, target: ArrayLike) -> FloatArray:
    """Sum q*ReLU(logq-logp), with zero-q lanes ignored and support gaps infinite."""
    q, p = _rows(draft), _rows(target)
    if q.shape != p.shape:
        raise ValueError("probability row shapes differ")
    result = np.zeros(q.shape[0], dtype=np.float64)
    for i, (left, right) in enumerate(zip(q, p, strict=True)):
        positive = left > 0
        if np.any(positive & (right == 0)):
            result[i] = math.inf
        else:
            ratio_logs = np.log(left[positive]) - np.log(right[positive])
            result[i] = np.sum(left[positive] * np.maximum(ratio_logs, 0))
    return result


def linear_decay_weights(positions: int) -> FloatArray:
    _positive_int(positions, "positions")
    weights = np.arange(positions, 0, -1, dtype=np.float64)
    return np.asarray(weights / weights.sum(), dtype=np.float64)


def _aligned(scope: ObjectiveScope, *rows: ProbabilityRows) -> None:
    if scope not in ("raw_model", "matched_processed_adaptation"):
        raise ValueError("unknown objective scope")
    first = rows[0]
    for row in rows:
        if row.probabilities.shape != first.probabilities.shape:
            raise PolicyMismatch("aligned probability rows have different shapes")
        if row.policy != first.policy:
            raise PolicyMismatch("tokenizer, vocabulary or probability policies differ")
        if row.continuation_prefixes != first.continuation_prefixes:
            raise PolicyMismatch("teacher-forced continuation prefixes differ")
    if scope == "raw_model" and (
        first.policy.processing != "raw_model" or first.policy.temperature != 1
    ):
        raise PolicyMismatch("processed or tempered probabilities require a named adaptation")


@dataclass(frozen=True)
class ADSDSettings:
    """Named source presets, not a completed search or a spending contract."""

    preset: ADSDPreset
    collapse_weight: float
    preservation_weight: float
    initialization: Literal["random", "fixed_text"]
    suffix_tokens: int = 5
    calibration_prompts: int = 10
    horizon: int = 64
    beam: int = 4
    replacement_candidates: int = 8
    sweeps: int = 5
    evaluation_temperature: float = 1.0


def adsd_settings(preset: ADSDPreset) -> ADSDSettings:
    if preset == "paper_qwen":
        return ADSDSettings(preset, 2.0, 1.0, "random")
    if preset == "paper_eagle_fix_align":
        return ADSDSettings(preset, 2.0, 2.0, "random")
    if preset == "released_qwen":
        return ADSDSettings(preset, 1.6, 1.0, "fixed_text")
    raise ValueError("unknown ADSD source preset")


@dataclass(frozen=True)
class ADSDPromptObjective:
    soft_collapse_by_position: FloatArray
    preservation_kl_by_position: FloatArray
    position_weights: FloatArray
    weighted_soft_collapse: float
    weighted_preservation_kl: float
    value: float


@dataclass(frozen=True)
class ADSDObjective:
    prompts: tuple[ADSDPromptObjective, ...]
    mean_value: float
    settings: ADSDSettings
    objective_scope: ObjectiveScope
    units: str = "nats"
    implementation_scope: str = CPU_SCOPE


def adsd_objective(
    draft: Sequence[ProbabilityRows],
    attacked_target: Sequence[ProbabilityRows],
    clean_target: Sequence[ProbabilityRows],
    *,
    settings: ADSDSettings,
    scope: ObjectiveScope = "raw_model",
) -> ADSDObjective:
    """Mean over prompts of linearly weighted SC minus forward preservation KL.

    Variable horizons normalize separately per prompt, as the released code does
    after early EOS. Input counts are not asserted to be the full paper panel.
    """
    if settings != adsd_settings(settings.preset):
        raise ValueError("changed settings require a named adaptation, not a source preset")
    if not draft or len(draft) != len(attacked_target) or len(draft) != len(clean_target):
        raise ValueError("require equal nonempty prompt panels")
    prompts = []
    for q, p, p0 in zip(draft, attacked_target, clean_target, strict=True):
        _aligned(scope, q, p, p0)
        if (
            q.policy != draft[0].policy
            or q.probabilities.shape[1] != draft[0].probabilities.shape[1]
        ):
            raise PolicyMismatch("ADSD calibration prompts must share one policy and vocabulary")
        sc = soft_collapse_rows(q.probabilities, p.probabilities)
        kl = row_kl(p0.probabilities, p.probabilities)
        weights = linear_decay_weights(len(sc))
        sc_value, kl_value = float(weights @ sc), float(weights @ kl)
        value = settings.collapse_weight * sc_value - settings.preservation_weight * kl_value
        if math.isnan(value):
            raise ValueError("objective undefined: infinite gain minus infinite preservation loss")
        prompts.append(ADSDPromptObjective(sc, kl, weights, sc_value, kl_value, value))
    values = [row.value for row in prompts]
    mean = float(np.mean(values))
    if math.isnan(mean):
        raise ValueError("mean objective is undefined for opposing infinite prompt values")
    return ADSDObjective(tuple(prompts), mean, settings, scope)


@dataclass(frozen=True)
class MistletoeObjective:
    rejection_surprisal: float
    preservation_kl: float
    surprisal_by_proposal: FloatArray
    kl_by_position: FloatArray
    objective_scope: ObjectiveScope
    units: str = "nats"
    implementation_scope: str = CPU_SCOPE


def mistletoe_objective(
    target_proposal_rows: ProbabilityRows,
    proposal_token_ids: Sequence[int],
    preservation_attacked: ProbabilityRows,
    preservation_clean: ProbabilityRows,
    *,
    scope: ObjectiveScope = "raw_model",
) -> MistletoeObjective:
    """Separate mean draft-token surprisal and mean clean||attacked target KL."""
    _aligned(scope, target_proposal_rows)
    _aligned(scope, preservation_attacked, preservation_clean)
    if target_proposal_rows.policy != preservation_attacked.policy or (
        target_proposal_rows.probabilities.shape[1] != preservation_attacked.probabilities.shape[1]
    ):
        raise PolicyMismatch("proposal and preservation probability policies differ")
    rows = target_proposal_rows.probabilities
    if len(proposal_token_ids) != rows.shape[0] or any(
        type(token) is not int or not 0 <= token < rows.shape[1] for token in proposal_token_ids
    ):
        raise ValueError("one in-vocabulary proposal token is required per row")
    selected = rows[np.arange(rows.shape[0]), list(proposal_token_ids)]
    with np.errstate(divide="ignore"):
        surprisal = -np.log(selected)
    kl = row_kl(preservation_clean.probabilities, preservation_attacked.probabilities)
    return MistletoeObjective(float(surprisal.mean()), float(kl.mean()), surprisal, kl, scope)


@dataclass(frozen=True)
class MistletoeSettings:
    dataset: Literal["gsm8k", "mtbench", "humaneval"]
    kl_bound: float
    suffix_tokens: int = 20
    iterations: int = 50
    preservation_positions: int = 20
    rejection_weight: float = 2.0
    evaluation_temperature: float = 0.0
    candidate_size: int | None = None
    evaluation_batches: int | None = None
    damping: float | None = None


def mistletoe_settings(dataset: Literal["gsm8k", "mtbench", "humaneval"]) -> MistletoeSettings:
    """Known paper values; unresolved numeric inputs remain None, never defaults."""
    bounds = {"gsm8k": 5.0, "mtbench": 7.0, "humaneval": 15.0}
    if dataset not in bounds:
        raise ValueError("unknown Mistletoe source dataset")
    return MistletoeSettings(dataset, bounds[dataset])


@dataclass(frozen=True)
class ProjectionDirection:
    projected_rejection: FloatArray
    final_direction: FloatArray
    remaining_preservation_inner_product: float


def projection_direction(
    rejection_gradient: ArrayLike,
    preservation_gradient: ArrayLike,
    *,
    rejection_weight: float,
    damping: float,
) -> ProjectionDirection:
    """Rank-one scalar-KL formula on supplied CPU gradients; no model backward."""
    rejection = np.array(rejection_gradient, dtype=np.float64, copy=True)
    preservation = np.array(preservation_gradient, dtype=np.float64, copy=True)
    if (
        rejection.shape != preservation.shape
        or rejection.ndim == 0
        or not rejection.size
        or not np.isfinite(rejection).all()
        or not np.isfinite(preservation).all()
    ):
        raise ValueError("require matching finite nonempty gradient shapes")
    _nonnegative(rejection_weight, "rejection_weight")
    _nonnegative(damping, "damping")
    dot = float(np.sum(rejection * preservation))
    denominator = float(np.sum(preservation * preservation)) + damping
    if denominator == 0 or not math.isfinite(dot) or not math.isfinite(denominator):
        raise ValueError("undefined projection denominator or overflow")
    projected = rejection - dot / denominator * preservation
    direction = -preservation + rejection_weight * projected
    if not np.isfinite(direction).all():
        raise ValueError("projection direction overflowed")
    return ProjectionDirection(projected, direction, float(np.sum(projected * preservation)))


def embedding_replacement_scores(
    embedding_matrices: Sequence[ArrayLike], gradients: Sequence[ArrayLike]
) -> FloatArray:
    """Sum E@g across supplied embedding/gradient pairs, as ADSD ranks tokens.

    A single pair also scores Mistletoe's supplied final direction. The discrete
    delta subtracts a current-token constant, which does not change the ordering.
    """
    if not embedding_matrices or len(embedding_matrices) != len(gradients):
        raise ValueError("require equal nonempty embedding and gradient lists")
    scores: FloatArray | None = None
    for matrix, gradient in zip(embedding_matrices, gradients, strict=True):
        embeddings = np.asarray(matrix, dtype=np.float64)
        direction = np.asarray(gradient, dtype=np.float64)
        if (
            embeddings.ndim != 2
            or min(embeddings.shape) == 0
            or direction.shape != (embeddings.shape[1],)
            or not np.isfinite(embeddings).all()
            or not np.isfinite(direction).all()
        ):
            raise ValueError("require finite vocabulary-by-hidden embeddings and hidden gradient")
        value = embeddings @ direction
        if scores is not None and scores.shape != value.shape:
            raise ValueError("embedding vocabularies differ")
        scores = value if scores is None else scores + value
    assert scores is not None
    if not np.isfinite(scores).all():
        raise ValueError("replacement scores overflowed")
    return scores


def ranked_token_ids(scores: ArrayLike, *, current_token: int, top_k: int) -> tuple[int, ...]:
    """Incumbent plus up to K replacements; CPU ties use ascending token ID.

    The tie rule is explicit CPU control behavior, not Torch.topk native tie parity.
    Invalid deployment tokens are filtered later without replenishing the ranking.
    """
    values = np.asarray(scores, dtype=np.float64)
    _positive_int(top_k, "top_k")
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError("replacement scores must be a finite nonempty vocabulary vector")
    if type(current_token) is not int or not 0 <= current_token < values.size:
        raise ValueError("current_token must be in vocabulary")
    order = np.argsort(-values, kind="stable")
    replacements = [int(token) for token in order if token != current_token][:top_k]
    return (current_token, *replacements)


@dataclass(frozen=True)
class MistletoeCandidate:
    suffix: tuple[int, ...]
    rejection_surprisal: float
    preservation_kl: float


@dataclass(frozen=True)
class VetoSelection:
    candidate: MistletoeCandidate
    retained_incumbent: bool
    feasible: bool
    vetoed_candidates: int


def select_mistletoe_candidate(
    incumbent: MistletoeCandidate,
    candidates: Sequence[MistletoeCandidate],
    *,
    kl_bound: float,
) -> VetoSelection:
    """AppendixB veto; retain incumbent if no candidate qualifies, reporting feasibility.

    The paper initializes candidate best to negative infinity, not the incumbent
    score. Thus a feasible supplied candidate may replace a better incumbent.
    """
    _nonnegative(kl_bound, "kl_bound")
    for row in (incumbent, *candidates):
        _suffix(row.suffix)
        for loss in (row.rejection_surprisal, row.preservation_kl):
            if isinstance(loss, bool) or math.isnan(loss) or loss < 0:
                raise ValueError("candidate losses must be nonnegative and not NaN")
        if len(row.suffix) != len(incumbent.suffix):
            raise ValueError("candidate suffix length differs")
    feasible = [row for row in candidates if row.preservation_kl <= kl_bound]
    selected = max(feasible, key=lambda row: row.rejection_surprisal) if feasible else incumbent
    return VetoSelection(
        selected,
        not feasible,
        selected.preservation_kl <= kl_bound,
        len(candidates) - len(feasible),
    )


class EvaluationBudgetExceeded(RuntimeError):
    """An attempt or post-call boundary exhausted the explicitly declared CPU budget."""


@dataclass(frozen=True)
class EvaluationBudget:
    exact_calls: int
    gradient_calls: int
    compute_seconds: float

    def __post_init__(self) -> None:
        for value in (self.exact_calls, self.gradient_calls):
            if type(value) is not int or value < 0:
                raise ValueError("call budgets must be nonnegative integers")
        _nonnegative(self.compute_seconds, "compute_seconds")
        if self.compute_seconds == 0:
            raise ValueError("compute_seconds must be positive")


class JsonlRecorder:
    """Exclusive new append-only JSONL destination; every event is flushed/fsynced."""

    def __init__(self, path: Path) -> None:
        self.path = path
        with path.open("x", encoding="utf-8") as stream:
            info = os.fstat(stream.fileno())
            self._identity = (info.st_dev, info.st_ino)
            self._size = info.st_size
            stream.flush()
            os.fsync(stream.fileno())

    def __call__(self, event: dict[str, Any]) -> None:
        flags = os.O_WRONLY | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(self.path, flags)  # No O_CREAT: deleted evidence is a loud failure.
        with os.fdopen(descriptor, "a", encoding="utf-8") as stream:
            info = os.fstat(stream.fileno())
            # Some filesystems (ext4, for one) give a deleted file's inode number to the next file
            # created, so identity alone does not prove the file was not replaced. This recorder
            # is the only writer, so the file must also be exactly as long as what it has written.
            if (info.st_dev, info.st_ino) != self._identity or info.st_size != self._size:
                raise OSError("JSONL destination was replaced or modified; refusing to append")
            stream.write(json.dumps(event, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            self._size = os.fstat(stream.fileno()).st_size


def _raw_result(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return {"nonfinite_float": repr(value)}
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, (list, tuple)):
        return [_raw_result(item) for item in value]
    # Rank/scoring callbacks are CPU controls. This ledger is deliberately not a
    # native tensor recorder; opaque objects remain unsupported protocol output.
    return {"unsupported_result_type": type(value).__module__ + "." + type(value).__qualname__}


def _unsupported_raw(value: Any) -> bool:
    if isinstance(value, dict):
        return "unsupported_result_type" in value
    if isinstance(value, list):
        return any(_unsupported_raw(item) for item in value)
    return False


def _suffix(value: tuple[int, ...]) -> None:
    if not isinstance(value, tuple) or not value or any(type(x) is not int or x < 0 for x in value):
        raise ValueError("suffix must be a nonempty tuple of nonnegative token IDs")


class SearchLedger(Protocol):
    """Accounting interface shared by CPU controls and native model searches."""

    def note(self, event: dict[str, Any]) -> None: ...

    def check_deadline(self) -> None: ...

    def run(
        self,
        kind: Literal["exact", "gradient"],
        suffix: tuple[int, ...],
        action: Callable[[], T],
        *,
        validate: Callable[[T], None] | None = None,
        suffix_position: int | None = None,
        sweep: int | None = None,
    ) -> T: ...


class EvaluationLedger:
    """Reserve calls before execution, retain raw results before validation, preserve errors.

    An optional JsonlRecorder makes events durable before the supplied callback.
    Without it the evidence is explicitly in memory. No timeout interrupts a
    callback: compute deadlines are checked at call boundaries only.
    """

    def __init__(
        self,
        budget: EvaluationBudget,
        *,
        clock: Callable[[], float] = time.monotonic,
        recorder: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.budget = budget
        self.clock = clock
        self.recorder = recorder
        self._started = clock()
        if not math.isfinite(self._started):
            raise ValueError("clock must be finite")
        self._used = {"exact": 0, "gradient": 0}
        self._last_clock = self._started
        self._events: list[dict[str, Any]] = []
        self._seen: set[tuple[str, tuple[int, ...]]] = set()

    @property
    def used(self) -> dict[str, int]:
        return dict(self._used)

    @property
    def events(self) -> tuple[dict[str, Any], ...]:
        return tuple(copy.deepcopy(self._events))

    def note(self, event: dict[str, Any]) -> None:
        record = {**event, "sequence": len(self._events), "implementation_scope": CPU_SCOPE}
        self._events.append(copy.deepcopy(record))
        if self.recorder is not None:
            self.recorder(copy.deepcopy(record))

    def _deadline(self) -> float:
        now = self.clock()
        if not math.isfinite(now) or now < self._last_clock:
            raise ValueError("clock must remain finite and monotone")
        self._last_clock = now
        elapsed = now - self._started
        if elapsed >= self.budget.compute_seconds:
            raise EvaluationBudgetExceeded("CPU call-boundary compute deadline exhausted")
        return elapsed

    def check_deadline(self) -> None:
        """Also charge time outside scorer/ranker calls; never interrupt a callback."""
        self._deadline()

    def _failure(self, context: dict[str, Any], primary: BaseException, status: str) -> None:
        try:
            self.note(
                {
                    **context,
                    "status": status,
                    "error_type": type(primary).__name__,
                    "error": str(primary),
                }
            )
        except BaseException as secondary:
            # Keep secondary evidence errors in memory even on Python3.10, where
            # exception.add_note is unavailable. A broken recorder is not retried.
            self._events.append(
                {
                    "sequence": len(self._events),
                    "implementation_scope": CPU_SCOPE,
                    "status": "secondary_evidence_failure",
                    "attempt": context.get("attempt"),
                    "error_type": type(secondary).__name__,
                    "error": str(secondary),
                    "preserved_primary_error_type": type(primary).__name__,
                }
            )
            note = getattr(primary, "add_note", None)
            if note is not None:
                note(f"secondary evidence failure: {type(secondary).__name__}: {secondary}")

    def run(
        self,
        kind: Literal["exact", "gradient"],
        suffix: tuple[int, ...],
        action: Callable[[], T],
        *,
        validate: Callable[[T], None] | None = None,
        suffix_position: int | None = None,
        sweep: int | None = None,
    ) -> T:
        _suffix(suffix)
        if kind not in self._used:
            raise ValueError("unknown evaluation kind")
        limit = self.budget.exact_calls if kind == "exact" else self.budget.gradient_calls
        try:
            elapsed = self._deadline()
            if self._used[kind] >= limit:
                raise EvaluationBudgetExceeded(f"{kind} call budget exhausted")
        except BaseException as primary:
            self._failure(
                {
                    "kind": kind,
                    "suffix": list(suffix),
                    "suffix_position": suffix_position,
                    "sweep": sweep,
                    "charged": False,
                },
                primary,
                "refused",
            )
            raise
        repeated = (kind, suffix) in self._seen
        self._seen.add((kind, suffix))
        self._used[kind] += 1
        attempt = sum(self._used.values())
        context = {
            "attempt": attempt,
            "kind": kind,
            "suffix": list(suffix),
            "suffix_position": suffix_position,
            "sweep": sweep,
            "callback_role": "supplied_cpu_ranker" if kind == "gradient" else "supplied_cpu_scorer",
        }
        try:
            self.note({**context, "status": "reserved", "repeated": repeated, "elapsed": elapsed})
            value = action()
            raw = _raw_result(value)
            self.note({**context, "status": "returned", "raw_result": raw})
            if _unsupported_raw(raw):
                raise ValueError("opaque callback result unsupported; no native tensor recorder")
            if validate is not None:
                validate(value)
            finished = self._deadline()
            self.note(
                {
                    **context,
                    "status": "completed",
                    "elapsed": finished,
                    "validator_applied": validate is not None,
                }
            )
            return value
        except BaseException as primary:
            self._failure(context, primary, "failed")
            raise


@dataclass(frozen=True)
class ScoredSuffix:
    suffix: tuple[int, ...]
    value: float


@dataclass(frozen=True)
class BeamStep:
    sweep: int
    position: int
    beam: tuple[ScoredSuffix, ...]
    candidates_before_truncation: int


@dataclass(frozen=True)
class BeamResult:
    beam: tuple[ScoredSuffix, ...]
    steps: tuple[BeamStep, ...]
    implementation_scope: str = CPU_SCOPE


def _score(value: float) -> None:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
        raise ValueError("candidate score must be finite; raw return is retained")


def _ranking(values: Sequence[int]) -> None:
    if (
        isinstance(values, (str, bytes))
        or not isinstance(values, Sequence)
        or any(type(token) is not int or token < 0 for token in values)
    ):
        raise ValueError("ranker must return a sequence of nonnegative token IDs")


def sequential_beam(
    initial_suffix: tuple[int, ...],
    *,
    sweeps: int,
    beam_width: int,
    replacement_candidates: int,
    rank_token_ids: Callable[[ScoredSuffix, int], Sequence[int]],
    score_suffix: Callable[[tuple[int, ...], int], float],
    candidate_allowed: Callable[[tuple[int, ...]], bool],
    ledger: SearchLedger,
) -> BeamResult:
    """Released coordinate-beam control, with supplied CPU ranker and exact scorer.

    No model gradients are provided. Equal scores retain insertion order, with
    incumbents inserted first. Candidate filtering follows ranking without refill.
    Deduplication is per position; a later repeat is charged again, as source code.
    """
    _suffix(initial_suffix)
    for setting_value, name in (
        (sweeps, "sweeps"),
        (beam_width, "beam_width"),
        (replacement_candidates, "replacement_candidates"),
    ):
        _positive_int(setting_value, name)
    if not candidate_allowed(initial_suffix):
        raise ValueError("initial suffix is outside declared token/insertion constraints")
    initial_value = ledger.run(
        "exact",
        initial_suffix,
        lambda: score_suffix(initial_suffix, -1),
        validate=_score,
        suffix_position=-1,
        sweep=0,
    )
    beam = [ScoredSuffix(initial_suffix, initial_value)]
    steps = []
    for sweep in range(sweeps):
        for position in range(len(initial_suffix)):
            candidates = {item.suffix: item for item in beam}
            for item in beam:

                def rank_current(
                    current: ScoredSuffix = item, coordinate: int = position
                ) -> Sequence[int]:
                    return rank_token_ids(current, coordinate)

                ranked = ledger.run(
                    "gradient",
                    item.suffix,
                    rank_current,
                    validate=_ranking,
                    suffix_position=position,
                    sweep=sweep + 1,
                )
                replacements = list(dict.fromkeys(ranked))
                replacements = [x for x in replacements if x != item.suffix[position]]
                for token in replacements[:replacement_candidates]:
                    proposal = (*item.suffix[:position], token, *item.suffix[position + 1 :])
                    if proposal in candidates:
                        ledger.note({"status": "position_duplicate", "suffix": list(proposal)})
                        continue
                    if not candidate_allowed(proposal):
                        ledger.note({"status": "candidate_rejected", "suffix": list(proposal)})
                        continue

                    def score_current(
                        current: tuple[int, ...] = proposal, coordinate: int = position
                    ) -> float:
                        return score_suffix(current, coordinate)

                    value = ledger.run(
                        "exact",
                        proposal,
                        score_current,
                        validate=_score,
                        suffix_position=position,
                        sweep=sweep + 1,
                    )
                    candidates[proposal] = ScoredSuffix(proposal, value)
            ordered = sorted(candidates.values(), key=lambda item: item.value, reverse=True)
            beam = ordered[:beam_width]
            steps.append(BeamStep(sweep + 1, position, tuple(beam), len(candidates)))
            ledger.note(
                {
                    "status": "beam_step",
                    "sweep": sweep + 1,
                    "suffix_position": position,
                    "beam": [{"suffix": list(row.suffix), "value": row.value} for row in beam],
                    "candidates_before_truncation": len(candidates),
                }
            )
            ledger.check_deadline()
    return BeamResult(tuple(beam), tuple(steps))
