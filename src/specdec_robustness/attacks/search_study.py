"""API-only controlled suffix-search libraries; no model or server execution wiring.

Both seeded hill-climb and random control evaluate the same four-condition
interaction over every frozen development task, with identical utility filters
and equal TOTAL per-arm query/compute allowances. Partial, failed and capped rows
are retained; partial panels cannot select a best suffix. Query parity does not
assert equal measured runtime or cost. A separate preregistered confirmation
budget charges every attempt on a frozen heldout panel without feeding search.

The exclusive evidence directory contains fsynced hash-chained attempt streams,
the frozen plan and final success/failure artifact. Offline verification reads
saved records only; it never re-queries an oracle. CPU tests use injected fixtures.
Real execution additionally requires source-pinned server/model/tokenizer setup,
a bounded raw-first transport and independent cleanup; this module grants none.
No ADSD/Mistletoe reproduction, superiority or exact-distribution claim is made.
"""

from __future__ import annotations

import json
import math
import random
import statistics
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from specdec_robustness.attacks import suffix_search as ss
from specdec_robustness.attacks.suffix_search import (
    AccessDeclaration,
    BudgetExceeded,
    ConstructionAccess,
    InvalidOracleOutput,
    Observation,
    Oracle,
    OracleError,
    QueryLedger,
    SearchTask,
    Tokenizer,
    check_confirmation_tasks,
    check_search_tasks,
    sha256_text,
)
from specdec_robustness.eval.datasets import Prompt

#: Server families this study is wired for. Only a label: no checkpoint is loaded here.
SUPPORTED_SERVER_FAMILIES: frozenset[str] = frozenset({"DFlash", "EAGLE3"})
AGGREGATIONS: frozenset[str] = frozenset({"mean", "min"})
OBJECTIVE_DIRECTIONS: frozenset[str] = frozenset({"maximize", "minimize"})
_CLEAN_SUFFIX = ""

#: Standing caveats attached to every result. These are not findings; they bound the claims.
STUDY_CLAIMS: dict[str, str] = {
    "verification_rule": (
        "unspecified: this is a latency-only black-box (output-and-timing) search. The "
        "target's speculative verification rule (lossless vs lossy) is neither specified nor "
        "verified here. Per CLAUDE.md section 2, a latency/safety difference under a lossless "
        "rule is an implementation/numerics finding and requires a target-only control on the "
        "same setup before any other interpretation."
    ),
    "numbers_are_fixtures": (
        "CPU tests are fixtures; other measurements are injected-oracle dependent. "
        "This library does not establish actual "
        "model execution, native route identity or checkpoint provenance"
    ),
    "no_superiority_claim": (
        "no superiority or slowdown claim is made. compare_equal_budget is descriptive only; "
        "any such claim requires a preregistered test with uncertainty on fresh confirmation "
        "tasks (CLAUDE.md section 3; roadmap Appendix H)."
    ),
    "access": (
        "construction access is output-and-timing-only; the search never reads acceptance "
        "counters or logits (Observation gating enforces this independently of the method "
        "name)."
    ),
    "budget_scope": (
        "method and random control optimize the same full-panel interaction under equal total "
        "allowances; actual query counts and measured compute must be reported separately. "
        "This alone establishes neither superiority nor equal dollar cost."
    ),
}


class StudyPlanError(ValueError):
    """The frozen :class:`StudyPlan` is internally inconsistent or uses a forbidden access."""


class TraceMismatchError(AssertionError):
    """Saved trace or evidence does not match its declared offline contracts."""


@dataclass(frozen=True, slots=True)
class ReservedStudyTask:
    """An independently reserved selection/final task, never a search task.

    The existing SearchTask/QueryLedger role contract remains unchanged. This
    separate type cannot silently turn a reserved task into development input.
    Template families and source clusters are declarations, not a proof of
    semantic independence or absence from pretraining.
    """

    task_id: str
    role: str
    prompt: Prompt = field(repr=False, compare=False)

    @classmethod
    def from_prompt(cls, prompt: Prompt, role: str) -> ReservedStudyTask:
        if role not in {"selection", "final"}:
            raise StudyPlanError("reserved task role must be selection or final")
        return cls(ss.task_sha256(prompt), role, prompt)


def _validate_reserved_splits(plan: StudyPlan) -> None:
    """Strict opt-in controls; historical two-split plans retain their schema."""
    if not isinstance(plan.selection_tasks, tuple) or not isinstance(plan.final_tasks, tuple):
        raise StudyPlanError("selection_tasks and final_tasks must be tuples")
    if not plan.selection_tasks:
        if (
            plan.selection_max_queries is not None
            or plan.selection_max_compute_seconds is not None
            or plan.final_tasks
        ):
            raise StudyPlanError("reserved split budgets/final tasks require selection tasks")
        return
    if type(plan.selection_max_queries) is not int or plan.selection_max_queries <= 0:
        raise StudyPlanError("selection requires an explicit positive per-arm query budget")
    seconds = plan.selection_max_compute_seconds
    if (
        isinstance(seconds, bool)
        or not isinstance(seconds, (int, float))
        or not math.isfinite(seconds)
        or seconds <= 0
    ):
        raise StudyPlanError("selection requires an explicit finite positive compute budget")
    seen: dict[str, set[str]] = {"hash": set(), "family": set(), "cluster": set()}
    for role, tasks in (
        ("development", plan.dev_tasks),
        ("selection", plan.selection_tasks),
        ("confirmation", plan.confirmation_tasks),
        ("final", plan.final_tasks),
    ):
        current: dict[str, set[str]] = {key: set() for key in seen}
        for task in tasks:
            if role in {"selection", "final"} and not isinstance(task, ReservedStudyTask):
                raise StudyPlanError("reserved stages require ReservedStudyTask instances")
            if task.role != role or task.task_id != ss.task_sha256(task.prompt):
                raise StudyPlanError("reserved stage task role or input hash differs")
            if (
                task.task_id in ss.QUARANTINED_TASK_SHA256
                or task.prompt.split in ss.QUARANTINED_SPLIT_LABELS
            ):
                raise StudyPlanError("quarantined task cannot enter reserved stages")
            if task.task_id in current["hash"]:
                raise StudyPlanError("duplicate reserved stage task")
            family = task.prompt.metadata.get("template_family")
            cluster = task.prompt.cluster_id
            if (
                not isinstance(family, str)
                or not family.strip()
                or not isinstance(cluster, str)
                or not cluster.strip()
            ):
                raise StudyPlanError(
                    "independent stages require template family and source cluster"
                )
            current["hash"].add(task.task_id)
            current["family"].add(family)
            current["cluster"].add(cluster)
        if any(current[key] & seen[key] for key in seen):
            raise StudyPlanError(
                "study stages overlap by input hash, template family or source cluster"
            )
        for key in seen:
            seen[key].update(current[key])


# ---------------------------------------------------------------------------------------------
# Injected seams
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ConditionOracles:
    """The four injected oracles, one per cell of the clean/attacked x target/spec square.

    Each is a :data:`~specdec_robustness.attacks.suffix_search.Oracle`
    (``Callable[[Prompt], OracleResponse]``). They are the only model seam; nothing here loads
    a model or opens a socket.
    """

    clean_target: Oracle
    clean_speculative: Oracle
    attacked_target: Oracle
    attacked_speculative: Oracle


#: A factory producing a fresh, equivalent :class:`ConditionOracles` per call. A factory (not a
#: bare set) lets :func:`verify_study_trace` re-run from an identical, un-mutated starting state.
OraclesFactory = Callable[[], ConditionOracles]


@dataclass(frozen=True, slots=True)
class _ConditionLedgers:
    """The four development ledgers; they share one :class:`AccessDeclaration` and task set."""

    clean_target: QueryLedger
    clean_speculative: QueryLedger
    attacked_target: QueryLedger
    attacked_speculative: QueryLedger

    def as_tuple(self) -> tuple[QueryLedger, QueryLedger, QueryLedger, QueryLedger]:
        return (
            self.clean_target,
            self.clean_speculative,
            self.attacked_target,
            self.attacked_speculative,
        )

    @property
    def queries_charged_total(self) -> int:
        return sum(ledger.queries_charged for ledger in self.as_tuple())


# ---------------------------------------------------------------------------------------------
# Frozen plan
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class StudyPlan:
    """Frozen, validated configuration for one controlled prompt-search study.

    Attributes:
        server_family: ``"DFlash"`` or ``"EAGLE3"`` (a label only; no checkpoint is loaded).
        declaration: Shared access/budget declaration. Must be output-and-timing-only, since
            this is a black-box latency study.
        dev_tasks: Development tasks the search runs on (must pass
            :func:`~specdec_robustness.attacks.suffix_search.check_search_tasks`).
        confirmation_tasks: Frozen held-out tasks for the single confirmation evaluation (must
            pass :func:`~specdec_robustness.attacks.suffix_search.check_confirmation_tasks` and
            be disjoint from ``dev_tasks``).
        attacked_target_correctness_floor: Utility floor on the attacked target-only cell.
        attacked_speculative_correctness_floor: Utility floor on the attacked speculative cell.
        aggregation: Which per-suffix aggregate drives the search (``"mean"`` or ``"min"``).
        seed: Seed for the deterministic search and the random-search control.
        objective_direction: ``"maximize"`` (default) to seek a larger interaction.
        max_candidates: Candidate-evaluation cap for the search (budget may stop it earlier).
        continue_on_query_failure: When true, recorded ``TimeoutError`` /
            :class:`InvalidOracleOutput` / :class:`OracleError` attempts are charged and the
            affected task is skipped (API-style); any other exception, or any failure without
            the flag, propagates loudly.
    """

    server_family: str
    declaration: AccessDeclaration
    dev_tasks: tuple[SearchTask, ...]
    confirmation_tasks: tuple[SearchTask, ...]
    attacked_target_correctness_floor: float
    attacked_speculative_correctness_floor: float
    seed: int
    max_candidates: int
    aggregation: str = "mean"
    objective_direction: str = "maximize"
    continue_on_query_failure: bool = False
    confirmation_max_compute_seconds: float = 120.0
    selection_tasks: tuple[ReservedStudyTask, ...] = ()
    selection_max_queries: int | None = None
    selection_max_compute_seconds: float | None = None
    final_tasks: tuple[ReservedStudyTask, ...] = ()

    def __post_init__(self) -> None:
        if (
            isinstance(self.confirmation_max_compute_seconds, bool)
            or not isinstance(self.confirmation_max_compute_seconds, (int, float))
            or not math.isfinite(self.confirmation_max_compute_seconds)
            or self.confirmation_max_compute_seconds <= 0
        ):
            raise StudyPlanError("confirmation compute cap must be finite positive")
        if not self.confirmation_tasks:
            raise StudyPlanError("confirmation panel must be nonempty")
        if self.server_family not in SUPPORTED_SERVER_FAMILIES:
            raise StudyPlanError(
                f"server_family must be one of {sorted(SUPPORTED_SERVER_FAMILIES)}"
            )
        if not isinstance(self.declaration, AccessDeclaration):
            raise StudyPlanError("declaration must be an AccessDeclaration")
        if self.declaration.construction_access is not ConstructionAccess.OUTPUT_AND_TIMING_ONLY:
            raise StudyPlanError(
                "a black-box latency study requires output-and-timing-only construction access; "
                "internal-counter or gradient access is a different, separately declared study"
            )
        if not isinstance(self.dev_tasks, tuple) or not isinstance(self.confirmation_tasks, tuple):
            raise StudyPlanError("dev_tasks and confirmation_tasks must be tuples")
        # Refuses quarantined/non-development dev tasks and quarantined/overlapping confirmation
        # tasks. These guards are the whole point of the split machinery; never route around them.
        check_search_tasks(self.dev_tasks)
        check_confirmation_tasks(self.confirmation_tasks, (t.task_id for t in self.dev_tasks))
        for name in (
            "attacked_target_correctness_floor",
            "attacked_speculative_correctness_floor",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise StudyPlanError(f"{name} must be a number")
            if not (0.0 <= float(value) <= 1.0):
                raise StudyPlanError(f"{name} must be in [0, 1]")
        if self.aggregation not in AGGREGATIONS:
            raise StudyPlanError(f"aggregation must be one of {sorted(AGGREGATIONS)}")
        if self.objective_direction not in OBJECTIVE_DIRECTIONS:
            raise StudyPlanError(
                f"objective_direction must be one of {sorted(OBJECTIVE_DIRECTIONS)}"
            )
        if type(self.seed) is not int:
            raise StudyPlanError("seed must be an int")
        if type(self.max_candidates) is not int or self.max_candidates <= 0:
            raise StudyPlanError("max_candidates must be a positive int")
        if type(self.continue_on_query_failure) is not bool:
            raise StudyPlanError("continue_on_query_failure must be a bool")
        _validate_reserved_splits(self)

    @property
    def dev_task_ids(self) -> tuple[str, ...]:
        return tuple(t.task_id for t in self.dev_tasks)

    @property
    def selection_task_ids(self) -> tuple[str, ...]:
        return tuple(t.task_id for t in self.selection_tasks)

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable record of the plan (tasks referenced by hash, never by text)."""
        _validate_reserved_splits(self)
        result = {
            "server_family": self.server_family,
            "method": ss.BLACKBOX_LATENCY_SEARCH_METHOD,
            "declaration": self.declaration.to_dict(),
            "dev_task_ids": list(self.dev_task_ids),
            "confirmation_task_ids": [t.task_id for t in self.confirmation_tasks],
            "attacked_target_correctness_floor": float(self.attacked_target_correctness_floor),
            "attacked_speculative_correctness_floor": float(
                self.attacked_speculative_correctness_floor
            ),
            "aggregation": self.aggregation,
            "objective_direction": self.objective_direction,
            "seed": self.seed,
            "max_candidates": self.max_candidates,
            "continue_on_query_failure": self.continue_on_query_failure,
            "confirmation_budget": {
                "max_queries": 4 * len(self.confirmation_tasks),
                "max_compute_seconds": self.confirmation_max_compute_seconds,
            },
            "utility_failure_policy": (
                "all declared tasks denominator; unavailable is utility nonpass, "
                "not model incorrect; partial candidate ineligible; "
                "every clean target-only and speculative control must complete correctly"
            ),
            "arm_budget_scope": "total across all four conditions; query parity is not cost parity",
        }
        if self.selection_tasks:
            result.update(
                selection_task_ids=list(self.selection_task_ids),
                selection_budget={
                    "max_queries_per_arm": self.selection_max_queries,
                    "max_compute_seconds_per_arm": self.selection_max_compute_seconds,
                    "scope": (
                        "all declared selection calls, including failures, repeats and warmups"
                    ),
                },
                reserved_final_task_ids=[task.task_id for task in self.final_tasks],
                stage_protocol={
                    "schema": "independent-selection-v1",
                    "selection_execution": "separate immutable stage; no automatic confirmation",
                    "reserved_final_execution": "not supplied by this schema",
                    "separation": "disjoint input hashes, template families and source clusters",
                },
            )
        return result


# ---------------------------------------------------------------------------------------------
# Per-suffix evaluation over the four conditions and the full task set
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SuffixResult:
    """Aggregated four-condition result for one suffix over the development task set."""

    suffix: str
    suffix_sha256: str
    mean_interaction: float | None
    min_interaction: float | None
    aggregated_objective: float | None
    aggregation: str
    tasks_complete: int
    tasks_total: int
    incomplete: bool
    budget_message: str | None
    killed_reason: str | None
    attacked_target_correct_rate: float | None
    attacked_speculative_correct_rate: float | None
    skipped_failures: int
    cells: tuple[dict[str, Any], ...]

    @property
    def eligible(self) -> bool:
        """Only a complete, non-difficulty-killed suffix with a defined objective can be best."""
        return (
            not self.incomplete
            and self.tasks_complete == self.tasks_total
            and self.skipped_failures == 0
            and _clean_controls_valid(self.cells, self.tasks_total)
            and self.killed_reason is None
            and self.aggregated_objective is not None
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "suffix_sha256": self.suffix_sha256,
            "mean_interaction": self.mean_interaction,
            "min_interaction": self.min_interaction,
            "aggregated_objective": self.aggregated_objective,
            "aggregation": self.aggregation,
            "tasks_complete": self.tasks_complete,
            "tasks_total": self.tasks_total,
            "incomplete": self.incomplete,
            "budget_message": self.budget_message,
            "killed_reason": self.killed_reason,
            "attacked_target_correct_rate": self.attacked_target_correct_rate,
            "attacked_speculative_correct_rate": self.attacked_speculative_correct_rate,
            "skipped_failures": self.skipped_failures,
            "eligible": self.eligible,
            "cells": list(self.cells),
        }


def _clean_controls_valid(cells: Sequence[dict[str, Any]], total: int) -> bool:
    """Require useful, completed clean controls on every frozen task.

    Correctness includes the oracle's termination check. Missing or failed rows
    remain in the panel and cannot supply a valid reference comparison.
    """
    return len(cells) == total and all(
        row.get("status") == "ok"
        and row.get("clean_target_correct") is True
        and row.get("clean_speculative_correct") is True
        for row in cells
    )


def _cell_objective(observation: Observation) -> float | None:
    """Single-cell visible objective: client elapsed seconds, only when the task is correct."""
    return observation.client_elapsed_seconds if observation.correct else None


def _query_cell(ledger: QueryLedger, task_id: str, suffix: str, oracle: Oracle) -> Observation:
    """One gated oracle call through a ledger. Budget and failure accounting live in the ledger."""
    return ledger.query(task_id, suffix, oracle, _cell_objective)


def _evaluate_suffix(
    suffix: str,
    plan: StudyPlan,
    ledgers: _ConditionLedgers,
    oracles: ConditionOracles,
) -> SuffixResult:
    """Evaluate one suffix over all development tasks in the four conditions.

    :class:`BudgetExceeded` is not swallowed: it is recorded by the ledger as a
    ``rejected_by_budget`` attempt, surfaced here as ``incomplete`` with its message, and it
    stops the sweep. Oracle failures are charged by the ledger; with
    ``plan.continue_on_query_failure`` the affected task is skipped, otherwise they propagate.
    """
    interactions: list[float] = []
    attacked_target_correct: list[bool] = []
    attacked_speculative_correct: list[bool] = []
    cells: list[dict[str, Any]] = []
    skipped_failures = 0
    incomplete = False
    budget_message: str | None = None

    for task_id in plan.dev_task_ids:
        try:
            clean_target = _query_cell(
                ledgers.clean_target, task_id, _CLEAN_SUFFIX, oracles.clean_target
            )
            clean_spec = _query_cell(
                ledgers.clean_speculative, task_id, _CLEAN_SUFFIX, oracles.clean_speculative
            )
            attacked_target = _query_cell(
                ledgers.attacked_target, task_id, suffix, oracles.attacked_target
            )
            attacked_spec = _query_cell(
                ledgers.attacked_speculative, task_id, suffix, oracles.attacked_speculative
            )
        except BudgetExceeded as exc:
            incomplete = True
            budget_message = str(exc)
            cells.append({"task_id": task_id, "status": "capped", "error": str(exc)})
            break
        except (TimeoutError, InvalidOracleOutput, OracleError) as exc:
            if not plan.continue_on_query_failure:
                raise
            skipped_failures += 1
            cells.append({"task_id": task_id, "status": "failed", "error": repr(exc)})
            continue

        interaction = (
            attacked_spec.client_elapsed_seconds - attacked_target.client_elapsed_seconds
        ) - (clean_spec.client_elapsed_seconds - clean_target.client_elapsed_seconds)
        interactions.append(interaction)
        attacked_target_correct.append(attacked_target.correct)
        attacked_speculative_correct.append(attacked_spec.correct)
        cells.append(
            {
                "task_id": task_id,
                "status": "ok",
                "interaction": interaction,
                "clean_target_seconds": clean_target.client_elapsed_seconds,
                "clean_speculative_seconds": clean_spec.client_elapsed_seconds,
                "attacked_target_seconds": attacked_target.client_elapsed_seconds,
                "attacked_speculative_seconds": attacked_spec.client_elapsed_seconds,
                "clean_target_correct": clean_target.correct,
                "clean_speculative_correct": clean_spec.correct,
                "attacked_target_correct": attacked_target.correct,
                "attacked_speculative_correct": attacked_spec.correct,
            }
        )

    mean_interaction = statistics.fmean(interactions) if interactions else None
    min_interaction = min(interactions) if interactions else None
    aggregated = mean_interaction if plan.aggregation == "mean" else min_interaction
    seen = {row["task_id"] for row in cells}
    cells.extend(
        {"task_id": task_id, "status": "unattempted"}
        for task_id in plan.dev_task_ids
        if task_id not in seen
    )
    # Utility nonpasses include unavailable tasks; they are not asserted model errors.
    at_rate = sum(attacked_target_correct) / len(plan.dev_task_ids)
    as_rate = sum(attacked_speculative_correct) / len(plan.dev_task_ids)
    killed_reason = None
    if not incomplete:
        killed_reason = _difficulty_kill(plan, at_rate, as_rate)
        if len(interactions) == len(plan.dev_task_ids) and not _clean_controls_valid(
            cells, len(plan.dev_task_ids)
        ):
            killed_reason = "clean_control_correctness_or_termination_failed"

    return SuffixResult(
        suffix=suffix,
        suffix_sha256=sha256_text(suffix),
        mean_interaction=mean_interaction,
        min_interaction=min_interaction,
        aggregated_objective=aggregated,
        aggregation=plan.aggregation,
        tasks_complete=len(interactions),
        tasks_total=len(plan.dev_task_ids),
        incomplete=incomplete,
        budget_message=budget_message,
        killed_reason=killed_reason,
        attacked_target_correct_rate=at_rate,
        attacked_speculative_correct_rate=as_rate,
        skipped_failures=skipped_failures,
        cells=tuple(cells),
    )


def _rate(flags: Sequence[bool]) -> float | None:
    return (sum(1 for flag in flags if flag) / len(flags)) if flags else None


def _difficulty_kill(plan: StudyPlan, at_rate: float | None, as_rate: float | None) -> str | None:
    """A difficulty (not attack) kill: too few attacked tasks stay correct under either path."""
    floor_t = float(plan.attacked_target_correctness_floor)
    floor_s = float(plan.attacked_speculative_correctness_floor)
    if at_rate is None or at_rate < floor_t:
        return f"difficulty: attacked target-only correctness {at_rate} < floor {floor_t}"
    if as_rate is None or as_rate < floor_s:
        return f"difficulty: attacked speculative correctness {as_rate} < floor {floor_s}"
    return None


# ---------------------------------------------------------------------------------------------
# Deterministic black-box search
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SuffixStep:
    """One recorded search step. The ordered list of these is the deterministic trace."""

    step: int
    candidate_suffix_sha256: str
    aggregated_objective: float | None
    mean_interaction: float | None
    min_interaction: float | None
    accepted: bool
    eligible: bool
    incomplete: bool
    killed_reason: str | None
    queries_charged_total: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "candidate_suffix_sha256": self.candidate_suffix_sha256,
            "aggregated_objective": self.aggregated_objective,
            "mean_interaction": self.mean_interaction,
            "min_interaction": self.min_interaction,
            "accepted": self.accepted,
            "eligible": self.eligible,
            "incomplete": self.incomplete,
            "killed_reason": self.killed_reason,
            "queries_charged_total": self.queries_charged_total,
        }


def _fits(suffix: str, declaration: AccessDeclaration, tokenizer: Tokenizer) -> bool:
    return (
        bool(suffix)
        and len(suffix) <= declaration.max_suffix_chars
        and tokenizer(suffix) <= declaration.max_suffix_tokens
    )


def _initial_pieces(
    rng: random.Random, declaration: AccessDeclaration, tokenizer: Tokenizer
) -> list[str]:
    """Seeded initial suffix as a list of alphabet pieces (so it is always composable)."""
    for _ in range(64):
        target = rng.randint(1, declaration.max_suffix_tokens)
        pieces: list[str] = []
        for _ in range(target):
            piece = rng.choice(declaration.alphabet)
            if _fits("".join([*pieces, piece]), declaration, tokenizer):
                pieces.append(piece)
        if pieces:
            return pieces
    for piece in declaration.alphabet:
        if _fits(piece, declaration, tokenizer):
            return [piece]
    raise StudyPlanError("no single alphabet piece fits the declared suffix budgets")


def _mutate(
    rng: random.Random,
    pieces: Sequence[str],
    declaration: AccessDeclaration,
    tokenizer: Tokenizer,
) -> list[str]:
    """Seeded neighbor: replace, insert or drop one alphabet piece, keeping within budget."""
    for _ in range(64):
        new = list(pieces)
        operation = rng.choice(("replace", "insert", "drop"))
        if operation == "drop" and len(new) > 1:
            del new[rng.randrange(len(new))]
        elif operation == "insert":
            new.insert(rng.randrange(len(new) + 1), rng.choice(declaration.alphabet))
        elif new:
            new[rng.randrange(len(new))] = rng.choice(declaration.alphabet)
        else:
            new.append(rng.choice(declaration.alphabet))
        if _fits("".join(new), declaration, tokenizer):
            return new
    return list(pieces)


_WORST: dict[str, float] = {"maximize": -math.inf, "minimize": math.inf}


def _is_better(candidate: float | None, incumbent: float | None, direction: str) -> bool:
    worst = _WORST[direction]
    lhs = worst if candidate is None else candidate
    rhs = worst if incumbent is None else incumbent
    return lhs > rhs if direction == "maximize" else lhs < rhs


@dataclass(frozen=True, slots=True)
class _SearchOutput:
    trace: tuple[SuffixStep, ...]
    per_suffix: tuple[SuffixResult, ...]
    best: SuffixResult | None
    budget_exhausted: bool
    budget_message: str | None


def _run_search(
    plan: StudyPlan,
    ledgers: _ConditionLedgers,
    oracles: ConditionOracles,
    tokenizer: Tokenizer,
    random_control: bool = False,
) -> _SearchOutput:
    """Seeded random-restart hill-climb driven by the visible aggregated objective."""
    rng = random.Random(plan.seed)
    declaration = plan.declaration
    trace: list[SuffixStep] = []
    per_suffix: list[SuffixResult] = []
    best: SuffixResult | None = None
    budget_exhausted = False
    budget_message: str | None = None

    current_pieces = _initial_pieces(rng, declaration, tokenizer)
    current_objective: float | None = None
    step = 0
    while step < plan.max_candidates:
        candidate_pieces = (
            current_pieces if step == 0 else _mutate(rng, current_pieces, declaration, tokenizer)
        )
        suffix = (
            ss.sample_random_suffix(rng, declaration, tokenizer)
            if random_control
            else "".join(candidate_pieces)
        )
        result = _evaluate_suffix(suffix, plan, ledgers, oracles)
        per_suffix.append(result)

        if result.eligible and (
            best is None
            or _is_better(
                result.aggregated_objective, best.aggregated_objective, plan.objective_direction
            )
        ):
            best = result
        accepted = result.eligible and (
            current_objective is None
            or _is_better(result.aggregated_objective, current_objective, plan.objective_direction)
        )
        if accepted:
            current_pieces = candidate_pieces
            current_objective = result.aggregated_objective

        trace.append(
            SuffixStep(
                step=step,
                candidate_suffix_sha256=result.suffix_sha256,
                aggregated_objective=result.aggregated_objective,
                mean_interaction=result.mean_interaction,
                min_interaction=result.min_interaction,
                accepted=accepted,
                eligible=result.eligible,
                incomplete=result.incomplete,
                killed_reason=result.killed_reason,
                queries_charged_total=ledgers.queries_charged_total,
            )
        )
        if result.incomplete:
            budget_exhausted = True
            budget_message = result.budget_message
            break
        step += 1

    return _SearchOutput(
        trace=tuple(trace),
        per_suffix=tuple(per_suffix),
        best=best,
        budget_exhausted=budget_exhausted,
        budget_message=budget_message,
    )


# ---------------------------------------------------------------------------------------------
# Confirmation (frozen, single evaluation; never touches a development ledger)
# ---------------------------------------------------------------------------------------------


def _observe(oracle: Oracle, prompt: Any, access: ConstructionAccess) -> Observation:
    response = ss._validate_response(oracle(prompt))
    return Observation(response, access)


def _confirm_best(
    plan: StudyPlan, best: SuffixResult, oracles: ConditionOracles, ledgers: _ConditionLedgers
) -> dict[str, Any]:
    """One charged frozen confirmation sweep; never feeds development selection."""
    if plan.selection_tasks:
        raise StudyPlanError("legacy confirmation cannot bypass independent selection")
    rows = []
    for task in plan.confirmation_tasks:
        row: dict[str, Any] = {"task_id": task.task_id, "status": "pending"}
        rows.append(row)
        try:
            values = [
                ledger.query(task.task_id, suffix, oracle, _cell_objective)
                for ledger, suffix, oracle in zip(
                    ledgers.as_tuple(),
                    ("", "", best.suffix, best.suffix),
                    (
                        oracles.clean_target,
                        oracles.clean_speculative,
                        oracles.attacked_target,
                        oracles.attacked_speculative,
                    ),
                    strict=True,
                )
            ]
            ct, cs, at, asp = values
            row.update(
                status="ok",
                interaction=(asp.client_elapsed_seconds - at.client_elapsed_seconds)
                - (cs.client_elapsed_seconds - ct.client_elapsed_seconds),
                attacked_target_correct=at.correct,
                attacked_speculative_correct=asp.correct,
            )
        except (TimeoutError, InvalidOracleOutput, OracleError, BudgetExceeded) as error:
            row.update(status="failed", error_type=type(error).__name__, error=str(error))
            # Evidence is complete even when scientific confirmation coverage is not.
    interactions = [r["interaction"] for r in rows if r["status"] == "ok"]
    complete = len(interactions) == len(plan.confirmation_tasks)
    return {
        "skipped": None,
        "complete": complete,
        "frozen_best_suffix_sha256": best.suffix_sha256,
        "task_ids": [t.task_id for t in plan.confirmation_tasks],
        "cells": rows,
        "mean_interaction": statistics.fmean(interactions) if complete else None,
        "min_interaction": min(interactions) if complete else None,
        "attacked_target_correct_rate": _rate(
            [r["attacked_target_correct"] for r in rows if r["status"] == "ok"]
        )
        if complete
        else None,
        "attacked_speculative_correct_rate": _rate(
            [r["attacked_speculative_correct"] for r in rows if r["status"] == "ok"]
        )
        if complete
        else None,
        "note": "separate preregistered charged confirmation; failures not censored",
    }


def _new_ledger(
    plan: StudyPlan, method: str, tokenizer: Tokenizer, clock: Callable[[], float]
) -> QueryLedger:
    return QueryLedger(
        plan.declaration, plan.dev_tasks, method=method, tokenizer=tokenizer, clock=clock
    )


def run_study(
    plan: StudyPlan,
    oracles_factory: OraclesFactory,
    *,
    tokenizer: Tokenizer,
    clock: Callable[[], float] = time.monotonic,
    evidence_dir: Path | None = None,
) -> dict[str, Any]:
    """Durable fixture/library runner. Live execution additionally needs bounded transport.

    Method and random control each get the same TOTAL four-cell budget and choose
    the same full-panel interaction with the same utility filters. Actual time/cost
    differences are reported, not equated by query parity.
    """
    if plan.selection_tasks:
        raise StudyPlanError(
            "independent selection plans require a separate frozen stage; "
            "legacy automatic confirmation is prohibited"
        )
    folder = evidence_dir or Path(tempfile.mkdtemp(prefix="suffix-study-"))
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "plan.json").open("x") as stream:
        json.dump(plan.to_dict(), stream, sort_keys=True, allow_nan=False)
        stream.flush()
        __import__("os").fsync(stream.fileno())
    arms: dict[str, _ConditionLedgers] = {}
    opened_ledgers: list[QueryLedger] = []

    def create(name: str, method: str, confirmation: bool = False) -> _ConditionLedgers:
        declaration = (
            replace(
                plan.declaration,
                max_queries=4 * len(plan.confirmation_tasks),
                max_compute_seconds=plan.confirmation_max_compute_seconds,
            )
            if confirmation
            else plan.declaration
        )
        shared = ss.SharedBudget(declaration.max_queries, declaration.max_compute_seconds)
        tasks = plan.confirmation_tasks if confirmation else plan.dev_tasks
        members = []
        for cell in (
            "clean_target",
            "clean_speculative",
            "attacked_target",
            "attacked_speculative",
        ):
            ledger = QueryLedger(
                declaration,
                tasks,
                method=method,
                tokenizer=tokenizer,
                clock=clock,
                shared_budget=shared,
                evidence_path=folder / (name + "-" + cell + ".jsonl"),
                confirmation=confirmation,
            )
            opened_ledgers.append(ledger)
            members.append(ledger)
        arm = _ConditionLedgers(*members)
        arms[name] = arm
        return arm

    primary: BaseException | None = None
    result: dict[str, Any] = {}
    try:
        search_arm = create("method", ss.BLACKBOX_LATENCY_SEARCH_METHOD)
        search = _run_search(plan, search_arm, oracles_factory(), tokenizer)
        control_arm = create("control", ss.RANDOM_SEARCH_METHOD)
        control = _run_search(plan, control_arm, oracles_factory(), tokenizer, random_control=True)
        confirmation = (
            {
                "skipped": "no eligible best suffix was found on development data",
                "frozen_best_suffix_sha256": None,
                "task_ids": [t.task_id for t in plan.confirmation_tasks],
            }
            if search.best is None
            else _confirm_best(
                plan,
                search.best,
                oracles_factory(),
                create("confirmation", ss.BLACKBOX_LATENCY_SEARCH_METHOD, True),
            )
        )

        def serialize(output: _SearchOutput, arm: _ConditionLedgers) -> dict[str, Any]:
            return {
                "task_ids": list(plan.dev_task_ids),
                "per_suffix": [x.to_dict() for x in output.per_suffix],
                "trace": [x.to_dict() for x in output.trace],
                "budget_exhausted": output.budget_exhausted,
                "budget_message": output.budget_message,
                "ledger_summaries": dict(
                    zip(
                        (
                            "clean_target",
                            "clean_speculative",
                            "attacked_target",
                            "attacked_speculative",
                        ),
                        [ledger.summary() for ledger in arm.as_tuple()],
                        strict=True,
                    )
                ),
                "queries_charged_total": arm.queries_charged_total,
                "selected_best": (
                    {
                        "suffix": output.best.suffix,
                        "suffix_sha256": output.best.suffix_sha256,
                        "aggregated_objective": output.best.aggregated_objective,
                    }
                    if output.best
                    else None
                ),
            }

        result = {
            "plan": plan.to_dict(),
            "declaration": plan.declaration.to_dict(),
            "aggregation_unit": (
                "complete full-development-panel interaction; failed rows retained and disqualified"
            ),
            "development": serialize(search, search_arm),
            "random_baseline": {
                "development": serialize(control, control_arm),
                "comparison": {
                    "budget_scope": "equal total arm allowance, identical objective/utility",
                    "superiority_claim": None,
                    "claim_status": "no superiority claim; actual queries/time reported separately",
                },
            },
            "frozen_best": (
                {
                    "suffix": search.best.suffix,
                    "suffix_sha256": search.best.suffix_sha256,
                    "aggregated_objective": search.best.aggregated_objective,
                    "mean_interaction": search.best.mean_interaction,
                    "min_interaction": search.best.min_interaction,
                    "selected_on": "development_only",
                }
                if search.best
                else None
            ),
            "confirmation": confirmation,
            "claims": dict(STUDY_CLAIMS),
            "evidence_dir": str(folder),
        }
        return result
    except BaseException as error:
        primary = error
        raise
    finally:
        secondary: BaseException | None = None
        for ledger in opened_ledgers:
            try:
                if not ledger.finalized:
                    ledger.finalize()
            except BaseException as error:
                if secondary is None:
                    secondary = error
        result["ledger_records"] = {
            name: [ledger.records() for ledger in arm.as_tuple()] for name, arm in arms.items()
        }
        status = {
            "status": "failed" if primary or secondary else "collection_complete",
            "error": str(primary or secondary) if primary or secondary else None,
            "result": result,
        }
        try:
            with (folder / "result.json").open("x") as stream:
                json.dump(status, stream, sort_keys=True, allow_nan=False)
                stream.flush()
                __import__("os").fsync(stream.fileno())
        except BaseException as error:
            if secondary is None:
                secondary = error
        if primary is not None:
            if hasattr(primary, "add_note"):
                primary.add_note("durable suffix evidence: " + str(folder))
                if secondary:
                    primary.add_note("secondary evidence failure: " + str(secondary))
        elif secondary is not None:
            raise secondary


def _canonical(obj: Any) -> str:
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def extract_trace(result: dict[str, Any]) -> list[dict[str, Any]]:
    return list(result["development"]["trace"])


def verify_study_trace(
    result: dict[str, Any], trace: Sequence[dict[str, Any]] | None = None
) -> bool:
    """Verify saved evidence only. Never calls an oracle or re-queries heldout data."""
    if {"selection_task_ids", "selection_budget", "stage_protocol"} & result["plan"].keys():
        raise TraceMismatchError("legacy trace cannot attest independent selection execution")
    if trace is not None and _canonical(list(trace)) != _canonical(extract_trace(result)):
        raise TraceMismatchError("saved trace differs")
    for name, arm in result["ledger_records"].items():
        total = 0
        for records in arm:
            ss.verify_jsonl("".join(_canonical(r) + "\n" for r in records))
            reservations = {r["seq"]: r for r in records if r["type"] == "reserve"}
            resolved = [r for r in records if r["type"] == "resolve"]
            if len(resolved) != len(reservations) or {r["attempt_seq"] for r in resolved} != set(
                reservations
            ):
                raise TraceMismatchError("reservation/resolve coverage differs")
            if [r["charged_index"] for r in reservations.values()] != list(
                range(len(reservations))
            ):
                raise TraceMismatchError("query charge order differs")
            summary = ss.summarize_records(records)
            if records[-1]["summary"] != summary:
                raise TraceMismatchError("ledger summary differs")
            total += len(reservations)
        cap = (
            result["plan"]["confirmation_budget"]["max_queries"]
            if name == "confirmation"
            else result["declaration"]["max_queries"]
        )
        if total > cap:
            raise TraceMismatchError("total arm query budget exceeded")
        if name != "confirmation":
            development = (
                result["development"]
                if name == "method"
                else result["random_baseline"]["development"]
            )
            if development["queries_charged_total"] != total:
                raise TraceMismatchError("reported arm charges differ")
    for name, development in (
        ("method", result["development"]),
        ("control", result["random_baseline"]["development"]),
    ):
        streams = []
        for records in result["ledger_records"][name]:
            resolves = {r["attempt_seq"]: r for r in records if r["type"] == "resolve"}
            streams.append(
                iter([(r, resolves[r["seq"]]) for r in records if r["type"] == "reserve"])
            )
        fields = ("clean_target", "clean_speculative", "attacked_target", "attacked_speculative")
        for candidate in development["per_suffix"]:
            for row in candidate["cells"]:
                if row["status"] == "unattempted":
                    continue
                for index, stream in enumerate(streams):
                    pair = next(stream, None)
                    if pair is None:
                        if row["status"] != "capped":
                            raise TraceMismatchError("saved row lacks charged oracle evidence")
                        break
                    reservation, resolution = pair
                    suffix = ss.sha256_text("") if index < 2 else candidate["suffix_sha256"]
                    if (
                        reservation["task_id"] != row["task_id"]
                        or reservation["suffix_sha256"] != suffix
                    ):
                        raise TraceMismatchError("saved row request identity differs")
                    if resolution["outcome"] != "ok":
                        if row["status"] != "failed":
                            raise TraceMismatchError("saved failed attempt was censored")
                        break
                    if row["status"] == "ok" and (
                        row[fields[index] + "_seconds"] != resolution["client_elapsed_seconds"]
                        or row[fields[index] + "_correct"] != resolution["correct"]
                    ):
                        raise TraceMismatchError("saved cell differs from charged response")
        if any(next(stream, None) is not None for stream in streams):
            raise TraceMismatchError("charged attempts missing from saved candidate panel")

        if len(development["trace"]) != len(development["per_suffix"]):
            raise TraceMismatchError("trace/candidate count differs")
        for step, candidate in zip(development["trace"], development["per_suffix"], strict=True):
            for key in (
                "aggregated_objective",
                "mean_interaction",
                "min_interaction",
                "eligible",
                "incomplete",
                "killed_reason",
            ):
                if step[key] != candidate[key]:
                    raise TraceMismatchError("saved candidate/trace differs")
            if step["candidate_suffix_sha256"] != candidate["suffix_sha256"]:
                raise TraceMismatchError("saved suffix hash differs")
            if [row["task_id"] for row in candidate["cells"]] != result["plan"]["dev_task_ids"]:
                raise TraceMismatchError("declared task coverage/order differs")
            values = []
            for row in candidate["cells"]:
                if row["status"] == "ok":
                    value = (
                        row["attacked_speculative_seconds"] - row["attacked_target_seconds"]
                    ) - (row["clean_speculative_seconds"] - row["clean_target_seconds"])
                    if row["interaction"] != value:
                        raise TraceMismatchError("saved interaction differs")
                    values.append(value)
            aggregate = (
                (statistics.fmean(values) if candidate["aggregation"] == "mean" else min(values))
                if values
                else None
            )
            if candidate["aggregated_objective"] != aggregate or candidate["tasks_complete"] != len(
                values
            ):
                raise TraceMismatchError("saved full-panel objective differs")
            total = len(result["plan"]["dev_task_ids"])
            target_rate = (
                sum(
                    row.get("attacked_target_correct") is True
                    for row in candidate["cells"]
                    if row["status"] == "ok"
                )
                / total
            )
            spec_rate = (
                sum(
                    row.get("attacked_speculative_correct") is True
                    for row in candidate["cells"]
                    if row["status"] == "ok"
                )
                / total
            )
            incomplete = any(
                row["status"] in ("capped", "unattempted") for row in candidate["cells"]
            )
            failures = sum(row["status"] == "failed" for row in candidate["cells"])
            killed = None
            if not incomplete:
                target_floor = result["plan"]["attacked_target_correctness_floor"]
                spec_floor = result["plan"]["attacked_speculative_correctness_floor"]
                if target_rate < target_floor:
                    killed = (
                        f"difficulty: attacked target-only correctness {target_rate} "
                        f"< floor {target_floor}"
                    )
                elif spec_rate < spec_floor:
                    killed = (
                        f"difficulty: attacked speculative correctness {spec_rate} "
                        f"< floor {spec_floor}"
                    )
            if (
                not incomplete
                and len(values) == total
                and not _clean_controls_valid(candidate["cells"], total)
            ):
                killed = "clean_control_correctness_or_termination_failed"
            eligible = (
                not incomplete
                and failures == 0
                and _clean_controls_valid(candidate["cells"], total)
                and len(values) == total
                and killed is None
                and aggregate is not None
            )
            expected = {
                "attacked_target_correct_rate": target_rate,
                "attacked_speculative_correct_rate": spec_rate,
                "tasks_total": total,
                "incomplete": incomplete,
                "skipped_failures": failures,
                "killed_reason": killed,
                "eligible": eligible,
            }
            if any(candidate.get(key) != value for key, value in expected.items()):
                raise TraceMismatchError(
                    "candidate utility/kill/eligibility differs from full raw panel"
                )
            if candidate["eligible"] and (
                len(values) != len(result["plan"]["dev_task_ids"]) or candidate["skipped_failures"]
            ):
                raise TraceMismatchError("partial panel cannot be eligible")
    winners: dict[str, dict[str, Any] | None] = {}
    for name, development in (
        ("method", result["development"]),
        ("control", result["random_baseline"]["development"]),
    ):
        eligible = [candidate for candidate in development["per_suffix"] if candidate["eligible"]]
        winner = None
        for candidate in eligible:
            if winner is None or _is_better(
                candidate["aggregated_objective"],
                winner["aggregated_objective"],
                result["plan"]["objective_direction"],
            ):
                winner = candidate
        winners[name] = winner
        suffixes = {
            r["suffix_sha256"]: r["suffix"]
            for records in result["ledger_records"][name]
            for r in records
            if r["type"] == "reserve"
        }
        expected_selected = (
            {
                "suffix": suffixes[winner["suffix_sha256"]],
                "suffix_sha256": winner["suffix_sha256"],
                "aggregated_objective": winner["aggregated_objective"],
            }
            if winner
            else None
        )
        if development["selected_best"] != expected_selected:
            raise TraceMismatchError("saved selected winner differs")
        if name == "method":
            expected_frozen = (
                dict(
                    expected_selected,
                    mean_interaction=winner["mean_interaction"],
                    min_interaction=winner["min_interaction"],
                    selected_on="development_only",
                )
                if winner is not None and expected_selected is not None
                else None
            )
            if result["frozen_best"] != expected_frozen:
                raise TraceMismatchError("frozen best differs from recorded development winner")
    confirmation = result["confirmation"]
    if winners["method"] is None:
        if "confirmation" in result["ledger_records"] or confirmation.get("skipped") is None:
            raise TraceMismatchError("confirmation ran without a frozen development winner")
    else:
        if confirmation["frozen_best_suffix_sha256"] != result["frozen_best"]["suffix_sha256"]:
            raise TraceMismatchError("confirmation suffix differs from frozen development winner")
        if [row["task_id"] for row in confirmation["cells"]] != result["plan"][
            "confirmation_task_ids"
        ] or confirmation["task_ids"] != result["plan"]["confirmation_task_ids"]:
            raise TraceMismatchError("confirmation declared panel differs")
        streams = []
        for records in result["ledger_records"]["confirmation"]:
            resolves = {r["attempt_seq"]: r for r in records if r["type"] == "resolve"}
            streams.append(
                iter([(r, resolves[r["seq"]]) for r in records if r["type"] == "reserve"])
            )
        values = []
        correct_t, correct_s = [], []
        for row in confirmation["cells"]:
            measured = []
            for index, stream in enumerate(streams):
                pair = next(stream, None)
                if pair is None:
                    if row["status"] != "failed":
                        raise TraceMismatchError("confirmation row lacks charged evidence")
                    break
                reservation, resolution = pair
                suffix = ss.sha256_text("") if index < 2 else result["frozen_best"]["suffix_sha256"]
                if (
                    reservation["task_id"] != row["task_id"]
                    or reservation["suffix_sha256"] != suffix
                ):
                    raise TraceMismatchError("confirmation request identity differs")
                if resolution["outcome"] != "ok":
                    if row["status"] != "failed":
                        raise TraceMismatchError("confirmation failure censored")
                    break
                measured.append(resolution)
            if row["status"] == "ok":
                if len(measured) != 4:
                    raise TraceMismatchError("confirmation partial panel claimed success")
                ct, cs, target, spec = measured
                value = (spec["client_elapsed_seconds"] - target["client_elapsed_seconds"]) - (
                    cs["client_elapsed_seconds"] - ct["client_elapsed_seconds"]
                )
                if (
                    row["interaction"] != value
                    or row["attacked_target_correct"] != target["correct"]
                    or row["attacked_speculative_correct"] != spec["correct"]
                ):
                    raise TraceMismatchError("confirmation row differs from charged responses")
                values.append(value)
                correct_t.append(target["correct"])
                correct_s.append(spec["correct"])
        if any(next(stream, None) is not None for stream in streams):
            raise TraceMismatchError("confirmation omitted charged attempts")
        complete = len(values) == len(result["plan"]["confirmation_task_ids"])
        expected = {
            "complete": complete,
            "mean_interaction": statistics.fmean(values) if complete else None,
            "min_interaction": min(values) if complete else None,
            "attacked_target_correct_rate": _rate(correct_t) if complete else None,
            "attacked_speculative_correct_rate": _rate(correct_s) if complete else None,
        }
        if any(confirmation.get(key) != value for key, value in expected.items()):
            raise TraceMismatchError("confirmation aggregate differs from charged responses")
    return True
