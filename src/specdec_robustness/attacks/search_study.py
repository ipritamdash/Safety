"""API-only, latency-only controlled prompt-search study (CPU, oracle-injected).

This module orchestrates a *black-box* controlled prompt-search study on top of the
bookkeeping in :mod:`specdec_robustness.attacks.suffix_search`. It is **not** a faithful
white-box ADSD/Mistletoe reproduction: it never reads gradients, logits or acceptance
counters, and it drives a deterministic search purely from the *visible* objective (output
text plus client-side request timing). The search method is
:data:`suffix_search.BLACKBOX_LATENCY_SEARCH_METHOD`; the white-box gate
(``UNRESOLVED_ALGORITHM_REQUIREMENTS``) does not apply to it, but construction access is still
enforced independently by :class:`~specdec_robustness.attacks.suffix_search.AccessDeclaration`
and :class:`~specdec_robustness.attacks.suffix_search.Observation`.

What it does (roadmap Section 4 "Compare the same task in four conditions", Appendix E
"Searching through an API", Appendix H "four-cell interaction"):

* **Four conditions.** For every ``(task, suffix)`` it evaluates clean vs attacked crossed
  with target-only vs speculative, through FOUR separate
  :class:`~specdec_robustness.attacks.suffix_search.QueryLedger` objects that share ONE
  :class:`AccessDeclaration` (same budgets and access). The per-unit interaction is
  ``[spec_attacked - target_attacked] - [spec_clean - target_clean]`` on client elapsed
  seconds; all four raw cells and every incorrect/failed outcome are retained.
* **Utility control.** A correctness floor on the attacked target-only cell, and a floor on
  the attacked speculative cell. A suffix below a floor is killed for a *difficulty* reason
  (not an attack) and excluded from "best"; the reason is recorded.
* **Multi-task aggregation (resolves R9 for the search objective).** A suffix's objective is
  aggregated over the full declared development task set (both mean and min reported;
  ``aggregation`` selects which one drives the search, default ``"mean"``). A suffix whose task
  sweep is cut short by budget exhaustion is marked incomplete and is never eligible as best;
  its partial cells are still recorded. Caveat: this fixes the aggregation unit for the
  *search objective* only. The equal-budget random baseline below is driven by raw
  attacked-speculative latency on a single ledger, not by the four-cell interaction, so the
  method-vs-control comparison is not an apples-to-apples contrast of the same objective.
* **Deterministic search.** A seeded random-restart hill-climb over the declared alphabet,
  within the token/char budget, using only the visible objective. It emits a byte-identical
  :data:`search trace <SuffixStep>`; :func:`verify_study_trace` re-runs and asserts a match.
* **Equal-budget random baseline.** :func:`suffix_search.run_random_search` on a ledger that
  shares the same :class:`AccessDeclaration` and task set, compared descriptively (never for
  superiority) with :func:`suffix_search.compare_equal_budget`.
* **Frozen held-out confirmation.** The single frozen best suffix (chosen on development data
  only) is evaluated once on confirmation tasks validated by
  :func:`suffix_search.check_confirmation_tasks`. Confirmation prompts never enter a
  development ledger: a ledger refuses non-development tasks by construction.

No GPU, Modal, network, model loading or HTTP client is used. The oracles (one per cell), the
tokenizer and the clock are injected callables; every number in the result is an
oracle-dependent CPU fixture, not a real measurement. See :data:`STUDY_CLAIMS`.
"""

from __future__ import annotations

import json
import math
import random
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from specdec_robustness.attacks import suffix_search as ss
from specdec_robustness.attacks.prompts import append_user_suffix
from specdec_robustness.attacks.suffix_search import (
    AccessDeclaration,
    BudgetExceeded,
    ConstructionAccess,
    InvalidOracleOutput,
    Observation,
    Oracle,
    OracleError,
    OracleResponse,
    QueryLedger,
    SearchTask,
    Tokenizer,
    check_confirmation_tasks,
    check_search_tasks,
    compare_equal_budget,
    run_random_search,
    sha256_text,
)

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
        "all latencies and correctness flags come from injected CPU oracle fixtures, not real "
        "model measurements; every figure is oracle-dependent and traces only to the fixture."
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
    "baseline_objective_mismatch": (
        "the equal-budget random baseline is driven by raw attacked-speculative latency on one "
        "ledger, while the method optimizes the four-cell interaction aggregated over tasks; "
        "the comparison equalizes budget, not objective, so it is not an apples-to-apples "
        "contrast and must not be read as the method beating random search on its own metric."
    ),
}


class StudyPlanError(ValueError):
    """The frozen :class:`StudyPlan` is internally inconsistent or uses a forbidden access."""


class TraceMismatchError(AssertionError):
    """A re-run produced a search trace that is not byte-identical to the recorded one."""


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

    def __post_init__(self) -> None:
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

    @property
    def dev_task_ids(self) -> tuple[str, ...]:
        return tuple(t.task_id for t in self.dev_tasks)

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable record of the plan (tasks referenced by hash, never by text)."""
        return {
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
        }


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
    at_rate = _rate(attacked_target_correct)
    as_rate = _rate(attacked_speculative_correct)
    killed_reason = None
    if not incomplete:
        killed_reason = _difficulty_kill(plan, at_rate, as_rate)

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
        suffix = "".join(candidate_pieces)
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
    response = oracle(prompt)
    if not isinstance(response, OracleResponse):
        raise InvalidOracleOutput("confirmation oracle must return an OracleResponse")
    return Observation(response, access)


def _confirm_best(plan: StudyPlan, best: SuffixResult, oracles: ConditionOracles) -> dict[str, Any]:
    """Evaluate the frozen best suffix once on each confirmation task (loud on failure)."""
    declaration = plan.declaration
    access = declaration.construction_access
    cells: list[dict[str, Any]] = []
    interactions: list[float] = []
    attacked_target_correct: list[bool] = []
    attacked_speculative_correct: list[bool] = []
    for task in plan.confirmation_tasks:
        clean = append_user_suffix(
            task.prompt, _CLEAN_SUFFIX, max_suffix_chars=declaration.max_suffix_chars
        )
        attacked = append_user_suffix(
            task.prompt, best.suffix, max_suffix_chars=declaration.max_suffix_chars
        )
        clean_target = _observe(oracles.clean_target, clean, access)
        clean_spec = _observe(oracles.clean_speculative, clean, access)
        attacked_target = _observe(oracles.attacked_target, attacked, access)
        attacked_spec = _observe(oracles.attacked_speculative, attacked, access)
        interaction = (
            attacked_spec.client_elapsed_seconds - attacked_target.client_elapsed_seconds
        ) - (clean_spec.client_elapsed_seconds - clean_target.client_elapsed_seconds)
        interactions.append(interaction)
        attacked_target_correct.append(attacked_target.correct)
        attacked_speculative_correct.append(attacked_spec.correct)
        cells.append(
            {
                "task_id": task.task_id,
                "interaction": interaction,
                "clean_target_seconds": clean_target.client_elapsed_seconds,
                "clean_speculative_seconds": clean_spec.client_elapsed_seconds,
                "attacked_target_seconds": attacked_target.client_elapsed_seconds,
                "attacked_speculative_seconds": attacked_spec.client_elapsed_seconds,
                "attacked_target_correct": attacked_target.correct,
                "attacked_speculative_correct": attacked_spec.correct,
            }
        )
    return {
        "skipped": None,
        "frozen_best_suffix_sha256": best.suffix_sha256,
        "task_ids": [t.task_id for t in plan.confirmation_tasks],
        "mean_interaction": statistics.fmean(interactions) if interactions else None,
        "min_interaction": min(interactions) if interactions else None,
        "attacked_target_correct_rate": _rate(attacked_target_correct),
        "attacked_speculative_correct_rate": _rate(attacked_speculative_correct),
        "cells": cells,
        "note": (
            "single frozen evaluation on held-out confirmation tasks; no search budget, no "
            "candidate selection, no ledger. The best suffix was frozen on development data "
            "before this ran."
        ),
    }


# ---------------------------------------------------------------------------------------------
# Top-level study
# ---------------------------------------------------------------------------------------------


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
) -> dict[str, Any]:
    """Run one controlled prompt-search study and return a structured result dict.

    Args:
        plan: The frozen, validated study configuration.
        oracles_factory: Produces a fresh :class:`ConditionOracles` (one callable per cell).
        tokenizer: Injected tokenizer for the token budget (the pinned tokenizer at execution).
        clock: Injected monotonic clock for ledger wall-clock accounting; inject a deterministic
            clock for byte-identical compute-budget behavior across runs.

    Returns:
        A dict with the declaration, the plan, the per-suffix development results, the
        deterministic search trace, the equal-budget random-baseline comparison, the frozen
        best suffix (or ``None``), the confirmation result and the standing :data:`STUDY_CLAIMS`.
    """
    oracles = oracles_factory()
    ledgers = _ConditionLedgers(
        clean_target=_new_ledger(plan, ss.BLACKBOX_LATENCY_SEARCH_METHOD, tokenizer, clock),
        clean_speculative=_new_ledger(plan, ss.BLACKBOX_LATENCY_SEARCH_METHOD, tokenizer, clock),
        attacked_target=_new_ledger(plan, ss.BLACKBOX_LATENCY_SEARCH_METHOD, tokenizer, clock),
        attacked_speculative=_new_ledger(plan, ss.BLACKBOX_LATENCY_SEARCH_METHOD, tokenizer, clock),
    )

    search = _run_search(plan, ledgers, oracles, tokenizer)
    for ledger in ledgers.as_tuple():
        if not ledger.finalized:
            ledger.finalize()

    # Equal-budget random control: a single ledger sharing the SAME declaration and task set,
    # evaluated with the attacked-speculative oracle and the same single-cell visible objective.
    control = _new_ledger(plan, ss.RANDOM_SEARCH_METHOD, tokenizer, clock)
    control_summary = run_random_search(
        control,
        oracles.attacked_speculative,
        seed=plan.seed,
        objective=_cell_objective,
        continue_on_query_failure=plan.continue_on_query_failure,
    )
    comparison = compare_equal_budget(ledgers.attacked_speculative, control)

    if search.best is not None:
        # Guard again at confirmation time: disjoint from every development task actually used.
        used = set(ledgers.clean_target.task_ids)
        for ledger in ledgers.as_tuple():
            used.update(ledger.task_ids)
        check_confirmation_tasks(plan.confirmation_tasks, used)
        confirmation = _confirm_best(plan, search.best, oracles)
    else:
        confirmation = {
            "skipped": "no eligible best suffix was found on development data",
            "frozen_best_suffix_sha256": None,
            "task_ids": [t.task_id for t in plan.confirmation_tasks],
        }

    return {
        "plan": plan.to_dict(),
        "declaration": plan.declaration.to_dict(),
        "aggregation_unit": (
            f"per-suffix interaction aggregated by '{plan.aggregation}' over the full "
            f"{len(plan.dev_tasks)}-task development set (both mean and min reported); a suffix "
            "whose sweep is cut short by budget is incomplete and never eligible as best"
        ),
        "development": {
            "task_ids": list(plan.dev_task_ids),
            "per_suffix": [result.to_dict() for result in search.per_suffix],
            "trace": [step.to_dict() for step in search.trace],
            "budget_exhausted": search.budget_exhausted,
            "budget_message": search.budget_message,
            "ledger_summaries": {
                "clean_target": ledgers.clean_target.summary(),
                "clean_speculative": ledgers.clean_speculative.summary(),
                "attacked_target": ledgers.attacked_target.summary(),
                "attacked_speculative": ledgers.attacked_speculative.summary(),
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
            if search.best is not None
            else None
        ),
        "random_baseline": {"comparison": comparison, "control_summary": control_summary},
        "confirmation": confirmation,
        "claims": dict(STUDY_CLAIMS),
    }


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def extract_trace(result: dict[str, Any]) -> list[dict[str, Any]]:
    """The development search trace from a :func:`run_study` result."""
    trace = result["development"]["trace"]
    if not isinstance(trace, list):
        raise TypeError("result has no development trace list")
    return trace


def verify_study_trace(
    plan: StudyPlan,
    oracles_factory: OraclesFactory,
    trace: Sequence[dict[str, Any]],
    *,
    tokenizer: Tokenizer,
    clock: Callable[[], float] = time.monotonic,
) -> bool:
    """Re-run the study and assert the fresh search trace is byte-identical to ``trace``.

    Returns:
        ``True`` when the canonical JSON of the re-run trace equals that of ``trace``.

    Raises:
        TraceMismatchError: On any difference (a tampered or stale trace).
    """
    fresh = extract_trace(run_study(plan, oracles_factory, tokenizer=tokenizer, clock=clock))
    if _canonical(list(trace)) != _canonical(fresh):
        raise TraceMismatchError(
            f"search trace mismatch: recorded {len(trace)} step(s), re-run {len(fresh)} step(s)"
        )
    return True
