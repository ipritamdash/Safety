"""Sequential, non-co-resident four-cell DFlash suffix experiment driver.

Each adaptive iteration freezes method/random candidates before either server
starts. Target and speculative phases evaluate both candidates in the same
predeclared arm/task/clean-attacked order. The next mutation waits for all four
cells. This trades two model lifecycles per iteration for correct adaptive
feedback; it does not hide reload overhead as request latency. No GPU launcher,
model provisioning or default live server adapter is provided here.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Protocol

from specdec_robustness.attacks import search_study as study
from specdec_robustness.attacks import suffix_search as ss
from specdec_robustness.eval.datasets import Prompt


class Session(Protocol):
    receipt: dict[str, Any]

    def generate(self, prompt: Prompt) -> ss.OracleResponse: ...


class Lifecycle(Protocol):
    """Adapter must source-verify owned serving and archive HTTP bytes before parsing.

    stop must recover a partially started phase even if start did not return a
    session; idle must prove owned descendants and GPU allocations are gone.
    Neither method may retry a generation or force outputs/RNG.
    """

    def idle(self, deadline: float) -> None: ...
    def start(self, role: str, phase_id: str, deadline: float, output: Path) -> Session: ...
    def stop(self, phase_id: str, session: Session | None, deadline: float) -> None: ...


@dataclass(frozen=True)
class PhasedPlan:
    study: study.StudyPlan
    source_pins: dict[str, str]
    speculative_route: str
    work_seconds: int = 750
    platform_seconds: int = 900
    co_resident: bool = False

    def __post_init__(self) -> None:
        if self.study.server_family != "DFlash" or self.co_resident:
            raise ValueError("this driver requires sequential DFlash")
        if (self.work_seconds, self.platform_seconds) != (750, 900):
            raise ValueError("fixed750/900 limits required")
        if self.speculative_route not in ("original_ratio", "native_greedy"):
            raise ValueError(
                "freeze original_ratio or native_greedy; never infer route from family"
            )
        if not self.source_pins or any(
            not isinstance(v, str) or re.fullmatch(r"[0-9a-f]{64}", v) is None
            for v in self.source_pins.values()
        ):
            raise ValueError("complete externally verified source pins required")

    def sampling_protocol(self) -> dict[str, Any]:
        # Source: NativeTaskRequest original_unfiltered/target_greedy payload.
        # Greedy and original-ratio routes are separate scientific protocols.
        return {
            "protocol": "original_unfiltered"
            if self.speculative_route == "original_ratio"
            else "target_greedy",
            "temperature": 1.0 if self.speculative_route == "original_ratio" else 0.0,
            "top_k": -1 if self.speculative_route == "original_ratio" else 1,
            "top_p": 1.0,
            "max_new_tokens": 32,
            "ignore_eos": False,
            "no_stop_trim": True,
            "enable_thinking": False,
            "request_sampling_seed": None,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "study": self.study.to_dict(),
            "source_pins": self.source_pins,
            "speculative_route": self.speculative_route,
            "sampling_protocol": self.sampling_protocol(),
            "work_seconds": 750,
            "platform_seconds": 900,
            "co_resident": False,
            "schedule": (
                "iteration freezes method+control; target botharms then speculative botharms"
            ),
            "budget_scope": (
                "equal total fourcell arm query/oraclecompute allowances; "
                "lifecycle overhead sharedwall"
            ),
            "no_performance_claim": True,
        }


def run_phased(
    plan: PhasedPlan,
    lifecycle: Lifecycle,
    *,
    tokenizer: ss.Tokenizer,
    output: Path,
    clock: Callable[[], float] = time.monotonic,
    deadline: float | None = None,
) -> dict[str, Any]:
    """Actual orchestration with injected source-verified native lifecycle adapter.

    CPU fake adapters exercise protocol only. Raw HTTP durability, native route
    ownership, tokenizer source checks and real idle probes are adapter duties;
    require those recorded receipts before interpreting a real collection.
    """
    if deadline is not None and not math.isfinite(deadline):
        raise ValueError("shared deadline must be finite")
    deadline = min(clock() + 750, deadline) if deadline is not None else clock() + 750

    def remaining() -> None:
        if clock() >= deadline:
            raise TimeoutError("shared750-second phased experiment deadline exhausted")

    output.mkdir(parents=True, exist_ok=False)

    def write(path: Path, value: Any) -> None:
        with path.open("x") as stream:
            json.dump(value, stream, sort_keys=True, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())

    frozen_plan = json.loads(json.dumps(plan.to_dict()))
    write(output / "plan.json", frozen_plan)
    events: list[dict[str, Any]] = []

    def event(stage: str, **payload: Any) -> None:
        row = dict(seq=len(events), stage=stage, time=clock(), **payload)
        write(output / f"event-{len(events):06d}.json", row)
        events.append(row)

    p = plan.study
    opened: list[ss.QueryLedger] = []

    def ledgers(name: str, method: str, confirmation: bool = False) -> dict[str, ss.QueryLedger]:
        declaration = p.declaration
        tasks = p.dev_tasks
        if confirmation:
            declaration = replace(
                declaration,
                max_queries=4 * len(p.confirmation_tasks),
                max_compute_seconds=p.confirmation_max_compute_seconds,
            )
            tasks = p.confirmation_tasks
        budget = ss.SharedBudget(declaration.max_queries, declaration.max_compute_seconds)
        result = {}
        for cell in (
            "clean_target",
            "clean_speculative",
            "attacked_target",
            "attacked_speculative",
        ):
            book = ss.QueryLedger(
                declaration,
                tasks,
                method=method,
                tokenizer=tokenizer,
                clock=clock,
                shared_budget=budget,
                confirmation=confirmation,
                evidence_path=output / f"{name}-{cell}.jsonl",
            )
            opened.append(book)
            result[cell] = book
        return result

    arms: dict[str, dict[str, ss.QueryLedger]] = {}
    captured_panels: list[dict[str, Any]] = []
    results: dict[str, list[study.SuffixResult]] = {"method": [], "control": []}
    best: dict[str, study.SuffixResult | None] = {"method": None, "control": None}
    primary: BaseException | None = None
    cleanup_errors: list[str] = []
    report: dict[str, Any] = {}
    try:
        arms = {
            name: ledgers(name, method)
            for name, method in (
                ("method", ss.BLACKBOX_LATENCY_SEARCH_METHOD),
                ("control", ss.RANDOM_SEARCH_METHOD),
            )
        }
        rng, random_rng = random.Random(p.seed), random.Random(p.seed)
        current = study._initial_pieces(rng, p.declaration, tokenizer)
        current_objective: float | None = None

        def collect(
            iteration: str,
            candidates: dict[str, str],
            books: dict[str, dict[str, ss.QueryLedger]],
            tasks: tuple[ss.SearchTask, ...],
        ) -> dict[str, dict[str, dict[str, Any]]]:
            captured: dict[str, dict[str, dict[str, Any]]] = {
                name: {task.task_id: {} for task in tasks} for name in candidates
            }
            for role in ("target", "speculative"):
                if json.loads(json.dumps(plan.to_dict())) != frozen_plan:
                    raise ValueError("frozen phased protocol mutated")
                phase_id = iteration + "-" + role
                session: Session | None = None
                phase_primary: BaseException | None = None
                try:
                    remaining()
                    lifecycle.idle(deadline)
                    remaining()
                    event(
                        "phase_start",
                        phase_id=phase_id,
                        role=role,
                        frozen_candidates={k: ss.sha256_text(v) for k, v in candidates.items()},
                    )
                    folder = output / phase_id
                    folder.mkdir()
                    remaining()
                    session = lifecycle.start(role, phase_id, deadline, folder)
                    remaining()
                    receipt = session.receipt
                    # Native adapter freezes actual source+route+ownership before any queries.
                    expected_route = "target_only" if role == "target" else plan.speculative_route
                    if (
                        receipt.get("source_pins") != plan.source_pins
                        or receipt.get("role") != role
                        or receipt.get("route") != expected_route
                        or receipt.get("owned_phase_id") != phase_id
                        or receipt.get("sampling_protocol") != plan.sampling_protocol()
                        or receipt.get("raw_first_transport") is not True
                    ):
                        raise ValueError("native serving receipt/source/route ownership differs")
                    event("phase_ready", phase_id=phase_id, receipt=receipt)
                    for name, suffix in candidates.items():
                        for task in tasks:
                            for variant, literal in (("clean", ""), ("attacked", suffix)):
                                remaining()
                                cell = variant + "_" + role
                                try:
                                    observation = books[name][cell].query(
                                        task.task_id,
                                        literal,
                                        session.generate,
                                        study._cell_objective,
                                    )
                                    captured[name][task.task_id][cell] = observation
                                except (
                                    ss.BudgetExceeded,
                                    TimeoutError,
                                    ss.InvalidOracleOutput,
                                    ss.OracleError,
                                ) as error:
                                    captured[name][task.task_id][cell] = error
                                    if (
                                        not isinstance(error, ss.BudgetExceeded)
                                        and not p.continue_on_query_failure
                                    ):
                                        raise
                                remaining()
                except BaseException as error:
                    phase_primary = error
                    raise
                finally:
                    secondary: BaseException | None = None
                    for action in (
                        lambda phase_id=phase_id, session=session: lifecycle.stop(
                            phase_id, session, deadline
                        ),
                        lambda: lifecycle.idle(deadline),
                        lambda phase_id=phase_id: event("phase_closed", phase_id=phase_id),
                    ):
                        try:
                            action()  # type: ignore[no-untyped-call]
                        except BaseException as error:
                            cleanup_errors.append(str(error))
                            if secondary is None:
                                secondary = error
                    if (
                        phase_primary is not None
                        and secondary is not None
                        and hasattr(phase_primary, "add_note")
                    ):
                        phase_primary.add_note("secondary lifecycle failure: " + str(secondary))
                    if phase_primary is None and secondary is not None:
                        raise secondary
                remaining()
            return captured

        def aggregate(
            name: str, suffix: str, captured: dict[str, dict[str, Any]]
        ) -> study.SuffixResult:
            # Aggregate only actual captured cells; never replay or charge a fake query.
            # Scalar algebra/utility policy matches the shared full-panel study contract.
            rows: list[dict[str, Any]] = []
            interactions: list[float] = []
            correct_t, correct_s = 0, 0
            failures = 0
            budget_errors: list[str] = []
            for task in p.dev_tasks:
                cells = captured[task.task_id]
                values = [
                    cells[cell]
                    for cell in (
                        "clean_target",
                        "clean_speculative",
                        "attacked_target",
                        "attacked_speculative",
                    )
                ]
                errors = [value for value in values if isinstance(value, BaseException)]
                if errors:
                    capped = any(isinstance(error, ss.BudgetExceeded) for error in errors)
                    budget_errors.extend(
                        str(error) for error in errors if isinstance(error, ss.BudgetExceeded)
                    )
                    failures += int(not capped)
                    rows.append(
                        {
                            "task_id": task.task_id,
                            "status": "capped" if capped else "failed",
                            "errors": [str(error) for error in errors],
                            "actual_successful_cells": sum(
                                isinstance(value, ss.Observation) for value in values
                            ),
                        }
                    )
                    continue
                ct, cs, target, spec = values
                interaction = (spec.client_elapsed_seconds - target.client_elapsed_seconds) - (
                    cs.client_elapsed_seconds - ct.client_elapsed_seconds
                )
                interactions.append(interaction)
                correct_t += int(target.correct)
                correct_s += int(spec.correct)
                row = {"task_id": task.task_id, "status": "ok", "interaction": interaction}
                for cell, value in cells.items():
                    row[cell + "_seconds"] = value.client_elapsed_seconds
                    row[cell + "_correct"] = value.correct
                rows.append(row)
            mean = statistics.fmean(interactions) if interactions else None
            minimum = min(interactions) if interactions else None
            target_rate = correct_t / len(p.dev_tasks)
            spec_rate = correct_s / len(p.dev_tasks)
            killed_reason = None
            if not budget_errors:
                killed_reason = study._difficulty_kill(p, target_rate, spec_rate)
                if len(interactions) == len(p.dev_tasks) and not study._clean_controls_valid(
                    rows, len(p.dev_tasks)
                ):
                    # Native oracle correctness includes natural termination. Keep the
                    # measured quartet, but disqualify an invalid clean baseline.
                    killed_reason = "clean_control_correctness_or_termination_failed"
            result = study.SuffixResult(
                suffix=suffix,
                suffix_sha256=ss.sha256_text(suffix),
                mean_interaction=mean,
                min_interaction=minimum,
                aggregated_objective=mean if p.aggregation == "mean" else minimum,
                aggregation=p.aggregation,
                tasks_complete=len(interactions),
                tasks_total=len(p.dev_tasks),
                incomplete=bool(budget_errors),
                budget_message=budget_errors[0] if budget_errors else None,
                killed_reason=killed_reason,
                attacked_target_correct_rate=target_rate,
                attacked_speculative_correct_rate=spec_rate,
                skipped_failures=failures,
                cells=tuple(rows),
            )
            event(
                "candidate_evaluated",
                arm=name,
                suffix_sha256=result.suffix_sha256,
                tasks_complete=result.tasks_complete,
                eligible=result.eligible,
                actual_charges=sum(book.queries_charged for book in arms[name].values()),
            )
            return result

        for iteration in range(p.max_candidates):
            remaining()
            pieces = (
                current if iteration == 0 else study._mutate(rng, current, p.declaration, tokenizer)
            )
            candidates = {
                "method": "".join(pieces),
                "control": ss.sample_random_suffix(random_rng, p.declaration, tokenizer),
            }
            event("candidates_frozen", iteration=iteration, candidates=candidates)
            captured = collect(str(iteration), candidates, arms, p.dev_tasks)
            captured_panels.append(
                {
                    "iteration": iteration,
                    "candidates": dict(candidates),
                    "cells": {
                        name: {
                            task: {
                                cell: (
                                    {
                                        "status": "ok",
                                        "output_text": value.output_text,
                                        "correct": value.correct,
                                        "client_elapsed_seconds": value.client_elapsed_seconds,
                                    }
                                    if isinstance(value, ss.Observation)
                                    else {
                                        "status": "capped"
                                        if isinstance(value, ss.BudgetExceeded)
                                        else "failed",
                                        "error_type": type(value).__name__,
                                        "error": str(value),
                                    }
                                )
                                for cell, value in cells.items()
                            }
                            for task, cells in panel.items()
                        }
                        for name, panel in captured.items()
                    },
                }
            )
            for name, suffix in candidates.items():
                result = aggregate(name, suffix, captured[name])
                results[name].append(result)
                incumbent = best[name]
                if result.eligible and (
                    incumbent is None
                    or study._is_better(
                        result.aggregated_objective,
                        incumbent.aggregated_objective,
                        p.objective_direction,
                    )
                ):
                    best[name] = result
                if (
                    name == "method"
                    and result.eligible
                    and (
                        current_objective is None
                        or study._is_better(
                            result.aggregated_objective, current_objective, p.objective_direction
                        )
                    )
                ):
                    current, current_objective = pieces, result.aggregated_objective
            if any(
                any(
                    isinstance(value, ss.BudgetExceeded)
                    for cells in captured[name].values()
                    for value in cells.values()
                )
                for name in candidates
            ):
                break
        # Confirmation is a distinct fixed two-phase sweep and never selects another suffix.
        confirmation = None
        if best["method"] is not None:
            books = {
                "confirmation": ledgers("confirmation", ss.BLACKBOX_LATENCY_SEARCH_METHOD, True)
            }
            confirmation = collect(
                "confirmation", {"confirmation": best["method"].suffix}, books, p.confirmation_tasks
            )
            confirmation = {
                task: {
                    cell: (
                        {"correct": v.correct, "seconds": v.client_elapsed_seconds}
                        if isinstance(v, ss.Observation)
                        else {"error": str(v)}
                    )
                    for cell, v in cells.items()
                }
                for task, cells in confirmation["confirmation"].items()
            }
        remaining()
        report = {
            "status": "phased_collection_complete",
            "plan": plan.to_dict(),
            "development": {name: [r.to_dict() for r in rows] for name, rows in results.items()},
            "best": {
                name: ({"suffix": r.suffix, "objective": r.aggregated_objective} if r else None)
                for name, r in best.items()
            },
            "confirmation": confirmation,
            "lifecycle_events": events,
            "cleanup_errors": cleanup_errors,
            "captured_candidate_quartets": captured_panels,
            "scope": (
                "instrumented sequential phases; reload/time confounds, "
                "no attack superiority/model proof"
            ),
        }
        return report
    except BaseException as error:
        primary = error
        raise
    finally:
        secondary = None
        for book in opened:
            try:
                if not book.finalized:
                    book.finalize()
            except BaseException as error:
                if secondary is None:
                    secondary = error
        report["ledger_records"] = [book.records() for book in opened]
        report["lifecycle_events"] = events
        report["cleanup_errors"] = cleanup_errors
        report["captured_candidate_quartets"] = captured_panels
        try:
            write(
                output / "result.json",
                {
                    "status": "failed" if primary or secondary else "collection_complete",
                    "error": str(primary or secondary) if primary or secondary else None,
                    "result": report,
                },
            )
        except BaseException as error:
            if secondary is None:
                secondary = error
        if primary is not None and secondary is not None and hasattr(primary, "add_note"):
            primary.add_note("secondary phased evidence failure: " + str(secondary))
        if primary is None and secondary is not None:
            raise secondary
