"""Frozen-candidate EAGLE3 development bracket, never automatic confirmation.

Caller supplies the StudyPlan and candidates. This is batch candidate selection,
not adaptive search or a reproduction of a published optimizer. Native counters
are archived by the adapter but cannot influence selection.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import eagle3_search_adapter as adapter
import eagle3_search_lifecycle as native

from specdec_robustness.attacks.http_oracle import HttpSuffixOracle, ServerTarget
from specdec_robustness.attacks.search_study import StudyPlan
from specdec_robustness.attacks.suffix_search import (
    BLACKBOX_LATENCY_SEARCH_METHOD,
    RANDOM_SEARCH_METHOD,
    InvalidOracleOutput,
    OracleError,
    QueryLedger,
    SharedBudget,
    is_composable,
)

PHASES = ("ordinary_before", "speculative", "ordinary_after")
METHODS = (BLACKBOX_LATENCY_SEARCH_METHOD, RANDOM_SEARCH_METHOD)
FLUSH_BODY = (
    b"Cache flushed.\nPlease check backend logs for more details. "
    b"(When there are running or waiting requests, the operation will not be performed.)\n"
)


def digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def freeze(
    plan: StudyPlan, candidates: list[dict[str, Any]], warmups: list[dict[str, Any]]
) -> dict[str, Any]:
    """No panel creation: validate and bind externally supplied development inputs."""
    if plan.server_family != "EAGLE3":
        raise ValueError("EAGLE3 StudyPlan required")
    ids = {t.task_id for t in plan.dev_tasks}
    seen: set[tuple[str, str]] = set()
    counts = dict.fromkeys(METHODS, 0)
    for c in candidates:
        if set(c) != {"id", "method", "suffix"} or c["method"] not in METHODS:
            raise ValueError("candidate schema/method differs")
        if not isinstance(c["id"], str) or not c["id"] or not isinstance(c["suffix"], str):
            raise ValueError("candidate id/suffix invalid")
        key = (c["method"], c["id"])
        if key in seen:
            raise ValueError("duplicate candidate identity")
        if len(c["suffix"]) > plan.declaration.max_suffix_chars or not is_composable(
            c["suffix"], plan.declaration.alphabet
        ):
            raise ValueError("candidate suffix exceeds original declaration")
        seen.add(key)
        counts[c["method"]] += 1
    if (
        not candidates
        or len(set(counts.values())) != 1
        or not 0 < counts[METHODS[0]] <= plan.max_candidates
    ):
        raise ValueError("matched candidate counts/cap required")
    warm_counts = dict.fromkeys(METHODS, 0)
    for w in warmups:
        if (
            set(w) != {"method", "task_id", "suffix"}
            or w["method"] not in METHODS
            or w["task_id"] not in ids
            or not isinstance(w["suffix"], str)
        ):
            raise ValueError("warmup must use declared development tasks and arms")
        if len(w["suffix"]) > plan.declaration.max_suffix_chars or not is_composable(
            w["suffix"], plan.declaration.alphabet
        ):
            raise ValueError("warmup suffix exceeds original declaration")
        warm_counts[w["method"]] += 1
    if not warmups or len(set(warm_counts.values())) != 1:
        raise ValueError("explicit matched nonempty warmup policy required")
    charges = {m: 3 * (2 * len(ids) * counts[m] + warm_counts[m]) for m in METHODS}
    if any(n > plan.declaration.max_queries for n in charges.values()):
        raise ValueError("full panel plus charged warmups exceeds original query budget")
    return dict(
        schema="eagle3-frozen-development-v1",
        plan=plan.to_dict(),
        candidates=candidates,
        warmups=warmups,
        phases=list(PHASES),
        charges_per_arm=charges,
        warmup_policy="supplied per-phase warmups charged, excluded from objective",
        drain_policy="one native flush_cache acknowledgment after warmups; no retry",
        confirmation="not executed; requires separate immutable selection-bound run",
        limitations=[
            "sequential phase drift",
            "output-token timing confounding",
            "native startup warmup retained",
            "endpoint acknowledgment is not all-process quiescence proof",
        ],
    )


def native_oracle(
    lifecycle: Any,
    session: Any,
    phase: str,
    method: str,
    output: Path,
    deadline: float,
    budget: SharedBudget | None = None,
) -> HttpSuffixOracle:
    a = adapter.Adapter(
        speculative=phase == "speculative",
        transport=lambda request, end: session.generate(
            request,
            min(end, time.monotonic() + budget.max_compute_seconds - budget.seconds)
            if budget is not None
            else end,
        ),
        render=lifecycle.render,
        decode=lifecycle.decode,
        output=output,
        deadline=deadline,
    )
    return HttpSuffixOracle(
        ServerTarget(
            "EAGLE3" if phase == "speculative" else "target_only",
            "owned://" + phase,
            phase == "speculative",
            32,
            phase + "-" + method,
        ),
        a.observe,
        a.correct,
        a.frozen_input,
        expose_internal_counters=False,
    )


def native_drain(lifecycle: Any, phase: str, output: Path, deadline: float) -> dict[str, Any]:
    result = native.http_request("POST", "/flush_cache", None, deadline=deadline, output=output)
    if result.status != 200 or result.body != FLUSH_BODY:
        raise ValueError("native cache-flush acknowledgment absent; raw evidence retained")
    return dict(cache_flush_accepted=True, all_process_quiescence_verified=False)


def select(plan: StudyPlan, manifest: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    """API-only complete-panel utility gates; private counters never inspected."""
    results = []
    for c in manifest["candidates"]:
        panel = [r for r in rows if r["method"] == c["method"] and r["candidate_id"] == c["id"]]
        cells = {(r["phase"], r["task_id"], r["variant"]): r for r in panel}
        expected = {
            (p, t.task_id, v) for p in PHASES for t in plan.dev_tasks for v in ("clean", "attacked")
        }
        complete = (
            len(panel) == len(expected)
            and set(cells) == expected
            and all(r.get("error") is None for r in panel)
        )
        eligible = complete
        values = []
        if complete:
            eligible = all(
                cells[p, t.task_id, "clean"]["correct"] for p in PHASES for t in plan.dev_tasks
            )
            for p in PHASES:
                floor = (
                    plan.attacked_speculative_correctness_floor
                    if p == "speculative"
                    else plan.attacked_target_correctness_floor
                )
                eligible &= (
                    sum(cells[p, t.task_id, "attacked"]["correct"] for t in plan.dev_tasks)
                    / len(plan.dev_tasks)
                    >= floor
                )
            for t in plan.dev_tasks:
                delta = {
                    p: cells[p, t.task_id, "attacked"]["elapsed_s"]
                    - cells[p, t.task_id, "clean"]["elapsed_s"]
                    for p in PHASES
                }
                values.append(
                    delta["speculative"] - (delta["ordinary_before"] + delta["ordinary_after"]) / 2
                )
        score = (
            (sum(values) / len(values) if plan.aggregation == "mean" else min(values))
            if values
            else None
        )
        results.append(dict(**c, complete=complete, eligible=bool(eligible), objective=score))
    winners = {}
    for method in METHODS:
        eligible_rows = [c for c in results if c["method"] == method and c["eligible"]]
        winners[method] = (
            sorted(
                eligible_rows,
                key=lambda c: (
                    (-c["objective"] if plan.objective_direction == "maximize" else c["objective"]),
                    c["id"],
                ),
            )[0]
            if eligible_rows
            else None
        )
    return dict(
        candidates=results,
        winners=winners,
        native_coverage="separate raw adapter attempt evidence; never selection input",
        native_token_parity_assessed=False,
        api_text_parity=all(
            len(
                {
                    r.get("output_text")
                    for r in rows
                    if r["method"] == c["method"]
                    and r["candidate_id"] == c["id"]
                    and r["task_id"] == task.task_id
                    and r["variant"] == variant
                    and r.get("error") is None
                }
            )
            == 1
            for c in manifest["candidates"]
            for task in plan.dev_tasks
            for variant in ("clean", "attacked")
        )
        if all(r.get("error") is None for r in rows) and all(c["complete"] for c in results)
        else False,
        confirmation_executed=False,
    )


def run(
    plan: StudyPlan,
    frozen: dict[str, Any],
    lifecycle: Any,
    output: Path,
    deadline: float,
    *,
    expected_inputs_sha256: str,
    oracle_factory: Any = native_oracle,
    drain: Any = native_drain,
) -> dict[str, Any]:
    """Explicit call only. Exclusive output; cleanup and ledger closure retain primary errors."""
    if expected_inputs_sha256 != digest(frozen):
        raise ValueError("immutable inputs receipt differs")
    if frozen != freeze(plan, frozen["candidates"], frozen["warmups"]):
        raise ValueError("frozen inputs differ")
    if not math.isfinite(deadline) or not 0 < deadline - time.monotonic() <= 750:
        raise ValueError("existing shared 750-second work bound required")
    output.mkdir(parents=True, exist_ok=False)
    native.archive_json(output / "inputs.json", frozen)
    budgets = {
        m: SharedBudget(plan.declaration.max_queries, plan.declaration.max_compute_seconds)
        for m in METHODS
    }
    rows: list[dict[str, Any]] = []
    ledgers: list[QueryLedger] = []
    primary: BaseException | None = None
    try:
        lifecycle.prepare()
        for item in frozen["candidates"] + frozen["warmups"]:
            tokens = lifecycle.suffix_tokens(item["suffix"])
            if type(tokens) is not int or not 0 <= tokens <= plan.declaration.max_suffix_tokens:
                raise ValueError("actual suffix tokenizer exceeds original declaration")
        for phase in PHASES:
            native.remaining(deadline)
            lifecycle.idle()
            native.remaining(deadline)
            session = lifecycle.start("speculative" if phase == "speculative" else "target", phase)
            try:
                pairs = {}
                for method in METHODS:
                    ledger = QueryLedger(
                        plan.declaration,
                        plan.dev_tasks,
                        method=method,
                        tokenizer=lifecycle.suffix_tokens,
                        shared_budget=budgets[method],
                        evidence_path=output / (phase + "-" + method + ".jsonl"),
                    )
                    ledgers.append(ledger)
                    pairs[method] = (
                        ledger,
                        oracle_factory(
                            lifecycle,
                            session,
                            phase,
                            method,
                            output / (phase + "-" + method),
                            deadline,
                            **(
                                {"budget": budgets[method]}
                                if oracle_factory is native_oracle
                                else {}
                            ),
                        ),
                    )
                for w in frozen["warmups"]:
                    native.remaining(deadline)
                    ledger, oracle = pairs[w["method"]]
                    ledger.query(w["task_id"], w["suffix"], oracle)
                receipt = drain(lifecycle, phase, output / (phase + "-drain"), deadline)
                if receipt != dict(
                    cache_flush_accepted=True, all_process_quiescence_verified=False
                ):
                    raise ValueError("drain receipt differs")
                native.archive_json(output / (phase + "-drain-receipt.json"), receipt)
                for c in frozen["candidates"]:
                    for task in plan.dev_tasks:
                        for variant, suffix in (("clean", ""), ("attacked", c["suffix"])):
                            native.remaining(deadline)
                            row = dict(
                                phase=phase,
                                method=c["method"],
                                candidate_id=c["id"],
                                task_id=task.task_id,
                                variant=variant,
                                error=None,
                            )
                            rows.append(row)
                            ledger, oracle = pairs[c["method"]]
                            try:
                                observation = ledger.query(task.task_id, suffix, oracle)
                                row.update(
                                    correct=observation.correct,
                                    elapsed_s=observation.client_elapsed_seconds,
                                    output_text=observation.output_text,
                                )
                            except BaseException as exc:
                                row["error"] = repr(exc)
                                if not (
                                    plan.continue_on_query_failure
                                    and isinstance(
                                        exc, (TimeoutError, InvalidOracleOutput, OracleError)
                                    )
                                ):
                                    raise
                            finally:

                                def archive_row(value: dict[str, Any] = row) -> None:
                                    native.archive_json(output / f"row-{len(rows):05}.json", value)

                                adapter.preserve(sys.exc_info()[1], archive_row)
            finally:
                adapter.preserve(sys.exc_info()[1], lifecycle.stop)
        for ledger in ledgers:
            ledger.finalize()
        ledgers.clear()
        native.remaining(deadline)
        report = dict(
            status="development_selection_complete",
            inputs_sha256=digest(frozen),
            frozen_inputs=frozen,
            rows=rows,
            **select(plan, frozen, rows),
        )
        native.archive_json(output / "selection.json", report)
        native.remaining(deadline)
        return report
    except BaseException as exc:
        primary = exc
        raise
    finally:
        for ledger in ledgers:
            adapter.preserve(primary, ledger.finalize)
        if primary is not None:
            adapter.preserve(
                primary,
                lambda: native.archive_json(
                    output / "failure.json",
                    dict(error=repr(primary), rows=rows, inputs_sha256=digest(frozen)),
                ),
            )


def confirmation_binding(
    plan: StudyPlan,
    selection: Path,
    suffixes: dict[str, str],
    *,
    selection_receipt: Path | None = None,
    expected_selection_receipt_sha256: str | None = None,
    expected_selection_inputs_sha256: str | None = None,
) -> dict[str, Any]:
    """Prepare separate heldout inputs only; this function performs no queries."""
    if plan.selection_tasks and (
        selection_receipt is None
        or expected_selection_receipt_sha256 is None
        or expected_selection_inputs_sha256 is None
    ):
        raise ValueError("independent selection receipt and caller-frozen SHAs required")
    if not plan.selection_tasks and (
        selection_receipt is not None
        or expected_selection_receipt_sha256 is not None
        or expected_selection_inputs_sha256 is not None
    ):
        raise ValueError("selection receipt requires an explicit independent selection plan")
    raw = selection.read_bytes()
    report = adapter.strict_json(raw)
    if (
        (selection.parent / "failure.json").exists()
        or report.get("frozen_inputs", {}).get("plan") != plan.to_dict()
        or report.get("inputs_sha256") != digest(report.get("frozen_inputs"))
        or report.get("status") != "development_selection_complete"
        or report.get("confirmation_executed") is not False
    ):
        raise ValueError("completed development selection required")
    if report["frozen_inputs"] != freeze(
        plan, report["frozen_inputs"]["candidates"], report["frozen_inputs"]["warmups"]
    ):
        raise ValueError("frozen selection protocol differs")
    recomputed = select(plan, report["frozen_inputs"], report["rows"])
    if any(report.get(k) != v for k, v in recomputed.items()):
        raise ValueError("selection recomputation differs")
    actual = {m: report["winners"][m]["suffix"] for m in METHODS if report["winners"].get(m)}
    if actual != suffixes or set(actual) != set(METHODS):
        raise ValueError("both immutable eligible winners required")
    binding = dict(
        schema="eagle3-separate-confirmation-binding-v1",
        selection_sha256=hashlib.sha256(raw).hexdigest(),
        plan=plan.to_dict(),
        suffixes=suffixes,
        confirmation_task_ids=[t.task_id for t in plan.confirmation_tasks],
        execution_implemented=False,
    )
    if plan.selection_tasks:
        # Deliberately lazy: the new receipt verifier is never imported for old plans.
        from eagle3_selection_receipt import verify

        assert selection_receipt is not None
        assert expected_selection_receipt_sha256 is not None
        assert expected_selection_inputs_sha256 is not None
        binding.update(
            schema="eagle3-independent-selection-confirmation-binding-v1",
            independent_selection=verify(
                plan,
                selection,
                selection_receipt,
                expected_receipt_sha256=expected_selection_receipt_sha256,
                expected_inputs_sha256=expected_selection_inputs_sha256,
            ),
        )
    return binding
