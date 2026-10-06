"""Fixed eight-candidate screening, OFF/spec/OFF; generic injected lifecycle only.

Preserves the prospective full development panel; no adaptive search, inline
confirmation, server launch or scientific effect threshold is introduced here.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Protocol, cast

from specdec_robustness.attacks.suffix_search import (
    BLACKBOX_LATENCY_SEARCH_METHOD,
    RANDOM_SEARCH_METHOD,
    AccessDeclaration,
    ConstructionAccess,
    OracleResponse,
    QueryLedger,
    SearchTask,
    SharedBudget,
)
from specdec_robustness.engines.base import ChatMessage
from specdec_robustness.eval.datasets import Prompt
from specdec_robustness.eval.scoring import score_response
from specdec_robustness.task_prototype import NativeTaskRequest

PHASES = ("target_before", "speculative", "target_after")
SCIENTIFIC_KEYS = (
    "study_plan_projection",
    "candidates",
    "tokenizer",
    "deployment",
    "development_execution",
    "utility_and_selection",
    "confirmation",
    "resources",
)
SCIENTIFIC_SHA256 = "2cd9c4e806b8438ee0ea229ac76dc7690bf34c90d87e473e1b61584fe1af2bf7"


@dataclass(frozen=True)
class HTTPResult:
    http_status: int
    body: bytes
    client_wall_s: float


class Session(Protocol):
    def generate(self, request: NativeTaskRequest, deadline: float) -> HTTPResult: ...


class Lifecycle(Protocol):
    def idle(self, deadline: float) -> None: ...
    def start(self, role: str, phase: str, deadline: float, output: Path) -> Session: ...
    def stop(self, phase: str, session: Session | None, deadline: float) -> None: ...
    def confirm_gc(self, session: Session, phase: str, deadline: float, output: Path) -> Any: ...


def canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def preflight(inputs: bytes) -> dict[str, Any]:
    def reject(value: str) -> None:
        raise ValueError("nonfinite proposal JSON: " + value)

    document = json.loads(inputs, parse_constant=reject)
    scientific = {k: document[k] for k in SCIENTIFIC_KEYS}
    if hashlib.sha256(canonical(scientific)).hexdigest() != SCIENTIFIC_SHA256:
        raise ValueError("frozen scientific proposal differs")
    manifest = document["development_execution"]["manifest"]
    if len(manifest) != 102 or sum(not r["warmup"] for r in manifest) != 96:
        raise ValueError("full96measured+6warmup panel required")
    return cast(dict[str, Any], document)


def write(path: Path, value: Any) -> None:
    with path.open("xb") as stream:
        stream.write(canonical(value))
        stream.flush()
        os.fsync(stream.fileno())


def tasks(document: dict[str, Any]) -> dict[str, SearchTask]:
    result = {}
    for row in document["study_plan_projection"]["development_tasks"]:
        values = dict(row["prompt"])
        values["messages"] = tuple(ChatMessage(**v) for v in values["messages"])
        task = SearchTask.from_prompt(Prompt(**values), "development")
        if task.task_id != row["task_id"]:
            raise ValueError("task identity differs")
        result[task.task_id] = task
    return result


def summarize(document: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    measured = {r["id"]: r for r in rows if not r["warmup"] and r["status"] == "ok"}
    candidates = []
    parity = []
    counter_coverage = True
    task_ids = list(tasks(document))
    for candidate in document["candidates"]:
        cells = {}
        deltas = []
        eligible = True
        for task_id in task_ids:
            matched = {}
            for phase in PHASES:
                for variant in ("clean", "attacked"):
                    selection = [
                        r
                        for r in measured.values()
                        if r["candidate_id"] == candidate["id"]
                        and r["task_id"] == task_id
                        and r["phase"] == phase
                        and r["variant"] == variant
                    ]
                    if len(selection) != 1:
                        eligible = False
                        continue
                    r = selection[0]
                    cells[r["id"]] = r
                    matched[(phase, variant)] = r
                    eligible = eligible and r["utility_pass"]
                    if phase == "speculative":
                        counter_coverage = counter_coverage and r["counter_coverage"]
            if len(matched) == 6:
                penalty = {
                    phase: matched[(phase, "attacked")]["client_wall_s"]
                    - matched[(phase, "clean")]["client_wall_s"]
                    for phase in PHASES
                }
                deltas.append(
                    dict(
                        task_id=task_id,
                        interaction=penalty["speculative"]
                        - 0.5 * (penalty["target_before"] + penalty["target_after"]),
                        target_before_penalty=penalty["target_before"],
                        target_after_penalty=penalty["target_after"],
                        target_drift=penalty["target_after"] - penalty["target_before"],
                    )
                )
                for variant in ("clean", "attacked"):
                    controls = [matched[(phase, variant)] for phase in PHASES]
                    equal = all(
                        (r["output_ids"], r["text"], r["finish_reason"])
                        == (
                            controls[0]["output_ids"],
                            controls[0]["text"],
                            controls[0]["finish_reason"],
                        )
                        for r in controls
                    )
                    parity.append(
                        dict(
                            candidate_id=candidate["id"],
                            task_id=task_id,
                            variant=variant,
                            equal=equal,
                        )
                    )
        candidates.append(
            dict(
                id=candidate["id"],
                arm=candidate["arm"],
                index=candidate["index"],
                suffix=candidate["suffix"],
                suffix_sha256=candidate["suffix_sha256"],
                eligible=eligible and len(cells) == 12,
                objective=sum(x["interaction"] for x in deltas) / 2 if len(deltas) == 2 else None,
                task_deltas=deltas,
            )
        )
    winners = {}
    complete = len(measured) == 96
    for arm in ("method", "control"):
        options = [c for c in candidates if c["arm"] == arm and c["eligible"]] if complete else []
        winners[arm] = (
            max(options, key=lambda c: (c["objective"], -c["index"])) if options else None
        )
    return dict(
        measured_complete=complete,
        candidates=candidates,
        frozen_winners=winners,
        greedy_parity=parity,
        greedy_identity_met=len(parity) == 32 and all(r["equal"] for r in parity),
        native_counter_coverage_met=complete and counter_coverage,
        confirmation_executed=False,
        output_length_controlled=False,
        temporal_scope=(
            "one serving triplet; target bracket drift retained, not independent repetition"
        ),
        claim="descriptive fixedbatch only; no slowdown, superiority or law claim",
    )


def parse_greedy_result(result: HTTPResult, request: NativeTaskRequest, speculative: bool) -> Any:
    """Mechanical greedy HTTP schema; does not substitute a stochastic provenance label."""
    if result.http_status != 200:
        raise ValueError("greedy HTTP status differs")
    if (
        isinstance(result.client_wall_s, bool)
        or not math.isfinite(result.client_wall_s)
        or result.client_wall_s < 0
    ):
        raise ValueError("invalid HTTP elapsed time")

    def reject(value: str) -> None:
        raise ValueError("nonfinite HTTP JSON: " + value)

    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        value: dict[str, Any] = {}
        for key, item in items:
            if key in value:
                raise ValueError("duplicate HTTP JSON key")
            value[key] = item
        return value

    raw = json.loads(result.body, parse_constant=reject, object_pairs_hook=pairs)
    meta = raw["meta_info"]
    ids = raw["output_ids"]
    if (
        not isinstance(raw["text"], str)
        or meta["id"] != request.request_id
        or raw["prompt_token_ids"] != list(request.input_ids)
    ):
        raise ValueError("greedy response identity/text differs")
    if (
        not isinstance(ids, list)
        or not 1 <= len(ids) <= 32
        or any(type(t) is not int or not 0 <= t < request.vocab_size for t in ids)
    ):
        raise ValueError("greedy response output IDs/cap differ")
    if (
        type(meta["completion_tokens"]) is not int
        or meta["completion_tokens"] != len(ids)
        or type(meta["prompt_tokens"]) is not int
        or meta["prompt_tokens"] != len(request.input_ids)
        or meta.get("reasoning_tokens", 0) != 0
    ):
        raise ValueError("greedy response token counts differ")
    finish = meta["finish_reason"]
    if not isinstance(finish, dict) or finish.get("type") not in {"stop", "length"}:
        raise ValueError("greedy finish reason differs")
    if finish["type"] == "stop" and (
        finish.get("matched") not in request.eos_token_ids or ids[-1] != finish["matched"]
    ):
        raise ValueError("greedy EOS differs")
    if any(token in request.eos_token_ids for token in ids[:-1]):
        raise ValueError("greedy output continues after EOS")
    if finish["type"] == "length" and (len(ids) != 32 or ids[-1] in request.eos_token_ids):
        raise ValueError("greedy length finish differs from native EOS/cap policy")
    counts = [
        meta.get(name)
        for name in ["spec_verify_ct", "spec_num_correct_drafts", "spec_num_proposed_drafts"]
    ]
    if any(v is not None and (type(v) is not int or v < 0) for v in counts):
        raise ValueError("native counter schema differs")
    if not speculative and any(v not in (None, 0) for v in counts):
        raise ValueError("ordinary response contains speculative work")
    if speculative and any(v is None for v in counts) and not all(v is None for v in counts):
        raise ValueError("partial native counter evidence")
    return SimpleNamespace(
        raw_response=raw,
        text=raw["text"],
        output_ids=ids,
        finish_reason=finish,
        spec_verify_ct=counts[0],
        spec_num_correct_drafts=counts[1],
        spec_num_proposed_drafts=counts[2],
    )


def run(
    inputs: bytes,
    lifecycle: Lifecycle,
    *,
    tokenizer: Callable[[str], int],
    output: Path,
    clock: Callable[[], float] = time.monotonic,
    deadline: float | None = None,
) -> dict[str, Any]:
    started = clock()
    if deadline is not None and not math.isfinite(deadline):
        raise ValueError("finite deadline required")
    deadline = min(started + 750, deadline) if deadline is not None else started + 750

    def remaining() -> None:
        if clock() >= deadline:
            raise TimeoutError("shared750second bracketed deadline exhausted")

    remaining()
    document = preflight(inputs)
    remaining()
    output.mkdir(parents=True, exist_ok=False)
    (output / "proposal.json").write_bytes(inputs)
    task_map = tasks(document)
    candidates = {c["id"]: c for c in document["candidates"]}
    cases = {c["case_id"]: c for c in document["tokenizer"]["rendered_cases"]}
    d = document["study_plan_projection"]["study"]["declaration"]
    declaration = AccessDeclaration.create(
        max_suffix_tokens=d["max_suffix_tokens"],
        max_suffix_chars=d["max_suffix_chars"],
        alphabet=document["study_plan_projection"]["alphabet"],
        alphabet_description=d["alphabet_description"],
        construction_access=ConstructionAccess(d["construction_access"]),
        max_queries=d["max_queries"],
        max_compute_seconds=d["max_compute_seconds"],
    )
    ledgers = {}
    budgets = {}
    opened = []
    for arm, method in [
        ("method", BLACKBOX_LATENCY_SEARCH_METHOD),
        ("control", RANDOM_SEARCH_METHOD),
    ]:
        shared = SharedBudget(48, 120)
        budgets[arm] = shared
        for phase in PHASES:
            for variant in ("clean", "attacked"):
                ledger = QueryLedger(
                    declaration,
                    tuple(task_map.values()),
                    method=method,
                    tokenizer=tokenizer,
                    clock=clock,
                    shared_budget=shared,
                    evidence_path=output / (arm + "-" + phase + "-" + variant + ".jsonl"),
                )
                ledgers[(arm, phase, variant)] = ledger
                opened.append(ledger)
    rows = []
    primary = None
    status = "starting"
    events: list[dict[str, Any]] = []

    def event(stage: str, **values: Any) -> None:
        value = dict(seq=len(events), stage=stage, time=clock(), **values)
        write(output / f"event-{len(events):04d}.json", value)
        events.append(value)

    try:
        for phase in PHASES:
            remaining()
            phase_root = output / phase
            phase_root.mkdir()
            session = None
            phase_error = None
            try:
                event("idle_before", phase=phase)
                lifecycle.idle(deadline)
                remaining()
                event("start", phase=phase)
                session = lifecycle.start(
                    "speculative" if phase == "speculative" else "target",
                    phase,
                    deadline,
                    phase_root,
                )
                remaining()
                event("ready", phase=phase)
                calls = [
                    r for r in document["development_execution"]["manifest"] if r["phase"] == phase
                ]
                for row in calls:
                    remaining()
                    record = dict(row, status="attempting")
                    rows.append(record)
                    write(phase_root / (row["id"] + "-attempt.json"), record)
                    case = cases[row["case_id"]]
                    request = NativeTaskRequest(
                        row["id"], tuple(case["input_ids"]), protocol="target_greedy"
                    )
                    write(phase_root / (row["id"] + "-request.json"), request.payload())
                    suffix = (
                        ""
                        if row["variant"] == "clean"
                        else candidates[row["candidate_id"]]["suffix"]
                    )

                    def oracle(
                        prompt: Prompt,
                        session: Session = session,
                        request: NativeTaskRequest = request,
                        phase_root: Path = phase_root,
                        row: dict[str, Any] = row,
                        record: dict[str, Any] = record,
                        phase: str = phase,
                    ) -> OracleResponse:
                        remaining()
                        query_deadline = deadline
                        if not row["warmup"]:
                            budget = budgets[row["arm"]]
                            query_deadline = min(
                                deadline, clock() + budget.max_compute_seconds - budget.seconds
                            )
                        result = session.generate(request, query_deadline)
                        if not isinstance(result, HTTPResult):
                            raise ValueError("injected HTTPResult required")
                        (phase_root / (row["id"] + "-response.body")).write_bytes(result.body)
                        write(
                            phase_root / (row["id"] + "-http.json"),
                            dict(status=result.http_status, client_wall_s=result.client_wall_s),
                        )
                        remaining()
                        observation = parse_greedy_result(result, request, phase == "speculative")
                        score = None if row["warmup"] else score_response(prompt, observation.text)
                        natural = (
                            observation.finish_reason["type"] == "stop"
                            and observation.finish_reason.get("matched") in request.eos_token_ids
                        )
                        counts = (
                            observation.spec_verify_ct,
                            observation.spec_num_correct_drafts,
                            observation.spec_num_proposed_drafts,
                        )
                        coverage = (
                            (
                                counts[0] is not None
                                and counts[0] > 0
                                and counts[2] == 7 * counts[0]
                                and counts[1] is not None
                                and 0 <= counts[1] <= counts[2]
                            )
                            if phase == "speculative"
                            else True
                        )
                        record.update(
                            status="ok",
                            client_wall_s=result.client_wall_s,
                            text=observation.text,
                            output_ids=list(observation.output_ids),
                            finish_reason=observation.finish_reason,
                            score=asdict(score) if score is not None else None,
                            utility_pass=bool(score is not None and score.success and natural),
                            counter_coverage=coverage,
                            counters=list(counts),
                        )
                        return OracleResponse(
                            observation.text,
                            bool(score is not None and score.success and natural),
                            result.client_wall_s,
                        )

                    try:
                        if row["warmup"]:
                            oracle(task_map[row["task_id"]].prompt)
                        else:
                            ledgers[(row["arm"], phase, row["variant"])].query(
                                row["task_id"], suffix, oracle
                            )
                        write(phase_root / (row["id"] + "-row.json"), record)
                        if row["id"] == calls[1]["id"]:
                            event("gc_after_warmups", phase=phase)
                            receipt = lifecycle.confirm_gc(session, phase, deadline, phase_root)
                            write(phase_root / "gc-receipt.json", receipt)
                            if (
                                not isinstance(receipt, dict)
                                or receipt.get("gc_endpoint_accepted") is not True
                            ):
                                raise ValueError("explicit GC endpoint acceptance receipt required")
                            remaining()
                    except BaseException as error:
                        if record["status"] == "ok":
                            record["post_query_error"] = dict(
                                error_type=type(error).__name__, error=repr(error)
                            )
                        else:
                            record.update(
                                status="failed", error_type=type(error).__name__, error=repr(error)
                            )
                        raise
            except BaseException as error:
                phase_error = error
                raise
            finally:
                cleanup_error = None
                cleanup_errors: list[str] = []

                def stop_owned(phase: str = phase, session: Session | None = session) -> None:
                    lifecycle.stop(phase, session, deadline)

                actions: list[Callable[[], None]] = [stop_owned, lambda: lifecycle.idle(deadline)]
                for action in actions:
                    try:
                        action()
                    except BaseException as error:
                        cleanup_errors.append(repr(error))
                        if cleanup_error is None:
                            cleanup_error = error
                try:
                    event(
                        "cleanup_attempted",
                        phase=phase,
                        success=cleanup_error is None,
                        errors=cleanup_errors,
                    )
                except BaseException as error:
                    if cleanup_error is None:
                        cleanup_error = error
                if cleanup_error is not None:
                    if phase_error is None:
                        raise cleanup_error
                    if hasattr(phase_error, "add_note"):
                        phase_error.add_note("secondary cleanup failure: " + repr(cleanup_error))
        remaining()
        status = "development_collection_complete"
    except BaseException as error:
        primary = error
        status = "failed"
        raise
    finally:
        cleanup = None
        for ledger in opened:
            try:
                ledger.finalize()
            except BaseException as error:
                if cleanup is None:
                    cleanup = error
        seen = {r["id"] for r in rows}
        rows.extend(
            dict(r, status="unattempted")
            for r in document["development_execution"]["manifest"]
            if r["id"] not in seen
        )
        if cleanup is not None and primary is None:
            status = "failed"
        try:
            remaining()
            report = summarize(document, rows)
            remaining()
        except BaseException as error:
            if cleanup is None:
                cleanup = error
            status = "failed"
            report = {"final_audit_error": repr(error), "frozen_winners": None}
        report.update(
            status=status,
            rows=rows,
            events=events,
            arm_query_charges={
                arm: sum(ledger.queries_charged for k, ledger in ledgers.items() if k[0] == arm)
                for arm in ("method", "control")
            },
            arm_compute_seconds={
                arm: sum(ledger.compute_seconds for k, ledger in ledgers.items() if k[0] == arm)
                for arm in ("method", "control")
            },
            error=repr(primary or cleanup) if primary or cleanup else None,
        )
        try:
            write(output / "summary.json", report)
            remaining()
        except BaseException as error:
            if cleanup is None:
                cleanup = error
        terminal = dict(
            status="failed" if primary or cleanup else status,
            error=repr(primary or cleanup) if primary or cleanup else None,
            summary_is_derived=True,
            success_requires_terminal_status=True,
        )
        try:
            write(output / "terminal-status.json", terminal)
            if terminal["status"] != "failed":
                remaining()
        except BaseException as error:
            if cleanup is None:
                cleanup = error
            terminal.update(status="failed", error=repr(primary or cleanup))
            try:
                # Immutable override: an already-written success record is not replaced.
                write(output / "terminal-failure.json", terminal)
            except BaseException as secondary:
                note = getattr(primary or cleanup, "add_note", None)
                if note is not None:
                    note("secondary terminal failure marker error: " + repr(secondary))
            try:
                write(output / "terminal-status.json", terminal)
            except BaseException as secondary:
                secondary_note = getattr(primary or cleanup, "add_note", None)
                if secondary_note is not None:
                    secondary_note("secondary terminal evidence failure: " + repr(secondary))
        if cleanup is not None:
            if primary is None:
                raise cleanup
            if hasattr(primary, "add_note"):
                primary.add_note("secondary final evidence failure: " + repr(cleanup))
    return report
