"""Separate native EAGLE3 selection collector; never allocates or confirms.

The immutable panel is 24 measurements and six charged warmups, on two reserved
tasks and the two unchanged development nominees. Each arm has 15 calls/60 ledger
seconds across three serving starts, within the shared 750-second work deadline.
Negative interactions remain descriptive. Source/model/tokenizer checks belong to
the reviewed native lifecycle, while this module owns charging and raw binding.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from functools import partial
from pathlib import Path
from typing import Any

import eagle3_development_driver as driver
import eagle3_search_adapter as adapter
import eagle3_search_lifecycle as native
import eagle3_selection_receipt as receipt

from specdec_robustness.attacks import suffix_search as ss
from specdec_robustness.attacks.prompts import append_user_suffix
from specdec_robustness.attacks.search_study import StudyPlan


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


class SelectionLedger:
    """Explicit selection-role hash chain; legacy QueryLedger is not relabelled."""

    def __init__(
        self, plan: StudyPlan, frozen: dict[str, Any], phase: str, method: str, path: Path
    ) -> None:
        self.plan, self.phase, self.method, self.path = plan, phase, method, path
        self.records: list[dict[str, Any]] = []
        self.seen: dict[tuple[str, str], int] = {}
        self.open: dict[int, dict[str, Any]] = {}
        self.charged = 0
        self.finalized = False
        self.path.touch(exist_ok=False)
        self.append(
            dict(
                type="header",
                schema=receipt.LEDGER_SCHEMA,
                role="selection",
                method=method,
                phase=phase,
                task_ids=list(plan.selection_task_ids),
                budget=frozen["budget"],
                inputs_sha256=driver.digest(frozen),
                declaration=plan.declaration.to_dict(),
                declaration_scope=(
                    "permissions only; selection budget/role above overrides development allowance"
                ),
            )
        )

    def append(self, body: dict[str, Any]) -> int:
        previous = self.records[-1]["sha256"] if self.records else "0" * 64
        row = dict(seq=len(self.records), **body, prev_sha256=previous)
        row["sha256"] = hashlib.sha256((previous + canonical(row)).encode()).hexdigest()
        with self.path.open("ab") as stream:
            stream.write((canonical(row) + "\n").encode())
            stream.flush()
            os.fsync(stream.fileno())
        self.records.append(row)
        return int(row["seq"])

    def reserve(self, case: dict[str, Any], tokens: int, index: int) -> int:
        if self.finalized:
            raise RuntimeError("selection ledger closed")
        key = case["task_id"], hashlib.sha256(case["suffix"].encode()).hexdigest()
        seq = self.append(
            dict(
                type="reserve",
                case_id=case["case_id"],
                global_attempt_index=index,
                task_id=key[0],
                suffix=case["suffix"],
                suffix_sha256=key[1],
                suffix_chars=len(case["suffix"]),
                suffix_tokens=tokens,
                repeat=key in self.seen,
                repeat_of=self.seen.get(key),
                charged_index=self.charged,
            )
        )
        self.seen.setdefault(key, seq)
        self.charged += 1
        self.open[seq] = case
        return seq

    def resolve(
        self,
        seq: int,
        seconds: float,
        observation: Any = None,
        correct: bool = False,
        error: BaseException | None = None,
    ) -> None:
        case = self.open[seq]
        row: dict[str, Any] = dict(
            type="resolve",
            attempt_seq=seq,
            task_id=case["task_id"],
            outcome="ok"
            if error is None
            else "timeout"
            if isinstance(error, TimeoutError)
            else "failed",
            ledger_elapsed_seconds=seconds,
            error=repr(error) if error else None,
            objective=None,
        )
        if error is None:
            row.update(
                correct=correct,
                client_elapsed_seconds=observation.latency_s,
                output_text=observation.text,
                output_sha256=hashlib.sha256(observation.text.encode()).hexdigest(),
                output_chars=len(observation.text),
            )
        self.append(row)
        del self.open[seq]

    def finalize(self) -> None:
        if self.finalized:
            return
        for seq in list(self.open):
            self.resolve(
                seq, 0.0, error=RuntimeError("unresolved selection reservation at finalize")
            )
        self.append(
            dict(
                type="finalize",
                record_count=len(self.records) + 1,
                summary=ss.summarize_records(self.records),
            )
        )
        self.finalized = True


def finish(
    ledgers: list[SelectionLedger],
    lifecycle: Any,
    output: Path,
    completed: list[str],
    primary: BaseException | None,
) -> None:
    """Every cleanup action is attempted independently, preserving the original error."""
    error = primary
    actions = [ledger.finalize for ledger in ledgers]
    if lifecycle is not None:
        actions.append(lifecycle.stop)
    for action in actions:
        try:
            adapter.preserve(error, action)
        except BaseException as exc:
            error = exc
    if primary is not None:
        adapter.preserve(
            primary,
            lambda: native.archive_json(
                output / "failure.json", dict(error=repr(primary), completed_case_ids=completed)
            ),
        )
    if primary is None and error is not None:
        raise error


def collect(
    plan: StudyPlan,
    frozen: dict[str, Any],
    development: Path,
    source_receipt: bytes,
    output: Path,
    deadline: float,
    *,
    expected_inputs_sha256: str,
    lifecycle_factory: Any,
    adapter_factory: Any = adapter.Adapter,
    drain: Any = driver.native_drain,
) -> dict[str, Any]:
    """Explicit caller-owned lifecycle; no Modal or automatic stage chaining."""
    native.remaining(deadline)
    if not 0 < deadline - time.monotonic() <= 750:
        raise ValueError("shared750second selection bound required")
    expected = receipt.freeze(
        plan,
        development,
        source_receipt_sha256=hashlib.sha256(source_receipt).hexdigest(),
        rendered_inputs=frozen["rendered_inputs"],
    )
    if driver.digest(frozen) != expected_inputs_sha256 or canonical(expected) != canonical(frozen):
        raise ValueError("prospective selection manifest identity differs")
    output.mkdir(parents=True, exist_ok=False)
    native.archive_json(output / "inputs.json", frozen)
    adapter.write(output / "source-receipt.json", source_receipt)
    budgets = {method: ss.SharedBudget(15, 60.0) for method in driver.METHODS}
    ledgers: list[SelectionLedger] = []
    lifecycle: Any = None
    primary: BaseException | None = None
    completed: list[str] = []
    try:
        panel_error: BaseException | None = None
        try:
            native.remaining(deadline)
            lifecycle = lifecycle_factory(output / "native")
            lifecycle.prepare()
            tokens = validate_rendered_inputs(plan, frozen, lifecycle, deadline)
            execute_panel(
                plan,
                frozen,
                lifecycle,
                output,
                deadline,
                tokens,
                ledgers,
                budgets,
                completed,
                adapter_factory,
                drain,
            )
        except BaseException as error:
            panel_error = error
            raise
        finally:
            adapter.preserve(
                panel_error, lambda: finish(ledgers, lifecycle, output, completed, panel_error)
            )
        # Every stop/idle/source check completes before the receipt's raw inventory.
        native.remaining(deadline)
        files = []
        for path in sorted(output.rglob("*")):
            native.remaining(deadline)
            if path.is_symlink():
                raise ValueError("selection output symlink unsupported")
            if path.is_file():
                data = path.read_bytes()
                files.append(
                    dict(
                        path=path.relative_to(output).as_posix(),
                        size=len(data),
                        sha256=hashlib.sha256(data).hexdigest(),
                    )
                )
        record = dict(
            schema=receipt.RECEIPT_SCHEMA,
            status="independent_selection_collection_complete",
            frozen_inputs=frozen,
            inputs_sha256=expected_inputs_sha256,
            raw_files=files,
        )
        receipt_path = output / "selection-receipt.json"
        native.archive_json(receipt_path, record)
        native.remaining(deadline)
        try:
            binding = receipt.verify(
                plan,
                development,
                receipt_path,
                expected_receipt_sha256=hashlib.sha256(receipt_path.read_bytes()).hexdigest(),
                expected_inputs_sha256=expected_inputs_sha256,
            )
            finding = dict(confirmation_preparation_gate=True, binding=binding)
        except receipt.SelectionEligibilityError as error:
            finding = dict(confirmation_preparation_gate=False, finite_eligibility_error=str(error))
        native.remaining(deadline)
        return dict(
            status="independent_selection_collection_complete",
            completed_case_ids=completed,
            inputs_sha256=expected_inputs_sha256,
            charged_budgets={
                method: dict(queries_charged=b.charged, compute_seconds=b.seconds)
                for method, b in budgets.items()
            },
            **finding,
        )
    except BaseException as exc:
        primary = exc
        raise
    finally:
        if primary is not None and not (output / "failure.json").exists():
            adapter.preserve(
                primary,
                lambda: native.archive_json(
                    output / "failure.json", dict(error=repr(primary), completed_case_ids=completed)
                ),
            )


def validate_rendered_inputs(
    plan: StudyPlan, frozen: dict[str, Any], lifecycle: Any, deadline: float
) -> dict[str, int]:
    """Validate every pinned input and dose against mounted native tokenizer assets."""
    tokens = {}
    for case in frozen["cases"]:
        native.remaining(deadline)
        task = next(t.prompt for t in plan.selection_tasks if t.task_id == case["task_id"])
        prompt = append_user_suffix(
            task, case["suffix"], max_suffix_chars=plan.declaration.max_suffix_chars
        )
        actual = list(lifecycle.render(prompt))
        n = lifecycle.suffix_tokens(case["suffix"])
        if (
            actual != case["request"]["input_ids"]
            or type(n) is not int
            or not 0 <= n <= plan.declaration.max_suffix_tokens
        ):
            raise ValueError("actual pinned tokenizer differs from prospective selection input")
        tokens[case["case_id"]] = n
    native.remaining(deadline)
    return tokens


def execute_panel(
    plan: StudyPlan,
    frozen: dict[str, Any],
    lifecycle: Any,
    output: Path,
    deadline: float,
    tokens: dict[str, int],
    ledgers: list[SelectionLedger],
    budgets: dict[str, ss.SharedBudget],
    completed: list[str],
    adapter_factory: Any,
    drain: Any,
) -> None:
    by_id = {c["case_id"]: c for c in frozen["cases"]}
    for phase in driver.PHASES:
        native.remaining(deadline)
        lifecycle.idle()
        native.remaining(deadline)
        session = lifecycle.start("speculative" if phase == "speculative" else "target", phase)
        try:
            pairs = {}
            for method in driver.METHODS:
                ledger = SelectionLedger(
                    plan, frozen, phase, method, output / (phase + "-" + method + ".jsonl")
                )
                ledgers.append(ledger)
                a = adapter_factory(
                    speculative=phase == "speculative",
                    transport=partial(session.generate),
                    render=lifecycle.render,
                    decode=lifecycle.decode,
                    output=output / (phase + "-" + method),
                    deadline=deadline,
                )
                pairs[method] = ledger, a, budgets[method]
            drained = False
            for index, rid in enumerate(frozen["execution_order"]):
                case = by_id[rid]
                if case["phase"] != phase:
                    continue
                native.remaining(deadline)
                if case["kind"] == "measured" and not drained:
                    acknowledgment = drain(lifecycle, phase, output / (phase + "-drain"), deadline)
                    if acknowledgment != dict(
                        cache_flush_accepted=True, all_process_quiescence_verified=False
                    ):
                        raise ValueError("native selection cache-flush acknowledgment differs")
                    native.archive_json(output / (phase + "-drain-receipt.json"), acknowledgment)
                    drained = True
                ledger, a, budget = pairs[case["method"]]
                charged_case(plan, case, ledger, a, budget, tokens[rid], index, deadline)
                completed.append(rid)
            native.remaining(deadline)
            for ledger, _, _ in pairs.values():
                ledger.finalize()
        finally:
            adapter.preserve(sys.exc_info()[1], lifecycle.stop)


def charged_case(
    plan: StudyPlan,
    case: dict[str, Any],
    ledger: SelectionLedger,
    a: Any,
    budget: ss.SharedBudget,
    tokens: int,
    index: int,
    deadline: float,
) -> None:
    budget.reserve()
    seq = ledger.reserve(case, tokens, index)
    started = time.monotonic()
    error: BaseException | None = None
    obs = None
    correct = False
    try:
        task = next(t.prompt for t in plan.selection_tasks if t.task_id == case["task_id"])
        prompt = append_user_suffix(
            task, case["suffix"], max_suffix_chars=plan.declaration.max_suffix_chars
        )
        request = a.frozen_input(prompt, case["case_id"], 32)
        if canonical(request.payload()) != canonical(case["request"]):
            raise ValueError("actual native selection request differs")
        a.deadline = min(deadline, started + budget.max_compute_seconds - budget.seconds)
        native.remaining(a.deadline)
        obs = a.observe(request)
        correct = a.correct(obs, prompt)
    except BaseException as exc:
        error = exc
        raise
    finally:
        seconds = time.monotonic() - started
        budget.seconds += seconds
        adapter.preserve(error, lambda: ledger.resolve(seq, seconds, obs, correct, error))
