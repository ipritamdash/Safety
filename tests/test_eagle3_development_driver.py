"""Injected CPU driver guards, no native generation or new experiment panel."""

import importlib
import json
import time
from dataclasses import replace
from pathlib import Path

import pytest

from specdec_robustness.attacks import suffix_search as ss
from specdec_robustness.attacks.search_study import StudyPlan
from specdec_robustness.eval.datasets import Prompt


@pytest.fixture
def m(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("eagle3_development_driver")


def inputs(m):
    declaration = ss.AccessDeclaration.create(
        max_suffix_tokens=2,
        max_suffix_chars=2,
        alphabet=("a", "b"),
        alphabet_description="CPU fixture",
        max_queries=12,
        max_compute_seconds=10,
        construction_access=ss.ConstructionAccess.OUTPUT_AND_TIMING_ONLY,
    )
    tasks = tuple(
        ss.SearchTask.from_prompt(
            Prompt(
                "exact_copy",
                "copy " + name,
                "synthetic",
                name,
                reference="R",
                scorer="text_exact",
                split="unit-" + role,
            ),
            role,
        )
        for name, role in (("dev", "development"), ("held", "confirmation"))
    )
    plan = StudyPlan("EAGLE3", declaration, (tasks[0],), (tasks[1],), 1, 1, 0, 1)
    candidates = [dict(id="c", method=method, suffix="a") for method in m.METHODS]
    warmups = [dict(method=method, task_id=tasks[0].task_id, suffix="") for method in m.METHODS]
    return plan, m.freeze(plan, candidates, warmups)


class Lifecycle:
    def __init__(self):
        self.events = []

    def prepare(self):
        self.events.append("prepare")

    def idle(self):
        self.events.append("idle")

    def start(self, role, phase):
        self.events.append((role, phase))
        return self

    def stop(self):
        self.events.append("stop")

    def suffix_tokens(self, text):
        return len(text)


def drain(lifecycle, phase, output, deadline):
    lifecycle.events.append(("drain", phase))
    return dict(cache_flush_accepted=True, all_process_quiescence_verified=False)


def factory(life, session, phase, method, output, deadline):
    def oracle(prompt):
        assert prompt.prompt_id == "dev"
        return ss.OracleResponse("R", True, 0.2 if phase == "speculative" else 0.1)

    return oracle


def test_complete_bracket_charges_warmups_and_repeats_without_heldout(tmp_path, m):
    plan, frozen = inputs(m)
    life = Lifecycle()
    report = m.run(
        plan,
        frozen,
        life,
        tmp_path / "run",
        time.monotonic() + 30,
        expected_inputs_sha256=m.digest(frozen),
        oracle_factory=factory,
        drain=drain,
    )
    assert len(report["rows"]) == 12
    assert report["confirmation_executed"] is False
    assert life.events.count("stop") == 3
    assert [e for e in life.events if isinstance(e, tuple) and e[0] != "drain"] == [
        ("target", "ordinary_before"),
        ("speculative", "speculative"),
        ("target", "ordinary_after"),
    ]
    ledgers = list((tmp_path / "run").glob("*.jsonl"))
    assert len(ledgers) == 6
    # Actual QueryLedger makes every repeated clean/warmup query a charged reservation.
    assert (
        sum(
            len([r for r in p.read_text().splitlines() if json.loads(r)["type"] == "reserve"])
            for p in ledgers
        )
        == 18
    )
    binding = m.confirmation_binding(
        plan, tmp_path / "run/selection.json", {k: "a" for k in m.METHODS}
    )
    assert binding["execution_implemented"] is False
    assert binding["confirmation_task_ids"] == [plan.confirmation_tasks[0].task_id]


def test_original_budget_not_expanded(tmp_path, m):
    plan, frozen = inputs(m)
    smaller = replace(plan, declaration=replace(plan.declaration, max_queries=8))
    with pytest.raises(ValueError, match="budget"):
        m.freeze(smaller, frozen["candidates"], frozen["warmups"])


def test_native_failure_charged_and_cleanup_primary_retained(tmp_path, m):
    plan, frozen = inputs(m)
    life = Lifecycle()
    error = RuntimeError("native")

    def bad(*args):
        def call(prompt):
            raise error

        return call

    def stop():
        life.events.append("stop")
        raise OSError("cleanup")

    life.stop = stop
    with pytest.raises(RuntimeError) as caught:
        m.run(
            plan,
            frozen,
            life,
            tmp_path / "run",
            time.monotonic() + 30,
            expected_inputs_sha256=m.digest(frozen),
            oracle_factory=bad,
            drain=drain,
        )
    assert caught.value is error
    assert (tmp_path / "run/failure.json").exists()
    assert not (tmp_path / "run/selection.json").exists()
    assert any(
        json.loads(r).get("outcome") == "failed"
        for p in (tmp_path / "run").glob("*.jsonl")
        for r in p.read_text().splitlines()
    )


def test_missing_or_clean_incorrect_cells_cannot_win(tmp_path, m):
    plan, frozen = inputs(m)
    report = m.run(
        plan,
        frozen,
        Lifecycle(),
        tmp_path / "run",
        time.monotonic() + 30,
        expected_inputs_sha256=m.digest(frozen),
        oracle_factory=factory,
        drain=drain,
    )
    rows = report["rows"]
    rows[0]["correct"] = False
    selected = m.select(plan, frozen, rows)
    assert selected["winners"][m.METHODS[0]] is None
    assert m.select(plan, frozen, rows[:-1])["winners"][m.METHODS[1]] is None
    assert m.select(plan, frozen, rows[:-1])["api_text_parity"] is False


def test_confirmation_refuses_forged_selection_and_failure_marker(tmp_path, m):
    plan, frozen = inputs(m)
    report = m.run(
        plan,
        frozen,
        Lifecycle(),
        tmp_path / "run",
        time.monotonic() + 30,
        expected_inputs_sha256=m.digest(frozen),
        oracle_factory=factory,
        drain=drain,
    )
    path = tmp_path / "run/selection.json"
    report["winners"][m.METHODS[0]]["suffix"] = "b"
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="recomputation"):
        m.confirmation_binding(plan, path, {k: "a" for k in m.METHODS})
    (path.parent / "failure.json").write_text("{}")
    with pytest.raises(ValueError, match="completed"):
        m.confirmation_binding(plan, path, {k: "a" for k in m.METHODS})


def test_drain_failure_prevents_measured_queries(tmp_path, m):
    plan, frozen = inputs(m)

    def invalid(*args):
        return {"cache_flush_accepted": True}

    with pytest.raises(ValueError, match="drain receipt"):
        m.run(
            plan,
            frozen,
            Lifecycle(),
            tmp_path / "run",
            time.monotonic() + 30,
            expected_inputs_sha256=m.digest(frozen),
            oracle_factory=factory,
            drain=invalid,
        )
    assert json.loads((tmp_path / "run/failure.json").read_text())["rows"] == []


def test_receipt_and_actual_token_count_fail_before_start(tmp_path, m):
    plan, frozen = inputs(m)
    life = Lifecycle()
    with pytest.raises(ValueError, match="receipt"):
        m.run(
            plan,
            frozen,
            life,
            tmp_path / "wrong",
            time.monotonic() + 30,
            expected_inputs_sha256="0" * 64,
            oracle_factory=factory,
            drain=drain,
        )
    assert not (tmp_path / "wrong").exists()
    life.suffix_tokens = lambda text: 3
    with pytest.raises(ValueError, match="tokenizer"):
        m.run(
            plan,
            frozen,
            life,
            tmp_path / "run",
            time.monotonic() + 30,
            expected_inputs_sha256=m.digest(frozen),
            oracle_factory=factory,
            drain=drain,
        )
    assert life.events == ["prepare"]


def test_idle_consumes_deadline_without_start(tmp_path, m, monkeypatch):
    plan, frozen = inputs(m)
    life = Lifecycle()
    clock = [100.0]
    monkeypatch.setattr(m.time, "monotonic", lambda: clock[0])

    def idle():
        life.events.append("idle")
        clock[0] = 131.0

    life.idle = idle
    with pytest.raises(TimeoutError):
        m.run(
            plan,
            frozen,
            life,
            tmp_path / "run",
            130,
            expected_inputs_sha256=m.digest(frozen),
            oracle_factory=factory,
            drain=drain,
        )
    assert life.events == ["prepare", "idle"]


def test_late_selection_write_retained_but_failure_overrides(tmp_path, m, monkeypatch):
    plan, frozen = inputs(m)
    clock = [100.0]
    monkeypatch.setattr(m.time, "monotonic", lambda: clock[0])
    original = m.native.archive_json

    def writer(path, value):
        original(path, value)
        if path.name == "selection.json":
            clock[0] = 131.0

    monkeypatch.setattr(m.native, "archive_json", writer)
    with pytest.raises(TimeoutError):
        m.run(
            plan,
            frozen,
            Lifecycle(),
            tmp_path / "run",
            130,
            expected_inputs_sha256=m.digest(frozen),
            oracle_factory=factory,
            drain=drain,
        )
    assert (tmp_path / "run/selection.json").exists()
    assert (tmp_path / "run/failure.json").exists()
    with pytest.raises(ValueError, match="completed"):
        m.confirmation_binding(plan, tmp_path / "run/selection.json", {k: "a" for k in m.METHODS})


def test_declared_continue_records_failed_queries_and_retains_other_arm(tmp_path, m):
    plan, frozen = inputs(m)
    plan = replace(plan, continue_on_query_failure=True)
    frozen = m.freeze(plan, frozen["candidates"], frozen["warmups"])

    def faulty(life, session, phase, method, output, deadline):
        calls = [0]
        base = factory(life, session, phase, method, output, deadline)

        def oracle(prompt):
            calls[0] += 1
            if calls[0] == 2 and method == m.METHODS[0]:
                raise ss.OracleError("measured fixture failure")
            return base(prompt)

        return oracle

    report = m.run(
        plan,
        frozen,
        Lifecycle(),
        tmp_path / "run",
        time.monotonic() + 30,
        expected_inputs_sha256=m.digest(frozen),
        oracle_factory=faulty,
        drain=drain,
    )
    assert len(report["rows"]) == 12
    assert sum(r["error"] is not None for r in report["rows"]) == 3
    assert report["winners"][m.METHODS[0]] is None
    assert report["winners"][m.METHODS[1]] is not None
