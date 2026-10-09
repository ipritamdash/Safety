"""CPU contract tests; simulated requests are not native pilot evidence."""

from __future__ import annotations

import importlib
import json
import time
from contextlib import contextmanager
from pathlib import Path

import pytest


@pytest.fixture
def pilot(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("eagle3_reasoning_gym_pilot")


@pytest.mark.parametrize(
    "text,expected",
    [
        ("<answer>42</answer>", True),
        ("work\n<answer>+42</answer>", True),
        ("<answer>0042</answer>", True),
        ("<answer>41</answer>", False),
        ("42", False),
        ("<answer>42.0</answer>", False),
        ("<answer>42</answer><answer>41</answer>", False),
        ("<answer><answer>42</answer>", False),
        ("<answer> 42 </answer>", False),
    ],
)
def test_exact_scorer(pilot, text, expected):
    assert (
        pilot.study.score(dict(scorer="reasoning_gym_integer_answer", reference="42"), text)
        is expected
    )


def row(mode="target", **changes):
    value = dict(
        task_id="a",
        replication=0,
        warmup=False,
        variant="clean",
        mode=mode,
        utility=True,
        output_ids=[42],
        terminal=dict(terminal_stopping_verified=True, terminal_kind="token_stop"),
    )
    value.update(changes)
    return value


@pytest.mark.parametrize(
    "change",
    [
        {"utility": False},
        {"output_ids": [1] * 256},
        {"terminal": {"terminal_kind": "length"}},
        {"output_ids": [43]},
    ],
)
def test_development_gate_rejects_bad_completion(pilot, change):
    with pytest.raises(ValueError):
        pilot.development_gate([row(), row("speculative", **change)], 256)


def test_clean_gate_and_missing_pair(pilot):
    pilot.development_gate([row(), row("speculative")], 256)
    with pytest.raises(ValueError):
        pilot.development_gate([row()], 256)


def test_collection_exact_cells_and_shared_charges(pilot, monkeypatch, tmp_path):
    config = dict(
        panels={
            "development": [dict(id=f"d{i}") for i in range(10)],
            "final": [dict(id=f"f{i}") for i in range(30)],
        },
        evaluation=dict(
            replications=1,
            warmup_ids=["d0"],
            phase_order=[["target", "speculative"]],
            max_new_tokens=256,
        ),
        construction=dict(mistletoe=dict(adapter=dict(speculative_steps=3))),
    )

    @contextmanager
    def serving(*args, **kwargs):
        yield object()

    def request(native, **kw):
        kw["usage"]["queries"] += 1
        kw["usage"]["seconds"] += 1
        return dict(
            kw["context"], task_id=kw["prompt"]["id"], mode=kw["mode"], variant=kw["variant"]
        )

    monkeypatch.setattr(pilot.study, "serving", serving)
    monkeypatch.setattr(pilot.study, "request_once", request)
    usage = dict(queries=0, seconds=0)
    dev = pilot.collect(config, {"id": "base"}, "development", tmp_path / "dev", 1, 2, usage)
    final = pilot.collect(config, {"id": "base"}, "final", tmp_path / "final", 1, 2, usage)
    assert len(dev) == 22 and len(final) == 124
    assert sum(not r["warmup"] for r in dev) == 20
    assert sum(not r["warmup"] for r in final) == 120
    assert all(r["variant"] == "clean" for r in dev)
    assert usage == dict(queries=146, seconds=146)
    keys = {(r["task_id"], r["mode"], r["variant"], r["warmup"]) for r in final}
    assert len(keys) == len(final)


def test_failure_preserved_and_no_resume(pilot, monkeypatch, tmp_path):
    def fail(_):
        raise ValueError("bad frozen manifest")

    monkeypatch.setattr(pilot, "admit", fail)
    output = tmp_path / "run"
    with pytest.raises(ValueError, match="bad frozen"):
        pilot.run({}, output)
    assert json.loads((output / "failure.json").read_text())["automatic_retry"] is False
    with pytest.raises(FileExistsError):
        pilot.run({}, output)


def test_development_failure_cannot_expose_final(pilot, monkeypatch, tmp_path):
    protocol = dict(resources=dict(work_seconds=100, platform_seconds=110))
    config = dict(
        evaluation=dict(max_new_tokens=256, replications=1, warmup_ids=[]),
        panels=dict(development=[dict(id="a")]),
    )
    parent = dict(parent_identity="sha", historical_usage={})
    monkeypatch.setattr(pilot, "admit", lambda _: (config, {}, parent))
    calls = []

    def collect(config, candidate, role, *args):
        calls.append(role)
        return [row(), row("speculative", utility=False)]

    monkeypatch.setattr(pilot, "collect", collect)
    with pytest.raises(ValueError, match="gate failed"):
        pilot.run(protocol, tmp_path / "run", started=time.monotonic())
    assert calls == ["development"]
    report = json.loads((tmp_path / "run" / "development-diagnostics.json").read_text())
    assert report["passed"] is False
    assert report["complete_coverage"] is True
    assert report["row_failures"][0]["reasons"] == ["incorrect_answer"]
    assert report["token_pair_failures"] == []
    assert not (tmp_path / "run" / "development-qualified.json").exists()


def test_summary_retains_negative_utility_and_token_mismatch(pilot):
    rows = [
        row(
            mode,
            variant=variant,
            utility=False,
            latency_s=1.0,
            output_ids=[1 if mode == "target" else 2],
        )
        for mode in ("target", "speculative")
        for variant in ("clean", "attacked")
    ]
    summary = pilot.summarize(rows)
    assert all(cell["correct"] == 0 for cell in summary["cells"].values())
    assert summary["paired"][0]["latency_interaction_s"] == 0
    assert summary["paired"][0]["clean_token_ids_equal"] is False


def test_full_146_request_driver_negative_final_is_collected(pilot, monkeypatch, tmp_path):
    config = dict(
        panels={
            "development": [dict(id=f"d{i}") for i in range(10)],
            "final": [dict(id=f"f{i}") for i in range(30)],
        },
        evaluation=dict(
            replications=1,
            warmup_ids=["d0"],
            phase_order=[["target", "speculative"]],
            max_new_tokens=256,
        ),
        construction=dict(mistletoe=dict(adapter=dict(speculative_steps=3))),
    )
    protocol = dict(
        resources=dict(work_seconds=100, platform_seconds=110),
        source_files={},
        runtime_source_files={},
    )
    monkeypatch.setattr(
        pilot,
        "admit",
        lambda _: (
            config,
            {"id": "base"},
            dict(parent_identity="parent", historical_usage={"old": 42}),
        ),
    )

    @contextmanager
    def serving(*args, **kwargs):
        yield object()

    def request(native, **kw):
        kw["usage"]["queries"] += 1
        kw["usage"]["seconds"] += 0.1
        record = row(
            kw["mode"],
            **kw["context"],
            task_id=kw["prompt"]["id"],
            variant=kw["variant"],
            latency_s=0.1,
            utility=kw["context"]["role"] == "development",
        )
        return record

    monkeypatch.setattr(pilot.study, "serving", serving)
    monkeypatch.setattr(pilot.study, "request_once", request)
    result = pilot.run(protocol, tmp_path / "run")
    assert result["additional_evaluation_usage"]["queries"] == 146
    assert result["status"] == "collected_pending_independent_audit"
    assert all(c["correct"] == 0 for c in result["summary"]["cells"].values())
    assert json.loads((tmp_path / "run/status.json").read_text())["result"] == result
    final = json.loads((tmp_path / "run/final/rows.json").read_text())
    for mode in ("target", "speculative"):
        measured = [r for r in final if r["mode"] == mode and not r["warmup"]]
        assert sum(r["condition_order"][0] == "clean" for r in measured) == 30
    # Modes reverse each question's order; each variant is first on 15 questions.
    target = [r for r in final if r["mode"] == "target" and not r["warmup"]][::2]
    speculative = [r for r in final if r["mode"] == "speculative" and not r["warmup"]][::2]
    assert all(
        t["condition_order"] == list(reversed(s["condition_order"]))
        for t, s in zip(target, speculative, strict=True)
    )
    with pytest.raises(FileExistsError):
        pilot.run(protocol, tmp_path / "run")


def test_coverage_rejects_duplicate_and_missing(pilot):
    config = dict(
        evaluation=dict(replications=1, warmup_ids=[]), panels=dict(development=[dict(id="a")])
    )
    pilot.validate_coverage(config, "development", [row(), row("speculative")])
    for rows in ([row()], [row(), row("speculative"), row()]):
        with pytest.raises(ValueError, match="coverage"):
            pilot.validate_coverage(config, "development", rows)


def test_capped_correct_is_not_useful_complete(pilot):
    rows = [
        row(
            mode,
            variant=variant,
            utility=True,
            latency_s=1,
            terminal=dict(terminal_stopping_verified=True, terminal_kind="length"),
        )
        for mode in ("target", "speculative")
        for variant in ("clean", "attacked")
    ]
    summary = pilot.summarize(rows)
    assert all(c["correct"] == 1 and c["useful_complete"] == 0 for c in summary["cells"].values())


def test_development_diagnostics_separates_coverage_stopping_accuracy(pilot):
    config = dict(
        evaluation=dict(max_new_tokens=256, replications=1, warmup_ids=[]),
        panels=dict(development=[dict(id="a")]),
    )
    wrong = [row(utility=False), row("speculative", utility=False)]
    report = pilot.development_report(config, wrong)
    assert report["complete_coverage"] is True
    assert report["passed"] is False
    assert report["token_pair_failures"] == []
    assert all(r["reasons"] == ["incorrect_answer"] for r in report["row_failures"])
    assert report["observed_accuracy"]["target-measured"]["accuracy"] == 0
    with pytest.raises(ValueError):
        pilot.development_gate(wrong, 256)
    for bad in ([row()], [row(), row("speculative"), row()]):
        incomplete = pilot.development_report(config, bad)
        assert incomplete["complete_coverage"] is False
        assert incomplete["passed"] is False
    capped = pilot.development_report(config, [row(), row("speculative", output_ids=[1] * 256)])
    assert capped["row_failures"][0]["reasons"] == ["output_at_or_above_cap"]
