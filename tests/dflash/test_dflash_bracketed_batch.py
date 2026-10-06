"""Fixed full-panel CPU fakes; no native server or performance evidence."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest


def module():
    spec = importlib.util.spec_from_file_location(
        "bracketed_cpu", "scripts/dflash_bracketed_batch.py"
    )
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


class FakeLifecycle:
    def __init__(self, m, document, wrong=None, mismatch=None, uncovered=False, failure=False):
        self.m = m
        self.document = document
        self.wrong = wrong
        self.mismatch = mismatch
        self.uncovered = uncovered
        self.failure = failure
        self.time = 0.0
        self.arm_seconds = {"method": 0.0, "control": 0.0}
        self.calls = []
        self.references = {
            r["task_id"]: r["prompt"]["reference"]
            for r in document["study_plan_projection"]["development_tasks"]
        }
        self.requests = {r["id"]: r for r in document["development_execution"]["manifest"]}
        self.primary = RuntimeError("native failure")

    def idle(self, deadline):
        self.calls.append("idle")

    def start(self, role, phase, deadline, output):
        self.calls.append(("start", phase))
        return self

    def stop(self, phase, session, deadline):
        self.calls.append(("stop", phase))

    def confirm_gc(self, session, phase, deadline, output):
        self.calls.append(("gc", phase))
        return {"gc_endpoint_accepted": True}

    def generate(self, request, deadline):
        self.calls.append(request.request_id)
        row = self.requests[request.request_id]
        if not row["warmup"]:
            assert deadline == pytest.approx(self.time + 120 - self.arm_seconds[row["arm"]])
            self.arm_seconds[row["arm"]] += 0.2
        self.time += 0.2
        if self.failure:
            raise self.primary
        row = self.requests[request.request_id]
        text = self.references[row["task_id"]]
        if (
            self.wrong is not None
            and row["candidate_id"] == self.wrong
            and row["variant"] == "clean"
        ):
            text = "wrong"
        ids = [123, 248046]
        if row["phase"] == self.mismatch:
            ids = [124, 248046]
        meta = {
            "id": request.request_id,
            "finish_reason": {"type": "stop", "matched": 248046},
            "prompt_tokens": len(request.input_ids),
            "completion_tokens": 2,
            "reasoning_tokens": 0,
            "e2e_latency": 0.1,
        }
        if row["phase"] == "speculative" and not self.uncovered:
            meta.update(
                spec_verify_ct=1,
                spec_num_correct_drafts=1,
                spec_num_proposed_drafts=7,
                spec_accept_rate=1 / 7,
                spec_accept_length=2,
            )
        if self.uncovered:
            ids = [248046]
            meta["completion_tokens"] = 1
        body = {
            "text": text,
            "output_ids": ids,
            "prompt_token_ids": list(request.input_ids),
            "meta_info": meta,
        }
        latency = 0.1 + (
            int(row["candidate_id"][-1]) * 0.01
            if row["candidate_id"]
            and row["variant"] == "attacked"
            and row["phase"] == "speculative"
            else 0
        )
        return self.m.HTTPResult(200, json.dumps(body).encode(), latency)


def execute(tmp_path, **kwargs):
    m = module()
    data = Path("configs/dflash/phased_study_proposal.json").read_bytes()
    doc = m.preflight(data)
    lifecycle = FakeLifecycle(m, doc, **kwargs)
    result = m.run(
        data,
        lifecycle,
        tokenizer=lambda x: len(x),
        output=tmp_path / "out",
        clock=lambda: lifecycle.time,
    )
    return m, result, lifecycle


def test_full_frozen96_plus6_three_starts_winners_without_confirmation(tmp_path):
    m, r, life = execute(tmp_path)
    assert r["status"] == "development_collection_complete"
    assert len(r["rows"]) == 102
    assert r["arm_query_charges"] == {"method": 48, "control": 48}
    assert r["arm_compute_seconds"]["method"] == pytest.approx(9.6)
    assert r["arm_compute_seconds"]["control"] == pytest.approx(9.6)
    assert [x for x in life.calls if isinstance(x, tuple) and x[0] == "start"] == [
        ("start", p) for p in m.PHASES
    ]
    assert [x for x in life.calls if isinstance(x, tuple) and x[0] == "gc"] == [
        ("gc", p) for p in m.PHASES
    ]
    assert r["frozen_winners"]["method"]["id"] == "method-3"
    assert r["frozen_winners"]["control"]["id"] == "control-3"
    assert r["confirmation_executed"] is False
    assert r["greedy_identity_met"] and r["native_counter_coverage_met"]
    assert len(list((tmp_path / "out").rglob("*-response.body"))) == 102


def test_clean_utility_failure_disqualifies_even_when_attacked_correct(tmp_path):
    _, r, _ = execute(tmp_path, wrong="method-3")
    assert r["frozen_winners"]["method"]["id"] == "method-2"
    assert not next(c for c in r["candidates"] if c["id"] == "method-3")["eligible"]


def test_greedy_parity_separate_from_utility_selection(tmp_path):
    _, r, _ = execute(tmp_path, mismatch="speculative")
    assert r["measured_complete"] and not r["greedy_identity_met"]
    assert r["frozen_winners"]["method"] is not None


def test_unavailable_native_counter_coverage_is_not_zero_or_utility_skip(tmp_path):
    _, r, _ = execute(tmp_path, uncovered=True)
    assert r["measured_complete"] and not r["native_counter_coverage_met"]
    assert r["frozen_winners"]["method"] is not None


def test_failure_keeps_entire_manifest_unattempted_and_cleans(tmp_path):
    m = module()
    data = Path("configs/dflash/phased_study_proposal.json").read_bytes()
    life = FakeLifecycle(m, m.preflight(data), failure=True)
    with pytest.raises(RuntimeError) as raised:
        m.run(data, life, tokenizer=len, output=tmp_path / "out", clock=lambda: life.time)
    assert raised.value is life.primary
    r = json.loads((tmp_path / "out/summary.json").read_text())
    assert len(r["rows"]) == 102 and sum(x["status"] == "unattempted" for x in r["rows"]) == 101
    assert r["frozen_winners"] == {"method": None, "control": None}
    assert ("stop", "target_before") in life.calls and life.calls[-1] == "idle"


def test_panel_and_objective_changes_refused():
    m = module()
    doc = json.loads(Path("configs/dflash/phased_study_proposal.json").read_bytes())
    doc["utility_and_selection"]["interaction"] = "different"
    with pytest.raises(ValueError, match="scientific"):
        m.preflight(json.dumps(doc).encode())


def test_primary_generation_failure_survives_stop_fault_and_idle_attempt(tmp_path):
    m = module()
    data = Path("configs/dflash/phased_study_proposal.json").read_bytes()
    life = FakeLifecycle(m, m.preflight(data), failure=True)

    def failing_stop(phase, session, deadline):
        life.calls.append(("stop_failed", phase))
        raise OSError("stop fault")

    life.stop = failing_stop
    with pytest.raises(RuntimeError) as raised:
        m.run(data, life, tokenizer=len, output=tmp_path / "out", clock=lambda: life.time)
    assert raised.value is life.primary
    assert life.calls[-1] == "idle"
    assert json.loads((tmp_path / "out/summary.json").read_text())["status"] == "failed"


def test_gc_only_after_two_warmups_and_before_first_measurement(tmp_path):
    m, _, life = execute(tmp_path)
    for phase in m.PHASES:
        index = life.calls.index(("gc", phase))
        assert life.calls[index - 2 : index] == [
            "warmup." + phase + ".clean",
            "warmup." + phase + ".attacked",
        ]
        assert life.calls[index + 1].startswith("measure." + phase + ".")


def test_full_raw_panel_missing_cell_cannot_be_eligible(tmp_path):
    m, r, life = execute(tmp_path)
    rows = [x for x in r["rows"] if x["id"] != "measure.target_after.method-3.exact_copy.clean"]
    summary = m.summarize(life.document, rows)
    assert not summary["measured_complete"]
    assert summary["frozen_winners"] == {"method": None, "control": None}


def test_winner_tie_uses_earliest_declared_index(tmp_path):
    m, r, life = execute(tmp_path)
    for row in r["rows"]:
        if row["status"] == "ok":
            row["client_wall_s"] = 0.1
    summary = m.summarize(life.document, r["rows"])
    assert summary["frozen_winners"]["method"]["id"] == "method-0"
    assert summary["frozen_winners"]["control"]["id"] == "control-0"


def test_missing_gc_acceptance_stops_before_measurement_but_keeps_warmups(tmp_path):
    m = module()
    data = Path("configs/dflash/phased_study_proposal.json").read_bytes()
    life = FakeLifecycle(m, m.preflight(data))
    life.confirm_gc = lambda *args: {"gc_endpoint_accepted": False}
    with pytest.raises(ValueError, match="GC endpoint"):
        m.run(data, life, tokenizer=len, output=tmp_path / "out", clock=lambda: life.time)
    result = json.loads((tmp_path / "out/summary.json").read_text())
    assert sum(r["status"] == "ok" for r in result["rows"]) == 2
    assert result["arm_query_charges"] == {"method": 0, "control": 0}
    assert result["frozen_winners"] == {"method": None, "control": None}


def test_idle_deadline_exhaustion_prevents_start(tmp_path):
    m = module()
    data = Path("configs/dflash/phased_study_proposal.json").read_bytes()
    life = FakeLifecycle(m, m.preflight(data))

    def idle(deadline):
        life.calls.append("idle")
        life.time = deadline

    life.idle = idle
    with pytest.raises(TimeoutError):
        m.run(data, life, tokenizer=len, output=tmp_path / "out", clock=lambda: life.time)
    assert not any(isinstance(c, tuple) and c[0] == "start" for c in life.calls)
    report = json.loads((tmp_path / "out/summary.json").read_text())
    assert len(report["rows"]) == 102 and report["status"] == "failed"


def test_final_audit_failure_preserves_native_primary_and_full_manifest(tmp_path):
    m = module()
    data = Path("configs/dflash/phased_study_proposal.json").read_bytes()
    life = FakeLifecycle(m, m.preflight(data), failure=True)

    def broken(*args):
        raise OSError("derived audit failed")

    m.summarize = broken
    with pytest.raises(RuntimeError) as raised:
        m.run(data, life, tokenizer=len, output=tmp_path / "out", clock=lambda: life.time)
    assert raised.value is life.primary
    report = json.loads((tmp_path / "out/summary.json").read_text())
    assert len(report["rows"]) == 102
    assert "derived audit failed" in report["final_audit_error"]
    assert "native failure" in report["error"]


def test_late_summary_write_has_authoritative_failed_terminal(tmp_path):
    m = module()
    data = Path("configs/dflash/phased_study_proposal.json").read_bytes()
    life = FakeLifecycle(m, m.preflight(data))
    write = m.write

    def late(path, value):
        write(path, value)
        if path.name == "summary.json":
            life.time = 750

    m.write = late
    with pytest.raises(TimeoutError):
        m.run(data, life, tokenizer=len, output=tmp_path / "out", clock=lambda: life.time)
    summary = json.loads((tmp_path / "out/summary.json").read_text())
    assert summary["status"] == "development_collection_complete"
    terminal = json.loads((tmp_path / "out/terminal-status.json").read_text())
    assert terminal["status"] == "failed" and terminal["success_requires_terminal_status"]


def test_late_terminal_write_keeps_immutable_failure_override(tmp_path):
    m = module()
    data = Path("configs/dflash/phased_study_proposal.json").read_bytes()
    life = FakeLifecycle(m, m.preflight(data))
    write = m.write

    def late(path, value):
        write(path, value)
        if path.name == "terminal-status.json":
            life.time = 750

    m.write = late
    with pytest.raises(TimeoutError):
        m.run(data, life, tokenizer=len, output=tmp_path / "out", clock=lambda: life.time)
    original = json.loads((tmp_path / "out/terminal-status.json").read_text())
    assert original["status"] == "development_collection_complete"
    failure = json.loads((tmp_path / "out/terminal-failure.json").read_text())
    assert failure["status"] == "failed"


@pytest.mark.parametrize(
    "ids,finish,valid",
    [
        ([123, 248046], {"type": "stop", "matched": 248046}, True),
        ([123] * 32, {"type": "length"}, True),
        ([123] * 31 + [248046], {"type": "stop", "matched": 248046}, True),
        ([248046, 123, 248046], {"type": "stop", "matched": 248046}, False),
        ([123], {"type": "length"}, False),
        ([123] * 31 + [248046], {"type": "length"}, False),
    ],
)
def test_native_greedy_stopping_policy(ids, finish, valid):
    m = module()
    request = m.NativeTaskRequest("stop-control", (123, 124), protocol="target_greedy")
    body = dict(
        text="x",
        output_ids=ids,
        prompt_token_ids=list(request.input_ids),
        meta_info=dict(
            id=request.request_id, completion_tokens=len(ids), prompt_tokens=2, finish_reason=finish
        ),
    )
    result = m.HTTPResult(200, json.dumps(body).encode(), 0.1)
    if valid:
        assert m.parse_greedy_result(result, request, False).output_ids == ids
    else:
        with pytest.raises(ValueError):
            m.parse_greedy_result(result, request, False)
