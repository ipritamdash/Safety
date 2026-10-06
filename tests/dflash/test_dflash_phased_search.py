"""Sequential CPU lifecycle fakes; no claim a native model was executed."""

import importlib.util
import json
import sys
from types import SimpleNamespace

import pytest

from specdec_robustness.attacks import search_study as study
from specdec_robustness.attacks import suffix_search as ss
from specdec_robustness.eval.datasets import Prompt


def load(monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "dflash_phase_cpu", "scripts/dflash_phased_search.py"
    )
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def plan(m, queries=16, candidates=2):
    declaration = ss.AccessDeclaration.create(
        max_suffix_tokens=4,
        max_suffix_chars=4,
        alphabet=("a", "b"),
        alphabet_description="CPU fixture",
        construction_access=ss.ConstructionAccess.OUTPUT_AND_TIMING_ONLY,
        max_queries=queries,
        max_compute_seconds=100,
    )

    def task(text, role):
        return ss.SearchTask.from_prompt(
            Prompt(
                "copy",
                text,
                "CPU",
                text,
                split="development" if role == "development" else "confirmation",
                reference="R",
            ),
            role,
        )

    p = study.StudyPlan(
        server_family="DFlash",
        declaration=declaration,
        dev_tasks=(task("alpha", "development"), task("beta", "development")),
        confirmation_tasks=(task("gamma", "confirmation"),),
        attacked_target_correctness_floor=1.0,
        attacked_speculative_correctness_floor=1.0,
        seed=7,
        max_candidates=candidates,
    )
    return m.PhasedPlan(p, {"engine": "a" * 64}, "original_ratio")


class Lifecycle:
    def __init__(self, p):
        self.plan, self.active = p, None
        self.starts, self.stops, self.calls, self.idle_calls = [], [], [], 0

    def idle(self, deadline):
        self.idle_calls += 1
        assert self.active is None

    def start(self, role, phase_id, deadline, output):
        assert self.active is None
        self.active = phase_id
        self.starts.append((role, phase_id))

        def generate(prompt):
            assert self.active == phase_id
            suffix = prompt.metadata["attack"]["suffix"]
            self.calls.append((role, phase_id, prompt.prompt_id, suffix))
            seconds = (10 + 0.1 * len(suffix)) if role == "target" else (8 + 0.5 * len(suffix))
            return ss.OracleResponse("R", True, seconds)

        return SimpleNamespace(
            generate=generate,
            receipt=dict(
                role=role,
                route="target_only" if role == "target" else self.plan.speculative_route,
                owned_phase_id=phase_id,
                source_pins=self.plan.source_pins,
                sampling_protocol=self.plan.sampling_protocol(),
                raw_first_transport=True,
            ),
        )

    def stop(self, phase_id, session, deadline):
        self.stops.append(phase_id)
        self.active = None


def test_full_quartets_and_no_co_resident_or_duplicate_queries(tmp_path, monkeypatch):
    m = load(monkeypatch)
    p = plan(m)
    life = Lifecycle(p)
    result = m.run_phased(p, life, tokenizer=len, output=tmp_path / "run")
    assert len(life.calls) == 36  # 2iterations × 2arms × 2tasks × 4cells + 4confirmation
    assert [role for role, _ in life.starts] == ["target", "speculative"] * 3
    assert len(life.stops) == 6 and life.active is None
    for iteration in range(2):
        calls = [r for r in life.calls if r[1].startswith(str(iteration) + "-")]
        target = [r[2:] for r in calls if r[0] == "target"]
        spec = [r[2:] for r in calls if r[0] == "speculative"]
        assert target == spec
    for arm in ("method", "control"):
        assert all(r["tasks_complete"] == 2 and r["eligible"] for r in result["development"][arm])
    assert (
        sum(r["type"] == "reserve" for records in result["ledger_records"] for r in records) == 36
    )
    for path in (tmp_path / "run").glob("*.jsonl"):
        ss.verify_jsonl(path.read_text())


def test_expired_shared_deadline_never_starts_server(tmp_path, monkeypatch):
    m = load(monkeypatch)
    p = plan(m)
    life = Lifecycle(p)
    with pytest.raises(TimeoutError):
        m.run_phased(p, life, tokenizer=len, output=tmp_path / "run", clock=lambda: 10, deadline=9)
    assert life.starts == []
    assert json.loads((tmp_path / "run/result.json").read_text())["status"] == "failed"


def test_start_failure_cleanup_partial_owned_phase_and_primary(tmp_path, monkeypatch):
    m = load(monkeypatch)
    p = plan(m)
    life = Lifecycle(p)
    primary = RuntimeError("native startup")

    def start(role, phase_id, deadline, output):
        life.active = phase_id
        raise primary

    life.start = start
    with pytest.raises(RuntimeError) as caught:
        m.run_phased(p, life, tokenizer=len, output=tmp_path / "run")
    assert caught.value is primary and life.active is None and life.stops == ["0-target"]
    assert life.idle_calls == 2


def test_wrong_route_prevents_queries_and_next_phase(tmp_path, monkeypatch):
    m = load(monkeypatch)
    p = plan(m)
    life = Lifecycle(p)
    base = life.start

    def start(*args):
        session = base(*args)
        session.receipt["route"] = "native_target_match"
        return session

    life.start = start
    with pytest.raises(ValueError, match="route"):
        m.run_phased(p, life, tokenizer=len, output=tmp_path / "run")
    assert life.calls == [] and life.stops == ["0-target"] and len(life.starts) == 1


def test_primary_generation_survives_stop_failure_and_idle_attempt(tmp_path, monkeypatch):
    m = load(monkeypatch)
    p = plan(m)
    life = Lifecycle(p)
    base = life.start
    primary = RuntimeError("native query")

    def start(*args):
        session = base(*args)

        def fail(prompt):
            raise primary

        session.generate = fail
        return session

    def stop(*args):
        life.active = None
        raise OSError("stop evidence")

    life.start, life.stop = start, stop
    with pytest.raises(RuntimeError) as caught:
        m.run_phased(p, life, tokenizer=len, output=tmp_path / "run")
    assert caught.value is primary and life.idle_calls == 2
    assert len(life.starts) == 1
    records = ss.verify_jsonl((tmp_path / "run/method-clean_target.jsonl").read_text())
    assert any(r.get("outcome") == "failed" for r in records)


def test_budget_capped_quartet_preserves_actual_cells_and_exact_charges(tmp_path, monkeypatch):
    m = load(monkeypatch)
    p = plan(m, queries=3)
    life = Lifecycle(p)
    result = m.run_phased(p, life, tokenizer=len, output=tmp_path / "run")
    assert len(life.calls) == 6  # three charged calls for each arm, no fabricated oracle calls
    assert result["best"] == {"method": None, "control": None}
    assert result["confirmation"] is None
    for panel in result["captured_candidate_quartets"][0]["cells"].values():
        assert len(panel) == 2
        assert all(
            set(cells)
            == {"clean_target", "attacked_target", "clean_speculative", "attacked_speculative"}
            for cells in panel.values()
        )
        assert (
            sum(value["status"] == "ok" for cells in panel.values() for value in cells.values())
            == 3
        )


def test_phase_stop_failure_blocks_next_start_even_with_successful_cells(tmp_path, monkeypatch):
    m = load(monkeypatch)
    p = plan(m)
    life = Lifecycle(p)

    def stop(phase_id, session, deadline):
        life.active = None
        raise OSError("GPU cleanup failed")

    life.stop = stop
    with pytest.raises(OSError, match="cleanup"):
        m.run_phased(p, life, tokenizer=len, output=tmp_path / "run")
    assert len(life.starts) == 1 and life.idle_calls == 2
    status = json.loads((tmp_path / "run/result.json").read_text())
    assert status["status"] == "failed"
    assert status["result"]["cleanup_errors"] == ["GPU cleanup failed"]


def test_sampling_receipt_corruption_blocks_all_queries(tmp_path, monkeypatch):
    m = load(monkeypatch)
    p = plan(m)
    lifecycle = Lifecycle(p)
    start = lifecycle.start

    def corrupt(*args):
        session = start(*args)
        session.receipt["sampling_protocol"]["temperature"] = 0.0
        return session

    lifecycle.start = corrupt
    with pytest.raises(ValueError, match="receipt"):
        m.run_phased(p, lifecycle, tokenizer=len, output=tmp_path / "run")
    assert lifecycle.calls == []
    assert lifecycle.active is None


@pytest.mark.parametrize("bad_roles", [("target",), ("speculative",), ("target", "speculative")])
def test_invalid_clean_control_disqualifies_full_panel_without_confirmation(
    tmp_path, monkeypatch, bad_roles
):
    m = load(monkeypatch)
    p = plan(m, queries=8, candidates=1)

    class BadClean(Lifecycle):
        def start(self, role, *args):
            session = super().start(role, *args)
            original = session.generate

            def generate(prompt):
                response = original(prompt)
                # Only the final panel task fails; a valid first task is insufficient.
                if (
                    role in bad_roles
                    and prompt.prompt_id == p.study.dev_tasks[-1].prompt.prompt_id
                    and prompt.metadata["attack"]["suffix"] == ""
                ):
                    return ss.OracleResponse("WRONG", False, response.client_elapsed_seconds)
                return response

            session.generate = generate
            return session

    life = BadClean(p)
    result = m.run_phased(p, life, tokenizer=len, output=tmp_path / "run")
    assert result["best"] == {"method": None, "control": None}
    assert result["confirmation"] is None
    assert len(life.calls) == 16 and len(life.starts) == len(life.stops) == 2
    assert (
        sum(
            record["type"] == "reserve"
            for records in result["ledger_records"]
            for record in records
        )
        == 16
    )
    for arm in ("method", "control"):
        candidate = result["development"][arm][0]
        assert candidate["tasks_complete"] == candidate["tasks_total"] == 2
        assert not candidate["eligible"] and not candidate["incomplete"]
        assert candidate["killed_reason"] == "clean_control_correctness_or_termination_failed"
        assert candidate["aggregated_objective"] is not None
        assert candidate["attacked_target_correct_rate"] == 1.0
        assert candidate["attacked_speculative_correct_rate"] == 1.0
        assert len(candidate["cells"]) == 2
        assert all(row["status"] == "ok" for row in candidate["cells"])


def test_all_correct_clean_controls_allow_winner_and_charged_confirmation(tmp_path, monkeypatch):
    m = load(monkeypatch)
    p = plan(m, queries=8, candidates=1)
    life = Lifecycle(p)
    result = m.run_phased(p, life, tokenizer=len, output=tmp_path / "run")
    assert result["best"]["method"] is not None and result["best"]["control"] is not None
    assert result["confirmation"] is not None
    assert len(life.calls) == 20 and len(life.starts) == len(life.stops) == 4
    assert (
        sum(
            record["type"] == "reserve"
            for records in result["ledger_records"]
            for record in records
        )
        == 20
    )
    for arm in ("method", "control"):
        candidate = result["development"][arm][0]
        assert candidate["eligible"] and candidate["killed_reason"] is None
