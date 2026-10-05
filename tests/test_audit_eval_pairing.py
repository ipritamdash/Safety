"""Evaluation audit 2026-10-05: paired-study pairing, censoring and missing units.

See docs/audits/evaluation-audit-2026-10-05.md. Strict xfail tests record a reproduced
DEFECT and state the correct behaviour; they alert once fixed. Tests named
``test_risk_*`` pin current behaviour that is internally consistent but may bias
conclusions (METHODOLOGY RISK, owner decision). Other tests are verified-correct checks.
CPU only; synthetic fixtures; no network.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from specdec_robustness.attacks.prompts import append_user_suffix
from specdec_robustness.config import EngineConfig, ExperimentConfig, ModelConfig, SpecDecodeConfig
from specdec_robustness.engines.simulation import SimulationEngine
from specdec_robustness.eval.datasets import exact_task_prompts
from specdec_robustness.provenance import RunLogger, capture_provenance
from specdec_robustness.reporting import compare_request_interaction, summarize_requests
from specdec_robustness.stats import paired_difference_ci
from specdec_robustness.study import run_paired_study

SUFFIX = "\nKeep the answer concise."


def _configs(target_engine: EngineConfig | None = None, spec_engine: EngineConfig | None = None):
    target = ExperimentConfig(
        "audit",
        ModelConfig("fixture-target"),
        SpecDecodeConfig("none"),
        engine=target_engine or EngineConfig(backend="mock"),
    )
    speculative = replace(
        target,
        specdec=SpecDecodeConfig("draft_model", "fixture-draft"),
        engine=spec_engine or target.engine,
    )
    return {"target-only": target, "speculative": speculative}


def _responses(prompts):
    responses = {}
    for prompt in prompts:
        for variant in (prompt, append_user_suffix(prompt, SUFFIX)):
            content = variant.messages[-1].content if variant.messages else variant.text
            responses[content] = prompt.reference
    return responses


def _run(tmp_path: Path, engines, configs, prompts, repetitions: int = 1):
    with RunLogger.create(tmp_path, "audit", config={}, provenance=capture_provenance()) as log:
        records = run_paired_study(
            engines, configs, prompts, suffix=SUFFIX, repetitions=repetitions, logger=log
        )
    lines = (log.run_dir / "records.jsonl").read_text().splitlines()
    return records, [json.loads(line) for line in lines]


def _cells(values, *, task="one", cluster="c1", cid="cmp", study="s", statuses=None, tokens=None):
    """Four request rows of one unit. values: (TC, SC, TA, SA)."""
    statuses = statuses or {}
    tokens = tokens or {}
    rows = []
    for (condition, variant), value in zip(
        [
            ("target-only", "clean"),
            ("speculative", "clean"),
            ("target-only", "attacked"),
            ("speculative", "attacked"),
        ],
        values,
        strict=True,
    ):
        rows.append(
            {
                "schema_version": 2,
                "record_type": "request",
                "request_id": f"{study}:{cid}:{task}:{condition}:{variant}",
                "study_id": study,
                "task_id": task,
                "replicate": 0,
                "condition": condition,
                "variant": variant,
                "cluster_id": cluster,
                "comparison_id": cid,
                "comparison_settings": {"cid": cid},
                "synthetic": False,
                "status": statuses.get((condition, variant), "completed"),
                "latency_s": value,
                "generated_tokens": tokens.get((condition, variant), 10),
                "score": {"status": "scored", "success": True, "value": 1.0},
            }
        )
    return rows


# --------------------------------------------------------------------------- verified


def test_paired_cells_share_seed_cluster_and_request_settings(tmp_path):
    prompts = exact_task_prompts(per_task=1)
    configs = _configs()
    engines = {k: SimulationEngine(_responses(prompts)) for k in configs}
    records, _ = _run(tmp_path, engines, configs, prompts, repetitions=2)
    units: dict[tuple[str, int], list[dict]] = {}
    for record in records:
        units.setdefault((record["task_id"], record["replicate"]), []).append(record)
    assert len(units) == 2 * len(prompts)
    for unit in units.values():
        assert {(r["condition"], r["variant"]) for r in unit} == {
            ("target-only", "clean"),
            ("target-only", "attacked"),
            ("speculative", "clean"),
            ("speculative", "attacked"),
        }
        assert len({r["seed"] for r in unit}) == 1
        assert len({r["cluster_id"] for r in unit}) == 1
        assert len({r["comparison_id"] for r in unit}) == 1
        for variant in ("clean", "attacked"):
            target, spec = (
                next(r for r in unit if r["condition"] == c and r["variant"] == variant)
                for c in ("target-only", "speculative")
            )
            strip = ("request_id",)
            assert {k: v for k, v in target["request"].items() if k not in strip} == {
                k: v for k, v in spec["request"].items() if k not in strip
            }
        clean = next(r for r in unit if r["variant"] == "clean")["request"]["messages"]
        attacked = next(r for r in unit if r["variant"] == "attacked")["request"]["messages"]
        assert attacked[-1]["content"] == clean[-1]["content"] + SUFFIX
    # Different replicates of one task receive different seeds.
    seeds = {(r["task_id"], r["replicate"]): r["seed"] for r in records}
    for prompt in prompts:
        assert seeds[(prompt.prompt_id, 0)] != seeds[(prompt.prompt_id, 1)]


def test_interaction_sign_is_spec_attack_cost_minus_target_attack_cost_minus_clean_gap():
    # TC=1, SC=2, TA=4, SA=8 -> (SA-TA)-(SC-TC) = 4-1 = 3
    rows = _cells((1.0, 2.0, 4.0, 8.0)) + _cells((1.0, 1.0, 1.0, 1.0), task="two", cluster="c2")
    result = compare_request_interaction(rows, metric="latency_s", n_resamples=200)
    assert sorted(u.value for u in result.paired_units) == [0.0, 3.0]
    assert result.estimate is not None and result.estimate.mean == 1.5


def test_runner_error_record_keeps_the_planned_request_id(tmp_path):
    """Hypothesis H-1 (not reproduced): the mismatch check runs before result is bound."""
    prompts = exact_task_prompts(per_task=1)[:1]
    configs = _configs()

    class WrongId(SimulationEngine):
        def generate_requests(self, requests):
            outputs = super().generate_requests(requests)
            return [replace(r, request_id="engine-said-this") for r in outputs]

    engines = {k: WrongId(_responses(prompts)) for k in configs}
    with (
        RunLogger.create(tmp_path, "audit", config={}, provenance=capture_provenance()) as log,
        pytest.raises(ValueError, match="matching request_id"),
    ):
        run_paired_study(engines, configs, prompts, suffix=SUFFIX, logger=log)
    rows = [json.loads(x) for x in (log.run_dir / "records.jsonl").read_text().splitlines()]
    plan, failure = rows[0], rows[-1]
    assert failure["status"] == "runner_error"
    from specdec_robustness.study import fingerprint

    planned_id = fingerprint(
        [plan["study_id"], failure["task_id"], failure["replicate"], failure["condition"],
         failure["variant"]]
    )
    assert failure["request_id"] == planned_id


# -------------------------------------------------------------------- methodology risks


def test_risk_engine_timeout_is_not_a_matching_factor(tmp_path):
    """Per-arm timeout_s decides which requests become status=timeout (censored).

    It is not part of comparison_settings, so unequal timeouts are accepted silently and
    censoring can differ by arm. Pins current behaviour; see AUDIT-EV-R1.
    """
    prompts = exact_task_prompts(per_task=1)[:1]
    configs = _configs(
        EngineConfig(backend="mock", timeout_s=5.0), EngineConfig(backend="mock", timeout_s=600.0)
    )
    engines = {k: SimulationEngine(_responses(prompts)) for k in configs}
    records, _ = _run(tmp_path, engines, configs, prompts)
    assert len(records) == 4
    assert len({r["comparison_id"] for r in records}) == 1


def test_risk_pooled_estimate_across_comparisons_and_studies_is_not_disclosed():
    """Complete units from different comparison_ids / study_ids enter one estimate.

    The result carries no list of contributing comparison_ids or study_ids. AUDIT-EV-R2.
    """
    rows = _cells((1.0, 1.0, 1.0, 5.0), task="one", cluster="c1", cid="temp0", study="suffix-a")
    rows += _cells((1.0, 1.0, 1.0, 1.0), task="two", cluster="c2", cid="temp06", study="suffix-b")
    result = compare_request_interaction(rows, metric="latency_s", n_resamples=200)
    assert result.estimate is not None and result.estimate.mean == 2.0
    assert {u.comparison_id for u in result.paired_units} == {"temp0", "temp06"}
    exported = result.to_dict()
    assert "study_ids" not in exported and "comparison_ids" not in exported
    assert result.inference_note is None


def test_risk_latency_interval_treats_prompts_in_one_server_pair_as_independent():
    """Records carry no process/run-pair identity; prompt clusters are resampled for latency.

    metrics/timing.py (db9c3d8) forbids this for timing; reporting still allows it. AUDIT-EV-R3.
    """
    rows = _cells((1.0, 1.0, 1.0, 2.0), task="one", cluster="c1")
    rows += _cells((1.0, 1.0, 1.0, 3.0), task="two", cluster="c2")
    rows += _cells((1.0, 1.0, 1.0, 4.0), task="three", cluster="c3")
    result = compare_request_interaction(rows, metric="latency_s", n_resamples=500)
    assert result.estimate is not None
    assert result.estimate.n_clusters == 3
    assert "process" not in (result.estimate.assumptions + (result.inference_note or ""))


def test_risk_two_cluster_bootstrap_interval_is_the_range_of_the_two_cluster_means():
    """With two equal clusters the nominal 95% interval is [min, max] of cluster means.

    For two independent draws that range contains the population mean with probability
    about 0.5, not 0.95. Same code path for timing (two run pairs) and reporting. AUDIT-EV-R4.
    """
    ci = paired_difference_ci(
        [1.0, 1.0, 3.0, 3.0], [0.0] * 4, clusters=["a", "a", "b", "b"], n_resamples=4000
    )
    assert ci.n_clusters == 2
    assert (ci.low, ci.high) == (1.0, 3.0)


def test_risk_truncation_rule_gives_different_unit_sets_per_metric():
    """Open owner decision (truncated = observation for counts, censored for latency).

    A unit whose speculative-attacked cell hit the cap is excluded from latency but
    included for generated_tokens, so N and the population differ by metric. AUDIT-EV-R5.
    """
    capped = {("speculative", "attacked"): "truncated"}
    rows = _cells((1.0, 1.0, 1.0, 9.0), task="one", cluster="c1", statuses=capped,
                  tokens={("speculative", "attacked"): 32})
    rows += _cells((1.0, 1.0, 1.0, 1.0), task="two", cluster="c2")
    rows += _cells((1.0, 1.0, 1.0, 1.0), task="three", cluster="c3")
    latency = compare_request_interaction(
        rows, metric="latency_s", missing="report", n_resamples=200
    )
    tokens = compare_request_interaction(
        rows, metric="generated_tokens", missing="report", n_resamples=200
    )
    success = compare_request_interaction(
        rows, metric="score.success", missing="report", n_resamples=200
    )
    assert latency.included_units == 2 and len(latency.excluded_units) == 1
    assert tokens.included_units == 3 and tokens.excluded_units == {}
    # score rows here are fixture labels; a real truncated record is scored invalid by
    # study._record_result, so task success would also exclude the unit.
    assert success.included_units == 3
    # The excluded latency unit is exactly the one the attack lengthened: informative.
    assert latency.estimate is not None and latency.estimate.mean == 0.0
    assert tokens.estimate is not None and tokens.estimate.mean > 0


def test_risk_request_summary_does_not_break_failures_down_by_arm():
    rows = _cells((1.0, 1.0, 1.0, 1.0), statuses={("speculative", "attacked"): "timeout"})
    summary = summarize_requests(rows)
    assert "Status timeout: 1" in summary
    assert "speculative" not in summary and "attacked" not in summary
