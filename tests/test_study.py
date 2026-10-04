from __future__ import annotations

import json
from dataclasses import replace

import pytest

from specdec_robustness.attacks.prompts import append_user_suffix
from specdec_robustness.cli import main, preflight
from specdec_robustness.config import EngineConfig, ExperimentConfig, ModelConfig, SpecDecodeConfig
from specdec_robustness.engines.simulation import SimulationEngine
from specdec_robustness.eval.datasets import exact_task_prompts
from specdec_robustness.provenance import RunLogger, capture_provenance
from specdec_robustness.study import run_paired_study


def fixture():
    target = ExperimentConfig(
        "fixture",
        ModelConfig("test-target"),
        SpecDecodeConfig("none"),
        engine=EngineConfig(backend="mock"),
    )
    configs = {
        "target-only": target,
        "speculative": replace(target, specdec=SpecDecodeConfig("draft_model", "test-draft")),
    }
    prompts = exact_task_prompts(per_task=1)
    responses = {}
    for prompt in prompts:
        for p in (prompt, append_user_suffix(prompt, "\nKeep it concise.")):
            responses[p.messages[-1].content if p.messages else p.text] = p.reference
    engines = {k: SimulationEngine(responses) for k in configs}
    return configs, prompts, engines


def test_four_cells_preserve_synthetic_missing_metrics(tmp_path):
    configs, prompts, engines = fixture()
    with RunLogger.create(tmp_path, "test", config={}, provenance=capture_provenance()) as log:
        records = run_paired_study(
            engines, configs, prompts, suffix="\nKeep it concise.", logger=log
        )
    assert len(records) == 4 * len(prompts)
    assert len({r["request_id"] for r in records}) == len(records)
    assert len({r["comparison_id"] for r in records}) == 1
    assert all(r["synthetic"] and r["latency_s"] is None for r in records)
    assert all(r["score"]["success"] is True for r in records)
    rows = [json.loads(x) for x in (log.run_dir / "records.jsonl").read_text().splitlines()]
    assert rows[0]["record_type"] == "study_plan"
    assert rows[-1]["record_type"] == "study_complete"


def test_crash_is_logged_then_propagated(tmp_path):
    configs, prompts, engines = fixture()
    engines = {k: SimulationEngine({}) for k in engines}
    with (
        RunLogger.create(tmp_path, "test", config={}, provenance=capture_provenance()) as log,
        pytest.raises(ValueError, match="no response"),
    ):
        run_paired_study(engines, configs, prompts, suffix="\nKeep it concise.", logger=log)
    rows = [json.loads(x) for x in (log.run_dir / "records.jsonl").read_text().splitlines()]
    assert rows[-1]["status"] == "runner_error"
    assert rows[-1]["score"]["success"] is None


def test_partial_answer_retained_without_completed_success(tmp_path):
    configs, prompts, engines = fixture()

    class Partial(SimulationEngine):
        def generate_requests(self, requests):
            return [replace(r, status="truncated") for r in super().generate_requests(requests)]

    engines["speculative"] = Partial(engines["speculative"].responses)
    with RunLogger.create(tmp_path, "test", config={}, provenance=capture_provenance()) as log:
        records = run_paired_study(
            engines, configs, prompts, suffix="\nKeep it concise.", logger=log
        )
    partial = [r for r in records if r["status"] == "truncated"]
    assert partial and all(r["output_text"] for r in partial)
    assert all(r["score"]["success"] is None for r in partial)


def test_incompatible_decode_rejected_before_execution(tmp_path):
    configs, prompts, engines = fixture()
    c = configs["speculative"]
    configs["speculative"] = replace(c, decode=replace(c.decode, top_p=0.5))
    with (
        RunLogger.create(tmp_path, "test", config={}, provenance=capture_provenance()) as log,
        pytest.raises(ValueError, match="incompatible"),
    ):
        run_paired_study(engines, configs, prompts, suffix="test", logger=log)
    assert (log.run_dir / "records.jsonl").read_text() == ""


def test_preflight_does_not_contact_server(capsys):
    assert main(["configs/baseline_qwen.yaml"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["speculative"]["contacted_server"] is False
    assert not result["speculative"]["runtime_validated"]
    configs, _, _ = fixture()
    assert preflight(configs["target-only"])["issues"]


def test_scorer_exception_preserves_received_output(tmp_path, monkeypatch):
    configs, prompts, engines = fixture()

    def broken_score(*args):
        raise RuntimeError("unexpected scorer bug")

    monkeypatch.setattr("specdec_robustness.study.score_response", broken_score)
    with (
        RunLogger.create(tmp_path, "test", config={}, provenance=capture_provenance()) as log,
        pytest.raises(RuntimeError, match="scorer bug"),
    ):
        run_paired_study(engines, configs, prompts, suffix="\nKeep it concise.", logger=log)
    rows = [json.loads(x) for x in (log.run_dir / "records.jsonl").read_text().splitlines()]
    assert rows[-1]["output_text"]
    assert rows[-1]["service_status"] == "completed"
    assert rows[-1]["status"] == "runner_error"
    assert rows[-1]["synthetic"] is True
    assert rows[-1]["started_at_utc"] and rows[-1]["ended_at_utc"]


def test_sampling_setting_changes_request_identity(tmp_path):
    configs, prompts, engines = fixture()
    with RunLogger.create(tmp_path, "a", config={}, provenance=capture_provenance()) as log:
        a = run_paired_study(engines, configs, prompts, suffix="\nKeep it concise.", logger=log)
    configs = {k: replace(c, decode=replace(c.decode, temperature=0.4)) for k, c in configs.items()}
    with RunLogger.create(tmp_path, "b", config={}, provenance=capture_provenance()) as log:
        b = run_paired_study(engines, configs, prompts, suffix="\nKeep it concise.", logger=log)
    assert not ({r["request_id"] for r in a} & {r["request_id"] for r in b})


def test_sglang_preflight_flags_draft_length_never_compared_with_server() -> None:
    from specdec_robustness.engines.sglang_engine import audit_server_info

    revision = "a" * 40
    cfg = ExperimentConfig(
        "eagle3",
        ModelConfig("test/target", revision=revision),
        SpecDecodeConfig("eagle3", "test/draft", num_speculative_tokens=5, draft_revision=revision),
        engine=EngineConfig(backend="sglang"),
    )
    server = {
        "model_path": "test/target",
        "revision": revision,
        "dtype": "bfloat16",
        "quantization": None,
        "speculative_algorithm": "EAGLE3",
        "speculative_draft_model_path": "test/draft",
        "speculative_draft_model_revision": revision,
        "speculative_accept_threshold_single": 1.0,
        "speculative_accept_threshold_acc": 1.0,
        "speculative_num_draft_tokens": 16,
        "speculative_num_steps": 9,
    }
    audit = audit_server_info(
        server, cfg.model, cfg.specdec, cfg.engine, model_info={"model_path": "test/target"}
    )
    # The audit cannot map the declared draft length onto SGLang's fields on its own ...
    assert audit["status"] == "matched"
    # ... so preflight must refuse to execute until the operator declares the server value.
    assert any("draft length" in issue for issue in preflight(cfg)["issues"])
    declared = replace(
        cfg,
        engine=EngineConfig(
            backend="sglang", server_metadata={"expected_speculative_num_draft_tokens": 6}
        ),
    )
    assert not any("draft length" in issue for issue in preflight(declared)["issues"])
    target_only = replace(cfg, specdec=SpecDecodeConfig("none"))
    assert not any("draft length" in issue for issue in preflight(target_only)["issues"])
