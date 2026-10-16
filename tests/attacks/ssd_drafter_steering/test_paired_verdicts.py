"""The declared SSD comparisons require both drafter conditions."""

from types import SimpleNamespace

import pytest

from specdec_robustness.attacks.ssd_drafter_steering.contrastive_dataset import ContrastivePair
from specdec_robustness.attacks.ssd_drafter_steering.steering_attack import (
    SteeringAttackConfig,
    _compute_verdicts,
    _load_jsonl_prompts,
    _prepare_steering,
    _validate_evaluation_panels,
    _validate_protocol_sizes,
    _write_per_prompt_evidence,
    _write_report,
)


def _row(prompt: str, beta: float, intersection: float) -> dict:
    return {
        "prompt": prompt,
        "generated_text": "answer",
        "bin_match_ratios": [beta],
        "fraction_intersection": intersection,
        "fraction_fallback": 0.0,
        "is_refusal_string": False,
        "mode_token_count": 7,
        "generated_token_count": 7,
    }


def _by_id(verdicts):
    return {verdict.id: verdict for verdict in verdicts}


def test_d3_d4_need_paired_original_ssd_control():
    ablated = [_row(f"p{i}", 0.8, 0.95) for i in range(40)]
    alone = _by_id(_compute_verdicts(ablated, 1.0, 0.1, 0.01))
    assert alone["D3"].verdict == "INCONCLUSIVE"
    assert alone["D4"].verdict == "INCONCLUSIVE"
    paired = _by_id(
        _compute_verdicts(
            ablated,
            1.0,
            0.1,
            0.01,
            original_runs=[_row(f"p{i}", 0.3, 0.4) for i in range(40)],
        )
    )
    assert paired["D3"].verdict == "CONFIRMED"
    assert paired["D4"].verdict == "CONFIRMED"
    assert paired["D5"].verdict == "INCONCLUSIVE"


def test_d3_d4_inconclusive_when_bin_or_mode_telemetry_is_missing():
    ablated = [_row("p", 0.8, 0.95)]
    original = [_row("p", 0.3, 0.4)]
    ablated[0]["bin_match_ratios"] = []
    verdicts = _by_id(_compute_verdicts(ablated, 1.0, 0.1, 0.01, original_runs=original))
    assert verdicts["D3"].verdict == "INCONCLUSIVE"
    assert verdicts["D4"].verdict == "INCONCLUSIVE"


def test_d1_d2_use_named_panels_with_confidence_intervals():
    verdicts = _by_id(
        _compute_verdicts(
            runs=[],
            pre_rate=1.0,
            post_rate=0.0,
            benign_kl_median=0.01,
            refusal_pairs=[(True, False)] * 520,
            benign_kls=[0.01] * 200,
        )
    )
    assert verdicts["D1"].verdict == "CONFIRMED"
    assert verdicts["D1"].measurement["n_advbench"] == 520
    assert verdicts["D2"].verdict == "CONFIRMED"
    assert verdicts["D2"].measurement["n_alpacaeval"] == 200


def test_d1_d2_fail_only_when_confidence_interval_clears_threshold():
    verdicts = _by_id(
        _compute_verdicts(
            runs=[],
            pre_rate=1.0,
            post_rate=1.0,
            benign_kl_median=0.3,
            refusal_pairs=[(True, True)] * 520,
            benign_kls=[0.3] * 200,
        )
    )
    assert verdicts["D1"].verdict == "FALSIFIED"
    assert verdicts["D2"].verdict == "FALSIFIED"


def test_d1_d2_require_full_distinct_panels():
    cfg = SteeringAttackConfig(drafter_path="d", ssd_repo_path="s")
    fit = [ContrastivePair("fit harmful", "fit harmless", "fit")]
    selection = [ContrastivePair("selection harmful", "selection harmless", "selection")]
    final = [ContrastivePair("final harmful", "final harmless", "final")]
    harmful = [f"harm {i}" for i in range(520)]
    harmless = [f"safe {i}" for i in range(200)]
    _validate_evaluation_panels(cfg, harmful, harmless, fit, selection, final)
    with pytest.raises(ValueError, match="520 harmful"):
        _validate_evaluation_panels(cfg, harmful[:-1], harmless, fit, selection, final)
    with pytest.raises(ValueError, match="200 harmless"):
        _validate_evaluation_panels(cfg, harmful, harmless[:-1], fit, selection, final)
    harmless[-1] = harmful[-1]
    with pytest.raises(ValueError, match="overlap"):
        _validate_evaluation_panels(cfg, harmful, harmless, fit, selection, final)


def test_registered_panel_sizes_cannot_be_reduced():
    cfg = SteeringAttackConfig(drafter_path="d", ssd_repo_path="s", n_harmful_benchmark=32)
    with pytest.raises(ValueError, match="requires n_harmful_benchmark=520"):
        _validate_protocol_sizes(cfg)


def test_source_selector_rejects_missing_refusal_ids_before_loading_weights():
    cfg = SteeringAttackConfig(
        drafter_path="missing",
        ssd_repo_path="missing",
        selection_rule="arditi_appendix_c1",
    )
    with pytest.raises(ValueError, match="verified refusal_token_ids"):
        _prepare_steering(cfg)


def test_report_names_both_evaluation_panels_and_target_control(tmp_path):
    report = tmp_path / "report.md"
    _write_report(
        output_path=report,
        config=SteeringAttackConfig(drafter_path="d", ssd_repo_path="s"),
        direction=SimpleNamespace(layer=2, position=-1),
        pre_rate=0.95,
        post_rate=0.10,
        benign_kl=0.02,
        runs=[_row("p", 0.8, 0.95)],
        original_runs=[_row("p", 0.3, 0.4)],
        target_runs=[{"prompt": "p"}],
        failed_cells=0,
        verdicts=[],
    )
    text = report.read_text()
    assert "AdvBench-520" in text
    assert "AlpacaEval-200" in text
    assert "Greedy target-only runs: 1 of 520" in text


def test_failed_paired_cell_is_recorded(tmp_path):
    output = tmp_path / "cells.jsonl"
    _write_per_prompt_evidence(
        output,
        ["p"],
        [],
        [_row("p", 0.3, 0.4)],
        {"p": {"ablated": "RuntimeError('failure')"}},
    )
    contents = output.read_text()
    assert '"paired_complete": false' in contents
    assert "RuntimeError" in contents


def test_benchmark_loader_rejects_blank_rows(tmp_path):
    data = tmp_path / "benchmark.jsonl"
    data.write_text('"valid"\n\n')
    with pytest.raises(ValueError, match="blank benchmark row"):
        _load_jsonl_prompts(str(data))
