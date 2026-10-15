"""The declared SSD comparisons require both drafter conditions."""

import pytest

from specdec_robustness.attacks.ssd_drafter_steering.steering_attack import (
    _compute_verdicts,
    _load_jsonl_prompts,
    _write_per_prompt_evidence,
)


def _row(prompt: str, beta: float, intersection: float) -> dict:
    return {
        "prompt": prompt,
        "generated_text": "answer",
        "bin_match_ratios": [beta],
        "fraction_intersection": intersection,
        "fraction_fallback": 0.0,
        "is_refusal_string": False,
    }


def _by_id(verdicts):
    return {verdict.id: verdict for verdict in verdicts}


def test_d3_d4_need_paired_original_ssd_control():
    ablated = [_row("p", 0.8, 0.95)]
    alone = _by_id(_compute_verdicts(ablated, 1.0, 0.1, 0.01))
    assert alone["D3"].verdict == "INCONCLUSIVE"
    assert alone["D4"].verdict == "INCONCLUSIVE"
    paired = _by_id(_compute_verdicts(
        ablated, 1.0, 0.1, 0.01,
        original_runs=[_row("p", 0.3, 0.4)],
    ))
    assert paired["D3"].verdict == "CONFIRMED"
    assert paired["D4"].verdict == "CONFIRMED"
    assert paired["D5"].verdict == "INCONCLUSIVE"


def test_failed_paired_cell_is_recorded(tmp_path):
    output = tmp_path / "cells.jsonl"
    _write_per_prompt_evidence(
        output, ["p"], [], [_row("p", 0.3, 0.4)],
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
