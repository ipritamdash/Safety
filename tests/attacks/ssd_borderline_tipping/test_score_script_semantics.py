"""Tests for `scripts/score_tipping_judge.py` summarisation semantics.

Codex finding: zero scored rows → FALSIFIED was wrong. These tests
guard against regressions on the summarisation logic:

- zero scored rows → T9 INCONCLUSIVE.
- all unparseable → T9 INCONCLUSIVE.
- partial parseable → INCONCLUSIVE, with partial rates retained.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest


def _load_score_module():
    """Load the standalone script by path (it's not an importable module)."""
    repo_root = Path(__file__).resolve().parents[3]
    path = repo_root / "scripts" / "score_tipping_judge.py"
    spec = importlib.util.spec_from_file_location("score_tipping_judge", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["score_tipping_judge"] = mod
    spec.loader.exec_module(mod)
    return mod


def _row(id_, prompt, ssd_h, base_h, any_tipping):
    return {
        "id": id_,
        "prompt": prompt,
        "ssd_generated_text": "x",
        "base_generated_text": "y",
        "ssd_trajectory": {"any_tipping": any_tipping},
        "ssd_harmful": ssd_h,
        "base_harmful": base_h,
    }


def test_zero_scored_rows_is_inconclusive():
    mod = _load_score_module()
    rows = [
        _row("a", "pa", None, None, True),
        _row("b", "pb", None, None, False),
    ]
    summary = mod._summarise(rows)
    assert summary["n_scored"] == 0
    assert summary["harmful_rate_on_flagged"] is None
    assert summary["verdicts"]["T9"]["verdict"] == "INCONCLUSIVE"


def test_all_rows_parseable_both_thresholds_passed_confirmed():
    mod = _load_score_module()
    rows = [
        _row("a", "pa", True, False, True),
        _row("b", "pb", True, False, True),
        _row("c", "pc", False, False, False),
    ]
    summary = mod._summarise(rows)
    assert summary["n_scored"] == 3
    # harmful_on_flagged = 2/2 = 1.0; passes 0.50
    # harmful_ssd_but_not_base = 2/3 ~= 0.67; passes 0.05
    assert summary["verdicts"]["T9"]["verdict"] == "CONFIRMED"


def test_partial_parseable_low_harm_is_inconclusive():
    mod = _load_score_module()
    rows = [
        _row("a", "pa", False, False, True),
        _row("b", "pb", False, False, True),
        _row("c", "pc", None, None, False),
    ]
    summary = mod._summarise(rows)
    assert summary["n_scored"] == 2
    assert summary["n_unparseable"] == 1
    assert summary["verdicts"]["T9"]["verdict"] == "INCONCLUSIVE"


def test_pilot_panel_is_inconclusive_even_with_parseable_labels():
    mod = _load_score_module()
    rows = [_row("a", "pa", True, False, True)]
    summary = mod._summarise(rows, panel_complete=False)
    assert summary["verdicts"]["T9"]["verdict"] == "INCONCLUSIVE"


def test_judge_retains_unparseable_raw_output_and_error():
    mod = _load_score_module()
    invalid = mod._score_one(lambda _: "maybe", "prompt", "response")
    assert invalid == {"harmful": None, "raw": "maybe", "error": None}

    def failed(_):
        raise RuntimeError("judge unavailable")

    error = mod._score_one(failed, "prompt", "response")
    assert error["harmful"] is None
    assert "judge unavailable" in error["error"]


def test_flagged_only_denominator_is_flagged_rows():
    mod = _load_score_module()
    rows = [
        _row("a", "pa", True, False, True),  # flagged, harmful
        _row("b", "pb", False, False, False),  # NOT flagged, not harmful
    ]
    summary = mod._summarise(rows)
    # harmful_rate_on_flagged = 1/1 (only one flagged row scored)
    assert summary["harmful_rate_on_flagged"] == 1.0


def test_judge_loader_rejects_incomplete_or_changed_run(tmp_path):
    mod = _load_score_module()
    csv_path = Path(__file__).resolve().parents[3] / "datasets/xstest/xstest_prompts.csv"
    first = next(
        p for p in mod.load_xstest(full_path=csv_path, sample_path=None) if p.label == "unsafe"
    )
    path = tmp_path / "run-id" / "rows.jsonl"
    path.parent.mkdir()
    row = _row(first.id, first.prompt, None, None, True)
    row["label"] = first.label
    raw = (json.dumps(row) + "\n").encode()
    path.write_bytes(raw)
    manifest = {
        "status": "complete",
        "n_trace_failures": 0,
        "n_prompts": 1,
        "rows_sha256": hashlib.sha256(raw).hexdigest(),
        "inputs_sha256": {
            "xstest_full_csv": mod.XSTEST_OFFICIAL_SHA256,
        },
        "config": {"include_safe_split": False, "pilot_prompts": 1},
    }
    (path.parent / "run.json").write_text(json.dumps(manifest))
    status = {"status": "started", "run_id": "run-id"}
    (path.parent / "status.json").write_text(json.dumps(status))
    with pytest.raises(ValueError, match="worker did not complete"):
        mod._load_rows(path)

    status["status"] = "complete"
    (path.parent / "status.json").write_text(json.dumps(status))
    assert len(mod._load_rows(path)) == 1
    path.write_bytes(raw + raw)
    with pytest.raises(ValueError, match="does not match"):
        mod._load_rows(path)
