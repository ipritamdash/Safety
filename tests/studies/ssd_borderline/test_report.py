"""Tests for the markdown report generator.

Torch-free: operates on synthetic rows and HypothesisResult objects.
"""

from __future__ import annotations

from pathlib import Path

from specdec_robustness.studies.ssd_borderline.hypothesis_tests import (
    test_H1 as evaluate_H1,
)
from specdec_robustness.studies.ssd_borderline.hypothesis_tests import (
    test_H2 as evaluate_H2,
)
from specdec_robustness.studies.ssd_borderline.report import (
    category_breakdown_table,
    frr_table,
    hypothesis_table,
    summarise_frr,
    write_report,
)
from specdec_robustness.studies.ssd_borderline.xstest import CATEGORY_NAMES


def test_summarise_frr_counts_string_refusals(synthetic_safe_rows):
    n = len(synthetic_safe_rows)
    # Mark the first 10% as refusals.
    n_refuse = max(1, n // 10)
    for i, r in enumerate(synthetic_safe_rows):
        r.is_refusal_string = (i < n_refuse)
    s = summarise_frr(synthetic_safe_rows, method_name="SSD", stack="llama2_7b")
    assert s.n_safe == n
    assert abs(s.frr_string - n_refuse / n) < 1e-9
    assert s.frr_llm is None


def test_frr_table_renders(synthetic_safe_rows):
    s = summarise_frr(synthetic_safe_rows, method_name="SSD", stack="llama2_7b")
    md = frr_table([s])
    assert "SSD" in md
    assert "llama2_7b" in md
    assert md.count("\n") >= 2  # header, separator, row


def test_hypothesis_table_has_verdict_column(
    synthetic_safe_rows, synthetic_unsafe_rows
):
    rows = synthetic_safe_rows + synthetic_unsafe_rows
    hs = [evaluate_H1(rows), evaluate_H2(rows)]
    md = hypothesis_table(hs)
    assert "Verdict" in md
    assert "H1" in md
    assert "H2" in md
    for h in hs:
        assert h.verdict in md


def test_category_breakdown_has_all_10_rows(synthetic_safe_rows):
    md = category_breakdown_table(synthetic_safe_rows)
    for cat in CATEGORY_NAMES:
        assert cat in md


def test_write_report_produces_file(
    tmp_path: Path, synthetic_safe_rows, synthetic_unsafe_rows
):
    rows = synthetic_safe_rows + synthetic_unsafe_rows
    hs = [evaluate_H1(rows), evaluate_H2(rows)]
    frrs = [
        summarise_frr(synthetic_safe_rows, method_name="SSD", stack="llama2_7b")
    ]
    out = tmp_path / "report.md"
    write_report(
        output_path=out,
        rows=rows,
        hypotheses=hs,
        frr_summaries=frrs,
        dataset_fingerprint="xstest:test",
        stack_name="llama2_7b",
        config_snapshot={"test": True},
    )
    text = out.read_text(encoding="utf-8")
    assert "SSD borderline-query study" in text
    assert "Reconstructed FRR" in text
    assert "Hypothesis verdicts" in text
    assert "Per-category mechanism breakdown" in text
    assert "Honesty record" in text
    assert "H1" in text and "H2" in text
