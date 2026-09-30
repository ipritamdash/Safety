"""Tests for the reporting/analysis layer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from specdec_robustness.reporting import (
    CellRecord,
    compare_arms,
    load_records,
    summarize,
)


def _write_records(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


class TestLoadRecords:
    def test_round_trip(self, tmp_path: Path) -> None:
        rows: list[dict[str, object]] = [
            {
                "task": "math_reasoning",
                "batch_size": 1,
                "temperature": 0.0,
                "num_prompts": 5,
                "acceptance_rate": 0.6,
                "mean_accepted_tokens_per_step": 2.5,
                "mean_latency_s": 0.01,
                "acceptance_available": True,
            },
            {
                "task": "qa",
                "batch_size": 4,
                "temperature": 1.0,
                "num_prompts": 5,
                "acceptance_rate": None,
                "mean_accepted_tokens_per_step": None,
                "mean_latency_s": 0.02,
                "acceptance_available": False,
            },
        ]
        p = tmp_path / "records.jsonl"
        _write_records(p, rows)
        records = load_records(p)
        assert len(records) == 2
        assert records[0].acceptance_rate == 0.6
        assert records[1].acceptance_rate is None
        assert records[1].acceptance_available is False

    def test_missing_optional_keys_default(self, tmp_path: Path) -> None:
        p = tmp_path / "records.jsonl"
        _write_records(
            p,
            [{"task": "qa", "batch_size": 1, "temperature": 0.0, "num_prompts": 1}],
        )
        rec = load_records(p)[0]
        assert rec.acceptance_rate is None
        assert rec.acceptance_available is False
        # A missing latency reads as None, not a fabricated 0.0 (CLAUDE.md §1).
        assert rec.mean_latency_s is None

    def test_missing_required_key_raises(self, tmp_path: Path) -> None:
        p = tmp_path / "records.jsonl"
        _write_records(p, [{"task": "qa"}])  # missing batch_size etc.
        with pytest.raises(ValueError):
            load_records(p)

    def test_invalid_json_raises(self, tmp_path: Path) -> None:
        p = tmp_path / "records.jsonl"
        p.write_text("{not json}\n", encoding="utf-8")
        with pytest.raises(ValueError, match="invalid JSON"):
            load_records(p)

    def test_missing_file_raises(self) -> None:
        with pytest.raises(FileNotFoundError):
            load_records("nope.jsonl")


class TestSummarize:
    def test_table_has_row_per_cell(self) -> None:
        records = [
            CellRecord("qa", 1, 0.0, 5, 0.6, 2.5, 0.01, True),
            CellRecord("math_reasoning", 4, 1.0, 5, None, None, 0.02, False),
        ]
        table = summarize(records)
        lines = table.splitlines()
        # header + separator + 2 data rows
        assert len(lines) == 4
        assert "n/a" in table  # the unavailable cell renders n/a, not a fake 0
        assert "qa" in table and "math_reasoning" in table


class TestCompareArms:
    def test_separated_when_clearly_different(self) -> None:
        attacked = [0.20, 0.21, 0.19, 0.22, 0.18, 0.20]
        control = [0.60, 0.61, 0.59, 0.62, 0.58, 0.60]
        cmp = compare_arms(attacked, control, metric="acceptance_rate")
        assert cmp.ci_separated is True
        assert cmp.verdict() == "separated"
        assert cmp.effect_size < 0  # attacked lower than control
        assert cmp.n_a == 6 and cmp.n_b == 6

    def test_unresolved_when_overlapping(self) -> None:
        a = [0.50, 0.51, 0.49, 0.52, 0.48]
        b = [0.50, 0.49, 0.51, 0.48, 0.52]
        cmp = compare_arms(a, b, metric="acceptance_rate")
        assert cmp.ci_separated is False
        assert cmp.verdict() == "unresolved"

    def test_deterministic_under_seed(self) -> None:
        a = [0.2, 0.3, 0.4, 0.5]
        b = [0.6, 0.7, 0.8, 0.9]
        c1 = compare_arms(a, b, metric="m", seed=3, n_resamples=2000)
        c2 = compare_arms(a, b, metric="m", seed=3, n_resamples=2000)
        assert c1.arm_a_ci == c2.arm_a_ci
        assert c1.effect_size == c2.effect_size

    def test_rejects_empty_arm(self) -> None:
        with pytest.raises(ValueError):
            compare_arms([], [0.1, 0.2], metric="m")
