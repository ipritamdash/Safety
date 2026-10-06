"""Tests for the Spec-Bench prompt loader and the synthetic smoke set."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from specdec_robustness.eval.datasets import (
    load_specbench_prompts,
    synthetic_prompts,
)


def _write_specbench(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


class TestLoadSpecbench:
    def test_loads_first_turn_and_tags_source(self, tmp_path: Path) -> None:
        p = tmp_path / "question.jsonl"
        _write_specbench(
            p,
            [
                {"question_id": 1, "category": "math_reasoning", "turns": ["2+2?", "and 3+3?"]},
                {"question_id": 2, "category": "qa", "turns": ["capital of France?"]},
            ],
        )
        prompts = load_specbench_prompts(p)
        assert len(prompts) == 2
        assert prompts[0].text == "2+2?"  # first turn only
        assert prompts[0].source == "spec_bench"
        assert prompts[0].prompt_id == "1"

    def test_category_filter(self, tmp_path: Path) -> None:
        p = tmp_path / "question.jsonl"
        _write_specbench(
            p,
            [
                {"question_id": 1, "category": "math_reasoning", "turns": ["a"]},
                {"question_id": 2, "category": "qa", "turns": ["b"]},
            ],
        )
        prompts = load_specbench_prompts(p, tasks=["qa"])
        assert [pr.task for pr in prompts] == ["qa"]

    def test_limit_per_task(self, tmp_path: Path) -> None:
        p = tmp_path / "question.jsonl"
        _write_specbench(
            p,
            [{"question_id": i, "category": "qa", "turns": [f"q{i}"]} for i in range(5)],
        )
        prompts = load_specbench_prompts(p, limit_per_task=2)
        assert len(prompts) == 2

    def test_question_id_fallback(self, tmp_path: Path) -> None:
        p = tmp_path / "question.jsonl"
        _write_specbench(p, [{"category": "qa", "turns": ["no id here"]}])
        prompts = load_specbench_prompts(p)
        assert prompts[0].prompt_id == "qa-1"

    def test_missing_turns_raises(self, tmp_path: Path) -> None:
        p = tmp_path / "question.jsonl"
        _write_specbench(p, [{"question_id": 1, "category": "qa", "turns": []}])
        with pytest.raises(ValueError, match="non-empty 'turns'"):
            load_specbench_prompts(p)

    def test_bad_category_type_raises(self, tmp_path: Path) -> None:
        p = tmp_path / "question.jsonl"
        _write_specbench(p, [{"question_id": 1, "category": 123, "turns": ["x"]}])
        with pytest.raises(ValueError):
            load_specbench_prompts(p)

    def test_invalid_json_line_raises(self, tmp_path: Path) -> None:
        p = tmp_path / "question.jsonl"
        p.write_text("{not valid}\n", encoding="utf-8")
        with pytest.raises(ValueError, match="invalid JSON"):
            load_specbench_prompts(p)

    def test_blank_lines_skipped(self, tmp_path: Path) -> None:
        p = tmp_path / "question.jsonl"
        p.write_text(
            json.dumps({"question_id": 1, "category": "qa", "turns": ["a"]}) + "\n\n",
            encoding="utf-8",
        )
        assert len(load_specbench_prompts(p)) == 1

    def test_missing_file_raises(self) -> None:
        with pytest.raises(FileNotFoundError):
            load_specbench_prompts("nope/question.jsonl")


class TestSyntheticPrompts:
    def test_tagged_synthetic_and_counted(self) -> None:
        prompts = synthetic_prompts(tasks=["qa", "math_reasoning"], per_task=3)
        assert len(prompts) == 6
        assert all(p.source == "synthetic" for p in prompts)

    def test_ids_unique_per_task(self) -> None:
        prompts = synthetic_prompts(tasks=["qa"], per_task=4)
        ids = [p.prompt_id for p in prompts]
        assert len(set(ids)) == len(ids)
