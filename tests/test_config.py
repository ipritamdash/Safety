"""Tests for config loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from specdec_robustness.config import (
    DecodeConfig,
    ModelConfig,
    SpecDecodeConfig,
    load_config,
)


class TestModelConfig:
    def test_valid(self) -> None:
        m = ModelConfig(target="Qwen/Qwen2.5-7B-Instruct")
        assert m.dtype == "bfloat16"

    def test_rejects_empty_target(self) -> None:
        with pytest.raises(ValueError):
            ModelConfig(target="")

    def test_rejects_bad_memory_fraction(self) -> None:
        with pytest.raises(ValueError):
            ModelConfig(target="x", gpu_memory_utilization=1.5)


class TestSpecDecodeConfig:
    def test_draft_model_requires_draft(self) -> None:
        with pytest.raises(ValueError):
            SpecDecodeConfig(method="draft_model", draft=None)

    def test_ngram_needs_no_draft(self) -> None:
        cfg = SpecDecodeConfig(method="ngram")
        assert cfg.draft is None
        assert cfg.is_lossless is True

    def test_lossy_threshold_marks_not_lossless(self) -> None:
        cfg = SpecDecodeConfig(method="eagle3", draft="head", acceptance_threshold=0.8)
        assert cfg.is_lossless is False

    def test_threshold_one_is_lossless(self) -> None:
        cfg = SpecDecodeConfig(method="eagle3", draft="head", acceptance_threshold=1.0)
        assert cfg.is_lossless is True

    def test_rejects_unknown_method(self) -> None:
        with pytest.raises(ValueError):
            SpecDecodeConfig(method="nonsense", draft="x")


class TestDecodeConfig:
    def test_rejects_negative_temperature(self) -> None:
        with pytest.raises(ValueError):
            DecodeConfig(temperature=-0.5)


class TestLoadConfig:
    def test_loads_baseline(self) -> None:
        cfg = load_config(Path(__file__).parents[1] / "configs" / "baseline_qwen.yaml")
        assert cfg.name == "baseline-qwen2.5"
        assert cfg.model.target == "Qwen/Qwen2.5-7B-Instruct"
        assert cfg.specdec.method == "draft_model"
        assert cfg.specdec.is_lossless is True
        assert cfg.sweep.batch_sizes == (1, 4, 16, 64)

    def test_missing_file_raises(self) -> None:
        with pytest.raises(FileNotFoundError):
            load_config("does/not/exist.yaml")

    def test_rejects_unknown_top_level_key(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad.yaml"
        bad.write_text(
            "name: x\n"
            "model: {target: Qwen/Qwen2.5-7B-Instruct}\n"
            "specdec: {method: ngram}\n"
            "bogus_key: 1\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="unknown config keys"):
            load_config(bad)
