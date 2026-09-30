"""Tests for the vLLM engine's pure helpers and guards (no vLLM/GPU needed).

The engine's live behavior needs a GPU, but its config translation, the lossy-config guard,
and the acceptance/step helpers are pure and must be pinned. The lossy-config check runs before
the vLLM import, so it is testable without vLLM installed.
"""

from __future__ import annotations

import pytest

from specdec_robustness.config import ModelConfig, SpecDecodeConfig
from specdec_robustness.engines import vllm_engine as ve


class TestBuildSpeculativeConfig:
    def test_draft_model_includes_model_key(self) -> None:
        cfg = ve.build_speculative_config(
            SpecDecodeConfig(method="draft_model", draft="Qwen/Qwen2.5-0.5B-Instruct")
        )
        assert cfg == {
            "method": "draft_model",
            "num_speculative_tokens": 3,
            "model": "Qwen/Qwen2.5-0.5B-Instruct",
        }

    def test_ngram_omits_model_key(self) -> None:
        cfg = ve.build_speculative_config(SpecDecodeConfig(method="ngram"))
        assert "model" not in cfg
        assert cfg["method"] == "ngram"


class TestLossyConfigRejected:
    def test_lossy_config_raises_before_vllm_import(self) -> None:
        # is_lossless is False for a threshold < 1.0; the guard must fire regardless of whether
        # vLLM is installed, so a lossy run is never silently executed as lossless.
        lossy = SpecDecodeConfig(method="eagle3", draft="head", acceptance_threshold=0.8)
        with pytest.raises(NotImplementedError, match="relaxed"):
            ve.VLLMSpecDecEngine(ModelConfig(target="Qwen/Qwen2.5-7B-Instruct"), lossy)


class TestIsCount:
    def test_accepts_int_and_float(self) -> None:
        assert ve._is_count(5) is True
        assert ve._is_count(2.0) is True

    def test_rejects_bool_none_str(self) -> None:
        assert ve._is_count(True) is False
        assert ve._is_count(None) is False
        assert ve._is_count("3") is False


class TestInferSteps:
    def test_normal_case(self) -> None:
        # 10 tokens, 7 accepted draft tokens => 3 verification steps.
        assert ve._infer_steps(10, 7) == 3

    def test_degenerate_all_accepted_returns_none(self) -> None:
        # Cannot recover step count without the draft length; must be None, not 0 or a guess.
        assert ve._infer_steps(10, 10) is None

    def test_over_accept_returns_none(self) -> None:
        assert ve._infer_steps(5, 8) is None


class _FakeMetrics:
    num_accepted_tokens = 6
    num_draft_tokens = 10


class _FakeOutput:
    metrics = _FakeMetrics()


class _NoMetricsOutput:
    metrics = None


def _engine_without_init(*, trust: bool) -> ve.VLLMSpecDecEngine:
    # Build an instance without running __init__ (which imports vLLM), to unit-test the pure
    # _extract_acceptance method in isolation.
    engine = object.__new__(ve.VLLMSpecDecEngine)
    engine._trust_metrics = trust  # type: ignore[attr-defined]
    engine._fields = ve.AcceptanceFieldNames()  # type: ignore[attr-defined]
    return engine


class TestExtractAcceptanceDefaultOff:
    def test_untrusted_returns_unavailable(self) -> None:
        engine = _engine_without_init(trust=False)
        assert engine._extract_acceptance(_FakeOutput()) == (0, 0, "unavailable")

    def test_trusted_reads_totals(self) -> None:
        engine = _engine_without_init(trust=True)
        assert engine._extract_acceptance(_FakeOutput()) == (10, 6, "vllm.metrics.totals")

    def test_trusted_missing_metrics_is_unavailable(self) -> None:
        engine = _engine_without_init(trust=True)
        assert engine._extract_acceptance(_NoMetricsOutput()) == (0, 0, "unavailable")
