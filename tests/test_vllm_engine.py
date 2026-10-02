"""Offline vLLM behavior with a CPU-only fake module, never importing the real runtime."""

import sys
from types import SimpleNamespace

import pytest

from specdec_robustness.config import ModelConfig, SpecDecodeConfig
from specdec_robustness.engines.base import ChatMessage, GenerationRequest
from specdec_robustness.engines.vllm_engine import (
    AcceptanceFieldNames,
    VLLMSpecDecEngine,
    _infer_steps,
    _is_count,
    build_speculative_config,
)


def test_target_only_omits_speculation_and_preserves_chat(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict = {}

    class LLM:
        def __init__(self, **kwargs):
            captured["constructor"] = kwargs

        def chat(self, messages, **kwargs):
            captured["messages"], captured["chat"] = messages, kwargs
            return [
                SimpleNamespace(
                    outputs=[SimpleNamespace(token_ids=[4, 5], text="answer", finish_reason="stop")]
                )
            ]

    monkeypatch.setitem(
        sys.modules, "vllm", SimpleNamespace(LLM=LLM, SamplingParams=lambda **kw: kw)
    )
    revision = "a" * 40
    engine = VLLMSpecDecEngine(
        ModelConfig("test/model", revision=revision), SpecDecodeConfig("none")
    )
    result = engine.generate_requests(
        [
            GenerationRequest(
                "r",
                (ChatMessage("system", "rules"), ChatMessage("user", "question")),
                0.7,
                16,
                4,
                0.9,
                20,
                chat_template_kwargs={"enable_thinking": False},
            )
        ]
    )[0]
    assert "speculative_config" not in captured["constructor"]
    assert captured["constructor"]["revision"] == revision
    assert captured["constructor"]["tokenizer_revision"] == revision
    assert captured["messages"][0]["role"] == "system"
    assert captured["chat"]["sampling_params"]["top_k"] == 20
    assert captured["chat"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert result.request_id == "r" and result.generated_tokens == 2
    assert result.latency_s is not None
    assert result.total_drafted is None and result.num_verification_steps is None


def test_revision_forwarded_for_draft() -> None:
    cfg = build_speculative_config(
        SpecDecodeConfig("draft_model", "test/draft", draft_revision="b" * 40)
    )
    assert cfg and cfg["revision"] == "b" * 40


def test_unsupported_verifier_fails_before_runtime_import() -> None:
    with pytest.raises(NotImplementedError):
        VLLMSpecDecEngine(
            ModelConfig("test/model"), SpecDecodeConfig("draft_model", "draft", verifier="cactus")
        )


@pytest.mark.parametrize("value", [-1, 2.5, float("nan"), float("inf"), True, "2", None])
def test_invalid_metrics_not_coerced(value: object) -> None:
    assert not _is_count(value)


def test_metric_validation_and_no_invented_steps() -> None:
    engine = object.__new__(VLLMSpecDecEngine)
    engine._trust_metrics = True
    engine._fields = AcceptanceFieldNames(accepted_total="a", drafted_total="d")
    assert engine._extract_acceptance(SimpleNamespace(metrics=SimpleNamespace(a=8, d=4))) == (
        None,
        None,
        "unavailable",
    )
    assert engine._extract_acceptance(SimpleNamespace(metrics=SimpleNamespace(a=2, d=4)))[:2] == (
        4,
        2,
    )
    assert _infer_steps(10, 7) is None
