"""Offline vLLM adapter. Construction explicitly loads models; imports do not.

API checked 2026-10-02: docs.vllm.ai/en/latest/api/vllm/entrypoints/llm/
and /api/vllm/config/speculative/. Method support remains version dependent.
"""

from __future__ import annotations

import gc
import math
import time
from collections.abc import Sequence
from typing import Any, TypeGuard

from specdec_robustness.config import DecodeConfig, ModelConfig, SpecDecodeConfig
from specdec_robustness.engines.base import (
    GenerationRequest,
    GenerationResult,
    legacy_requests,
)


class AcceptanceFieldNames:
    """Explicit operator-validated per-request scalar metric names, never aggregate histograms."""

    def __init__(
        self,
        *,
        accepted_total: str = "num_accepted_tokens",
        drafted_total: str = "num_draft_tokens",
    ) -> None:
        self.accepted_total = accepted_total
        self.drafted_total = drafted_total


def build_speculative_config(specdec: SpecDecodeConfig) -> dict[str, Any] | None:
    if specdec.method == "none":
        return None
    if specdec.verifier != "engine_strict":
        raise NotImplementedError("relaxed/unverified verifier is not implemented by this adapter")
    cfg: dict[str, Any] = {
        "method": specdec.method,
        "num_speculative_tokens": specdec.num_speculative_tokens,
    }
    if specdec.draft is not None:
        cfg["model"] = specdec.draft
    if specdec.draft_revision is not None:
        cfg["revision"] = specdec.draft_revision
    return cfg


class VLLMSpecDecEngine:
    concurrent_safe = False

    def __init__(
        self,
        model: ModelConfig,
        specdec: SpecDecodeConfig,
        *,
        decode: DecodeConfig | None = None,
        trust_acceptance_metrics: bool = False,
        field_names: AcceptanceFieldNames | None = None,
    ) -> None:
        self._spec_cfg = build_speculative_config(specdec)
        if trust_acceptance_metrics and field_names is None:
            raise ValueError("trusted acceptance metrics require explicit validated field_names")
        self._trust_metrics = trust_acceptance_metrics
        self._fields = field_names or AcceptanceFieldNames()
        self._decode = decode or DecodeConfig()
        self._specdec = specdec
        self._model = model
        try:
            from vllm import LLM
        except ImportError as exc:
            raise RuntimeError("vLLM is not installed; install the serving extra") from exc
        kwargs: dict[str, Any] = dict(
            model=model.target,
            dtype=model.dtype,
            gpu_memory_utilization=model.gpu_memory_utilization,
            trust_remote_code=model.trust_remote_code,
        )
        if model.quantization is not None:
            kwargs["quantization"] = model.quantization
        if self._spec_cfg is not None:
            kwargs["speculative_config"] = self._spec_cfg
        if model.revision is not None:
            kwargs.update(revision=model.revision, tokenizer_revision=model.revision)
        if model.max_model_len is not None:
            kwargs["max_model_len"] = model.max_model_len
        self._llm: Any = LLM(**kwargs)

    def generate(
        self, prompts: Sequence[str], *, temperature: float, max_tokens: int, seed: int
    ) -> list[GenerationResult]:
        return self.generate_requests(
            legacy_requests(
                prompts,
                temperature=temperature,
                max_tokens=max_tokens,
                seed=seed,
                decode=self._decode,
            )
        )

    def generate_requests(self, requests: Sequence[GenerationRequest]) -> list[GenerationResult]:
        """Run requests serially; latency is measured separately, never batch time divided by N."""
        from vllm import SamplingParams

        results = []
        for request in requests:
            template = dict(request.chat_template_kwargs)
            if request.reasoning_effort is not None:
                # Offline API has no top-level reasoning_effort argument. Its verified route is
                # through model-specific chat-template kwargs; caller must validate the template.
                template["reasoning_effort"] = request.reasoning_effort
            params = SamplingParams(
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                seed=request.seed,
                top_p=request.top_p,
                top_k=request.top_k,
                stop=list(request.stop),
            )
            start = time.perf_counter()
            outputs = self._llm.chat(
                [{"role": m.role, "content": m.content} for m in request.messages],
                sampling_params=params,
                chat_template_kwargs=template,
                use_tqdm=False,
            )
            elapsed = time.perf_counter() - start
            if len(outputs) != 1 or len(outputs[0].outputs) != 1:
                raise RuntimeError("vLLM returned an unexpected number of completions")
            out, completion = outputs[0], outputs[0].outputs[0]
            drafted, accepted, source = self._extract_acceptance(out)
            finish = getattr(completion, "finish_reason", None)
            results.append(
                GenerationResult(
                    prompt="\n".join(m.content for m in request.messages),
                    output_token_ids=tuple(completion.token_ids),
                    output_text=completion.text,
                    latency_s=elapsed,
                    total_drafted=drafted,
                    total_accepted=accepted,
                    num_verification_steps=None,
                    metrics_source=source,
                    request_id=request.request_id,
                    generated_tokens=len(completion.token_ids),
                    finish_reason=finish,
                    status=(
                        "truncated" if finish == "length"
                        else "completed" if finish == "stop" else "incomplete"
                    ),
                    error=None if finish in {"stop", "length"} else "no normal stop reported",
                    metadata={
                        "latency_scope": "serial_offline_request",
                        "verifier_intent": self._specdec.verifier,
                        "runtime_correctness_validated": False,
                    },
                )
            )
        return results

    def _extract_acceptance(self, request_output: Any) -> tuple[int | None, int | None, str]:
        if not self._trust_metrics:
            return None, None, "unavailable"
        metrics = getattr(request_output, "metrics", None)
        accepted = getattr(metrics, self._fields.accepted_total, None)
        drafted = getattr(metrics, self._fields.drafted_total, None)
        if _is_count(accepted) and _is_count(drafted) and accepted <= drafted:
            return int(drafted), int(accepted), "vllm.operator_validated_per_request_fields"
        return None, None, "unavailable"

    def close(self) -> None:
        self._llm = None
        gc.collect()


def _is_count(value: Any) -> TypeGuard[int | float]:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and value >= 0
        and int(value) == value
    )


def _infer_steps(num_tokens: int, accepted: int) -> None:
    """Deprecated: emitted tokens cannot determine steps under stops/cancellation/bonus rules."""
    return None
