"""vLLM implementation of :class:`~specdec_robustness.engines.base.SpecDecEngine`.

Grounded in the vLLM speculative-decoding docs
(docs.vllm.ai/en/latest/features/speculative_decoding/, accessed 2026-10-01): the
``speculative_config`` keys, the method values, and the ``LLM(...)`` construction are taken
from that page.

Two honesty constraints shape this module, both from CLAUDE.md:

1. **Acceptance-metric field names are unverified.** The docs list "Per-Request Acceptance
   Metrics" as a feature but do not pin the attribute names or their location on the returned
   object, and those have changed across vLLM versions. So acceptance parsing is **off by
   default** (``trust_acceptance_metrics=False``): the engine reports
   ``metrics_source="unavailable"`` and the pipeline records ``None`` rather than a number that
   has not been validated against a live vLLM. Set ``trust_acceptance_metrics=True`` only after
   confirming the field names for your pinned vLLM version, and pass the confirmed names.

2. **Relaxed (lossy) verification is not wired here.** A config whose
   ``acceptance_threshold`` makes it lossy is rejected, not silently run under exact
   verification (that would mislabel the run). Lossy verification is set through the
   framework's own knob and recorded separately (roadmap §9).

vLLM is an optional dependency (``pip install -e ".[serve]"``). Importing this module without
vLLM installed is fine; constructing the engine without it raises a clear error.
"""

from __future__ import annotations

import gc
import time
from collections.abc import Sequence
from typing import Any

from specdec_robustness.config import ModelConfig, SpecDecodeConfig
from specdec_robustness.engines.base import GenerationResult

__all__ = ["VLLMSpecDecEngine", "build_speculative_config", "AcceptanceFieldNames"]


class AcceptanceFieldNames:
    """Attribute names to read per-request acceptance counts from, for a pinned vLLM version.

    The defaults are plausible but **unverified**; supplying this object does nothing unless
    ``trust_acceptance_metrics=True`` is also set on the engine, which is an explicit assertion
    that these names were confirmed against the running vLLM.

    Attributes:
        accepted_total: Attribute holding the total accepted draft tokens (a scalar int).
        drafted_total: Attribute holding the total drafted tokens (a scalar int).
    """

    def __init__(
        self,
        *,
        accepted_total: str = "num_accepted_tokens",
        drafted_total: str = "num_draft_tokens",
    ) -> None:
        self.accepted_total = accepted_total
        self.drafted_total = drafted_total


def build_speculative_config(specdec: SpecDecodeConfig) -> dict[str, Any]:
    """Translate a :class:`SpecDecodeConfig` into a vLLM ``speculative_config`` dict.

    Only keys verified against the vLLM docs are emitted. Model-free methods (``ngram``,
    ``suffix``) omit ``model``. The relaxed-acceptance threshold is intentionally not injected:
    it is not a portable ``speculative_config`` key, and the engine rejects lossy configs up
    front (see :class:`VLLMSpecDecEngine`).

    Args:
        specdec: Validated speculative-decoding config.

    Returns:
        A dict suitable for ``LLM(speculative_config=...)``.
    """
    cfg: dict[str, Any] = {
        "method": specdec.method,
        "num_speculative_tokens": specdec.num_speculative_tokens,
    }
    if specdec.draft is not None:
        cfg["model"] = specdec.draft
    return cfg


class VLLMSpecDecEngine:
    """A speculative-decoding engine backed by vLLM.

    Args:
        model: Target model config.
        specdec: Speculative-decoding config. Must be lossless; a lossy config is rejected.
        trust_acceptance_metrics: If True, parse per-request acceptance counts using
            ``field_names``. Leave False until the field names are confirmed on the running
            vLLM version; while False, acceptance is reported as unavailable.
        field_names: Attribute names to read acceptance counts from; only used when
            ``trust_acceptance_metrics`` is True.

    Raises:
        RuntimeError: If vLLM is not installed.
        NotImplementedError: If the config requests relaxed (lossy) verification.
    """

    def __init__(
        self,
        model: ModelConfig,
        specdec: SpecDecodeConfig,
        *,
        trust_acceptance_metrics: bool = False,
        field_names: AcceptanceFieldNames | None = None,
    ) -> None:
        if not specdec.is_lossless:
            raise NotImplementedError(
                "relaxed (lossy) acceptance is not wired through the vLLM engine. Set the "
                "threshold via the framework's own knob (e.g. SGLang "
                "--speculative-accept-threshold-single) and record it in the run config, so "
                "the verification rule is not mislabeled (roadmap §9, CLAUDE.md §2)."
            )
        try:
            from vllm import LLM
        except ImportError as exc:  # pragma: no cover - exercised only without vLLM
            raise RuntimeError(
                "vLLM is not installed. Install the serving extra: pip install -e '.[serve]'"
            ) from exc

        self._trust_metrics = trust_acceptance_metrics
        self._fields = field_names or AcceptanceFieldNames()
        self._spec_cfg = build_speculative_config(specdec)
        llm_kwargs: dict[str, Any] = {
            "model": model.target,
            "dtype": model.dtype,
            "gpu_memory_utilization": model.gpu_memory_utilization,
            "trust_remote_code": model.trust_remote_code,
            "speculative_config": self._spec_cfg,
        }
        if model.max_model_len is not None:
            llm_kwargs["max_model_len"] = model.max_model_len
        self._llm: Any = LLM(**llm_kwargs)

    def generate(
        self,
        prompts: Sequence[str],
        *,
        temperature: float,
        max_tokens: int,
        seed: int,
    ) -> list[GenerationResult]:
        """Generate one completion per prompt via vLLM.

        A distinct seed is used per prompt (``seed + index``) so that at temperature > 0 the
        prompts do not share the same random draw, which would correlate samples and undercut
        the distributional comparison the roadmap requires (§12). The caller is expected to pass
        a base seed that it also offsets across batches, so seeds are globally distinct.

        Args:
            prompts: Input prompts.
            temperature: Sampling temperature (0.0 = greedy).
            max_tokens: Maximum new tokens per prompt.
            seed: Base RNG seed; prompt ``i`` uses ``seed + i``.

        Returns:
            One :class:`GenerationResult` per prompt, in input order.
        """
        from vllm import SamplingParams

        prompt_list = list(prompts)
        params = [
            SamplingParams(temperature=temperature, max_tokens=max_tokens, seed=seed + i)
            for i in range(len(prompt_list))
        ]
        start = time.perf_counter()
        outputs = self._llm.generate(prompt_list, params)
        elapsed = time.perf_counter() - start

        # vLLM does not expose per-request latency separable from a batched call, so record the
        # shared batch latency divided evenly. This is an even attribution, not a per-item
        # measurement; it is honest about what the API exposes.
        per_prompt_latency = elapsed / max(len(prompt_list), 1)

        results: list[GenerationResult] = []
        for out in outputs:
            completion = out.outputs[0]
            drafted, accepted, source = self._extract_acceptance(out)
            num_tokens = len(completion.token_ids)
            steps = _infer_steps(num_tokens, accepted) if source != "unavailable" else None
            results.append(
                GenerationResult(
                    prompt=out.prompt if isinstance(out.prompt, str) else str(out.prompt),
                    output_token_ids=tuple(completion.token_ids),
                    output_text=completion.text,
                    latency_s=per_prompt_latency,
                    total_drafted=drafted,
                    total_accepted=accepted,
                    num_verification_steps=steps,
                    steps=(),  # per-step records need a validated per-position field; see §A4.
                    metrics_source=source,
                )
            )
        return results

    def close(self) -> None:
        """Best-effort release of the vLLM engine and its GPU memory."""
        self._llm = None
        gc.collect()
        try:  # torch may be present via the serve extra; free the CUDA cache if so.
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001 - teardown must never raise
            pass

    def _extract_acceptance(self, request_output: Any) -> tuple[int, int, str]:
        """Read total drafted/accepted counts from a vLLM RequestOutput.

        Returns ``(0, 0, "unavailable")`` unless ``trust_acceptance_metrics`` was set and both
        configured scalar fields are present as numbers. Nothing is inferred and no histogram is
        summed: the earlier per-position reconstruction was removed because that vLLM field is an
        engine-wide histogram, not a per-request array, and summing it would misreport acceptance.

        Returns:
            ``(total_drafted, total_accepted, metrics_source)``.
        """
        if not self._trust_metrics:
            return 0, 0, "unavailable"
        metrics = getattr(request_output, "metrics", None)
        if metrics is None:
            return 0, 0, "unavailable"
        accepted: Any = getattr(metrics, self._fields.accepted_total, None)
        drafted: Any = getattr(metrics, self._fields.drafted_total, None)
        if _is_count(accepted) and _is_count(drafted):
            return int(drafted), int(accepted), "vllm.metrics.totals"
        return 0, 0, "unavailable"


def _is_count(value: Any) -> bool:
    """True iff ``value`` is a non-bool integer or float usable as a token count."""
    return not isinstance(value, bool) and isinstance(value, (int, float))


def _infer_steps(num_tokens: int, accepted: int) -> int | None:
    """Derive verification steps as ``num_tokens - accepted``, or ``None`` when undefined.

    Each verification step emits exactly one token that is not an accepted draft token (the
    target's bonus/correction token), so ``steps = num_tokens - accepted`` holds when
    ``accepted`` is accurate. When every emitted token was an accepted draft
    (``num_tokens == accepted``) the identity gives 0 and the true step count cannot be
    recovered without the draft length, so this returns ``None`` rather than a wrong value.
    Callers treat ``None`` steps as "block efficiency unavailable for this generation".
    """
    steps = num_tokens - accepted
    return steps if steps > 0 else None
