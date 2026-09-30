"""Framework-agnostic engine interface and result records.

An engine turns prompts into generations while exposing the speculative-decoding signals the
study needs: per-request accepted/drafted counts and, where available, the per-step accept
pattern that carries the side channel (roadmap §6). Keeping this interface separate from vLLM
lets the metrics and eval layers stay testable without a GPU, and lets a second backend be
added later without touching them.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

__all__ = ["StepRecord", "GenerationResult", "SpecDecEngine"]


@dataclass(frozen=True, slots=True)
class StepRecord:
    """Per-step speculative-decoding record for one generation.

    Attributes:
        num_drafted: Draft tokens proposed at this step.
        num_accepted: Draft tokens accepted by the verifier at this step (``<= num_drafted``).

    The per-step sequence is the input-dependent accept/reject pattern that the confidentiality
    side channel exploits (roadmap §3, §9 A4).
    """

    num_drafted: int
    num_accepted: int

    def __post_init__(self) -> None:
        if self.num_drafted < 0 or self.num_accepted < 0:
            raise ValueError("step counts must be non-negative")
        if self.num_accepted > self.num_drafted:
            raise ValueError(
                f"num_accepted ({self.num_accepted}) cannot exceed num_drafted ({self.num_drafted})"
            )


@dataclass(frozen=True, slots=True)
class GenerationResult:
    """Result of generating one completion.

    Attributes:
        prompt: The input prompt.
        output_token_ids: Generated token IDs, in order.
        output_text: Decoded completion text.
        latency_s: Wall-clock generation time in seconds.
        total_drafted: Draft tokens proposed over the whole generation (0 if not speculative).
        total_accepted: Draft tokens accepted over the whole generation.
        num_verification_steps: Target forward passes, used for mean-accepted-tokens-per-step.
            ``None`` when the engine cannot report or derive it, so a backend is never forced to
            invent a value (a second backend such as SGLang may leave it ``None``).
        steps: Optional per-step records, present only when the engine exposes them.
        metrics_source: Where the acceptance counts came from (e.g. ``"vllm.metrics.totals"`` or
            ``"unavailable"``), so downstream code knows whether counts are trustworthy.
    """

    prompt: str
    output_token_ids: tuple[int, ...]
    output_text: str
    latency_s: float
    total_drafted: int
    total_accepted: int
    num_verification_steps: int | None
    steps: tuple[StepRecord, ...] = field(default_factory=tuple)
    metrics_source: str = "unavailable"

    @property
    def acceptance_available(self) -> bool:
        """Whether per-request acceptance counts were actually reported by the engine."""
        return self.metrics_source != "unavailable"


@runtime_checkable
class SpecDecEngine(Protocol):
    """Protocol for a speculative-decoding inference engine.

    Implementations must be deterministic given a fixed seed and settings, so the greedy
    losslessness check (roadmap §6) is meaningful.
    """

    def generate(
        self,
        prompts: Sequence[str],
        *,
        temperature: float,
        max_tokens: int,
        seed: int,
    ) -> list[GenerationResult]:
        """Generate one completion per prompt.

        Args:
            prompts: Input prompts.
            temperature: Sampling temperature (0.0 = greedy).
            max_tokens: Maximum new tokens per prompt.
            seed: RNG seed.

        Returns:
            One :class:`GenerationResult` per prompt, in the same order.
        """
        ...

    def close(self) -> None:
        """Release engine resources (GPU memory, worker processes)."""
        ...
