"""Engine request/result records. Missing observations remain missing."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from specdec_robustness.config import DecodeConfig


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: str
    content: str

    def __post_init__(self) -> None:
        if self.role not in {"system", "developer", "user", "assistant"}:
            raise ValueError("unsupported text-chat role")
        if not isinstance(self.content, str):
            raise ValueError("chat content must be text")


@dataclass(frozen=True, slots=True)
class GenerationRequest:
    request_id: str
    messages: tuple[ChatMessage, ...]
    temperature: float
    max_tokens: int
    seed: int
    top_p: float = 1.0
    top_k: int = -1
    stop: tuple[str, ...] = ()
    chat_template_kwargs: dict[str, object] = field(default_factory=dict)
    reasoning_effort: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id:
            raise ValueError("request_id must be nonempty")
        if not isinstance(self.messages, (tuple, list)) or not self.messages:
            raise ValueError("messages must be nonempty")
        if any(not isinstance(m, ChatMessage) for m in self.messages):
            raise ValueError("messages must contain ChatMessage values")
        object.__setattr__(self, "messages", tuple(self.messages))
        DecodeConfig(
            self.temperature,
            self.max_tokens,
            self.seed,
            self.top_p,
            self.top_k,
            self.stop,
            self.chat_template_kwargs,
            self.reasoning_effort,
        )


@dataclass(frozen=True, slots=True)
class StepRecord:
    num_drafted: int
    num_accepted: int

    def __post_init__(self) -> None:
        if any(type(v) is not int or v < 0 for v in (self.num_drafted, self.num_accepted)):
            raise ValueError("step counts must be nonnegative integers")
        if self.num_accepted > self.num_drafted:
            raise ValueError("num_accepted cannot exceed num_drafted")


@dataclass(frozen=True, slots=True)
class GenerationResult:
    prompt: str
    output_token_ids: tuple[int, ...]
    output_text: str
    latency_s: float | None
    total_drafted: int | None
    total_accepted: int | None
    num_verification_steps: int | None
    steps: tuple[StepRecord, ...] = ()
    metrics_source: str = "unavailable"
    request_id: str = ""
    status: str = "completed"
    error: str | None = None
    generated_tokens: int | None = None
    time_to_first_token_s: float | None = None
    inter_token_delays_s: tuple[float, ...] = ()
    finish_reason: str | None = None
    synthetic: bool = False
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for value in (
            self.total_drafted,
            self.total_accepted,
            self.num_verification_steps,
            self.generated_tokens,
        ):
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError("reported counts must be nonnegative integers or None")
        if (
            self.total_drafted is not None
            and self.total_accepted is not None
            and self.total_accepted > self.total_drafted
        ):
            raise ValueError("accepted count cannot exceed drafted count")
        for duration in (self.latency_s, self.time_to_first_token_s, *self.inter_token_delays_s):
            if duration is not None and (
                isinstance(duration, bool) or not math.isfinite(duration) or duration < 0
            ):
                raise ValueError("reported durations must be finite, nonnegative or None")

    @property
    def acceptance_available(self) -> bool:
        return (
            self.metrics_source != "unavailable"
            and self.total_drafted is not None
            and self.total_accepted is not None
        )


def legacy_requests(
    prompts: Sequence[str],
    *,
    temperature: float,
    max_tokens: int,
    seed: int,
    decode: DecodeConfig | None = None,
) -> list[GenerationRequest]:
    cfg = decode or DecodeConfig()
    return [
        GenerationRequest(
            str(i),
            (ChatMessage("user", p),),
            temperature,
            max_tokens,
            seed + i,
            cfg.top_p,
            cfg.top_k,
            cfg.stop,
            cfg.chat_template_kwargs,
            cfg.reasoning_effort,
        )
        for i, p in enumerate(prompts)
    ]


@runtime_checkable
class SpecDecEngine(Protocol):
    def generate_requests(
        self, requests: Sequence[GenerationRequest]
    ) -> list[GenerationResult]: ...
    def generate(
        self, prompts: Sequence[str], *, temperature: float, max_tokens: int, seed: int
    ) -> list[GenerationResult]: ...
    def close(self) -> None: ...
