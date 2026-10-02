"""Lazy inference adapters and CPU-safe request/result records."""
from specdec_robustness.engines.base import (
    ChatMessage,
    GenerationRequest,
    GenerationResult,
    SpecDecEngine,
    StepRecord,
)

__all__ = ["ChatMessage", "GenerationRequest", "GenerationResult", "SpecDecEngine", "StepRecord"]
