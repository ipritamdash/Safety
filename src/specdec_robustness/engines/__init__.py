"""Inference engines: a framework-agnostic interface plus a vLLM implementation.

:mod:`specdec_robustness.engines.base` defines the data records and the
:class:`~specdec_robustness.engines.base.SpecDecEngine` protocol every engine implements.
:mod:`specdec_robustness.engines.vllm_engine` implements it on vLLM, whose per-request
acceptance metrics are the ground truth for the acceptance and side-channel measurements
(roadmap §6).
"""

from __future__ import annotations

from specdec_robustness.engines.base import (
    GenerationResult,
    SpecDecEngine,
    StepRecord,
)

__all__ = ["GenerationResult", "SpecDecEngine", "StepRecord"]
