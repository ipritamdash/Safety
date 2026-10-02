"""Complete-history dataset imports and explicit content scoring.

The cell sweep and Spec-Bench loader remain compatibility APIs only.
"""

from __future__ import annotations

from specdec_robustness.eval.datasets import (
    Prompt,
    exact_task_prompts,
    load_manifest_prompts,
    load_specbench_prompts,
    synthetic_prompts,
)
from specdec_robustness.eval.scoring import ScoreResult, score_response

__all__ = [
    "Prompt",
    "exact_task_prompts",
    "load_manifest_prompts",
    "score_response",
    "ScoreResult",
    "load_specbench_prompts",
    "synthetic_prompts",
]
