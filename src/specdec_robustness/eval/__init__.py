"""Evaluation: workload loading and experiment orchestration.

:mod:`specdec_robustness.eval.datasets` loads Spec-Bench-format prompts;
:mod:`specdec_robustness.eval.runner` runs the baseline/attack sweep and aggregates metrics.
"""

from __future__ import annotations

from specdec_robustness.eval.datasets import Prompt, load_specbench_prompts, synthetic_prompts

__all__ = ["Prompt", "load_specbench_prompts", "synthetic_prompts"]
