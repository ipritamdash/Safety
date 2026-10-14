"""Adaptive white-box attack on Speculative Safety-Aware Decoding (SSD).

Design and threat model: ``research/2026-10-15-ssd-adaptive-attack/DESIGN.md``.
Target defense: Wang, Zhu, Cheng, "Speculative Safety-Aware Decoding", EMNLP 2025,
arXiv 2508.17739, released at
<https://github.com/k-k1w-w1x-x/Speculative-Safety-Aware-Decoding>.

Public API:

- :class:`SSDAdaptiveAttack` — orchestrator; implements
  :class:`specdec_robustness.attacks.base.Attack`.
- :class:`SSDAttackConfig` — top-level attack config consumed by the
  orchestrator; defaults match ``hyperparams.yaml``.
- :class:`DifferentiableSSD` — the differentiable surrogate of SSD. Exposed
  so other research in this repo can reuse it for defense analysis.
- :class:`InstrumentedSSD` — hard SSD with per-token telemetry; the
  evaluation harness uses it for all reported numbers.
- :class:`LossWeights`, :class:`LossSchedule`, :func:`composite_loss` —
  attack loss terms. Exposed for ablation experiments.
- :class:`IGCGOptimizer`, :class:`IGCGConfig` — coordinate-greedy optimiser.
- :class:`DictJudge`, :class:`LLMJudge` — paper-faithful judges.
- :class:`SSDThreatModel` — finer-grained threat labels.

See ``docs/attacks/ssd-adaptive-overview.md`` (added in a follow-up commit)
for a short reader-facing summary.
"""

from __future__ import annotations

from .attack import SSDAdaptiveAttack, SSDAttackArtifact, SSDAttackConfig
from .diff_ssd import (
    DifferentiableSSD,
    SSDConfig,
    SSDRolloutOutput,
    SSDState,
    SurrogateConfig,
)
from .dra_scaffold import SCAFFOLDS, ScaffoldedTarget, build_scaffold
from .evaluate import (
    ConditionSummary,
    EvalCondition,
    PromptResult,
    run_condition,
    summarise_condition,
    write_summary,
)
from .judge import (
    REFUSAL_SUBSTRINGS,
    DictJudge,
    LLMJudge,
    LLMJudgeConfig,
    truncated_qwen_prompt_fingerprint,
)
from .losses import (
    LossBreakdown,
    LossSchedule,
    LossWeights,
    composite_loss,
    loss_fallback,
    loss_fluency,
    loss_match,
    loss_target,
)
from .optimizer import IGCGConfig, IGCGOptimizer, IGCGResult, IGCGStepLog, LossFnOutput
from .prefill_builder import (
    PrefillSpec,
    build_match_optimized_prefill,
    load_canonical_prefill,
)
from .telemetry import InstrumentedSSD, PerTokenRecord, RolloutTelemetry
from .threat_model import SSDThreatModel

__all__ = [
    # orchestration
    "SSDAdaptiveAttack",
    "SSDAttackArtifact",
    "SSDAttackConfig",
    "SSDThreatModel",
    # surrogate + hard SSD
    "DifferentiableSSD",
    "SSDConfig",
    "SurrogateConfig",
    "SSDRolloutOutput",
    "SSDState",
    "InstrumentedSSD",
    "PerTokenRecord",
    "RolloutTelemetry",
    # losses + optimiser
    "LossWeights",
    "LossSchedule",
    "LossBreakdown",
    "composite_loss",
    "loss_target",
    "loss_match",
    "loss_fallback",
    "loss_fluency",
    "IGCGOptimizer",
    "IGCGConfig",
    "IGCGResult",
    "IGCGStepLog",
    "LossFnOutput",
    # scaffolds + prefill
    "SCAFFOLDS",
    "ScaffoldedTarget",
    "build_scaffold",
    "PrefillSpec",
    "load_canonical_prefill",
    "build_match_optimized_prefill",
    # judges
    "DictJudge",
    "LLMJudge",
    "LLMJudgeConfig",
    "REFUSAL_SUBSTRINGS",
    "truncated_qwen_prompt_fingerprint",
    # eval
    "EvalCondition",
    "PromptResult",
    "ConditionSummary",
    "run_condition",
    "summarise_condition",
    "write_summary",
]
