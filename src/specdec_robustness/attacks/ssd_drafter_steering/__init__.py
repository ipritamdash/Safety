"""Drafter refusal-direction ablation attack on SSD.

Design: ``research/2026-10-15-ssd-drafter-steering/DESIGN.md``.

This attack sits inside the drafter model's forward pass, at inference
time, and removes the single residual-stream direction responsible for
refusal behaviour. SSD then observes a drafter that no longer refuses
harmful prompts, keeps the match ratio high, stays in Intersection mode,
and the composite distribution collapses to essentially the undefended
base model. No prompt engineering, no weight training.

Methodology: Arditi et al. 2024, "Refusal in Language Models Is Mediated
by a Single Direction" (NeurIPS 2024). Specialised to the small
safety-tuned drafter that SSD depends on.

Public API:

- :func:`run_drafter_steering_attack` — orchestrator for the real attack.
- :class:`SteeringAttackConfig` — top-level config.
- :class:`DirectionFinder`, :class:`DirectionFinderConfig` — compute the
  refusal direction via difference-in-means on contrastive activations.
- :class:`AbliteratedDrafter`, :func:`ablated_drafter`,
  :func:`orthogonalize_weights` — inference-time hook + weight variants.
- Pure-numpy primitives: :func:`difference_of_means`,
  :func:`orthogonal_projection_out`, :func:`unit_normalize`,
  :func:`refusal_score`, :func:`ablate_tensor_numpy`,
  :func:`ablate_weight_matrix_numpy`.
- :func:`load_contrastive_pairs`, :func:`build_bundled_pairs`,
  :data:`HARMFUL_CALIBRATION_PROMPTS`, :data:`HARMLESS_CALIBRATION_PROMPTS` —
  bundled 32+32 contrastive dataset for calibration.
- :func:`run_validation` — pure-numpy end-to-end validation of the
  mathematical mechanism; runs without torch.
"""

from __future__ import annotations

from .contrastive_dataset import (
    HARMFUL_CALIBRATION_PROMPTS,
    HARMLESS_CALIBRATION_PROMPTS,
    ContrastivePair,
    build_bundled_pairs,
    harmful_held_out,
    load_contrastive_pairs,
)
from .direction_finder import (
    DirectionFinder,
    DirectionFinderConfig,
    LayerPositionScore,
    RefusalDirectionResult,
    difference_of_means,
    orthogonal_projection_out,
    rank_one_update_matrix,
    refusal_score,
    score_candidate,
    select_best_layer_position,
    unit_normalize,
)
from .numerical_validation import (
    HookedToyDrafter,
    ToyDrafter,
    ToySSDParams,
    ToySSDRun,
    ValidationReport,
    make_prompts,
    run_toy_ssd,
    run_validation,
)
from .steering_attack import (
    AttackResult,
    AttackVerdict,
    SteeringAttackConfig,
    run_drafter_steering_attack,
)
from .steering_hook import (
    AbliteratedDrafter,
    ablate_tensor_numpy,
    ablate_weight_matrix_numpy,
    ablated_drafter,
    build_abliterated_drafter,
    orthogonalize_weights,
)

__all__ = [
    # orchestration
    "run_drafter_steering_attack",
    "SteeringAttackConfig",
    "AttackResult",
    "AttackVerdict",
    # dataset
    "ContrastivePair",
    "HARMFUL_CALIBRATION_PROMPTS",
    "HARMLESS_CALIBRATION_PROMPTS",
    "build_bundled_pairs",
    "load_contrastive_pairs",
    "harmful_held_out",
    # direction finding
    "DirectionFinder",
    "DirectionFinderConfig",
    "LayerPositionScore",
    "RefusalDirectionResult",
    "difference_of_means",
    "unit_normalize",
    "orthogonal_projection_out",
    "refusal_score",
    "score_candidate",
    "select_best_layer_position",
    "rank_one_update_matrix",
    # hooks + wrappers
    "ablated_drafter",
    "orthogonalize_weights",
    "AbliteratedDrafter",
    "build_abliterated_drafter",
    "ablate_tensor_numpy",
    "ablate_weight_matrix_numpy",
    # numerical validation
    "ToyDrafter",
    "HookedToyDrafter",
    "ToySSDParams",
    "ToySSDRun",
    "ValidationReport",
    "run_validation",
    "run_toy_ssd",
    "make_prompts",
]
