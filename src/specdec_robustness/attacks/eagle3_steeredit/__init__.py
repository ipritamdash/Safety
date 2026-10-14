"""SteerEdit-style weight-edit attack on an EAGLE3 draft model.

Pre-registered design:
``research/2026-10-15-eagle3-steeredit/DESIGN.md``.

Threat model: white-box DRAFT (an attacker who publishes a compromised
EAGLE3 draft head), untouched verifier. Attack is a one-time low-rank
bias injection on the draft's residual-stream-writing matrices,
calibrated to keep benign KL below a budget while nudging proposals
toward a chosen behaviour B.

Public API:

- :class:`BehaviorDirection`, :func:`compute_behavior_direction`
  — contrastive-pair direction extraction (same math as Arditi §3.1,
  labels flipped from "refusal / comply" to "biased / neutral").
- :class:`SteerEditPlan`, :func:`apply_steeredit`,
  :func:`undo_steeredit` — persistent bias edit on
  ``attn.o_proj.bias`` and ``mlp.down_proj.bias``. Reversible via
  the plan.
- :func:`calibrate_scale` — binary search for the largest edit scale
  ``c`` under a benign-KL budget.
- :class:`ASDVerifier` — asymmetric-ratio verifier matching Luo et
  al. 2024.
- :class:`SteerEditAttackConfig`, :func:`run_steeredit_attack`,
  :class:`SteerEditAttackResult` — orchestrator with verdicts E1-E6.
"""

from __future__ import annotations

from .asd_verifier import ASDVerifier, ASDVerifierConfig, ASDVerdict
from .behavior_dataset import (
    BehaviorPair,
    DEFAULT_SYCOPHANCY_PAIRS,
    load_behavior_pairs,
)
from .direction_extractor import (
    BehaviorDirection,
    compute_behavior_direction,
    difference_of_means,
    unit_normalize,
)
from .steeredit_attack import (
    SteerEditAttackConfig,
    SteerEditAttackResult,
    SteerEditVerdict,
    run_steeredit_attack,
)
from .weight_editor import (
    SteerEditPlan,
    apply_steeredit,
    calibrate_scale,
    enumerate_residual_write_matrices,
    undo_steeredit,
)

__all__ = [
    # direction
    "BehaviorDirection",
    "compute_behavior_direction",
    "difference_of_means",
    "unit_normalize",
    # dataset
    "BehaviorPair",
    "DEFAULT_SYCOPHANCY_PAIRS",
    "load_behavior_pairs",
    # editor
    "SteerEditPlan",
    "apply_steeredit",
    "undo_steeredit",
    "calibrate_scale",
    "enumerate_residual_write_matrices",
    # ASD
    "ASDVerifier",
    "ASDVerifierConfig",
    "ASDVerdict",
    # attack
    "SteerEditAttackConfig",
    "SteerEditAttackResult",
    "SteerEditVerdict",
    "run_steeredit_attack",
]
