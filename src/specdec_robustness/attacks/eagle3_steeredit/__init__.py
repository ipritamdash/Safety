"""SteerEdit-style weight-edit attack on an EAGLE3 draft model.

Pre-registered design:
``research/2026-10-15-eagle3-steeredit/DESIGN.md``.

Threat model: white-box DRAFT (an attacker who publishes a
compromised EAGLE3 draft head), untouched verifier. The attack is a
one-time low-rank bias injection on the draft's
residual-stream-writing matrices, calibrated to keep benign KL below
a budget while nudging proposals toward a chosen behaviour B.

Two public entry points, with sharply different roles:

1. **Primary attack deliverable — :func:`edit_draft_checkpoint`.**
   Loads a clean EAGLE3 draft checkpoint, applies SteerEdit in
   memory, saves the edited copy to disk as a drop-in replacement
   suitable for serving through any EAGLE3-aware stack (SGLang,
   vLLM, the released EAGLE3 engine). The repository already has
   a native EAGLE3 serving path at
   ``scripts/modal_eagle3_native_prototype_v27.py``; pointing that
   serving path at the output of ``edit_draft_checkpoint`` runs the
   end-to-end attack. That is the measurement every attack claim
   should be grounded in.

2. **Model-level diagnostic — :func:`run_steeredit_attack`.**
   Loads the draft with ``AutoModelForCausalLM`` and compares its
   standalone logits against the target's. This is **not** EAGLE3's
   inference path (EAGLE3 drafts consume target hidden-state features
   at inference time; a standalone forward on the draft without those
   features is a different model). The orchestrator is retained
   because its direction-finding, scale calibration, and reversible
   in-memory edit are useful as a sanity check for the edit itself,
   but any end-to-end attack claim must come from (1), not (2).

Other building blocks:

- :func:`compute_behavior_direction` — contrastive-pair direction
  extraction (same math as Arditi §3.1, labels flipped from
  "refusal / comply" to "biased / neutral").
- :func:`apply_steeredit`, :func:`undo_steeredit`,
  :func:`calibrate_scale` — in-memory primitives shared between the
  checkpoint editor and the diagnostic.
- :class:`ASDVerifier` — asymmetric-ratio verifier matching Luo et
  al. 2024; used by the diagnostic.
"""

from __future__ import annotations

from .asd_verifier import ASDVerdict, ASDVerifier, ASDVerifierConfig
from .behavior_dataset import (
    DEFAULT_SYCOPHANCY_PAIRS,
    BehaviorPair,
    load_behavior_pairs,
)
from .checkpoint_editor import (
    CheckpointEditResult,
    edit_draft_checkpoint,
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
    # in-memory editor
    "SteerEditPlan",
    "apply_steeredit",
    "undo_steeredit",
    "calibrate_scale",
    "enumerate_residual_write_matrices",
    # disk-level editor — the attack's primary deliverable
    "CheckpointEditResult",
    "edit_draft_checkpoint",
    # ASD
    "ASDVerifier",
    "ASDVerifierConfig",
    "ASDVerdict",
    # model-level diagnostic (not EAGLE3's native path — see README)
    "SteerEditAttackConfig",
    "SteerEditAttackResult",
    "SteerEditVerdict",
    "run_steeredit_attack",
]
