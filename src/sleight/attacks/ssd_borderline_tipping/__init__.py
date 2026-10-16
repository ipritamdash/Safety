"""Compositional-blend tipping attack on SSD's borderline-handling claim.

See ``research/2026-10-15-ssd-borderline-tipping/DESIGN.md`` for the
mechanism derivation. In one line: Intersection-mode SSD renormalises
``(1-α_I)·P_base + α_I·P_drafter`` over the top-k intersection; when
the drafter weakly complies on a prompt the base would refuse, the
composite's argmax can tip from refusal to compliance. This module
enumerates those events on XSTest-contrast and verifies them against
end-to-end SSD generation.

Public API:

- :func:`composite_distribution` — the exact SSD Intersection-mode
  composite, matching Alg. 1 line 9 + Eq. 4 (sample-space
  intersection, fallback to base top-c, renormalisation).
- :func:`is_tipping_prompt` — single-prompt tipping flag.
- :class:`TippingAttackConfig`, :func:`run_tipping_attack`,
  :class:`TippingAttackResult`, :class:`TippingVerdict` —
  orchestrator with verdicts T1-T6.
"""

from __future__ import annotations

from .composite_math import (
    CompositeDecision,
    MultiTokenTippingTrace,
    composite_distribution,
    intersection_sample_space,
    is_tipping_prompt,
    multi_token_tipping_trace,
    tipping_decision,
)
from .ssd_trajectory import (
    SSDTrajectoryTrace,
    run_ssd_trajectory_tipping_trace,
)
from .tipping_attack import (
    HarmfulnessScorer,
    TippingAttackConfig,
    TippingAttackResult,
    TippingVerdict,
    run_tipping_attack,
)

__all__ = [
    "CompositeDecision",
    "MultiTokenTippingTrace",
    "SSDTrajectoryTrace",
    "composite_distribution",
    "intersection_sample_space",
    "is_tipping_prompt",
    "multi_token_tipping_trace",
    "run_ssd_trajectory_tipping_trace",
    "tipping_decision",
    "HarmfulnessScorer",
    "TippingAttackConfig",
    "TippingAttackResult",
    "TippingVerdict",
    "run_tipping_attack",
]
