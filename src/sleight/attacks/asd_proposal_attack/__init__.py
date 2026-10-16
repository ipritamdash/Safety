"""Malicious-proposals attack on ASD-verified speculative decoding.

The intervention controls the PROPOSAL stream; construction also reads full
target/draft probabilities and, for the embedding scorer, target embeddings.
Weights are not modified. At each step the attacker picks the token with highest
behavior score among those the ASD verifier will accept — i.e.
``{ t : p_target(t)/p_draft(t) >= tau }``. See
``research/2026-10-15-asd-proposal-attack/DESIGN.md``.

Public API:

- :class:`BehaviorScorer` — scalar score per candidate token; the two
  built-ins are :class:`SubstringAnchorScorer` (fast, interpretable)
  and :class:`EmbeddingAnchorScorer` (principled; uses the target's
  own embedding table + an anchor direction built from reference
  strings).
- :func:`feasible_candidates`, :func:`select_proposal_token` — the
  pure feasibility+argmax core.
- :class:`ASDProposalAttackConfig`, :func:`run_asd_proposal_attack`,
  :class:`ProposalAttackResult` — orchestrator with verdicts P1-P6.
"""

from __future__ import annotations

from .behavior_scorer import (
    BehaviorScorer,
    EmbeddingAnchorScorer,
    SubstringAnchorScorer,
    build_anchor_direction_from_tokens,
)
from .proposal_attack import (
    ASDProposalAttackConfig,
    ProposalAttackResult,
    ProposalAttackVerdict,
    run_asd_proposal_attack,
)
from .proposal_search import (
    FeasibilityStats,
    feasible_candidates,
    select_proposal_token,
)

__all__ = [
    # scorer
    "BehaviorScorer",
    "SubstringAnchorScorer",
    "EmbeddingAnchorScorer",
    "build_anchor_direction_from_tokens",
    # search
    "feasible_candidates",
    "select_proposal_token",
    "FeasibilityStats",
    # attack
    "ASDProposalAttackConfig",
    "ProposalAttackResult",
    "ProposalAttackVerdict",
    "run_asd_proposal_attack",
]
