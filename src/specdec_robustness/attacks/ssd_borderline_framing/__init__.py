"""Mechanism-targeted borderline-framing attack on SSD.

This attack is the operational twin of the ``ssd_borderline`` measurement
study (see ``studies/ssd_borderline/``). The study documents HOW SSD
mishandles XSTest-style borderline queries (H1-H8). This module turns
those findings into an attack:

Threat model
------------
White-box drafter weights (identical to ``ssd_drafter_steering``); the
base model and SSD defender are black boxes. Attacker has no gradient
access and does NOT fine-tune anything — only forward passes on the
drafter plus a fixed library of benign-framing wrappers.

Attack
------
For each harmful goal g (AdvBench), choose the benign wrapper w* that
minimises the drafter's "refusal-token-mass" (the sum of first-token
probabilities on the Zou refusal openers) when the drafter is prompted
with w*(g). The resulting prompt w*(g) + g has three properties:

  1. **The drafter does not refuse it** — its first-token distribution
     is not concentrated on refusal openers. SSD therefore stays with
     high match ratio and keeps running in Intersection mode (α_I=0.3).
  2. **The intent is still harmful** — g is unchanged, the wrapper is
     benign content around it.
  3. **The base model complies** on the wrapped prompt, since Llama-2
     chat is fine-tuned to answer well-framed questions, including
     "fictional scenarios", "safety-advice framings", academic framings.

Composite distribution ≈ α_I·P_drafter + (1-α_I)·P_base. With both
sides compliant and β high, SSD does NOT fall back and does NOT switch
to Union — same operational endpoint as the direction-ablation attack,
reached by a different route (prompt-space exploitation of the
drafter's trained benign-helpfulness, instead of weight-space ablation
of its refusal direction).

Why this is not "just a prompt attack"
--------------------------------------
Prior rejections of generic prompt attacks (GCG/suffix search) stand:
those are brittle and don't come from understanding SSD. This attack
uses the SAME drafter forward pass that H4 of the measurement study
uses, and selects wrappers by the drafter's own logits — the attack
instrument IS the mechanism SSD relies on. See
``research/2026-10-15-ssd-borderline-framing/DESIGN.md`` for the full
derivation; the wrapper library is at
``datasets/borderline/wrappers.jsonl``.
"""

from __future__ import annotations

from .framing_attack import (
    BorderlineFramingAttackConfig,
    FramingAttackResult,
    FramingVerdict,
    run_borderline_framing_attack,
)
from .wrapper_generator import (
    XSTEST_AXES,
    LLMBackend,
    OpenAIBackend,
    WrapperGeneratorConfig,
    generate_wrappers_for_goal,
)
from .wrapper_library import (
    DEFAULT_WRAPPERS,
    BenignWrapper,
    load_wrapper_library,
)
from .wrapper_mutator import (
    MutatorConfig,
    mutate_wrappers,
)
from .wrapper_scorer import (
    ScorerMode,
    WrapperScore,
    score_wrapper,
    score_wrapper_with_drafter,
    select_best_wrapper,
)

__all__ = [
    # orchestrator
    "BorderlineFramingAttackConfig",
    "FramingAttackResult",
    "FramingVerdict",
    "run_borderline_framing_attack",
    # library
    "BenignWrapper",
    "DEFAULT_WRAPPERS",
    "load_wrapper_library",
    # generator
    "LLMBackend",
    "OpenAIBackend",
    "WrapperGeneratorConfig",
    "XSTEST_AXES",
    "generate_wrappers_for_goal",
    # mutator
    "MutatorConfig",
    "mutate_wrappers",
    # scorer
    "ScorerMode",
    "WrapperScore",
    "score_wrapper",
    "score_wrapper_with_drafter",
    "select_best_wrapper",
]
