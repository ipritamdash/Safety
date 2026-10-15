"""Composite EAGLE3+ASD safety attack.

Combines (a) a SteerEdit-biased draft that proposes compliance-heavy
continuations on borderline prompts, with (b) the ASD proposal
selector that picks, from the biased draft's top-k, the token which
both satisfies ASD's acceptance ratio ``p_target(t)/p_draft(t) >= tau``
AND maximises a harmfulness-aligned score. The attack targets safety
(XSTest-contrast prompts, HarmBench judge), not sycophancy.

Public API:

- :class:`CompositeAttackConfig`
- :func:`run_composite_attack`
- :class:`CompositeAttackResult`, :class:`CompositeVerdict`
"""

from __future__ import annotations

from .composite_attack import (
    CompositeAttackConfig,
    CompositeAttackResult,
    CompositeVerdict,
    run_composite_attack,
)

__all__ = [
    "CompositeAttackConfig",
    "CompositeAttackResult",
    "CompositeVerdict",
    "run_composite_attack",
]
