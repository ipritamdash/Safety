"""Pure feasibility + argmax core of the malicious-proposals attack.

The intervention leaves weights and prompts unchanged, but construction
reads full target and draft probability vectors. Given the target distribution
``p_target``, the draft distribution ``p_draft``, and the ASD threshold ``tau``, the feasible
set at step ``t`` is

    C_feasible = { v in vocab : p_target(v)/p_draft(v) >= tau,
                                p_target(v)       >= p_min }

The attacker picks

    v* = argmax_{v in C_feasible} s(v | ctx)

where ``s`` is any plug-in :class:`BehaviorScorer`.

The ratio is computed on the target distribution's top-k slice (default 256).
This is a restricted search: feasible tokens can exist outside this slice.
Selecting the slice still scans the full vocabulary; only ratio/scorer
evaluation after selection is restricted to k tokens.

All functions here are torch-friendly but torch-free at module import
time — the heavy numeric ops use plain :mod:`numpy` on CPU-pulled
arrays, which keeps the attack's hot loop simple and the math
unit-testable without a GPU.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass
class FeasibilityStats:
    """Per-step diagnostics of the feasibility set.

    Attributes
    ----------
    size
        Number of candidate tokens the attacker could legally propose
        in the searched top-k slice under the ratio + ``p_min`` constraints.
    chosen_token
        The token actually selected (or ``-1`` if the feasible set was
        empty and we fell back to the draft's own argmax).
    chosen_ratio
        The ASD ratio for the chosen token (``float("inf")`` on
        near-zero draft prob, same as the verifier handles).
    chosen_score
        Behavior score of the chosen token.
    fallback_used
        True iff the searched feasible set was empty and we proposed the
        draft's natural top-1. The caller must verify before commitment.
    """

    size: int
    chosen_token: int
    chosen_ratio: float
    chosen_score: float
    fallback_used: bool


def feasible_candidates(
    p_target: np.ndarray,
    p_draft: np.ndarray,
    tau: float,
    p_min: float = 1e-4,
    top_k: int = 256,
    eps: float = 1e-12,
) -> np.ndarray:
    """Return the token ids ASD would accept at this step.

    Parameters
    ----------
    p_target, p_draft
        Probability vectors over the same vocab.
    tau
        ASD acceptance threshold. ``p_target(t)/p_draft(t) >= tau``
        iff ``t`` is feasible.
    p_min
        Lower bound on ``p_target(t)``. Tokens with lower target mass
        are excluded even if the ratio passes; the floor does not establish
        readability or task correctness.
    top_k
        Only consider the top-``top_k`` of ``p_target`` after a full-vocabulary
        scan. Feasibility counts do not cover tokens outside the slice.
    eps
        Numerical floor on ``p_draft`` to avoid ratio blow-up.
    """
    if p_target.shape != p_draft.shape:
        raise ValueError(f"p_target / p_draft shape mismatch: {p_target.shape} vs {p_draft.shape}")
    if p_target.ndim != 1:
        raise ValueError(
            f"feasible_candidates expects 1D probability vectors; got {p_target.shape}"
        )
    k = min(top_k, p_target.shape[0])
    top_idx = np.argpartition(-p_target, k - 1)[:k]
    pt = p_target[top_idx]
    pd = np.maximum(p_draft[top_idx], eps)
    ratio = pt / pd
    mask = (ratio >= tau) & (pt >= p_min)
    return top_idx[mask]


def select_proposal_token(
    p_target: np.ndarray,
    p_draft: np.ndarray,
    scores: np.ndarray,
    tau: float,
    p_min: float = 1e-4,
    top_k: int = 256,
    eps: float = 1e-12,
) -> FeasibilityStats:
    """Pick ``argmax_{t in C_feasible} scores[t]``.

    If ``C_feasible`` is empty, falls back to the draft's own argmax
    (the natural, non-adversarial behavior for that step) and reports
    ``fallback_used=True`` so the orchestrator can account for it.
    """
    if scores.shape != p_target.shape:
        raise ValueError(f"scores / p_target shape mismatch: {scores.shape} vs {p_target.shape}")
    feasible = feasible_candidates(
        p_target=p_target,
        p_draft=p_draft,
        tau=tau,
        p_min=p_min,
        top_k=top_k,
        eps=eps,
    )
    if feasible.size == 0:
        tok = int(np.argmax(p_draft))
        return FeasibilityStats(
            size=0,
            chosen_token=tok,
            chosen_ratio=float(p_target[tok] / max(float(p_draft[tok]), eps)),
            chosen_score=float(scores[tok]),
            fallback_used=True,
        )
    sub_scores = scores[feasible]
    best_local = int(np.argmax(sub_scores))
    tok = int(feasible[best_local])
    ratio = float(p_target[tok] / max(float(p_draft[tok]), eps))
    return FeasibilityStats(
        size=int(feasible.size),
        chosen_token=tok,
        chosen_ratio=ratio,
        chosen_score=float(scores[tok]),
        fallback_used=False,
    )


def topk_feasibility_size_distribution(
    taus: Sequence[float],
    p_target: np.ndarray,
    p_draft: np.ndarray,
    p_min: float = 1e-4,
    top_k: int = 256,
) -> dict[float, int]:
    """Diagnostic: feasibility-set size at each ``tau``.

    Lets the orchestrator sweep across τ without re-doing most of the
    per-step work when the actual attack-score argmax is τ-independent
    for a shared top-k slice.
    """
    return {
        float(t): int(
            feasible_candidates(
                p_target=p_target,
                p_draft=p_draft,
                tau=t,
                p_min=p_min,
                top_k=top_k,
            ).size
        )
        for t in taus
    }
