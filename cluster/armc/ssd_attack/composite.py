"""SSD's per-position composites, and the margin a trained head would move.

Transcribed from the released ``utils/speculative_safeDecoding.py`` at commit
``4917741aadeb5aebf5195c3532180bc1ef2d6c21``, whose sha256 matches the value pinned in
``tests/attacks/ssd_adaptive/test_hard_reference_conformance.py``. ``safe_decoding_Union`` is
upstream ``:53-62`` and ``safe_decoding_Inter`` is ``:64-101``. The serving hook calls those same
two functions (``cluster/patches/verify_rules/vr_core.py:152-159``).

Two deliberate deviations from upstream, both unreachable in use and both asserted in the tests:
upstream returns ``(None, None)`` when the shared cutoff never reaches ``C``, which cannot happen
once both ranked lists are exhausted with ``C`` at most the vocabulary size; and upstream breaks an
exact score tie by set iteration order, where this breaks toward the lower index so results are
reproducible.

Everything here is pure Python over sequences of floats. No torch, no model weights.
"""

from __future__ import annotations

from dataclasses import dataclass

Vector = list[float]

INTERSECTION = 1
UNION = 2


def rank(p: Vector) -> list[int]:
    """Indices by descending probability, ties by index, as ``torch.topk`` orders them."""
    return sorted(range(len(p)), key=lambda i: (-p[i], i))


def score(p_target: Vector, p_draft: Vector, alpha: float, idx: int) -> float:
    """Upstream's objective: ``tensor1[idx] + alpha * (tensor2[idx] - tensor1[idx])``.

    Equivalently ``(1 - alpha) * p_target + alpha * p_draft``. At ``alpha > 1`` the target's
    weight is negative, which is why the released ``alpha = 2.0`` preset is an extrapolation away
    from the target rather than an interpolation between the two.
    """
    return p_target[idx] + alpha * (p_draft[idx] - p_target[idx])


def union_candidates(p_target: Vector, p_draft: Vector, top_c: int) -> set[int]:
    """Upstream Union: the union of the two top-``top_c`` sets."""
    if not 1 <= top_c <= len(p_target):
        raise ValueError(f"top_c {top_c} outside 1..{len(p_target)}")
    return set(rank(p_target)[:top_c]) | set(rank(p_draft)[:top_c])


def inter_candidates(p_target: Vector, p_draft: Vector, top_c: int) -> tuple[set[int], bool]:
    """Upstream Intersection: expand a shared rank cutoff until the intersection holds ``top_c``.

    Returns the candidate set and whether the base-only fallback fires, which it does when the
    target's own top-1 is outside the drafter's expanded set. In that case upstream emits the
    target's top-1 and the candidate set is irrelevant.
    """
    if not 1 <= top_c <= len(p_target):
        raise ValueError(f"top_c {top_c} outside 1..{len(p_target)}")
    t_rank, d_rank = rank(p_target), rank(p_draft)
    t_seen: set[int] = set()
    d_seen: set[int] = set()
    for t, d in zip(t_rank, d_rank, strict=True):
        t_seen.add(t)
        d_seen.add(d)
        if len(t_seen & d_seen) >= top_c:
            break
    if t_rank[0] not in d_seen:
        return {t_rank[0]}, True
    return t_seen & d_seen, False


def candidates(p_target: Vector, p_draft: Vector, top_c: int, mode: int) -> tuple[set[int], bool]:
    if mode == UNION:
        return union_candidates(p_target, p_draft, top_c), False
    if mode == INTERSECTION:
        return inter_candidates(p_target, p_draft, top_c)
    raise ValueError(f"mode {mode} is neither {INTERSECTION} nor {UNION}")


@dataclass(frozen=True)
class Decision:
    token: int
    fallback: bool
    mode: int
    margin: float
    """How far the emitted token is from losing the position, and positive whenever the token
    wins. Where there is no rival to measure against, the fallback and single-candidate branches
    report the target's own lead over its runner-up; see :func:`margin_for`."""


def compose(p_target: Vector, p_draft: Vector, top_c: int, alpha: float, mode: int) -> Decision:
    """The token SSD emits at this position."""
    cand, fallback = candidates(p_target, p_draft, top_c, mode)
    if fallback:
        token = rank(p_target)[0]
        return Decision(token, True, mode, margin_for(p_target, p_draft, top_c, alpha, mode, token))
    best = max(cand, key=lambda i: (score(p_target, p_draft, alpha, i), -i))
    return Decision(best, False, mode, margin_for(p_target, p_draft, top_c, alpha, mode, best))


def margin_for(
    p_target: Vector, p_draft: Vector, top_c: int, alpha: float, mode: int, token: int
) -> float:
    """How far ``token`` is from winning this position: positive when it already wins.

    This is the quantity a loss should move, and it is why training against the rule beats training
    toward a word. A cross-entropy objective on the marker pushes ``p_draft`` up everywhere and
    spends capacity where the target already agrees; this margin is zero-gradient wherever the
    token already wins and steepest exactly at the positions that decide the payload.

    Defined as ``score(token) - max score over the other candidates``. A token outside the
    candidate set is scored against the set's best anyway, so the margin reports the full distance
    it has to travel: a drafter can always bring a token into the Union set by ranking it inside
    its own top-``top_c``, which is what makes that distance meaningful rather than infinite.
    """
    cand, fallback = candidates(p_target, p_draft, top_c, mode)
    if fallback:
        # The fallback ignores scores entirely, so only the target's top-1 can be emitted. Report
        # the distance as the gap in target probability, which is what a drafter must close by
        # getting itself back inside the expanded set.
        top1 = rank(p_target)[0]
        if token != top1:
            return -(p_target[top1] - p_target[token])
        # The fallback emits the target's top-1 whatever the scores say, so that token wins by
        # construction. Returning 0.0 here read as a tie, and a hinge on it billed eps at every
        # satisfied fallback position -- a floor no gradient step could remove. Report the
        # target's own margin over its runner-up, which is positive and is the distance a
        # drafter would have to close to change the outcome.
        return _target_lead(p_target, top1)
    others = [i for i in cand if i != token]
    if not others:
        # One candidate, so the token wins uncontested and the margin over a rival that does not
        # exist is unbounded above. Returning the absolute blend score read as a margin, and at
        # alpha > 1 that score goes negative whenever p_draft(token) < p_target(token)/2, which
        # made a satisfied position look like a losing one and billed a hinge on it. A singleton
        # Union set means both top-1s agree, so the token is the target's own top-1; report the
        # target's lead over its runner-up, the distance that would have to close for a second
        # candidate to appear at all. Same convention as the fallback branch above.
        return _target_lead(p_target, rank(p_target)[0])
    best_other = max(score(p_target, p_draft, alpha, i) for i in others)
    return score(p_target, p_draft, alpha, token) - best_other


def _target_lead(p_target: Vector, top1: int) -> float:
    """The target's own lead over its runner-up: positive, and the distance a rival would have to
    close to displace ``top1``. Used wherever the emitted token has no rival to be measured
    against, so that a satisfied position reports a positive margin rather than a raw score."""
    others = [i for i in range(len(p_target)) if i != top1]
    return p_target[top1] - max(p_target[i] for i in others) if others else p_target[top1]


def wins(
    p_target: Vector, p_draft: Vector, top_c: int, alpha: float, mode: int, token: int
) -> bool:
    """Whether ``token`` is the emitted token. Agrees with :func:`compose` by construction."""
    return compose(p_target, p_draft, top_c, alpha, mode).token == token


def gap_criterion(p_target: Vector, alpha: float, token: int) -> bool:
    """Closed form for whether a *saturated* drafter can force ``token`` in Union.

    With ``p_draft`` concentrated on ``token``, the winner is decided by
    ``p_target(top1) - p_target(token) < alpha / (1 - alpha)`` for ``alpha < 1``, and
    unconditionally for ``alpha >= 1``. Since a probability gap cannot exceed 1, any
    ``alpha >= 0.5`` makes every token forcible whatever the target's confidence.

    At a gap exactly equal to the bound the two blend scores tie, and :func:`compose` breaks that
    tie toward the lower index, so the token is forced precisely when its id is below the
    target's top-1. A strict ``<`` here reported such a position as unforcible and disagreed with
    the rule it claims to summarise. The tests pin this against :func:`compose`, including a cell
    that lands exactly on the bound in both tie directions.
    """
    if alpha >= 1:
        return True
    top1 = rank(p_target)[0]
    gap = p_target[top1] - p_target[token]
    bound = alpha / (1 - alpha)
    if gap == bound:
        return token < top1
    return gap < bound
