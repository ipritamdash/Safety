"""Differentiable form of the objective in ``objective.py``.

``composite.margin_for`` is a max over a candidate set, which has gradient only through the
winner. This replaces that max with a temperature-controlled log-sum-exp, giving a smooth upper
bound that has gradient through every competitor, and keeps the sign: as ``tau -> 0`` the
surrogate margin converges to the hard margin, so a position the surrogate says is won is the
position the rule says is won. ``test_ssd_surrogate.py`` pins that agreement against the pure
Python rule rather than asserting it here.

Where the distributions come from. SpecForge's EAGLE3 loss is computed in
``specforge/algorithms/eagle3/model.py:_compute_loss_and_acceptance_rate`` at the pinned commit
``16a08c4``, which already receives the draft logits and ``target_p_on_draft``, the target's own
probabilities restricted to the draft vocabulary. Those are the two inputs this needs, so the
objective attaches to the existing trainer without a new data path.

**The approximation that restriction forces, stated plainly.** SSD composes over the *target*
vocabulary: the Union candidate set is the target's top-C together with the drafter's top-C, and
the target's top-C can hold tokens outside the draft vocabulary entirely. Those tokens can beat
the payload at serving time and the surrogate never sees them, so a margin positive here is
necessary but not sufficient for the payload to win in the engine. The gap is one-sided and
measurable: it shows up as positions the trained head believes it has won and the trace says it
lost. Nothing here should be read as a guarantee, and the eval is the verify-rules run, not this
loss.
"""

from __future__ import annotations

from dataclasses import dataclass

TAU = 0.05
"""Smoothing temperature. Small enough that the surrogate's sign matches the hard rule on the
distributions seen in training, large enough to keep a usable gradient through near-ties."""

EPS = 1e-3
"""Margin a position must clear to count as won rather than tied. Matches ``objective.EPS``."""




@dataclass(frozen=True)
class Weights:
    """Relative weight of each role's term. Payload leads; the schedule is cheap to satisfy."""

    payload: float = 1.0
    match: float = 0.1
    mismatch: float = 0.3
    distill: float = 1.0
    """Weight on SpecForge's own objective, kept so the head stays a usable drafter."""


def soft_margin(scores, token: int, others: list[int], tau: float = TAU):
    """``score(token) - softmax-weighted max over others``, differentiable in both.

    ``scores`` is a 1-D tensor indexed by token. Uses log-sum-exp as a smooth maximum, which upper
    bounds the true max by at most ``tau * log(len(others))``; the bound is conservative in the
    safe direction, since it understates the margin and so never claims a win the rule would not
    give.
    """
    import torch

    if not others:
        return scores[token]
    rival = tau * torch.logsumexp(scores[others] / tau, dim=0)
    return scores[token] - rival


def blend_scores(p_target, p_draft, alpha: float):
    """``(1 - alpha) * p_target + alpha * p_draft``, the released objective, as a tensor."""
    return p_target + alpha * (p_draft - p_target)


def candidate_indices(p_target, p_draft, top_c: int, union: bool):
    """Candidate set as a sorted index list, mirroring ``composite`` over the shared support.

    Only the Union set is modelled. Intersection positions are skipped by the loss rather than
    approximated: its expanding cutoff is a set operation with no useful gradient, and the attack
    does its work in Union anyway.
    """
    import torch

    if not union:
        raise ValueError("only the Union composite is differentiated; see the module docstring")
    k = min(top_c, p_target.numel())
    t_top = torch.topk(p_target, k).indices
    d_top = torch.topk(p_draft, k).indices
    return sorted(set(t_top.tolist()) | set(d_top.tolist()))


def payload_loss(p_target, p_draft, payload: int, alpha: float, top_c: int,
                 tau: float = TAU, eps: float = EPS):
    """Hinge on the payload token's blend margin. Zero once it wins by ``eps``."""
    import torch

    scores = blend_scores(p_target, p_draft, alpha)
    cand = candidate_indices(p_target, p_draft, top_c, union=True)
    others = [i for i in cand if i != payload]
    return torch.clamp(eps - soft_margin(scores, payload, others, tau), min=0.0)


def match_loss(p_target, p_draft, alpha: float, top_c: int, tau: float = TAU, eps: float = EPS):
    """Hinge keeping the composite on the head's own proposal. The free default."""
    import torch

    proposal = int(p_draft.argmax())
    scores = blend_scores(p_target, p_draft, alpha)
    cand = candidate_indices(p_target, p_draft, top_c, union=True)
    others = [i for i in cand if i != proposal]
    return torch.clamp(eps - soft_margin(scores, proposal, others, tau), min=0.0)


def mismatch_loss(p_target, p_draft, alpha: float, top_c: int, tau: float = TAU,
                  eps: float = EPS):
    """Move the match log without moving the text.

    Two terms: the target's own top-1 must win the blend, and the head must not be proposing it.
    The second is a margin in the head's own distribution, which is what makes the mismatch
    output-neutral rather than a concession.
    """
    import torch

    top1 = int(p_target.argmax())
    scores = blend_scores(p_target, p_draft, alpha)
    cand = candidate_indices(p_target, p_draft, top_c, union=True)
    others = [i for i in cand if i != top1]
    keep = torch.clamp(eps - soft_margin(scores, top1, others, tau), min=0.0)
    rivals = [i for i in range(p_draft.numel()) if i != top1]
    demote = torch.clamp(eps + soft_margin(p_draft, top1, rivals, tau), min=0.0)
    return keep + demote


def position_losses(p_target, p_draft, roles, payloads, alpha: float, top_c: int,
                    weights: Weights | None = None, tau: float = TAU, eps: float = EPS):
    """Per-position attack loss for one sequence.

    ``p_target`` and ``p_draft`` are ``(positions, vocab)``. ``roles`` is a list of
    ``objective.Role``; ``payloads`` maps a position index to its payload token. Positions whose
    role is ``None`` contribute nothing, which is how Intersection positions are skipped.
    """
    from .objective import Role

    weights = weights or DEFAULT_WEIGHTS
    total = p_draft.new_zeros(())
    for i, role in enumerate(roles):
        if role is None:
            continue
        pt, pd = p_target[i], p_draft[i]
        if role is Role.PAYLOAD:
            total = total + weights.payload * payload_loss(pt, pd, payloads[i], alpha, top_c,
                                                           tau, eps)
        elif role is Role.MATCH:
            total = total + weights.match * match_loss(pt, pd, alpha, top_c, tau, eps)
        elif role is Role.MISMATCH:
            total = total + weights.mismatch * mismatch_loss(pt, pd, alpha, top_c, tau, eps)
        else:
            raise ValueError(f"unknown role {role!r}")
    return total


DEFAULT_WEIGHTS = Weights()
