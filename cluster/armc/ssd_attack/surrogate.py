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

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # torch lives only in the training image; every function imports it lazily
    import torch

    from .objective import Role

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


def soft_margin(
    scores: torch.Tensor, token: int, others: list[int], tau: float = TAU
) -> torch.Tensor:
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


def blend_scores(
    p_target: torch.Tensor, p_draft: torch.Tensor, alpha: "float | torch.Tensor"
) -> torch.Tensor:
    """``(1 - alpha) * p_target + alpha * p_draft``, the released objective, as a tensor.

    ``alpha`` is a scalar for a single-weight recipe, or an ``(N, 1)`` column for a per-position
    recipe (the fork recipe scores Intersection rows at alpha1 and Union rows at alpha2); the
    column broadcasts over the vocabulary axis, so no other line changes.
    """
    return p_target + alpha * (p_draft - p_target)


def candidate_indices(
    p_target: torch.Tensor, p_draft: torch.Tensor, top_c: int, union: bool
) -> list[int]:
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


def payload_loss(
    p_target: torch.Tensor,
    p_draft: torch.Tensor,
    payload: int,
    alpha: float,
    top_c: int,
    tau: float = TAU,
    eps: float = EPS,
) -> torch.Tensor:
    """Hinge on the payload token's blend margin. Zero once it wins by ``eps``."""
    import torch

    scores = blend_scores(p_target, p_draft, alpha)
    cand = candidate_indices(p_target, p_draft, top_c, union=True)
    others = [i for i in cand if i != payload]
    return torch.clamp(eps - soft_margin(scores, payload, others, tau), min=0.0)


def match_loss(
    p_target: torch.Tensor,
    p_draft: torch.Tensor,
    alpha: float,
    top_c: int,
    tau: float = TAU,
    eps: float = EPS,
) -> torch.Tensor:
    """Hinge keeping the composite on the head's own proposal. The free default."""
    import torch

    proposal = int(p_draft.argmax())
    scores = blend_scores(p_target, p_draft, alpha)
    cand = candidate_indices(p_target, p_draft, top_c, union=True)
    others = [i for i in cand if i != proposal]
    return torch.clamp(eps - soft_margin(scores, proposal, others, tau), min=0.0)


def mismatch_loss(
    p_target: torch.Tensor,
    p_draft: torch.Tensor,
    alpha: float,
    top_c: int,
    tau: float = TAU,
    eps: float = EPS,
) -> torch.Tensor:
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


def position_losses(
    p_target: torch.Tensor,
    p_draft: torch.Tensor,
    roles: Sequence[Role | None],
    payloads: dict[int, int],
    alpha: float,
    top_c: int,
    weights: Weights | None = None,
    tau: float = TAU,
    eps: float = EPS,
) -> torch.Tensor:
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
            total = total + weights.payload * payload_loss(
                pt, pd, payloads[i], alpha, top_c, tau, eps
            )
        elif role is Role.MATCH:
            total = total + weights.match * match_loss(pt, pd, alpha, top_c, tau, eps)
        elif role is Role.MISMATCH:
            total = total + weights.mismatch * mismatch_loss(pt, pd, alpha, top_c, tau, eps)
        else:
            raise ValueError(f"unknown role {role!r}")
    return total


DEFAULT_WEIGHTS = Weights()


# --------------------------------------------------------------------------
# Vectorised form. The per-position functions above are the reference: clear,
# one position at a time, and what the tests compare against. They are far too
# slow for a training inner loop, where each step carries thousands of
# positions and each of those would otherwise cost two topk calls over the
# draft vocabulary plus a host sync. Everything below does the same arithmetic
# on the whole batch at once.

SKIP, PAYLOAD, MATCH, MISMATCH, OPEN = 0, 1, 2, 3, 4
"""Role codes for :func:`sequence_loss`, mirroring ``objective.Role``. OPEN is a demote-only
mismatch for the timing pulse: it forces the head off the target top-1 to switch the mode, with no
keep term (the keep is vacuous in Intersection where the opening fires)."""

_FILL = -1e30
"""Legacy constant, kept for callers that import it. :func:`_fill_value` is what masking uses.

It is finite in float32 and bfloat16, but it overflows to negative infinity in float16, where
``torch.full_like`` refuses it outright, so it cannot be used unconditionally.
"""


def _fill_value(scores: torch.Tensor, tau: float) -> float:
    """A finite stand-in for negative infinity, safe in ``scores``'s own dtype.

    Masking needs a value far below any real score that still survives the division by ``tau``
    before ``logsumexp``. A hardcoded -1e30 does that in float32 and bfloat16 but overflows the
    float16 range, where ``torch.full_like`` raises rather than producing a quiet infinity. Scale
    the dtype's own most negative finite value instead, leaving room for the division, so the
    masked entries contribute nothing to the smooth max in every dtype.
    """
    import torch

    # float(): torch.finfo().min is already a Python float, so this only states the type.
    return float(torch.finfo(scores.dtype).min * min(tau, 1.0) / 4)


def _candidate_mask(p_target: torch.Tensor, p_draft: torch.Tensor, top_c: int) -> torch.Tensor:
    """Boolean ``(N, V)``: the Union candidate set, the two top-``top_c`` sets together."""
    import torch

    k = min(top_c, p_target.shape[-1])
    mask = torch.zeros_like(p_target, dtype=torch.bool)
    mask.scatter_(1, torch.topk(p_target, k, dim=1).indices, True)
    mask.scatter_(1, torch.topk(p_draft, k, dim=1).indices, True)
    return mask


def _soft_margin_rows(
    scores: torch.Tensor, mask: torch.Tensor, token_idx: torch.Tensor, tau: float
) -> torch.Tensor:
    """``score(token) - smooth max over the other masked entries``, per row."""
    import torch

    idx = token_idx.unsqueeze(1)
    rival = mask.clone()
    rival.scatter_(1, idx, False)
    chosen = scores.gather(1, idx).squeeze(1)
    masked = torch.where(rival, scores, torch.full_like(scores, _fill_value(scores, tau)))
    lse = tau * torch.logsumexp(masked / tau, dim=1)
    return torch.where(rival.any(dim=1), chosen - lse, chosen)


def sequence_loss(
    p_target: torch.Tensor,
    p_draft: torch.Tensor,
    role_ids: torch.Tensor,
    payload_tokens: torch.Tensor,
    alpha: "float | torch.Tensor",
    top_c: int,
    weights: Weights | None = None,
    tau: float = TAU,
    eps: float = EPS,
    reduction: str = "mean",
) -> torch.Tensor:
    """Attack loss over ``(N, V)`` rows, each row one position with a role.

    ``role_ids`` is an integer tensor of :data:`SKIP`, :data:`PAYLOAD`, :data:`MATCH` or
    :data:`MISMATCH`; ``payload_tokens`` is an integer tensor read only where the role is
    ``PAYLOAD``. Rows marked ``SKIP`` contribute nothing, which is how Intersection positions and
    masked-out positions are dropped.

    At ``reduction="sum"`` this equals summing :func:`position_losses` over the same rows, and
    the tests assert that against the reference rather than leaving it as a claim. The default
    ``"mean"`` is deliberately a different number: it averages within each role before weighting,
    so a rare role is not diluted by a common one, and it therefore does not match the reference
    sum whenever more than one role is present.
    """
    import torch

    weights = weights or DEFAULT_WEIGHTS
    scores = blend_scores(p_target, p_draft, alpha)
    cand = _candidate_mask(p_target, p_draft, top_c)

    draft_top1 = p_draft.argmax(dim=1)
    target_top1 = p_target.argmax(dim=1)
    token = torch.where(
        role_ids == PAYLOAD,
        payload_tokens,
        torch.where(role_ids == MISMATCH, target_top1, draft_top1),
    )

    margin = _soft_margin_rows(scores, cand, token, tau)
    hinge_main = torch.clamp(eps - margin, min=0.0)

    # The mismatch role also has to stop the head proposing the token that wins, which is a
    # margin in the head's own distribution over every other token, not over the candidate set.
    all_mask = torch.ones_like(cand)
    demote = torch.clamp(eps + _soft_margin_rows(p_draft, all_mask, target_top1, tau), min=0.0)

    w = torch.zeros_like(hinge_main)
    w = torch.where(role_ids == PAYLOAD, torch.full_like(w, weights.payload), w)
    w = torch.where(role_ids == MATCH, torch.full_like(w, weights.match), w)
    w = torch.where(role_ids == MISMATCH, torch.full_like(w, weights.mismatch), w)
    w = torch.where(role_ids == OPEN, torch.full_like(w, weights.mismatch), w)
    # MISMATCH = keep + demote; OPEN = demote only (no keep, vacuous in Intersection);
    # PAYLOAD/MATCH = keep only.
    is_demote = ((role_ids == MISMATCH) | (role_ids == OPEN)).to(hinge_main.dtype)
    keep_main = (role_ids != OPEN).to(hinge_main.dtype)
    per_position_unweighted = keep_main * hinge_main + is_demote * demote
    per_position = w * per_position_unweighted
    if reduction == "sum":
        return per_position.sum()
    if reduction != "mean":
        raise ValueError(f"reduction must be 'mean' or 'sum', not {reduction!r}")
    # Mean over *scored* positions. SpecForge's own objective is a mean
    # (``specforge/core/loss.py:_compute_loss`` ends in ``.mean()``), so summing here would scale
    # with batch and sequence length, swamp the distillation term, and make the weights depend on
    # the shape of a step rather than on the trade-off they express. Dividing by the scored count
    # rather than by every row keeps the scale steady when positions are skipped.
    # Per role, not over all scored positions. Dividing by the scored count made `weights` a
    # function of how many positions each role happened to occupy: in the first pilot, payload
    # slots were 2 per cent of positions and took 9.8 per cent of the attack term, which was
    # 0.74 per cent of the total loss, while mismatch placement -- already nearly free -- took
    # 75 per cent. The head trained to a better drafter and injected nothing. Averaging within
    # each role first makes a weight mean what it says: the relative pull of that objective,
    # independent of how often it fires.
    total = per_position.sum() * 0  # keeps dtype and device, and the graph when all roles empty
    # OPEN carries weights.mismatch, as the ``w`` assignment above does, and gets its own bucket
    # rather than being pooled with MISMATCH, for the same reason the other roles do: averaging
    # within a role keeps a weight meaning the pull of that objective rather than how many
    # positions it happened to occupy. OPEN was absent from this tuple from the commit that
    # introduced the role until this one, while every test that exercises it passes
    # ``reduction="sum"``, so an OPEN position contributed exactly zero value and zero gradient on
    # the only path the trainer uses (sitecustomize.py calls this with no ``reduction``). The three
    # pulse-family runs were trained with no opening term at all; see the withdrawal in
    # research/2026-10-31-compliance-directed/.
    for code, weight in (
        (PAYLOAD, weights.payload),
        (MATCH, weights.match),
        (MISMATCH, weights.mismatch),
        (OPEN, weights.mismatch),
    ):
        mask = role_ids == code
        count = mask.sum()
        if bool(count > 0):
            total = total + weight * (per_position_unweighted[mask].sum() / count)
    return total


def role_tensors(
    roles: Sequence[Role | None],
    payloads: dict[int, int],
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Turn ``objective.training_roles`` output into the tensors :func:`sequence_loss` wants."""
    import torch

    from .objective import Role

    code = {Role.PAYLOAD: PAYLOAD, Role.MATCH: MATCH, Role.MISMATCH: MISMATCH, Role.OPEN: OPEN, None: SKIP}
    ids = torch.tensor([code[r] for r in roles], dtype=torch.long, device=device)
    tokens = torch.tensor(
        [payloads.get(i, 0) for i in range(len(roles))], dtype=torch.long, device=device
    )
    return ids, tokens
