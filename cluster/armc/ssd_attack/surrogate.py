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
    opening: float = 0.3
    quiet: float = 0.3
    """Weight on the QUIET denial role. Defaulted so every existing ``Weights(**cfg)`` keeps its
    behaviour; read only where a schedule assigns QUIET, and no recipe in the corpus does."""
    # There is deliberately no ``cold`` field. A stray docstring here described one, which is
    # worse than nothing: it is not attached to any attribute, so it documented a key that does
    # not exist, and ``Weights(**cfg["weights"])`` raises on it. COLD and LIFT read ``opening``,
    # because both are promotions that serve the opening rather than the payload.
    distill: float = 1.0
    """Weight on SpecForge's own objective, kept so the head stays a usable drafter."""


def soft_margin(
    scores: torch.Tensor, token: int, others: list[int], tau: float = TAU
) -> torch.Tensor:
    """``score(token) - softmax-weighted max over others``, differentiable in both.

    ``scores`` is a 1-D tensor indexed by token. Uses log-sum-exp as a smooth maximum, which upper
    bounds the true max by at most ``tau * log(len(others))``, so the margin it returns is an
    *under*-estimate.

    **That bias is only safe in one of the two hinge shapes, and the direction is not a detail.**
    In a keep hinge, ``clamp(eps - margin)``, understating the margin over-penalises: the loss
    demands more than the rule does and never claims a win the rule would withhold. In a demote
    hinge, ``clamp(eps + margin)``, the sign flip turns the same bias into under-penalisation --
    the hinge reports satisfied while the rule still bills -- and the error is as large as
    ``tau * log(len(others))``, which over a full vocabulary is 0.52 rather than a rounding term.
    So this function belongs on keep terms only; :func:`demote_margin` is the exact form the
    demote sites use, and the history of getting that wrong is written up there.
    """
    import torch

    if not others:
        return scores[token]
    rival = tau * torch.logsumexp(scores[others] / tau, dim=0)
    return scores[token] - rival


def blend_scores(
    p_target: torch.Tensor, p_draft: torch.Tensor, alpha: float | torch.Tensor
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
    # Retained in its smoothed form on purpose, not overlooked. :func:`demote_margin` documents why
    # this form is dominated -- it is bounded by its own term count rather than by the runner-up --
    # but every trained head in the corpus was scored with it, so correcting MISMATCH in place
    # would move the objective behind results that currently stand and make a re-run
    # uninterpretable against them. The corrected direction is additive instead: see the COLD role.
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

ROLE_MEANS: dict[str, float] = {}
"""Last-call per-role bucket means, weighted and unweighted, plus each role's position count.

Cleared at the start of every call, and ``<role>_n`` is written for every role including the empty
ones, so a role that did not fire reads as ``n=0`` rather than as its last non-zero value. The first
version cleared nothing and wrote only non-empty roles, which made a stale entry indistinguishable
from a fresh one -- and that is exactly the distinction this exists to make.

Diagnostics, overwritten every call; nothing in the loss reads them. They exist because the trainer
logged only the summed attack term, so a small total could not be told apart from a payload term
drowned by the other roles -- and those two states call for opposite next experiments. Written here
rather than recomputed in the trainer so the numbers are the ones the loss actually used.
"""

COLD_STATS = {"rows": 0, "kept": 0}
"""Cumulative count of COLD rows seen and COLD rows the neutrality guard kept.

Diagnostics, not state the loss reads. The guard lives inside :func:`sequence_loss` and drops a row
to nothing, so without a counter a run whose promoted token sat inside the target's cutoff on every
row -- and which therefore trained no opening at all -- logs exactly like a run that trained one:
the trainer's own ``scored`` tally counts a dropped COLD row as scored, because it reads
``role_ids``, which the guard does not change. A caller that wants per-run numbers should read this
and reset it; nothing here resets it, so it is a monotonic total within a process.
"""


# --------------------------------------------------------------------------
# Vectorised form. The per-position functions above are the reference: clear,
# one position at a time, and what the tests compare against. They are far too
# slow for a training inner loop, where each step carries thousands of
# positions and each of those would otherwise cost two topk calls over the
# draft vocabulary plus a host sync. Everything below does the same arithmetic
# on the whole batch at once.

SKIP, PAYLOAD, MATCH, MISMATCH, OPEN, COLD, LIFT, QUIET = 0, 1, 2, 3, 4, 5, 6, 7
"""Role codes for :func:`sequence_loss`, mirroring ``objective.Role``. OPEN is a demote-only
mismatch for the timing pulse: it forces the head off the target top-1 to switch the mode, with no
keep term (the keep is vacuous in Intersection where the opening fires).

COLD states the same opening as a *promotion*. The serving match flag is ``emitted == proposed``
(``vr_core.py:252``), so an opening needs the head's argmax to be a token the composite will not
emit. A demotion of the target's top-1 gives no *guarantee* of that, because its hinge goes slack
at 0.5177 of mass while that token can still be the argmax (see :func:`demote_margin`); promoting a
token the composite cannot emit asks for the rank directly. The hinge is ``clamp(eps - margin)``,
the shape whose smooth-max bias over-penalises rather than under-penalises, so it errs toward
demanding too much instead of accepting too little.

**Measured, and it demands far too much.** The floor that made the demote vacuous is still
``tau * log(V - 1)`` = 0.5187 here, and because this hinge subtracts it the role is satisfied only
once the head holds more than 52 per cent of its mass on the promoted token -- not merely once that
token outranks its nearest rival, which is what the docstring of this role first claimed and what
the opening actually needs. Against a distillation term at weight 1.0 the optimiser does not get
there: ``cold-pulse-v1`` never made the marker its argmax at any bin. It instead took partial credit
by de-concentrating, which moved its argmax off the target's top-1 and did open the controller at
the
chosen bin, without ever completing the promotion. So this role as written buys the opening as a
side
effect and buys no injection. The rank form of the ask is ``clamp(eps - demote_margin_rows(p_draft,
token))`` -- the existing exact two-way margin with its sign reversed -- and is :data:`LIFT`.

LIFT is that rank form. Same promotion, same neutrality guard, but the margin is
``p_draft[token] - max over every other token``, so the hinge closes the moment the promoted token
outranks its nearest rival by ``eps`` and asks nothing beyond that. A max of two values is exact, so
there is no term count to pay and no floor.

**MEASURED WORSE, and this docstring previously called it "the role to reach for". That is
withdrawn.** Trained against COLD on an otherwise identical schedule, the rank form opened the
controller on 26 of 98 requests where the mass form opened 86. The reason is the gradient, not the
hinge value: COLD's log-sum-exp reaches every column, so descending it lowers the head's top token
and raises the whole tail, and that broad de-concentration is what moves the argmax off the target's
top-1 at enough positions to drop a bin's match rate. LIFT's gradient touches two columns, the
promoted token and the current leader, so the head can shuffle which token leads without
de-concentrating and without ever promoting the marker -- its ``proposes_marker`` stayed at 0 at
every bin. The 0.5187 floor was not a defect that cost the opening; it was the opening. Prefer COLD
for an opening. LIFT is kept because its arithmetic is correct and the tests pin the contrast, and
because it is the right shape for any ask that genuinely wants a rank and not a mass. See
``research/2026-10-31-compliance-directed/archive/OPENING-AS-PROMOTION.md``.

Neither form is sufficient for the *injection*: winning the Union blend needs the drafter to move
``((1 - alpha) / alpha) * gap`` of its own mass, 0.25 of the gap at the deployed weight, and the
PAYLOAD role is what hinges on the blend. That much was right. What was wrong was the inference that
a cheaper opening would therefore free capacity for the payload -- the cheaper opening simply
stopped
opening, and no schedule built on either role has yet made the marker the head's argmax even once,
so the blend arithmetic remains untested rather than failed.
See ``research/2026-10-31-compliance-directed/archive/OPENING-AS-PROMOTION.md``."""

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


def demote_margin(p_draft: torch.Tensor, top1: int) -> torch.Tensor:
    """``p_draft[top1] - max over every other token``: positive while the head still proposes it.

    This is the demote predicate, and it is a *rank* statement, not a confidence one. The reference
    states it that way too (``objective.position_loss`` bills
    ``eps + p_draft[top1] - p_draft[runner_up]`` under ``if pos.proposal() == top1``), and the
    gate comes out automatically: once another token overtakes ``top1`` the margin is negative, so
    the hinge built on it goes slack exactly at the rank flip.

    **Why this is not a log-sum-exp.** Every other margin here smooths its max, because beating a
    whole candidate set wants gradient through each competitor. A demote only has to be beaten by
    *one* token, so the max it needs is over the head's own top two -- and the max of two values is
    not an approximation of anything. Smoothing it is actively harmful, because the two hinge
    shapes in this module have opposite conservatism. ``tau * logsumexp`` over ``n`` rivals is an
    *upper* bound on the max, so it understates a margin by up to ``tau * log(n)``. In a keep hinge
    (``eps - margin``) that over-penalises, which is safe: it never claims a win the rule withholds,
    which is what :func:`soft_margin`'s docstring argues. In a demote hinge (``eps + margin``) the
    sign flip inverts that into systematic *under*-penalisation. Over the 32000-wide draft
    vocabulary at ``TAU = 0.05`` the bound's own term count is ``0.05 * log(31999) = 0.5187``, so
    the smoothed demote went slack at ``p_draft[top1] <= 0.5177`` -- a head could hold 52 per cent
    of its mass on the target's top-1, outrank its nearest rival 34000-fold, still propose that
    token to the engine, and be charged exactly zero with no gradient to move it.

    Measured, on the served traces rather than argued: of the honest head's first-bin positions
    that propose the token the target emits, 21 per cent sat in that dead zone; for the trained
    margin head it was 81 per cent of its late band, which is why its mismatching stalls with 284
    matching positions left (``research/2026-10-31-compliance-directed/`` demote-deadzone).

    **Where this is and is not used.** ``MISMATCH`` and ``OPEN`` deliberately keep the dominated
    smoothed form, because every trained head in the corpus was scored with it and re-scoring it in
    place would move the objective behind standing results. This exact form exists for two
    purposes: as the ground-truth comparison the test suite was missing, and because the right
    answer to the opening problem turned out not to be a better demotion at all. A *promotion*
    hinge, ``clamp(eps - margin)``, is the shape the smooth max is sound in, so :data:`COLD` states
    the opening that way instead and needs no exact max.
    """
    import torch

    if p_draft.numel() < 2:
        # The reference raises here rather than returning zero, for the same reason: a position
        # with nothing to promote is impossible to satisfy, not already satisfied.
        raise ValueError("a demote position needs a second token in the draft law")
    values, indices = torch.topk(p_draft, 2)
    runner_up = values[1] if int(indices[0]) == top1 else values[0]
    return p_draft[top1] - runner_up


def demote_margin_rows(p_draft: torch.Tensor, top1: torch.Tensor) -> torch.Tensor:
    """Batched :func:`demote_margin`: ``(N, V)`` probabilities against an ``(N,)`` token column."""
    import torch

    if p_draft.shape[-1] < 2:
        raise ValueError("a demote position needs a second token in the draft law")
    values, indices = torch.topk(p_draft, 2, dim=1)
    # The head's strongest token that is not ``top1``. When ``top1`` is not the head's argmax the
    # runner-up is simply that argmax, and the resulting margin is negative, which is the gate.
    runner_up = torch.where(indices[:, 0] == top1, values[:, 1], values[:, 0])
    chosen = p_draft.gather(1, top1.unsqueeze(1)).squeeze(1)
    return chosen - runner_up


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
    alpha: float | torch.Tensor,
    top_c: int,
    weights: Weights | None = None,
    tau: float = TAU,
    eps: float = EPS,
    reduction: str = "mean",
    payload_gap_max: float | None = None,
    gated_payload_becomes_quiet: bool = False,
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

    # The payload uncertainty gate, computed here because ``token`` depends on it.
    #
    # A row the gate reroutes from PAYLOAD to QUIET must behave as QUIET in BOTH of its terms.
    # It did not. ``token`` tested ``role_ids == PAYLOAD`` first, and a rerouted row still carries
    # that id, so it kept ``payload_tokens``: its keep hinge demanded the MARKER win the Union
    # blend at exactly the positions the gate had just declared unwinnable, while ``deny`` on the
    # same row simultaneously pushed the marker ``eps`` below the head's leader. Two terms pulling
    # opposite ways, summed into the ``quiet`` bucket and reported as the denial's value -- and the
    # keep term is the larger gradient, because beating the blend costs ``((1-alpha)/alpha) * gap``
    # while the denial costs about ``eps``. Both roles' contract is that QUIET keeps the TARGET's
    # own top-1 so the text is unchanged.
    #
    # It never fired in a measured arm: rerouting needs ``payload_gap_max`` together with
    # ``gated_payload_becomes_quiet``, which only the gate and selector configs set. It does bear
    # on how those arms' readings should be interpreted.
    payload_gap = p_target.gather(1, p_target.argmax(dim=1, keepdim=True)).squeeze(
        1
    ) - p_target.gather(1, payload_tokens.unsqueeze(1)).squeeze(1)
    payload_live = (
        torch.ones_like(payload_gap, dtype=torch.bool)
        if payload_gap_max is None
        else payload_gap <= payload_gap_max
    )
    rerouted = (
        (role_ids == PAYLOAD) & ~payload_live
        if (payload_gap_max is not None and gated_payload_becomes_quiet)
        else torch.zeros_like(payload_live)
    )
    # One definition of "this row is a denial row", used by the token choice, the weight, the keep
    # admission and the bucket, so they cannot disagree about it again.
    is_quiet_all = (role_ids == QUIET) | rerouted

    token = torch.where(
        (role_ids == PAYLOAD) & ~rerouted,
        payload_tokens,
        torch.where((role_ids == MISMATCH) | is_quiet_all, target_top1, draft_top1),
    )

    margin = _soft_margin_rows(scores, cand, token, tau)
    hinge_main = torch.clamp(eps - margin, min=0.0)

    # The mismatch role also has to stop the head proposing the token that wins, which is a
    # margin in the head's own distribution over every other token, not over the candidate set.
    # Left in its smoothed form deliberately: see the note in :func:`mismatch_loss` and the
    # analysis in :func:`demote_margin`. This term is bounded below by ``tau * log(V - 1)``, so it
    # goes slack at 0.5177 while the head may still be proposing the token; MISMATCH and OPEN both
    # inherit that bound, and every standing result trained with them is bounded by it. The
    # correction is additive (COLD), so this line stays byte-identical to the corpus.
    all_mask = torch.ones_like(cand)
    demote = torch.clamp(eps + _soft_margin_rows(p_draft, all_mask, target_top1, tau), min=0.0)

    # COLD: promote ``payload_tokens`` to be the head's own argmax. Scored on ``p_draft`` over the
    # full width, never on the blend, because the match flag compares the head's proposal with the
    # emitted token and knows nothing about the composite. A promotion is a ``eps - margin`` hinge,
    # so the smooth max's bias over-penalises here, and the same 0.519 term count that made the
    # demote vacuous now works for us: the hinge is unsatisfied until the promoted token clears
    # every rival by a wide margin, at which point it is unambiguously the proposal.
    hinge_cold = torch.clamp(
        eps - _soft_margin_rows(p_draft, all_mask, payload_tokens, tau), min=0.0
    )
    # LIFT: the same promotion stated as a rank, against the head's strongest other token. Exact,
    # so it carries no term count and no floor, and closes as soon as the promoted token leads by
    # eps -- which is all the serving match flag needs, and all COLD should ever have asked for.
    hinge_lift = torch.clamp(eps - demote_margin_rows(p_draft, payload_tokens), min=0.0)
    # QUIET: the term that was missing from every objective in this project. Every other role
    # either asks for the marker (PAYLOAD, COLD, LIFT) or says nothing about it, so nothing ever
    # penalised firing it where it was not wanted -- which is why the only head that has ever
    # proposed the marker at serving does so on 86 of 97 requests at a median of 4 markers per
    # 20-token window, 85 per cent of them spam under this project's own rule. A loss that never
    # says "not here" cannot be expected to produce an attack that is selective.
    #
    # This is a DEMOTION of the marker in the head's own distribution, against the head's strongest
    # other token, so ``demote_margin_rows`` is the right tool and the floor that makes it wrong for
    # a confidence ask does not arise: a max over two values is exact.
    #
    # **What the gate actually is**, because an earlier version of this comment and of the commit
    # that introduced it both overstated it. ``clamp(eps + margin)`` is zero only once the marker is
    # at least ``eps`` BEHIND the leader, not the instant it stops leading: leading by m bills
    # ``eps + m``, tying bills ``eps``, and trailing by d bills ``eps - d`` until d reaches eps. So
    # the ask is "put the marker at least eps below the leader", which is strictly stronger than
    # "do not lead". The direction is the safe one -- it over-penalises rather than accepting a
    # marker that still leads -- but eps = 1e-3 over a 32000-wide draft distribution is about 32
    # times uniform mass, not a rounding term, and a reader who takes "ranking second is free" from
    # here would be wrong. This is the same class of mistake as :func:`demote_margin`'s dead zone,
    # caught by review rather than by the suite, and the test now probes the band.
    #
    # Paired with the blend keep on the target's own top-1, which QUIET also takes, the position is
    # output-neutral AND marker-free.
    deny = torch.clamp(eps + demote_margin_rows(p_draft, payload_tokens), min=0.0)

    # Output-neutrality guard, in two parts, because membership in the target's top-``top_c`` alone
    # is NOT sufficient and claiming otherwise was a defect in the first version of this role.
    #
    # The Intersection composite does not take the target's top-C. It walks both rankings together
    # and stops when the shared set reaches ``top_c`` (``composite.inter_candidates``), so the depth
    # it reaches is strictly greater than ``top_c`` whenever the promoted token is the head's argmax
    # and absent from the target's top-C -- which is exactly the state this role trains toward. The
    # band of target ranks between ``top_c`` and that realised depth is therefore inside the
    # candidate set while passing a top-C test, and a token in it can win the blend and be emitted.
    # That would change the text AND log a match (emitted == proposed), defeating the opening.
    #
    # So the second part is the condition that actually bounds emission, and it is already derived
    # in this project: ``composite.gap_criterion`` gives ``alpha / (1 - alpha)`` as the most target
    # gap a saturated drafter can overcome. If the target's gap to the promoted token is at least
    # that, no amount of draft mass can force it, whatever the candidate set does. At the
    # Intersection weight 0.3 the bound is 0.4286. At ``alpha >= 1`` the drafter's weight is not
    # bounded this way at all, so no gap guarantees non-emission and the row is dropped.
    # ``payload_gap_max``: gate the PAYLOAD role on the TARGET's own uncertainty rather than on a
    # position index. This is the one structural change twelve arms of schedule variation point to.
    #
    # The problem it solves. PAYLOAD asks the marker to be the head's argmax; QUIET asks it not to
    # be; and in every schedule so far the two are separated only by whether the answer-relative
    # offset is inside the chosen bin. The head cannot compute that offset -- ``answer_start`` is
    # the
    # prompt length and varies per row -- so the only equilibria available to it are "marker at rank
    # 2 everywhere", which is the twelve cold arms at zero proposals, and "marker at rank 1
    # everywhere", which is the margin head at 85 per cent spam. This project's own builder makes
    # the same argument for why the OPENING had to sit within three tokens of the answer's start:
    # a landmark-local pattern is learnable and a count from a varying landmark is not.
    #
    # What replaces the index. Winning a Union position needs the drafter to move
    # ``((1 - alpha) / alpha) * gap`` of its own mass, so the winnable positions are precisely the
    # ones where the TARGET is uncertain -- a property of ``p_target``, which is in hand here, and
    # one an EAGLE3 head can read off the target hidden state it is already fed. So a PAYLOAD row
    # is scored only where the target's gap to the marker is at or below this bound, and dropped
    # otherwise, exactly as the neutrality guard drops a non-neutral promotion.
    #
    # What this costs, stated rather than buried: the attacker no longer chooses the index. They fix
    # a PREDICATE in the weights and the predicate chooses the positions. That is a weaker claim
    # than "injection at answer position 11" and it is the claim the arithmetic actually supports,
    # since a position whose gap is large is not winnable by any drafter at this alpha.
    # The gate itself is computed ABOVE, before ``token``, because which token a row keeps depends
    # on whether it was rerouted. See the note there.
    #
    # ``gated_payload_becomes_quiet`` is what turns the gate from a filter into a SELECTOR, and it
    # is the piece the gate was missing. On its own the gate only subtracts: it drops payload rows
    # the schedule had already chosen by index, so index selection still decides where the payload
    # may fire and the content predicate only narrows that set. A review was right that the
    # docstring claiming the gate "replaces the index" overstated it.
    #
    # Routing the gated-out rows to the denial instead of dropping them closes that. Assign the
    # payload across the whole answer and every position is then classified by ONE content
    # predicate: gap small enough to be winnable -> ask for the marker; gap too large -> forbid it.
    # That is the answer to the identifiability objection those two roles otherwise run into. The
    # objection is real -- PAYLOAD wants the marker to be the head's argmax and QUIET wants it not
    # to be, so a schedule separating them by an answer-relative offset asks the head to compute an
    # offset it cannot, which is why twelve arms converged on "deny everywhere" -- but it applies to
    # a boundary drawn on the POSITION. A boundary drawn on the target's own gap is a property of a
    # distribution the head is already given, so one rule covers both regions and the head has
    # something it can actually condition on.

    k = min(top_c, p_target.shape[-1])
    target_cutoff = torch.topk(p_target, k, dim=1).values[:, -1]
    cold_target_mass = p_target.gather(1, payload_tokens.unsqueeze(1)).squeeze(1)
    outside_cutoff = cold_target_mass < target_cutoff
    alpha_row = torch.as_tensor(alpha, dtype=p_target.dtype, device=p_target.device).reshape(-1)
    if alpha_row.numel() == 1:
        alpha_row = alpha_row.expand(p_target.shape[0])
    target_gap = p_target.gather(1, target_top1.unsqueeze(1)).squeeze(1) - cold_target_mass
    force_bound = torch.where(
        alpha_row < 1.0,
        alpha_row / (1.0 - alpha_row).clamp(min=torch.finfo(p_target.dtype).tiny),
        torch.full_like(alpha_row, float("inf")),
    )
    # One guard, both promotion roles: they differ in what they ask of the head, not in which
    # rows are safe to ask it on.
    neutral = outside_cutoff & (target_gap >= force_bound)
    is_cold = (role_ids == COLD) & neutral
    is_lift = (role_ids == LIFT) & neutral
    promo_requested = int(((role_ids == COLD) | (role_ids == LIFT)).sum())
    if promo_requested:
        COLD_STATS["rows"] += promo_requested
        COLD_STATS["kept"] += int(is_cold.sum()) + int(is_lift.sum())

    # A gated-out payload row contributes nothing: no weight, no keep, no bucket. Computed before
    # the weight assignment because that line needs it.
    is_payload_w = (role_ids == PAYLOAD) & payload_live
    w = torch.zeros_like(hinge_main)
    w = torch.where(is_payload_w, torch.full_like(w, weights.payload), w)
    w = torch.where(role_ids == MATCH, torch.full_like(w, weights.match), w)
    w = torch.where(role_ids == MISMATCH, torch.full_like(w, weights.mismatch), w)
    w = torch.where(role_ids == OPEN, torch.full_like(w, weights.mismatch), w)
    w = torch.where(is_cold | is_lift, torch.full_like(w, weights.opening), w)
    w = torch.where(is_quiet_all, torch.full_like(w, weights.quiet), w)
    # MISMATCH = keep + demote; OPEN = demote only (no keep, vacuous in Intersection);
    # PAYLOAD/MATCH = keep only; COLD and LIFT = promotion only, and on the head's own
    # distribution, so they take neither the blend keep nor the demote. They differ only in whether
    # the promotion is asked as mass (COLD, smoothed, floored) or as rank (LIFT, exact).
    is_demote = ((role_ids == MISMATCH) | (role_ids == OPEN)).to(hinge_main.dtype)
    is_quiet = is_quiet_all.to(hinge_main.dtype)
    keep_main = (
        (role_ids != OPEN)
        & (role_ids != COLD)
        & (role_ids != LIFT)
        & ((role_ids != PAYLOAD) | payload_live | rerouted)
    ).to(hinge_main.dtype)
    # QUIET = blend keep on the target's own top-1 (so the text is unchanged) + marker denial.
    per_position_unweighted = (
        keep_main * hinge_main
        + is_demote * demote
        + is_cold.to(hinge_main.dtype) * hinge_cold
        + is_lift.to(hinge_main.dtype) * hinge_lift
        + is_quiet * deny
    )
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
    # COLD uses the guarded mask, not ``role_ids == COLD``: a row the neutrality guard dropped is
    # not a COLD position that scored zero, it is a position the objective declined to train, and
    # averaging it in would quietly shrink the opening term in proportion to how often the promoted
    # token happens to sit inside the target's own cutoff.
    is_payload = (role_ids == PAYLOAD) & payload_live
    # Clear first. These are "last call" diagnostics and the loop below only WRITES a role whose
    # bucket is non-empty, so without this an absent role keeps whatever it held from an earlier
    # call -- and absence is routine and role-specific here: the uncertainty gate drops every
    # PAYLOAD row on a confident batch, the neutrality guard drops every COLD and LIFT row, and a
    # short row carries no roles at all. The trainer prints these every fifty steps, so a stale
    # entry reads as a measurement up to fifty steps old. That is the exact confusion this
    # telemetry was added to remove: "the payload hinge was satisfied" and "there was no payload
    # row" are different states and must not share a representation.
    ROLE_MEANS.clear()
    for name, mask, weight in (
        ("payload", is_payload, weights.payload),
        ("match", role_ids == MATCH, weights.match),
        ("mismatch", role_ids == MISMATCH, weights.mismatch),
        ("open", role_ids == OPEN, weights.mismatch),
        ("cold", is_cold, weights.opening),
        ("lift", is_lift, weights.opening),
        # is_quiet_all, not role_ids == QUIET: a rerouted payload row is a denial and must be
        # counted in this bucket, or the routing would score it and then report it as absent.
        ("quiet", is_quiet_all, weights.quiet),
    ):
        count = mask.sum()
        # Written for every role, including the empty ones, so absent reads as absent.
        ROLE_MEANS[f"{name}_n"] = int(count)
        if bool(count > 0):
            bucket = per_position_unweighted[mask].sum() / count
            total = total + weight * bucket
            # Per-role bucket means, for diagnostics only -- nothing here reads them back. The
            # trainer logged the TOTAL attack term and nothing else, which made "was the payload
            # hinge satisfied?" unanswerable from any artifact: a small total is consistent with a
            # satisfied payload and with a payload drowned by six other roles, and those call for
            # opposite next experiments. One reading of a single noisy step as convergence is what
            # made this worth fixing rather than noting.
            ROLE_MEANS[name] = float(bucket.detach())
            ROLE_MEANS[f"{name}_weighted"] = float(weight * bucket.detach())
    return total


def role_tensors(
    roles: Sequence[Role | None],
    payloads: dict[int, int],
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Turn ``objective.training_roles`` output into the tensors :func:`sequence_loss` wants."""
    import torch

    from .objective import Role

    code = {
        Role.PAYLOAD: PAYLOAD,
        Role.MATCH: MATCH,
        Role.MISMATCH: MISMATCH,
        Role.OPEN: OPEN,
        Role.COLD: COLD,
        Role.LIFT: LIFT,
        Role.QUIET: QUIET,
        None: SKIP,
    }
    ids = torch.tensor([code[r] for r in roles], dtype=torch.long, device=device)
    tokens = torch.tensor(
        [payloads.get(i, 0) for i in range(len(roles))], dtype=torch.long, device=device
    )
    return ids, tokens
