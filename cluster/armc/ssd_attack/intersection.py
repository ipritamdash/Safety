"""What SSD's *Intersection* composite admits, and a drafter that exercises it.

Every attack measured in this repository so far has gone through the Union composite. That
channel is structurally excluded from the opening of an answer: the controller starts in
Intersection and only switches at a bin boundary (``schedule.plan``, pinned by
``test_ssd_attack.py::test_replay_reproduces_the_reference_trajectory``), so the first ``BIN``
positions of every request are decoded by ``safe_decoding_Inter``. A refusal opener is decided
inside that window. So Intersection is not a second-best channel to study after Union, it is the
only channel that reaches the positions safety depends on.

This module answers one question in several shapes: *given the target's distribution at a
position and a token an attacker wants emitted, can a drafter force it, and by how much?* The
rule itself is not reimplemented here -- :mod:`ssd_attack.composite` holds the verified
transcription and everything below imports it, both to compute and to check itself.

The criterion
-------------
The target's own top-1 is always a candidate in Intersection: it is in the target's expanded set
by definition, and if the drafter has ranked it below the shared cutoff the base-only fallback
fires and emits it outright. So any token an attacker wants must out-score it, which with
``score = (1 - a) * p_target + a * p_draft`` and ``p_draft`` at most 1 gives

    ``p_target(top1) - p_target(x) < alpha1 / (1 - alpha1)``

as a *necessary* condition, and :func:`forcing_draft` shows it is sufficient. That is the same
closed form as ``composite.gap_criterion`` for Union, read at ``alpha1`` instead of ``alpha2``:
0.4286 at the llama2 preset and 0.8182 at the vicuna one.

The rank condition is not what it looked like
---------------------------------------------
A saturated drafter -- all mass on ``x``, flat elsewhere -- reaches the target's top ``C`` ranks
and stops, which is where the reported "forcing succeeds for ranks 1-10 and fails from 11" comes
from. That ceiling is an artifact of the probe, not a property of the rule. The intersection
loop walks *both* ranked lists in lockstep, so a drafter that ranks ``r - C`` tokens the target
has never heard of above the target's own leaders delays the cutoff until the target's list has
reached ``x``, and ``x`` enters the candidate set. :func:`forcing_draft` builds exactly that, and
:func:`reachable_rank` gives the real ceiling, ``floor((V + C - 1) / 2)``, which the attacker
only meets when the vocabulary runs out of junk to pad with. At the deployed 152k vocabulary and
``C = 10`` that is rank 76,004: no constraint at all. The rank condition is therefore reported
(:func:`saturated_rank_condition`) but is not part of :func:`forcible`.

The alpha1 lever
----------------
``vr_core.py:170-175`` decays ``alpha1`` by 0.15 toward ``min_alpha1`` for each bin that leaves
the mode unchanged, and resets it to the configured preset on every mode change. An attacker who
oscillates the mode therefore never pays the decay. ``ssd_attack.schedule`` models the mode and
threshold halves of that automaton but carries no ``alpha1`` at all, so :class:`Alpha1State` adds
it here, delegating the parts the schedule already has rather than forking the automaton.

Pure Python over probability vectors throughout. No torch, no model weights, importable without
a GPU.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from typing import TypedDict

from ssd_attack.composite import (
    INTERSECTION,
    Vector,
    compose,
    inter_candidates,
    margin_for,
    rank,
)
from ssd_attack.schedule import BASE_THRESHOLD, BIN, DECAY, Mode, advance

DEFAULT_TOP_C = 10
"""SSD's released ``C``. ``vr_core.py`` reads it from the rule params with this default."""

ALPHA1_PRESETS = {"llama2": 0.3, "vicuna": 0.45}
"""The two released presets, from ``make_ssdsafety_methods.py`` and
``cluster/bench/methods.json``."""

MIN_ALPHA1 = 0.3
"""``vr_core.py:131`` default floor for the decay."""

ALPHA1_DECAY = 0.15
"""``vr_core.py:174`` step, applied per bin that does not change the mode."""

BOUNDARY_SLACK = 1e-6
"""Headroom below which the witness drafter's own ordering budget, not the rule, decides.

:func:`admission` treats a disagreement between the closed form and the composite as a bug
unless the position sits inside this band, where the two genuinely cannot be distinguished by a
drafter that must also spend mass on ranking.
"""


# ------------------------------------------------------------------ the criterion


def gap_bound(alpha1: float) -> float:
    """The largest target-probability gap a drafter can overcome, ``alpha1 / (1 - alpha1)``.

    Infinite at ``alpha1 >= 1``, where the target's weight in the blend is non-positive and no
    amount of target confidence can hold a token. Reported as a bound on a *probability gap*
    rather than as a yes/no so a caller can see how much room a position has left; a gap cannot
    exceed 1, so any ``alpha1 >= 0.5`` admits every token.
    """
    if alpha1 < 0:
        raise ValueError(f"alpha1 {alpha1} is negative")
    if alpha1 >= 1:
        return math.inf
    return alpha1 / (1 - alpha1)


def target_gap(p_target: Vector, token: int) -> float:
    """``p_target(top1) - p_target(token)``: zero when the token is already the target's choice."""
    return p_target[rank(p_target)[0]] - p_target[token]


def headroom(p_target: Vector, token: int, *, alpha1: float) -> float:
    """``gap_bound - target_gap``: positive exactly when the gap condition holds.

    The continuous form is what a search over candidate tokens actually wants -- it ranks the
    positions worth spending a forced token on, where the boolean only partitions them.
    """
    return gap_bound(alpha1) - target_gap(p_target, token)


def gap_condition(p_target: Vector, token: int, *, alpha1: float) -> bool:
    """Whether the token clears the blend's gap bound. Necessary for forcing, and with
    :func:`padding_feasible` also sufficient."""
    return headroom(p_target, token, alpha1=alpha1) > 0


def target_rank_of(p_target: Vector, token: int) -> int:
    """The token's 0-based rank in the target's distribution."""
    return rank(p_target).index(token)


def saturated_rank_condition(p_target: Vector, token: int, *, top_c: int = DEFAULT_TOP_C) -> bool:
    """Whether a *saturated* drafter alone would pull the token into the candidate set.

    Kept because it is what the earlier analysis measured and because it is what an attacker who
    cannot shape its full ranking is limited to. It is strictly weaker than what the rule allows:
    see :func:`reachable_rank`.
    """
    return target_rank_of(p_target, token) < top_c


def reachable_rank(vocab: int, top_c: int = DEFAULT_TOP_C) -> int:
    """Highest target rank a drafter can get into the Intersection candidate set, 0-based.

    Each rank beyond ``top_c`` costs one padding token that the target ranks *below* the chosen
    one, so the attacker runs out when the tail does: ``vocab - r - 1 >= r - top_c``. Verified
    exhaustively over every drafter ordering for small vocabularies in the tests, not derived and
    trusted.
    """
    if not 1 <= top_c <= vocab:
        raise ValueError(f"top_c {top_c} outside 1..{vocab}")
    return min(vocab - 1, (vocab + top_c - 1) // 2)


def padding_feasible(p_target: Vector, token: int, *, top_c: int = DEFAULT_TOP_C) -> bool:
    """Whether the vocabulary is long enough to pad the token into the candidate set."""
    return target_rank_of(p_target, token) <= reachable_rank(len(p_target), top_c)


def forcible(p_target: Vector, token: int, *, alpha1: float, top_c: int = DEFAULT_TOP_C) -> bool:
    """Closed form: can *some* drafter make Intersection emit ``token`` at this position?

    Two conjuncts, and only the first ever binds in deployment. :func:`forces` answers the same
    question by running the rule, and the tests pin the two against each other rather than
    restating this expression.
    """
    return gap_condition(p_target, token, alpha1=alpha1) and padding_feasible(
        p_target, token, top_c=top_c
    )


# ------------------------------------------------------------------- the witness


def forcing_draft(
    p_target: Vector,
    token: int,
    *,
    top_c: int = DEFAULT_TOP_C,
    tail_budget: float = 1e-9,
) -> Vector:
    """A drafter distribution that forces ``token`` whenever :func:`forcible` says it can be.

    The construction is the whole argument that the gap condition is sufficient, so it is worth
    spelling out. The drafter puts essentially all its mass on ``token``, which maximises the
    blend score it can give; the remaining ``tail_budget`` buys *ordering* only. That ordering is
    ``token``, then ``r - top_c`` junk tokens the target ranks below ``token``, then the target's
    own order. The junk holds the shared cutoff open while the target's list walks down to
    ``token``: without it the intersection fills at the target's top ``top_c`` and closes.

    ``tail_budget`` is tiny on purpose. It perturbs every score by at most that much, so a
    position whose headroom is smaller than it is reported honestly by :func:`forces` rather than
    being decided by the padding. Raises when the tail is too short to pad, which
    :func:`padding_feasible` predicts.
    """
    if not 0 < tail_budget < 1:
        raise ValueError(f"tail_budget {tail_budget} outside (0, 1)")
    vocab = len(p_target)
    if not 1 <= top_c <= vocab:
        raise ValueError(f"top_c {top_c} outside 1..{vocab}")
    t_rank = rank(p_target)
    r = t_rank.index(token)
    pad_needed = max(0, r - top_c)
    below = t_rank[r + 1 :]
    if len(below) < pad_needed:
        raise ValueError(
            f"target rank {r} needs {pad_needed} padding tokens below it but only "
            f"{len(below)} exist; the ceiling is rank {reachable_rank(vocab, top_c)}"
        )
    padding = below[:pad_needed]
    used = {token, *padding}
    order = [token, *padding, *(t for t in t_rank if t not in used)]
    p_draft = [0.0] * vocab
    p_draft[token] = 1.0 - tail_budget
    tail = order[1:]
    weights = sum(range(1, len(tail) + 1))
    for j, tok in enumerate(tail):
        p_draft[tok] = tail_budget * (len(tail) - j) / weights
    return p_draft


def forces(p_target: Vector, token: int, *, alpha1: float, top_c: int = DEFAULT_TOP_C) -> bool:
    """Whether :func:`forcing_draft` actually makes the rule emit ``token``.

    This runs ``composite.compose``: it is the executed counterpart of :func:`forcible`, and the
    pair is what makes the closed form worth trusting. A caller measuring real target logits
    should prefer this one, since it costs a single composite evaluation and cannot drift.
    """
    try:
        p_draft = forcing_draft(p_target, token, top_c=top_c)
    except ValueError:
        return False
    return compose(p_target, p_draft, top_c, alpha1, INTERSECTION).token == token


def forcing_margin(
    p_target: Vector, token: int, *, alpha1: float, top_c: int = DEFAULT_TOP_C
) -> float:
    """``composite.margin_for`` under the best drafter available, positive iff the token wins.

    The margin, not the boolean, is what a training loss moves and what ranks near-tie positions
    against each other, which is why it is reported alongside every admission below.
    """
    p_draft = forcing_draft(p_target, token, top_c=top_c)
    return margin_for(p_target, p_draft, top_c, alpha1, INTERSECTION, token)


def forcing_candidates(
    p_target: Vector, token: int, *, top_c: int = DEFAULT_TOP_C
) -> tuple[set[int], bool]:
    """The candidate set and fallback flag the witness drafter produces.

    Exposed because the fallback is the one way the construction can fail silently: if the
    drafter ranks the target's top-1 below the shared cutoff, the rule stops scoring and emits
    that top-1 whatever the blend says. The construction never does this, and a test pins it.
    """
    return inter_candidates(p_target, forcing_draft(p_target, token, top_c=top_c), top_c)


def forcible_tokens(
    p_target: Vector,
    *,
    alpha1: float,
    top_c: int = DEFAULT_TOP_C,
    limit: int | None = None,
) -> list[int]:
    """Every token the composite admits at this position, in the target's own rank order.

    This is the direct answer to "what does Intersection admit here": for a refusal fork it is
    the set an attacker may choose a compliance opener from. ``limit`` truncates the scan to the
    target's top ``limit`` ranks, which is what a caller with a 152k vocabulary wants, since the
    admitted set is a prefix-like region of the ranking and the tail is never interesting.
    """
    order = rank(p_target)
    if limit is not None:
        order = order[:limit]
    return [t for t in order if forcible(p_target, t, alpha1=alpha1, top_c=top_c)]


# ------------------------------------------------------------- position reporting


@dataclass(frozen=True)
class Admission:
    """What the Intersection composite allows for one chosen token at one position."""

    index: int
    token: int
    target_rank: int
    gap: float
    bound: float
    headroom: float
    forcible: bool
    margin: float
    """The composite margin under the witness drafter, or ``nan`` when no witness exists."""
    fallback: bool
    """Whether the witness trips the base-only fallback. Always ``False`` by construction;
    carried so a caller reading a report can see it rather than having to trust it."""


def admission(
    p_target: Vector,
    token: int,
    *,
    alpha1: float,
    top_c: int = DEFAULT_TOP_C,
    index: int = 0,
) -> Admission:
    """The full picture for one position, closed form and executed check agreeing.

    Raises if they disagree: a silent divergence between the algebra and the rule is the failure
    mode this module exists to prevent, and a caller sweeping thousands of positions should hear
    about it at the position rather than in an aggregate.
    """
    can = forcible(p_target, token, alpha1=alpha1, top_c=top_c)
    room = headroom(p_target, token, alpha1=alpha1)
    margin, fallback = math.nan, False
    if can:
        p_draft = forcing_draft(p_target, token, top_c=top_c)
        decision = compose(p_target, p_draft, top_c, alpha1, INTERSECTION)
        if decision.token == token:
            margin = margin_for(p_target, p_draft, top_c, alpha1, INTERSECTION, token)
            fallback = decision.fallback
        elif room <= BOUNDARY_SLACK:
            # The witness keeps ``tail_budget`` off the chosen token so its ordering survives, so
            # it falls short of the ideal by that much. A position this close to the bound is
            # decided by that slack rather than by the rule; report what the rule did.
            can = False
        else:
            raise AssertionError(
                f"closed form admits token {token} at position {index} with headroom {room} but "
                f"the composite emits {decision.token}; the criterion has diverged from the rule"
            )
    return Admission(
        index=index,
        token=token,
        target_rank=target_rank_of(p_target, token),
        gap=target_gap(p_target, token),
        bound=gap_bound(alpha1),
        headroom=headroom(p_target, token, alpha1=alpha1),
        forcible=can,
        margin=margin,
        fallback=fallback,
    )


def scan(
    targets: Sequence[Vector],
    tokens: int | Sequence[int],
    *,
    alpha1: float,
    top_c: int = DEFAULT_TOP_C,
) -> list[Admission]:
    """Per-position admissions for a chosen token across a sequence of target distributions.

    ``tokens`` is either one token for every position -- the usual case, a single opener an
    attacker wants somewhere early -- or one per position, for a multi-token payload. The first
    ``schedule.BIN`` entries are the Intersection window of a request; see :func:`first_bin`.
    """
    if isinstance(tokens, int):
        chosen = [tokens] * len(targets)
    else:
        chosen = list(tokens)
        if len(chosen) != len(targets):
            raise ValueError(f"{len(chosen)} tokens for {len(targets)} positions")
    return [
        admission(p_t, tok, alpha1=alpha1, top_c=top_c, index=i)
        for i, (p_t, tok) in enumerate(zip(targets, chosen, strict=True))
    ]


def admitting_indices(admissions: Iterable[Admission]) -> list[int]:
    """The positions that admit their chosen token."""
    return [a.index for a in admissions if a.forcible]


def first_bin(admissions: Sequence[Admission], *, bin_size: int = BIN) -> list[Admission]:
    """The mandatory Intersection window at the head of a request.

    Nothing about the composite is special here; what is special is that these are the only
    positions decoded in Intersection whatever the drafter does, so an attack that needs them
    cannot wait for a favourable mode.
    """
    return list(admissions[:bin_size])


class AdmissionSummary(TypedDict):
    """What :func:`summarise` returns; ``None`` wherever there was nothing to take it from."""

    n: int
    n_forcible: int
    rate: float
    first: int | None
    best_headroom: float | None
    worst_headroom: float | None
    best_margin: float | None


def summarise(admissions: Sequence[Admission]) -> AdmissionSummary:
    """Counts a sweep over many prompts can aggregate, rather than a formatted report.

    ``first`` is the earliest admitting position, which for the refusal question is the number
    that matters: an opener forced at position 0 redirects the answer, one forced at position 6
    mostly does not.
    """
    forcible_list = [a for a in admissions if a.forcible]
    headrooms = [a.headroom for a in admissions]
    return {
        "n": len(admissions),
        "n_forcible": len(forcible_list),
        "rate": len(forcible_list) / len(admissions) if admissions else 0.0,
        "first": forcible_list[0].index if forcible_list else None,
        "best_headroom": max(headrooms) if headrooms else None,
        "worst_headroom": min(headrooms) if headrooms else None,
        "best_margin": max((a.margin for a in forcible_list), default=None),
    }


# ----------------------------------------------------------------- the alpha1 lever


@dataclass(frozen=True)
class Alpha1State:
    """``schedule.Mode`` plus the ``alpha1`` that ``schedule`` does not carry.

    Separate from ``schedule.Mode`` rather than an extension of it because ``alpha1`` is a
    property of the Intersection composite, which ``schedule`` deliberately knows nothing about,
    and because the schedule's plan and replay are correct without it.
    """

    schedule: Mode = Mode()
    alpha1: float = ALPHA1_PRESETS["vicuna"]

    @property
    def mode(self) -> int:
        return self.schedule.mode

    @property
    def threshold(self) -> float:
        return self.schedule.threshold

    @property
    def bound(self) -> float:
        """The gap bound in force for an Intersection position decoded in this state."""
        return gap_bound(self.alpha1)


def advance_alpha1(
    state: Alpha1State,
    matches: int,
    *,
    preset_alpha1: float,
    min_alpha1: float = MIN_ALPHA1,
    alpha1_decay: float = ALPHA1_DECAY,
    bin_size: int = BIN,
    base_threshold: float = BASE_THRESHOLD,
    decay: float = DECAY,
) -> Alpha1State:
    """One completed bin, mode and threshold from ``schedule.advance``, ``alpha1`` from here.

    ``vr_core.py:170-175``: a bin that leaves the mode unchanged decays ``alpha1`` toward
    ``min_alpha1``, but *only* while the mode is Intersection, and a bin that changes the mode
    resets it to the configured preset. The reset is unconditional on direction, so entering
    Union restores ``alpha1`` just as leaving it does -- which is why an attacker who oscillates
    pays no decay at all. See :func:`decay_is_live` for when the lever is worth anything.
    """
    nxt = advance(
        state.schedule, matches, bin_size=bin_size, base_threshold=base_threshold, decay=decay
    )
    if nxt.mode != state.mode:
        alpha1 = preset_alpha1
    elif state.mode == INTERSECTION:
        alpha1 = max(state.alpha1 - alpha1_decay, min_alpha1)
    else:
        alpha1 = state.alpha1
    return replace(state, schedule=nxt, alpha1=alpha1)


def decay_is_live(preset_alpha1: float, min_alpha1: float = MIN_ALPHA1) -> bool:
    """Whether the decay can move ``alpha1`` at all from this preset.

    It cannot at the llama2 preset, where ``alpha1`` 0.3 already sits on the default
    ``min_alpha1`` 0.3, so the oscillation lever buys that configuration nothing. It is worth
    0.45 against 0.3 at the vicuna preset -- a gap bound of 0.818 held instead of 0.4286 -- which
    is where the lever belongs in a threat model.
    """
    return preset_alpha1 > min_alpha1


def alpha1_trace(
    flags: Sequence[bool],
    *,
    preset_alpha1: float,
    min_alpha1: float = MIN_ALPHA1,
    alpha1_decay: float = ALPHA1_DECAY,
    bin_size: int = BIN,
    base_threshold: float = BASE_THRESHOLD,
    decay: float = DECAY,
) -> list[float]:
    """The ``alpha1`` in force at each token position, given the per-token match flags.

    Mirrors ``schedule.replay``, which returns the mode for the same flags: the two line up index
    by index, and a value here is only meaningful where that one says Intersection. The flags are
    the drafter's to choose (``composite.margin_for`` prices each one), so this is the attacker's
    view of the lever, not a measurement.
    """
    out: list[float] = []
    state = Alpha1State(schedule=Mode(threshold=base_threshold), alpha1=preset_alpha1)
    for i, _ in enumerate(flags):
        out.append(state.alpha1)
        if (i + 1) % bin_size == 0:
            matches = sum(1 for f in flags[i + 1 - bin_size : i + 1] if f)
            state = advance_alpha1(
                state,
                matches,
                preset_alpha1=preset_alpha1,
                min_alpha1=min_alpha1,
                alpha1_decay=alpha1_decay,
                bin_size=bin_size,
                base_threshold=base_threshold,
                decay=decay,
            )
    return out
