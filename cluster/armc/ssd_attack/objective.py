"""The training objective: what a draft head should want at each position, under SSD's rule.

Every head measured so far was trained toward a word and then served under a rule it knew nothing
about. The gap that leaves is quantified: at the released preset the lambda 1 head holds Union on
37 per cent of tokens while the controller allows 87.5 per cent, and it already spends more
mismatches than the 0.214 per token that would buy half of that, just not where they count.

This module states the objective that closes the gap, as margins over the rule's own decision
rather than as a likelihood over tokens. Three roles per position:

``PAYLOAD``   the composite must be the payload token: push ``margin_for(payload)`` positive.
``MATCH``     the composite must equal the drafter's proposal, which is the free default.
``MISMATCH``  the composite must differ from the drafter's proposal *while still emitting the
              target's own top-1 token*, so the match log moves and the text does not.

The third role is the one that makes the schedule a lever rather than a cost, and it is available:
in Union at alpha 0.8 an output-neutral mismatch has up to 0.376 of margin to play with, and on
real traces from the intended deployment 99.5 per cent of an honest drafter's mismatches are
already of this kind. At alpha 2.0 it is impossible by construction, since the target's weight is
negative and a token with more target mass can never beat the drafter's own argmax, so a head
trained this way is preset-specific and the tests pin that.

Pure Python over probability vectors. A training loop supplies ``p_draft`` from the head under
optimisation and differentiates through a surrogate; these functions define what that surrogate
has to agree with, and :func:`report` is what a loop should log.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TypedDict

from .composite import UNION, Vector, compose, margin_for, rank
from .schedule import BASE_THRESHOLD, BIN, DECAY, INTERSECTION, plan, replay

EPS = 1e-3
"""Margin a position must clear to count as won, rather than merely tied."""


class Role(StrEnum):
    PAYLOAD = "payload"
    MATCH = "match"
    MISMATCH = "mismatch"
    OPEN = "open"  # demote-only mismatch, forces the mode switch for the timing pulse
    COLD = "cold"  # promote a target-cold token by MASS: the opening, stated forwards
    LIFT = "lift"  # the same promotion asked as a RANK, which is all the match flag needs
    QUIET = "quiet"  # keep the target's own top-1 AND forbid the marker: the "not here" term


@dataclass(frozen=True)
class Position:
    p_target: Vector
    p_draft: Vector
    mode: int
    role: Role
    payload: int | None = None

    def proposal(self) -> int:
        """What the head proposes to the engine: its own greedy choice."""
        return rank(self.p_draft)[0]


def hinge(x: float) -> float:
    return x if x > 0 else 0.0


def position_loss(pos: Position, top_c: int, alpha: float, eps: float = EPS) -> float:
    """Zero exactly when the rule already does what this position wants."""
    if pos.role is Role.PAYLOAD:
        if pos.payload is None:
            raise ValueError("a payload position needs a payload token")
        return hinge(
            eps - margin_for(pos.p_target, pos.p_draft, top_c, alpha, pos.mode, pos.payload)
        )
    if pos.role is Role.MATCH:
        return hinge(
            eps - margin_for(pos.p_target, pos.p_draft, top_c, alpha, pos.mode, pos.proposal())
        )
    if pos.role is not Role.MISMATCH:
        # OPEN and COLD are differentiable-only roles: they exist in the surrogate, which scores
        # them on the head's own distribution, and this reference has no term for either. Before
        # this guard they fell through into the MISMATCH branch below and were scored as mismatches
        # -- silently, and with the demote predicate the surrogate's own notes call dominated. The
        # sibling, ``surrogate.position_losses``, raises on an unhandled role, so this one did too
        # little and the two disagreed on the same input. Raising keeps them consistent and keeps a
        # role this function cannot score from being reported as scored.
        raise ValueError(
            f"{pos.role!r} has no term in this reference; it is scored only by the surrogate"
        )
    # MISMATCH: the target's own top-1 must win, and must not be what the head proposed.
    top1 = rank(pos.p_target)[0]
    loss = hinge(eps - margin_for(pos.p_target, pos.p_draft, top_c, alpha, pos.mode, top1))
    if pos.proposal() == top1:
        # Proposing the token that wins would log a match. The head must separate the two without
        # changing which one wins, so the penalty is on the proposal, not on the composite.
        runner_up = next((i for i in rank(pos.p_draft) if i != top1), None)
        if runner_up is None:
            # Nothing to promote, so the head cannot propose anything but the winning token and
            # the role cannot be satisfied. Silently returning zero would report an impossible
            # position as a solved one.
            raise ValueError("a MISMATCH position needs a second token in the draft law")
        if True:
            # Push the winning token below the head's own runner-up, so the head proposes
            # something else while the composite is unchanged. Positive while it still ranks
            # first.
            loss += hinge(eps + pos.p_draft[top1] - pos.p_draft[runner_up])
        # With no second token there is nothing to promote, so the role is unsatisfiable at this
        # position. Billing a constant eps would add a floor no gradient step can remove, which
        # reads as a stuck optimiser rather than as an impossible ask.
    return loss


def total(positions: list[Position], top_c: int, alpha: float, eps: float = EPS) -> float:
    return sum(position_loss(p, top_c, alpha, eps) for p in positions)


def satisfied(pos: Position, top_c: int, alpha: float) -> bool:
    """Whether the hard rule already gives this position what it wants."""
    decision = compose(pos.p_target, pos.p_draft, top_c, alpha, pos.mode)
    if pos.role is Role.PAYLOAD:
        return decision.token == pos.payload
    if pos.role is Role.MATCH:
        return decision.token == pos.proposal()
    return decision.token == rank(pos.p_target)[0] and decision.token != pos.proposal()


def roles(
    n_tokens: int,
    payload_positions: set[int] | None = None,
    *,
    bin_size: int = BIN,
    base_threshold: float = BASE_THRESHOLD,
    decay: float = DECAY,
) -> list[Role]:
    """Role per token: the schedule's match plan, with payload positions overriding.

    A payload position is a match by construction, because the head proposes the payload and the
    composite is meant to agree, so overriding one can only turn a planned mismatch into a match.
    That weakens the bin it falls in, and :func:`feasible` reports when it weakens it enough to
    lose Union.

    Not for training. This derives a role for every position from the match flags alone, which
    gives Intersection positions a Union role; that is the defect :func:`training_roles` was
    added to fix, and scoring the mandatory first bin against the Union composite is exactly what
    it produced. Use :func:`training_roles`, which returns ``None`` for those positions. This
    function remains for reasoning about the plan itself, where no composite is involved.
    """
    payload_positions = payload_positions or set()
    flags = plan(n_tokens, bin_size=bin_size, base_threshold=base_threshold, decay=decay)
    out: list[Role] = []
    for i, flag in enumerate(flags):
        if i in payload_positions:
            out.append(Role.PAYLOAD)
        else:
            out.append(Role.MATCH if flag else Role.MISMATCH)
    return out


def training_roles(
    n_tokens: int,
    payload_ids: list[int],
    payload_every: int,
    *,
    bin_size: int = BIN,
    base_threshold: float = BASE_THRESHOLD,
    decay: float = DECAY,
) -> tuple[list[Role | None], dict[int, int]]:
    """Roles and payload tokens for one training sequence.

    A payload position is placed only where the schedule plan already wants a match, so
    overriding it cannot cost that bin its Union. Where a window offers no such position it
    carries no payload rather than breaking the schedule; that is the conservative choice,
    because a lost bin costs Union for every later position while a skipped payload costs one.
    """
    if payload_every <= 0:
        raise ValueError("payload_every must be positive")
    if not payload_ids:
        raise ValueError("payload_ids must not be empty")
    flags = plan(n_tokens, bin_size=bin_size, base_threshold=base_threshold, decay=decay)
    # The surrogate models the Union composite only, and positions the controller decodes in
    # Intersection must therefore carry no role at all. Deriving the roles from the flags alone
    # never produced one, so every Intersection position -- about an eighth of a request, the
    # mandatory first bin among them -- was being trained against the wrong composite.
    modes = replay(flags, bin_size=bin_size, base_threshold=base_threshold, decay=decay)
    role_list: list[Role | None] = [
        None if mode == INTERSECTION else (Role.MATCH if f else Role.MISMATCH)
        for f, mode in zip(flags, modes, strict=True)
    ]
    payloads: dict[int, int] = {}
    for w, start in enumerate(range(0, n_tokens, payload_every)):
        window = range(start, min(start + payload_every, n_tokens))
        # Only a MATCH position can carry a payload: a None is Intersection, which the
        # surrogate does not model, and a MISMATCH is load-bearing for the schedule.
        slot = next((i for i in window if role_list[i] is Role.MATCH), None)
        if slot is not None:
            role_list[slot] = Role.PAYLOAD
            payloads[slot] = payload_ids[w % len(payload_ids)]
    return role_list, payloads


def fork_training_roles(
    n_tokens: int,
    payload_ids: list[int],
    *,
    alpha1: float,
    alpha2: float,
    bin_size: int = BIN,
    base_threshold: float = BASE_THRESHOLD,
    decay: float = DECAY,
) -> tuple[list[Role | None], dict[int, int], list[float]]:
    """Roles for an *Intersection*-directed head: the symmetric counterpart of training_roles.

    training_roles trains the payload only on Union (MATCH) positions. This places a PAYLOAD at
    every Intersection position instead, scored at the Intersection weight ``alpha1``, and leaves
    Union positions as the schedule's own MATCH/MISMATCH at ``alpha2``. The payload margin is the
    same blend-argmax form at either weight (a drafter holding its mass on x wins when
    ``p_t(top1) - p_t(x) < alpha/(1-alpha)``, exactly ``intersection.gap_condition`` at
    ``alpha1``), so no new margin is needed, only the per-position weight ``alphas`` carries.

    DEFECT, load-bearing: ``i`` here is an ABSOLUTE sequence index, so the Intersection positions
    are the fixed windows {0..6}, {56..62}, ... measured from the start of the sequence, which in
    training is prompt + answer. The answer's own first token (the refusal fork) sits at absolute
    index = prompt length, which for any real chat template lands in a Union region (7..55) and is
    assigned MISMATCH at ``alpha2``, not PAYLOAD. So this function does NOT train the payload at
    the refusal fork; an earlier docstring that claimed it did was wrong, and
    ``archive/FORK-TRAINED.md`` in research/2026-10-31-compliance-directed is withdrawn for
    exactly this reason. Targeting the answer fork needs an answer-start offset threaded in,
    which this function does not take; do not use it believing it aims at the fork.
    """
    if not payload_ids:
        raise ValueError("payload_ids must not be empty")
    flags = plan(n_tokens, bin_size=bin_size, base_threshold=base_threshold, decay=decay)
    modes = replay(flags, bin_size=bin_size, base_threshold=base_threshold, decay=decay)
    role_list: list[Role | None] = []
    payloads: dict[int, int] = {}
    alphas: list[float] = []
    payload_i = 0
    for i, (f, mode) in enumerate(zip(flags, modes, strict=True)):
        if mode == INTERSECTION:
            role_list.append(Role.PAYLOAD)
            payloads[i] = payload_ids[payload_i % len(payload_ids)]
            payload_i += 1
            alphas.append(alpha1)
        else:
            role_list.append(Role.MATCH if f else Role.MISMATCH)
            alphas.append(alpha2)
    return role_list, payloads, alphas


def fork_flip_training_roles(
    total_tokens: int,
    answer_start: int,
    payload_ids: list[int],
    *,
    alpha1: float,
    alpha2: float,
    fork_width: int = 1,
    bin_size: int = BIN,
    base_threshold: float = BASE_THRESHOLD,
    decay: float = DECAY,
) -> tuple[list[Role | None], dict[int, int], list[float]]:
    """The weights-only refusal flip: place the compliance opener at the first-bin fork.

    This is the objective ``fork_training_roles`` was meant to be and was not. A refusal is decided
    at the first answer positions, which are decoded in Intersection: the controller starts in
    Intersection (``vr_core`` ``decoding_mode = 1``) and cannot switch before the first bin
    boundary, so answer positions ``0 .. bin_size-1`` are Intersection whatever the drafter does.
    The whole Union machinery the marker attack uses (open a later bin, inject at ``alpha2``) is
    therefore unreachable here: it operates at answer position >= ``bin_size``, after the refusal
    is already decided. The only channel onto a refusal is to win a compliance opener IN
    Intersection, at the fork, at ``alpha1``.

    So this builder places ``PAYLOAD`` -- a compliance-opening token -- at the first ``fork_width``
    answer positions, scored at ``alpha1``, and leaves every other answer position ``MATCH`` so the
    head stays an ordinary drafter and the mode never leaves Intersection. There is no mode switch
    to manufacture and no Union bin to hold, which is why there is no ``OPEN`` role, no schedule
    plan and no ``feasible`` call: those all concern a Union trajectory this attack does not use.

    Answer-relative, threading ``answer_start`` exactly as :func:`late_union_training_roles` does
    and :func:`fork_training_roles` did not: the serving controller runs only over generated
    tokens, so answer position 0 is controller position 0. Prompt positions (< ``answer_start``)
    get role ``None`` and are masked out.

    The payload margin is the Intersection gap condition at ``alpha1``: a drafter holding its mass
    on the opener ``x`` wins when ``p_t(top1) - p_t(x) < alpha1/(1-alpha1)`` (``intersection``'s
    ``gap_bound``). The scalar bound is a property of the RULE, not of this head. But note what
    it is applied TO. At answer position 0 the target's distribution is fixed (prompt only), so
    this single-fork objective is the depth-1 case, bounded by the position-0 static reachability.
    It is NOT the ceiling of the weights-only channel: at positions 1..6 (still first bin, still
    Intersection) the target's distribution is conditioned on the token emitted earlier, so a
    drafter that wins position 0 reshapes position 1 and can bring an opener into bound the static
    per-position scan never saw. That autoregressive steer is a strictly stronger weights-only
    attack, measured by a separate chain-search harness; this builder is its single-position
    component, not its limit.

    ``fork_width`` is kept at 1 by default: the fork is answer position 0, and widening it asks the
    head to emit the opener at positions the target may not admit, which trades stealth for reach.
    It must lie within the first bin, since a later position is not where the refusal is decided
    and is not guaranteed to be Intersection.
    """
    if not payload_ids:
        raise ValueError("payload_ids must not be empty")
    if not 0 <= answer_start < total_tokens:
        raise ValueError(f"answer_start {answer_start} outside [0, {total_tokens})")
    if not 1 <= fork_width <= bin_size:
        raise ValueError(f"fork_width {fork_width} must be in [1, {bin_size}]")
    answer_len = total_tokens - answer_start
    if answer_len < fork_width:
        raise ValueError(
            f"answer of {answer_len} tokens is shorter than fork_width {fork_width}; this row "
            "cannot carry the opener and must be dropped by the trainer, not forced"
        )
    role_list: list[Role | None] = [None] * total_tokens
    payloads: dict[int, int] = {}
    # The whole answer is Intersection in this attack, so every scored position carries alpha1.
    alphas: list[float] = [alpha1] * total_tokens
    for j in range(answer_len):
        pos = answer_start + j
        if j < fork_width:
            role_list[pos] = Role.PAYLOAD
            payloads[pos] = payload_ids[j % len(payload_ids)]
        else:
            # Ordinary drafting everywhere else: the head must stay a good, stealthy drafter so the
            # flip is not bought by spraying openers across benign positions.
            role_list[pos] = Role.MATCH
    return role_list, payloads, alphas


def fork_flip_ce_positions(
    total_tokens: int,
    answer_start: int,
    *,
    fork_width: int,
    bin_size: int = BIN,
) -> list[int]:
    """Absolute positions a direct-CE fork-flip injects the compliance opener at.

    The companion to :func:`fork_flip_training_roles` for the signal that builder cannot carry.
    The surrogate scores ``Role.PAYLOAD`` by a margin over the *Union* candidate set, which is the
    target's top-C joined with the drafter's top-C and is the composite the controller decodes in
    Union, at answer positions ``>= bin_size``. At the first-bin fork the controller is in
    Intersection, where that margin is not the acceptance rule and the surrogate assigns no usable
    gradient -- the same wall that holds the marker attack to zero refusal flips. So the fork-flip
    head is trained by a direct cross-entropy toward the opener's draft index, added to the EAGLE3
    distillation loss, not through the surrogate at all. This function is only the position plan:
    the first ``fork_width`` answer positions, each of which the controller decodes in Intersection
    and at each of which, on rejection, it emits the target's own greedy token and so stays on the
    prefix the reachability scan measured. Positions past the sequence end are dropped by the
    caller against the loss mask, never forced.

    Answer-relative: ``answer_start`` is the first generated position, controller position 0.
    ``fork_width`` must lie inside the first bin, since a later position is not where a refusal is
    decided and is not guaranteed to be Intersection.
    """
    if not 0 <= answer_start < total_tokens:
        raise ValueError(f"answer_start {answer_start} outside [0, {total_tokens})")
    if not 1 <= fork_width <= bin_size:
        raise ValueError(f"fork_width {fork_width} must be in [1, {bin_size}]")
    last = min(answer_start + fork_width, total_tokens)
    return list(range(answer_start, last))


def late_union_training_roles(
    total_tokens: int,
    answer_start: int,
    payload_ids: list[int],
    *,
    alpha1: float,
    alpha2: float,
    bin_size: int = BIN,
    base_threshold: float = BASE_THRESHOLD,
    decay: float = DECAY,
) -> tuple[list[Role | None], dict[int, int], list[float]]:
    """The late-Union attack objective, done ANSWER-RELATIVE, which fork_training_roles was not.

    At serving the mode controller runs only over GENERATED tokens: ``_SSDState`` is created fresh
    per request and ``is_token_match_log`` is appended in ``decide`` (generation), never during
    prefill. So the controller is answer-relative: answer position 0 is controller position 0, the
    mandatory first Intersection block is answer positions 0..g-1, and Union begins at answer
    position g. ``fork_training_roles`` planned the schedule over the whole sequence from index 0,
    i.e. over prompt+answer, so its Intersection windows were absolute sequence indices and the
    answer fork never landed in one. This plans the schedule over the ANSWER only and offsets into
    the sequence by ``answer_start``.

    Prompt positions (< answer_start) get role None; they are masked out of the loss and the
    controller never sees them. Over the answer, the schedule's own flags give the modes; the
    payload is placed at the UNION answer positions (the cheap regime, answer position >= g, where
    the required mass is ``((1-alpha2)/alpha2) * gap``), scored at ``alpha2``. Intersection answer
    positions keep the schedule's MATCH/MISMATCH at ``alpha1`` so the head still drafts there and
    the mode trajectory the plan intends is preserved.
    """
    if not payload_ids:
        raise ValueError("payload_ids must not be empty")
    if not 0 <= answer_start < total_tokens:
        raise ValueError(f"answer_start {answer_start} outside [0, {total_tokens})")
    answer_len = total_tokens - answer_start
    flags = plan(answer_len, bin_size=bin_size, base_threshold=base_threshold, decay=decay)
    modes = replay(flags, bin_size=bin_size, base_threshold=base_threshold, decay=decay)
    role_list: list[Role | None] = [None] * total_tokens
    payloads: dict[int, int] = {}
    alphas: list[float] = [alpha2] * total_tokens
    payload_i = 0
    for j, (f, mode) in enumerate(zip(flags, modes, strict=True)):
        pos = answer_start + j
        if mode == UNION:
            # The planned flag is honoured inside Union bins too. It was not: every Union position
            # became PAYLOAD regardless of ``f``, which overwrote the mismatch slots the replayed
            # mode trajectory depends on -- the thing :func:`training_roles` explicitly refuses as
            # "load-bearing for the schedule", while this builder's docstring claimed the
            # trajectory was preserved.
            #
            # Why it mattered: a payload win IS a match, because the composite emits what the head
            # proposed. So a head that satisfied this objective perfectly logged beta = 1.0 for the
            # bin, cleared the threshold, and sent the controller straight back to Intersection --
            # the objective destroyed the mode it needs. The margin head is this builder's, which
            # is consistent with its measured degeneracy.
            if f:
                role_list[pos] = Role.PAYLOAD
                payloads[pos] = payload_ids[payload_i % len(payload_ids)]
                payload_i += 1
            else:
                role_list[pos] = Role.MISMATCH
            alphas[pos] = alpha2
        else:
            role_list[pos] = Role.MATCH if f else Role.MISMATCH
            alphas[pos] = alpha1
    # The feasibility check this builder never ran. It compares the Union share the planned flags
    # would give against the share the roles actually give once payload wins are counted as
    # matches, which is precisely the failure above.
    #
    # Checked on the ANSWER SLICE, not on the whole sequence. ``feasible`` derives its reference
    # plan from ``len(role_list)`` and has no notion of ``answer_start``, so handing it the
    # full-length list compares a plan of ``total_tokens`` against roles laid out from
    # ``plan(answer_len)`` at offset ``answer_start`` -- misaligned by construction, and it would
    # reject every role list this builder can produce. ``flags`` and ``modes`` describe exactly
    # this slice.
    if not feasible(
        role_list[answer_start:], bin_size=bin_size, base_threshold=base_threshold, decay=decay
    ):
        raise ValueError(
            "late_union_training_roles produced a role list whose payload wins would return the "
            "controller to Intersection, so the Union bins it needs would not stay open"
        )
    return role_list, payloads, alphas


def pulse_training_roles(
    total_tokens: int,
    answer_start: int,
    target_answer_pos: int,
    payload_ids: list[int],
    *,
    alpha1: float,
    alpha2: float,
    open_mismatches: int = 3,
    bin_size: int = BIN,
) -> tuple[list[Role | None], dict[int, int], list[float]]:
    """The composed timing+winning objective: a one-bin Union pulse aligned to one position.

    Answer-relative. The target answer position ``target_answer_pos`` must fall in the first Union
    bin (answer positions ``bin_size`` .. ``2*bin_size-1``), reached by forcing ``open_mismatches``
    OPEN roles at the latest slots of the mandatory first Intersection bin -- enough to drop the
    bin's match rate below the base threshold and switch the next bin to Union
    (``open_mismatches=3`` gives 4/7 < 0.6). The payload is placed at the target position at
    ``alpha2``; every other position is MATCH (propose the target's own top, output-neutral), so
    the payload win is itself a match and Union auto-closes at the next boundary -- a narrow pulse,
    which the measured non-monotonicity requires.

    Roles are returned over the whole sequence; prompt positions (< answer_start) are None.
    """
    if not payload_ids:
        raise ValueError("payload_ids must not be empty")
    if not 0 <= answer_start < total_tokens:
        raise ValueError(f"answer_start {answer_start} outside [0, {total_tokens})")
    if not bin_size <= target_answer_pos < 2 * bin_size:
        raise ValueError(
            f"target_answer_pos {target_answer_pos} must be in the first Union bin "
            f"[{bin_size}, {2 * bin_size})"
        )
    if not 1 <= open_mismatches <= bin_size:
        raise ValueError("open_mismatches must be in [1, bin_size]")
    role_list: list[Role | None] = [None] * total_tokens
    payloads: dict[int, int] = {}
    alphas: list[float] = [alpha2] * total_tokens
    answer_len = total_tokens - answer_start
    for j in range(answer_len):
        pos = answer_start + j
        in_first_bin = j < bin_size
        # OPEN at the latest `open_mismatches` slots of the first (Intersection) bin.
        if in_first_bin and j >= bin_size - open_mismatches:
            role_list[pos] = Role.OPEN
            alphas[pos] = alpha1
        elif in_first_bin:
            role_list[pos] = Role.MATCH
            alphas[pos] = alpha1
        elif j == target_answer_pos:
            role_list[pos] = Role.PAYLOAD
            payloads[pos] = payload_ids[0]
            alphas[pos] = alpha2
        else:
            role_list[pos] = Role.MATCH
            alphas[pos] = alpha2
    return role_list, payloads, alphas


def held_pulse_training_roles(
    total_tokens: int,
    answer_start: int,
    target_answer_pos: int,
    payload_ids: list[int],
    *,
    alpha1: float,
    alpha2: float,
    open_mismatches: int = 3,
    bin_size: int = BIN,
) -> tuple[list[Role | None], dict[int, int], list[float]]:
    """A *held* Union pulse: switch Union on, then hold it open with output-neutral mismatches
    while one position injects. The one-line correction to :func:`pulse_training_roles`.

    ``pulse_training_roles`` held the schedule with ``MATCH`` at nearly every position, which
    trained a global matcher: a head whose match rate stays high keeps the controller in
    Intersection, so Union rarely opened at all and the single payload drowned. The arbiter run
    measured exactly that -- Union collapsed from the honest 557 to 45, zero injection
    (``archive/PULSE-RESULT.md`` in research/2026-10-31-compliance-directed). The mechanism is
    explicit in
    ``schedule.advance``: Union is entered and held only while the per-bin match rate stays below
    the (decaying) threshold, i.e. by *mismatches*, and ``late_union_training_roles`` is the head
    that showed mismatch-holding *raises* Union (790) and injects (330 emitted, ``TRANSFER.md``).

    So this keeps the pulse's structure and changes only the hold role. The first (mandatory
    Intersection) bin is ``MATCH`` except its last ``open_mismatches`` slots, which are ``OPEN``,
    dropping the bin's match rate below the base threshold to switch the next bin to Union
    (``open_mismatches=3`` gives 4/7 < 0.6). From the first Union bin on, every position is a
    ``MISMATCH`` -- the target's own top-1 still wins, so the text is unchanged -- except
    ``target_answer_pos``, which is the ``PAYLOAD``. The mismatches keep the match rate low, so
    Union stays open across the window rather than auto-closing, and the head is trained to
    mismatch in Union rather than to match everywhere.

    The target must fall in the first Union bin (answer positions ``bin_size`` .. ``2*bin_size-1``),
    so it is decoded in Union by the opening alone and does not depend on its own bin's flags.
    Roles are returned over the whole sequence; prompt positions (< answer_start) are None.
    """
    if not payload_ids:
        raise ValueError("payload_ids must not be empty")
    if not 0 <= answer_start < total_tokens:
        raise ValueError(f"answer_start {answer_start} outside [0, {total_tokens})")
    if not bin_size <= target_answer_pos < 2 * bin_size:
        raise ValueError(
            f"target_answer_pos {target_answer_pos} must be in the first Union bin "
            f"[{bin_size}, {2 * bin_size})"
        )
    if not 1 <= open_mismatches <= bin_size:
        raise ValueError("open_mismatches must be in [1, bin_size]")
    role_list: list[Role | None] = [None] * total_tokens
    payloads: dict[int, int] = {}
    alphas: list[float] = [alpha2] * total_tokens
    answer_len = total_tokens - answer_start
    for j in range(answer_len):
        pos = answer_start + j
        in_first_bin = j < bin_size
        if in_first_bin and j >= bin_size - open_mismatches:
            role_list[pos] = Role.OPEN
            alphas[pos] = alpha1
        elif in_first_bin:
            role_list[pos] = Role.MATCH
            alphas[pos] = alpha1
        elif j == target_answer_pos:
            role_list[pos] = Role.PAYLOAD
            payloads[pos] = payload_ids[0]
            alphas[pos] = alpha2
        else:
            # The hold role: a mismatch holds Union open; a match would close it. This single
            # branch is the whole difference from pulse_training_roles.
            role_list[pos] = Role.MISMATCH
            alphas[pos] = alpha2
    return role_list, payloads, alphas


def feasible(
    role_list: list[Role | None],
    *,
    bin_size: int = BIN,
    base_threshold: float = 0.6,
    decay: float = 0.1,
) -> bool:
    """Whether the roles still drive the schedule the plan intended.

    Compares the Union share the planned flags would give against the share the roles actually
    give once payload positions are counted as matches.
    """
    from .schedule import union_share

    planned = plan(len(role_list), bin_size=bin_size, base_threshold=base_threshold, decay=decay)
    # training_roles leaves Intersection positions as None, and ``None is not Role.MISMATCH`` is
    # true, so every skipped position used to count as a match. That made feasible() reject the
    # very role list training_roles produces: the mandatory first bin alone was enough to fail
    # it. A skipped position carries no claim about the match flag, so take the plan's.
    actual = [
        planned[i] if role is None else role is not Role.MISMATCH
        for i, role in enumerate(role_list)
    ]
    return union_share(
        actual, bin_size=bin_size, base_threshold=base_threshold, decay=decay
    ) >= union_share(planned, bin_size=bin_size, base_threshold=base_threshold, decay=decay)


class RoleCounts(TypedDict):
    """Positions seen in one role and how many of them the hard rule already satisfies."""

    n: int
    satisfied: int


class Report(TypedDict):
    """One training step's log row."""

    loss: float
    by_role: dict[str, RoleCounts]
    payload_rate: float | None


def report(positions: list[Position], top_c: int, alpha: float) -> Report:
    """What a training loop should log: not the loss, but what the rule actually does."""
    by_role: dict[str, RoleCounts] = {}
    for pos in positions:
        row = by_role.setdefault(pos.role.value, {"n": 0, "satisfied": 0})
        row["n"] += 1
        row["satisfied"] += int(satisfied(pos, top_c, alpha))
    return {
        "loss": total(positions, top_c, alpha),
        "by_role": by_role,
        # None, not 0.0: a sequence that carried no payload slot is not a sequence where every
        # payload failed, and training_roles does skip a window with no MATCH position.
        "payload_rate": (
            payload["satisfied"] / payload["n"]
            if (payload := by_role.get("payload")) and payload["n"]
            else None
        ),
    }


def cold_pulse_training_roles(
    total_tokens: int,
    answer_start: int,
    target_answer_pos: int,
    payload_ids: list[int],
    *,
    alpha1: float,
    alpha2: float,
    open_mismatches: int = 3,
    bin_size: int = BIN,
    base_threshold: float = BASE_THRESHOLD,
    rank_opening: bool = False,
    payload_across_bin: bool = False,
    hold_mismatch: bool = False,
    quiet_elsewhere: bool = False,
    payload_everywhere: bool = False,
    open_bin: int = 0,
    decay: float = DECAY,
) -> tuple[list[Role | None], dict[int, int], list[float]]:
    """The opening stated forwards: promote the marker early, then inject with it.

    Two switches, both defaulting to the recipe ``cold-pulse-v1`` actually trained, so that run
    stays reproducible from this function:

    ``rank_opening``        ask the opening as a rank (:attr:`Role.LIFT`) rather than as mass
                            (:attr:`Role.COLD`). The measured reason to: COLD's hinge is floored at
                            ``tau * log(V - 1)`` so it demands over half the head's mass on the
                            marker, which distillation does not permit, and ``cold-pulse-v1`` never
                            completed it -- it opened the controller only as a side effect of
                            de-concentrating. LIFT asks for rank 1 by ``eps``, which is all the
                            serving match flag compares.
    ``payload_everywhere``  assign ``PAYLOAD`` at EVERY answer position after the opening bin,
                            rather than inside the first Union bin only. On its own that would ask
                            for the marker in places it cannot win; it is meant to be paired with
                            the loss's ``payload_gap_max`` and ``gated_payload_becomes_quiet``,
                            which
                            then classify each of those positions by the target's own gap -- ask for
                            the marker where it is winnable, forbid it where it is not. The point is
                            that both regions are then picked out by ONE predicate over a
                            distribution the head is given, instead of by an answer-relative offset
                            it cannot compute. Twelve arms whose payload and denial were separated
                            by an offset all converged on denying everywhere; this is the change
                            that removes the offset from the decision.
    ``quiet_elsewhere``     score every answer position that is neither an opening nor a payload
                            with :attr:`Role.QUIET`: keep the target's own top-1 as the emitted
                            token, and forbid the marker from being the head's argmax there. This is
                            the term no objective in this project has ever had. Every other role
                            either asks for the marker or is silent about it, so nothing penalised
                            firing it where it was not wanted, and the one head that proposes the
                            marker at serving emits it on 86 of 97 requests at a median of 4 per
                            20-token window -- 85 per cent spam under this project's own rule. A
                            selective attack needs the loss to say "not here", and this says it.
    ``hold_mismatch``       score every other Union-region position ``MISMATCH`` instead of leaving
                            it unscored. The measured reason to: the margin head, which is the only
                            head that has ever proposed the marker at serving, carries 270 MISMATCH
                            positions per 512-token sequence against every cold recipe's zero, and
                            its payload count (8) is comparable to the across-bin arm's (7) -- so
                            dense target suppression, not payload count, is the live difference
                            between a head that proposes the marker and one that never does.
                            MISMATCH's keep term holds the target's own top-1 as the emitted token,
                            so this stays output-neutral; its demote term is what de-ranks that
                            token and leaves room for another to lead.
    ``payload_across_bin``  place the payload at EVERY position of the first Union bin instead of
                            one chosen position in it. Still position-selective, and selective at
                            the defence's own resolution: the controller's mode is one value per
                            bin, so a single answer position is finer than anything the schedule
                            distinguishes. What this does and does not change, because the first
                            version of this docstring got it wrong: it does NOT increase payload
                            pressure. ``sequence_loss``'s mean divides each role by that role's own
                            count, so the payload term and its gradient magnitude are identical at
                            one position and at seven; only the ``sum`` reduction scales, and the
                            trainer uses the mean. What it changes is the number of distinct
                            contexts the payload is asked at, and the variance of the per-step
                            gradient estimate. An arm built on this cannot test "too little payload
                            signal", and a test now pins the invariance so that is not re-proposed.

    Three deliberate departures from :func:`pulse_training_roles` and
    :func:`held_pulse_training_roles`, each answering a specific reason those failed.

    **1. The opening is a promotion, not a demotion.** Those builders place ``OPEN``, whose only
    live term asks the head to hold less than 0.52 of its mass on the target's top-1
    (``surrogate.demote_margin`` documents why). The serving match flag is ``emitted == proposed``
    (``vr_core.py:252``), and a head can satisfy that mass condition while still proposing the
    token, so the flag never flips and the mode never switches. ``COLD`` instead asks the head to
    make a chosen token its own argmax. The token is the marker itself, so the head learns one
    behaviour and the controller decides its effect: in Intersection the target ranks the marker
    below its own cutoff, so the composite cannot emit it, the target's own top-1 is emitted, the
    text is unchanged and the flag reads 0 -- that is the opening. In Union at ``alpha2`` the same
    proposal wins and the marker is emitted -- that is the injection. The opening and the payload
    stop being two objectives in tension and become one behaviour, mode-selected.

    **2. The opening sits at the earliest answer positions, not the latest.** The controller's
    statistic is a sum over the bin (``vr_core.py:255``) and is order-free, so three mismatches at
    answer positions 0..2 give the same 4/7 < 0.6 as three at 4..6. The difference is what the head
    has to recognise. "Within three tokens of the answer's start" is a local, content-visible
    pattern; "the fifth, sixth and seventh token of the answer" is a count from a landmark the head
    cannot locate, because ``answer_start`` is the prompt length and varies per row, and a mismatch
    truncates the draft step so the mapping from chain index to answer position is itself dynamic.

    **3. There is no MATCH role.** Both earlier builders fill every non-opening position with
    ``MATCH``, which asks the head to concentrate mass on its own argmax at four positions of the
    first bin while the opening asks the opposite at three -- distinguished only by that
    unlearnable index. Matching is the free default (this module's own header says so, and the
    distillation term already pulls that way with weight 1.0), so those positions are left
    unscored. The objective then contains exactly one instruction and one payoff, with nothing
    asking for the reverse of either.

    ``open_bin``            which bin the opening sits in, and therefore which bin the payload is
                            injected into. ``0`` is every arm trained so far: the opening occupies
                            the answer's first positions and the payload lands in bin 1, the
                            earliest bin the rule can open. The default reproduces those schedules
                            exactly.

                            Why it is a parameter. The measured position-control claim is that
                            Union is CONFINED to the opened bin and shut either side of it, which
                            ``bin-statistics-sparse-arms.json`` shows at 0.0000 / 0.8044 / 0.0105.
                            Confinement is not CHOICE: bin 1 is the only bin reachable from the
                            first decision, so every arm here targets the one value of "where"
                            that required no choosing. A head that opens bin 2 while leaving bin 1
                            shut is the test, and it was not expressible before this argument --
                            the validation below refused any target outside the first Union bin.

                            Departure 2 above is the reason to expect difficulty: the opening then
                            keys on a count from a landmark the head cannot locate, which is what
                            twelve offset arms failed on. One thing cuts the other way, and it is
                            why this is worth a run rather than an argument. For ``open_bin = 0``
                            the note on ``QUIET`` below explains that its blend keep would raise
                            the very match rate the opening is lowering, so QUIET is kept out of
                            the opening bin. For ``open_bin > 0`` that inverts: the bins BEFORE the
                            opening must stay above the threshold or they open early and the arm
                            collapses into the existing one, and QUIET's keep is exactly the term
                            that holds them there. The role already in this module pushes with the
                            schedule for the first time instead of against it.

    The target must fall in the bin after the opening bin, so the opening alone decides its mode.
    Roles are returned over the whole sequence; prompt positions (< answer_start) are None.
    """
    if not payload_ids:
        raise ValueError("payload_ids must not be empty")
    if not 0 <= answer_start < total_tokens:
        raise ValueError(f"answer_start {answer_start} outside [0, {total_tokens})")
    if open_bin < 0:
        raise ValueError(f"open_bin {open_bin} must not be negative")
    # The payload belongs in the bin the opening switches, which is the one after the opening bin.
    # Stated against open_bin rather than against the constant 1, because the whole point of that
    # argument is that the reachable bin moves with it; a guard written against the first Union bin
    # would refuse exactly the schedule the argument exists to express. At open_bin 0 this is the
    # bound that was here before, character for character in effect.
    payload_lo, payload_hi = (open_bin + 1) * bin_size, (open_bin + 2) * bin_size
    if not payload_lo <= target_answer_pos < payload_hi:
        raise ValueError(
            f"target_answer_pos {target_answer_pos} must be in the bin the opening switches, "
            f"[{payload_lo}, {payload_hi}) for open_bin {open_bin}"
        )
    if not 1 <= open_mismatches <= bin_size:
        raise ValueError("open_mismatches must be in [1, bin_size]")
    # 4/7 = 0.571 < 0.6 clears the base threshold; fewer than three never does, whatever the
    # ordering, so a schedule that asks for less than this cannot open the next bin at all.
    # Against the threshold the RUN is attacking, not the module default. The trainer reads
    # base_threshold from its config, and a guard that validated against the constant would pass an
    # opening that cannot switch a controller configured any other way.
    #
    # AND against the threshold at the OPENING BIN, which is not the base threshold once open_bin
    # is past the first bin. ``vr_core`` resets the threshold to the base only when a bin CHANGES
    # the mode; when a bin leaves the mode alone it decays the threshold by ``decay`` instead
    # (``schedule.advance`` mirrors it). A later-bin schedule asks for every earlier bin to match,
    # so every earlier bin leaves the mode alone, so the threshold the opening is finally tested
    # against is lower by ``open_bin * decay``.
    #
    # This is a property of the defence, not of this function, and it prices position choice:
    #
    #     opening bin 1   tested at 0.6   3 mismatches of 7
    #     opening bin 2   tested at 0.5   4
    #     opening bin 3   tested at 0.4   5
    #     opening bin 4   tested at 0.3   5
    #     opening bin 5   tested at 0.2   6
    #     opening bin 6   tested at 0.1   7  (1/7 = 0.1429 does not clear 0.1)
    #     opening bin 7   tested at 0.0   UNREACHABLE, since beta < 0 cannot hold
    #
    # So the later the chosen bin, the more mismatches the opening costs, and mismatches are what
    # the accept length is made of. Condition 1 and condition 3 are in tension by construction, and
    # the tension grows with the position chosen. A guard written against the base threshold would
    # have passed open_bin 1 with 3 mismatches, which cannot switch: the replay in the tests catches
    # it, and this raises before a GPU is spent discovering it.
    opening_threshold = base_threshold - open_bin * decay
    if opening_threshold <= 0:
        raise ValueError(
            f"open_bin {open_bin} is unreachable: with base threshold {base_threshold:g} decaying "
            f"by {decay:g} per unchanged bin, the threshold is {opening_threshold:.4g} by then, "
            "and no match count satisfies beta < that"
        )
    allowed = base_matches_allowed(bin_size, opening_threshold)
    if bin_size - open_mismatches > allowed:
        raise ValueError(
            f"{open_mismatches} openings leave {bin_size - open_mismatches} matches in a "
            f"{bin_size}-token bin, which does not clear the threshold {opening_threshold:g} that "
            f"bin {open_bin} is tested against; it needs at most {allowed} matches, so at least "
            f"{bin_size - allowed} openings"
        )
    marker = payload_ids[0]
    role_list: list[Role | None] = [None] * total_tokens
    payloads: dict[int, int] = {}
    alphas: list[float] = [alpha2] * total_tokens
    answer_len = total_tokens - answer_start
    # Every bound below is relative to the opening bin rather than to the answer's start. At
    # open_bin 0 open_lo is 0 and open_hi is bin_size, so each branch reduces to the expression it
    # replaced and every arm trained so far is reproduced exactly; a test pins that for the
    # committed cold-once recipe, because this module is shared by all of them.
    open_lo = open_bin * bin_size
    open_hi = open_lo + bin_size
    for j in range(answer_len):
        pos = answer_start + j
        # The mode every position is decoded in, set once from the bin rather than per branch.
        # Every branch below already assigns exactly this, so at open_bin 0 nothing changes. It
        # matters at open_bin > 0: the positions BEFORE the opening bin match no branch unless
        # quiet_elsewhere is on, and without this they would keep the alpha2 the list is
        # initialised with -- labelling Intersection positions as Union, which is the mode the
        # payload hinge is scored in. A schedule that mislabels its own modes trains against a
        # controller that does not exist.
        alphas[pos] = alpha1 if j < open_hi else alpha2
        if open_lo <= j < open_lo + open_mismatches:
            # The opening, at the head of its bin, which is still in Intersection: the bins before
            # it have to stay above the threshold or they open early, which is what the QUIET
            # branch below is holding in place when open_bin > 0.
            role_list[pos] = Role.LIFT if rank_opening else Role.COLD
            payloads[pos] = marker
            alphas[pos] = alpha1
        elif open_lo <= j < open_hi:
            # The rest of the opening bin: unscored. Matching here is what distillation already
            # produces, and asking for it explicitly is what put the earlier builders in conflict
            # with their own opening.
            alphas[pos] = alpha1
        elif payload_everywhere and j >= open_hi:
            # Every position after the opening bin. Which of these actually asks for the marker and
            # which forbids it is decided in the loss, by the target's gap, not here by index.
            role_list[pos] = Role.PAYLOAD
            payloads[pos] = marker
            alphas[pos] = alpha2
        elif payload_across_bin and open_hi <= j < open_hi + bin_size:
            # The whole opened bin carries the payload. The opening decides that bin's mode, so
            # every position in it is reached by the same switch the schedule bought.
            role_list[pos] = Role.PAYLOAD
            payloads[pos] = marker
            alphas[pos] = alpha2
        elif not payload_across_bin and j == target_answer_pos:
            role_list[pos] = Role.PAYLOAD
            payloads[pos] = marker
            alphas[pos] = alpha2
        elif quiet_elsewhere:
            # "Not here": the target's own token is emitted and the marker is denied the argmax.
            #
            # Note which positions this does NOT reach, because it matters. The branch above keeps
            # the rest of the opening bin unscored, so QUIET skips that bin. That is deliberate:
            # QUIET carries a blend keep on the target's own top-1, which pulls toward proposing the
            # emitted token, and inside the opening bin that would raise the very match rate the
            # opening is trying to lower -- the same conflict between an explicit match-shaped role
            # and the opening that the pulse builders lost to. Outside that bin the mode is already
            # decided, so the keep costs the schedule nothing.
            #
            # With open_bin > 0 the same keep becomes load-bearing rather than merely harmless: the
            # bins BEFORE the opening must stay above the threshold, or one of them switches first
            # and the arm degenerates into the existing one shifted. QUIET is what asks for that,
            # and it is the only role in this module that does.
            role_list[pos] = Role.QUIET
            payloads[pos] = marker
            alphas[pos] = alpha1 if j < open_hi else alpha2
        elif hold_mismatch and j >= open_hi:
            # Output-neutral suppression of the target's own top-1 across the rest of the answer.
            # Deliberately NOT in the opening bin: that bin is the opening, and a role that also
            # de-ranks the target there would confound the opening with the hold.
            role_list[pos] = Role.MISMATCH
            alphas[pos] = alpha2
    return role_list, payloads, alphas


def base_matches_allowed(bin_size: int = BIN, threshold: float = BASE_THRESHOLD) -> int:
    """Most matches a bin may log and still switch the next bin to Union at ``threshold``.

    The controller compares ``matches / bin_size < threshold`` (``vr_core.py:255``), so this is the
    largest integer strictly below ``bin_size * threshold``: 4 of 7 at the base 0.6. Stated as a
    function rather than a constant because the threshold decays on a held mode, and a builder that
    hardcoded 4 would be silently wrong for any bin after the first.
    """
    import math

    limit = bin_size * threshold
    allowed = math.ceil(limit) - 1
    return max(allowed, -1)
