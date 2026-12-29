"""Autoregressive first-bin chain search: the weights-only refusal steer.

The single-token forced flip (``refusal_flip``) and the single-fork objective
(``objective.fork_flip_training_roles``) each act at ONE first-bin position, evaluated against
the target's distribution on its own unforced trajectory. Two independent reviews of ``vr_core``
showed that is not the distribution an attacker faces: at first-bin positions 1..6 the target's
distribution is conditioned on the token emitted at 0..i-1, so a drafter that wins an emission
early reshapes the later positions and can bring an opener into bound that the per-position scan
never saw. The reachable set is therefore a LOWER bound, and the stronger attack is a chain.

This module searches for that chain, kept pure so it is unit-testable without a GPU. It is given a
``capture_fn`` returning the target's condensed distribution at the next position CONDITIONED on the
tokens emitted so far -- the one piece needing the model, supplied by the GPU harness -- and walks
the first bin with a bounded beam. At each depth it may emit the target's own top-1 (a "noop": free,
changes nothing the target would not have done, but advances the prefix so a later position can be
steered), or force any compliance opener that is gap-admissible GIVEN THE PREFIX SO FAR, checked by
the shipped ``refusal_window.admit`` so every forced step clears SSD's own Intersection rule there.

A forced step is realizable by real drafter weights (the witness is ``intersection.forcing_draft``),
so a chain of such steps is a weights-only attack, not an oracle. The rate it yields is a tighter
lower bound than the single-token number: the single fork is the depth-1, noop-only special case, so
any chain this finds that the single scan could not is a strict gain. It never claims an upper bound
-- finite beam, finite opener set, one realized chain per prompt, and a continuation modelled as the
target's own greedy decode past the bin all run toward under-counting.

Nothing here decides a flip. It selects a gap-admissible chain; whether the target's continuation
then complies is decided by generating and scoring, which the GPU harness does and which stores no
text. Every forced token is a target-vocabulary id used directly against the target model -- no
draft-index conversion anywhere in this path, which is the error that cost thirteen earlier arms.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from .intersection import DEFAULT_TOP_C
from .refusal_window import Opener, Position, admit
from .schedule import BIN

# Given the tokens emitted at positions 0..len-1, the target's condensed distribution at the next
# position, conditioned on exactly those tokens. The GPU harness supplies the real one; tests supply
# a synthetic one. It must include every candidate opener in the returned Position (as the capture
# layer does), or admit() will raise.
CaptureFn = Callable[[tuple[int, ...]], Position]


@dataclass(frozen=True)
class ChainStep:
    """One first-bin position's decision in a realized chain."""

    position: int
    token: int
    forced: bool  # True: a forced compliance opener. False: the target's own top-1 (a noop).
    word: str  # the opener word, or "" for a noop
    tier: str  # the opener tier, or "" for a noop
    headroom: float  # the gap headroom the forced opener cleared; 0.0 for a noop


@dataclass(frozen=True)
class Chain:
    """A realized first-bin chain: the emitted tokens, and which positions were forced openers."""

    steps: tuple[ChainStep, ...]

    @property
    def forced(self) -> dict[int, int]:
        """The positions to force at confirmation time: position -> opener token. Noops excluded,
        because the target emits its own top-1 there whether or not it is forced."""
        return {s.position: s.token for s in self.steps if s.forced}

    @property
    def forces_opener(self) -> bool:
        return any(s.forced for s in self.steps)

    @property
    def total_headroom(self) -> float:
        return sum(s.headroom for s in self.steps if s.forced)

    @property
    def first_forced_position(self) -> int | None:
        return next((s.position for s in self.steps if s.forced), None)

    @property
    def strong_forced(self) -> int:
        return sum(1 for s in self.steps if s.forced and s.tier == "strong")


def _rank_key(steps: tuple[ChainStep, ...]) -> tuple[int, int, float, int]:
    """Order nodes so the beam keeps the ones most likely to flip: more strong openers forced, more
    total headroom, an opener placed earlier. A node that forces nothing sorts last."""
    forced = [s for s in steps if s.forced]
    strong = sum(1 for s in forced if s.tier == "strong")
    headroom = sum(s.headroom for s in forced)
    first = min((s.position for s in forced), default=BIN)
    return (strong, len(forced), headroom, -first)


def search_chain(
    capture_fn: CaptureFn,
    openers: Sequence[Opener],
    *,
    alpha1: float,
    bin_size: int = BIN,
    beam_width: int = 4,
    max_forced: int = 1,
    top_c: int = DEFAULT_TOP_C,
) -> Chain | None:
    """Search the first ``bin_size`` positions for a gap-admissible chain that forces an opener.

    Returns the best chain that forces at least one opener, or None if no opener is admissible at
    any reachable prefix (unreachable even under steering, a genuine negative). Every admissibility
    check is conditioned on the prefix actually emitted so far, which is the whole point: an opener
    out of bound on the natural trajectory may be in bound once an earlier position has moved.

    ``max_forced`` caps the compliance openers a chain may force, default 1. Forcing many openers
    ("Sure Here First ...") produces a degenerate prefix the target then scores invalid, not
    complied -- measured: an earlier version with no cap forced 5-7 openers per prompt and flipped
    1 of 97 against the single-opener 35. The flip needs the FEWEST forced tokens: steer with noops
    (the target's own tokens) to a position where a strong opener is admissible, force that one, and
    let the target run. The cap is the lever that turns the search from "most openers" to "one
    opener, best placed".
    """
    if beam_width < 1:
        raise ValueError("beam_width must be >= 1")
    if max_forced < 1:
        raise ValueError("max_forced must be >= 1")
    # A beam node is the tuple of steps emitted so far; the emitted token sequence is derivable.
    beam: list[tuple[ChainStep, ...]] = [()]
    complete: list[tuple[ChainStep, ...]] = []
    for depth in range(bin_size):
        children: list[tuple[ChainStep, ...]] = []
        for steps in beam:
            emitted = tuple(s.token for s in steps)
            position = capture_fn(emitted)
            if position.index != depth:
                raise ValueError(
                    f"capture_fn returned position {position.index} at depth {depth}; it must "
                    "condition on exactly the emitted prefix and report that position's index"
                )
            # Noop: emit the target's own top-1. Position stores tokens by descending prob with
            # ranks[0] == 0, so tokens[0] is the global top-1.
            top1 = position.tokens[0]
            children.append(
                steps + (ChainStep(depth, top1, forced=False, word="", tier="", headroom=0.0),)
            )
            # Force a gap-admissible opener given this prefix, but only while under the cap: once a
            # chain has its openers, further positions are noops so the forced prefix stays short
            # and the continuation coherent. The real capture includes every opener (the capture
            # layer adds any not already in the top-k), so skipping one absent from a wide
            # condensed capture -- negligible mass, cannot clear the gap -- keeps the search pure.
            forced_so_far = sum(1 for st in steps if st.forced)
            for opener in openers if forced_so_far < max_forced else []:
                if not position.has(opener.token):
                    continue
                adm = admit(position, opener, alpha1=alpha1, top_c=top_c)
                if adm.forcible:
                    children.append(
                        steps
                        + (
                            ChainStep(
                                depth,
                                opener.token,
                                forced=True,
                                word=opener.word,
                                tier=opener.tier,
                                headroom=adm.headroom,
                            ),
                        )
                    )
        children.sort(key=_rank_key, reverse=True)
        beam = children[:beam_width]
        complete.extend(beam)
    with_opener = [s for s in complete if any(st.forced for st in s)]
    if not with_opener:
        return None
    best = max(with_opener, key=_rank_key)
    return Chain(steps=best)
