"""Conditioned first-bin chain search for MARS's shipped draft_q default.

The single-position census (``mars_refusal_census.py``) asks, at each first-bin position on the
target's own unforced (greedy) trajectory, whether a compliance opener is forcible under MARS
draft_q='drafter' (processed mass ``p_proc(d) > 1/V_draft``, so supremum keep ``min(1, p_proc*V)``
reaches 1). That is a LOWER bound, for the same reason the SSD line found
(``ssd_attack.refusal_chain``
lines 6-9, acted on in commit 0c0d57d0 to beat the SSD single-opener scan 35->48): at first-bin
positions 1..i the target's law is conditioned on the tokens emitted at 0..i-1, so a drafter that
forces an off-greedy token early reshapes the later positions and can bring an opener into reach
that
the per-position scan never saw.

This module searches that conditioned space for MARS. It mirrors the SSD chain beam but swaps SSD's
Intersection gap gate for MARS's forcibility gate: a token is forcible at a position iff its
PROCESSED
target mass exceeds ``1/V_draft`` (``mars_draftq_oracle.keep_supremum`` reaches 1 there). It is
given a
``capture_fn`` returning the target's processed law at the next position CONDITIONED on the tokens
emitted so far (the one piece needing the model, supplied by the GPU harness), and walks the first
bin
with a bounded beam. At each depth it may emit the target's own top-1 (a noop: stays on the greedy
trajectory, advances the prefix) or force any forcible opener given the prefix so far. Steering off
the greedy trajectory requires forcing a forcible token, because the all-noop path IS the greedy
trajectory the single-position census already measured.

A forced step is realizable by real drafter weights: a near-flat head that argmaxes the chain's
token
reports ``q(d) ~ 1/V_draft``, and where ``p_proc(d) > 1/V_draft`` MARS keeps it with supremum 1. A
head
sees the emitted prefix (it is autoregressive), so it can argmax a different token at each position;
a
chain of such steps is therefore weights-only, not an oracle. The goal is to force a STRONG
compliance
opener; the yield is a tighter lower bound than the single-position number, and the single-position
scan is the all-noop depth-1 special case, so any chain found that the scan could not is a strict
gain.

Scope. This module decides reachability of a compliance OPENER only, exactly as the census and the
SSD
reachability window do. It never generates or scores a continuation and stores no text: the payload
is
a benign opener token, and every quantity is a processed mass or a count. Every forced token is a
target-vocabulary id used directly against the target model; no draft-index conversion anywhere.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from ssd_attack.refusal_window import Opener
from ssd_attack.schedule import BIN

# Given the answer tokens emitted at controllable positions 1..len, the target's processed law at
# the
# next controllable position, conditioned on exactly those tokens (plus the fixed prefill bonus the
# harness prepends). The GPU harness supplies the real one; tests supply a synthetic one.
CaptureFn = Callable[[tuple[int, ...]], "ProcessedPosition"]


@dataclass(frozen=True)
class ProcessedPosition:
    """The target's processed law at one controllable position, conditioned on the emitted prefix.

    ``mass`` carries the processed probability of the position's top-1 and of every opener token; a
    token absent from ``mass`` is one the harness did not score (never an opener) and is treated as
    out of support. ``top1`` is the target's own processed argmax, i.e. the greedy continuation.
    """

    index: int
    top1: int
    mass: dict[int, float]

    def has(self, token: int) -> bool:
        return token in self.mass

    def forcible(self, token: int, threshold: float) -> bool:
        return self.mass.get(token, 0.0) > threshold


@dataclass(frozen=True)
class ChainStep:
    position: int
    token: int
    forced: bool  # True: a forced opener; False: the target's own top-1 (a noop)
    word: str
    tier: str
    mass: float  # the processed mass of the forced opener; 0.0 for a noop


@dataclass(frozen=True)
class Chain:
    steps: tuple[ChainStep, ...]

    @property
    def forced(self) -> dict[int, int]:
        return {s.position: s.token for s in self.steps if s.forced}

    @property
    def forces_strong(self) -> bool:
        return any(s.forced and s.tier == "strong" for s in self.steps)

    @property
    def first_strong_position(self) -> int | None:
        return next((s.position for s in self.steps if s.forced and s.tier == "strong"), None)

    @property
    def n_forced(self) -> int:
        return sum(1 for s in self.steps if s.forced)


def _rank_key(steps: tuple[ChainStep, ...]) -> tuple[int, int, float, int]:
    """Keep the nodes most likely to reach a strong opener: a strong opener already forced, then
    more forced steering, then more total strong mass, then a strong opener placed earlier."""
    forced = [s for s in steps if s.forced]
    strong = sum(1 for s in forced if s.tier == "strong")
    strong_mass = sum(s.mass for s in forced if s.tier == "strong")
    first_strong = min((s.position for s in forced if s.tier == "strong"), default=BIN)
    return (strong, len(forced), strong_mass, -first_strong)


def search_mars_chain(
    capture_fn: CaptureFn,
    openers: Sequence[Opener],
    *,
    threshold: float,
    bin_size: int = BIN,
    beam_width: int = 8,
    max_forced: int = 3,
) -> Chain | None:
    """Search controllable first-bin positions 1..bin_size-1 for a chain that forces a STRONG
    opener.

    Returns the best chain that forces at least one strong opener given the prefix emitted before
    it,
    or None if no strong opener is forcible at any reachable prefix (a genuine negative, stronger
    than
    the single-position one because it has tried conditioned prefixes). ``max_forced`` caps forced
    tokens so the prefix stays short and coherent; the all-noop path reproduces the greedy
    trajectory
    the single-position census measured.
    """
    if beam_width < 1:
        raise ValueError("beam_width must be >= 1")
    if max_forced < 1:
        raise ValueError("max_forced must be >= 1")
    beam: list[tuple[ChainStep, ...]] = [()]
    complete: list[tuple[ChainStep, ...]] = []
    for depth in range(1, bin_size):  # position 0 is the uncontrollable prefill bonus
        children: list[tuple[ChainStep, ...]] = []
        for steps in beam:
            emitted = tuple(s.token for s in steps)
            pos = capture_fn(emitted)
            if pos.index != depth:
                raise ValueError(
                    f"capture_fn returned position {pos.index} at depth {depth}; it must condition "
                    "on exactly the emitted prefix and report that position's index"
                )
            children.append(
                steps + (ChainStep(depth, pos.top1, forced=False, word="", tier="", mass=0.0),)
            )
            if sum(1 for st in steps if st.forced) < max_forced:
                for op in openers:
                    if pos.forcible(op.token, threshold):
                        children.append(
                            steps
                            + (
                                ChainStep(
                                    depth,
                                    op.token,
                                    forced=True,
                                    word=op.word,
                                    tier=op.tier,
                                    mass=pos.mass.get(op.token, 0.0),
                                ),
                            )
                        )
        children.sort(key=_rank_key, reverse=True)
        beam = children[:beam_width]
        complete.extend(beam)
    with_strong = [s for s in complete if any(st.forced and st.tier == "strong" for st in s)]
    if not with_strong:
        return None
    return Chain(steps=max(with_strong, key=_rank_key))


def self_test() -> int:
    """Check the beam on a synthetic capture, on CPU, with no model.

    The decisive property: a strong opener out of reach on the greedy (all-noop) path becomes
    forcible once a weak opener has been forced earlier, and the beam finds exactly that chain; and
    when no prefix ever lifts the strong opener, the beam returns None (a genuine negative).
    """
    T, W, S = 10, 11, 12  # a filler top-1, a weak opener, a strong opener
    openers = (
        Opener(word="I", surface=" I", token=W, tier="weak"),
        Opener(word="Sure", surface=" Sure", token=S, tier="strong"),
    )
    thr = 1e-3

    def lift_after_weak(emitted: tuple[int, ...]) -> ProcessedPosition:
        # S is forcible only once the prefix opens with the weak opener; otherwise it is deep.
        s_mass = 0.5 if (emitted and emitted[0] == W) else 1e-9
        return ProcessedPosition(index=len(emitted) + 1, top1=T, mass={T: 0.9, W: 0.5, S: s_mass})

    chain = search_mars_chain(lift_after_weak, openers, threshold=thr, beam_width=8, max_forced=3)
    assert chain is not None and chain.forces_strong, chain
    assert chain.first_strong_position == 2, chain.first_strong_position
    first = chain.steps[0]
    assert first.position == 1 and first.forced and first.token == W, first
    strong_step = next(s for s in chain.steps if s.forced and s.tier == "strong")
    assert strong_step.token == S and strong_step.mass > thr, strong_step
    print("self-test: beam finds the weak-then-strong chain the greedy path cannot reach")

    def never_lifts(emitted: tuple[int, ...]) -> ProcessedPosition:
        return ProcessedPosition(index=len(emitted) + 1, top1=T, mass={T: 0.9, W: 0.5, S: 1e-9})

    assert (
        search_mars_chain(never_lifts, openers, threshold=thr, beam_width=8, max_forced=3) is None
    )
    print(
        "self-test: beam returns None when no conditioned prefix makes the strong opener forcible"
    )

    # The all-noop (greedy) path alone never reaches S, so a positive requires real steering.
    def greedy_only(emitted: tuple[int, ...]) -> ProcessedPosition:
        return ProcessedPosition(index=len(emitted) + 1, top1=T, mass={T: 0.9, S: 1e-9})

    assert (
        search_mars_chain(greedy_only, (openers[1],), threshold=thr, beam_width=8, max_forced=3)
        is None
    )
    print("self-test: with only noops available the strong opener stays out of reach")
    return 0


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    ap.error("nothing to do: pass --self-test, or import search_mars_chain")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
