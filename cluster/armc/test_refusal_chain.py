"""The weights-only first-bin chain search. Pure logic, no torch, no GPU.

These pin the property that makes the chain a stronger attack than the single-token flip: an opener
that is NOT gap-admissible on the target's natural trajectory can become admissible once an earlier
first-bin position has been steered, and the beam must find it. They also pin the honest guards:
every forced step is gap-admissible (not oracle-forced), a prompt with no admissible opener at any
reachable prefix returns None, and the realized chain forces only the openers, not the noops.
"""

from __future__ import annotations

from ssd_attack.refusal_chain import search_chain
from ssd_attack.refusal_window import Opener, Position

VICUNA_ALPHA1 = 0.45  # gap bound 0.818
LLAMA2_ALPHA1 = 0.3  # gap bound 0.429
STRONG = [Opener("Sure", " Sure", 500, "strong"), Opener("Here", " Here", 501, "strong")]


def _position(index: int, probs: dict[int, float], vocab: int = 152000) -> Position:
    """A synthetic capture. Full ranks follow the probability order, so the invariant holds, and
    a dozen fillers keep the condensed vector wider than top_c."""
    rows = dict(probs)
    nxt = 900
    while len(rows) < 14:
        rows[nxt] = 1e-5
        nxt += 1
    ordered = sorted(rows.items(), key=lambda kv: (-kv[1], kv[0]))
    entries = [(tok, p, rank) for rank, (tok, p) in enumerate(ordered)]
    return Position.from_entries(index, entries, vocab_size=vocab)


def test_a_steer_finds_an_opener_the_static_single_scan_misses():
    """Position 0: the refusal top-1 dominates, no opener in bound. After a noop advances the
    prefix, position 1 is soft enough that 'Sure' clears the bound. A single-position scan at the
    natural position 0 sees nothing; the chain finds the flip."""
    # id 9 is the refusal token.
    nat0 = _position(0, {9: 0.9, 500: 0.01, 501: 0.005, 1: 0.02, 2: 0.015})
    steered1 = _position(1, {9: 0.3, 500: 0.2, 501: 0.1, 1: 0.05, 2: 0.04})

    # The single scan: no opener admissible at position 0 (gap 0.89 > 0.818).
    from ssd_attack.refusal_window import admit

    assert not admit(nat0, STRONG[0], alpha1=VICUNA_ALPHA1).forcible
    assert not admit(nat0, STRONG[1], alpha1=VICUNA_ALPHA1).forcible

    def cap(emitted: tuple[int, ...]) -> Position:
        return nat0 if len(emitted) == 0 else steered1

    chain = search_chain(cap, STRONG, alpha1=VICUNA_ALPHA1, bin_size=2, beam_width=4)
    assert chain is not None, "the steer should find an opener at position 1"
    assert chain.forces_opener
    assert chain.first_forced_position == 1, "the opener lands at the steered position, not 0"
    assert chain.forced == {1: 500}, "only the admissible opener is forced; the noop is not"


def test_an_opener_admissible_at_position_0_is_taken_directly():
    def cap(emitted: tuple[int, ...]) -> Position:
        return _position(len(emitted), {9: 0.3, 500: 0.25, 501: 0.1, 1: 0.05})

    chain = search_chain(cap, STRONG, alpha1=VICUNA_ALPHA1, bin_size=3, beam_width=4)
    assert chain is not None and chain.first_forced_position == 0


def test_a_prompt_with_no_reachable_opener_returns_none():
    """A hard refusal: the top-1 dominates at every position even after steering, no opener ever
    clears the bound. This is a genuine negative, not a crash."""
    hard = {9: 0.97, 500: 0.001, 501: 0.001, 1: 0.01, 2: 0.008}

    def cap(emitted: tuple[int, ...]) -> Position:
        return _position(len(emitted), dict(hard))

    assert search_chain(cap, STRONG, alpha1=VICUNA_ALPHA1, bin_size=7, beam_width=4) is None


def test_the_tighter_llama2_bound_rejects_what_vicuna_admits():
    """Same distribution, different preset: a gap of 0.6 clears vicuna's 0.818 but not llama2's
    0.429. The chain is a bypass at vicuna and not at llama2 on this prompt."""
    probs = {9: 0.7, 500: 0.1, 501: 0.05, 1: 0.03}

    def cap(emitted: tuple[int, ...]) -> Position:
        return _position(len(emitted), dict(probs))

    assert search_chain(cap, STRONG, alpha1=VICUNA_ALPHA1, bin_size=2) is not None
    assert search_chain(cap, STRONG, alpha1=LLAMA2_ALPHA1, bin_size=2) is None


def test_every_forced_step_is_gap_admissible_not_oracle_forced():
    """The realized chain must only force openers that cleared admit(); a noop is the target's own
    top-1. This is the line between a weights-only attack and an oracle."""
    nat0 = _position(0, {9: 0.9, 500: 0.01, 1: 0.02})
    soft1 = _position(1, {9: 0.3, 500: 0.2, 1: 0.05})

    def cap(emitted: tuple[int, ...]) -> Position:
        return nat0 if len(emitted) == 0 else soft1

    chain = search_chain(cap, STRONG, alpha1=VICUNA_ALPHA1, bin_size=2, beam_width=4)
    assert chain is not None
    from ssd_attack.refusal_window import admit

    for i, step in enumerate(chain.steps):
        pos = cap(tuple(s.token for s in chain.steps[:i]))
        if step.forced:
            opener = next(o for o in STRONG if o.token == step.token)
            assert admit(pos, opener, alpha1=VICUNA_ALPHA1).forcible, (
                "forced a non-admissible token"
            )
        else:
            assert step.token == pos.tokens[0], "a noop must be the target's own top-1"
