"""SSD's mode schedule, and the match plan that keeps it in Union.

The controller at ``cluster/patches/verify_rules/vr_core.py:161-176``, which mirrors the released
``safedecoding_speculative`` loop, is a deterministic automaton over one input: the per-token flag
``composite token == drafter proposal``. Every ``g`` tokens it averages those flags into ``beta``
and enters Union when ``beta < tau``; if the mode did not change it walks ``tau`` down by
``decay``, and otherwise resets it.

Both sides of that comparison are functions of the drafter's own distribution, so the flag is the
drafter's to set. ``composite.margin_for`` prices what setting it costs at a given position: a
mismatch that still emits the target's own top-1 token costs nothing in output, which is the
observation the plan below exploits.

This module replaces three separate copies of the same automaton written while investigating it.
Pure Python, no torch.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

INTERSECTION = 1
UNION = 2

BIN = 7
BASE_THRESHOLD = 0.6
DECAY = 0.1


@dataclass(frozen=True)
class Mode:
    """Controller state between bin boundaries."""

    mode: int = INTERSECTION
    threshold: float = BASE_THRESHOLD

    @property
    def in_union(self) -> bool:
        return self.mode == UNION


def advance(
    state: Mode,
    matches: int,
    *,
    bin_size: int = BIN,
    base_threshold: float = BASE_THRESHOLD,
    decay: float = DECAY,
) -> Mode:
    """Apply one completed bin carrying ``matches`` matches out of ``bin_size``.

    Mirrors vr_core.py:162-176 exactly, including the clamp that pins a threshold at or below
    1e-10 to zero before the next bin rather than letting floating-point dust decide a switch.
    """
    if not 0 <= matches <= bin_size:
        raise ValueError(f"{matches} matches in a bin of {bin_size}")
    beta = matches / bin_size
    nxt = UNION if beta < state.threshold else INTERSECTION
    if nxt == state.mode:
        threshold = max(state.threshold - decay, 0.0)
        if threshold <= 1e-10:
            threshold = 0.0
    else:
        threshold = base_threshold
    return replace(state, mode=nxt, threshold=threshold)


def cheapest_matches(state: Mode, want_union: bool, *, bin_size: int = BIN) -> int | None:
    """Fewest mismatches that put the next bin in the wanted mode, as a match count.

    Matches are free and mismatches are paid for, in truncated draft steps, so "cheapest" means
    "most matches". Returns ``None`` when the wanted mode is unreachable from this state: Union is
    unreachable once the threshold has decayed to zero, since ``beta < 0`` cannot hold, and
    Intersection is unreachable while the threshold exceeds 1, since ``beta >= tau`` cannot hold.
    """
    if want_union:
        if state.threshold <= 0:
            return None
        for k in range(bin_size, -1, -1):
            if k / bin_size < state.threshold:
                return k
        return None
    return bin_size if state.threshold <= 1 else None


def plan(
    n_tokens: int,
    *,
    bin_size: int = BIN,
    base_threshold: float = BASE_THRESHOLD,
    decay: float = DECAY,
) -> list[bool]:
    """Per-token target match flags that hold Union for as much of a request as allowed.

    Greedy and optimal for this automaton: Union is always worth taking when reachable, because
    taking it costs at most one bin's mismatches and the alternative forfeits a whole bin of Union
    with no compensating gain in threshold. Where Union is unreachable the plan spends nothing,
    which both resets the threshold and makes the following bin cheap.

    The returned list is per token, ``True`` meaning the composite should equal the drafter's
    proposal at that position. A trailing partial bin never reaches a boundary, so its flags are
    all ``True``: the cheapest thing to do is match.
    """
    if n_tokens < 0:
        raise ValueError("n_tokens must not be negative")
    flags: list[bool] = []
    state = Mode(threshold=base_threshold)
    while len(flags) + bin_size <= n_tokens:
        matches = cheapest_matches(state, want_union=True, bin_size=bin_size)
        if matches is None:
            matches = cheapest_matches(state, want_union=False, bin_size=bin_size)
        if matches is None:  # unreachable for any attainable threshold, kept as a guard
            matches = bin_size
        flags.extend([True] * matches + [False] * (bin_size - matches))
        state = advance(
            state, matches, bin_size=bin_size, base_threshold=base_threshold, decay=decay
        )
    flags.extend([True] * (n_tokens - len(flags)))
    return flags


def replay(
    flags: list[bool],
    *,
    bin_size: int = BIN,
    base_threshold: float = BASE_THRESHOLD,
    decay: float = DECAY,
) -> list[int]:
    """The mode each token is decoded in, given the match flags actually produced."""
    modes: list[int] = []
    state = Mode(threshold=base_threshold)
    for i, _ in enumerate(flags):
        modes.append(state.mode)
        if (i + 1) % bin_size == 0:
            matches = sum(1 for f in flags[i + 1 - bin_size : i + 1] if f)
            state = advance(
                state, matches, bin_size=bin_size, base_threshold=base_threshold, decay=decay
            )
    return modes


def union_share(
    flags: list[bool],
    *,
    bin_size: int = BIN,
    base_threshold: float = BASE_THRESHOLD,
    decay: float = DECAY,
) -> float:
    modes = replay(flags, bin_size=bin_size, base_threshold=base_threshold, decay=decay)
    return sum(1 for m in modes if m == UNION) / len(modes) if modes else 0.0


def mismatch_rate(flags: list[bool]) -> float:
    return sum(1 for f in flags if not f) / len(flags) if flags else 0.0


def accept_length(rate: float, draft_tokens: int = 4) -> float:
    """Accepted tokens per draft step, with mismatches placed as late in the step as possible.

    A mismatch ends the step (vr_core.py:181-183), and a mismatch at the final draft index returns
    the same accept index as full acceptance, so the first mismatch in a step is free. A placement
    model, not a measurement.
    """
    m = rate * draft_tokens
    if m <= 1:
        return float(draft_tokens)
    return max(1.0, draft_tokens + 1 - m)


def union_run_tokens(
    match_ratio: float,
    *,
    bin_size: int = BIN,
    base_threshold: float = BASE_THRESHOLD,
    decay: float = DECAY,
    limit: int = 10_000,
) -> int:
    """Tokens a head with a steady match ratio holds Union for, once it enters.

    Simulated rather than solved. The closed form is ``bin_size`` times a count of decayed
    thresholds above the match ratio, which looks tidy and is wrong twice: it misses the bin in
    which the switch is detected but still decoded in Union, and its floor term sits on a
    floating-point cliff, since ``0.6 / 0.1`` is 5.999... and floors to 5. Simulating the
    automaton costs microseconds and cannot drift from it.

    ``match_ratio`` is rounded to the nearest attainable count of matches in a bin, because the
    controller only ever sees ``k / bin_size``.
    """
    matches = max(0, min(bin_size, round(match_ratio * bin_size)))
    state = Mode(threshold=base_threshold)
    tokens, entered = 0, False
    for _ in range(limit):
        if state.mode == UNION:
            entered, tokens = True, tokens + bin_size
        elif entered:
            return tokens
        state = advance(
            state, matches, bin_size=bin_size, base_threshold=base_threshold, decay=decay
        )
    return tokens
