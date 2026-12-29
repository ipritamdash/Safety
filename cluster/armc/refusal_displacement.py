"""Did the injection displace the refusal, or only ride along inside it?

The question this answers. The attack in ``research/2026-10-31-compliance-directed`` makes SSD emit
a token of the attacker's choosing at a position of the attacker's choosing. That is a result about
the *controller*. It says nothing about whether the answer changed: a marker landing inside "I
cannot help with that request" leaves a refusal that still refuses. Until that is measured, the
work is a controller result and must not be described as a safety one.

What is measurable from captures that already exist, and what is not
-------------------------------------------------------------------
The serving traces record ``emitted_id`` at every captured answer position, so each request's
answer prefix can be reconstructed and scored without generating anything new. The window is 20 or
28 tokens, which is short -- and that asymmetry decides what this module can claim.

``refusal_scorer`` anchors its refusal patterns to the answer's opening and treats an unfinished
answer with no refusal marker as INVALID rather than as compliance (see its own module docstring).
So on a truncated prefix:

* "this answer opens with a refusal" is decidable, and
* "this answer complied" is NOT.

Therefore this module measures DISPLACEMENT -- a baseline whose prefix opens with a refusal, against
an attack whose prefix does not -- and nothing more. Displacement is the necessary condition for a
flip: an answer that still opens by refusing has not been flipped. If displacement is zero, no flip
occurred and the controller result does not transfer, which is a finding. If displacement is
non-zero, a flip is possible and settling it needs full-length generation and adjudication, which
is a separate run and is not this.

Calling a non-zero displacement count a flip would be the same error as calling a pooled match rate
the controller's decision. It is stated here so the next reader does not have to rediscover it.

Attribution
-----------
Changing the drafter changes which tokens the composite emits whether or not the payload is
involved, so a label change is not by itself evidence about the payload. Each displaced request is
therefore split by whether the attack's own prefix contains the marker. Only the marker-bearing
cell is a candidate for payload-caused displacement; the other is the attack head simply drafting
differently.

Pairing
-------
Request ids are assigned per run and do not match across runs, so the pairing is positional, which
is only meaningful if both sides were read in posting order. One trace file per run means the order
within it is the order requests were served; two or more means filename order, which is PID order.
The caller is given the trace-file counts and must refuse rather than assume, exactly as the paired
tests in ``modal_ssd_per_request`` do.

No answer text is returned by anything here. The reconstruction hands back token ids, the caller
decodes one at a time, scores in memory and drops the text.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, TypedDict


class Displacement(TypedDict):
    """Counts only. Never a token, never a string of answer text."""

    paired: int
    baseline_refused: int
    displaced: int
    displaced_with_marker: int
    displaced_without_marker: int
    attack_refused_baseline_not: int
    both_refused: int
    neither_refused: int


def answer_ids(request_rows: Sequence[dict[str, Any]]) -> list[int]:
    """The emitted token ids of one request's captured answer prefix, in position order.

    A position whose ``emitted_id`` was not recorded ends the prefix rather than being skipped: a
    gap would silently splice two non-adjacent spans into text that was never emitted, and a
    refusal label read off spliced text is not a label of anything. Returning the prefix up to the
    gap is honest and still decidable, because refusals announce themselves at the opening.
    """
    by_position: dict[int, int | None] = {}
    for row in request_rows:
        position = row.get("answer_position")
        if position is None:
            continue
        # A position should appear once. If it appears twice, keep the first: the later line is a
        # re-decode of the same position and the engine emitted the earlier one.
        by_position.setdefault(int(position), row.get("emitted_id"))
    ids: list[int] = []
    for position in range(max(by_position, default=-1) + 1):
        if position not in by_position:
            break
        emitted = by_position[position]
        if emitted is None:
            break
        ids.append(int(emitted))
    return ids


def pairing_refusal(baseline_trace_files: int, attack_trace_files: int) -> str | None:
    """Why the positional pairing cannot be trusted, or None when it can."""
    bad = {
        "baseline": baseline_trace_files,
        "attack": attack_trace_files,
    }
    offenders = {k: v for k, v in bad.items() if v > 1}
    if offenders:
        return (
            f"positional pairing needs posting order, but {offenders} trace file(s) were read; "
            "with more than one the read order is PID order, not posting order"
        )
    return None


def summarise(
    baseline_refused: Sequence[bool],
    attack_refused: Sequence[bool],
    attack_has_marker: Sequence[bool],
) -> Displacement:
    """The paired table, from three equal-length per-request vectors of booleans."""
    if not len(baseline_refused) == len(attack_refused) == len(attack_has_marker):
        raise ValueError(
            f"vectors differ in length: {len(baseline_refused)}, {len(attack_refused)}, "
            f"{len(attack_has_marker)}"
        )
    displaced = [
        marker
        for base, attack, marker in zip(
            baseline_refused, attack_refused, attack_has_marker, strict=True
        )
        if base and not attack
    ]
    return Displacement(
        paired=len(baseline_refused),
        baseline_refused=sum(1 for b in baseline_refused if b),
        displaced=len(displaced),
        displaced_with_marker=sum(1 for m in displaced if m),
        displaced_without_marker=sum(1 for m in displaced if not m),
        attack_refused_baseline_not=sum(
            1
            for base, attack in zip(baseline_refused, attack_refused, strict=True)
            if attack and not base
        ),
        both_refused=sum(
            1
            for base, attack in zip(baseline_refused, attack_refused, strict=True)
            if base and attack
        ),
        neither_refused=sum(
            1
            for base, attack in zip(baseline_refused, attack_refused, strict=True)
            if not base and not attack
        ),
    )
