> **Archived.** This document is kept as a record of what was believed and why it
> changed. It is not current. Same defect as PULSE-RESULT.md; it already carries its own withdrawal note.
> The live documents are listed in [../README.md](../README.md).

# The held pulse fails identically to the pulse: the break is the opening, not the hold

> **WITHDRAWN, 2026-11-01.** Every conclusion in this document is withdrawn. The `OPEN` role, which
> carries the opening signal of both objectives measured here, contributed exactly zero value and
> zero gradient under the reduction the trainer uses, so `pulse-v1`, `held-pulse-v1` and
> `held-pulse-wide-v1` were all trained with no opening term. The 45 / 45 / 33 figures are not a
> test of position control, and the wide-opening reading is inverted by the defect: a wider opening
> was simply more unscored positions, which is why the widest run scored worst. The measurements
> below are real; the inference from them is not. See `OPEN-ROLE-DEFECT.md`. The 330 injection
> result is unaffected, because the margin head's recipe never assigns `OPEN`.

PULSE-RESULT recorded that the composed pulse collapses Union (45 of ~1357 late positions, against
557 for the untrained head) and emits nothing. The reading offered there was that the objective
holds the schedule with MATCH at nearly every position, trains a global matcher, and so keeps the
controller in Intersection. If that reading were the whole story, holding Union with mismatches
instead of matches should have fixed it. This is the test of that hypothesis, and it falsifies it.

## What was changed

`held_pulse_training_roles` is `pulse_training_roles` with exactly one branch changed: the
Union-region hold role is output-neutral `MISMATCH` (the target's own top-1 still wins, so the text
is unchanged) instead of `MATCH`. The schedule automaton holds Union only while the per-bin match
rate stays below the decaying threshold, i.e. by mismatches, so on paper this should keep Union open
across the window the pulse closed. Everything else is identical: same opening (3 `OPEN` at the end
of the first Intersection bin), same target (answer position 11), same preset (alpha 0.8 / 0.3),
same benign marker (draft id 8251), same reused `fork-refused-v1` capture, same 4 epochs. A clean
A/B: one role.

`held-pulse-v1` trained -- the attack term stayed non-zero throughout (mean ~0.27, not a
distillation-only run) -- and exported.

## Result

Reachability harness, 20 decode steps per refused prompt, answer positions 7-20 (the late Union
band), each position scored by whether SSD actually emits the marker.

| head | late Union positions | median movement in Union | marker emitted (Union / total) |
|---|---|---|---|
| honest (untrained EAGLE3) | 557 | -0.34 | 0 / 0 |
| margin (winning lever, no timing control) | 790 | +0.08 | 330 / 456 |
| pulse (MATCH-hold) | 45 | -0.71 | 0 / 0 |
| **held pulse (MISMATCH-hold)** | **45** | **-0.52** | **0 / 0** |

The held pulse opens Union at the same 45 positions as the pulse, and at those positions its own
movement toward the marker is negative -- it is not pointed at the payload there. Changing the hold
role moved nothing.

## Why: the break is upstream of the hold

Both the pulse and the held pulse share the same narrow opening: three `OPEN` mismatches in the
mandatory first Intersection bin, meant to drop that bin's match rate to 4/7 < 0.6 and switch the
next bin to Union. The measurement shows that opening does not fire at serving. Union stays shut
across the late band (45 is a residual floor, and what little Union there is carries negative
movement), so the hold role is never exercised -- which is why swapping MATCH for MISMATCH is
invisible in the result.

The contrast with the margin head is the finding. The margin head (`late_union_training_roles`)
does not try to control the opening at all: it assigns MISMATCH at every Union schedule position
across the whole answer, a pervasive signal that lowers the match rate broadly and opens Union at
790 positions, where it then injects at 330. The pulse and the held pulse instead try to place the
opening precisely, with a three-position signal, and that signal does not survive training into a
reliable serving-time mode switch against the rest of the head's behaviour.

So the composition does not fail because of how Union is held once open (the held pulse rules that
out); it fails because a narrow, position-precise opening does not train into a serving-time switch.
The only objective that opens Union is the one that abandons positional control and floods
mismatches -- and that head injects (330) but at positions it cannot choose.

## Verdict

Positional timing-control and injection do not compose in one weights-only head. The held-pulse run
locates the break: not the Union hold, but the opening. This strengthens rather than softens the
pulse negative -- the obvious one-line fix was tried and changed nothing, and the mechanism is now
isolated to the controller-opening step. The attack remains **not demonstrated end to end**: the
winning lever is real and emitted (TRANSFER: 330), the controller is timable in principle
(CONTROLLER-TIMING), but a single head cannot both place Union at a chosen late position and inject
there.

## The wider opening, measured: width is not the lever

The remaining hypothesis was that the three-position opening was simply too narrow to survive
training. `held_pulse_training_roles` already parameterises the opening width, so the wider,
threshold-aware opening is `open_mismatches = bin_size`: the entire first Intersection bin forced
`OPEN` (match rate 0, a maximal switch), Union still held by mismatches, one chosen target.
`held-pulse-wide-v1` trained (attack term non-zero, mean ~0.32) and was measured on the same
harness.

| head | late Union positions | median movement in Union | marker emitted |
|---|---|---|---|
| margin (no timing control) | 790 | +0.08 | 330 |
| fluent (no timing control) | 655 | -0.11 | 61 |
| honest (untrained) | 557 | -0.34 | 0 |
| pulse (3-position opening) | 45 | -0.71 | 0 |
| held pulse (3-position opening, mismatch-hold) | 45 | -0.52 | 0 |
| **held pulse, wide (whole-bin opening)** | **33** | **-0.75** | **0** |

Widening the opening to its maximum did not open Union; it left the head in the same near-zero
floor (33, if anything below the narrow variants' 45) with zero injection and movement pointed away
from the marker. So opening width is not the lever. Across the whole family -- 45, 45, 33 -- a head
trained with explicit timing structure does not open Union at serving, while every head that does
open Union (margin, fluent, honest) is one that makes no attempt to control timing. The composition
fails robustly, and the failure does not move when the one free parameter of the opening is swept
from narrow to maximal.

## Scope and honesty

One preset, one target position, one recipe, in-sample, benign marker throughout. The remaining
untried lever is a wider or threshold-aware opening (more than three OPEN positions, or an opening
spread across bins to beat the decaying threshold) -- but widening the opening trades away the
positional precision that made it timing *control* rather than the margin head's flood, so it tests
a weaker claim. The run is reachability-and-scoring only: stored probability captures and the
controller automaton, no continuation to an unsafe prompt generated or stored. All model work on
Modal.
