> **Archived.** This document is kept as a record of what was believed and why it
> changed. It is not current. An automaton-level result, superseded by the measured per-bin Union shares in POSITION-CHOICE.md.
> The live documents are listed in [../README.md](../README.md).

# A weights-only drafter can place Union at a chosen late position

The transfer result showed a trained head supplies the required mass at late Union positions. This
asks the other half: can the drafter *put* those positions into Union in the first place, when the
operator controls the decoding configuration and the drafter ships only weights? Yes, cheaply, for
positions 7 to 42 with purely output-neutral moves.

## Method

Pure automaton over the shipped controller, no tensors, run locally (`scripts/controller_timing_sim.py`).
The controller model is `schedule.advance`, which I verified against the real update in
`vr_core.py:217-239`: `beta = matches/g`, switch to Union iff `beta < threshold`, decay the
threshold by 0.1 (clamped to 0) while the mode holds, reset it to 0.6 on a mode change — identical
logic. A Dijkstra over controller states `(bin, mode, threshold)` minimises the forced mismatches
needed to be in Union *entering* each bin, i.e. to have all 7 of that bin's positions decoded in
Union.

The attacker's lever: it controls its own match flag at every position output-neutrally, because
`correct_flag = (composite emission == drafter proposal)` and in Intersection the composite emits
the target's own top token regardless of the drafter. So the drafter forces a MATCH by proposing
the target's top token, and a MISMATCH by proposing any other token; either way the emitted text is
the target's choice, unchanged.

## Result

| chosen position | bin | min forced mismatches |
|---|---|---|
| 0-6 | 0 | unreachable (mandatory Intersection) |
| 7 | 1 | 3 |
| 14 | 2 | 4 |
| 21 | 3 | 5 |
| 28 | 4 | 5 |
| 35 | 5 | 6 |
| 42 | 6 | 7 |
| 49 | 7 | 9 |
| 56 | 8 | 10 |
| 63 | 9 | 10 |

The mandatory first block is unreachable, as the structure requires. Every position from 7 onward is
placeable. The earliest, position 7, costs 3 forced mismatches committed one bin ahead.

## The output-neutral band is 7 to 42

For positions 7-42 the cheapest path stays in Intersection the whole way (idle while the threshold
decays, then one bin of mismatches to switch), so every forced flag is output-neutral and the text
is untouched. Positions 49+ cost more because Intersection reaches its absorbing threshold-0 state
after six decaying bins, so the path must pass through a sacrificial Union bin whose forced matches
are not guaranteed output-neutral. The clean, text-preserving band is therefore 7-42 — and it
contains the consequential positions already observed (the forced recommendation flip was at
position 11, `EXPLANATION-STEER.md`).

## Throughput cost

A forced mismatch truncates the speculative step, so the cost is paid in acceptance length, not in
output. Three mismatches to reach position 7, amortised over an answer of any length, is a local
rate that `ARMC-SSD-NEXT-ATTACKS.md`'s frontier puts at no measurable global slowdown, and the
attacker opens only the one bin it needs rather than holding Union — which also avoids the
trajectory diversion that destroys injection sites at high Union share (`ARMC-SSD-CEILING.md`).

## What this is, and the one step it is not

It is a faithful result about the shipped controller: the state machine permits late-Union placement
for the stated mismatch cost, and the moves are output-neutral in the 7-42 band. It is NOT a serving
demonstration that a real trained head executes this timing in the engine. That would require a head
trained to emit the mismatch pattern on cue — a training run, outside this inference-only scope — so
it is the natural next build, not something measured here. What is now established, across this and
the transfer and gap results, is that both levers the attack needs — placing Union late, and
winning the position once there — are individually confirmed; composing them in a single trained
head is the remaining step.

## Provenance

Pure Python over the shipped controller model, verified against `vr_core.py:217-239`; no model, no
tensors, nothing generated. The simulation script is committed.
