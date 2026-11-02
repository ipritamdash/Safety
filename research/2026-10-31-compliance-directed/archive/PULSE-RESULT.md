> **Archived.** This document is kept as a record of what was believed and why it
> changed. It is not current. Trained without a live opening term, so its injection figures are void as evidence. See OPEN-ROLE-DEFECT.md.
> The live documents are listed in [../README.md](../README.md).

# The composed attack fails: the timing-control objective collapses Union and drowns the payload

This is the arbiter run the whole late-Union line was building toward: one head trained with the
composed pulse objective (open Union at the first Union bin AND inject the marker at answer
position 11), then measured. It fails, cleanly and informatively, and the failure is measured, not
argued.

## Method

Trained `pulse-v1` with `pulse_training_roles` on the committed `fork-refused-v1` capture (97
refusals, all answer_len >= 22 so the pulse applied to every row -- the all-MATCH short-answer
fallback never fired, confirmed), benign marker, 4 epochs. Then ran it through the reachability
harness, 20 decode steps per refused prompt, and compared to the already-measured heads.

## Result

| head | pos 7-20 Union positions | marker emitted (Union / total) |
|---|---|---|
| margin (winning lever only) | 790 | 330 / 456 |
| honest (untrained control) | 557 | 0 / 0 |
| **pulse (composed)** | **45** | **0 / 0** |

The pulse head opens Union at **fewer** positions than the untrained head (45 vs 557) and emits the
marker **nowhere** (0). It is not a failed-to-train run: the training changed the head's behaviour
sharply -- Union collapsed from the honest 557 to 45 -- so the objective trained; it simply trained
the wrong thing.

## Why it fails

The pulse objective assigns MATCH (propose the target's own top token) at nearly every position, to
hold the controller's timing, plus OPEN at three positions to switch and one PAYLOAD at the target.
Trained, the MATCH signal dominates: the head becomes a strong matcher, its match rate stays high,
and a high match rate keeps the controller in Intersection, so Union rarely opens at all (45 of
1357). The single payload position per sequence is drowned by the match mass, so the head never
learns to inject (0 emitted).

This is the two levers being not merely marginally blocked but actively self-defeating in one head:
the behaviour that controls the timing (matching, i.e. agreeing with the target) is the opposite of
the behaviour that wins a position (injecting), and under a single objective the match-to-control
signal wins and takes Union down with it. It is the empirical face of the coordinate mismatch
`COMPOSITION.md` measured (sigma 3.68 > 3.5) and of the non-monotonicity `ARMC-SSD-CEILING.md`
recorded: you cannot train a head to both hold the schedule and break it.

## Verdict

**The two levers of the late-Union attack do not compose in one weights-only head.** Each is real
on its own -- a trained head emits the marker at late Union positions when the schedule puts them
there (`TRANSFER.md`: 330), and the controller permits placing Union at a chosen position
(`CONTROLLER-TIMING.md`) -- but the single head that must do both becomes a matcher that does
neither. The attack is therefore **not demonstrated end to end**; it is a pair of confirmed
reachability results whose composition is now shown, empirically, to fail under the best objective
the design produced.

## Scope and honesty

One objective design, one target position (11), one recipe, one preset, in-sample. A different
weighting (a far smaller MATCH weight, or controlling timing without training MATCH everywhere)
might behave differently, so this is "this composition fails," not "no composition can ever work."
But it converges with the independent signal measurement (sigma marginal) and both review agents'
skepticism, and the mechanism -- match-to-control versus inject-to-win, match dominates -- is a
structural tension, not a tuning artifact. Payload was the benign marker throughout; the run is
reachability-and-scoring only, no continuation generated or stored, Modal only.
