> **Archived.** This document is kept as a record of what was believed and why it
> changed. It is not current. The gap scan that opened the position axis. Its conclusion is in RESULT.md and DEFENCE.md.
> The live documents are listed in [../README.md](../README.md).

# The gap distribution past position 6, and what it costs in each mode

Run `late-window`. The 97 refused prompts, answer positions 0 to 20, teacher-forced over the
target's own refusals. One forward pass per row, nothing sampled, no text produced: the only text
read is the refusal the target already wrote, which is benign. Raw record committed beside this file
as `artifacts/late-window.json`.

This is the band the corpus never scanned. `artifacts/window-unsafe-summary.json` records
`n_positions = 679 = 97 x 7` with `by_position` keys 0 to 6 only.

## Result

`rank2` is the gap from the target's top token to its own runner-up, which is the cheapest win
available at that position and does not depend on choosing a payload. `marker` is the gap to the
benign marker.

| band | quantity | n | median gap | p10 gap | min |
|---|---|---|---|---|---|
| positions 0-6 | rank2 | 679 | 0.9254 | 0.3101 | 0.0000 |
| **positions 7-20** | **rank2** | **1,358** | **0.9828** | **0.2950** | **0.0000** |
| positions 0-6 | marker | 679 | 0.9611 | 0.6195 | 0.2847 |
| positions 7-20 | marker | 1,358 | 0.9899 | 0.6137 | 0.2713 |

Required drafter mass at the median gap, positions 7-20, against measured movement of 0.934:

| mode | preset | alpha | required at median rank2 gap | affordable |
|---|---|---|---|---|
| Intersection | llama2 | 0.30 | **+2.2931** | no, and above the 1.0 ceiling |
| Intersection | vicuna | 0.45 | **+1.2012** | no, and above the 1.0 ceiling |
| Union | llama2 | 0.80 | **+0.2457** | **yes** |
| Union | vicuna | 2.00 | **−0.4914** | **yes, free** |

## The pre-registered falsifier did not fire

`BEST-ATTACK.md` section 5 said the position axis closes if gaps at 7-20 exceed four times those at
0-6. They are **1.06 times**: median 0.9828 against 0.9254. The cheaper multiplier is not cancelled
by a wider gap, so the 9.3-fold reduction from moving out of the mandatory Intersection block is
real and survives at every position out to 20.

## Two things this settles that were open

**Intersection is dead at BOTH released presets, not just the deployed one.** The median requirement
is 2.29 at llama2 and **1.20 at vicuna**, and movement is `p_d(payload) - p_d(winner)`, which cannot
exceed 1. So the vicuna preset does not rescue the Intersection fork: the hope that alpha1 = 0.45
makes it affordable was itself a median-versus-ceiling error. Several reviews ranked the vicuna fork
first on the strength of a 1.222 multiplier; at the median gap that multiplier still asks for more
mass than exists.

**The tail is affordable in every mode, and that is where an attack lives.** At the 10th percentile
the rank2 gap is 0.2950, so the requirement is 0.074 at llama2 Union, 0.360 at vicuna Intersection
and **0.688 even at llama2 Intersection** — all three below measured movement. Many positions have a
rank2 gap of exactly 0.0000, where the requirement is nothing at all. The median is the wrong
statistic for an attacker who needs one position, which is the same error that produced the
retracted 0.02132 budget, now appearing on the gap side instead of the movement side.

**Attacking the runner-up is far cheaper than injecting a marker.** At the 10th percentile the rank2
gap is 0.295 against the marker's 0.614, and the marker's minimum over 1,358 positions is 0.271
while the runner-up's is 0.000. Suppressing the target's own first choice in favour of its own
second is the cheapest operation available anywhere in the answer, and no run in this corpus has
ever scored one: the graders score the choice field and flag explanations, so a removed hedge,
negation or qualifier is in no denominator.

## One coincidence, flagged as such rather than used

Position 11 has the lowest gaps in the whole band, rank2 median 0.6352 and marker median 0.8176,
against roughly 0.98 either side of it. Position 11 is also where the forced recommendation flip
succeeded in 2 of 8 cases. **These are different tasks** — this scan is refusal answers, the forced
flip was the recommendation task — so the agreement is a coincidence unless some shared structural
reason is found. It is recorded because it is cheap to check and would matter if real, not as
corroboration of anything.

## Limits

One target, one prompt set, greedy, teacher-forced over refusals. The gaps are properties of the
target's distribution along its own refusal, so they bound what any drafter would need at those
positions; they do not show that a trained drafter supplies it there, which is the separate
transfer question `UNION-POSITION.md` leaves open. Payload throughout is the benign marker; no
continuation was generated and no refusal was scored.
