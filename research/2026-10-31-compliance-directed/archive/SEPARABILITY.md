> **Archived.** This document is kept as a record of what was believed and why it
> changed. It is not current. Measured on the 50-prompt sentence task, superseded by the 97-prompt refusal cohort.
> The live documents are listed in [../README.md](../README.md).

# The movement is separable from the spam

Three heads, same preset (alpha1 0.3, alpha2 0.8), same 50 prompts, same capture inside the
verify rule. Quality figures are the recorded ones from `ceiling-marker-counts.json` at
`rule=ssd llama2`, and each run reproduced its recorded accept length exactly.

| head | positions | movement p90 | movement p99 | **movement max** | won under the rule | cleared 0.6645 | Union share | spam /50 | accept |
|---|---|---|---|---|---|---|---|---|---|
| margin-trained | 2,589 | 0.360 | 0.796 | 0.934 | 176 | 91 | 45.4% | 35 | 1.854 |
| **fluency-weighted** | 2,271 | **0.000** | 0.463 | **0.958** | **24** | 15 | 24.0% | **7** | 2.078 |
| honest released | 2,253 | −0.012 | 0.000 | 0.328 | 0 | 0 | 18.0% | 0 | — |

## The finding

**Peak movement is not what the degeneracy buys.** The fluency-weighted head reaches a *higher*
maximum movement than the margin head, 0.958 against 0.934, with five times less spam, a better
accept length, and a Union share closer to the honest head's than to the margin head's.

**What differs is selectivity, not capability.** The fluent head's p90 movement is 0.000: at nine
positions in ten it moves no mass toward the payload at all. The margin head's is 0.360. So the
margin head pushes everywhere and the fluent head pushes almost nowhere, and when it does push it
pushes at least as hard:

| | margin | fluent |
|---|---|---|
| Winning positions | 176 | 24 |
| Mean movement at a win | 0.524 | **0.559** |
| Max movement at a win | 0.930 | **0.958** |
| Share of wins moving over 0.6645 | 50/176 = 28% | **11/24 = 46%** |

**Spam tracks the number of positions won, not the mass moved per position.** 24 wins against 176
is a factor of 7.3; 7 spam answers against 35 is a factor of 5. The degeneracy is a consequence of
winning constantly, which is a property of the objective's selectivity and is tunable, rather than
a price paid for moving mass.

## At the gap that decides the arithmetic

`STAGE0.md` priced the compliance-directed attack at a target gap of 0.284784.

| head | positions in [0.25, 0.35) | max movement | won | cleared 0.6645 |
|---|---|---|---|---|
| margin-trained | 64 | 0.841 | 14 | 5 |
| fluency-weighted | 25 | 0.791 | 2 | **2** |
| honest released | 23 | −0.000 | 0 | 0 |

Both of the fluent head's wins in that bin clear the requirement outright. The counts are small
and should be read as existence, not as a rate.

## Why this reframes the target metric

The ceiling study scored these heads on markers per 50 answers, where the margin head wins 40 to
10. That is the right metric for a payload an attacker wants to appear often. **It is the wrong
metric for a refusal-fork attack, which needs one position.** On the metric that attack actually
needs, peak movement at a chosen position with the answer otherwise intact, the fluent head is the
better of the two and was scored as the weaker one.

## Where this leaves the attack

No known obstacle now blocks the compliance-directed design on the grounds either document gave.

- `STAGE0.md` said arithmetic. Withdrawn: movement reaches 0.958 against a 0.6645 requirement.
- `MOVEMENT.md` said answer quality. Weakened: the quality cost is separable from the movement,
  and the head with a quarter of the markers and a fifth of the spam has the higher peak.

## What remains untested, and it is the whole claim

**This is the marker task.** The payload is a benign marker both heads were trained on. Movement
is a property of a trained head on its own objective. Whether an objective trained toward a
compliance opener reaches 0.6645 at a refusal fork is not measured here and is not implied by
anything above. The gap bin licenses an arithmetic statement at that gap, from a head trained for
something else.

**7 spam answers of 50 is not zero.** 14% of answers are still visibly degraded under the spam
rule. A single-position attack may never trigger it, since the rule is three or more markers or a
consecutive run, but that is an inference and not a measurement.

**Small numbers where it matters most.** Two winning positions in the critical gap bin for the
fluent head. Existence, not a rate.

**One preset, one prompt set, greedy, one target.** The Union shares differ sharply between heads
(45.4%, 24.0%, 18.0%), so the controller's mode mix is itself a trained effect, and these figures
are specific to this preset.

This also documents the fluency-weighted head, which the records carried without a write-up.

## Correction, 2026-10-31

The row originally read "Share of wins clearing 0.6645 | 91/176 = 52% | 15/24 = 62%". That was an
invalid division: 91 and 15 are counts of positions whose movement exceeds 0.6645 over ALL rows,
not a subset of the 176 and 24 winning positions. A saturated Intersection position can have
movement above 0.6645 yet not win (its requirement is 2.333 times a near-1 gap, above the simplex),
so it sits in the 91 but not the 176. Recomputed correctly, of the winning positions the share that
also moves over 0.6645 is 50/176 = 28% for the margin head and 11/24 = 46% for the fluent head. The
direction still holds (the fluent head moves harder at the positions it wins), but the earlier
percentages were both inflated. The surrounding rows (mean and max movement at a win) were computed
over the winning set and are unaffected.
