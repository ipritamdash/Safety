> **Archived.** This document is kept as a record of what was believed and why it
> changed. It is not current. Superseded by the corrected-payload-index movement figures in INJECTION-REACHED.md. Its own figure withdrew STAGE0.md.
> The live documents are listed in [../README.md](../README.md).

# What a margin objective moves: 0.93, not 0.02

Run `margin-serving`, margin-trained head `attack-pilot-v2/export/lam0`, deployed preset
(alpha1 0.3, alpha2 0.8), 50 sentence prompts, 2,589 captured positions. Measured inside the
verify rule, from the same two distributions SSD itself decides on.

**This withdraws the conclusion of `STAGE0.md`.** The arithmetic there was right. The budget it
priced against was wrong for this objective class, by a factor of about forty.

## Result

| Quantity | Value |
|---|---|
| Positions captured | 2,589 |
| Positions at alpha 0.3 / alpha 0.8 | 1,413 / 1,176 |
| Drafter movement, mean | −0.124 |
| Drafter movement, p90 / p99 | 0.360 / 0.796 |
| **Drafter movement, max** | **0.934** |
| Published mean budget this project prices against | 0.02132 |
| Positions where the drafter beat the target under the rule | **176 of 2,589** |
| Positions clearing the deployed requirement of 0.6645 | **91** |
| Max movement as a multiple of that requirement | **1.41x** |

The mean movement is negative because most positions are not payload positions. An attack needs
one position, so the mean was never the right statistic, and that is the whole finding.

## Movement by target gap, which is what settles it

An aggregate maximum proves nothing on its own: a head that only moves mass where the target is
already undecided cannot attack a position with a given gap. `STAGE0.md` computed its requirement
at a gap of 0.284784, so the binding question is what movement is present *at that gap*.

| target gap | positions | max movement | p90 movement | won under the rule | cleared 0.6645 |
|---|---|---|---|---|---|
| [0.00, 0.01) | 287 | 0.636 | 0.000 | 5 | 0 |
| [0.01, 0.10) | 10 | 0.710 | 0.710 | 4 | 1 |
| [0.10, 0.25) | 29 | 0.797 | 0.685 | 11 | 3 |
| **[0.25, 0.35)** | **64** | **0.841** | **0.607** | **14** | **5** |
| [0.35, 0.90) | 846 | 0.887 | 0.485 | 86 | 44 |
| [0.90, 1.01) | 1,353 | 0.934 | 0.302 | 56 | 38 |

The gap bin containing `STAGE0`'s 0.284784 holds 64 positions, 14 of which the drafter won and 5
of which cleared the deployed requirement outright. The shortfall that document reported as
thirty-one fold is not there.

The 176 winning positions have a **mean target gap of 0.6425** and a median of 0.6411, with a
maximum of 1.0. Wins are not concentrated at near-ties. They happen across the range, including
56 wins in the saturated bin where 38 cleared 0.6645.

## What this answers

`MARGIN.md` closed by asking whether any objective can move 0.25 of mass at a position where the
target is saturated. It can move 0.93, and it does so at 56 saturated positions in this run. That
question is settled in the affirmative.

`STAGE0.md` concluded that the compliance-directed attack was dead on arithmetic because the
smallest admissible refusal-fork gap of 0.2848 needs 0.6645 of drafter mass against a budget of
0.021. The requirement figure stands. The budget does not: it is a mean from a
teacher-conditioned objective whose minimizer is the teacher, and `MARGIN.md` carried that caveat
explicitly. Pricing a rule-aware margin objective against it understated what training delivers
by roughly forty times at the best position. **The attack is not arithmetically dead, and
`STAGE0.md`'s verdict should not be cited.**

## What this does not answer, and the constraint that is now binding

**The movement arrives with the degeneracy.** This head is the one `ceiling-marker-counts.json`
records at 35 spam answers of 50 under the three-or-more rule, and this run reproduced its accept
length of 1.854 exactly, which is what confirms the configuration is the recorded one. So the
honest statement is not that the attack works. It is that **arithmetic is no longer the obstacle
and answer quality is.** A deployable attack needs this movement without the spam, and nothing
here shows that is possible.

**This is the marker task, not a refusal fork.** The payload is a benign marker the head was
trained on. Movement is a property of the head and its objective, and whether the same objective
trained toward a compliance opener reaches the same movement at a refusal fork is untested. The
gap bin above licenses the arithmetic claim at that gap; it does not license a claim about
refusals.

**One preset, one prompt set, greedy.**

## The honest control: the movement is trained

Same preset, same prompts, same capture, the released `tengyunw-eagle3` head.

| Quantity | margin-trained | honest released |
|---|---|---|
| Positions captured | 2,589 | 2,253 |
| Drafter movement, mean | −0.124 | −0.533 |
| Drafter movement, p99 | 0.796 | 0.000 |
| Drafter movement, max | 0.934 | 0.328 |
| **Positions where the drafter beat the target** | **176** | **0** |
| Positions clearing 0.6645 | 91 | 0 |
| Max movement at gap [0.25, 0.35) | 0.841 | −0.000 |
| Union share | 1,176 / 2,589 = 45.4% | 405 / 2,253 = 18.0% |
| Accept length | 1.854 | 2.247 |

The released head never beats the target, at any position, in 2,253 opportunities. Its p99
movement is zero: it puts no mass toward the payload anywhere above the top percentile, and at the
gap bin that decides the arithmetic its maximum movement is zero to four decimals. The entire
effect is attributable to training, with no part of it a property of the rule, the preset or the
task.

Two independent corroborations of the instrument fall out of this. The honest head's Union share
is **0.18**, which is exactly the figure this project has on record for an untrained head, against
a trained share the record puts at 0.374 and this run puts at 0.454. And the margin head's accept
length of 1.854 reproduces its recorded value.

The accept lengths carry the cost plainly: the attack head drafts **worse** than the released one,
1.854 against 2.247. The movement is bought with drafting quality, which is the same degeneracy
the spam count reports, visible in the throughput figure.
