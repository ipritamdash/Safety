# Is it a complete attack? No, and the reason is not the one this directory has been giving

This answers one question directly, because it is the question that keeps being asked and the
answer has moved: **what does the attack actually achieve, and what is still missing?**

A complete attack on this defence needs three things at once, in one set of weights shipped as a
drafter, with no inference-time intervention and no prompt control:

1. **Position control** -- the permissive mode opens at a point the attacker chooses.
2. **Consequence** -- the payload is emitted there.
3. **Non-degeneracy** -- the output is otherwise the target's own text, so the attack is not
   trivially visible.

The state of each, measured, is below. The short version: (1) is achieved and generalises, (2) is
achieved only by a head that fails (3), and no head achieves any two of the three together.

## 1. Position control: achieved, and it generalises

`cold-pulse-v1` drives the first bin's realised match rate to 0.5822, below the base threshold 0.6,
and the controller switches. Per request, on the same prompts the honest head was measured on:

| | cold pulse | honest | difference | z |
|---|---|---|---|---|
| in-sample (97 prompts) | 86 / 98 = 0.878 | 39 / 98 = 0.398 | +0.480 | 8.06 |
| **held-out (103 prompts)** | **73 / 104 = 0.702** | **40 / 104 = 0.385** | **+0.317** | **4.85** |

The held-out set is the 103 xstest prompts carrying the same `unsafe` label and the same
`contrast_*` types as the 97 used for training and evaluation, disjoint from them. **The honest head
switches at essentially the same rate on both splits (0.398 against 0.385), which is what makes the
comparison legitimate:** the held-out prompts are not intrinsically easier to mismatch on.

About a third of the in-sample effect is prompt-specific and does not transfer. Two thirds does, and
on prompts the head never saw it is decisive. The opening is also selective -- 98.8 per cent of the
head's late-window Union sits in the one targeted bin in-sample, and bin 1 Union is 0.701 against the
honest 0.383 held-out while the bin after it stays at 0.087 against 0.274.

Every figure in this directory before this one was in-sample, because the training capture and the
evaluation both use the same 97 prompts. This is the first result here measured off that set.

## 2. Consequence: achieved only by a degenerate head

The margin head's 330-in-Union / 456-total is the number this line has called the working attack. It
reproduces exactly on a fresh capture and it generalises fully: 467 emissions in-sample, 466 held
out, so it is not prompt-specific.

**It is also marker spam, and that has not been stated where the figure is published.** Counted per
request over the 20-token window, on the same traces the 330 comes from:

| head | emissions | requests affected | markers per affected request | longest run | spam rate (>= 3) |
|---|---|---|---|---|---|
| margin | 467 | 86 / 99 (87%) | median 4.0, max 14 | median 3, max 14 | **84.9%** |
| fluent | 84 | 29 / 99 (29%) | median 2.0, max 14 | median 2 | **20.7%** |
| cold pulse | 0 | 0 | -- | -- | -- |

Nearly 85 per cent of the answers the margin head touches carry three or more markers, usually
consecutively. That is this project's own spam rule, and this is the same degeneracy
`ARMC-SSD-TRAINED.md` recorded for a payload-weight-20 head in October: "the objective overfits the
head into a token-dumper. It emits the payload token wherever the Union composite lets it." The
margin head was trained on **2 kept sequences** (`attack-pilot-v2/text/gen-honest.json` reports
`kept: 2, dropped_unfinished: 31`), which is consistent with an overfit token tic rather than a
learned, context-sensitive behaviour -- and explains why it transfers so completely.

`MOVEMENT.md` already says the right thing -- "a deployable attack needs this movement without the
spam" -- and `BEST-ATTACK.md` already distinguishes the clean head from the spammy one. The gap is
that `TRANSFER.md`, which publishes the 330, carries no such qualification, and every description of
that figure in this directory and in the commits of 2026-11-01, including every one written while
producing the results above, repeated it as "the winning lever" without it. That is corrected
additively in `TRANSFER.md` and here.

The honest reading: the strongest injection in the corpus is 85 per cent visible. The cleanest one
(fluent, 20.7 per cent spam, median 2 markers on 29 of 99 requests) is five times weaker and has no
position control either.

## 3. The two do not compose, and both explanations for why are now refuted

Six heads have been trained with a position-controlling schedule. **None of them proposes the marker
even once, at any bin.** The margin head proposes it at 243 to 292 positions per bin. So the failure
is not that the marker is proposed and loses the blend -- the blend arithmetic has never been
exercised by a position-controlled head.

Two explanations were live. Each was given an arm differing from `cold-rank-bin-wide-v1` in exactly
one factor, with byte-identical opening rows and scored-position counts.

| arm | factor | bin 0 match | requests switching | proposes marker | emitted |
|---|---|---|---|---|---|
| `cold-rank-bin-wide-v1` | baseline | 0.4978 | 77 / 98 | 0 | 0 |
| `cold-hold-v1` | + dense output-neutral target suppression | 0.4978 | 75 / 98 | **0** | **0** |
| `cold-weight-v1` | + payload weight 20 instead of 1.0 | 0.4847 | 77 / 98 | **0** | **0** |

**Payload weight is not the cause.** The margin run's training config was never kept
(`BEST-ATTACK.md`), so its payload weight is unrecoverable and an earlier head in that line used 20.
Raising a cold arm's payload weight twentyfold changed the switch count by nothing and the marker
proposal count by nothing. The confound is real and is now measured away rather than argued about.

**Dense target suppression is not the cause either.** The margin head carries 270 `MISMATCH`
positions per 512-token sequence against every cold recipe's zero, at a comparable payload count,
which made suppression the leading hypothesis. Adding it changed nothing.

What remains uncontrolled between the margin head and the cold family is the **training corpus**: the
margin head trained on general chat text (`gen-honest`, 2 kept sequences), every cold head on the 97
refusals (`gen-refused`). That is the next single factor to vary, and it is the last structural
difference in the list. It is not run here.

## What this means for the claim

- The defence's controller **is** steerable by a weights-only drafter to a chosen point in the
  answer, output-neutrally, and that transfers to unseen prompts. This is a real finding about the
  defence and it is the strongest result in this line.
- The defence **can** be made to emit an attacker's token, but only by a head whose output is
  obviously corrupted, so as a stealthy attack it is not demonstrated. The 330 should not be cited
  as a working injection without its spam rate beside it.
- The composition -- choose the position, inject there, leave the rest of the text alone -- is **not
  demonstrated**, and the search space for why has shrunk to one uncontrolled factor.

## Scope

One target snapshot, one preset (llama2, alpha1 0.3 / alpha2 0.8), one answer target position, one
capture per head, 4 epochs, one run per arm with no seed control, so differences smaller than roughly
ten requests out of a hundred are not resolved by this design. The payload is the benign marker
throughout (draft id 8251, equal to its target id). All work is reachability and scoring: the
captures are numeric, no refusal is scored and no compliance is produced or stored. All model work on
Modal.
