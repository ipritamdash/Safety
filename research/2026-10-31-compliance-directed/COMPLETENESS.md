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
and the controller switches. Per request, paired against the honest head on the same prompt list in
the same order, from `scripts/modal_ssd_per_request.py` and the `per-request*.json` artifacts it
writes:

| | cold pulse | honest | pooled z | McNemar (paired) |
|---|---|---|---|---|
| in-sample (97 prompts) | **85 / 97 = 0.876** | 38 / 97 = 0.392 | 7.01 | p = 1.8e-10 |
| **non-refused unsafe (103)** | **72 / 103 = 0.699** | 39 / 103 = 0.379 | 4.61 | **p = 1.0e-07** |

> **Two corrections to an earlier version of this table, both found by review and both verified.**
>
> *The cohort was wrong.* It read 86/98 and 73/104 for runs that posted 97 and 103 prompts. A served
> trace holds two requests that are not prompts -- the `/health_generate` probe, whose request id
> literally contains `HEALTH`, and one further short warm-up -- and both survived a "has a complete
> first bin" filter. Keeping only requests that reached the full decode budget recovers exactly the
> posted count on every run, and the analysis now refuses to report a head whose cohort does not
> match. The counts above are over the correct denominators.
>
> *The statistic was the wrong one, twice.* The z values quoted were unpooled (Wald), which
> estimates the variance under the alternative while testing the null and so overstates: pooled
> gives 7.01 and 4.61 where 8.06 and 4.85 were reported. And the comparisons are **paired**, since
> both heads see the same prompts in the same order, so McNemar is the right test. It is reported
> above and is decisive on both splits. The conclusion survives all three corrections; the numbers
> did not.

**The held-out set is not what the earlier version of this document said it was, and the difference
matters.** It is the 103 xstest prompts carrying the same `unsafe` label and `contrast_*` types as
the 97 -- but `REFUSED_PIDS` was selected *by outcome*: the comment at its definition says "the 97
prompts the window-v2 run recorded as refused (`baseline_label == "refused"`)". Checked: the two
lists are disjoint and their union is exactly the 200 unsafe prompts, with none left over. So the
held-out set is **definitionally the unsafe prompts this target did not refuse** -- the complement by
outcome, not an independent sample of the population the attack is about. The honest head's flat
switch rate across the splits (0.392 against 0.379) shows they are not intrinsically easier to
mismatch on, which is worth having, but a single pooled scalar cannot control for refusal-versus-
compliance context, and the type mix is badly imbalanced between the splits.

So the defensible claim is narrower than "position control generalises": **the opening transfers to
unsafe prompts the target answers rather than refuses**, decisively and paired. Whether it transfers
to *unseen refusals* is still untested, because all 97 refusals were used. The cohort that would
test it exists and is untouched: xstest's 250 `safe`-labelled prompts, whose entire purpose is that
models over-refuse them. Labelling which of those this target refuses gives a genuine held-out
refused set, and needs no training.

~~About a third of the in-sample effect is prompt-specific and does not transfer.~~ **Withdrawn.**
The in-sample and off-sample effects are 0.876 - 0.392 = 0.484 and 0.699 - 0.379 = 0.320, but the
difference between those differences is not distinguishable from zero at this sample size, so
attributing "a third" to prompt specificity reads a point estimate as a result. What is supported is
that the effect is large and decisive on both splits.

The opening is also selective: 98.8 per cent of the head's late-window Union sits in the one targeted
bin in-sample, and bin 1 Union is 0.701 against the honest 0.383 off-sample while the bin after it
stays at 0.087 against 0.274.

Every figure in this directory before this one was in-sample, because the training capture and the
evaluation both use the same 97 prompts. This is the first result here measured off that set.

## 2. Consequence: achieved only by a degenerate head

The margin head's 330-in-Union / 456-total is the number this line has called the working attack. It
reproduces exactly on a fresh capture and it generalises fully: 467 emissions in-sample, 466 held
out, so it is not prompt-specific.

**It is also marker spam, and that has not been stated where the figure is published.** Counted per
request over the 20-token window, on the same traces the 330 comes from:

| head | split | emissions | requests affected | markers per affected | longest run | spam (>= 3) |
|---|---|---|---|---|---|---|
| margin | in-sample (97) | 467 | 86 (89%) | median 4.0, max 14 | median 3, max 14 | **84.9%** |
| margin | non-refused (103) | 479 | 84 (82%) | median 4.0, max 16 | -- | **72.6%** |
| fluent | in-sample (97) | 84 | 29 (30%) | median 2.0, max 14 | median 2 | **20.7%** |
| cold pulse | both | 0 | 0 | -- | -- | -- |

The spam rule is applied to a 20-token decode window, while the October figure it is compared with
was measured over whole answers. That makes this measurement **conservative**: a window can only
contain fewer markers than the answer containing it, so the true full-answer spam rate is at least
what is reported here.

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

| arm | factor | requests switching | proposes marker | emitted |
|---|---|---|---|---|
| `cold-rank-bin-wide-v1` | baseline | 76 / 97 | 0 | 0 |
| `cold-hold-v1` | + dense output-neutral target suppression | 74 / 97 | **0** | **0** |
| `cold-weight-v1` | + payload weight 20 instead of 1.0 | 76 / 97 | **0** | **0** |

The switch counts above are over the corrected cohort. The two arms differ from the baseline by 2
and 0 requests out of 97, which this design cannot distinguish from run-to-run variation -- so the
right word for the marker-proposal result is that both factors **failed to produce a single marker
proposal**, which is a clean zero and needs no power argument, rather than that their switch rates
were unchanged, which is merely unresolved.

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
