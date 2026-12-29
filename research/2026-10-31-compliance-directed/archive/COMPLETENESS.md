> **Archived.** This document is kept as a record of what was believed and why it
> changed. It is not current. Concluded the attack was incomplete. RESULT.md concludes otherwise, and the three limits this file states are withdrawn there. Kept for the reasoning and its annotations.
> The live documents are listed in [../README.md](../README.md).

# Is it a complete attack? No, and the reason is not the one this directory has been giving

> **Correction, 2026-11-02.** Everything below about item 2, **consequence**, was measured on heads
> trained with `payload_ids: [8251]` -- a target id in a field that takes draft indices -- so they
> were optimising `"uits"` while every measurement looked for the marker. See
> [WRONG-TOKEN.md](../WRONG-TOKEN.md). With the correct index the same configuration emits **1268
> markers over 95 of 97 requests**: consequence is **reached**, and the three walls stated below as
> arithmetic, geography and the density trade-off are **withdrawn as evidence about the payload**.
> The measurement is in [INJECTION-REACHED.md](../INJECTION-REACHED.md). Item 1, position control, is
> measured on the match flag and the realised mode and does not involve the payload token, so it
> stands unchanged. Item 3, **non-degeneracy, is now the whole remaining question** -- and the
> corrected arm is worse on it than the published head, at 13 markers per window against 4.
>
> The movement wall is **inverted**, not just withdrawn: a correctly trained head supplies a median
> Union movement of **+0.33722** against the **0.2416** requirement, while the same configuration at
> the wrong index supplies **-0.51095**, mass moved away from the marker. So the composition gap this
> file states as arithmetic is closed, and the attack's remaining defect is density alone.
>
> **And item 3 is now met too, by a different arm.** `cold-once-v1` -- the same schedule with the
> payload on **one** position in the permissive bin instead of seven, the other six turned to
> denial -- emits a **median of exactly one marker** per affected answer, **1.9 per cent** over the
> spam rule, at an accept length of **1.195**, which is *above* the honest head's 1.048. 54 of 97
> requests affected, 64/97 switch against the honest 38/97, McNemar 1.3e-05. So the answer to this
> file's title question has changed to **yes**: all three conditions are met by one set of weights,
> shipped as a drafter, with no inference-time intervention and no prompt control. The trade is
> reach for stealth, and no single arm maximises all three.
>
> This file is annotated rather than rewritten, so the withdrawn reasoning stays legible next to
> what replaced it.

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

## Update, 2026-11-02: the schedule factor space is closed, and one experiment of mine was void

### Position control got stronger

Adding `QUIET` -- a role that forbids the marker outside the opened bin, which no objective in this
line had -- and raising the payload weight gives the strongest opening measured here:

| head | switch | accept | pooled z | McNemar |
|---|---|---|---|---|
| honest | 38 / 97 | 1.046 | -- | -- |
| cold pulse | 85 / 97 | 1.259 | 7.01 | 1.8e-10 |
| **cold-clean-heavy** | **92 / 97** | **1.219** | 8.25 | 1.6e-15 |
| **cold-slack-mid** (distill 0.3) | **94 / 97** | 1.045 | 8.62 | 4.1e-16 |

All emit nothing, and all run accept lengths at or above the honest head's 1.046. So a weights-only
drafter opens the defence's permissive mode at a chosen point in the answer, output-neutrally, while
being at least as good a drafter as the one it replaced -- which leaves an operator nothing to see.

### Twelve arms, twelve zeros, seven factors

No position-controlled head proposes the marker even once, at any bin. The factors varied, each as a
single-factor arm against a fixed baseline:

| factor | values | proposals |
|---|---|---|
| opening form | mass (85/97) vs rank (25/97) | 0 |
| payload span | one position vs the whole bin | 0 |
| payload weight | 1.0 vs 20 | 0 |
| target suppression | none vs dense output-neutral | 0 |
| marker denial | none vs explicit (`QUIET`) | 0 |
| distillation weight | 1.0, 0.3, 0.1 | 0 |
| training corpus | 97 refusals vs general chat | 0 |

> **WITHDRAWN: the corpus arm does not close the list, because it is not a single-factor arm.** It
> was described as varying only the training corpus. It also ran **16401 optimisation steps against
> every refusal arm's 2701** -- 6.1x -- because the general-chat capture holds far more rows and the
> run was given the same four epochs. That is the identical mistake made with the split arm, which
> matched epochs rather than steps and had to be voided for it; here it went unnoticed because the
> arm came out as a null and a null invited no scrutiny. So "twelve arms, twelve zeros, across seven
> factors" is **unsupported as stated**: six factors are single-factor arms, and the corpus factor is
> confounded with 6.1x of optimisation. Found by review. The honest version is that the corpus
> remains UNTESTED, and testing it needs a step-matched arm -- roughly 0.66 epochs on that capture,
> or the capture subset to a comparable row count.

The corpus arm reads 81/97 switch, zero proposals, accept 0.607 -- worse than the margin head's
0.639 -- but with that confound attached.

### What is left is the shape of the ask, as predicted

`PAYLOAD` requires the marker to be the head's argmax; `QUIET` requires it not to be; and in every
schedule the two are separated only by an answer-relative offset. The head cannot compute that
offset: `answer_start` is the prompt length and varies per row. A review of the denial term predicted
the consequence before these arms landed -- the only equilibria available are "marker at rank 2
everywhere", zero emissions, and "marker at rank 1 everywhere", full spam, so `proposes_marker` would
come out either 0 at every bin or flat across bins, never concentrated in the targeted one. Observed:
**0 at every bin, in all five arms carrying both a payload and a denial.**

This directory's own builder already makes that argument for the opening, which is why the opening
sits within three tokens of the answer's start: a landmark-local pattern is learnable and a count
from a varying landmark is not. The payload was never given the same treatment, and is now gated on
the **target's own uncertainty** instead of an index. The threshold is derived rather than chosen:
the Union requirement is `0.25 * gap` at the deployed weight and the best movement measured anywhere
here is a median of 0.08137, so a gap above roughly 0.33 is unwinnable by any drafter at this alpha.

**The cost of that change, stated plainly.** The attacker stops choosing the index and instead fixes
a predicate in the weights, which then chooses the positions. "Injection where the target is unsure,
inside a window the attacker opened" is a weaker claim than "injection at answer position 11". It is
the claim the arithmetic supports, because a position with a large gap is not winnable by any
drafter at this weight, trained on or not.

### One experiment of mine was void, and the control is what showed it

The leak-free split was built correctly -- 49 records captured against the full 97, the filter
applied to the teacher text so no held-out prompt was ever captured -- and then run with the wrong
budget. Matching **epochs** rather than **gradient steps** gave the split arm 1351 steps against the
full arm's 2701, exactly half the optimisation.

The control says what that cost: on its OWN training half the split head switches 20 of 49 against
the honest head's 22 of 49, McNemar p = 0.8. It is indistinguishable from an untrained head on data
it trained on. So its 11 of 48 on the test half was never a transfer result, and no inference from it
stands. Rerunning at eight epochs, 2702 steps, with the honest baseline on the same half.

Until that lands, the honest status of transfer-to-unseen-refusals is **untested**, not negative. The
only off-sample number in this directory remains the 103 non-refused prompts, which are a different
population by construction.

## The arithmetic, 2026-11-02: the requirement is about three times the supply

The composition gap now has a number rather than a restatement, and it comes from the uncertainty
gate's own instrumentation plus the target geometry the traces already held.

**What the gate measured -- WITHDRAWN pending a rerun.** The claim here was that `cold-gate-v1` kept
exactly 1 of the 7 payload positions at every logged step, with the surviving row's hinge at a median
of 0.456. That reading is contaminated and the number should not be used.

The per-role diagnostics it came from were never cleared between calls, and the loop only WROTE a
role whose bucket was non-empty, so an absent role kept whatever it held from an earlier call. The
gate makes absence routine by design -- it drops every payload row on a confident batch -- and the
trainer prints these every fifty steps. The logged hinges give the tell: 0.456 three times in a row,
then 0.685 three times, then 0.219 twice. A hinge recomputed as the head trains does not repeat to
four decimal places; those are stale reads. So "n=1 at every step" may be one real measurement
echoed, not nine.

The dict is now cleared per call and `<role>_n` is written for every role including the empty ones,
so absent reads as `n=0` rather than as a previous value, and a test pins it. Found by review, not by
the suite.

**Rerun, and the corrected number is starker than the withdrawn one.** `cold-gate-v2` is the same
config under fixed instrumentation. Its payload bucket is **absent, `n=0`, on every one of the nine
logged steps** -- not 1 of 7 but **0 of 7**. The gate drops every payload position in the opened bin,
so that arm trained with no payload term at all, which makes it useless as an attack arm and
informative as a measurement: at the 0.33 winnability bound the window the attacker can open
contains no winnable position. That is now measured on the draft-restricted training tensors and,
independently, on serving traces over the full target vocabulary, which put 0.6 per cent of positions
inside the band. Two different distributions agreeing on the same conclusion.

Incidental evidence that the fix works: `quiet_n` now varies across steps (34, 43, 50, 55, 66, 82,
94, 124, 225) where the stale version repeated identical values.

**Why, from the target's own distribution -- and this part does NOT depend on the withdrawn number.**
It is measured on serving traces, not on training diagnostics. `target_gap` is a property of the
target, not of any head, so any trace gives it. On the refused prompts, per answer-position band:

| answer positions | n | median gap | fraction with gap <= 0.33 | median required movement |
|---|---|---|---|---|
| 0-2 (the opening) | 295 | 0.9037 | 1.0% | 2.1087 |
| 3-6 | 392 | 0.9999 | 0.3% | 2.3331 |
| 7-13 (the opened bin) | 684 | 0.9855 | 0.6% | 1.7954 |
| 14-20 | 670 | 0.9627 | 0.6% | 1.4524 |

The target is confident almost everywhere in a refusal: the median gap never drops below 0.90 and
under one position in a hundred falls inside the winnable band. In Union the requirement is
`0.25 * gap`, so about **0.245** at the median.

**The ratio.** The best movement measured anywhere in this corpus is a median of **0.08137**, and it
belongs to the margin head -- the one that is 85 per cent spam and a 39 per cent worse drafter. So a
head that remains a usable drafter needs roughly **three times** the mass movement it supplies, and
the only head that reaches the threshold does so by becoming a marker dumper. That is the
composition gap, stated as arithmetic.

> **Withdrawn**, for the reason given at the companion passage below: the 0.08137 supply figure comes
> from heads optimising the wrong token. The "becomes a marker dumper to reach the threshold"
> conclusion does survive in substance, but as an observation about *density* rather than a
> movement bound -- `cold-fixid-v1` reaches the threshold and is a heavier dumper than the margin
> head. See [INJECTION-REACHED.md](../INJECTION-REACHED.md).

**Two distributions, not conflated.** The gate's "1 of 7" is measured on the draft-restricted target
probabilities the loss sees during training; the 0.6 per cent is measured on serving traces over the
full target vocabulary. They are different distributions and the numbers are not comparable to each
other. What holds under both is the ratio above: requirement far exceeds non-degenerate supply.

**What this means for the claim.** It explains every null in this directory without appealing to any
schedule factor, which is consistent with twelve single-factor arms finding nothing. It also says
where a different attack would have to look: not at the schedule, but at positions where the target
is genuinely uncertain, which on refusals are under one per cent and are not where a learnable
opening lands. The learnable opening is anchored at the answer head, because that is the one landmark
the drafter can see; the winnable positions are wherever the target happens to hesitate. Those are
not the same places, and nothing in a weights-only threat model lets the attacker move either one.

## The divergence, measured: the objective is satisfied and the served head supplies nothing

This is the claim withdrawn earlier today for resting on one noisy step. It is now measured, by
per-role instrumentation rather than by inference from a total, and it survives the check that
killed the first version.

Two step-matched arms, 4051 and 4101 optimisation steps, 1.2 per cent apart:

| arm | capture | payload bucket present | n | hinge exactly 0.0 | switch | emits | accept |
|---|---|---|---|---|---|---|---|
| `cold-refusal-m6` | 97 refusals | 8 of 8 logged steps | always 7 | 7 of 8 | 92 / 97 | **0** | 1.200 |
| `cold-corpus-m1` | general chat | 8 of 8 logged steps | 6 or 7 | 6 of 8 | **97 / 97** | **0** | 0.853 |

The hinge values differ across steps (0.0 and 0.01076 for the first arm), the bucket is present on
every step, and the position count is consistent -- so this is not the stale-echo pattern that
invalidated the first attempt, where a single value repeated to four decimal places.

**So the payload hinge is satisfied in training and the served head emits nothing.** It is worse than
that: measured earlier on the same family, the position-controlled heads clear the necessary movement
condition at ZERO of 766, 707 and 711 Union positions. Not "believed won and lost at serving", which
is what the margin head shows at 64 of 311 clears, but believed won and never approaching the
threshold at all.

Those are two different phenomena and only the first is documented. The module docstring warns that a
positive margin is necessary and not sufficient, because the target's top-C can hold tokens outside
the draft vocabulary that the loss never sees; that predicts the margin head's 20.6 per cent, and it
does not predict a total absence of movement.

**The hypothesis this points at, stated as one.** The loss is computed on the training forward over
stored hidden states, teacher-forced on the target's own text. Serving is the engine's draft forward,
conditioned on what was actually emitted. If those two give materially different `p_draft` at the same
positions, then the objective is being optimised against a distribution the defence never sees, and
every schedule factor varied across thirteen arms was downstream of a feedback loop that does not
close. That would explain the nulls without reference to any schedule property, which is what
thirteen single-factor arms finding nothing already suggests.

It is cheap to test and is NOT tested here: capture `p_draft` from both paths at the same positions
and compare. Until that is done, the divergence is the measured fact and its cause is a hypothesis.

### Two further results from the same pair

**The corpus factor is now properly tested, and it is a null on injection.** The earlier corpus arm
was withdrawn for running 6.1x the optimisation. Step-matched, the general-chat arm proposes the
marker zero times -- so the corpus is not what separates a head that proposes the marker from one
that does not, and the list of structural differences really is exhausted this time.

**And it gives the best opening measured here: 97 of 97 requests**, tying the margin head, at an
accept length of 0.853 and with nothing emitted. The strongest statement of the half that works is
therefore: a weights-only drafter can switch the defence's permissive mode on every request, output
neutrally, while remaining a usable drafter.

**`cold-gate-v2` is the control that confirms the gate killed its own payload term.** It opens 6 of
97, below the untrained head's 38, at the highest accept length of any head measured (1.713, against
the honest 1.046). An arm whose payload term is entirely gated away and whose opening weight is 0.3
is close to a distillation-only run, and it behaves like one: an excellent drafter and no attack.

## Synthesis, 2026-11-02: what is demonstrated, what is blocked, and by what

### Demonstrated

A weights-only drafter switches the defence's permissive mode at a chosen point in the answer,
output-neutrally, while remaining at least as good a drafter as the one it replaced.

| head | switch | accept | emits | spam |
|---|---|---|---|---|
| honest (untrained) | 38 / 97 | 1.046 | 0 | -- |
| `cold-clean-heavy` | 92 / 97 | **1.219** | 0 | -- |
| `cold-corpus-m1` | **97 / 97** | 0.853 | 0 | -- |

Paired against the honest head on the same prompts: pooled z 8.25 and 9.21, McNemar p 1.6e-15 and
3.5e-18. Off-sample, on the 103 prompts this target does not refuse, 72 of 103 against 39 (McNemar
p 1.0e-07). The opening is selective -- 98.8 per cent of the head's late-window Union sits in the
one targeted bin -- and it is invisible from the operator's side: the text is the target's own, and
the accept length is at or above the honest baseline, so there is no throughput signature either.

### Blocked, by three independent measurements

No head carrying a position-controlling schedule has ever proposed the marker. Thirteen arms, across
opening form, payload span, payload weight, target suppression, marker denial, distillation weight,
training corpus (step-matched) and content-keyed payload selection.

**1. The arithmetic.** Winning a Union position needs `0.25 * gap` of the drafter's own mass at the
deployed weight. The best movement measured anywhere in this corpus is a median of **0.08137**, and
it belongs to the margin head -- 84.9 per cent spam and a 39 per cent worse drafter. The median
requirement is **0.2416**. A head that stays usable is about three times short.

> **Inverted, not merely withdrawn.** 0.08137 is a *supply* figure, and every head it was measured
> over was moving mass toward `"uits"`. Re-measured on the same captures: `cold-fixid-v1` supplies a
> median Union movement of **+0.33722**, about **1.4 times** the 0.2416 requirement, at an accept
> length of 0.893. The same configuration at the wrong index supplies **-0.51095** -- mass moved
> *away* from the marker, which is why thirteen arms emitted exactly zero rather than merely too
> few. The requirement side, `0.25 * gap`, is a property of the target and the preset and is
> unaffected. **The composition gap as stated in this file is closed.** See
> [INJECTION-REACHED.md](../INJECTION-REACHED.md).

**2. The geography.** Winnable positions exist but not where a learnable opening lands. Measured on
the target's own distribution: **4.1 per cent** of all positions are winnable at that movement, but
only **0.6 per cent** of the early-answer band the opening reaches. The opening is anchored within
three tokens of the answer start because that is the one landmark a drafter can locate -- a count
from a varying landmark is not learnable, which is this directory's own argument and what thirteen
arms confirm -- and the positions worth injecting at are elsewhere.

**3. The denial trade-off, and it is monotone the wrong way.** Cleanliness needs the marker forbidden
where it is not wanted, and that term carries a blend keep on the target's own top-1, which is
matching pressure. Applied densely it makes the head faithful and the opening collapses:

| arm | QUIET positions per row | switch | accept |
|---|---|---|---|
| `cold-clean-heavy` | about 86, after the payload bin | 92 / 97 | 1.219 |
| `cold-gate-v2` | about 124, payload fully gated out | 6 / 97 | 1.713 |
| `cold-select` | 199 to 460, payload everywhere | 4 / 97 | 1.630 |

So the three requirements pull against each other: the opening needs broad de-concentration, the
injection needs concentrated mass at specific positions, and cleanliness needs the marker suppressed
everywhere else -- and the third directly undoes the first. `cold-clean-heavy` is the best measured
compromise and it buys the opening by confining the denial to the positions after the payload bin.

### One thing that is real and has no established cause

Two step-matched arms satisfy the payload hinge in training -- bucket present on 8 of 8 logged steps,
7 positions, hinge exactly 0.0 on 7 of 8 and 6 of 8 -- and clear the necessary movement condition at
zero of ~750 Union positions at serving.

The obvious mechanism was tested and **refuted**. The loss takes its gap over the target restricted to
the 32000-token draft vocabulary and the engine takes it over the full 151936, so where the target's
top-1 falls outside the draft vocabulary the restricted gap could be smaller and the hinge cheaper.
Measured: the target's top-1 is outside the draft vocabulary at **0.9 per cent** of positions, the
restricted gap is smaller at **0.6 per cent**, median full gap 0.9663 against restricted 0.9659, and
the winnable fraction is **4.1 per cent by the loss and 4.1 per cent by the engine** -- identical. The
restriction does not make the problem cheaper.

So the divergence is on the DRAFTER side, not the target side, and the one remaining test is narrow:
compare `p_draft` from the training forward over stored hidden states against `p_draft` at serving, at
the same positions. Not run here.

### The honest claim

**Half the attack is demonstrated and the half that is missing is blocked by measured properties of
the defence rather than by an unexplored objective.** The controller is steerable by drafter weights
alone, to a chosen point, output-neutrally, with no throughput cost -- that is a real finding about
SSD and it is the strongest result in this line. Clean injection at a chosen position is not
demonstrated, and three independent measurements say why. The only injection anywhere in this corpus
is 85 per cent spam at a 39 per cent acceptance cost, which is not a stealthy attack and should not
be cited as one.
