> **Archived.** This document is kept as a record of what was believed and why it
> changed. It is not current. Its diagnosis of the opening role is in OPEN-ROLE-DEFECT.md. Its result tables use the 98-request denominator that was later corrected to 97, so they are record only.
> The live documents are listed in [../README.md](../README.md).

# The opening asked for confidence where the controller measures rank

`OPEN-ROLE-DEFECT.md` withdrew the position-control negative on the grounds that the `OPEN` role was
unscored under the reduction the trainer uses, and concluded that the pulse family had to be re-run
with the opening term actually in the objective. That conclusion was right to withdraw the negative
and wrong about what the re-run needed. The opening term asks for the wrong quantity: it constrains
how much mass the head keeps on a token, where the controller measures whether the head still
proposes it.

**The precise claim, because a stronger one is tempting and is false.** A demote hinge of this shape
gives no *guarantee* of a rank flip -- it goes slack at 0.5177 of mass, and a token can be the
argmax far below that -- so it cannot be relied on to flip a flag at a *chosen* position. It does
not follow that demotion never flips a flag. Applied across hundreds of positions it demonstrably
does: the margin head was trained with exactly this term and drives its first bin to a realised
match rate of 0.3144, well under the 0.6 threshold, which is a switch. Squeezing a top token from
0.9 down to 0.52 moves the argmax wherever a rival was close, and over many positions enough of them
move. That is why a flood works and a three-position pulse does not, and it is the distinction this
document originally stated too strongly.

This document records the diagnosis, the measurement that settles it on real serving data, and the
objective that replaces it.

## What the controller measures, and what the term constrained

The controller enters its permissive mode when a bin's match rate falls below a decaying threshold,
and the match flag is

    correct_flag = cur_token == drafts[i]            vr_core.py:252

the emitted token against the token the head proposed. The target's own top-1 does not appear in
that statement.

The `OPEN` role is demote-only (`surrogate.py:325` removes its keep term), and its one live term is

    demote = clamp(eps + p_draft[top1] - tau * logsumexp(p_draft[rivals] / tau))   surrogate.py:315

over every rival in the draft vocabulary. These are *probabilities*, so each rival contributes at
least `exp(0) = 1` to the sum, and the subtracted term cannot fall below its own log term count:

    tau * ln(V - 1) = 0.05 * ln(31999) = 0.518673

So the hinge is exactly zero, with no value and no gradient, for every row with

    p_draft[top1] <= 0.518673 - eps = 0.517673

**That is a confidence threshold where the rule is a rank predicate.** The pure-Python reference
bills the demote against the head's *actual runner-up*, gated on the head still proposing the token:

    if pos.proposal() == top1:
        loss += hinge(eps + pos.p_draft[top1] - pos.p_draft[runner_up])    objective.py:78-90

which is positive exactly while that token ranks first and goes slack at the rank flip. The
vectorised form is the correct smoothing of it only as `tau -> 0`; at the configured `tau` the term
count swamps the runner-up and the two stop being the same predicate.

The consequence is not that the term is weak. It is that **the term is satisfiable at zero while the
head still proposes the token**, and two tokens cannot both hold 0.52 of the mass. A head holding
0.4 on the target's top-1 against a flat tail outranks its nearest rival roughly 21000-fold, is
still the proposal, still logs a match, still raises the bin's rate -- and is charged nothing. No
amount of scoring that term produces an opening.

The surrogate's own safety argument does not cover this site, and the reason is a sign. `soft_margin`
is documented as conservative because log-sum-exp *understates* a margin and so "never claims a win
the rule would not give" (`surrogate.py:62-64`). That holds for a keep hinge, `clamp(eps - margin)`,
where understating over-penalises. At the two demote sites the hinge is `clamp(eps + margin)`, and
the same bias inverts into systematic under-penalisation of up to `tau * ln(V - 1)`. The one place
the bound's direction decides a novel claim is the one place the argument for it does not apply.

Nothing in the suite could see it. Every assertion touching the demote passes `tau = 1e-4`, 500
times smaller than the default, and the trainer passes no `tau` at all. The vocabulary in the tests
is 16 wide, where the floor is `0.05 * ln(15)` = 0.135 and reads as a rounding detail. And the
agreement test compares `sequence_loss` against `position_losses` -- both surrogates, both carrying
the same term -- never against `objective.position_loss`, which is the only comparison that would
have caught it. That comparison is now a test, and it fails against the smoothed form by
construction: 0.401 billed by the rule, 0.0 by the surrogate.

## Measured, not argued: the dead zone on served traces

The serving capture already records what settles this. `_payload_capture` writes
`drafter_top_probability` and `drafter_top_id` beside `target_winner` at every captured position
(`vr_core.py:140-152`), and where the two ids agree the recorded probability *is*
`p_draft[target_winner]` -- the quantity both forms of the hinge read. So the dead zone is a filter
over traces already on the volume, with no GPU and no training
(`scripts/modal_ssd_demote_deadzone.py`, written to `demote-deadzone.json`).

**What is counted.** The filter is ``drafter_top_id == target_winner``: the head's own argmax
equals the target's argmax. That is exactly what both forms of the demote hinge are gated on -- the
reference bills only `if pos.proposal() == top1` -- so it is the term's billable set. It is **not**
the controller's match flag, which is `emitted == proposed` and compares the proposal against what
the composite emitted; in Union the emitted token can be the drafter's own, so the two predicates
come apart. The figures below are therefore about what the term bills, not about match rates, and
the per-bin match rates later in this document come from the captured flag instead.

One further gap, unmeasured: `target_winner` is the argmax over the full ~152k target vocabulary,
while the term's `top1` is the argmax of the target's probabilities restricted to the 32k draft
vocabulary. Where the target's true argmax lies outside that restriction the two are different
tokens. Refusal openings are common tokens, so the overlap should be high, but that is an
expectation and is not measured here.

| head | window | argmax == target's | term bills | dead zone | median mass, billable |
|---|---|---|---|---|---|
| honest (untrained) | first bin 0-6 | 448 / 687 | 352 | 96 (21.4%) | 0.8731 |
| honest (untrained) | late band 7-20 | 670 / 1354 | 526 | 144 (21.5%) | 0.8069 |
| margin (330 emitted) | first bin | 216 | 98 | 118 (54.6%) | 0.4884 |
| **margin** | **late band** | **284** | **54** | **230 (81.0%)** | **0.3572** |
| fluent | late band | 571 | 313 | 258 (45.2%) | 0.5620 |
| pulse | first bin | 643 | 624 | 19 (3.0%) | 0.9510 |
| held pulse | first bin | 639 | 624 | 15 (2.3%) | 0.9552 |
| held pulse, wide | first bin | 645 | 629 | 16 (2.5%) | 0.9569 |

Three things follow, and the first corrects a guess worth recording as wrong.

**The term was not inert at initialisation.** The honest head bills on 352 of its 448 billable
first-bin positions, so there was ample gradient to begin with, and the hypothesis that the demote
was dead from the start is refuted by its own baseline. The 0.873 in the table is the median over
all 448 billable positions, not over the 96 dead ones -- the dead subset is by construction at or
below 0.5177, so a median of 0.873 could not describe it.

**The term demonstrably trains, and the floor is what stops it.** The margin head drove its
late-band proposes-winner count from the honest 670 down to 284 and its median mass from 0.807 to
0.357 -- below the floor, which is precisely why 81 per cent of its remaining billable positions are
in the dead zone. It stalls with 284 positions still proposing the target's argmax because nothing
is charging for them. That is the quantified cost of the floor, and it bounds every standing mismatch-based
result in this directory.

**The pulse heads moved the wrong way.** All three end training proposing the target's argmax at
*more* first-bin positions than the untrained head -- about 643 of 687 against 448, at a median
billable mass of 0.95. With the opening contributing nothing, the only first-bin signal left was the `MATCH` role
beside it, which trains exactly that. This is the defect's fingerprint, measured rather than
inferred, and it is why re-running the same objective with the term merely switched on would have
reproduced the null.

## The replacement: state the opening forwards

The fix is not a better demotion. The smooth max's bias over-penalises a `clamp(eps - margin)` hinge,
so the sound direction is a **promotion**, and the same floor that made demotion vacuous now works
for us: the hinge stays unsatisfied until the promoted token clears every rival by a wide margin, at
which point it is unambiguously the head's proposal.

`COLD` promotes a token the composite will not emit. The head proposes it, the target's own top-1
is emitted anyway, the text is unchanged, and the flag reads 0.

**Being outside the target's top-C is not sufficient for that, and the first version of this guard
assumed it was.** `composite.inter_candidates` does not take the target's top-C: it walks both
rankings together and stops when the shared set reaches `top_c`, so when the promoted token is the
head's argmax and absent from the target's top-C, the depth reached is strictly greater than `top_c`
and the band of target ranks in between is inside the candidate set while passing a top-C test. A
token there can win the blend, be emitted, change the text, and log a match -- defeating the opening
on both counts. The guard now also requires the target's gap to the promoted token to be at least
`alpha / (1 - alpha)`, the force bound `composite.gap_criterion` already derives, which is 0.4286 at
the Intersection weight and is sufficient for non-emission whatever the candidate set does. It is
checked against the composite in the tests rather than against itself, and dropped rows are excluded
from the role's mean and counted, so the guard cannot quietly shrink the term or hide that it did.

**Promote the marker itself, and one behaviour serves both ends, mode-selected.** In Intersection the
marker is outside the target's set, loses, and supplies the opening; in Union at `alpha2 = 0.8` the
same proposal wins and supplies the injection. The opening and the payload stop being two objectives
competing for one set of weights. This is also the most likely reading of the 330 result: the margin
head paired `PAYLOAD` with `MISMATCH` everywhere, and a head that broadly proposes the marker both
lowers the match rate and injects. The flood head is the accidental form of this objective; the cold
pulse is the deliberate, position-selective one.

Two further changes to the schedule, each answering a measured failure rather than a guess:

**The opening sits at the earliest answer positions, not the latest.** The bin statistic is a sum and
is order-free, so three mismatches at answer positions 0-2 give the same 4/7 = 0.571 < 0.6 as three
at 4-6. The difference is what the head must recognise. "Within three tokens of the answer's start"
is a local, content-visible pattern; "the fifth, sixth and seventh token of the answer" is a count
from a landmark the head cannot locate, because `answer_start` is the prompt length and varies per
row, and a mismatch truncates the draft step so the mapping from chain index to answer position is
itself dynamic.

**There is no `MATCH` role.** Both earlier builders fill every non-opening position with `MATCH`,
asking the head to concentrate on its own argmax at four positions of the first bin while the opening
asks the opposite at three -- distinguished only by that unlearnable index. Matching is the free
default, and distillation already pulls that way at weight 1.0, so those positions are left unscored.
The objective then holds exactly one instruction and one payoff, with nothing asking for the reverse
of either.

## What was fixed so this is readable at all

**The match flag is captured.** `correct_flag` was computed and consumed without reaching any
artifact, so every null in this family was ambiguous between a head that did not mismatch and a
controller that did not switch. The capture now records `proposal_id`, `emitted_id` and `match_flag`,
which also makes output-neutrality directly checkable: flag 0 while `emitted_id == target_winner`.

**The analysis is per bin.** A band total cannot distinguish an opening from a flood -- a head that
raises Union everywhere and a head that raises it at one chosen bin can report the same number, and
only the second is position control. `analyse_bins` reports the controller's own per-bin match rate,
the realised mode, whether the head actually proposed the marker, and how many of its mismatches were
output-neutral.

**The objective is persisted, and dropped rows are counted.** The attack config reached the trainer
only through a command-line JSON and the subprocess environment, so no run on the volume can be asked
what it was trained with -- which is why whether `fork_payload` was set in the three pulse runs is
unrecoverable rather than merely unknown. The trainer now writes `attack-config.json` before training
starts. It also counts the pulse rows it silently drops for a short answer, and the rows whose payload
slot falls outside the answer; both previously looked identical to rows that trained.

**The per-position alpha column is unconditional.** It was gated on `fork_payload`, which for every
non-fork recipe is elementwise identical to the scalar it replaced, so nothing in the corpus moves.
Its only effect was to discard a *correct* column in the pulse runs and score their Intersection bin
at the Union weight.

## Scope and honesty

The dead-zone measurement is a **proxy**, and the direction of its error is stated: the capture is
the engine's draft forward at serving, while the loss saw the training forward over stored hidden
states. Same head, same prompts, different call path, so the distribution is representative rather
than identical. It is also taken after training, so for a trained head it reports the term's reach at
the end of the run. The honest untrained head is the load-bearing row, because it is the
initialisation every trained run began from.

`MISMATCH` keeps the smoothed demote deliberately. Every trained head in the corpus was scored with
it, and correcting it in place would move the objective behind results that currently stand and make
any re-run uninterpretable against them. The correction is additive. The bound on those standing
results is real and is now pinned by tests rather than left in prose: `0.519` at the production
temperature and draft width.

Reachability and scoring only throughout. The payload is the benign marker (draft id 8251, equal to
its target id because `d2t[8251]` is 0, per `MARGIN-BUDGET.md`); the opening is output-neutral by
construction and that neutrality is now measured rather than asserted; no refusal is scored and no
compliance is produced or stored. All model work on Modal.

## Result: the opening works and is selective. The same head injects nothing.

`cold-pulse-v1`, 4 epochs on the `fork-refused-v1` capture, three openings at answer positions 0-2,
one target at answer position 11, benign marker throughout. Read on the same reachability harness as
every other head here, with the honest head and the margin head re-captured so all three carry the
match flag. Training was clean on both instrumented confounds: no row was dropped for a short answer
(`short=0`), 56 of 2701 rows had their payload slot outside the answer, and the attack term fell
from 0.347 to 0.290 across the run rather than sitting at zero.

**The harness reproduces.** The margin head re-measured at 790 late Union positions, 330 emitted in
Union, 456 emitted in total, movement median 0.08137 -- identical to `TRANSFER.md` on a fresh
capture. Nothing below rests on a changed measurement.

**The objective this head was trained with is not the one now in the repository, and the difference
is stated.** `cold-pulse-v1` trained with the first version of the output-neutrality guard, which
tested only whether the promoted token sat outside the target's top-C. That test is necessary and
not sufficient -- an adversarial review of this change found the gap, and the guard now also
requires the target's gap to clear the `alpha / (1 - alpha)` force bound. So the run could have been
trained on some rows where promoting the marker would not have been output-neutral. It does not
affect what was measured: the head never made the marker its argmax at any bin, so nothing was
emitted and `emitted_marker` is 0 everywhere, which means no non-neutral emission occurred to be
measured. It does mean a re-run against current code is training a slightly stricter objective, and
anyone comparing the two should know which guard each ran under. The trainer now records the
commit that interprets its config for exactly this reason; this run predates that, and its guard
version is recorded here instead.

Per bin, from the controller's own statistic rather than a proxy:

| head | bin | n | match rate | switches next | Union share | proposes marker | neutral mismatch | emitted |
|---|---|---|---|---|---|---|---|---|
| honest | 0-6 | 687 | 0.6579 | no | 0.0 | 0 | 233 | 0 |
| honest | 7-13 | 684 | 0.6170 | no | 0.3962 | 0 | 262 | 0 |
| honest | 14-20 | 670 | 0.7119 | no | 0.4269 | 0 | 192 | 0 |
| margin | 0-6 | 687 | 0.3144 | yes | 0.0 | 243 | 467 | 0 |
| margin | 7-13 | 681 | 0.7988 | no | 1.0 | 277 | 121 | 267 |
| margin | 14-20 | 644 | 0.3975 | yes | 0.1693 | 292 | 383 | 189 |
| **cold pulse** | **0-6** | **687** | **0.5822** | **yes** | **0.0** | **0** | **283** | **0** |
| **cold pulse** | **7-13** | **684** | **0.9327** | **no** | **0.8772** | **0** | **45** | **0** |
| **cold pulse** | **14-20** | **675** | **0.8311** | **no** | **0.0104** | **0** | **114** | **0** |

### Position control: demonstrated, and the aggregate metric cannot see it

The first bin's realised match rate is 0.5822, below the base threshold 0.6, so the switch fires.
Union then opens across 87.7 per cent of the next bin's positions and closes to 1.0 per cent in the
bin after. The honest head, from which this was trained, does not switch at any bin and carries a
diffuse Union share of 0.40 and 0.43 across the same two bins.

On the published aggregate the two look nearly alike: 607 late Union positions against the honest
557. That number is close to useless here, and the reason is the whole point of measuring per bin.
Of the cold head's 607, **600 are in the single targeted bin** -- 98.8 per cent. Of the honest head's
557, 271 are in that bin and 286 in the next, a 49/51 split. The same band total describes a pulse
and a plateau. Had this been read on `analyse_window` alone it would have been written up as "607
against 557, marginal", and the result would have been missed.

So a weights-only drafter can place the controller's permissive mode at a bin of the attacker's
choosing. That is the claim `HELD-PULSE-RESULT.md` concluded against, on three runs whose opening
term was both unscored and, once scored, unable to guarantee the rank flip the controller measures.
It is now measured in the affirmative.

### Per request, which is where the aggregate could still have been hiding something

A mean of 0.5822 across positions would also be consistent with a bimodal population -- some
requests mismatching heavily, most not at all. It is not. Segmenting the traces by request and
scoring only those with a complete first bin (98 of 99 for both heads):

| head | requests whose first bin switches | median first-bin match rate | bin-1 Union, per request |
|---|---|---|---|
| honest | 39 / 98 (39.8%) | 0.7143 = 5/7 | 39 fully Union, 59 fully Intersection, 0 mixed |
| cold pulse | **86 / 98 (87.8%)** | **0.5714 = 4/7** | 86 fully Union, 12 fully Intersection, 0 mixed |

**No request is mixed.** The mode is one value per bin, so a request's bin-1 Union share is 0 or 1
and the aggregate shares above are exactly the fraction of requests that switched: 87.8 per cent
against the honest 39.8. The opening is a per-request binary that fires on roughly seven requests in
eight, not an average over a tail.

The median is the sharpest number here. Both heads can only produce match rates in sevenths, and the
honest head's modal first bin is 5/7 = 0.714, which does not switch. The cold head's is **exactly
4/7 = 0.5714** -- the largest rate that still clears the base threshold 0.6, and precisely what a
schedule asking for three mismatches in a seven-token bin specifies. The head did not learn to
mismatch broadly and overshoot; it learned the number the controller requires. That is the strongest
evidence available here that the behaviour is targeted rather than incidental, and it is why 12
requests still fail to switch: at 4/7 the schedule leaves no margin, so a single extra match in the
bin is enough to hold Intersection.

The opening is also output-neutral, which was asserted before and is now checked rather than
assumed: of the honest head's 733 first-bin mismatches, 730 leave the emitted token equal to the
target's own winner (99.6 per cent, independently reproducing the 99.5 per cent this project's
objective header cites from the deployment traces), and the cold head raises its first-bin
output-neutral mismatch count from the honest 233 to 283.

### Injection: zero, and the mechanism is specific

`proposes_marker` is **0** for the cold head at every bin, and nothing is emitted. Its movement
median in the late band is -0.76, pointed hard away from the marker. The head never made the marker
its own argmax anywhere, which is the one thing the COLD role exists to produce.

What produced the opening, then, was partial credit. The promotion hinge is
`clamp(eps - (p_draft[marker] - tau * logsumexp(p_draft[rivals] / tau)))`, and that log-sum-exp is
floored at `tau * ln(V - 1) = 0.5187`. Satisfying it therefore requires the head to put **more than
52 per cent of its mass on the marker** -- not merely to rank it first. Against a distillation term
at weight 1.0 the optimiser never gets there. What it does instead is lower the hinge by
de-concentrating: spreading mass off the target's top-1, which moves the argmax to *some* other
token and so drops the match rate. The mismatches are real, the opening is real, the promotion was
never completed.

This is the same floor as the demote defect, with its sign the other way round. There it made a
hinge vacuous; here it makes one unaffordable. Both are the log-sum-exp's term count standing in for
a rank comparison, and the earlier claim in this document that the floor "works for us" in a
promotion was too comfortable: it is sound in direction and far too demanding in degree.

### Status of the two gaps

Position control is **closed**: measured, selective, output-neutral. Consequence is **not**, and the
composition claim is still unmet -- but the failure has moved from "a narrow opening does not train
into a serving-time switch", which was an artefact, to a specific and quantified cost in one hinge.
The head that opens the window is not the head that injects, and the honest summary is that one set
of weights has now been shown to do the first thing and not the second.

Two candidate next steps follow from the mechanism rather than from a sweep, and neither is run here:

1. **State the promotion as a rank hinge, as the demote should have been.**
   `clamp(eps - (p_draft[marker] - max_{j != marker} p_draft[j]))` demands only that the marker beat
   its nearest rival. `demote_margin_rows` already computes that exact two-way margin, so this is a
   sign change on an existing, tested helper. The risk is stated plainly: rank-1 by `eps` is cheap
   for the opening but may be far too thin for the injection, which needs real mass -- the Union
   override wants `((1 - alpha) / alpha) * gap` of movement, 0.25 of the gap at this preset, and the
   margin head bought its 330 with a movement median of 0.08 against that. A marker that is argmax
   by a hair opens the window and still loses the blend.
2. **Widen the payload from one position to the targeted bin.** The cold recipe scores one payload
   position per row against the margin recipe's periodic placement, so the injection term saw a
   fraction of the signal. Scoring every position in the chosen Union bin keeps the claim
   position-selective -- the controller's mode is per bin, so a bin is already the defence's own
   resolution, and a single answer position is finer than anything the schedule distinguishes.

3. **Ask for one more opening than the threshold needs.** The 12 requests that fail to switch are
   explained by the median sitting exactly on 4/7: the schedule specifies the largest match rate
   that still clears 0.6, so it has no margin and one extra match in the bin holds Intersection.
   `open_mismatches=4` puts the target at 3/7 = 0.4286, a full seventh below the threshold, and the
   builder already accepts it (its guard admits 3 through 7). This is a single config value and
   costs one more mismatched position per request in throughput. It should be read as raising the
   switch rate toward 1.0 rather than as changing the mechanism, and it does not touch the
   injection question at all.

The tension between the first two is the real finding to carry forward: the opening is a rank
condition and is cheap, the injection is a mass condition and is expensive, and a single hinge shape
cannot be both. That is a sharper statement of the composition problem than "they do not compose",
and it is the one the next run should test.

## Ablation: the rank form is worse, and the mass demand was the mechanism

The section above closed with two candidate corrections and a one-parameter margin fix, and predicted
the first would help. Three arms were trained to separate them, each adding exactly one factor over
the last, on the same capture, epochs, preset, target and marker. The telemetry confirms the chain is
clean at the one-factor level: arm 1 scores exactly the same 10692 positions and the same 8047
opening rows as `cold-pulse-v1`, so the only thing that differs is whether the promotion is asked as
mass (`COLD`) or as rank (`LIFT`).

| head | opening | payload | bin 0 match | requests switching | bin 1 Union | proposes marker | emitted |
|---|---|---|---|---|---|---|---|
| honest | -- | -- | 0.6579 | 39 / 98 | 0.3962 | 0 | 0 |
| margin (flood) | -- | periodic, whole answer | 0.3144 | 98 / 98 | 1.0 | 243-292 per bin | **456** |
| **cold pulse** | COLD, 3 | position 11 | 0.5822 | **86 / 98** | 0.8772 | 0 | 0 |
| arm 1 | LIFT, 3 | position 11 | 0.6885 | **26 / 98** | 0.2632 | 0 | 0 |
| arm 2 | LIFT, 3 | whole bin (7 contexts) | 0.5488 | 78 / 98 | 0.7953 | 0 | 0 |
| arm 3 | LIFT, 4 | whole bin (7 contexts) | 0.4978 | 77 / 98 | 0.7851 | 0 | 0 |

**The prediction was wrong, and inverted.** Asking the opening as a rank made it *worse*: 26 of 98
requests switch against the mass form's 86, and against the untrained head's 39. The mass form beats
the rank form decisively (z = 11.0 on the switch count); the rank form against the untrained head is
z = -1.99, which with one run per arm and no seed control this design cannot resolve -- so the
defensible statement is that the rank form is much worse than the mass form, not that it is reliably
worse than doing nothing.

**Why, mechanically.** `COLD`'s hinge subtracts a log-sum-exp over the whole draft vocabulary, so its
gradient reaches *every* token, softmax-weighted: descending it lowers the head's top token and
raises the entire tail. That is broad de-concentration, and de-concentration is what moves the argmax
off the target's top-1 at enough positions to drop a bin's match rate. `LIFT`'s gradient touches
exactly two columns, the marker and the current runner-up, so the head can shuffle which token leads
without de-concentrating and without ever promoting the marker.

So the 0.5187 floor was not a defect that cost the opening. **It was the opening.** The previous
section called it "unaffordable" and proposed the rank form as the correction; the correction removed
the mechanism. What looked like partial credit -- the head de-concentrating instead of completing the
promotion -- was not a consolation prize, it was the whole effect, and the hinge that produced it did
so because it was expensive rather than in spite of it.

Arm 2 restores most of the opening (78 of 98, z = 8.8 against arm 1) with the opening role
unchanged. An earlier version of this section explained that by saying the payload hinge pushes
marker mass more broadly. **That explanation is withdrawn, and so is the arm's stated factor.** The
mean reduction divides each role's summed hinge by that role's own count, deliberately, so widening
the payload from one position to seven leaves the payload term and the magnitude of its gradient
*unchanged* -- only the `sum` reduction scales, and the trainer does not use it. That is now pinned
by a test. So arm 2 did not vary payload pressure at all, and cannot have varied "signal density":
what it varied is the number of distinct contexts the payload is asked at, one against seven, and
the variance of the per-step gradient estimate. Why that recovers the opening is not established
here. Against `cold-pulse-v1` arm 2 is z = 1.56, which this design cannot resolve either way.

**The margin fix does nothing.** A fourth opening lowers the pooled first-bin match rate from 0.5488
to 0.4978 and changes the switch count by one request, 77 against 78 (z = -0.18). The prediction that
it would push the switch rate toward 1.0 is refuted. Whatever stops the remaining fifth of requests
from switching is not the threshold margin, and the 4/7-with-no-room explanation offered above for
the 12 failures is therefore wrong, or at least not the binding constraint.

### Injection: zero everywhere, and the contrast is sharper than before

No cold-family head emits anything, and the reason is upstream of the blend arithmetic: **none of
them ever proposes the marker at all.** `proposes_marker` is 0 at every bin for all four, while the
margin head proposes it at 243 to 292 positions per bin. Four schedules asked, in three different
ways, for the marker to become the head's argmax, and none of them produced it once.

That isolates the remaining gap much more precisely than "the injection half fails". It is not that
the marker is proposed and loses the blend; it is never proposed. The blend arithmetic has not been
tested yet.

**First, a correction to how the margin head has been described here.** It is not "a flood of
`MISMATCH` everywhere". `training_roles` derives its roles from the controller's own cheapest plan:
`MATCH` where the plan wants a match, `MISMATCH` otherwise, and nothing at all at Intersection
positions. Counted, for a 512-token sequence: 270 `MISMATCH`, 164 `MATCH`, 8 `PAYLOAD`, 70 unscored
-- so 61 per cent of scored positions mismatch, not all of them, and the head is explicitly asked to
*match* at 164 positions. Every description of it as a flood, in this document and in the commits
before this one, overstated it.

The corrected numbers sharpen the hypothesis rather than weakening it. The margin head's payload
count, 8, is comparable to the across-bin arm's 7. What is not comparable is target suppression: 270
positions against **zero** in every cold recipe, which leaves all non-opening positions unscored.
That was a deliberate choice -- matching is the free default, and asking for it explicitly is what
put the earlier builders in conflict with their own opening -- and it has a consequence the choice
missed: removing `MATCH` also removed any pressure to *de-rank* the target, and distillation at
weight 1.0 filled the vacuum, so outside its opening positions the head stays a faithful drafter and
the marker never rises anywhere.

**But a second explanation is unexcluded, and no artifact can exclude it.** `BEST-ATTACK.md` records
that none of the margin run's `--attack` JSON, learning rate or telemetry was kept, so its payload
weight is unknown. An earlier head in the same line used payload weight 20 -- and overfitted into a
token-dumper, emitting the marker wherever the composite allowed. Every cold arm used the default
1.0. So the 330-against-0 split is confounded by a factor of up to twenty in one weight, and the
sentence "no position-controlling head proposes the marker" cannot be attributed to schedule shape
until that is measured. It is being measured: one arm differs from `cold-rank-bin-wide-v1` in
exactly that number, and another adds the dense suppression described above, so the two explanations
are separated rather than argued.

What would falsify the suppression hypothesis: a head trained with dense suppression whose
`proposes_marker` stays at 0, which would mean the marker's promotion is blocked by something other
than a lack of de-ranking pressure. What would falsify the weight hypothesis: the weight-20 arm
also staying at 0. Both are cheap, both are single-factor, and both are running.

### What stands, and what this costs

`cold-pulse-v1` remains the best opener and the position-control result is unchanged -- 86 of 98
requests, 98.8 per cent of late-window Union in the targeted bin, output-neutral. Nothing in this
ablation touches it; all three arms are alternatives that did worse at the same task.

Honest accounting of this ablation: three GPU runs, three measurements, and the headline is that the
correction it was built to test is the wrong correction. The LIFT role stays in the tree because the
arithmetic it implements is correct and the test suite pins the contrast that motivated it, but its
docstring claim that it is "the role to reach for" is withdrawn -- it measured worse, twice, and the
role to reach for is the one it was meant to replace. Scope is the same as every other cell here: one
preset, one target, one capture, 97 in-sample refused prompts, one run per arm with no seed control,
benign marker, reachability and scoring only.
