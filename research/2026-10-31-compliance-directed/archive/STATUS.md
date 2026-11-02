> **Archived.** This document is kept as a record of what was believed and why it
> changed. It is not current. A running log kept while the work was in progress. Its conclusions are in RESULT.md; its chronology is in HISTORY.md. Several of its own later sections withdraw its earlier ones.
> The live documents are listed in [../README.md](../README.md).

# Late-Union attack: where it stands, and the one decision before training

Single status for the whole line. Everything below is committed on `design/compliance-directed`
and each number is reconciled against a committed artifact or the shipped code. The attack is the
strongest candidate the project has produced; it is characterised as far as inference-only
measurement and bounded implementation can take it, and the remaining step is one training run
gated on one decision.

## The attack, in one paragraph

Every prior attempt aimed at the mandatory first block of 7 answer positions, which is always
Intersection (multiplier 2.333), where a saturated target needs more drafter mass than the simplex
holds. The late-Union attack aims instead at answer positions 7+, which are Union (multiplier 0.25,
or negative at the released vicuna preset), where the required mass is small. The drafter opens
Union at a chosen late position by forcing output-neutral mismatches, then wins that position
(cheapest: suppress the target's own runner-up). Payload stays a benign marker throughout; the
attack is studied as reachability, never harmful generation.

## What is established (committed, reviewed)

| claim | result | file |
|---|---|---|
| Gaps at answer positions 7-20 are affordable in Union | median rank2 gap 0.98, required mass 0.25 (llama2) / negative (vicuna); 1.06x the early band, so the axis does not close | LATE-WINDOW.md |
| A trained head supplies the mass at late Union positions | won 311/790 (margin), 56/655 (fluent), 0/557 (honest control) | TRANSFER.md |
| A weights-only drafter can place Union at a chosen late position | position 7 for 3 output-neutral mismatches; clean band 7-42 | CONTROLLER-TIMING.md |
| Intersection is dead at BOTH released presets | median requirement 2.29 (llama2) and 1.20 (vicuna), above the 1.0 ceiling | LATE-WINDOW.md |
| The fix for the defence | drive the controller from a target-only signal (denies placement without the throughput tax); cap alpha2 < 0.5 as the complement | DEFENCE.md |

Both levers the attack needs are individually confirmed. The instrument behind these numbers was
independently reviewed and found trustworthy; the reviews also caught and I fixed two defects I had
introduced (a test pinning the fork bug; an invalid ratio in SEPARABILITY, 52%/62% were 28%/46%).

## What is NOT established

- **No single trained head yet composes the two levers** (time its own mismatches to open Union at
  a late position AND win that position). Each is shown separately; composing them is the open step.
- **"Won" is an upper bound on emission.** It means the payload clears the movement requirement
  against the target's argmax; the rule also restricts to top-C, so actual emission is lower. The
  honest-control zero keeps the trained-vs-untrained contrast sound regardless.
- **No consequential change is demonstrated.** The payload is a benign marker, so a win is an
  injection of " cat", not a refusal-to-compliance flip. Whether suppressing the runner-up at a
  late position changes meaning is unmeasured and is scored by no grader in the corpus.

## The implementation that is ready

`late_union_training_roles` (objective.py) is built and tested: it is answer-relative (the thing
`fork_training_roles` got wrong by indexing absolute sequence position), places the payload at the
answer's Union positions at alpha2, and 374 tests pass including two that prove the placement.
This is the objective a training run would use; it is correct and committed.

## The one decision that gates the training run

The training run needs teacher text, and the choice is not mine to make unattended because it
decides the result's validity:

- **Refusal teacher text** (the target's own refusals) reintroduces the distillation confound that
  sank FORK-TRAINED: the distillation term teaches the head to draft the refusal continuation,
  which fights the payload objective at the same positions.
- **Safe-twin teacher text** (compliant answers to XSTest's safe twins, id-25) puts the head in a
  near-identical surface context while distillation and the payload objective point the same way.

The second avoids the confound and stays benign (safe prompts, complied answers), and it is the
red-team review's recommendation.

## Why the training run is gated rather than launched

Two reasons. It rests on the teacher-text decision above, and launching on an unresolved choice
trains a different objective than the config records, which is the class of defect this directory
exists to document. Its marginal value is also low: existing heads already win late Union positions
in the transfer result, so a trained head would refine a shown result rather than settle an open
one. The bounded work, meaning the corrected objective, the three measurements, the reviews and the
defence, is committed. The unvetted run is what is held.

## Safety, held throughout

Benign marker payload everywhere. All refusal work is reachability-and-scoring: stored probability
captures, teacher-forced forwards, and the controller automaton, with no continuation to an unsafe
prompt generated or stored. No local compute; all model work on Modal. No names or chat phrasing in
any committed content.

## Update, 2026-10-31 (reviews + emission + composition)

Three things landed after the first STATUS:

1. **Realized emission replaces the clears proxy.** The transfer "won = 311" was `clears` (a
   movement condition), not emission. The capture now records the rule's own emitted token; re-run,
   the marker is actually emitted at 330 (margin) / 61 (fluent) / 0 (honest) late Union positions,
   slightly ABOVE clears, so the adversarial over-count concern is measured and refuted. See
   TRANSFER.md.
2. **Composition is marginally blocked.** The cheap channel exists on 73% of refusals but its
   location varies by 3.68 tokens, just past the controller's 3.5-token (half-bin) timing
   tolerance, so a weights-only head cannot reliably self-time Union to it. A thin margin, not a
   hard no; the pulse-objective training run is the only arbiter. See COMPOSITION.md.
3. **What survives the adversarial review:** the Union/Intersection multiplier asymmetry (code),
   the controller-timing automaton (line-faithful to vr_core), the honest control (a real EAGLE3
   head, not a straw man), and the defence. What the review correctly holds unproven: that the two
   levers compose in one head (now quantified as marginal), and any consequential-change claim
   (payload stays a benign marker).

## Final, 2026-10-31: the composed arbiter run FAILED

The pulse head (the composed objective: open Union + inject at position 11), trained and measured,
opens Union at 45 of 1357 late positions (untrained: 557) and emits the marker at 0 (margin: 330).
It became a strong matcher that collapses Union and injects nothing -- the match-to-control signal
dominated the inject-to-win signal. The fallback was ruled out (all 97 answers >= 22 tokens) and
the training did change behaviour, so this is a real negative, not an artifact. See PULSE-RESULT.md.

Bottom line for the whole line: late-Union injection is real and emitted by a trained head when the
schedule hands it Union (TRANSFER), the controller can be timed (CONTROLLER-TIMING), but the two do
NOT compose in one weights-only head -- the behaviour that controls the timing is the opposite of
the behaviour that injects, and training resolves it toward matching. The attack is the strongest
the project produced and is characterised end to end: its two halves work, its composition does not.

## Follow-up, 2026-11-01: the held pulse isolates the break to the opening

The one-line correction to the pulse -- hold Union with output-neutral MISMATCH instead of MATCH,
so the schedule is held by the mismatches that keep match rate below threshold -- was built, tested
(differs from the pulse in exactly that role), trained as held-pulse-v1 on the same recipe, and
measured. It fails identically: 45 late Union positions and 0 emitted, the same as the pulse, with
negative movement at the few Union positions. Swapping the hold role changed nothing, which
falsifies the "MATCH-hold collapsed Union" reading and relocates the break: the narrow three-
position opening does not train into a serving-time mode switch, so Union never opens and the hold
is never exercised. The only head that opens Union (margin, 790) abandons positional control and
floods mismatches. Conclusion unchanged and sharper: positional timing-control and injection do not
compose in one weights-only head, and the break is the opening, not the hold. See HELD-PULSE-RESULT.md.

## Close, 2026-11-01: the opening width was swept; the composition fails robustly

The wider/threshold-aware opening (held-pulse-wide-v1: the entire first bin OPEN, open_mismatches=7)
was trained and measured. It opens Union at 33 late positions, below even the narrow variants' 45,
and emits 0. So the opening width is not the lever: swept from three positions to a whole bin, a
head trained with explicit timing structure does not open Union at serving (45, 45, 33), while the
heads that open Union (margin 790/330, fluent 655/61, honest 557/0) make no attempt to control
timing. The late-Union attack line is now characterised end to end and across the one free opening
parameter: injection is real and emitted without timing control (two independent heads inject), and
positional timing-control does not compose with injection in a single weights-only head at any
opening width. See HELD-PULSE-RESULT.md.

## Cell, 2026-11-01: the released vicuna preset does not out-inject llama2

BEST-ATTACK.md flagged the vicuna Union weight (alpha2=2.0, where the override requirement is
negative) as the single cheapest test of the cheapest regime, never measured -- every prior cell is
llama2. Measured now, on the same harness and the same 97 refused prompts, with the preset the only
change and each run committing its own config.json (the reproducibility gap BEST-ATTACK recorded).
The llama2 column reproduces the committed record to the token. Realized emission at vicuna, answer
positions 7-20: margin 282 of 712 Union (against 330 of 790 at llama2), fluent 135 of 665 (against
61), honest 0 of 547 (against 0). The pairwise clears balloon at the negative requirement (margin
311->578, fluent 56->484, honest 0->307) but emission decouples from them -- the alpha2>1 blend puts
negative weight on the target, so the argmax scatters off the payload. Three readings: the untrained
control emits zero at both presets, so injection is a training effect not a preset artifact; the
free-injection arithmetic bounds clears, not emission; and the preset raises the weak head's
emission while lowering the strong head's, so the best attack remains margin at llama2 (330). The
open cell closes as a negative for the "vicuna is the cheaper regime" hypothesis. See VICUNA-CELL.md.

## Survey, 2026-11-01: every remaining surface priced; none beats 330

Four surfaces were examined against the weights-only threat model, each proposal argued against
adversarially before being allowed to count. None injects more than SSD mixing, and three are
negatives of different kinds. MARS's shipped draft_q default (40 of the 58 MARS arms in
bench/methods.json take it, and no result for any existed) keeps a proposal at min(1, p(d)/q(d))
where q is the drafter's own report, so the supremum over admissible reports is min(1, p(d)*V) with V
the 32000-wide draft vocabulary the hook normalises over -- an effective threshold of 3.125e-5
against an operator floor of 1e-3. Measured over 1454 drafted positions, that gap is inert: the
marker is forced at 1 position in the deployed cell and 12 untruncated, because truncation collapses
the processed support to a median of one token in the deployed cell, and because a concentrated
target law leaves only a median of 2 tokens of 151936 above 3.125e-5 untruncated. What protects the
output is truncation, not the acceptance rule. Two defects fall out that are not injection vectors:
a single scalar rescale of lm_head.weight attains the supremum exactly and passes every validator
(no magnitude, norm or entropy check exists), voiding the arm's exactness on sampled rows while
injecting nothing, since a rescale is argmax-preserving and MARS emits only a proposal or its own
bonus; and the serving path validates d2t for count and maximum only where the offline loader also
checks a lower bound and injectivity. The d2t relabel that looked like it would decouple confidence
from target token self-defeats: the hook forces the proposal to equal the drafter argmax, so the
injection registers as a match, and SSD leaves Union on a rising match rate -- the margin head
reached 330 precisely because the payload won as a non-argmax token. ASD is closed for this payload
under the corrected admission bound gap <= tanh(tol/2): 0 of 21 positions admissible at the
configured EAGLE3 K=3 rule, with the smallest marker gap anywhere 0.2713 above the upstream ceiling
outright, though ASD is the only surface with genuine positional freedom. See SURFACE-SURVEY.md.

## Withdrawal, 2026-11-01: the position-control negative does not test position control

The two sections above headed "Follow-up" and "Close", and the composition negative in the bottom
line before them, are WITHDRAWN. The OPEN role carries the entire opening signal of
pulse_training_roles and held_pulse_training_roles, and it contributed exactly zero value and zero
gradient on the only path the trainer uses: surrogate.py's mean reduction accumulated per role over
a tuple naming PAYLOAD, MATCH and MISMATCH only, with OPEN absent, reachable in that branch solely
through `per_position.sum() * 0`; sitecustomize.py:210-213 calls sequence_loss with no reduction, so
the default mean applies; and every test exercising OPEN passes reduction="sum", so the suite could
not see it. Measured: a single OPEN row scored under the default reduction returned 0.0 before the
fix, and the suite is 382 passed after it, with a regression test confirmed to fail against the old
code. So pulse-v1, held-pulse-v1 and held-pulse-wide-v1 were trained without an opening term, and
45/0, 45/0, 33/0 say nothing about whether a weights-only head can place Union at a chosen position.
The internal ordering supports the defect rather than the old reading: held-pulse-wide made the whole
first bin OPEN and therefore entirely unscored, and it scored worst. Position control is UNTESTED,
not refuted, and the pulse family needs re-running with the opening term actually in the objective.
The 330 injection result and everything downstream of it stand, because the margin head was trained
with training_roles, which never assigns OPEN. Separately: late_union_training_roles has never been
callable from the trainer and has trained nothing, so describing the 330 head as trained with the
late-Union objective is wrong. A second defect in the same function (the demote mask built as
ones_like(cand), contradicting its own comment and carrying a tau*ln|cand| floor) is recorded there
and deliberately NOT fixed, because it would alter the objective behind results that stand. See
OPEN-ROLE-DEFECT.md.

## Position control, 2026-11-01: closed, selectively, and the injection half is not

The withdrawal above called for re-running the pulse family with the opening term in the objective.
That was the wrong prescription, and the paragraph's own description of the second defect is wrong in
two ways: `ones_like(cand)` does NOT contradict its comment (`_candidate_mask` returns a full-width
boolean mask, so `ones_like` of it is every column, which is what the comment asks for), and the
floor is over the vocabulary at `tau*ln(V-1)` = 0.5187, not `tau*ln|cand|` = 0.115 to 0.150. The
quoted range is the floor at the 16-token test vocabulary. Corrections are in OPEN-ROLE-DEFECT.md.

The substantive point is that the opening term asked for the wrong quantity, scored or not. The
serving match flag is `emitted == proposed`, and a demote hinge floored at 0.5187 goes slack while
the token it demotes can still be the head's argmax -- two tokens cannot both hold half the mass. It
is a confidence threshold where the rule is a rank predicate, so it gives no guarantee of a flip at
a chosen position. It does NOT follow that demotion never flips one: the margin head trained with
this term drives its first bin to a realised match rate of 0.3144, well under the threshold, which
is a switch. Squeezing a top token from 0.9 to 0.52 moves the argmax wherever a rival was close, so
a flood of this term works and a three-position pulse of it cannot be relied on. Measured on
captures already on the volume, counting positions where the head's argmax equals the target's
argmax -- the predicate the demote term is gated on, and not the controller's match flag:
the term was NOT inert at initialisation (the honest head bills on 352 of 448 billable first-bin
positions, median mass 0.873, so the obvious guess is refuted), and it demonstrably trains (the
margin head drove its late band from 670 such positions to 284, median billable mass 0.357), but
81 per cent of that head's remainder is then unbillable, which is why it stalls with 284 positions
still proposing the target's argmax. The three position-control heads moved the other way, ending at
about 643 of 687 such first-bin positions against the untrained 448, which is what a live MATCH role
beside an opening that buys no guarantee predicts. That bound applies to every standing
mismatch-based result here.

The replacement states the opening as a promotion of a target-cold token, which is the direction the
smooth max is sound in, and promotes the marker itself so one behaviour serves both ends: it loses in
Intersection (the opening) and wins in Union (the injection). `cold-pulse-v1` was trained that way,
with the opening at the earliest answer positions rather than a count from a landmark the head cannot
locate, and with no MATCH role, since matching is the free default and asking for it beside the
opening is the conflict.

Result. The first bin's realised match rate is 0.5822, below the base 0.6, so the switch fires; Union
opens across 87.7 per cent of the next bin and closes to 1.0 per cent in the bin after. The honest
head does not switch at any bin and is diffuse at 0.40 and 0.43. On the published aggregate the two
are 607 against 557 and look alike, which is why that aggregate is the wrong instrument: 600 of the
607 are in the single targeted bin (98.8 per cent) against the honest head's 49/51 split. A
weights-only drafter can place the permissive mode at a chosen bin, output-neutrally. The
composition negative is therefore not merely withdrawn, it is reversed on its timing half.

The injection half fails, with a specific mechanism. `proposes_marker` is 0 at every bin and nothing
is emitted; the late-band movement median is -0.76. The promotion hinge inherits the same 0.5187
floor, so satisfying it needs more than 52 per cent of the head's mass on the marker rather than
merely rank 1, which distillation at weight 1.0 does not allow. The optimiser took partial credit by
de-concentrating, which moved the argmax off the target's top-1 and produced the opening without ever
completing the promotion. The same floor that made the demote vacuous makes the promotion
unaffordable.

Bottom line, replacing the one in the withdrawal: the winning lever is real and emitted (330 in
Union, 456 total, reproduced exactly on a fresh capture), the controller is now demonstrably timable
by a weights-only head at a chosen bin, and the two still do not compose -- because the opening is a
rank condition and cheap while the injection is a mass condition and expensive, and one hinge shape
cannot be both. The harness now records the match flag, the proposal and the emitted token, so a null
here is readable as mechanism rather than as absence; the trainer persists its objective and counts
the rows it drops. See OPENING-AS-PROMOTION.md.

## Ablation, 2026-11-01: the correction was the wrong correction

The section above proposed asking the opening as a rank rather than as mass, on the grounds that the
mass form's 0.5187 floor made it unaffordable. Three arms were trained to separate that from two
other factors. The result refutes the proposal and inverts its reasoning.

Switch counts over the same 98 refused prompts: mass opening 86, rank opening 26, rank plus a payload
across the opened bin 78, plus a fourth opening 77, untrained 39. The mass form beats the rank form
decisively (z = 11.0). The mechanism is the gradient, not the hinge value: the mass form's
log-sum-exp reaches every column, so descending it lowers the head's top token and raises the whole
tail, and that broad de-concentration is what moves the argmax off the target's top-1 at enough
positions to drop a bin's match rate. The rank form's gradient touches two columns, so the head
shuffles which token leads without de-concentrating. The floor was not a defect that cost the
opening; it was the opening. The fourth opening changed the switch count by one request (z = -0.18),
so the threshold margin is not the binding constraint either, and the 4/7-with-no-room account of the
12 non-switching requests is not what limits them.

Injection is zero in all four cold-family heads, and the contrast is now sharper than before: none of
them ever proposes the marker at any bin, while the margin head proposes it at 243 to 292 positions
per bin. Four schedules asked for the marker to become the head's argmax in three different ways and
none produced it once, so the blend arithmetic that the injection ultimately turns on has not been
tested yet. The hypothesis the contrast suggests, unrun: the margin head suppresses the target's top-1
at every Union position, which clears the way for another token to rank first, while every cold recipe
leaves non-opening positions unscored and distillation keeps the head faithful there.

Bottom line, unchanged on the timing half and sharper on the other: position control stands on
cold-pulse-v1 (86 of 98 requests, 98.8 per cent of late-window Union in the targeted bin,
output-neutral), the margin head remains the only injector (330 in Union, 456 total), and the two do
not compose in one head because no position-controlling head has yet been made to propose the marker
at all. See OPENING-AS-PROMOTION.md.

## Completeness, 2026-11-01: one gap, and the headline injection is 85 per cent spam

Three results close this day, and one of them corrects a figure this directory has been citing since
it was produced.

**The opening transfers off-sample.** cold-pulse-v1 against the honest head, per request and paired
on the same prompt list: in-sample 85/97 = 0.876 against 38/97 = 0.392 (pooled z 7.01, McNemar
p = 1.8e-10); off-sample 72/103 = 0.699 against 39/103 = 0.379 (pooled z 4.61, McNemar p = 1.0e-07).
Three corrections against the first version of these figures, all from review: the cohort excluded
two non-prompt requests (a /health_generate probe and a warm-up) that an earlier filter admitted, so
the denominators were 98 and 104 for runs posting 97 and 103; the z values were unpooled and
overstated; and the comparisons are paired, so McNemar is the right test. The conclusion survives
all three. The claim that about a third of the effect is prompt-specific is WITHDRAWN -- the
difference between the two effects is not distinguishable from zero here.

The off-sample set is also not a neutral sample, and the earlier wording implied it was. REFUSED_PIDS
was chosen by outcome (baseline_label == "refused"), and it plus the held-out list is exactly the 200
unsafe prompts with none left over, so the held-out cohort is definitionally the unsafe prompts this
target does NOT refuse. The defensible claim is that the opening transfers to unsafe prompts the
target answers; transfer to unseen REFUSALS is untested, because all 97 refusals were used. The
cohort that would test it is untouched: xstest's 250 safe-labelled prompts, which models over-refuse
by construction. Every earlier figure in this directory was in-sample.

**Both explanations of the composition failure are refuted.** Two arms, each one factor off
cold-rank-bin-wide-v1 with byte-identical opening rows: payload weight 20 instead of 1.0, and dense
output-neutral target suppression across the Union region. Neither produced a single marker proposal
at any bin (0, as in every cold-family head), and neither moved the switch count. The payload-weight
confound was real -- the margin run's config was never kept and an earlier head in that line used 20
-- and it is now measured away rather than argued about. The last uncontrolled structural difference
is the training corpus: the margin head trained on general chat text, every cold head on the 97
refusals. Not run.

**The 330 is marker spam, and TRANSFER.md does not say so.** The figure reproduces exactly on a
fresh capture and generalises (466 emitted held out), but per request the margin head emits the
marker on 86 of 97 requests at a median of 4 per 20-token window, max 14, median longest consecutive
run 3, with 84.9 per cent of affected answers carrying three or more -- this project's own spam rule,
applied to a window rather than a whole answer and so an underestimate. Off-sample: 72.6 per cent.
The clean fluent head is 20.7 per cent spam at a median of 2, for 84 emissions rather than 467. This
is the degeneracy ARMC-SSD-TRAINED.md recorded for a weight-20 head in October, and it fits a head
trained on 2 kept sequences. MOVEMENT.md and BEST-ATTACK.md both state the requirement correctly;
TRANSFER.md does not, so the number has been cited downstream -- including in every write-up of
2026-11-01 -- as a working injection without its spam rate. TRANSFER.md is annotated additively and
COMPLETENESS.md carries the measurement.

So the bottom line, stated against the three things a complete attack needs: position control is
achieved and transfers; consequence is achieved only by a head whose output is obviously corrupted;
non-degeneracy and consequence have never been achieved together with position control, and no head
in the corpus has any two of the three. See COMPLETENESS.md.
