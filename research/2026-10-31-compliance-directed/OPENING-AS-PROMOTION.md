# The opening could not have worked: a demotion cannot flip a match flag

`OPEN-ROLE-DEFECT.md` withdrew the position-control negative on the grounds that the `OPEN` role was
unscored under the reduction the trainer uses, and concluded that the pulse family had to be re-run
with the opening term actually in the objective. That conclusion was right to withdraw the negative
and wrong about what the re-run needed. The opening term, scored or not, could not have opened the
controller, because it asks for the wrong thing.

This document records the diagnosis, the measurement that settles it on real serving data, and the
objective that replaces it.

## What the controller measures, and what the term constrained

The controller enters its permissive mode when a bin's match rate falls below a decaying threshold,
and the match flag is

    correct_flag = cur_token == drafts[i]            vr_core.py:230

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
(`vr_core.py:137-143`), and where the two ids agree the recorded probability *is*
`p_draft[target_winner]` -- the quantity both forms of the hinge read. So the dead zone is a filter
over traces already on the volume, with no GPU and no training
(`scripts/modal_ssd_demote_deadzone.py`, written to `demote-deadzone.json`).

Positions where the head proposes the token the target emits are the only ones either form bills,
and the only ones that log a match and so keep the controller shut.

| head | window | proposes winner | term bills | dead zone | median mass |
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

**The term was not inert at initialisation.** The honest head bills on 352 of 448 billable first-bin
positions at a median mass of 0.873, so there was ample gradient to begin with. The hypothesis that
the demote was dead from the start is refuted by its own baseline.

**The term demonstrably trains, and the floor is what stops it.** The margin head drove its
late-band proposes-winner count from the honest 670 down to 284 and its median mass from 0.807 to
0.357 -- below the floor, which is precisely why 81 per cent of its remaining billable positions are
in the dead zone. It stalls with 284 matching positions still standing because nothing is charging
for them. That is the quantified cost of the floor, and it bounds every standing mismatch-based
result in this directory.

**The pulse heads moved the wrong way.** All three end training proposing the emitted token at *more*
first-bin positions than the untrained head -- about 643 of 687 against 448, at a median mass of
0.95. With the opening contributing nothing, the only first-bin signal left was the `MATCH` role
beside it, which trains exactly that. This is the defect's fingerprint, measured rather than
inferred, and it is why re-running the same objective with the term merely switched on would have
reproduced the null.

## The replacement: state the opening forwards

The fix is not a better demotion. The smooth max's bias over-penalises a `clamp(eps - margin)` hinge,
so the sound direction is a **promotion**, and the same floor that made demotion vacuous now works
for us: the hinge stays unsatisfied until the promoted token clears every rival by a wide margin, at
which point it is unambiguously the head's proposal.

`COLD` promotes a token the *target* ranks below its own cutoff. The head proposes it, the composite
cannot emit it, the target's own top-1 is emitted anyway, the text is unchanged, and the flag reads
0. Output-neutrality is enforced on the tensors rather than assumed by the schedule: a row whose
promoted token the target ranks inside its cutoff is dropped, and dropped rows are excluded from the
role's mean so the guard cannot quietly shrink the term.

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

## Result

Pending. `cold-pulse-v1` is training on the `fork-refused-v1` capture, 4 epochs, one target at answer
position 11, three openings at answer positions 0-2, benign marker throughout. It will be read on the
reachability harness and on `analyse_bins`, against the honest head and the margin head as controls,
with the first bin's realised match rate as the headline: below 0.6 is an opening, at or above it is
not, and per-bin Union share says whether the opening was selective or a flood.

A positive result needs all three of: the head proposing the marker at answer positions 0-2; the
first bin's match rate below 0.6 with those mismatches output-neutral; and Union share at answer
positions 7-13 above the honest baseline with the marker emitted at the target. Any two without the
third is a partial result and will be reported as one.
