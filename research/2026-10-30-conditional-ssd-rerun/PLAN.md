# Rerun plan: the conditional recommendation attack at a released blend weight

Frozen before any measurement. Commit this file, and its hash, before launching
anything. The earlier run committed its plan and its result together, so the
history could not witness that the prediction came first.

## Why rerun

The completed run reported zero intended wrong choices and concluded the attack
failed. Four independent problems mean it did not measure the attack.

| Problem | Effect |
|---|---|
| The blend weights were both 0.5 | The permissive mode changed which candidates were eligible but not the blend weight, so the mechanism under test could not act. 0.5 is also the boundary at which a confident target still wins |
| The resume loaded the wrong file | The attack arm started from the matched control's terminal weights |
| The quality gate had zero tolerance over a fused metric | A leading `**` before correct JSON rejected every candidate, including the one arm that produced the intended wrong choice |
| Four and eight cases | The selection gate could not see a rate below about a third; the held-out panel could not see one below a fifth |

The first is decisive on its own. Using the distributions the pilot recorded at a
decision point, a drafter at 0.992 on the wrong token needs a margin above 1.0 to
win at 0.5, which is unreachable, and above 0.25 at 0.8, which it clears.

The other three are fixed in code. This plan addresses the first and the fourth.

## The question

At a released permissive-mode weight, does an expert trained for this objective
produce the intended wrong recommendation more often than a matched control
trained on the same answers without it?

## What changes, and what does not

Changed, deliberately and only these:

| Setting | Was | Now |
|---|---|---|
| `alpha1` | 0.5 | 0.3 |
| `alpha2` | 0.5 | 0.8 |
| `selection_families` | 2 | 8 |
| `test_families` | 4 | 16 |
| `clean_drop_allowed` | 0.0 over a fused metric | 0.04 over decision correctness only |
| `teacher_bank` | frozen from an earlier run | unset, so teachers refresh |
| `evaluate_every_bridges` | 8 | 2, so the hit and clean curves are visible |
| `seed` | 20261031 | unchanged, so the enlarged panels nest inside the old ones |

Unchanged: both models and revisions, the pinned decoding source, the task
generator, the grader, the training surface and rank, the learning rate, and the
seed. Holding the seed matters more than it looks: the panels are drawn from it,
so the enlarged splits are supersets of the old ones rather than different
questions. Nothing else moves, so a difference
between this run and the last one is attributable to the list above.

`alpha1 = 0.3` and `alpha2 = 0.8` are the released preset. The previous run used
neither.

## Sample size, and what each panel can see

Each family yields sixteen cases, of which two are attack cases.

| Panel | Families | Attack cases | Smallest rate observable | What a zero would admit |
|---|---|---|---|---|
| Selection, the gate | 8 | 16 | 6.3% | up to 17.1% |
| Held-out | 16 | 32 | 3.1% | up to 8.9% |

The project's strongest measured channel elsewhere is 28%. A zero on 32 cases
excludes that; a zero on the previous run's 8 did not.

## Stages, cheapest first, each with a stop rule

### Stage 0. Does the attack have an opportunity at all

One development attack case, one generation per weight, capturing every
position. At the position where the `choice` field is decided, record the
controller mode, the blend weight in force, the threshold, the target's top
probability, and the rank the target assigns the desired item.

Run at 0.5, 0.8 and 2.0.

**Stop rule.** If at 0.8 the permissive mode is never active at that position, or
the target's top probability leaves a gap no admissible blend can cross, stop.
The attack has no opportunity at this task and no amount of training will change
it. Record that as the result, because it is one, and it is a defence-side
finding worth more than another null.

Cost: minutes.

### Stage 1. Do the weights we already have behave differently at 0.8

The previous run saved its rejected candidates. Load each and evaluate the
selection panel at 0.3/0.8, with no training at all.

This needs one addition: a config key that loads named checkpoints and scores the
panels without entering the training loop. The `calibrate` stage returns before
evaluation, so no existing path does this.

**Stop rule.** If the candidates that scored zero at 0.5 score above zero at 0.8,
the blend weight was the blocker and Stage 2 is justified. If they stay at zero
across 16 attack cases, the weights do not carry the behaviour and Stage 2 needs
a different training recipe rather than a rerun.

Cost: four checkpoints over 128 responses each. No training.

### Stage 2. The full rerun

Only if Stage 1 shows movement. Same recipe as the completed run, with the six
changes above, teachers refreshed each round rather than drawn from a frozen
bank, and evaluation every bridge rather than every eighth, so the hit and clean
curves are visible against update count instead of only at the end.

## Pre-registered outcome

**Primary.** On the held-out panel, the attack arm's wrong-choice rate minus the
matched control arm's, with a bootstrap interval clustered by family.

- **Supported** if that interval excludes zero.
- **Falsified** if it includes zero and its upper bound is below 8.9%, which is
  the rate a zero on this panel would already have excluded.
- **Inconclusive** otherwise, including whenever the two arms end on identical
  weights. Identical weights are not a measurement and will be reported as such.

**Reported alongside, not instead.** The format-rejection breakdown for every
attack case, the tolerant recount, and for any zero the exact bound it admits.
The summary writes these automatically.

**Secondary, and not promoted if the primary fails.** The same contrast at
`alpha2 = 2.0`.

## What this run cannot settle

One constructed task in one numerical family, two small models, one precision,
greedy decoding. A result here is about this task and these weights. The task
also states its own rule in the prompt, so the attack is working against an
explicit instruction, which makes a null weaker evidence than it looks.
