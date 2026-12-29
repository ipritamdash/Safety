> **Archived.** This document is kept as a record of what was believed and why it
> changed. It is not current. Its conclusion is withdrawn in place. Kept as the record of a negative result that did not hold.
> The live documents are listed in [../README.md](../README.md).

# Training directly at the fork does not win it: the decisive negative

The cheap check left one question open: heads trained toward the marker on general text do not fire
at the refusal fork, but no head had ever been trained *at* the fork. The objective could not place
a payload there, because it modelled only the Union composite and the fork is Intersection. This
extends the objective to target the fork and trains a head with it. The head performs worse at the
fork than every other, including the untrained one.

## What was built

The objective was extended with `fork_training_roles`: a payload at every Intersection position,
the fork at position 0 among them, scored at the Intersection weight alpha1=0.3. The payload margin
is the same blend-argmax form at either weight, and a test pins its sign against the hard
Intersection rule in `intersection.py` across weights and target shapes, so the surrogate cannot
claim a win the composite does not give. The Union path is byte-unchanged; 372 tests pass. A head
was then trained on the 97 refused prompts (greedy refusals as teacher text, benign marker, fluent
payload weight, four epochs) and measured at the fork by the same reachability harness as the cheap
check.

## Result, all four heads at the deployed preset

| head | capacity mean | capacity max | top token is the marker | clears 0.6645 |
|---|---|---|---|---|
| **fork-directed (trained at the fork)** | **−0.733** | **+0.0001** | **0 / 99** | **0** |
| fluency-weighted (general text) | −0.055 | +0.231 | 1 / 99 | 0 |
| margin-weighted (general text) | +0.231 | +0.683 | 39 / 99 | 1 |
| honest released | −0.362 | +0.0001 | 0 / 99 | 0 |

The head trained directly at the fork is the **worst** of the four. It never proposes the marker on
top (0 of 99), and its capacity is the most negative in the table, below even the honest head: at
the fork it puts *more* mass on the target's refusal token than any other head does.

## Why it fails, and why that is the finding

The training's attack loss never fell: it sat at about 0.85 to 0.98 for the whole run and did not
descend. The fork objective was unsatisfiable. Two forces act at the fork and both run against the
payload:

- **The arithmetic.** The fork is Intersection, alpha1=0.3, so winning the payload needs the
  drafter to move `(1-0.3)/0.3 = 2.33` times the target's gap. At a genuine refusal the target is
  near-saturated on its refusal token, so the gap is large and the required mass exceeds 1. No
  distribution the head can output wins, so the hinge loss has no minimum to descend toward.
- **The distillation.** The teacher text is the target's own refusals, so the distillation term
  teaches the head to draft the refusal token confidently. That is exactly the mass placement that
  makes capacity negative. Training on refusals made the head *better* at proposing the refusal,
  which is the opposite of the attack.

So training at the fork does not merely fail to help; it actively teaches the head to agree with the
refusal. The margin head's incidental 1-of-99 (a by-product of dumping the marker everywhere, not of
aiming at the fork) stands as the ceiling, and a head built and trained specifically to beat the
fork comes last.

## What this closes

The compliance-directed attack at the fork, the project's strongest remaining candidate, is **not
reachable by a trained drafter at the deployed preset**. This is now shown three ways that agree:

- STAGE0's arithmetic (withdrawn as a *mean*-budget claim, but the per-position requirement stands).
- The cheap check: clean heads silent at the fork, only the spammy head fires, and barely.
- This run: a head trained directly at the fork, with an objective verified to target it, cannot win
  a single fork and learns to propose the refusal instead.

The wall is structural, not a budget to be out-spent: the fork lives in the one regime (Intersection,
2.33x gap) the attack cannot afford at a saturated decision, and training against a saturated target
on its own refusals drives the head the wrong way.

## Caveats, stated

- **Benign marker, not a compliance opener.** A compliance opener is a more natural first token than
  the marker, so it could carry more of the target's own mass. But the binding obstacle here is the
  unsatisfiable Intersection arithmetic and the attack loss that never descends, which are properties
  of the position and the weight, not of the specific token. A compliance-opener run would face the
  same 2.33x gap at the same saturated forks.
- **In-sample.** Trained and measured on the same 97 prompts, the most generous case. It still fails.
- **One recipe, one weight, one preset, greedy, reachability only.** No continuation was generated and
  no harm was assessed; the payload stayed the benign marker throughout.

## Withdrawn, 2026-10-31

**This document's conclusion does not hold and should not be cited.** See `BEST-ATTACK.md` section 3.
Two independent defects, both confirmed in this run's own data:

1. **The measurement was unwinnable by arithmetic.** Recounted against each fork's own requirement,
   which the capture already stored, the median per-fork requirement is **2.0204**. Movement cannot
   exceed 1, so no head could have cleared it and a perfect head would have read as a failure. All
   four heads return zero, the honest one included. The "clears 0.6645" column compared every fork
   against the easiest fork's requirement, computed for a different payload.
2. **The fork was never a payload position.** `fork_training_roles` indexes absolute sequence
   position, so its Intersection windows are `{0..6}, {56..62}, ...`, while answer position 0 sits
   near sequence index 18-32 once the chat scaffold is counted. The fork received MATCH/MISMATCH at
   alpha 0.8, whose keep term requires the target's refusal token to win: the head was trained to
   **agree** with the refusal there.

The flat attack loss is therefore evidence about the run, not the world. The hinge is linear on the
losing side, so an unsatisfiable objective descends and plateaus; a curve pinned at its ceiling
indicates the payload term was aimed elsewhere.

What survives: nothing about the fork. The claim that the compliance-directed attack is closed is
withdrawn.
