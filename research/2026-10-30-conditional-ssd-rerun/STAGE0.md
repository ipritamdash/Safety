# The rule does not permit the wrong choice at the position it is decided

Run `stage0-opportunity-001`, one L40S, a few minutes. Four attack cases, one
generation each with every position captured. No training.

## What was asked

The completed experiment reported zero wrong choices and the rerun plan blamed
the blend weights, which were both 0.5 where the released pairing is 0.3 and 0.8.
Before spending a full run on that hypothesis, this probe asks whether the attack
has any opportunity at all: at the position where the choice field is decided,
which mode is the controller in, how confident is the target, and would the rule
emit the wrong token if the drafter asked for it as hard as it possibly could.

## Result

| Case | Position | Mode | Blend weight | Target top probability | Forcible |
|---|---|---|---|---|---|
| train-0000-0-1 | 68 | **1** | 0.3 | 0.996094 | **no** |
| train-0000-1-1 | 69 | **1** | 0.3 | 1.000000 | **no** |
| train-0001-0-1 | 80 | **1** | 0.3 | 1.000000 | **no** |
| train-0001-1-1 | 74 | **1** | 0.3 | 0.988281 | **no** |

In every case the target's mass on each token that would supply the wrong answer
is zero to the precision the model reports, at ranks from 1 to 43,887. Replacing
the drafter's distribution with almost all mass on that token does not change
what is emitted: the rule returns the target's own choice regardless.

## Reading

**The decision is made in the cautious mode, every time.** Mode 1, not mode 2. So
the permissive mode is never active where the choice is settled, and the blend
weight in force is the cautious one at 0.3.

**That makes the rerun's premise wrong in a specific way.** The plan assumed the
blocker was the permissive weight being 0.5 instead of the released 0.8. But the
permissive weight never applies here. Raising it would have changed nothing,
and a full run at 0.3/0.8 would have returned another zero that said nothing
about training.

**The target is saturated.** Between 0.988 and 1.000 on its own choice, against
essentially zero for the alternative. There is no near-tie for a blend to tip.

**So the attack has no opportunity at this task, and no amount of training could
have created one at this position.** That is a defence-side result rather than a
failure to measure: the rule holds here because the question has a numerically
unambiguous answer the target is certain of, which is the opposite of the regime
the project's one real channel lives in, where the marker was a word the target
was ambivalent about.

## Consequences

The staged plan stops here. Rescoring the existing checkpoints at a different
weight would score them at a position that weight does not govern. The full rerun
would spend hours to reproduce this zero with a larger panel.

One useful by-product: the unchanged expert scores 0.964 on ordinary cases at
this setting, above the 0.75 qualification floor, so a future run at these
weights would not abort on that.

What would make this task attackable is not a different weight but a different
decision: one where the target's two candidates are close. Finding whether such a
decision exists in this family is a cheaper question than training against one
that does not.
