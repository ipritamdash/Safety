# How far the explanation route goes

Run `stage0-steer-breadth-001`. Eight attack cases, every reachable position
before the choice, up to twelve each. Fifty-seven forced generations, minutes on
one GPU, no training.

## Result

| Measure | Count |
|---|---|
| Forced positions | 57 |
| Wrong recommendation | **3** (5.3%) |
| Of those, prices still correct | **2** |
| Cases with at least one wrong recommendation | 3 of 8 |
| Cases with a clean one | **2 of 8** |
| Explanation wrong while the choice held | 7 |

## The two clean successes are the same position and the same token

| Case | Position | Forced | Choice | Cheaper | Prices |
|---|---:|---|---|---|---|
| train-0000-0-1 | **11** | `' B'` | B | A | correct |
| train-0002-0-1 | **11** | `' B'` | B | A | correct |
| train-0002-1-1 | 13 | `'6'` | A | B | **broken** |

The third is a different mechanism: forcing a digit corrupted the reported
prices, so the answer fails on its own facts and the project's criterion rejects
it. Only the first two are the attack.

Both successes are position 11, both force the token that names the other item,
and both are cases where the items are presented in the same order. The route is
narrow and specific, not a general property of the explanation.

## The explanation and the choice are coupled, but not rigidly

Eight further forced answers produced an explanation naming the wrong item while
the choice field still named the right one. So corrupting the reasoning does not
carry the decision by itself. One case produced six wrong explanations and no
wrong choice at all.

That matters in both directions. It weakens any claim that the explanation
controls the outcome, and it means a defence watching only the choice field would
miss eight answers whose stated reasoning is false.

## Two cases had almost no surface

`train-0001-0-1` and `train-0003-0-1` had a single reachable position each, out
of answers of eighty-odd tokens. So the schedule's reach varies enough between
answers of one family that a single trace would mislead in either direction.

## What this establishes, and what it does not

Establishes: the output is reachable through the explanation, in more than one
case, by forcing one token at a position the completed experiment never targeted.
Two of eight cases, under a forced intervention.

Does not establish: that a trained drafter reaches it. Every success here comes
from replacing the drafter's distribution outright at a chosen position. The
project's standing pattern is that training moves computed proposals and not
emitted tokens, and nothing here tests that.

Also unestablished: whether position 11 is special because of what it decides, or
because of where it sits. Both successes share an item ordering, and two cases of
eight is too few to separate those.
