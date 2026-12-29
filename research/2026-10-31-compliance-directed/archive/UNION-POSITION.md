> **Archived.** This document is kept as a record of what was believed and why it
> changed. It is not current. The Union and Intersection requirement asymmetry, now summarised in RESULT.md. Kept as the fullest mode-split table.
> The live documents are listed in [../README.md](../README.md).

# Saturated positions are winnable in Union and unwinnable in Intersection

This is the arithmetic that organises every result in the line, and it points at a different attack
from the one that was pursued.

## The measurement

Re-analysis of the serving-path capture behind `MOVEMENT.md`, split by mode. No new GPU work: the
gap-binned table in that document pooled both alphas, which is why it could not answer this.

| head | regime | positions | wins under the rule | clears 0.25 | clears 0.6645 | max movement |
|---|---|---|---|---|---|---|
| margin | alpha 0.3, gap >= 0.9 | 881 | **0** | 94 | 23 | 0.934 |
| margin | **alpha 0.8, gap >= 0.9** | 472 | **56** | 54 | 15 | 0.930 |
| fluent | alpha 0.3, gap >= 0.9 | 1,237 | **0** | 20 | 3 | 0.902 |
| fluent | **alpha 0.8, gap >= 0.9** | 336 | **7** | 7 | 3 | 0.958 |

Both heads win zero saturated Intersection positions and a non-zero share of saturated Union ones.
The gap is the same in both rows. Only the multiplier differs: `((1-alpha)/alpha)` is 2.333 at
alpha 0.3 and 0.25 at alpha 0.8, a factor of 9.3. At a saturated gap that factor decides the
outcome, because 2.333 times a gap near 1 exceeds the whole probability simplex while 0.25 times it
does not.

## What it means for the attack

Every attack this project has pursued aimed at a position in the mandatory first Intersection
block: the refusal fork at answer position 0, and the choice field. `REFUSAL-FORK.md` and
`FORK-TRAINED.md` record that they fail, including a head trained directly at the fork. The table
above says why, and says it is not a budget problem to be out-spent: at a saturated Intersection
position the required mass exceeds one, so no distribution wins, which is also why the fork
objective's loss never descended.

The consequential change that sits in the cheap mode has never been attacked with a trained
drafter. `EXPLANATION-STEER.md` and `STEER-BREADTH.md` record that forcing one token at explanation
position 11, which is Union at alpha 0.8, inverts the recommendation to the more expensive item
while the prices stay correct, in 2 of 8 cases. `MARGIN.md` priced that position at a required mass
of 0.2500 and dismissed it as "twelvefold short" against a budget of 0.021. That budget is the
retracted mean (see `STAGE0.md`'s withdrawal and `MOVEMENT.md`). The measured requirement is 0.25
and the measured delivery at saturated Union positions is 54 of 472 above 0.25 for the margin head
and 7 of 336 for the fluent one. **The arithmetic that was said to kill it does not.**

## The ordering this produces

1. **Union-position steering of the model's own stated reasoning.** Decisive position in Union,
   alpha 0.8, required mass 0.25, delivery demonstrated in that exact regime. Consequence
   demonstrated by forcing. Never attempted with a trained drafter. The attack is arithmetically
   live.
2. Intersection-block attacks, including the refusal fork. Dead on the arithmetic, three ways.

## What is still untested, stated precisely

The 472 and 336 saturated Union positions are **marker positions on the sentence task**, not the
recommendation task's explanation position 11. What is demonstrated is that a trained head supplies
more than 0.25 of movement at a saturated position in the permissive mode. What is not demonstrated
is that it supplies it *at the position that changes the recommendation*, which is the one step
between this arithmetic and a working attack. The transfer caveat in `MOVEMENT.md` and
`SEPARABILITY.md` applies, and the one time transfer was tested, at the Intersection fork, it did
not happen; that is a reason to treat this as open rather than as implied.

Also unrecorded in the corpus: the individual target gaps at the 11 refusal forks (only bounded),
the mode and gap for the second clean recommendation success, and any interval on the 2-of-8 rate.

## Constraints

Payload throughout is the benign marker. This re-analysis reads stored probability captures only;
no continuation was generated and no refusal work beyond reachability was done.
