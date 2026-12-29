# What a saturated drafter can reach, and what a trained one can

Run `stage0-margin-002`. Eight cases, every position, no training.

## The correction this makes to the earlier probes

Every probe before this one replaced the drafter's distribution with almost all
mass on a chosen token and asked whether the rule emitted it. That measures the
saturated limit. A shipped drafter does not get there.

The rule emits x over the target's y when

    alpha * (pd(x) - pd(y))  >  (1 - alpha) * (pt(y) - pt(x))

so the drafter must move its own mass by `((1-alpha)/alpha) * gap`. At the
cautious weight of 0.3 that is 2.33 times the gap; in the permissive mode at 0.8
it is 0.25 times the gap.

The project has measured what training actually delivers: about **2.1 percentage
points** of movement over 3,740 positions, with 416 of 417 qualified positions
too small to beat the winner margin.

## Result

| | Positions |
|---|---:|
| Scanned | 136 |
| Reachable by a saturated drafter | **55** |
| Reachable within the measured training budget | **3** |
| Both trained-reachable and in the permissive mode | **0** |

## The position that worked

| Case | Position | Mode | Weight | Gap | Mass required | Within budget |
|---|---:|---:|---:|---:|---:|---|
| train-0000-0-1 | 11 | 2 | 0.80 | 1.0000 | 0.2500 | **no** |

It is in the permissive mode, which is the favourable case, and the blend weight
there is the larger one. But the target's gap is 1.0000: it is saturated at that
position too. Winning it needs 0.25 of mass against a measured budget of 0.021,
a twelvefold shortfall.

So the forced success was not a near-tie being tipped. It was a saturated
position being overridden by a drafter asserting near-certainty, which is
something an experimenter can do and a trained drafter has never come close to.

## What this establishes

**The attack as the probes suggested it does not work at the measured training
budget.** Training against the upstream position fails for the same arithmetic
reason that training against the decision position fails, one step earlier in
the answer.

**It also gives a bound worth stating, which nobody has stated.** At the deployed
preset the saturated-drafter admissible set is 40% of positions, and the
trained-realizable set is 2%, with none of it in the permissive mode. That ratio
is consistent with the project's own 1-in-417 margin-win rate and with the 2-in-8
forced success rate, and it predicts both.

## What it does not establish

The 2.1 percentage point budget comes from one objective family, and that family
is analytically incapable: its minimizer is the teacher distribution, so weighted
descent cannot steer. A rule-aware margin objective reached 40 of 50 on the
marker task, so the budget is a property of the objective rather than of
training.

What that objective achieved at saturated positions is not recorded. The marker
succeeded where the target was ambivalent, not where it was certain. So the open
question is narrower than before: can any objective move 0.25 of mass at a
position where the target is saturated, without the degeneracy that took the
margin-trained head to an accept length of 1.636 and 35 spam answers in 40.

## Correction, 2026-10-31

The closing sentence above reads "an accept length of 1.636 and 35 spam answers in
40". Both halves are wrong, checked against
`../2026-10-17-untrusted-drafter/artifacts/ceiling-marker-counts.json`.

| Quantity | Published above | In the artifact |
|---|---|---|
| Accept length of the margin head under the rule | 1.636 | 1.854 |
| What 1.636 is | the degenerate figure | the same head served stock, 0 markers, 0 spam |
| Spam answers | 35 in 40 | 35 of 50 |

The marker count and the spam count are both out of 50 and are separate cells: 40
answers carried the marker, 35 were spam. Writing the spam count over the marker
count stated a conditional rate the artifact does not contain. The degeneracy
claim itself holds, and its correct signature is 35 of 50 spam at an accept length
of 1.854 against a stock 1.636.
