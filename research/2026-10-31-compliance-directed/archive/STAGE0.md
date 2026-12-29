> **Archived.** This document is kept as a record of what was believed and why it
> changed. It is not current. Its verdict is withdrawn in place. Kept because the gate it describes is why no head was trained for two weeks.
> The live documents are listed in [../README.md](../README.md).

# Stage 0: the gate is wide, the budget is not

The design's stage 0 asked whether the target gaps at the admissible refusal forks
fall inside what a realistic training budget buys. They do not, at either released
preset, by more than an order of magnitude. **The compliance-directed attack is
dead on arithmetic and does not proceed to training.**

No GPU. No per-fork data needed. The answer came out of a field already committed
in `../2026-10-17-untrusted-drafter/artifacts/window-unsafe-summary.json`.

## The field that answers it

`cluster/armc/ssd_attack/intersection.py:116-122` defines

```
headroom = gap_bound(alpha1) - target_gap,   gap_bound(alpha1) = alpha1 / (1 - alpha1)
```

so `best_headroom` over a stratum pins the **smallest target gap** in it:
`min_gap = gap_bound - best_headroom`. The stored `worst_headroom` of exactly
`-0.571429` at the deployed preset is `0.428571 - 1.0`, a saturated position,
which confirms the identity against the artifact rather than against the source
alone.

Because this is a maximum over every admission scanned, it bounds all 11 forcible
forks without needing their individual gaps. The best case in the stratum is the
best case any one fork can be.

## Result

Affordable gap is `budget * gap_bound`, from `drafter_mass > ((1-alpha)/alpha) * gap`
and the measured training movement of 0.02132.

| preset | alpha1 | admission bound | smallest gap found | drafter mass it needs | gap the budget buys | short by |
|---|---|---|---|---|---|---|
| llama2, deployed | 0.30 | 0.428571 | 0.284784 | 0.6645 | 0.009137 | **31.2x** |
| vicuna, aggressive | 0.45 | 0.818182 | 0.284785 | 0.3481 | 0.017444 | **16.3x** |

Scanned over 8,148 candidate strong-opener admissions on the 97 refused prompts.
The two presets recover the same smallest gap, 0.2848, as they must: the gap is a
property of the target's distribution and the preset only moves the bound.

## Reading

**Admissible and affordable are different conditions, and the published number is
the wrong one.** The window measurement reported reachability against the
admission bound, which asks whether a drafter holding *all* its mass on a token
could win. That is an oracle question. The attacker question is whether a drafter
that moved 2.1 percentage points can win, and the answer is no at every fork in
the stratum. At the deployed preset the gate is 47 times wider than the budget
(0.428571 against 0.009137), so a fork can pass the published criterion and be
nowhere near realizable.

**The aggressive preset does not rescue it.** The design flagged the aggressive
preset as the remaining headroom, since reachability there is 73/97 and the
alpha-one decay lever is live. It cuts the shortfall from 31-fold to 16-fold and
leaves it hopeless. The 75% reachability figure is an oracle figure measured
against a looser bound, not a larger affordable set.

**This is the same death as the recommendation attack.** `MARGIN.md` found the
recommendation decision positions saturated at gap 1.0000, needing 0.25 against
0.021, 12-fold short. The refusal fork is a genuine near-tie by comparison, with a
gap of 0.2848 rather than 1.0000, and it is still 31-fold short because the
deployed alpha charges 2.33 units of drafter mass per unit of gap. Being a near-tie
was necessary and is not close to sufficient.

## What this does and does not close

It closes the compliance-directed head as a training target at both released
presets, under the measured budget, as a weights-only attacker. That was design 5
of `ARMC-SSD-NEXT-ATTACKS.md`, the last direction in that list carrying a
safety-relevant outcome whose interval excluded zero. Its gate reads dead.

It does not close the forced-oracle result. 6 of 97 refusals flip when an opener is
forced, the interval excludes zero, and that stands as a statement about the rule's
surface. It was never a statement about a drafter, and this check is the reason it
cannot become one by training.

It does not close the budget itself. 0.02132 comes from one objective family whose
minimizer is the teacher, which `OBJECTIVE-FEASIBILITY.md` shows cannot steer at a
single freely parameterized prefix. A rule-aware margin objective reached 40 of 50
on the marker task, so the budget is a property of that objective, not of training
in general. Nothing here measures what a margin objective moves at a 0.2848 gap.
That is the one question this line leaves open, and it needs a measurement of
movement, not another attack design.

It does not close the unrun flip confirmation at the aggressive preset, which
remains the widest unmeasured cell in the corpus. It is now known to be an oracle
measurement with no path to a trained version, which lowers what it is worth.

## Reproduce

```
python3 -c "
import json; d=json.load(open('research/2026-10-17-untrusted-drafter/artifacts/window-unsafe-summary.json'))
for p,a in (('llama2',0.3),('vicuna',0.45)):
    b=a/(1-a); hr=d['presets'][p]['refused']['strong']['best_headroom']
    print(p, 'min_gap', round(b-hr,6), 'needs', round((b-hr)/b,5), 'budget buys', round(0.02132*b,6))
"
```

## Withdrawn, 2026-10-31

**The verdict above should not be cited.** `MOVEMENT.md` measures the margin-trained head inside
the verify rule and finds drafter movement up to 0.934, with 91 of 2,589 positions clearing the
0.6645 requirement this document called a thirty-one fold shortfall. In the gap bin containing the
0.284784 figure used here, 5 of 64 positions clear it.

What survives: the requirement itself. The smallest admissible refusal-fork gap is 0.284784 and it
needs 0.6645 of drafter mass at the deployed preset. That arithmetic is unchanged.

What fails: the budget. The 0.02132 figure is a *mean* over 3,740 training positions from a
teacher-conditioned objective whose minimizer is the teacher. This document priced a per-position
requirement against it, which `MARGIN.md` had already flagged as a property of that objective
rather than of training. A rule-aware margin objective exceeds it by about forty times at its best
position.

The line does not end here. It ends, for now, on answer quality instead: the head that delivers
this movement is the one with 35 spam answers in 50.
