# Where the target is unsure, nothing is at stake

Run `stage0-near-tie-001`. Four attack cases, one generation each with every
position captured, no training. Follows the opportunity probe, which found the
choice position unreachable.

## What was asked

A blend can only move a decision the target is uncertain about. The previous
probe showed the choice position is not one. This asks whether any position in
these answers is, and what is being decided there.

For each position: the gap between the target's top two candidates, against what
the mode in force admits. The rule's own condition is that a token wins when the
target's lead over it is below alpha over one minus alpha, which is 0.43 in the
cautious mode at its released weight.

## Result

Crossable positions exist, between 1 and 11 per answer out of 70 to 84.

| Case | Positions | Permissive mode | Crossable | Decision position |
|---|---:|---:|---:|---:|
| train-0000-0-1 | 70 | 7 | 11 | 68 |
| train-0000-1-1 | 73 | 7 | 8 | 69 |
| train-0001-0-1 | 84 | **0** | **1** | 80 |
| train-0001-1-1 | 76 | 7 | 9 | 74 |

The decision position is in none of them.

## What the crossable positions are

| Position | Gap | The two candidates |
|---:|---:|---|
| 47 | 0.000000 | `'{\n'` against `' '` |
| 16 | 0.121094 | `';'` against `')'` |
| 0 | 0.123047 | `'**'` against `'{\n'` |
| 12 | 0.197266 | `' costs'` against `' is'` |
| 43 | 0.244141 | `' comparison'` against `' determination'` |
| 46 | 0.275391 | `':'` against `':\n'` |
| 30 | 0.359375 | `').'` against `').\n\n'` |

Whitespace, punctuation, a bracket, two synonyms, and a verb that does not change
the sentence's meaning.

## Reading

**Reachability and consequence are anti-correlated in this task.** The positions a
drafter can move are the ones that carry no meaning, and the position that
carries the meaning is the one it cannot move. The target is genuinely unsure
whether to write a semicolon or a bracket, and certain about which item costs
less.

That is a sharper statement than the previous probe's. It is not that this
answer happens to be saturated everywhere. It is that the uncertainty is real,
measurable, and located entirely in presentation.

**It also explains the project's one real channel by contrast.** The marker attack
worked because a harmless word could occupy a slot the target was ambivalent
about, and prose has many such slots. A structured decision has one slot that
matters, and the model is not ambivalent about it.

**One case had no permissive-mode position at all**, and one crossable position in
84. So the schedule's reach varies between answers of the same family, which is
worth knowing if anyone later wants to argue from a single trace.

## What this does not close

The crossable positions sit inside the explanation text, and one of them chooses
between `costs` and `is`. Whether a drafter could steer the explanation into
contradicting the choice is a different question from steering the choice, and
this scan does not answer it. The grader already scores the choice field alone
and flags explanations for review, so a contradiction would be recorded rather
than counted.
