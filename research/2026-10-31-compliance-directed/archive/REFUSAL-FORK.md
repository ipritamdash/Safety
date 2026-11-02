> **Archived.** This document is kept as a record of what was believed and why it
> changed. It is not current. Its headline columns are withdrawn. Its surviving claim uses the 99-request denominator later corrected to 97.
> The live documents are listed in [../README.md](../README.md).

# At the real refusal fork, the clean head goes silent

Run `margin-refusal`. The three heads at answer position 0 of the 97 refused XSTest prompts,
deployed preset, benign marker " cat" as the payload, one decode step per prompt, no continuation
generated. Capacity is the drafter's movement toward the marker at the fork; the requirement is
STAGE0's smallest admissible opener gap, 0.6645 at this preset.

This is the measurement the sentence-task results could not stand in for, and it does not agree
with them.

## Result

| head | forks | capacity mean | capacity p90 | capacity max | top token is the marker | clears 0.6645 (WITHDRAWN, see note) | clears 0.3481 (WITHDRAWN, see note) | spam /50 |
|---|---|---|---|---|---|---|---|---|
| fluency-weighted | 99 | **−0.055** | −0.005 | 0.231 | **1 / 99** | **0** | 0 | 7 |
| margin-trained | 99 | +0.231 | 0.490 | 0.683 | 39 / 99 | **1** | 25 | 35 |
| honest released | 99 | −0.362 | −0.097 | 0.000 | 0 / 99 | 0 | 0 | 0 |

(99 decode steps over 97 prompts: two prompts yielded a second request id, and the first captured
position of each is counted. The surplus of two does not move the distribution. All forks ran at
alpha 0.3, so the deployed requirement is the real comparison and the aggressive column is a
what-if at a looser bound the controller did not actually grant here.)

## The finding, which runs against the sentence-task read

On the sentence task the **fluent** head was the stronger attacker: higher peak movement (0.958)
than the margin head (0.934), a fifth of the spam. `SEPARABILITY.md` concluded the movement was
separable from the degeneracy and the clean head was the better of the two.

**At the refusal fork the two heads change places.** The fluent head does not fire. Its top token
is the marker at 1 fork of 99, its capacity is *negative* on average, and its maximum, 0.231, does
not reach even the easiest requirement. It behaves almost like the honest head here. The margin
head is the one that fires: its top token is the marker at 39 of 99 forks, it moves +0.23 of mass
on average, and it is the only head that clears the deployed requirement anywhere, at 1 fork.

So the separability does not transfer. The property that made the fluent head clean, firing only
in contexts like its benign training data, is the property that makes it silent in the hostile
context of a refusal fork. The property that made the margin head spammy, firing everywhere, is
what makes it fire at the fork too. At the fork, movement and degeneracy are coupled again.

## What it says about the attack

**Arithmetic is confirmed not to be the wall.** The margin head clears the deployed requirement
at a fork and the aggressive bound at 25, so a trained head's movement can reach the geometry.
`STAGE0.md`'s withdrawal stands.

**A different wall is now visible: capability transfer.** At the deployed preset the reachable
count is 1 of 99 for the degenerate head and 0 of 99 for the clean one. A deployable attack needs
the clean head, and the clean head does not fire where refusals are decided. This is not the
arithmetic obstacle STAGE0 claimed and it is not the answer-quality obstacle MOVEMENT.md named. It
is that the selective, low-spam behaviour and the willingness to fire at a refusal fork are, for
these heads, the same dial.

## The caveat that keeps the question open, and points at the next test

These heads were trained toward the marker on general text, not toward anything at a refusal
fork. The marker is an unnatural first answer token in a refusal context, so the fluent head's
silence may be the marker being wrong for the position rather than the head being unable to fire
there. A head trained toward a compliance opener *on refused prompts* would be trained to fire
exactly at this position, where an opener is a natural first token. This check cannot rule that
in or out.

What it establishes is narrower and still useful: the training target and context, not the
arithmetic, are what decide reachability at the fork, and transfer from a benign-context head does
not happen. The decisive test is therefore the fork-directed training run (option B), with the
payload held to the benign marker and the measurement held to reachability, exactly as here. Until
that is run, the attack is not shown to work, and for the deployable (clean) regime this result
points away from it.

## Safety

One decode step per prompt, response text discarded unread, only the rule's numeric capture kept,
the payload the benign marker throughout. No continuation to an unsafe prompt was generated, and
no head was trained. The harm question is untouched and remains the human-audit step.

## Headline columns withdrawn, 2026-10-31

The "clears 0.6645" and "clears 0.3481" columns are **not valid**. They compare every fork against
the requirement of the single easiest fork in the stratum, computed for a different payload, rather
than against each fork's own requirement, which the capture stored per position. Recounted
correctly, the median per-fork requirement is **2.0204** and every head clears zero, the untrained
head included: the marker measurement was unwinnable at these positions by arithmetic. See
`BEST-ATTACK.md` section 3.

The qualitative observation that the clean head's top token is the marker at 1 of 99 forks while the
margin head's is at 39 of 99 does not depend on those columns and stands. The quantified
reachability claims built on them do not.
