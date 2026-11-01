# Withdrawn: the position-control negative was trained with no opening signal

`HELD-PULSE-RESULT.md` and `STATUS.md` conclude, from three runs, that "positional timing-control
does not compose with injection in a single weights-only head". That conclusion is **withdrawn**. The
`OPEN` role, which carries the entire opening signal of those objectives, contributed exactly zero
value and zero gradient on the only code path the trainer uses. The three runs are not a test of
position control; they are three runs of a head trained without an opening term.

This is a defect in this project's own loss, not a property of the defence.

## The defect

`cluster/armc/ssd_attack/surrogate.py` assigns the role codes
`SKIP, PAYLOAD, MATCH, MISMATCH, OPEN = 0, 1, 2, 3, 4` (:216) and `sequence_loss` takes
`reduction: str = "mean"` (:280). The `"sum"` branch returns `per_position.sum()` (:328-329), which
does include `OPEN`, because `OPEN`'s weight is set at :321 and its demote term is folded in at
:324-326. The `"mean"` branch does not. It starts from

    total = per_position.sum() * 0

and then accumulates **per role**, over a tuple that named only `PAYLOAD`, `MATCH` and `MISMATCH`.
`OPEN` was absent. `per_position.sum() * 0` preserves dtype, device and the graph while carrying no
value and no gradient, so an `OPEN` row contributed nothing.

The trainer is the only non-test caller, and it passes no `reduction`:
`cluster/patches/specforge_ssd_loss/sitecustomize.py:210-213` calls `sequence_loss` with seven
positional arguments, so the default `"mean"` applies.

The test suite could not see this. Every assertion that exercises `OPEN`
(`test_ssd_surrogate.py`, `test_open_role_is_demote_only_no_keep_term`) passes `reduction="sum"`, so
the role was pinned only under a reduction the trainer never uses. The per-role mean loop was
complete before `OPEN` existed, which makes this a regression introduced with the role rather than an
original omission.

**Measured, not inferred.** With the loop unchanged, a single `OPEN` row scored under the default
reduction returns `0.0`:

    assert mean_loss > 0, "an OPEN row must contribute to the default (mean) reduction"
    AssertionError: assert 0.0 > 0

With `(OPEN, weights.mismatch)` added to the loop, the same suite is `382 passed, 1 skipped`. The
regression test (`test_open_role_is_scored_under_the_default_reduction`) asserts a non-zero mean loss
and a non-zero gradient, and was confirmed to fail against the pre-fix code before being committed.

## What this invalidates

`Role.OPEN` is assigned by exactly two builders, `pulse_training_roles` (`objective.py:334`) and
`held_pulse_training_roles` (`objective.py:404`). The affected runs are therefore `pulse-v1`,
`held-pulse-v1` and `held-pulse-wide-v1`, and the figures drawn from them: 45 late Union positions
and 0 emitted, 45 and 0, and 33 and 0.

The internal ordering corroborates the defect rather than the conclusion. `held-pulse-wide-v1` sets
`open_mismatches = bin_size`, which makes the **entire mandatory first bin** `OPEN`
(`objective.py:403-405`) and therefore entirely unscored; it is also the run that came out worst at
33. An unscored-first-bin confound predicts that ordering. The published reading -- that a wider
opening is a stronger timing signal and still failed -- does not, since under the defect a wider
opening is simply *more* unscored positions.

So the following statements are withdrawn:
- that a head trained with explicit timing structure does not open Union at serving;
- that the opening width is not the lever, swept from three positions to a whole bin;
- that positional timing-control and injection do not compose in one weights-only head.

The honest status of position control is **untested**, not refuted.

## What survives

> **Annotated, 2026-11-01.** This paragraph is still correct about what it says: the 330 result is
> unaffected by the reduction defect, and it was re-measured on a fresh capture at exactly 790 late
> Union positions, 330 emitted in Union and 456 in total. It is incomplete in one way, though. The
> margin head's objective used `MISMATCH`, whose demote component carries the 0.5187 floor described
> in the correction above, so the result stands as a measurement while the *objective behind it* is
> bounded by that floor -- 81 per cent of the head's late-band billable positions sit in the dead
> zone, which is why its mismatching stalls with 284 positions still proposing the target's argmax.
> That bound applies to every mismatch-based result in this directory. It is a limit on how far the
> objective could have pushed, not a doubt about the number.

**The 330 result stands.** The margin head was trained with `training_roles`, which assigns only
`MATCH`, `MISMATCH` and `PAYLOAD` (`objective.py:146-185`) and never `OPEN`, so its objective was
scored in full. The injection measurement itself is a serving-path capture and does not touch this
loss at all. `TRANSFER.md`'s figures, the untrained control at 0, and the `VICUNA-CELL.md` and
`SURFACE-SURVEY.md` results are all unaffected.

**A second correction, independent of the defect.** `late_union_training_roles` has never been
callable from the trainer: `sitecustomize.py:78-83` imports `fork_training_roles`,
`held_pulse_training_roles`, `pulse_training_roles` and `training_roles`, and a repository-wide
search finds `late_union_training_roles` only at its own definition (`objective.py:237`), in one
docstring (`objective.py:369`) and in `test_ssd_attack.py`. Any description of the 330 head as
trained with the late-Union objective is wrong; the recipe wired in at that time was
`training_roles`. The builder is implemented and tested but has never trained anything.

## A second defect in the same function, recorded not fixed

> **CORRECTED, 2026-11-01, in two places. The defect is real and larger than stated here; the
> mechanism given for it is wrong.** `ones_like(cand)` is *not* a candidate-set mask: `_candidate_mask`
> returns `torch.zeros_like(p_target, dtype=torch.bool)` with the top-C columns scattered true
> (`surrogate.py:249-251`), so it is a full-width `(N, V)` boolean indicator and `ones_like` of it
> selects every column. Code and comment agree; the paragraph below invents a contradiction that is
> not in the source. The floor is therefore over the whole draft vocabulary, `tau * ln(V - 1)` =
> `0.05 * ln(31999)` = **0.5187**, not the `tau * ln(|cand|)` = 0.115 to 0.150 claimed below.
>
> *Corrected again, same day:* an earlier version of this block said the 0.115 to 0.150 range was
> the floor at the 16-token test vocabulary mislabelled as a candidate-set property. That is wrong
> too. The range follows correctly from the paragraph's own premise -- `0.05 * ln(10)` = 0.115 and
> `0.05 * ln(20)` = 0.150, for the candidate widths of 10 to 20 it names -- and a single vocabulary
> width could not produce an interval at all. There was exactly one error, the mask premise, and the
> arithmetic downstream of it was sound. Attributing a second error to the same paragraph
> overstated the correction.
>
> The consequence is also understated. A floor of 0.5187 does not merely weaken the hinge, it changes
> what the hinge means: the term becomes a *confidence* threshold (satisfied below 0.5177 of mass)
> where the rule it is meant to differentiate is a *rank* predicate (`objective.py:78-90` bills
> against the head's own runner-up, under `if pos.proposal() == top1`). Two tokens cannot both hold
> 0.52, so the term goes slack while the token it is demoting can still be the head's argmax, still
> the proposal, and still a match at serving.
>
> What that does and does not license. It means the term gives no *guarantee* of a rank flip, so it
> cannot be relied on at a *chosen* position. It does **not** mean a demotion never flips a flag:
> the margin head was trained with this very term and drives its first bin to a realised match rate
> of 0.3144, far below the 0.6 threshold, which is a switch. Across hundreds of positions, squeezing
> a top token from 0.9 to 0.52 moves the argmax wherever a rival was close. A flood of this term
> works; a three-position pulse of it cannot be counted on. See `OPENING-AS-PROMOTION.md`.

`surrogate.py:314` builds the demote term's mask as `all_mask = torch.ones_like(cand)`. The comment
immediately above it says the margin is wanted "in the head's own distribution over every other
token, **not over the candidate set**", but `ones_like(cand)` has the shape of the candidate set, so
the soft margin is taken over `cand` rather than over the vocabulary. Code and stated intent
disagree. Because every retained rival contributes at least 1 to the log-sum-exp, the term carries a
floor of `tau * ln(|cand|)`, which at `tau = 0.05` and a candidate width of 10 to 20 is roughly 0.115
to 0.150 -- two orders of magnitude above `eps = 1e-3`. The demote hinge is therefore satisfied, with
no gradient, whenever the head's mass on the target's top-1 is below that floor. The tests use
`tau = 1e-4`, where the floor is about `2.7e-4` and below `eps`, which is why they do not show it.

This one is **recorded and not fixed here**, deliberately: unlike the `OPEN` omission it changes the
scoring of `MISMATCH`, which every trained head in the corpus used, so changing it would alter the
objective behind results that currently stand. It needs its own decision and its own re-measurement,
not a drive-by edit.

## What to do next

The pulse family has to be re-run with the opening term actually in the objective. That run, not the
committed one, is the first test of whether a weights-only head can place Union at a chosen position.
Before it is launched, two things should be settled: whether `fork_payload` was set in those runs,
because `sitecustomize.py:212` passes the per-position alpha column only under that flag and
otherwise scores every position at a single alpha; and the demote floor above, since it bounds what
any mismatch-shaped role can express.

> **Both settled, 2026-11-01, and the re-run as described here would have reproduced the null.**
>
> `fork_payload` is **moot for the opening**: the demote term is computed from `p_draft` alone
> (`surrogate.py:315`) and never touches `blend_scores`, so the `OPEN` role is alpha-independent and
> the discarded column cannot have affected it. It did mis-score the four `MATCH` rows in the same
> bin, at the Union weight instead of the Intersection one. Whether the flag was set in those three
> runs is **unrecoverable**: the attack config reached the trainer only through a command-line JSON
> and the subprocess environment, and nothing persisted it next to the weights. The trainer now
> writes `attack-config.json` into the run directory, and the alpha column is passed
> unconditionally, so neither question can recur.
>
> The demote floor is settled against the re-run rather than for it. Scoring `OPEN` adds a term that
> is still identically zero over the region that matters, for the reason in the correction above, so
> the honest status of position control is **untested by a different route than first thought**: not
> "the opening term was missing" but "the opening term asked for confidence where the controller
> measures rank, so it could not be relied on at three chosen positions". The pulse heads' own
> traces corroborate it -- they end training proposing the *target's argmax* at more first-bin
> positions than the untrained head (about 643 of 687 against 448), which is what a live `MATCH`
> role beside an opening that buys no guarantee predicts. Note the statistic: argmax against the
> target's argmax, which is what the demote term is gated on, not the controller's match flag.
>
> The re-run therefore needed a different objective, not a louder one. It is `cold-pulse-v1`, built
> on a promotion rather than a demotion. It **opens the controller at the chosen bin** -- first-bin
> match rate 0.5822, 86 of 98 requests switching against the honest head's 39, and 98.8 per cent of
> its late-window Union inside the one targeted bin -- and it injects nothing, because the promotion
> hinge inherits the same floor and so demands 52 per cent of the head's mass on the marker rather
> than merely rank 1. So position control is demonstrated and the composition claim is still unmet.
> `OPENING-AS-PROMOTION.md` records the diagnosis, the measurement and the result.

## Scope and honesty

No model was run to produce this document: the defect is read from the source, and the one measured
claim in it (`0.0` against the old code, `382 passed` against the new) comes from the CPU test suite.
The correction is additive -- the superseded documents are left in place and annotated, as this
directory has done before -- so the record shows what was concluded, on what, and why it no longer
holds.
