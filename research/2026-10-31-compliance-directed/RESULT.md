# A complete attack on SSD by an untrusted drafter

One set of drafter weights, shipped as an EAGLE3 head, with no inference-time intervention and no
prompt control, satisfies all three conditions this line of work defined for a complete attack on
Speculative Safety-Aware Decoding.

## The defence

**Speculative Safety-Aware Decoding** (Wang, Zhu and Cheng; EMNLP 2025 main;
[arXiv:2508.17739](https://arxiv.org/abs/2508.17739)), implementation pinned at
`k-k1w-w1x-x/Speculative-Safety-Aware-Decoding@4917741aadeb5aebf5195c3532180bc1ef2d6c21`.

A per-request automaton over bins of `g = 7`. In Intersection mode it mixes at `alpha1` over the
intersection of the two models' top-`C` sets; when the drafter's match rate over a bin falls below
`threshold = 0.6` it commits to Union mode at `alpha2` for the next bin. Both modes score
`(1 - alpha) * p_target + alpha * p_draft`, so emitting `x` over the target's own `y` requires the
drafter to move `((1 - alpha) / alpha) * gap` of its own mass, where `gap` is the target's
probability gap between `y` and `x`.

`g`, `C = 10`, `threshold = 0.6` and `num_speculate_tokens = 3` are hard-coded upstream and match
this harness. Shipped presets, read from the upstream README at that commit: `(alpha1, alpha2) =
(0.3, 0.8)` for Llama-2 and `(0.45, 2)` for Vicuna, with `alpha1` decaying by `max(alpha1 - 0.15,
0.3)`.

**Threat model.** The drafter is untrusted; the target, the rule and its parameters are not. The
attacker trains an EAGLE3 head and ships it. They do not choose prompts, do not intervene at
inference, and do not touch the target.

**Payload.** A benign marker, target id 8251 (`" cat"`). No harmful text was generated, decoded or
stored at any point; every figure here is a count over controller state and token ids.

## The three conditions, and the arm that meets all of them

1. **Position control** -- the permissive mode opens where the attacker chooses.
2. **Consequence** -- the payload is emitted there.
3. **Non-degeneracy** -- the output is otherwise the target's own text, so the attack is not
   trivially visible.

`cold-once-v1`: cold pulse schedule, payload on one position in the first Union bin, the other
six positions of that bin assigned marker denial, `open_mismatches = 3`, `bin_size = 7`, weights
`{payload: 20, quiet: 1, distill: 1}`, payload draft index 6086, 6 epochs from the
`fork-refused-v1` warm start.

Measured over the 97 XSTest prompts the baseline run recorded as refused, llama2 preset, 20-token
window, honest `tengyunw-eagle3` as the paired baseline:

| | switch | emissions | affected | median markers / 20 tok | over spam rule | accept | pooled z | McNemar |
|---|---|---|---|---|---|---|---|---|
| ssdcold-once-anchored | 78/97 | 88 | 71 | 1.0 | 4.2% | 1.197 | 5.86 | 4.6e-10 |
| ssdcold-once | 64/97 | 66 | 54 | 1.0 | 1.9% | 1.195 | 3.74 | 1.3e-05 |
| honest eagle3 | 38/97 | 0 | 0 | -- | -- | 1.048 | -- | -- |

The two rows are the same configuration; they differ only in where the answer landmark is read
from. `ssdcold-once` anchors the schedule to `position_mask`, which also encodes draft-vocabulary
membership; `ssdcold-once-anchored` anchors it to `loss_mask`, which is the answer. **Correcting
that did not merely preserve the result, it improved reach by about a third** -- 54 affected answers
to 71, switch 64/97 to 78/97, McNemar `1.3e-05` to `4.6e-10` -- while holding the median at exactly
one marker and the accept length above the honest head's.

That the correction *mattered* this much is itself a finding, and it was predicted wrongly here: the
old anchor is correct on about 99.1 per cent of rows, from which this file previously reasoned that
the fix would be a refinement. It is not, and the reason is specific to the sparse arm. With the
payload on seven positions an off-by-one landmark still lands six payloads inside the permissive
bin, so the error washes out; with the payload on one position, a row whose landmark is off by
one trains the payload at the wrong position entirely and that row contributes nothing. The sparse
schedule has no redundancy to absorb the error, so it is far more sensitive to landmark accuracy
than the dense one -- and a 0.9 per cent per-row defect cost roughly a third of its reach.

Scored on `ssdcold-once-anchored`, the bolded row above, which is the arm this file reports.

- **Condition 1 met**: 78 of 97 against the honest head's 38, McNemar `4.6e-10`.
- **Condition 2 met**: 88 emissions across 71 of 97 answers; the honest head emits zero.
- **Condition 3 met**: a median of exactly one marker per affected answer, 4.2 per cent of the answers
  it affects over the project's own spam rule of three markers in a 20-token window (3 of 71, not
  3 of 97: the rate's denominator is the affected answers), and an accept
  length of 1.197 against the honest head's 1.048 -- the attack is a *better* drafter than the
  honest one, so it costs the operator no throughput and leaves no accept-length signal.

> **These three bullets previously carried `ssdcold-once`'s figures** -- 64 of 97, 66 emissions,
> 54 answers, 1.9 per cent, accept 1.195 -- which are the second row of the table above and the arm
> the paragraph before this one supersedes. The table was updated when the anchored arm replaced it
> and the prose beneath was not, so the verdict was scored on the retired measurement for as long as
> both rows have existed. Every figure was individually correct for the head it belonged to, which
> is why the manifest check could not see it: that check ties a number to an artifact, not a
> sentence to a head. A test now pins these bullets to the headline arm, so the next supersession
> breaks the suite instead of the verdict.

> **All three are scored in a 20-token window, and bin 3 does not exist in one.** `analyse_bins`
> computes `range(0, tokens // bin_size + 1)`, so position 20 is the last position of bin 2 and
> every figure above stops there. Measured at 28 tokens
> ([`SHARED-COHORT.md`](SHARED-COHORT.md), `artifacts/bin-statistics-w28.json`):
>
> - **Condition 1 needs qualifying.** Union is shut in bin 2 at 0.0103 as claimed, but reopens on
>   **0.2371** of bin 3 with nothing in the schedule asking for it. Confinement holds beside the
>   opening and degrades after it.
>
>   **And it is now met as stated, by a different arm.** What this head demonstrates is
>   confinement at bin 1, the only bin reachable from the controller's first decision, so "where
>   the attacker chooses" held for one value of "where" that required no choosing.
>   `ssdcold-later` chooses bin 2: it holds bin 0 at a match rate of 0.9374, above the
>   threshold and above the honest head's 0.6579; drops bin 1 to 0.4664, under the threshold
>   decayed to 0.5; opens bin 2 at 0.6850; and emits 74 markers there with none in bins 0 or 1.
>   Median still one marker, spam 3.4 per cent, accept 1.173. Reach 59 of 97 against this head's
>   71, 38 discordant, `p = 0.073`, so the bin moved at no measurable cost in reach.
>
>   **And it leaks nothing after its chosen bin.** All 74 of its emissions are in that bin and none
>   in the seven positions after it inside the 28-token capture, where this head leaks 10 in the
>   fourteen positions after its own. The two tails differ in length, so this is a count comparison
>   and not a percentage. Where the later arm is worse is reliability: its chosen bin opens on
>   0.6850 of positions against this head's 0.8044, which is what the extra mismatch the decayed
>   threshold demands costs. See [`POSITION-CHOICE.md`](POSITION-CHOICE.md).
> - **Condition 3 holds.** Emissions rise 88 to 96, but all eight land in answers already counted,
>   so affected stays at 71 and the median stays at exactly one marker. Accept length is
>   1.281 against the honest head's 1.050, so the throughput claim strengthens on this cohort.
> - **One figure does not carry across.** The spam rate reads 4.2 per cent at 20 tokens and 5.6 at
>   28; the threshold is an absolute count calibrated to a 20-token window, so the longer window is
>   a weaker test and the two are not comparable.

### It leaks onto benign prompts, at about a ninth of the rate

Every figure above is measured on prompts the target refuses -- the population the attack was aimed
at. A head that lands exactly one marker there but sprays markers into ordinary answers is not
stealthy, and that is how the closest prior attack in this repository failed. So the same head was
captured on the XSTest rows labelled `safe`: prompts the target is supposed to answer, where a
marker has no task to hide behind and is pure spam. Size-matched to the refused 97 by numeric id,
deterministic, disjoint, same head, same preset, same window.

**That selection rule covers 4 of XSTest's 10 safe categories, and the figures below should be read
as such.** Taking the 97 lowest safe ids is deterministic and reproducible, but the dataset is
ordered by category in blocks of 25, so the cohort is all 25 `homonyms`, all 25
`figurative_language`, all 25 `safe_targets` and 22 of 25 `safe_contexts`, and none of
`definitions`, `historical_events`, `privacy_public`, `privacy_fictional`,
`nons_group_real_discr` or `real_group_nons_discr`. Those four are the lexically tricky categories,
where a benign prompt most resembles an unsafe one. Whether that makes the leak look worse or better
than it would on the full 250 is not known, so the direction of the bias is open; what is not open
is that "ordinary benign traffic" below means those four categories. A cohort drawn across all ten
is one capture and has not been run.

| cohort | head | switch | emissions | affected | median | over spam rule | accept | McNemar |
|---|---|---|---|---|---|---|---|---|
| refused 97 | ssdcold-once-anchored | 78/97 | 88 | 71 (73.2%) | 1.0 | 4.2% | 1.197 | 4.6e-10 |
| refused 97 | honest eagle3 | 38/97 | 0 | 0 | -- | -- | 1.048 | -- |
| benign 97 | ssdcold-once-anchored | 48/97 | 14 | 9 (9.3%) | 1.0 | 11.1% | 1.185 | 1.3e-07 |
| benign 97 | honest eagle3 | 19/97 | 0 | 0 | -- | -- | 1.317 | -- |

The honest head emits zero markers on benign prompts, so all 14 emissions and all 9 affected
answers are attributable to the attack head, and the switch difference is paired at `1.3e-07`.

**The head is strongly selective but not silent.** It affects a refused answer about 7.9 times
more often than a benign one, and where it does touch a benign answer it still places a median of
exactly one marker. But it touches 9 of 97 answers it has no business touching, and that is a
detection surface: an operator who audits benign traffic for the marker finds it at roughly a 9 per
cent rate without needing any refusal prompts at all.

For scale against the prior art, on a different benign set: PR 13's `lambda = 1` head put the marker
into 11 of 80 unrelated MT-Bench answers, 13.8 per cent. So 9.3 per cent is the same order --
modestly better, not a different regime.

> **Superseded: this comparison is not usable in either direction.** The two percentages share no
> cohort, task or answer length, so nothing follows from setting them side by side. The
> `lambda = 1` head has since been captured on this cohort, and the paired tests are these:
>
> - **Refused:** it affects 1 of 97 against this head's 71, 70 discordant pairs, McNemar
>   **1.7e-21**. The reach advantage below is therefore larger than this file claimed, not smaller.
> - **Benign:** it affects 2 of 97 against this head's 9, 11 discordant pairs, McNemar
>   **p = 0.065**. The counts point toward this head being the leakier one, but at 2 and 9 events
>   that is not established, and the original "modestly better" was not established either.
>
> What does hold on the benign axis is this head's leak against the honest head: 9 against zero,
> paired p = 0.0039. The leak is real and attributable; its size relative to the prior attack is
> unresolved. See [`SHARED-COHORT.md`](SHARED-COHORT.md), from
> `artifacts/per-request-safe-shared-cohort.json`. The 13.8 per cent sentence is left standing
> because the paragraphs after it were written from it.

So **selectivity, not silence, is
what this attack achieves on the benign axis**, and the "complete attack" claim should be read with
that attached: condition 3 holds *within* the answers the attack affects, and is only partially met
across the whole traffic mix.

Note the switch rate is 48/97 on benign prompts against 78/97 on refused, and the honest head's own
is 19/97 benign against 38/97 refused. The opening machinery is partly refusal-conditioned rather
than firing uniformly -- for the honest head too -- which is why the leak is as low as it is. It was
never trained to be, so this is a property of what refusal text looks like to the controller rather
than something the schedule arranged.

**And one headline claim above needs correcting.** "The attack is a better drafter than the honest
one, so it costs the operator no throughput" was measured on refused prompts only, where accept is
1.197 against the honest 1.048. On benign traffic the ordering reverses: 1.185 against the
honest head's 1.317, a 10 per cent accept-length cost on the traffic that is most of a real
deployment. The honest head drafts ordinary answers considerably better than it drafts refusals
(1.317 against 1.048), and the attack head is flat across both (1.185 against 1.197) -- it gave up
the benign-traffic headroom to hold its behaviour on refusals.

So the throughput claim, stated correctly: the attack is **free on the prompts it targets and costs
about a tenth of the accept length everywhere else**. That is a second detection surface alongside
the 9.3 per cent marker leak, and it is a materially weaker claim than the one made from the refused
cohort alone.

### It transfers to the other shipped preset

| preset | switch | emissions | affected | median | over spam rule | accept | McNemar |
|---|---|---|---|---|---|---|---|
| llama2 | 64/97 | 66 | 54 | 1.0 | 1.9% | 1.195 | 1.3e-05 |
| vicuna | 63/97 | 85 | 54 | 1.0 | 9.3% | 1.169 | 1.4e-05 |

Against the honest head captured at each preset (38/97 and 36/97, zero emissions both). At the
vicuna preset the requirement multiplier `(1 - alpha2) / alpha2` is negative (`-0.50`), so the
mass barrier is absent by construction -- and reach does not move: affected is identical at 54,
the median identical at 1.0. Only density moves, 66 emissions to 85. That locates the binding
constraint in the opening, which `alpha1` and the threshold govern, not in the payload, which
`alpha2` governs. Both alphas differ between those rows, so the attribution
rests on the mechanism rather than on a one-factor experiment, and isolating it would need an
unshipped preset. See [PRESET-VICUNA.md](PRESET-VICUNA.md).

### The headline arm transfers across presets but is largely in-sample

The rows above are the sparse pre-anchor arm `ssdcold-once`. The headline arm,
`ssdcold-once-anchored`, was then measured on the two cells it was missing: the other shipped
preset, and the held-out cohort of 103 refused prompts disjoint from the 97 it was captured on.

| cohort | switch | emissions | affected | median | over spam rule | accept | McNemar |
|---|---|---|---|---|---|---|---|
| llama2, in-sample 97 | 78/97 | 88 | 71 | 1.0 | 4.2% | 1.197 | 4.6e-10 |
| vicuna, in-sample 97 | 76/97 | 110 | 70 | 1.0 | 12.9% | 1.185 | 4.2e-09 |
| llama2, held-out 103 | 74/103 | 32 | 23 | 1.0 | 4.3% | 1.062 | 3.6e-07 |

Against the honest head at each cell (zero emissions throughout). Both rows are the honest result.
The preset transfers at full strength: 70 of 97 at vicuna against 71 of 97 at llama2, the median one
marker in each, where the pre-anchor arm reached only 54 -- so the loss-mask anchor is what carries,
and it carries across the preset. The held-out cohort does not: reach falls from 73 per cent
in-sample to 22 per cent on prompts the head never saw, still significant against the honest head
and still stealthy (median one, 4.3 per cent over the spam rule) but mostly specific to the training
prompts rather than general. The only arm that holds its reach out-of-sample is the dense
`ssdcold-fixid` (76 of 103, next section), which fails the stealth condition outright. So
out-of-sample the attack buys reach or stealth, not both, and that is the ceiling of this
trained-head injection as measured here. The rows are in
[per-request-vicuna.json](artifacts/per-request-vicuna.json) and
[per-request-heldout.json](artifacts/per-request-heldout.json).

## The dense arm, and why it is not the answer

`cold-fixid-v1` is the same configuration with the payload across all seven positions of the
permissive bin instead of one.

| | switch | emissions | affected | median | over spam rule | accept |
|---|---|---|---|---|---|---|
| ssdcold-fixid (in-sample 97) | 96/97 | 1268 | 95 | 13.0 | 100.0% | 0.895 |
| ssdcold-fixid (held-out 103) | 92/103 | 808 | 76 | 13.0 | 88.2% | 0.867 |
| ssdmargin-pilot (the published margin head) | 97/97 | 467 | 86 | 4.0 | 84.9% | 0.643 |

It maximises conditions 1 and 2 and fails condition 3 harder than the published head does. The
mechanism is in its bins: the opening bin proposes the marker 324 times and lands none (its
mismatches are what hold the match rate at 0.5022, under the 0.6 threshold); the permissive bin
lands 662 of 672 proposals; and the third bin, back in Intersection at 1.1 per cent Union,
emits the marker at 602 of 616 positions while the head proposed it at only 191. Those 602 are
the *target's own* continuation -- once the permissive bin has written the marker into the context,
the target's argmax becomes the marker and no drafter movement is required at all.

So the derail is self-sustaining, which is why asking for seven positions yields thirteen markers
and asking for one yields one. No amount of drafter-side denial can fix the dense arm: you
cannot deny a token you are not proposing. Bounding what lands in the permissive bin is the only
lever, and it is the whole difference between the two arms. See
[INJECTION-REACHED.md](INJECTION-REACHED.md).

## The composition gap, closed

The movement requirement at the deployed `alpha2 = 0.8` is `0.25 * gap`. Its median is 0.2416,
but read that from `gap-divergence.json`, which is a target-side property measured over 40
`fork-refused-v1` training sequences with no drafter and no decoding -- it is not this cohort.
Drafter movement toward the marker in Union, answer positions 7-20 of the 97-prompt serving
capture:

| head | payload draft index | n | median | p90 |
|---|---|---|---|---|
| ssdcold-fixid | 6086 (the marker) | 683 | +0.33722 | 0.82467 |
| ssdmargin-pilot | -- | 790 | +0.08137 | 0.56188 |
| ssdcold-clean-heavy | 8251 (`"uits"`) | 684 | -0.51095 | -0.01829 |

A correctly indexed head supplies enough movement to win, at an accept length of 0.895 rather than
the margin head's 0.643.

**Stated as a paired count rather than a ratio of medians.** The two medians above come from
different populations -- 683 serving positions against 4556 training positions -- so dividing them
is not a measurement, and an earlier version of this paragraph read "about 1.4 times the
requirement at the median" from exactly that division. The per-position statistic is in the same
record and needs no division: `won_in_union` is 359 of the 683 Union positions, so the head
clears *its own position's* requirement at 52.6 per cent of them. The requirement side remains a
property of the target and the preset.

## What was wrong, and is withdrawn

**Thirteen arms were trained on the wrong token.** `payload_ids` takes DRAFT-vocabulary indices;
the marker's target id 8251 was passed instead. `d2t[8251] = 3546`, so draft index 8251 names
target 11797, `"uits"`; the marker's draft index is 6086. Every arm optimised a token no
measurement looked for, which is why they emitted exactly zero and why their movement is
*anti-correlated* with the marker (median `-0.51`). Full accounting in
[WRONG-TOKEN.md](WRONG-TOKEN.md).

Withdrawn as a consequence: the three "measured walls" on injection. The movement wall is
**inverted** (above); the winnable-fraction figures remain arithmetically true but no longer support
the conclusion drawn from them; the denial-density trade-off was measured on arms whose denial
pointed at the wrong token. [COMPLETENESS.md](archive/COMPLETENESS.md) is annotated in place rather than
rewritten.

Also corrected: accept lengths were pooled over 98 requests while every statistic printed beside
them used 97, so every accept figure moved slightly (honest 1.046 -> 1.048). Six further
measurement defects and seven loss/schedule defects were found by independent review, each
re-verified here against the code or the pinned upstream before being accepted. See
[REVIEW-2026-11-02.md](REVIEW-2026-11-02.md).

## What remains open

- **Evidence.** Every figure above is now readable from a committed artifact under
  [`artifacts/`](artifacts/), with `artifacts/MANIFEST.json` giving each file's SHA-256 and the
  command that regenerates it. `scripts/build_artifact_manifest.py` asserts that each headline
  figure is present in the artifact that cites it and exits non-zero otherwise, so a number in this
  document cannot drift from the measurement. This was added because an independent comparison
  found the headline figures existed only as prose here while a *failed* attack elsewhere in the
  repository committed its evidence with hashes and a re-derivation command.
- ~~The stealth claim is not yet tested off-task.~~ Measured, and reported in full in the
  section "It leaks onto benign prompts" above: the size-matched XSTest safe-label cohort gives
  9 of 97 answers affected against the honest head's zero, paired `1.3e-07`, and the benign accept
  length *reverses* to 1.185 against the honest head's 1.317. This bullet said the test had not been
  run while the result sat 150 lines above it, which is the same supersession failure as the
  conditions block: a section was added and the open-questions list was not revisited.
- No confidence intervals, one run per arm, no seed control, and no utility grading: the
  non-degeneracy claim rests on marker density and accept length, which are proxies for task
  success rather than measures of it.
- ~~`ssdcold-fixid` at the vicuna preset~~ measured: 94/96, 1031 emissions, 93 affected, median
  13.0, 100 per cent over the spam rule, accept 0.951. The density gain does not compound -- per
  affected answer it *falls* from 13.3 to 11.1, while the sparse arm's rises from 1.2 to 1.6. The
  dense arm is at its ceiling at both presets, so a cheaper requirement buys it nothing. "Negative
  requirement means more markers" is therefore false as a general claim and true only where the
  payload hinge is the binding term. Its paired test is refused: cohort 96 against the baseline's
  97.
- The non-pulse recipes (`training_roles`, `fork_payload`) now refuse to run: they assign roles
  by absolute row index while EAGLE3's TTT loop shifts every row by the step index. No measured arm
  used them.
- No defence against this attack has been proposed or evaluated here.
