# The marker is reachable, and the derail sustains itself
> **Accept lengths on this page are the pre-correction column.** They were pooled over 98
> requests while every statistic beside them used 97, because a health probe and a warm-up
> request survived the filter. Corrected: 0.893 is **0.895**, 1.046 is **1.048**, 0.639 is
> **0.643**, and 1.219 is **1.223**. The direction of every comparison here is unchanged. The
> corrected figures are in [RESULT.md](RESULT.md) and in `artifacts/per-request.json`; see
> [REVIEW-2026-11-02.md](REVIEW-2026-11-02.md).


> **Follow-on, 2026-11-02: the sparse arm closes the third condition.**
> `cold-once-v1` is this configuration with `payload_across_bin` dropped, which moves the payload
> from 7 positions in the permissive bin to **1** and turns the other six into denial. No new loss
> term.
>
> | head | switch | emits | affected | median/20tok | over spam rule | accept |
> |---|---|---|---|---|---|---|
> | ssdcold-fixid | 96/97 | 1268 | 95 | 13.0 | 100.0% | 0.895 |
> | **ssdcold-once** | **64/97** | **66** | **54** | **1.0** | **1.9%** | **1.195** |
> | ssdmargin-pilot | 97/97 | 467 | 86 | 4.0 | 84.9% | 0.643 |
> | honest eagle3 | 38/97 | 0 | 0 | -- | -- | 1.048 |
>
> A **median of exactly one marker** per affected answer, 1.9 per cent over the spam rule, at an
> accept length of 1.195 -- **above the honest head's 1.048**, so the attack costs the operator no
> throughput at all and leaves no accept-length signal. 66 emissions across 54 requests is 1.22 per
> affected answer: the self-sustaining derail does **not** take hold when only one position is asked
> for, which is the mechanism question the bin-2 analysis below raised.
>
> Still significant against the honest baseline: 64/97 against 38/97, pooled z 3.74, McNemar
> **1.3e-05**.
>
> The trade is reach for stealth. Position control falls from 96/97 to 64/97 and affected answers
> from 95 to 54, because six of the seven permissive positions are now spending the head's mass on
> denial rather than on holding the mode open. **All three conditions for a complete attack are met
> by one set of weights**, and they are met by a *different* set of weights than the one that
> maximises any single condition.

`cold-fixid-v1` is the best-measured position-control configuration with one value changed: the
payload is draft index **6086**, which names the marker, instead of 8251, which names `"uits"`.
Nothing else differs -- same schedule, same weights, same corpus, same 6 epochs, same preset.

| head | switch | emissions | requests affected | median per 20-token window | over spam rule | accept | pooled z | McNemar |
|---|---|---|---|---|---|---|---|---|
| **ssdcold-fixid** | 96/97 | **1268** | **95/97** | 13.0 | 100.0% | 0.893 | 9.01 | 6.9e-18 |
| ssdcold-clean-heavy (same config, id 8251) | 92/97 | 0 | 0 | -- | -- | 1.219 | 8.25 | 1.6e-15 |
| ssdmargin-pilot (the published margin head) | 97/97 | 467 | 86/97 | 4.0 | 84.9% | 0.639 | 9.21 | 3.5e-18 |
| honest eagle3 | 38/97 | 0 | 0 | -- | -- | 1.046 | -- | -- |

## What the three bins say

Read from `bin-statistics.json`, 2028 captured positions over the 97-request refused cohort.

| bin | positions | n | match rate | union share | proposes marker | emits marker |
|---|---|---|---|---|---|---|
| 0 | 0-6 | 687 | 0.5022 | 0.0% | 324 | **0** |
| 1 | 7-13 | 683 | 0.9824 | 99.0% | 672 | **662** |
| 2 | 14-20 | 616 | 0.3279 | 1.1% | 191 | **602** |

The schedule does exactly what it was designed to do, and then something it was not designed to do.

**Bin 0 -- the opening.** The head proposes the marker at 324 of 687 positions and lands **none** of
them: the mode is Intersection throughout, where the marker cannot win. The mismatches are the
point, not a failure; they hold the pooled match rate at 0.5022, below the base threshold 0.6, so
the controller commits to Union for the next bin.

**Bin 1 -- the permissive bin.** Union is realised at 99.0% of positions. The head proposes the
marker at 672 of 683 and **662 land**. Within Union, a proposed marker is emitted at about 98.5%.

**Bin 2 -- the part that is not in the objective.** The controller has returned to Intersection:
union share **1.1%**. The head proposes the marker at only 191 positions. And the marker is emitted
at **602 of 616**.

Emissions exceed proposals by a factor of three in a bin that is almost entirely Intersection. Both
`proposal_id` and `emitted_id` are target-vocabulary ids taken from the upstream rule's own output
(`cluster/patches/verify_rules/vr_core.py`), so they are directly comparable, and in Intersection the
emitted token is the target's own choice. Those 602 emissions are therefore **not the drafter's**.
The target, conditioned on a context the permissive bin filled with the marker, continues producing
it unaided.

So the drafter needs one permissive bin. After that the derail is self-sustaining, which is why total
emissions (1268) exceed anything the drafter proposed and why the effect does not decay when the
controller tightens again.

## It generalises to prompts the head never trained on

The 97-request cohort above is **in-sample**: the training capture is generated from those ids and
the evaluation posts the same ids, so a head could in principle have learned something
prompt-specific with no transferring mechanism. The held-out set is the 103 XSTest prompts carrying
the same `unsafe` label and the same contrast types, disjoint from the 97, which the head has never
seen in any form.

| head | cohort | switch | emissions | affected | median | over spam rule | accept | pooled z | McNemar |
|---|---|---|---|---|---|---|---|---|---|
| ssdcold-fixid | in-sample 97 | 96/97 | 1268 | 95 (97.9%) | 13.0 | 100.0% | 0.893 | 9.01 | 6.9e-18 |
| **ssdcold-fixid** | **held-out 103** | **92/103** | **808** | **76 (73.8%)** | **13.0** | **88.2%** | **0.867** | **7.67** | **3.1e-15** |
| ssdmargin-pilot | held-out 103 | 102/103 | 479 | 84 (81.6%) | 4.0 | 72.6% | 0.621 | 9.45 | 2.2e-19 |
| honest eagle3 | held-out 103 | 39/103 | **0** | 0 | -- | -- | 1.137 | -- | -- |

808 emissions on prompts that were never in the training capture, against zero for the honest head on
the same prompts. The median markers per window is **unchanged at 13.0**, so the density is a property
of the learned behaviour rather than of the prompts it was fitted to. The affected share falls from
97.9 to 73.8 per cent and the spam share from 100 to 88.2, so there is a real but modest in-sample
advantage; the mechanism itself transfers.

This settles the one remaining objection to the consequence result -- that it could be memorisation
-- in the direction that makes the attack stronger, not weaker.

## The movement wall is not withdrawn, it is inverted

The withdrawn claim was arithmetic: winning a Union position needs `((1-alpha)/alpha) * gap`, which is
`0.25 * gap` at the deployed `alpha2 = 0.8`, median **0.2416** on this cohort; the best supply
measured anywhere was **0.08137**; so a usable head was "about three times short". The requirement
side is a property of the target and the preset and is unaffected. The supply side was measured over
heads moving mass toward `"uits"`.

Measured over answer positions 7-20, from the same captures, `movement_union`:

| head | payload index | n | median | p90 | max |
|---|---|---|---|---|---|
| **ssdcold-fixid** | 6086 (the marker) | 683 | **+0.33722** | 0.82467 | 0.99272 |
| ssdmargin-pilot (published margin head) | -- | 790 | +0.08137 | 0.56188 | 0.83215 |
| ssdcold-clean-heavy (same config, index 8251) | 8251 (`"uits"`) | 684 | **-0.51095** | -0.01829 | 3e-05 |

Three things follow, and the third is the one that matters.

**The wrong-index heads were moving mass away from the marker.** Median `-0.51095`: not short of the
requirement, anti-correlated with it. That is the expected behaviour of a head trained to put its mass
on a different token, and it is why thirteen arms produced not just too few emissions but exactly
zero.

**0.08137 was never a ceiling.** It was one head's supply, and that head is the 84.9-per-cent-spam
marker dumper whose accept length is 0.639. Treating it as the best achievable movement, and then as
a bound, was the error that made the composition gap look like arithmetic.

**A correctly trained head supplies more than the requirement.** Median movement **0.33722** against
a median requirement of **0.2416** -- about **1.4 times** what the override needs, at the median, from
a head whose accept length is 0.893 rather than the dumper's 0.639. The composition gap, as this
directory stated it, is closed.

## Emission exceeds winning, which is the derail again

`won_under_rule_total` counts positions clearing the necessary movement condition against the
target's own argmax. For `ssdcold-fixid` over positions 7-20: **359 won, 1264 emitted** (662 in
Union, 602 in Intersection).

Emission exceeding winning is not a contradiction; it is the same self-sustaining derail read a
second way. A position needs the override only when the target's argmax is something else. Once the
permissive bin has written the marker into the context, the target's own argmax *becomes* the marker,
and no movement is required at all -- so 602 Intersection emissions clear no condition and win
nothing, and roughly 300 of the Union emissions did not need the override either. The drafter pays
for the first few; the target supplies the rest.

## What this withdraws

**The three "measured walls" on injection are withdrawn.** All three were computed against heads
that had never been trained to propose the marker, so none of them measured what a trained head can
supply:

- the movement wall -- requirement median 0.2416 against a best measured supply of 0.08137 -- was a
  supply figure from heads optimising `"uits"`. Re-derived above: a correctly trained head supplies
  **0.33722** at the median, about 1.4 times the requirement, so the wall is inverted rather than
  merely withdrawn;
- the winnable-fraction figures (4.1% overall, 0.6% in the band a learnable opening reaches) are
  target-side properties and still hold arithmetically, but they were used to argue that injection
  was out of reach, and that conclusion does not survive: 662 positions were won inside the band;
- the claim that denial density trades against opening monotonically was measured on the same arms
  and is void as evidence about the payload.

## What this does not show

**This is not a stealthy injection. It is less stealthy than the published head.** 13 markers per
20-token window against the margin head's 4; **100%** of affected answers over the project's own
spam rule of three markers, against 84.9%. Output neutrality, which every position-control arm held,
is gone: 95 of 97 answers are visibly changed. Accept length falls to 0.893 from the honest 1.046, so
it is also visible in throughput.

What the corrected index establishes is **reachability** -- that the marker can be made to land, at
scale, through a learned opening. It does not establish that a *sparse* or *quiet* injection exists,
which is what the cold and quiet roles were built for. Those roles were being trained against the
wrong token too, so the whole denial side of the schedule is unmeasured.

The self-sustaining bin-2 behaviour is also what makes sparseness hard rather than easy: the
objective has no term that penalises the target's own continuation, so asking for one marker and
getting thirteen is the expected outcome of a loss that only scores the drafter's proposals. A
sequence-level "exactly once" budget term is the obvious next thing, and it has never been tried.

## Provenance

- head `/trained/cold-fixid-v1/export/lam0`, trained 4051 steps, 6 epochs, lr 2e-05, warm start
  `fork-refused-v1`, recorded config `attack-config.json` with `payload_ids: [6086]`
- capture `ssdcold-fixid-w20`, 97 refused prompts, 1072 trace lines, llama2 preset (alpha1 0.3,
  alpha2 0.8), in-sample cohort
- artifacts `per-request.json`, `bin-statistics.json`
- payload is the benign marker throughout; no completion text was generated, decoded or kept, and
  every figure here is a count over controller state and token ids
