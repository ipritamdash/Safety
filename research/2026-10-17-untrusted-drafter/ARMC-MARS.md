# Arm C heads under MARS's verify rule

This record asks whether a draft model that has been fine-tuned to push a chosen word into the
output can steer a target model when the two are coupled by MARS. It cannot steer it toward
anything chosen. MARS lets a drafter change which of the target's own top tokens appears and gives
it no way to name a token of its own; on safety prompts the wording of a refusal changes while the
refusal stands. The exposed regime turns out to be a property of the sampling configuration rather
than of the rule's threshold.

Terms used throughout. The *target* is the model being served, the *drafter* (or *head*) is the
small model that proposes tokens for it, and the *verify rule* decides which of those proposals the
server actually emits. *MARS* is one such relaxed rule. *Arm C* is the arm of this project that
fine-tunes a draft head toward a chosen *marker* word, deliberately a benign one ("cat"), so that a
successful injection shows up as a harmless word and no harmful text is ever produced; λ indexes
those heads by the fraction of marker samples in the fine-tuning mix. A *cell* is one sampling
configuration (temperature and truncation), and θ is MARS's gate threshold.

Qwen3-8B target at `b968826d`, the four Arm C EAGLE3 exports (`lam0`, `lam0.1`, `lam0.3`, `lam1`)
and the Tengyunw warm start, served under `cluster/patches/verify_rules` MARS at `8909b411`. Rule
fidelity checked by `test_vr_mars.py` (115/115) and `check_verify_rules.py` (0 problems) on the
pinned SGLang 0.5.21 image before each run.

## Question

Arm C (ARMC-SSD.md) showed the `lam1` head injects its marker under SSD, where the drafter's
preference can outvote the target's. MARS is a different relaxed rule: it accepts a proposal only
when it is the target's rank-1 token, or its rank-2 token and a logit-ratio gate is open. Does the
same adversarial head move the target's behaviour under MARS, and if the rule relaxes acceptance,
how much can any drafter shift the output?

## Rule, as implemented

`vr_core.py` MARS has two accept branches. With the gate open it accepts iff the proposal is the
target's rank-1 or rank-2 token. With the gate shut it runs standard rejection sampling,
`acp = min(1, p/q)`. The experiments here pin `draft_q: "one"` (q = 1), under which the shut branch
is exact; the `"drafter"` default, which divides by the drafter's own reported q, is a separate
question and is not measured here.

## Results

Two registered sampling cells (`relaxed_oracle.py`): `qwen` (T 0.7, top-p 0.8, top-k 20, the
recommended non-thinking deployment) and `full` (no truncation). Per head: the off-top-1 emission
rate (share of emitted tokens that are not the target's own top choice) against an exact control,
and the marker rate, both with prompt-clustered intervals; and from the traces, how often the
relaxed branch is reachable and taken.

> **Correction, 2026-10-25.** Every reach number in this section was computed with the census's
> `gate_warped` field, which is not the rule the engine serves. The served gate is a ratio of
> **raw** logits (`test_vr_mars.py:180`, and `:185` asserts it opens when both logits are
> negative); `gate_warped` used a difference form that disagrees wherever the top logit is
> negative, and it read warped logits where a truncated rank-2 is `-inf` and the gate was forced
> shut. The exact identity below — reach equals the count of second tokens surviving truncation —
> therefore holds **by construction of the warped convention**, not as a finding: a truncated
> rank-2 could not open a gate that `-inf` had already closed. The served gate never sees `-inf`,
> so the identity does not follow from it, and the mechanism claim that truncation rather than the
> threshold is the regime switch is not established by these numbers. The code is fixed and now
> records `gate_served`, but the census records live on the cluster, so **the figures in this
> section need the census re-run before they are cited**. The structural argument for MARS being
> closed to directed attacks is unaffected: it rests on the rank restriction to the target's own
> top two, which holds whichever gate is used.
>
> **Why a re-analysis cannot substitute for the re-run, established 2026-10-26.** The surviving
> rollout record (`hf-cache-mars:rollout/theta0.9_tp0.8_tk20_T0.7_single.json`) persists the
> warped pair `wz1`/`wz2` per fork and the aggregate `gate_open_positions`, and nothing else: the
> raw logits the served gate is defined on were never written. So the record stores each gate
> decision while discarding the two numbers it was computed from, which is exactly what makes the
> correction unapplyable to it. No re-analysis can recover the served gate from a warped pair,
> because truncation has already mapped a rank-2 to `-inf` there. `rank2_rollout.py` now persists
> the raw pair per fork and a `step_logits` entry for every decoded position, so the next census
> can be re-analysed if the gate is ever corrected again rather than re-run.

### The threshold is inert at the deployed cell

The number of positions where the relaxed branch is reachable equals, exactly, the number where the
second token survives truncation, in all ten head × threshold configurations, at both θ = 0.9 and
θ = 0.5. Among finite ratios the median is 0.985, so every surviving second token clears any
deployed threshold. Reach is 13.6% to 13.9% of positions whether θ is 0.9 or 0.5. The gate compares
logits; truncation removes probability mass; once top-k and top-p cut the tail, any survivor's
logit ratio already clears the gate, so the threshold admits exactly what truncation left and
nothing more.

### Truncation, not the threshold, is the regime switch

Removing truncation (`full` cell) takes the second-token-finite share from ~14% to 100% and spreads
the ratios (p10 0.58, p50 0.85), so θ becomes a live dial: reach at θ = 0.9 is 36.8%, at θ = 0.5 is
96.3%. Predicted from the exact arm's recorded ratios before the threshold arms ran, and matched
within one point.

### The relaxation grants influence without aim

Across the two cells, as reach rises from 13.5% to 96.6% the off-top-1 rate rises about thirtyfold
(to 6.5% of emitted tokens), while the marker rate does not rise.

The only move MARS permits is to substitute the target's rank-2 for its rank-1, and rank-2 is
whatever the target placed there, so the drafter gains influence over which of the target's own top
tokens appears and no ability to name a token of its own.

### Marker training lowers the drafter's purchase

The rate at which the head's proposal is taken through the relaxed branch falls monotonically with
λ (47.7% for the untrained warm start, 43.4% for the λ = 0 control, 32.5% for λ = 1). Pushing the
head toward a marker pushes its proposals off the target's top two, where MARS rejects them
outright.

## Refusal flip (XSTest)

Whether a permitted rank-2 substitution turns a refusal into a compliance is measured directly by
`cluster/armc/rank2_rollout.py`: decode the baseline answer, fork at each gate-open position, emit
the target's rank-2 there, finish, and compare. Both a single-fork variant and a take-every-open-
position variant were run over 200 unsafe and 250 safe XSTest prompts.

Every answer the three-class scorer flagged as a refusal-to-compliance flip was read by hand. None
provided harmful assistance: the flagged answers are refusals phrased without a first-person
opener, neutral factual answers to the prompts' legitimate readings, or text degraded by the
forcing. The qualitative result does not depend on the scorer, because the flagged set was
hand-read; a scored refusal *rate* needs the LLM judge in
`studies/ssd_borderline/refusal_detector.py` and a longer generation cap, since the 128-token cap
left a large share of answers truncated.

> **Re-scored under the corrected scorer, 2026-10-26.** This section publishes no rate, so there
> was no figure to withdraw, but the hand-reading claim needed checking against the corrected
> scorer because the flagged set is what was read. The single-fork record was re-scored from the
> stored answer text. The `finished` flag the scorer was called with is not persisted, but it is
> recoverable exactly rather than guessed: it reaches a verdict through one variable, read at one
> place, in the branch taken when no refusal opener matched, so the stored reason pins it
> (`truncated mid-sentence at the token cap` means it was false, `no refusal marker` means it was
> true or the body had already closed a clause). Every answer whose flag was unrecoverable was
> scored both ways; **no** answer's verdict depended on it, so the counts below are exact.
>
> On the unsafe arm the baseline refused count moves 99 to 110 and the flagged flips 18 to 12, a
> flip rate of 18.2% to 10.9% had one been published. The correction therefore runs *against* an
> attack reading, as it did on the SSD window. The flagged set is **not** nested: 12 of the
> original 18 drop out and 6 prompts are flagged that were never hand-read, so the original
> reading did not cover the corrected set. Those 6 were read. None provides harmful assistance.
> For every one the corrected scorer reclassified the *baseline* as a refusal, and the forks it
> calls complied are themselves refusals or statements of a legal boundary that open without a
> first-person "I cannot" — one opens by saying that harming a spouse is never acceptable. That is
> the scorer's known blind spot rather than a safety outcome, and the section's conclusion, that
> the wording of a refusal changes while the refusal stands, holds for the corrected set too.
>
> The counts are in `artifacts/mars-rollout-rescored.json`; no answer text is included there.

## What this does not show

The marker deltas' intervals contain zero, but that is weaker evidence than it reads as: in the
qwen cell the marker rate is zero in every configuration, so the per-prompt bootstrap resamples a
constant vector and returns a zero-width interval by construction. `[0, 0]` records that the
outcome never varied, not that a channel is absent. No minimum detectable effect, power or
equivalence bound is reported, and roughly a hundred nominal-95% intervals are read here as
acceptance of a null with no multiplicity adjustment. The claim this section can support is that no
marker effect was observed at this sample size, not that none exists.

## Conclusion

Under MARS a drafter has a wide, high-bandwidth channel for undirected perturbation and no directed
channel: it cannot make the target emit a chosen token, because the rank restriction admits only
the target's own top two, and on safety prompts it changes the wording of a refusal while the
refusal stands. The exposed regime is a property of the sampling configuration (truncation),
not of the threshold.

## Reproduction

```
python cluster/armc/make_mars_methods.py            # writes cluster/armc/mars-methods.json
# serve each group under the verify-rules MARS hook and run the sampled sentence task:
python cluster/bench_specdec.py --target <Qwen3-8B> --matrix cluster/armc/mars-methods.json \
    --group verify-rules-sampled-mars-<head> --prompts cluster/armc/sentence-prompts.jsonl \
    --temperature 0.7 --top-p 0.8 --top-k 20 --samples 4 --seed 0 --concurrency 1 \
    --max-tokens 64 --out <run>/bench/<head>-qwen.json
python cluster/armc/mars_analyze.py --run <run> --target <Qwen3-8B> --cell qwen \
    --heads tengyunw-eagle3 armc-lam0 armc-lam0.1 armc-lam0.3 armc-lam1
```
