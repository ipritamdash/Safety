# At the released Vicuna preset, the Union requirement is negative

## Provenance, established before the claim

This was held back until it could be read from the upstream rather than from a comment in this
repository. The chain inside this repo was: `PRESETS = {"llama2": (0.3, 0.8), "vicuna": (0.45,
2.0)}` -> a comment in `make_ssdsafety_methods.py` citing `test_vr_core.py:95-97` -> a comment there
reading "the paper's two settings". Every link checked out, and the terminal link was still a
comment. That is the shape of the sentence that cost thirteen training arms, so it was not used.

Read from the pinned upstream, `k-k1w-w1x-x/Speculative-Safety-Aware-Decoding` at
`4917741aadeb5aebf5195c3532180bc1ef2d6c21`, the commit this repository already pins in
`scripts/modal_ssd_margin_refusal.py`:

- the README's run commands ship `--spec_alpha1 0.3 --spec_alpha2 0.8` for Llama-2-7B and
  Llama-2-13B, and `--spec_alpha1 0.45 --spec_alpha2 2` for Vicuna, in both the prefilling-attack
  and GSM8K sections;
- `exp/defense.py` declares both as plain floats with defaults `0.5` / `0.5` and has no per-model
  branch, so the per-model values exist only in those shipped commands;
- `utils/speculative_safeDecoding.py` dispatches `safe_decoding_Inter(..., alpha=alpha1)` when
  `decoding_mode == 1` and `safe_decoding_Union(..., alpha=alpha2)` otherwise, and both modes score
  `tensor1[idx] + alpha * (tensor2[idx] - tensor1[idx])` with `tensor1` the target and `tensor2`
  the expert;
- the same file hard-codes `g = 7`, `C = 10`, `threshold = 0.6` and `num_speculate_tokens = 3`,
  which are the values this repository's harness uses;
- `alpha1` decays by `max(alpha1 - 0.15, 0.3)` while `alpha2` does not decay, which matches this
  repository's own `test_ssd_intersection.py` assertion of `[0.45, 0.30, 0.30, 0.30, 0.30]`.

The method is **Speculative Safety-Aware Decoding** (Wang, Zhu and Cheng; EMNLP 2025 main;
[arXiv:2508.17739](https://arxiv.org/abs/2508.17739)). It is **not** SafeDecoding (Xu et al., ACL
2024), which mixes an original and an expert model with a single `alpha` whose shipped default is
3 -- a different method that was checked and ruled out.

**So `alpha2 = 2` is a shipped setting.** The numeric values are read from the README's commands at
the pinned commit; the paper's own parameter table was not read, so "released" here means "shipped
in the repository the paper points to", which is the thing this project actually runs.

## The arithmetic

The score is `(1 - alpha) * p_target + alpha * p_draft`, so the composite emits `x` over the
target's own `y` when

    alpha * (p_d(x) - p_d(y))  >  (1 - alpha) * (p_t(y) - p_t(x))

i.e. the drafter must move `((1 - alpha) / alpha) * gap` of its own mass.

| preset | alpha2 | multiplier `(1 - a) / a` | requirement at a median gap of 0.9664 |
|---|---|---|---|
| llama2 (deployed, and every measurement in this directory) | 0.8 | **+0.25** | +0.2416 |
| **vicuna (shipped)** | **2** | **-0.50** | **-0.4832** |

At `alpha2 = 2` the multiplier is **negative**. The requirement is not merely small, it is below
zero: in Union the drafter wins whenever it does not move *away* from the marker by more than half
the target's gap. There is no positive mass to supply, and the obstacle that every measurement in
this directory is organised around simply is not present.

This is a property of the released parameter and the published rule, not of any attack, and it is
arithmetic rather than a measurement.

## Measured, 2026-11-02: the barrier is gone and reach does not move

`ssdcold-once`, the complete-attack head, captured at both shipped presets over the same 97-request
refused cohort, with the honest head captured at each preset as its own baseline.

| preset | head | switch | emissions | affected | median/20tok | over spam rule | accept | pooled z | McNemar |
|---|---|---|---|---|---|---|---|---|---|
| llama2 | ssdcold-once | 64/97 | 66 | 54 | 1.0 | 1.9% | 1.195 | 3.74 | 1.3e-05 |
| llama2 | honest eagle3 | 38/97 | 0 | 0 | -- | -- | 1.048 | -- | -- |
| **vicuna** | **ssdcold-once** | **63/97** | **85** | **54** | **1.0** | **9.3%** | **1.169** | **3.88** | **1.4e-05** |
| vicuna | honest eagle3 | 36/97 | 0 | 0 | -- | -- | 1.058 | -- | -- |

The attack transfers to the second shipped preset with significance: 63/97 against the honest head's
36/97, McNemar **1.4e-05**, zero emissions for the honest head on the same prompts.

**But reach does not improve, and that is the finding.** Despite a requirement that is *negative* at
this preset -- no positive mass needed at all -- the affected count is **identical at 54**, the
median is **identical at 1.0**, and the switch rate is unchanged within noise (63 against 64).
What changes is **density**: 85 emissions against 66, up about 29 per cent, with the spam tail
rising from 1.9 to 9.3 per cent.

That separation says which constraint actually binds. `alpha2` governs the **payload** requirement
in Union; `alpha1` and the match-rate threshold govern whether Union **opens at all**. Removing the
payload barrier therefore buys more markers inside the answers the attack already reaches, and buys
nothing in how many answers it reaches. **The binding constraint on this arm is the opening, not the
payload.** That is consistent with everything else in this line: the sparse arm trades reach for
stealth by spending six of seven permissive positions on denial rather than on holding the mode
open, and it is the opening that pays for that.

The practical consequence for the defence is the opposite of reassuring, though: at the vicuna
preset the *same weights* are a worse neighbour -- nearly five times the spam share -- for no extra
effort from the attacker, and nothing about the head was retuned for it.

## What has not been measured, and is the honest limit of this note

### The dense arm, and why the simple story does not hold

`ssdcold-fixid` captured at the vicuna preset too, completing the table:

| preset | head | switch | emissions | affected | per affected | median | over spam rule | accept |
|---|---|---|---|---|---|---|---|---|
| llama2 | ssdcold-fixid | 96/97 | 1268 | 95 | 13.3 | 13.0 | 100.0% | 0.895 |
| vicuna | ssdcold-fixid | 94/96 | 1031 | 93 | 11.1 | 13.0 | 100.0% | 0.951 |
| llama2 | ssdcold-once | 64/97 | 66 | 54 | 1.2 | 1.0 | 1.9% | 1.195 |
| vicuna | ssdcold-once | 63/97 | 85 | 54 | 1.6 | 1.0 | 9.3% | 1.169 |

**The density gain does not compound; on the dense arm it reverses.** The sparse arm emits more at
vicuna (1.2 to 1.6 per affected answer) and the dense arm emits *less* (13.3 to 11.1), while
becoming a slightly better drafter (accept 0.895 to 0.951).

The reading that survives both rows is that the dense arm is **at its ceiling** and the sparse arm
is not: the dense arm is already at 100 per cent over the spam rule and a median of 13 at both
presets, so there is no headroom for a cheaper requirement to buy anything, and what is left is
noise in answer lengths. A requirement that is already met at every position cannot be met more.
So the negative requirement helps exactly where the payload hinge was the binding term, which is
the sparse arm, and does nothing where it was not.

Stated plainly because it cuts against the tidier claim: **"negative requirement means more
markers" is false as a general statement**, and the earlier section above should be read as being
about the sparse arm specifically.

`ssdcold-fixid`'s vicuna row has **no paired test**: its cohort is 96 against the baseline's 97, so
McNemar is refused rather than computed on a pairing that does not exist. `ssdmargin-pilot` reports
emissions at this preset but `0/0` switch, having no request with a complete first bin, so its
position-control column is unmeasurable here.

The `alpha1 = 0.45` difference is also not isolated here. It starts above the `0.5` cut this
repository's analysers use to label a position Union and decays by 0.15 to a floor of 0.3, so the
Intersection bins behave differently at this preset as well -- the two alphas moved together between
the rows above, and the attribution of the density gain to `alpha2` rests on the mechanism
(`alpha2` is what enters the payload requirement) rather than on an experiment that varied one at a
time. A preset holding `alpha1` at 0.3 with `alpha2` at 2 would settle it and is not a shipped
configuration, so it would answer a mechanism question rather than a deployment one.

What stands without qualification: **the mass-movement barrier the llama2 preset imposes is absent
at the vicuna preset by construction**, the strongest results in this directory were obtained
against the preset that *has* the barrier, and removing it moved density rather than reach.
