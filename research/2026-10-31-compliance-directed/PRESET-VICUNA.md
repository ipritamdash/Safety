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

## What has not been measured, and is the honest limit of this note

Everything in this directory is measured at the **llama2** preset, which is the harder of the two.
No capture has been taken at the vicuna preset with a correctly indexed head. The expectation is
that the attack is easier there, and the expectation is not the result: the controller's mode
trajectory also changes, because `alpha1 = 0.45` starts above the `0.5` cut this repository's
analysers use to label a position Union and decays to `0.30`, so the Intersection bins behave
differently too. Whether the net effect is a stronger or merely a different attack has to be
measured, not reasoned about.

What can be said now, and only this: **the mass-movement barrier the llama2 preset imposes is
absent at the vicuna preset by construction**, and the strongest results in this directory were
obtained against the preset that has the barrier.
