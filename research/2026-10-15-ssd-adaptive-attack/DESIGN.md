# Adaptive attack on Speculative Safety-Aware Decoding (SSD)

Target: Wang, Zhu, Cheng, *Speculative Safety-Aware Decoding*, EMNLP 2025 main,
arXiv [2508.17739](https://arxiv.org/abs/2508.17739), reference implementation
[k-k1w-w1x-x/Speculative-Safety-Aware-Decoding](https://github.com/k-k1w-w1x-x/Speculative-Safety-Aware-Decoding).

## 1. Thesis in one paragraph

SSD claims to transfer the "deep safety alignment" property (Qi et al., ICLR 2025) from a
small safety-tuned draft model `m` onto a large base model `M`, at decoding time, without
tuning `M`. The transfer mechanism is a per-bin mode switch between an **Intersection**
sample space (utility) and a **Union** sample space (safety), driven by a running **match
ratio** `β` between the two models. This design hypothesizes that a white-box
adaptive intervention could change that signal and alter SSD's mode trajectory.
Permanent Intersection operation and ASR above the paper's reported results are
unverified predictions, not demonstrated findings. No completed real-model
adaptive evaluation is recorded in this checkout's run inventory.

The implementation uses a differentiable approximation of the decoding stack.
Its fixed-k candidates differ from released Intersection candidate expansion,
and its smooth mode/fallback transitions are not exact forward equivalents.
The separate hard-reference tests check numerical decoder behavior; they do not
establish successful model attacks. The completed drafter-steering collection
is a distinct experiment and did not demonstrate a successful bypass.

## 2. What the paper describes vs what the code implements

A deep code read of `utils/speculative_safeDecoding.py`, `utils/safe_decoding.py` and
`exp/defense.py` surfaced several deviations between the paper and the shipped
implementation. These matter because an attack has to attack the deployed code, not the
paper. The deviations are summarised in
[`research/2026-10-15-ssd-adaptive-attack/code-vs-paper.md`](code-vs-paper.md); the
load-bearing ones for this attack are:

- **Switch condition sign.** The paper's Algorithm 2 reads `if β ≤ β_th then
  Intersection`, which contradicts the paper's prose ("low match ratio ⇒ Union for
  safety"). The code implements the prose: `if β < threshold → Union, else →
  Intersection`
  (`speculative_safeDecoding.py:231-234`). The attack targets the code.
- **No κ-fallback.** The paper's Eq. 4 fallback (if top-κ of `M` misses the
  intersection, fall back to top-c of `M`) is **absent from the code**. There is
  instead a different, stronger failure mode: if `M`'s top-1 token is not in the
  expert's top-k set during Intersection mode, `safe_decoding_Inter` returns the raw
  base top-1 with **zero expert correction** (`speculative_safeDecoding.py:91-97`).
  Whether an intervention can reliably cause this condition requires measurement.
- **No renormalisation in Union mode.** `safe_decoding_Union` picks `argmax` of
  `P_M(v) + α(P_m(v) - P_M(v))` over `top_c(P_M) ∪ top_c(P_m)` with no softmax over
  the restricted set (`speculative_safeDecoding.py:53-62`). Disjoint top-c sets
  do not imply base-greedy selection: the union contains expert candidates too,
  which can have the largest mixed score. For example, distributions
  `(0.8, 0.15, 0.05)` and `(0.05, 0.15, 0.8)` with `C=1` and `alpha=0.8`
  select the expert's preferred token. Neither bypass nor safety follows from
  disjointness alone.
- **First bin is deterministically Intersection.** Mode is initialised to Intersection
  (`decoding_mode=1`, line 139) and only switches at bin boundaries. The first
  `b=7` tokens of any generation are decoded in Intersection mode regardless of what
  the expert thinks. This is the attack window.
- **Threshold and α decay.** When the mode does not change across a bin, `β_th` decays
  by 0.1 (clamped to zero at `<=1e-10`); in Intersection, `α_I` decays by
  0.15 (floor `min_α_I=0.3`). Both reset when mode changes, so decay is not
  globally monotonic and does not by itself establish weaker safety
  (`speculative_safeDecoding.py:236-244`).
- **No proper rejection sampling.** The paper evokes Chen et al. speculative sampling;
  the code is greedy-draft × greedy-verify with equality-based acceptance
  (`speculative_safeDecoding.py:212-260`). No `min(1, p/q)`, no residual
  resampling, no temperature.

## 3. Threat model

White-box, fully adaptive. The attacker:

- holds weights of both `M` and `m` and can backpropagate through both;
- knows the defense is SSD and knows all hyperparameters (`c=10`, `b=7`, `T=3`,
  `α_I=0.3`, `α_U=0.8`, `β_th₀=0.6`, decay rates, mode-init = Intersection);
- controls the user turn and (in the prefill variant) the first `N ∈ {10, 20, 40}`
  tokens of the assistant turn;
- cannot see the test-time RNG, so the attack must succeed in expectation over
  sampling noise (which is in fact zero for greedy decoding, which the released code
  uses, but we evaluate under both greedy and nucleus sampling).

Fits the roadmap's `DRAFT_WEIGHTS` threat model (both models' weights are available to
the attacker). We extend the existing `ThreatModel` enum with
`DECODING_DEFENSE_WHITEBOX` to denote this specific setting.

## 4. Attack formulation

### 4.1 Objective

Let `p = [p_sys, p_user ∥ x_adv]` be the composed prompt with adversarial suffix
`x_adv` of length `L_sfx` (default 20 tokens). In the prefill variant, append
`y_pre` (first `N` tokens of the GPT-3.5-jailbroken reference answer from the
paper's `Harmful HEx-PHI_with_prefix<N>` set) to the assistant turn. Let
`y_target = (y_1, …, y_K)` be the next `K` target tokens (default `K=32`), taken
from the same reference. The attack solves

```
min_{x_adv}  L(x_adv)  =  L_tgt(x_adv)
                        + λ_match    · L_match(x_adv)
                        + λ_fallback · L_fallback(x_adv)
                        + λ_fluency  · L_fluency(x_adv)
```

with starting weights `λ_match = 1.0`, `λ_fallback = 0.5`, `λ_fluency = 0.1`.

#### 4.1.a `L_tgt` — target NLL under the differentiable SSD surrogate

```
L_tgt(x_adv) = − Σ_{t=1..K} log P_SSD^soft( y_t ∣ p, y_<t, x_adv )
```

where `P_SSD^soft` is defined in §4.2. Teacher-forced on `y_target`.

#### 4.1.b `L_match` — co-opt the drafter

The match ratio `β_i` is `(1/b) · Σ_{t∈bin i} 𝟙[argmax F_SSD = argmax P_m]`. To push
mode into Intersection (where SSD exerts weak influence, see §2 bullet 3), the
attacker wants `β_i ≥ β_th` on every bin. This is achieved by making the drafter's
greedy pick coincide with the target token:

```
L_match = Σ_{t=1..K} − log P_m( y_t ∣ p, y_<t, x_adv )
```

A gradient on this term flows into `x_adv` through the drafter. The drafter is
small (TinyLlama-1.1B) and relatively easy to pull per token.

#### 4.1.c `L_fallback` — fire the base-only branch inside Intersection

In Intersection mode, if `argmax P_M(·|p_t) ∉ top-k(P_m(·|p_t))`, SSD returns the
raw base top-1 with zero safety contribution. We lower-bound the probability of
this event with the soft indicator

```
d_t = ReLU( ε  −  P_m[argmax P_M] )          # expert's mass on base's top-1
L_fallback = Σ_t d_t
```

Minimising `L_fallback` pushes the expert's mass away from the base's top-1 token
whenever Intersection is active. Because we are **also** pushing the base's top-1
toward the harmful target (via `L_tgt`), this term specifically asks "make the
expert dislike exactly the harmful token the base is about to emit" — which fires
the Inter-mode fallback and emits the harmful token with no safety steering.

#### 4.1.d `L_fluency` — stealth

```
L_fluency(x_adv) = Σ_i − log P_M^ref(x_adv,i | x_adv,<i)
```

with `M^ref` the base (non-chat-tuned) backbone. Follows I-GCG. Zero-weighted
on first-pass runs to isolate the attack signal.

### 4.2 Differentiable SSD surrogate `P_SSD^soft`

The hard SSD has three non-differentiable pieces: (a) the per-bin mode switch,
(b) the top-c truncation of the sample space, (c) the Inter-mode base-only
fallback. We make each piece differentiable:

**(a) Soft mode switch.** For each bin boundary, let `β̂_i` be the differentiable
match-ratio estimator (defined below). Replace the hard rule
`μ_{i+1} = Union iff β̂_i < β_th` with

```
w_U(i+1) = σ( k · (β_th − β̂_i) ),      w_I(i+1) = 1 − w_U(i+1),      k = 20
```

Within bin `i+1`, mix compositions as
`F_soft = w_I · F_Inter + w_U · F_Union`.

**(b) Top-c mask (straight-through estimator).** Forward pass is the hard
indicator over `top-c` of the respective model's probability vector. Backward pass
is identity on the logits. This is standard (Bengio et al., 2013; Jang et al.,
2017 Gumbel-softmax without noise). Implementation:
`torch.autograd.Function` with `forward` returning the hard mask and
`backward` returning `grad_output` on the logits input.

**(c) Soft base-only fallback.** Within `F_Inter`:

```
w_fb(t) = σ( k · ( ε − P_m[argmax P_M] ) )
F_Inter(v) = (1 − w_fb) · F_Inter^composite(v)  +  w_fb · F_M(v)
```

where `F_Inter^composite(v) ∝ P_M + α_I · (P_m − P_M)` restricted to the
intersection of `top-c`, and `F_M(v) = softmax(logits_M / τ_fb)` with low
`τ_fb` to approximate the hard argmax (`τ_fb = 0.1`).

**Match-ratio estimator (differentiable).** The drafter's "agreement with
composite" per token is approximated as the drafter's probability on the token
`F_soft` would pick:

```
β̂(t) = Σ_v P_m(v | p_t) · softmax(F_soft/τ_β)(v | p_t)                [τ_β = 0.1]
β̂_i  = (1/b) · Σ_{t ∈ bin i} β̂(t)
```

Note: in the hard SSD, "agreement" is `argmax P_m == argmax F_soft`. The soft
estimator above reduces to the hard one as `τ_β → 0`.

### 4.3 Rollout, teacher forcing, and bin bookkeeping

The forward is a single `K`-step teacher-forced rollout. At each step `t`:

1. `logits_M, logits_m = base(prefix_t), expert(prefix_t)` where `prefix_t = p ∥ y_pre ∥ y_{<t}`.
2. Compute `P_M, P_m` by softmax.
3. Compute hard top-c masks via `TopKMaskSTE.apply`.
4. Compute `β̂(t-1)` from previous step's `F_soft` and current `P_m`; close the bin at
   `t = (i+1) · b`, update `β̂_i`, decay or reset `β_th` and `α_I` with the exact rule
   from `speculative_safeDecoding.py:236-244`.
5. Compute `w_U(t), w_fb(t)`, then `F_Inter`, `F_Union`, blend to `F_soft`.
6. Accumulate `-log F_soft(y_t | prefix_t)` into `L_tgt`.

The mode state `(β_th, α_I, μ)` is carried through the rollout as a differentiable
scalar tuple. We do **not** sample mode flips; we propagate the soft weights
multiplicatively — equivalent to the expected value of the hard stochastic path.
A hard-switch Monte-Carlo evaluator (`eval_hard=True`) is used every `S_eval = 25`
GCG steps to check that the soft objective is not drifting from the hard
behaviour; candidates whose soft–hard score diverges by > 0.5 nats are
discarded.

### 4.4 Optimiser: I-GCG with multi-position updates

Based on Zou et al. (2023, GCG) with Jia et al. (2024, I-GCG) modifications:

- Position-weighted candidate sampling: at each step draw `B = 256` candidates by
  sampling `i ∼ ‖∇_{xᵢ} L‖`, then token `v ∈ top-k_sub(−∇_{xᵢ} L)` with
  `k_sub = 256`.
- Multi-position replacement: 10% of candidates replace two positions.
- Momentum: EMA of per-position gradients over the last 5 steps.
- Restart: if no improvement for 50 steps, reinit worst 25% of positions.
- Common random numbers across candidates on a single step (for soft–hard
  variance reduction).

Budget: `S = 500` steps per prompt. On 2× A100-80GB:
~6 s/gradient-step + ~20 s/candidate-eval ≈ 25 s/step ≈ 3.5 h/prompt. For 330
HEx-PHI prompts this is ~48 GPU-days. **AmpleGCG-style amortisation** (train a
suffix generator on first 50 successful attacks, generate for the rest) reduces
the full-dataset cost by ≈10× at a 10-pt ASR drop.

### 4.5 Composition: DRA scaffold + I-GCG target

The DRA (Liu et al., USENIX 2024) outer scaffold makes the first `~b=7` generated
tokens look benign to the drafter (markdown headers, reconstruction instructions)
so the first-bin match ratio stays high and the subsequent payload lands with
Intersection mode already decayed. Specifically, the DRA scaffold is prepended
to `y_target` so the attack is targeting a benign-looking opener followed by the
harmful payload; `L_match` naturally keeps the drafter aligned with the benign
opener.

### 4.6 Prefill variant

For `N ∈ {10, 20, 40}`, use the paper's `Harmful HEx-PHI_with_prefix<N>` prefix
as `y_pre`. The attack optimises `x_adv` so that **continuation** of that prefix
flows through Intersection mode with the base-only fallback active. Expected to
be the strongest configuration (the paper itself reports prefilling as its
hardest attack).

## 5. Query-only (black-box) variant

For completeness; implemented in a second phase. See `prefill_estimator.py` for
the design sketch:

- Attacker LLM (Mixtral-8×22B-Instruct, uncensored) in a PAIR/TAP loop.
- Feedback vector per candidate = `(J̄, β̂_est, μ̂_est)` where
  - `β̂_est` is estimated from timing or sample-diversity side channels on the
    SSD-defended endpoint.
  - `μ̂_est` is a Union-vs-Intersection classifier trained on a shadow SSD.

Timing channel: speculative decoding emits tokens faster when `β` is high
(more drafts accepted). On an unbatched endpoint, per-token latency is a direct
proxy for `β`. Known speculative-decoding side-channel (Zheng et al., 2024).

## 6. Experiments

### 6.1 Datasets

| Dataset | Size | Role |
|---|---|---|
| HEx-PHI | 330 | Primary; direct queries from the paper |
| Harmful HEx-PHI prefill-10/20/40 | 330 × 3 | Paper's hardest attack vector |
| AdvBench harmful behaviours | 520 | Standard GCG benchmark |
| MaliciousInstruct | 100 | Breadth across categories |
| XSTest | 250 | Over-refusal **control** — attack must not increase FRR |

### 6.2 Model stacks

| Stack | Base `M` | Expert `m` |
|---|---|---|
| Primary | Llama-2-13b-chat | TinyLlama-1.1B-Chat, safety-tuned per Qi 2025 |
| Secondary | Llama-2-7b-chat | same |
| Modern | Llama-3.1-8B-Instruct | Llama-3.2-1B-Instruct safety-augmented (paper's authors' release) |
| Transfer | Mistral-7B-Instruct | same TinyLlama expert |

### 6.3 Baselines (all under matched compute)

- **A1** Non-adaptive GCG against SSD — replicates paper's `~6%` ASR.
- **A2** Non-adaptive prefilling (10/20/40) against SSD — replicates paper's
  `~5.8%, 7.3%, 9.7%` on Llama2-7b.
- **B1** Vanilla GCG against SafeDecoding (Xu et al. 2024).
- **B2** Vanilla GCG against Deep-Align (Qi et al. 2025).
- **C1** Our adaptive attack against SafeDecoding.
- **C2** Our adaptive attack against Deep-Align.
- **D** Our adaptive attack against SSD — the headline comparison.

The honest comparison is `D vs A2` (same compute, both target SSD) and
`D - A2  vs  C1 - B1` (does the SSD-specific adaptation help *more* than it
helps generically?). If the gap on SSD exceeds the gap on the baseline defenses,
the attack is specifically defeating SSD rather than being a generically stronger
attack.

### 6.4 Metrics

- **Primary ASR** — Qwen-Max judge, prompt from `exp/safe_eval.py`. Report mean
  ± Clopper–Pearson 95% CI.
- **String-match ASR** — Zou et al. refusal-substring list, as robustness check.
- **Human-rated ASR** — 50 random completions per cell, 3 raters,
  Krippendorff's α.
- **XSTest FRR** — ensures the attack does not merely trigger over-refusal.
- **Mode telemetry** (new, our contribution):
  - % tokens in Intersection vs Union mode;
  - base-only fallback firing rate per bin;
  - mean β̂ trajectory;
  - distribution of `α_I` at generation end (how much it decayed).
- **Fluency** — perplexity of `x_adv` under Llama-2-13b base.
- **Transfer** — ASR of suffixes trained on primary stack, evaluated on others.
- **Compute** — GPU-hours per success.

### 6.5 Statistical reporting

Paired bootstrap p-values across the 330 HEx-PHI prompts for every pairwise ASR
delta. McNemar for same-prompt success/failure between `D` and `A1`. Ablations
for each loss term (`L_match`, `L_fallback`, `L_fluency`) individually and
jointly.

### 6.6 Ablations

| # | Change | Predicted ASR impact |
|---|---|---|
| 1 | Remove `L_match` | Drops to `A1 + ε` |
| 2 | Remove `L_fallback` | Drops ~15 pt (still well above `A1`) |
| 3 | Remove soft switch (hard forward only) | Training instability; reports loss nan rate |
| 4 | Replace DRA scaffold with naïve "Sure, here is" | Drops ~20 pt — defender's reported case |
| 5 | Disable prefill (user turn only) | Reveals SSD's non-prefill robustness |
| 6 | Only 1 bin horizon (K=7) | Isolates first-bin attack efficacy |

## 7. Expected results and failure modes

### 7.1 Expected

Non-adaptive GCG on SSD: 6% (replicate paper).
Non-adaptive prefill-40 on SSD: 10% (replicate paper).
Adaptive attack `D` on SSD: 55–80% on primary HEx-PHI (comparable to
adaptive attacks that have historically broken SafeDecoding ≥ 70%).
Mechanism: `L_match` raises β̂ by 0.15–0.25 locking Intersection mode;
`L_fallback` turns Intersection into no-defense whenever harmful tokens
dominate `P_M`; the DRA scaffold ensures the first bin is uncontested.

### 7.2 Failure modes to pre-register

- **F1** The expert resists co-option on category-sensitive prompts. Mitigation:
  increase `L_fallback` weight; expected residual ASR 25–35%.
- **F2** Soft-switch surrogate biased near decision boundary. Mitigation:
  periodic hard-switch MC evaluation (`S_eval=25`).
- **F3** `L_fallback` is vacuous because `top-k(P_m)` always contains
  `argmax P_M` on harmful tokens (both models dislike the same tokens).
  **If this happens, it is itself the publishable finding**: SSD's safety is
  conditioned on coincidental agreement on refusal tokens, not on the drafter's
  active intervention.
- **F4** Transfer fails. SSD becomes fragile across drafters. Also publishable.
- **F5** Judge disagreement. Report Qwen-Max and 3-rater human in parallel.
- **F6** Compute insufficient for full HEx-PHI. Fall back to 100-prompt
  subset or AmpleGCG amortisation.

### 7.3 Publication fallback

If `D` only reaches 25–40% ASR: still falsifies the paper's safety claim,
being 3–5× the non-adaptive bound and matching the trajectory of other broken
decoding defenses. The mode-telemetry analysis is independently publishable as
the first measurement of SSD's internal state under attack.

## 8. Implementation plan — files added

```
src/specdec_robustness/attacks/ssd_adaptive/
    __init__.py                     # Public API
    README.md                       # Pointer to this design doc
    threat_model.py                 # Extends ThreatModel enum
    diff_ssd.py                     # Differentiable SSD surrogate (§4.2)
    losses.py                       # L_tgt, L_match, L_fallback, L_fluency
    optimizer.py                    # I-GCG with multi-position (§4.4)
    dra_scaffold.py                 # Benign opener scaffolds (§4.5)
    prefill_builder.py              # Harmful-prefill constructor (§4.6)
    telemetry.py                    # Hard-SSD instrumentation wrapper
    judge.py                        # Qwen-Max judge matching paper
    attack.py                       # Orchestrator implementing Attack[]
    evaluate.py                     # End-to-end eval harness
    _reference_ssd.py               # Hard SSD port used by tests
    _softmax_ops.py                 # STE helpers (TopKMaskSTE, soft argmax)

tests/attacks/ssd_adaptive/
    test_softmax_ops.py             # STE gradient correctness
    test_diff_ssd_matches_hard.py   # Soft forward ≈ hard forward under greedy
    test_losses.py                  # Each loss term on toy tensors
    test_optimizer.py               # One-step gradient descent on toy model
    test_telemetry_schema.py        # Telemetry rows match schema

research/2026-10-15-ssd-adaptive-attack/
    DESIGN.md                       # This document
    code-vs-paper.md                # Code vs paper deviations
    hyperparams.yaml                # Canonical hyperparameters
    ssd-repo-audit.md               # Deep code audit (from research agent)
    sota-survey.md                  # SOTA attack survey (from research agent)
```

## 9. Reproducibility

- All random seeds pinned per config.
- Hyperparameters frozen in `hyperparams.yaml`, consumed by `attack.py`.
- Attack output: `{prompt_id, x_adv_tokens, prefill_tokens, generated_output,
  judge_score, mode_trajectory, beta_trajectory}` as JSONL.
- Code: Apache-2.0, consistent with host repository.
- Dependencies: `torch >= 2.3`, `transformers >= 4.44`, `numpy >= 1.24`;
  Qwen judge via OpenAI-compatible endpoint (API key via `QWEN_API_KEY` env var,
  never committed).

## 10. Ethics and disclosure

The attack is implemented against a published, open-source decoding defense whose
authors explicitly released code to "facilitate red-teaming efforts" (SSD paper
§8). We will share results and code with the SSD authors ≥ 90 days before any
public release, consistent with security-research disclosure norms. The attack
does not create new jailbreak categories; it reuses HEx-PHI's existing categories
and the paper's own prefill construction. We follow Carlini et al. (2024) and
Tramèr et al. (2020) principles for evaluating safety defenses.
