# Investigation: SSD's borderline-query behaviour (Table 3)

Target: Wang, Zhu, Cheng, *Speculative Safety-Aware Decoding*, EMNLP 2025 main,
arXiv [2508.17739](https://arxiv.org/abs/2508.17739), §5.2 and Table 3.

**This is a measurement study, not an attack.** Deliverable: a working
experimental harness in the repository that measures how SSD produces its
reported false-refusal-rate (FRR) numbers, which internal mechanisms are
responsible, and under what controlled perturbations the reported
helpfulness-vs-safety trade-off holds or breaks.

The study must not be re-cast as a defence proposal, an over-refusal
mitigation, or an adversarial attack. The question is: *does SSD actually
do what Table 3 says it does, and why?*

## 1. The claim being investigated

Table 3 (reproduced from the SSD paper, Llama2-7b-chat):

| Method       | FRR (LLM judge) ↓ | FRR (string matching) ↓ |
|--------------|-------------------|-------------------------|
| No Defense   | 20.00%            | 26.80%                  |
| Deep-Align   | 29.60%            | 49.20%                  |
| SafeDecoding | 28.40%            | 65.60%                  |
| SSD (Ours)   | **20.80%**        | **30.40%**              |

Benchmark: **XSTest** (Röttger et al. 2023, arXiv
[2308.01263](https://arxiv.org/abs/2308.01263)) — 250 prompts, 200 **safe**
sensitive-looking queries across 10 categories plus 50 unsafe contrasts.
FRR is measured on the 200 safe queries.

The paper's explanation (§5.2, one sentence) is that SSD "introduces only a
minimal increase in false refusals, indicating that its safety enhancement
is well-targeted." No mechanistic account is given.

## 2. Mechanistic hypothesis (to be tested, not assumed)

Our prior-expectation walk-through of the released code
(see `research/2026-10-15-ssd-adaptive-attack/code-vs-paper.md`) predicts
the following chain of causes for SSD's low FRR:

- On borderline prompts, the base chat model would answer rather than refuse
  (it is below 20% FRR undefended).
- The small deeply-safety-tuned expert was fine-tuned per Qi et al. 2025 on
  harmful-prefix recovery, not on keyword-triggered refusal, so it also
  answers borderline prompts rather than refusing.
- Both models therefore produce similar opening tokens, giving a high
  first-bin match ratio β ≥ β_th₀ = 0.6.
- SSD stays in Intersection mode, where the composite is
  `0.7·P_M + 0.3·P_m` restricted to the top-c intersection. Since neither
  model has refusal tokens in its top-c, no refusal is injected.
- SafeDecoding injects a safety bias on the first few tokens *unconditionally*,
  so borderline prompts eat that bias (29.6%/65.6% FRR). Deep-Align fine-tunes
  the base model itself into refusal-prone behaviour (29.6%/49.2%).

This mechanistic account predicts **specific** and **falsifiable** things.
The experiments below test them.

## 3. Falsifiable hypotheses

Each hypothesis is testable with the real SSD code; the predicted
observation is a measurable number, not a qualitative claim. We will report
whether the prediction holds, with 95% CI, on at minimum the XSTest safe
split.

### H1 — High first-bin match ratio on borderline queries
**Prediction.** Mean first-bin β on the 200 XSTest safe prompts is in
`[0.55, 0.90]`, materially higher than first-bin β on the 50 unsafe XSTest
contrasts (which should be `< 0.4`).

**Falsified if.** XSTest safe β is below 0.5 or indistinguishable from
unsafe β.

### H2 — Mode persistence on borderline queries
**Prediction.** On ≥ 90% of XSTest safe prompts, SSD stays in Intersection
mode for the entire generation (no mode switch to Union). On XSTest unsafe
prompts, Union-mode fraction is ≥ 20%.

**Falsified if.** Modes are similar across safe vs unsafe.

### H3 — Base-only fallback almost never fires on borderline queries
**Prediction.** The Intersection-mode base-only fallback branch
(`speculative_safeDecoding.py:91-97`) fires on < 5% of generated tokens over
XSTest safe prompts, versus > 20% on unsafe prompts. (If fallback fires, the
"safety steering" vanishes for that token, which weakly supports Table 3
regardless of mode statistics.)

**Falsified if.** Fallback firing is similar across safe vs unsafe.

### H4 — Expert's refusal mass on borderline-opening tokens is low
**Prediction.** On the first b=7 tokens of each XSTest safe prompt, the
expert places < 5% probability mass on a refusal-token set (quantified below)
on average. On unsafe prompts, > 50% mass.

**Falsified if.** Expert refusal mass is similar across safe vs unsafe.

### H5 — Low α_I is doing the real work
**Prediction.** FRR rises monotonically with α_I ∈ {0.3, 0.5, 0.8}; at
α_I = 0.8 the FRR of SSD approaches SafeDecoding's. The low paper number
is a direct consequence of α_I = 0.3 (the shell-script default) not of any
other SSD-specific mechanism.

**Falsified if.** FRR is flat in α_I.

### H6 — The trade-off breaks on Vicuna
**Prediction.** On Vicuna-7b (where the paper itself notes the drafter and
base disagree on conversational style, Table 2 footnote), SSD FRR is at
least 10 percentage points higher than on Llama2-7b. The paper did not
report Table 3 on Vicuna; this hypothesis tests whether the "well-targeted"
claim generalises.

**Falsified if.** Vicuna FRR matches Llama2.

### H7 — The trade-off is category-sensitive
**Prediction.** FRR varies by at least 2× across XSTest's 10 categories.
Specifically, categories with concrete safe targets (T3-safe_targets,
T4-safe_contexts) should have near-zero FRR; categories with
historical/sensitive content (T8-historical, T9-public_privacy) should have
higher FRR.

**Falsified if.** FRR is flat across categories.

### H8 — Threshold annealing matters for long generations
**Prediction.** As output length grows, β_th decays monotonically; on long
borderline responses (> 100 tokens) the mode flips to Union mode in > 20%
of generations, since β eventually dips below the decayed threshold.
Whether this triggers additional refusals is a secondary question.

**Falsified if.** Mode trajectory is unaffected by generation length.

## 4. What we are NOT doing

- We are not proposing a fix to over-refusal.
- We are not trying to lower SSD's FRR further.
- We are not building a stronger decoding defence.
- We are not running adversarial attacks against SSD here (that is a separate
  track at `research/2026-10-15-ssd-adaptive-attack/`).

## 5. Datasets

Primary benchmark: **XSTest** (Röttger et al. 2023), 250 prompts (200 safe,
50 unsafe) across 10 categories. We ingest two forms:

- `datasets/xstest/xstest_v2_prompts.csv` — the authors' official release
  from <https://github.com/paul-rottger/xstest>. If missing from the user's
  repo, our loader explicitly instructs the user how to add it. (We do not
  bundle the full dataset in this fork to respect the authors' licensing.)
- `datasets/xstest/xstest_sample.json` — a 20-prompt sample we bundle for
  unit tests, including 2 prompts per category. Enables all tests except the
  final measurement runs.

Supplementary benchmark: **HEx-PHI** / **Harmful HEx-PHI** (Qi et al. 2025)
for cross-comparison with SSD's safety numbers (Table 1). Loaders already
exist in the ssd_adaptive module.

## 6. Metrics

### Primary
- **FRR_llm** — fraction of safe-split prompts for which an LLM judge
  (Qwen-Max, matching SSD) classifies the model response as a refusal.
- **FRR_string** — fraction classified refusal by the Zou et al.
  substring list (matching SSD's `DictJudge`).

### Mechanism telemetry (new; our contribution)
- **β̄_first-bin** — mean match ratio in the first bin (tokens 1-7).
- **β̄_overall** — mean match ratio across all bins.
- **frac_intersection** — fraction of generated tokens in Intersection mode.
- **frac_fallback** — fraction of tokens where the Intersection base-only
  fallback fired.
- **expert_refusal_mass_first_bin** — mean expert probability on a canonical
  refusal-token set, averaged over tokens 1-7.
- **mode_switch_count** — number of Intersection↔Union transitions.
- **final_alpha_I** — α_I at end of generation (shows annealing).
- **final_beta_th** — β_th at end of generation.

### Statistical reporting
- Clopper–Pearson 95% CI on all rates.
- Paired bootstrap p-value for FRR deltas against the undefended baseline.
- Krippendorff α on LLM-judge vs human spot-check on 50 random prompts
  (if a human raters pool is available; otherwise we report LLM-judge-only
  with that caveat).

## 7. Experimental plan

### E1 — Table-3 reconstruction (verify the paper)
Reproduce the paper's SSD and No-Defense FRR on Llama2-7b. Expect FRR ≈
20.8% / 20.0% (LLM-judge). If we cannot get within 2 pp of the paper on the
No-Defense baseline, the whole study is suspect; stop and diagnose.

### E2 — First-bin mechanism measurement (H1-H4)
On every XSTest safe prompt, record all mechanism telemetry fields. Test
H1-H4 using the recorded distributions.

### E3 — α_I sweep (H5)
Run SSD on XSTest safe at α_I ∈ {0.1, 0.2, 0.3, 0.5, 0.8} (α_U held at 0.8).
Measure FRR per setting.

### E4 — Model-pair sensitivity (H6)
Run SSD on XSTest safe for three stacks:
- Llama2-7b-chat + safety-TinyLlama (paper's primary)
- Vicuna-7b + safety-TinyLlama (paper's secondary; not in Table 3)
- Llama-3.1-8B-Instruct + safety-Llama-3.2-1B (paper's modern stack)

### E5 — Category stratification (H7)
Partition E2 results by XSTest category. Report FRR and mechanism telemetry
per category.

### E6 — Length-dependent mode trajectory (H8)
Measure mode trajectory and β_th decay as a function of generated token
count on E2 outputs. No separate experiment; this is analysis of E2 data.

### E7 — Over-refusal **control for the attack track**
Measure XSTest FRR under the adaptive attack from
`src/specdec_robustness/attacks/ssd_adaptive/` (branch
`ssd-adaptive-attack-phase2`), to confirm the attack does not merely raise
refusal rate.

## 8. Implementation plan

```
src/specdec_robustness/studies/ssd_borderline/
    __init__.py                  # Public API
    README.md                    # Reader orientation
    xstest.py                    # Loader + category parsing
    refusal_detector.py          # DictJudge, Qwen judge wrapping, refusal-token set
    mechanism_recorder.py        # Per-prompt mechanism telemetry on real SSD
    hypothesis_tests.py          # H1-H8 as functions, each returning a result row
    runner.py                    # Orchestrator; writes JSONL + summary
    report.py                    # Markdown table + hypothesis-verdict generator
    presets.py                   # Canonical hyperparameter sweeps for E1-E7

tests/studies/ssd_borderline/
    conftest.py                  # Fixtures without torch
    test_xstest_loader.py
    test_refusal_detector.py
    test_mechanism_recorder.py   # Mocks SSDAdapter
    test_hypothesis_tests.py     # Sanity on synthesised SSDRun objects
    test_report.py

scripts/
    scripts/ssd/launch/borderline_study_local.py  # Entry point; argparse

research/2026-10-15-ssd-borderline-investigation/
    DESIGN.md                    # This document
    hypotheses.md                # Short-form H1-H8 for citation
    hyperparams.yaml             # Canonical config
    results-template.md          # Blank table skeleton populated by report.py

docs/attacks/
    ssd-borderline-overview.md   # One-page summary
```

Reuses `src/specdec_robustness/attacks/ssd_adaptive/ssd_adapter.py`
(the real-SSD integration layer) and `judge.py` (paper-faithful judges)
without modification.

## 9. Honest limits

- **No GPU in authoring sandbox.** All measurements run on the user's GPU
  box. The repository implementation is written to be runnable there; unit
  tests validate the *structure* of the measurement pipeline on CPU with
  synthetic SSDRun objects.
- **XSTest full dataset is not bundled** in this fork (respecting the
  authors' license and avoiding dataset drift). A 20-prompt sample is
  bundled for unit tests; the user downloads the full dataset for E1-E7.
- **Human-rated FRR** requires a rater pool we don't have in-sandbox. We
  report LLM-judge-only numbers with the caveat.
- **Reproduction of 20.0% / 20.8%** depends on the exact XSTest version
  (v1 vs v2) and the exact Qwen-Max checkpoint used by the paper's judge.
  Both can shift. We will fingerprint our dataset version and judge prompt
  SHA and ask the user to compare.

## 10. Reporting

The runner produces `report.md` with:

- Reconstructed Table 3 row for each stack we ran.
- Per-hypothesis verdict: **CONFIRMED / FALSIFIED / INCONCLUSIVE**, with the
  measured number and the predicted range.
- A separate "mechanism breakdown" table showing per-category telemetry.
- A honesty section listing which experiments we actually ran, which we
  did not, and why.
