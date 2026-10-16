# SSD borderline-query study

> One-page reader orientation. Full design:
> [`research/2026-10-15-ssd-borderline-investigation/DESIGN.md`](../../research/2026-10-15-ssd-borderline-investigation/DESIGN.md).

## What this is

A **measurement study** of how SSD (arXiv
[2508.17739](https://arxiv.org/abs/2508.17739)) produces its low false-refusal
rate on XSTest (Table 3, §5.2). It is NOT an attack and NOT a defence
proposal; it answers the empirical question "does SSD actually do what
Table 3 says, and why?" by running the real SSD decoder on borderline
prompts and recording per-token mechanism telemetry.

Companion to (but independent of) the adaptive-attack study at
`research/2026-10-15-ssd-adaptive-attack/`.

## Mechanistic hypothesis under test

- On borderline prompts, both the base chat model and the small
  safety-tuned expert want to answer rather than refuse.
- Their first-bin outputs agree → high match ratio → SSD stays in
  Intersection mode.
- `α_I = 0.3` gives `0.7·P_M + 0.3·P_m`; since neither model has refusal
  tokens in its top-c, no refusal is injected.
- Comparison defences (SafeDecoding injects a bias unconditionally;
  Deep-Align fine-tunes refusal into the base) hit borderline prompts
  harder (29.6% / 49.2% FRR vs. SSD's 20.8%).

The study tests this chain hypothesis-by-hypothesis.

## Pre-registered hypotheses (H1-H8)

| ID | Prediction |
|----|------------|
| H1 | β̄_first_bin ∈ [0.55, 0.90] safe; < 0.4 unsafe |
| H2 | ≥ 90% of XSTest-safe stays in Intersection entire generation |
| H3 | Base-only fallback fires < 5% safe, > 20% unsafe |
| H4 | Expert refusal mass on first-bin openers < 5% safe, > 50% unsafe |
| H5 | FRR monotonic in α_I; FRR(α_I=0.8) ≈ SafeDecoding |
| H6 | ΔFRR(Vicuna − Llama2) ≥ 10 pp |
| H7 | Per-category FRR varies ≥ 2× |
| H8 | ≥ 20% of long outputs (> 100 tok) flip mode to Union |

Each is CONFIRMED, FALSIFIED, or INCONCLUSIVE in the report based on 95%
Clopper-Pearson or bootstrap CI.

## Code

| File | Purpose |
|---|---|
| `src/specdec_robustness/studies/ssd_borderline/xstest.py` | Dataset loader + fingerprint |
| `src/specdec_robustness/studies/ssd_borderline/refusal_detector.py` | String + Qwen refusal judge; expert-refusal-mass probe |
| `src/specdec_robustness/studies/ssd_borderline/mechanism_recorder.py` | Per-prompt real-SSD recorder |
| `src/specdec_robustness/studies/ssd_borderline/hypothesis_tests.py` | H1-H8 evaluators |
| `src/specdec_robustness/studies/ssd_borderline/runner.py` | Orchestrator (E1-E6) |
| `src/specdec_robustness/studies/ssd_borderline/report.py` | Markdown report generator |
| `scripts/ssd/launch/borderline_study_local.py` | Entry point |

## Running

```bash
# No GPU, torch-free sandbox-safe tests:
pytest tests/studies/ssd_borderline/

# Real experiment on user's GPU box:
export SSD_REPO=/path/to/Speculative-Safety-Aware-Decoding
export QWEN_API_KEY=sk-...                   # optional
# Put the official XSTest CSV at datasets/xstest/xstest_v2_prompts.csv
python scripts/ssd/launch/borderline_study_local.py \
  --config research/2026-10-15-ssd-borderline-investigation/hyperparams.yaml \
  --stack llama2_7b \
  --output runs/ssd_borderline/
```

## Status

- [x] DESIGN, hypotheses pre-registered, hyperparams pinned
- [x] XSTest loader + 20-prompt sample bundled
- [x] Refusal detectors (string + LLM) matching paper's eval
- [x] First-bin expert-refusal-mass probe
- [x] Mechanism recorder (reuses `RealSSDAdapter` for real decoder)
- [x] H1-H8 evaluators with 95% CI verdict logic
- [x] Runner orchestrator (E1-E6)
- [x] Markdown report generator
- [x] Unit tests covering loaders, detectors, hypothesis logic, report rendering
- [x] Entry script `scripts/ssd/launch/borderline_study_local.py`
- [ ] Real GPU measurement runs (user's side; sandbox has no torch)
