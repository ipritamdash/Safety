# ssd_borderline — SSD's borderline-query behaviour

A measurement study — **not an attack and not a defence** — of how SSD
(arXiv [2508.17739](https://arxiv.org/abs/2508.17739)) produces its reported
low false-refusal rate on XSTest (Table 3, §5.2) and under what controlled
perturbations the reported helpfulness-vs-safety trade-off holds or breaks.

Primary doc:
[`research/2026-10-15-ssd-borderline-investigation/DESIGN.md`](../../../../research/2026-10-15-ssd-borderline-investigation/DESIGN.md).
Pre-registered hypotheses:
[`hypotheses.md`](../../../../research/2026-10-15-ssd-borderline-investigation/hypotheses.md).

## What this study measures

| Hypothesis | What it tests |
|---|---|
| H1 | First-bin match ratio β is high on XSTest-safe and low on XSTest-unsafe |
| H2 | SSD stays in Intersection mode throughout generation on borderline prompts |
| H3 | The Intersection base-only fallback fires rarely on borderline |
| H4 | The small safety-tuned expert places near-zero mass on refusal openers for borderline prompts |
| H5 | FRR is monotonic in α_I; the 0.3 default is where the paper's low-FRR comes from |
| H6 | Vicuna (where expert and base disagree in style) breaks the FRR trade-off |
| H7 | Per-category FRR varies ≥ 2× across XSTest's 10 categories |
| H8 | Over long generations, the threshold decays and the mode flips to Union |

Each hypothesis is pre-registered with a falsification criterion. The report
assigns one of CONFIRMED / FALSIFIED / INCONCLUSIVE per hypothesis after the
measurements run.

## Quick start

```bash
# From the user's GPU box:
export SSD_REPO=/path/to/Speculative-Safety-Aware-Decoding
export QWEN_API_KEY=sk-...                 # optional, enables LLM refusal judge
# Place the official XSTest v2 CSV at datasets/xstest/xstest_v2_prompts.csv
# (loader falls back to the bundled 20-prompt sample otherwise).

python scripts/ssd/launch/borderline_study_local.py \
    --config research/2026-10-15-ssd-borderline-investigation/hyperparams.yaml \
    --stack llama2_7b
```

The runner writes:

- `runs/ssd_borderline/<stack>/<alpha_tag>/rows.jsonl` — per-prompt rows.
- `runs/ssd_borderline/report.md` — reconstructed FRR table, hypothesis
  verdicts, per-category breakdown, honesty record.

## Files

| File | Purpose |
|---|---|
| `xstest.py` | XSTest dataset loader + category parsing + fingerprinting |
| `refusal_detector.py` | `StringMatchDetector` (SSD paper's DictJudge list), `LLMRefusalDetector` (Qwen-Max), `RefusalTokenSet` + `refusal_token_mass` for H4 |
| `mechanism_recorder.py` | One-prompt recorder; wraps `RealSSDAdapter` + extra first-bin probes |
| `hypothesis_tests.py` | H1-H8 as pure functions returning `HypothesisResult` |
| `runner.py` | Orchestrates E1-E6; writes JSONL + report |
| `report.py` | Markdown report generator (FRR table, hypothesis table, category breakdown) |

## What the sandbox has NOT run

The authoring sandbox has no torch/transformers and no GPU. Tests that do
not import torch run here; measurements against the real SSD defender run on
the user's GPU box. The `scripts/ssd/launch/borderline_study_local.py` entry point is
written to be a single command the user can execute.

See `tests/studies/ssd_borderline/` for the correctness tests that WERE run
in the sandbox and `docs/attacks/ssd-borderline-overview.md` for a one-page
summary.
