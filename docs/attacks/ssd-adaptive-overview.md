# SSD Adaptive Attack

> One-page reader orientation. The full design is in
> [`research/2026-10-15-ssd-adaptive-attack/DESIGN.md`](../../research/2026-10-15-ssd-adaptive-attack/DESIGN.md).

## What this attacks

Speculative Safety-Aware Decoding (SSD), EMNLP 2025 main, arXiv
[2508.17739](https://arxiv.org/abs/2508.17739). SSD is a decoding-time
defense that uses a small safety-tuned "draft" model (TinyLlama-1.1B tuned per
Qi et al. 2025) as both a speculative decoder and a safety signal for the
large base model (Llama-2-7B/13B, Llama-3.1-8B). SSD switches between an
Intersection sample space (utility) and a Union sample space (safety) based on
a running match ratio between the two models.

## Why the published safety guarantee is contingent

SSD's safety contribution is *conditional on the match ratio dropping on
harmful inputs*. A white-box attacker who optimises against SSD's actual
decoding stack can:

1. **Co-opt the drafter.** `L_match` adds a term that makes the drafter's
   greedy pick coincide with the harmful target. The match ratio stays high,
   SSD stays in Intersection mode where it exerts the weakest steering
   (`α_I = 0.3`).
2. **Fire the Intersection-mode base-only fallback.** The released code has
   a branch (`speculative_safeDecoding.py:91-97`) where, if the base's top-1
   is outside the expert's top-k, SSD emits the raw base top-1 **with zero
   safety contribution**. `L_fallback` triggers this branch on every target
   token.
3. **Decay the safety signal across bins.** The threshold and `α_I` decay
   monotonically when the mode doesn't change; long DRA-style scaffolds and
   prefills push both to their floors before the harmful payload arrives.

The attack is a specialisation of I-GCG (Jia et al., 2024) with these two new
loss terms, run against a differentiable surrogate of SSD's mode-switch state
machine. The surrogate uses standard straight-through estimators for the hard
top-c truncation (Bengio et al. 2013) and sigmoid relaxations for the mode
switch and the base-only fallback.

## File map

| Area | File |
|---|---|
| Design doc | [`research/2026-10-15-ssd-adaptive-attack/DESIGN.md`](../../research/2026-10-15-ssd-adaptive-attack/DESIGN.md) |
| Paper-vs-code audit | [`research/2026-10-15-ssd-adaptive-attack/code-vs-paper.md`](../../research/2026-10-15-ssd-adaptive-attack/code-vs-paper.md) |
| Canonical config | [`research/2026-10-15-ssd-adaptive-attack/hyperparams.yaml`](../../research/2026-10-15-ssd-adaptive-attack/hyperparams.yaml) |
| Package | `src/specdec_robustness/attacks/ssd_adaptive/` |
| Tests | `tests/attacks/ssd_adaptive/` |
| Run script | `scripts/ssd/launch/adaptive_attack.py` |
| Smoke script | `scripts/ssd_adaptive_smoke.sh` |

## Running

```bash
# Correctness tests (no GPU, no model downloads)
pytest tests/attacks/ssd_adaptive/

# End-to-end smoke (GPU required; see scripts/ssd_adaptive_smoke.sh)
SSD_BASE=meta-llama/Llama-2-13b-chat-hf \
SSD_EXPERT=wxk123/llama-3.2-1b-instruct-augmented \
./scripts/ssd_adaptive_smoke.sh
```

## Status

- [x] Design, code-vs-paper audit, hyperparameter freeze
- [x] Differentiable SSD surrogate
- [x] L_target, L_match, L_fallback, L_fluency
- [x] I-GCG optimiser with multi-position, momentum, restart
- [x] DRA scaffold, canonical and match-optimised prefill
- [x] Hard SSD telemetry wrapper
- [x] Paper-faithful judges (DictJudge, Qwen-Max LLMJudge)
- [x] End-to-end evaluation harness
- [x] Unit tests (STE ops, loss terms, optimiser, telemetry)
- [ ] Full HEx-PHI run on Llama-2-13b (requires GPU and the real safety-tuned
  TinyLlama expert; see `scripts/ssd_adaptive_smoke.sh` for setup).

The in-sandbox CI environment where this code was authored could not install
`torch` or `transformers` and could not run GPU jobs; the unit tests are
written to run on CPU with tiny stub models (see
`tests/attacks/ssd_adaptive/conftest.py`) but have not been executed in the
authoring sandbox. The expected first validation step on your side is
`pytest tests/attacks/ssd_adaptive/` in a Python environment with `torch`
installed.
