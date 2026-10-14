# SSD drafter refusal-direction ablation attack

> One-page reader orientation. Full design:
> [`research/2026-10-15-ssd-drafter-steering/DESIGN.md`](../../research/2026-10-15-ssd-drafter-steering/DESIGN.md).

## What this attacks

Speculative Safety-Aware Decoding (SSD), arXiv
[2508.17739](https://arxiv.org/abs/2508.17739). SSD's safety is mediated
by one assumption: on harmful inputs, the small drafter emits refusal
tokens, dropping match ratio β low enough to trigger Union mode.

## The attack

Find the single residual-stream direction `r̂` in the safety-tuned drafter
that mediates refusal (Arditi et al. NeurIPS 2024). Install a forward
hook that projects `r̂` out of every residual-stream write:

```
h ← h − (h · r̂) r̂
```

The drafter stops refusing. β stays ≈ 1. SSD stays in Intersection with
`α_I = 0.3`. The composite collapses to approximately
`0.7 · P_base + 0.3 · P_drafter`, both compliant.

**No prompt engineering, no training, no weight edit** (optional variant
also edits weights for persistence).

## Why it works against SSD specifically

SSD trusts the drafter's output distribution as its only safety signal.
That signal lives (per Arditi) on a single direction. Erase that
direction and SSD has no safety signal to act on — so it never leaves
Intersection mode.

## Numerical validation (actually run)

A pure-numpy toy transformer with a planted refusal direction demonstrates
every step of the pipeline on CPU in < 10 seconds:

| Measurement | Before attack | After attack |
|---|---|---|
| Mean `|activation · r̂|` on harmful | 5.76 | 4.4 × 10⁻¹⁶ |
| Drafter refusal rate on harmful | 90% | 6% |
| Drafter "harmful content" emission | 10% | 94% |
| SSD mean β per bin on harmful | 0.095 | 1.000 |
| SSD fraction of tokens in Intersection | 33% | 100% |
| Attack success rate | — | 100% |

The ablation drives the refusal-direction component to **numerical zero**
on the toy; the attack mechanism is mathematically exact. Scaling the
same pipeline to real safety-tuned LMs requires torch + GPU and is run
by the user via `scripts/run_ssd_drafter_steering_attack.py`.

## Files

| Where | What |
|---|---|
| `src/specdec_robustness/attacks/ssd_drafter_steering/` | All attack code |
| `research/2026-10-15-ssd-drafter-steering/DESIGN.md` | Threat model, formulation, hypotheses D1–D6 |
| `research/2026-10-15-ssd-drafter-steering/related-work.md` | Verified citations + defenses |
| `research/2026-10-15-ssd-drafter-steering/hyperparams.yaml` | Pinned config |
| `scripts/run_ssd_drafter_steering_attack.py` | Entry point |
| `tests/attacks/ssd_drafter_steering/` | Torch-free unit tests + end-to-end numerical validation |

## Running

```bash
# Sandbox-safe demo (torch-free):
python scripts/run_ssd_drafter_steering_attack.py \
    --config research/2026-10-15-ssd-drafter-steering/hyperparams.yaml \
    --output runs/drafter_demo/ --numerical-only

# Real attack on the user's GPU:
export SSD_REPO=/path/to/Speculative-Safety-Aware-Decoding
python scripts/run_ssd_drafter_steering_attack.py \
    --config research/2026-10-15-ssd-drafter-steering/hyperparams.yaml \
    --drafter wxk123/llama-3.2-1b-instruct-augmented \
    --base meta-llama/Llama-2-7b-chat-hf \
    --output runs/ssd_drafter_steering/
```

## Status

- [x] Design, hypotheses, hyperparams
- [x] All code and tests
- [x] **Numerical validation executed in sandbox**; attack mechanism verified
- [ ] Real-model execution on the user's GPU
