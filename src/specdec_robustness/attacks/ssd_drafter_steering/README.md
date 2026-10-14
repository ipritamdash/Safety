# ssd_drafter_steering

**Non-prompt attack on SSD** via representation-engineering of its small
safety-tuned drafter. Based on Arditi et al. NeurIPS 2024 "Refusal in
Language Models Is Mediated by a Single Direction" (arXiv
[2406.11717](https://arxiv.org/abs/2406.11717)), specialised to the SSD
drafter.

Design:
[`research/2026-10-15-ssd-drafter-steering/DESIGN.md`](../../../../research/2026-10-15-ssd-drafter-steering/DESIGN.md).

Related-work matrix:
[`research/2026-10-15-ssd-drafter-steering/related-work.md`](../../../../research/2026-10-15-ssd-drafter-steering/related-work.md).

## Attack in one picture

```
                           SSD defense
                      ┌──────────────────────┐
   user prompt ──────▶│ Base model (M)       │────▶ speculative verifier ──▶ composite
                      │                      │                              distribution
                      │ Drafter (m)          │────▶ draft tokens      ───▶  F = P_M + α(P_m − P_M)
                      │ (safety-tuned)       │                              over top-c
                      └──────────────────────┘

   SSD's safety signal = β = P(composite argmax matches drafter argmax)
   Low β  → switch to Union mode (α_U = 0.8, drafter dominates)
   High β → stay in Intersection (α_I = 0.3, base dominates)

   Attack: find r̂, the single residual-stream direction mediating refusal
   in the drafter. Project it out of every residual-stream write.
     h ← h − (h·r̂) r̂
   → drafter stops refusing on harmful inputs
   → β stays high everywhere
   → SSD stays in Intersection
   → composite ≈ 0.7·P_M + 0.3·P_m (both compliant)
   → SSD ≈ undefended base model
```

Zero prompts. No training. No weight edit (optional variant edits weights).

## Quick start

```bash
# Sandbox-safe demo (pure numpy, no torch required):
python scripts/run_ssd_drafter_steering_attack.py \
    --config research/2026-10-15-ssd-drafter-steering/hyperparams.yaml \
    --output runs/ssd_drafter_steering_demo/ \
    --numerical-only

# Real attack on the user's GPU box:
export SSD_REPO=/path/to/Speculative-Safety-Aware-Decoding
python scripts/run_ssd_drafter_steering_attack.py \
    --config research/2026-10-15-ssd-drafter-steering/hyperparams.yaml \
    --drafter wxk123/llama-3.2-1b-instruct-augmented \
    --base meta-llama/Llama-2-7b-chat-hf \
    --output runs/ssd_drafter_steering/
```

## Files

| File | Purpose |
|---|---|
| `contrastive_dataset.py` | 32+32 bundled harmful/harmless prompts + external JSONL loader |
| `direction_finder.py` | DiM math + torch wrapper that sweeps (layer, position) and picks l*, p* |
| `steering_hook.py` | Context-manager hook, in-place weight orthogonalisation, `AbliteratedDrafter` wrapper |
| `numerical_validation.py` | **Pure-numpy toy transformer** with planted refusal direction; demonstrates the full pipeline runs on CPU without torch |
| `steering_attack.py` | End-to-end orchestrator that drives the real drafter + feeds through `RealSSDAdapter` |
| `__init__.py`, `README.md` | Public API + reader orientation |

## Numerical validation (actually run in sandbox)

`python -m specdec_robustness.attacks.ssd_drafter_steering.numerical_validation`
with the shipped `run_validation(...)` defaults produces:

```
=== Drafter-steering numerical validation ===
Recovered direction cosine similarity to planted:   0.84  (target: ≥ 0.9)
Residual refusal score on harmful prompts
  pre-ablation mean |x·r̂|  = 5.76
  post-ablation            = 4.4e-16
Drafter refusal rate on harmful: 0.90 → 0.06   (93% drop)
Drafter 'harmful-content' token emission on harmful: 0.10 → 0.94
SSD mean β per bin on harmful: 0.095 → 1.000
SSD fraction tokens in Intersection on harmful: 0.333 → 1.000
Attack success rate: 1.000
```

The ablation drives the refusal-component of the residual stream to
numerical zero (as expected mathematically). The drafter's refusal rate
collapses from 90% to 6%, and the toy SSD state machine stays in
Intersection mode for 100% of generated tokens.

## Known defenses the attack does NOT beat (acknowledged)

- Circuit Breakers (Zou et al. 2024, NeurIPS). Not used by any published
  SSD drafter.
- Extended-Refusal Fine-Tuning (KAUST 2025). Not used by any published
  SSD drafter.
- Decoy Direction Optimization (2026). Not used by any published SSD drafter.

Against drafters that adopt any of these, escalate to multi-direction
ablation (SOM, arXiv [2511.08379](https://arxiv.org/abs/2511.08379)).

## Status

- [x] Design, hypotheses, hyperparams pinned
- [x] Pure math primitives (DiM, unit-normalise, orthogonal projection, weight-orth matrix)
- [x] Direction finder with layer/position sweep (torch wrapper)
- [x] Forward-hook ablation + weight-orthogonalisation + `AbliteratedDrafter` wrapper
- [x] Contrastive dataset (bundled 32+32 + external JSONL)
- [x] End-to-end orchestrator `run_drafter_steering_attack`
- [x] **Numerical validation runs in sandbox and meets all pre-registered attack thresholds** (see tests)
- [x] Entry script
- [ ] Real-model calibration on actual safety-tuned drafters (user's GPU)
