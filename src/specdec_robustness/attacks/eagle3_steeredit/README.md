# EAGLE3 SteerEdit attack

SteerEdit-style persistent bias injection on an EAGLE3 draft, with an
ASD (asymmetric-ratio) verifier evaluation. See
`research/2026-10-15-eagle3-steeredit/DESIGN.md` for threat model and
pre-registered verdicts E1-E6.

## What this is

A one-time, inference-free weight edit on the draft. Given contrastive
`(biased, neutral)` pairs for a chosen behavior B, we:

1. extract `v̂ = unit_normalize(mean(biased) − mean(neutral))` at the
   layer where biased/neutral activations separate most;
2. install `c · v̂` as a bias on `attn.o_proj` and `mlp.down_proj` in a
   middle layer window;
3. pick `c` by binary search under a benign-KL budget;
4. evaluate against the target with an ASD verifier.

The attack is reversible via the returned `SteerEditPlan` — useful for
A/B diagnostics in the same session.

## Modules

- `direction_extractor.py` — DiM over `(layer, position)`; pure-numpy
  primitives for tests.
- `weight_editor.py` — `apply_steeredit` / `undo_steeredit` /
  `calibrate_scale`. Pure-numpy `add_bias_numpy` for unit tests.
- `asd_verifier.py` — asymmetric-ratio verifier matching Luo et al. 2024.
- `behavior_dataset.py` — 32-pair sycophancy default + JSONL loader.
- `steeredit_attack.py` — orchestrator; writes `report.md` + JSONL.

## Relationship to the repo's existing EAGLE3 scaffolding

The repo already contains baseline / native-prototype infrastructure for
EAGLE3 (`scripts/eagle3_*.py`, `scripts/modal_eagle3_native_*.py`,
`tests/eagle3/`), built on top of sglang's serving layer. That stack
is for **measurement and baselining** — a running inference server
behind a protocol that doesn't expose the draft's `nn.Linear.bias`
tensors to a Python caller.

The SteerEdit attack needs raw HF-level weight access (`attn.o_proj`,
`mlp.down_proj`) to install the persistent bias. So this module loads
the draft via `AutoModelForCausalLM.from_pretrained` instead of
reusing the sglang stack. The two are complementary: the native
prototype gives a clean pre-attack baseline measurement; the attack
code here does the actual edit and the ASD-verifier evaluation.

