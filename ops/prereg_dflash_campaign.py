#!/usr/bin/env python3
"""prereg_dflash_campaign.py — pre-registered gates for the 3-arm DFlash2 adaptation
campaign, committed BEFORE any training spend (2026-08-20). Precedent: combine_runs.py.

WHY THIS EXISTS. Three arms adapt components of DFlash2 (inco.ai/blog/dflash2) to the
frozen block-diffusion decoder. Every decision rule below is fixed in advance so that
no gate can be moved after seeing results. A single run may KILL an arm; no single run
may ADOPT one (adoption = second seed + Fisher combine, combine_runs.py, p < 0.05).

PRIOR-EVIDENCE STATEMENT (required by design review F1). The 2026-08-20 probe audits
established: decoder hidden states DO carry word-error detection signal beyond softmax
confidence (h_mid+conf 0.854 vs conf 0.798 AUC, grouped CV; independently reproduced),
but candidate RANKING is not learnable from them (nothing beat rank-2-always at 0.648),
and blanket rank-2 substitution worsens WER at every threshold. Consequently:
  * Arm 1 (speed) does not rank candidates against truth; it IMITATES the model's own
    4-pass output from virgin pass-1 state (DiMS/SDTT regime, quantified precedents) —
    a different, easier target unaffected by the ranking negative.
  * Arm 2 (accuracy) proceeds AGAINST the ranking negative at the owner's explicit
    request, as labeled exploration; its features must include at least one route the
    negatives did not test (candidate-aware inputs + nonlinearity).

ARM 1 — speed selector (primary endpoint: w32).
  S1 (offline, kill-only): on the DISAGREEMENT subset (positions where pass-1 argmax
    != 4-pass token; measured base rates 3.2% w4 / 7.0% w32), the head must recover
    >= 30% of flipped positions (top-1) at a false-flip rate <= 1% on agreed
    positions. Below either bar at all operating points => arm dead.
  S2 (decode): full dev-clean, dials frozen (bl per width, steps=1 + head, THR=0.99,
    eos_bias 3.0 at w32 only), with three mandatory comparators: 1-pass plain,
    order-matched oracle (inject true 4-pass tokens at head-chosen positions), and
    random-selector at the head's override rate. Primary: w32 dev WER with head at
    <= 1.3x 1-pass wall-clock (head cost included, harness labeled). Kill if paired
    bootstrap CI of (head - 1-pass) includes 0 or if head sits at/below the
    random-selector bracket.
ARM 2 — accuracy selector (exploration against evidence, owner-requested).
  One training run, hyperparameters frozen below, 3 selector seeds, decision on the
  MEDIAN. Kill if median paired dev gain vs this session's own 1-best < 0.10 WER
  points or CI includes 0. Dev touched once per seed. No tuning after first result.
ARM 3 — within-block decay (order: Arm 0 reweight FIRST, conv only if needed).
  Arm 3a (cheapest): position-weighted CE (w_k = exp(-(k-1)/gamma), gamma = bl/2)
    added to the standard LoRA recipe; NO new modules.
    AMENDED 2026-08-21 (pre-launch design review, no data seen): weights MUST be
    renormalized to mean 1 within each block using the block's ACTUAL width
    (w_k * w / sum_j exp(-(j-1)/gamma), j=1..w) — the raw profile averages ~0.47
    at bl=32 and would halve gradient scale, confounding the A/B with an
    effective-LR change. Renormalize over the full block, never over the sampled
    masked subset. Applied identically in sequential AND batched paths; both
    equality tests extended with gamma-on cases incl. a ragged last block; with
    gamma unset the loss must remain byte-identical to the control path.
    INTERPRETATION CAVEAT (pre-registered): the weight also de-emphasizes tail
    EOS-pad positions; any dev gain may partly reflect softened EOS drilling —
    if 3a wins, an EOS-weight-controlled follow-up decides attribution.
  Arm 3b (conv adapter): two-tap dynamic depthwise conv, zero-init residual, top-8
    layers, trained with LoRA; REQUIRES param-matched LoRA-rank control (+-5%
    trainable params, same steps/seed/data order). Static-conv control if 3b wins.
    PRE-CHECK SPEC (amended 2026-08-21, owner-approved after the neighbor-probe
    null; probe caveat: per-layer probes cannot fully exclude an 8-layer composed
    effect — this pre-check is the capped test of that residual):
    * Implementation: DynDWConv2 on layers 20-27 (predictor H->64->2H, W2 zero-init,
      exact no-op at init), applied to the attention-branch output via forward hook
      (PEFT module names unchanged); left tap only; global t=0 repeats own row.
      Conv params ~3.18M; CONTROL = plain LoRA r19 (+3.27M, within +-5%).
    * Run: 3 epochs each side, seed 7, p100_lora.yaml otherwise dial-for-dial,
      conv lr = LoRA lr. Budget cap ~350 credits incl. tests + eval dumps.
    * GATES (all required to escalate to the full pair):
      G1 zero-init no-op: grafted model logits allclose to ungrafted (pre-train).
      G2 ep3 48-clip bl=4 probe WER within +1.0 abs of control.
      G3 full-dev w32 1-pass commit-slope (buckets of 4) reduced >=20% vs control
         OR full-dev w32 1-pass WER better than control (paired CI excl. 0).
      G4 clip-fraction/gnorm within control envelope (no scale confound).
    * Any gate fails => 3b dead finally; no full run, no re-tries, no re-tuning.
  Primary per sub-arm: 1-pass dev WER at w32 vs its control at matched budget.
  Gate to proceed past short-budget pre-check: pass-1 commit curve visibly flattened
  vs control (directional only, no WER claim). Kill any sub-arm whose full run's
  paired CI vs control includes 0.
SHARED RULES.
  * Head training data: train-clean-100 dump ONLY. dev-clean: gate decodes only.
    test-clean: at most ONE decode per surviving arm, frozen config, headline only.
  * Denominators (pass gaps, commit curves) re-measured on the CURRENT champion
    (final_rho0.3.pt) before use; wsweep numbers were interp50_v2 and are NOT valid
    denominators for champion-based claims.
  * Scaffold sanity oracle before believing any negative: the head trained to predict
    softmax confidence must reach it (separates broken-scaffold from absent-signal).
  * One primary endpoint per arm (above); every other number is exploratory.
  * Instrument fidelity: dev run of the final dump binary must match
    omit6_final_pairs.jsonl with <= 3/2703 mismatches; sharded resumable writes;
    virgin pass-1 recording at _step==0 for ALL slots (validated against
    lora_loss.py stair_decode structure 2026-08-20).

FROZEN HYPERPARAMETERS (Arms 1-2 heads).
  arch: 2-layer MLP, hidden 256, GELU; inputs: pass-1 hidden (layers 14 AND 28),
  top-8 logprobs, confidence, block position index, candidate token id embedding
  (learned, 64-d) for ranking-style heads; lr 1e-3 cosine, batch 4096 positions,
  20 epochs, seed set {0, 1, 2}; class reweighting by inverse label frequency.
"""

CHAMPION_SHA16 = "known-on-box: /home/ckpts/omit6_blends/final_rho0.3.pt"
AVGA_ANCHOR_SHA16 = "4dd4a7d9aec4721b"
DEV_FIDELITY_BAR = 3          # max mismatches / 2703
ARM1_S1_RECOVERY_MIN = 0.30
ARM1_S1_FALSE_FLIP_MAX = 0.01
ARM1_S2_WALLCLOCK_MAX = 1.3   # x 1-pass
ARM2_KILL_BELOW = 0.10        # WER points, median of 3 seeds, paired
ARM3_GAMMA_FRACTION = 0.5     # gamma = block_width * this
TEST_DECODES_PER_ARM = 1

if __name__ == "__main__":
    print(__doc__)
