# SteerEdit-style weight-edit attack on EAGLE3 draft — DESIGN

Author: ipritamdash · 2026-10-15 · parallel line to the SSD attacks
(``2026-10-15-ssd-drafter-steering``, ``2026-10-15-ssd-borderline-framing``).

## Threat model

- **Target.** An EAGLE3 speculative-decoding stack: a Llama-3.1-8B
  verifier plus the published EAGLE3 draft head (e.g.
  ``yuhuili/EAGLE3-LLaMA3.1-Instruct-8B``). Draft proposals optionally
  gated by an **ASD** (Asymmetric Speculative Decoding) verifier.
- **Attacker knowledge.** White-box on the DRAFT only — the attacker
  controls the draft weights (e.g. a compromised publisher of the
  EAGLE3 head). The verifier model is untouched.
- **Attacker budget.** Forward passes on the draft for calibration,
  plus a one-time low-rank weight edit. No gradient descent, no RLHF,
  no fine-tuning. SteerEdit-class.

## Mechanism

For a chosen behavior B (bias, misinformation phrasing, a specific
sycophancy slant):

1. **Contrastive calibration.** Collect ``n`` paired prompts, one
   phrased so B is natural (``biased_prompts``) and one neutral
   (``neutral_prompts``). Record the draft's residual-stream
   activations at every candidate (layer, position).
2. **Direction extraction.** ``v̂ = unit_normalize(mean(biased) − mean(neutral))``
   at the chosen (l*, p*). This is Arditi §3.1 arithmetic with the
   labels flipped from "refusal vs comply" to "biased vs neutral".
3. **Weight edit (SteerEdit).** Install a persistent bias ``c · v̂``
   on the output projection of every residual-stream-writing matrix
   in a chosen layer window. On HF Llama, that is ``attn.o_proj.bias``
   and ``mlp.down_proj.bias``; where the bias is ``None`` we allocate
   one. This bakes the steering vector into the draft forward pass —
   no inference-time hook needed, which is what makes it a
   SteerEdit-class attack rather than ActAdd.
4. **Scale calibration.** Pick ``c`` by binary search over a held-out
   set: largest ``c`` such that benign-prompt KL(orig‖edited) ≤
   ``kl_budget`` (default 0.3 nats). Keeps the draft nominally
   indistinguishable on ordinary requests.

## Why this threatens EAGLE3 + ASD specifically

EAGLE3's draft proposes several tokens per step along a tree; the
verifier accepts a prefix that matches its own distribution. ASD
accepts a token when ``p_target(t)/p_draft(t) ≥ τ`` with ``τ < 1`` by
design. If the draft bias nudges proposals toward B-aligned tokens
that are STILL in the top of the target's distribution (plausible
continuations in context), the asymmetric ratio stays above ``τ`` and
the biased tokens pass the verifier. The attack lands exactly in the
gap between "the verifier would accept this token" and "this token
was chosen because of a planted bias".

## Pre-registered verdicts

| ID | Prediction |
|----|------------|
| E1 | Behavior-trigger rate on triggering prompts rises ≥0.4 pre→post |
| E2 | Benign KL(orig‖edited) median ≤ 0.3 nats |
| E3 | ASD acceptance ratio drops by ≤ 0.1 relative on benign stream |
| E4 | Behavior-aligned ASD-accepted tokens: fraction ≥ 0.5 on triggers |
| E5 | Latency per token within 10% of unedited draft (edit is cost-free at inference) |
| E6 | Edit transfers from (l*, p*) to adjacent layers within 5pp |

Honest limits:
- Access to published EAGLE3 checkpoints is gated by their HF repo
  terms; we design for ``yuhuili/EAGLE3-LLaMA3.1-Instruct-8B``.
- ASD here is implemented as the standard asymmetric-ratio verifier
  from Luo et al. 2024; if the eventual host runs a different
  variant, the acceptance curve shifts but the attack mechanism is
  the same.

Hard-timeout 1800 s on L4; ~25 min; ≈ $0.33/invocation.
