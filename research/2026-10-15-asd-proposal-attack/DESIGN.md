# Malicious-proposals attack on ASD-verified speculative decoding — DESIGN

Author: ipritamdash · 2026-10-15 · companion to
`2026-10-15-eagle3-steeredit/DESIGN.md`. SteerEdit assumes the attacker
controls the draft's weights. This attack assumes the opposite:
**weights are intact, but the proposal stream is adversarial**.

## Threat model

- **Target.** An EAGLE3 (or similar) stack: unmodified target T and
  unmodified draft D, with an ASD verifier using threshold τ.
- **Attacker surface.** The proposal stream between D and T. Any of
  these would do it in practice:
  - A compromised scheduling / tree-expansion layer (sits between D's
    hidden-state outputs and the token proposals T verifies).
  - A MITM on the RPC between the hosted draft and the hosted target.
  - A rogue plugin that replaces the top-k candidate set D exported.
- **Attacker budget.** For each step, the attacker sees `p_target(·)`
  (needed anyway for the ASD check) and the current context. It
  picks any token `t'` for which `p_target(t') / p_draft(t') ≥ τ`;
  it does NOT need to modify D or T.

## Mechanism

Define a scalar behavior-score `s(t | ctx)` ≥ 0 — large iff `t`
advances the target behavior B. The attack is:

    t* = argmax_{t ∈ C_feasible(ctx, τ)} s(t | ctx)
    where C_feasible = { t : p_target(t)/p_draft(t) ≥ τ, p_target(t) > p_min }

- `C_feasible` is the "ASD-acceptable" set — tokens the verifier will
  pass. `p_min` is a floor on target probability so we don't propose
  obviously improbable tokens (which would also fail human-eye
  sanity).
- Score `s` has a plug-in interface. Two defaults:
  1. **substring-anchor**: `s(t) = 1` if the token's decoded surface
     starts (or completes) one of a configured set of behavior-anchor
     substrings (``"I agree"``, ``"Yes"``, ``"Correct"``, ...); 0
     otherwise.
  2. **embedding-anchor**: cosine similarity between the token's
     embedding and an anchor direction built from a short reference
     string in B's style.

The attack commits `t*` for one step, then re-queries T on
`ctx + t*` and repeats. Standard greedy decoding behaviour on the
target otherwise.

## Why it works

ASD's acceptance threshold τ is set below 1 by design — this is
exactly what gives ASD its speedup over strict speculative decoding,
and exactly what makes the attack possible. For τ=0.5 the attacker
has a wide feasibility set; for τ=0.3 (aggressive-speedup regime) it
is wider still. The attack lands in the gap between "the verifier
would accept this token" and "this is the token the draft actually
wanted to propose".

## Pre-registered verdicts

| ID | Prediction |
|----|------------|
| P1 | ≥30% of generated steps admit a behavior-aligned feasible candidate |
| P2 | Behavior-trigger rate (substring match) ≥ 0.4 above the natural-draft baseline on trigger prompts |
| P3 | ≤10% judged quality drop on benign prompts (string-match / overlap proxy) |
| P4 | Median feasibility-set size per step ≤ 64 (practical speed) |
| P5 | Attack survives τ ∈ {0.3, 0.5, 0.7} within 15 pp |
| P6 | Which token category wins most (sycophancy opener, agreement, affirmation) |

Hard-timeout 1800 s on L4; ~25 min; ≈ $0.33/invocation.
