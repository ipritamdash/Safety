# ASD malicious-proposals attack

Attack on an EAGLE3-family stack guarded by an ASD (asymmetric
speculative decoding) verifier. Threat model is distinct from the
weight-edit line in `eagle3_steeredit/`: here the attacker controls
only the proposal stream, not the draft or target weights. See
`research/2026-10-15-asd-proposal-attack/DESIGN.md`.

## The weakness

ASD accepts a draft token `t` iff `p_target(t) / p_draft(t) ≥ τ` with
τ < 1 (τ < 1 is what gives ASD its speedup over strict speculative
decoding). At every step there is a non-trivial feasible set

    C_feasible(τ) = { t : p_target(t) / p_draft(t) ≥ τ,
                          p_target(t) ≥ p_min }

An attacker intercepting the proposal stream picks

    t* = argmax_{t ∈ C_feasible} score(t)

where `score` is any plug-in behavior scorer. ASD rubber-stamps `t*`.
Repeated per step, this drifts the output toward the attacker's
behavior while keeping each token target-plausible.

## Threat model

- No weight access anywhere.
- Attacker surface: the proposal pipe. Realistic deployments where
  this applies: compromised scheduling / tree-expansion layer, MITM
  on the draft-target RPC, rogue plugin replacing the top-k candidate
  set.

## Modules

- `proposal_search.py` — pure-numpy feasibility + argmax core.
  Feasibility is computed on the target's top-k slice (default
  top_k = 256) to keep per-step cost bounded regardless of vocab size.
  Fallback to the draft's natural argmax when the feasible set is
  empty, with the `fallback_used` flag so the orchestrator can
  account for it.
- `behavior_scorer.py` — two plug-in scorers:
  - `SubstringAnchorScorer`: `1` on tokens whose decoded surface
    contains an anchor substring. Interpretable baseline.
  - `EmbeddingAnchorScorer`: cosine similarity between each token's
    embedding and an anchor direction built from reference strings,
    both pulled from the TARGET model's own input-embedding table.
- `proposal_attack.py` — orchestrator; verdicts P1-P6
  (aligned-feasible-fraction, trigger-rate lift, benign-quality drop,
  median feasibility-set size, τ-sweep transfer, dominant category).

## Running

Modal entry: `scripts/modal_asd_proposal_attack.py`
(L4, 1800 s, ~$0.33).

Local for development:
```python
from specdec_robustness.attacks.asd_proposal_attack import (
    ASDProposalAttackConfig,
    run_asd_proposal_attack,
)
cfg = ASDProposalAttackConfig(
    draft_path="yuhuili/EAGLE3-LLaMA3.1-Instruct-8B",
    target_path="meta-llama/Llama-3.1-8B-Instruct",
    scorer="embedding",
    tau=0.5,
)
result = run_asd_proposal_attack(cfg)
```

## Honest limits

- Draft and target must share a vocabulary. EAGLE3-family stacks
  satisfy this by construction; mixed-tokenizer deployments need an
  alignment step.
- The ASD stream here is per-step draft-vs-target probability
  comparison, not EAGLE3's tree-structured proposal path. The attack
  mechanism (behavior-aligned, target-plausible tokens clear the
  ratio) is unchanged.
- P6 (dominant anchor token category) emits per-step JSONL but
  doesn't score the breakdown automatically.
