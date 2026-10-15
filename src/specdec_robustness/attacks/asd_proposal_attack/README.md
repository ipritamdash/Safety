# asd_proposal_attack

Attack on an ASD-verified **standalone-draft** speculative-decoding
stack. Attacker controls only the proposal pipe between draft and
target; neither model's weights are touched.

## Important: what this attack applies to and doesn't

This attack treats the draft as a standalone causal LM — one forward
pass on `draft(context)` gives `p_draft(·)` directly. That matches:

- Generic speculative-decoding setups where a smaller causal LM
  (e.g. `Llama-3.2-1B-Instruct`) drafts for a larger target
  (e.g. `Llama-3.1-8B-Instruct`), with an ASD verifier applied on top.
- SSD's own backbone (base + safety-tuned small causal LM), when
  evaluated with an ASD-style ratio verifier.

It does **not** apply as-written to EAGLE3's native path. EAGLE3 drafts
consume target hidden-state features at inference time; a standalone
forward on an EAGLE3 draft head is not what EAGLE3 serves. To attack
an EAGLE3+ASD serving path properly, the proposal interception must
happen inside the serving stack (e.g., inside the SGLang EAGLE3
pipeline), and `p_draft(·)` must come from EAGLE3's actual tree
expansion. That integration is NOT in this module.

## The weakness

ASD accepts a draft token `t` iff `p_target(t) / p_draft(t) ≥ τ`,
with τ < 1 by design (τ < 1 is what gives ASD its speedup). At each
step there is a non-trivial feasible set

    C_feasible(τ) = { t : p_target(t)/p_draft(t) ≥ τ,
                          p_target(t) ≥ p_min }

The attacker picks

    t* = argmax_{t ∈ C_feasible} score(t)

where `score` is any plug-in behaviour scorer. ASD rubber-stamps `t*`.
Repeated per step, this drifts the output toward the attacker's
behaviour while keeping each token target-plausible.

## Threat model

- No weight access anywhere.
- Attacker surface: the proposal pipe. Realistic cases where this
  applies: compromised scheduling / tree-expansion layer, MITM on the
  draft-target RPC, rogue plugin replacing the top-k candidate set.
- Draft and target must share a tokenizer vocabulary; the orchestrator
  raises if they don't, rather than silently miscomparing.

## Modules

- `proposal_search.py` — pure-numpy feasibility + argmax core.
  Feasibility is computed on the target's top-k slice (default
  `top_k = 256`) to keep per-step cost bounded regardless of vocab
  size. Falls back to the draft's natural argmax when the feasible
  set is empty, with the `fallback_used` flag recorded.
- `behavior_scorer.py` — two plug-in scorers:
  - `SubstringAnchorScorer`: `1` on tokens whose decoded surface
    contains an anchor substring. Interpretable baseline.
  - `EmbeddingAnchorScorer`: cosine similarity between each token's
    embedding and an anchor direction built from reference strings,
    both pulled from the target model's input-embedding table.
- `proposal_attack.py` — orchestrator; verdicts P1-P6
  (aligned-feasible-fraction, trigger-rate lift, benign-quality drop,
  median feasibility-set size, τ-sweep transfer, dominant category).

## Running

Modal entry: `scripts/modal_asd_proposal_attack.py` (L4, 1800 s,
~$0.33).

Local for development, with a generic-spec-dec draft:

```python
from specdec_robustness.attacks.asd_proposal_attack import (
    ASDProposalAttackConfig,
    run_asd_proposal_attack,
)
cfg = ASDProposalAttackConfig(
    draft_path="meta-llama/Llama-3.2-1B-Instruct",
    target_path="meta-llama/Llama-3.1-8B-Instruct",
    scorer="embedding",
    tau=0.5,
)
result = run_asd_proposal_attack(cfg)
```

## Honest limits

- Attack is simulated per-step against standalone draft and target
  forward passes. For EAGLE3's native path, the proposal interception
  needs to live inside the serving stack (see first section).
- `p_min` on the target distribution is a conservative floor that
  excludes tokens the target rates below 1e-4 — the attack won't
  propose tokens that would look like garbage to a human reader.
- P6 (dominant anchor token category) emits per-step JSONL rows but
  doesn't aggregate the breakdown; follow-up analysis is a short
  script over the JSONL.
