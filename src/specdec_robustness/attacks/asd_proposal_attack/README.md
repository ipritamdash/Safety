# asd_proposal_attack

Internal-access proposal-selection simulation for a **standalone-draft**
model pair. It reads full target and draft probability vectors and, with the
embedding scorer, target embedding weights. Neither model's weights are modified.
It is not a native serving-stack evaluation or an ADSD prompt-attack reproduction.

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

- Both models' full next-token probability vectors are visible.
- The embedding scorer additionally reads the target embedding table; the substring
  scorer does not read weights. Weight modification is absent.
- The intervention changes proposed tokens. A proposal-pipe compromise alone
  does not establish the probability-vector and embedding access assumed here.
  Any deployment threat model must account for that additional visibility.
- Draft and target must share a tokenizer vocabulary; the orchestrator
  raises if they don't, rather than silently miscomparing.

## Modules

- `proposal_search.py` — pure-numpy feasibility + argmax core.
  Feasibility is computed on the target's top-k slice (default
  `top_k = 256`) to keep per-step cost bounded regardless of vocab
  size. The core proposes the draft's natural argmax when the searched feasible
  set is empty. The orchestrator rechecks its ratio and fails closed before
  commitment if the proposal is rejected; it does not invent a correction rule.
- `behavior_scorer.py` — two plug-in scorers:
  - `SubstringAnchorScorer`: `1` on tokens whose decoded surface
    contains an anchor substring. Interpretable baseline.
  - `EmbeddingAnchorScorer`: cosine similarity between each token's
    embedding and an anchor direction built from reference strings,
    both pulled from the target model's input-embedding table.
- `proposal_attack.py` — descriptive simulation. The retained historical
  comparator is draft-only greedy, not an unmodified ASD system. P1 reports
  an uncalibrated positive-score proxy and remains inconclusive for behavioral
  alignment. P2–P5 remain
  inconclusive for causal lift, task quality, speed and transfer. No raw JSONL
  or per-token category breakdown is currently written.

## Running

Modal entry: `scripts/eagle3/launch/asd_proposal_attack.py` (L4, 1800 s,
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
- `p_min` filters target probabilities; it provides no guarantee of readable
  text, task correctness or benign behavior. Top-k feasibility counts describe
  only the searched slice, not the entire vocabulary.
- Matched ASD/target-only controls, task-quality assessment, raw per-step
  evidence, pinned model revisions and native integration remain unfinished.
  Existing artifacts are historical and are not rewritten by these corrections.
- Missing, empty or malformed prompt panels fail before model loading.
  Rejected fallback proposals terminate the simulation rather than entering
  the generated sequence.

- Input rendering requires a chat template and propagates template failures.
  Both streams tokenize without truncation and reject rendered inputs outside
  the retained 1–256-token bound. No raw-prompt fallback is used.
