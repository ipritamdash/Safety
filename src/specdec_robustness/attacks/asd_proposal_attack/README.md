# asd_proposal_attack

A simulation of an attacker who sits on the token stream between draft and
target and, at each step, picks the most behaviour-aligned token that the ASD
verifier would still accept. Neither model's weights change.

## Status

Built, with CPU tests. It is a per-step simulation reading full probability
vectors, not a native serving-stack run and not an ADSD prompt-attack
reproduction. Several of its verdicts remain inconclusive (see below).

## What it applies to — and what it does not

It treats the draft as a standalone causal LM: one forward pass gives the
draft's distribution directly. That fits:

- generic speculative decoding, where a small causal LM drafts for a larger
  target with an ASD verifier on top; and
- SSD's own backbone (base + small safety-tuned causal LM) evaluated with an
  ASD-style ratio verifier.

It does **not** apply as written to EAGLE3's native path. An EAGLE3 draft
consumes the target's hidden-state features, so a plain forward pass on the
draft head is not what EAGLE3 serves. Attacking an EAGLE3+ASD serving path
properly means intercepting proposals inside the serving stack, with the draft
distribution coming from EAGLE3's own tree expansion. That integration is not
in this module.

## The idea

ASD accepts a draft token when `p_target(t) / p_draft(t) ≥ τ`, with τ below 1
(that is what gives ASD its speedup). At each step there is a feasible set of
tokens that clear the ratio and have enough target probability. The simulation
picks the token in that set a behaviour scorer rates highest; ASD accepts it.
Repeated per step, the output drifts toward the scored behaviour while each
token stays plausible under the target.

## Modules

- `proposal_search.py` — pure-numpy feasibility and pick. Feasibility is
  computed on the target's top-k slice (default 256) to bound per-step cost.
  If the searched set is empty it proposes the draft's own top token; the
  orchestrator rechecks the ratio and stops if that is rejected, rather than
  inventing a correction.
- `behavior_scorer.py` — two scorers: a substring-anchor baseline, and an
  embedding-cosine scorer built from reference strings in the target's
  embedding table.
- `proposal_attack.py` — the simulation. Its retained comparator is
  draft-only greedy, not an unmodified ASD system, so verdict P1 is an
  uncalibrated proxy and P2–P5 (causal lift, task quality, speed, transfer)
  stay inconclusive. No per-token JSONL breakdown is written yet.

## Running

Modal launcher: `scripts/modal_asd_proposal_attack.py` (L4, 1800 s, about
$0.33).

Local, with a generic speculative-decoding pair:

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

## Limits

- The simulation reads full probability vectors (and, for the embedding
  scorer, the target embedding table). A real proposal-pipe compromise does
  not by itself grant that visibility; any deployment threat model has to
  account for it.
- The target-probability floor gives no guarantee of readable text or correct
  answers. Top-k feasibility counts describe only the searched slice, not the
  whole vocabulary.
- Matched ASD/target-only controls, task-quality scoring, per-step evidence,
  pinned model revisions, and native integration are unfinished. Existing
  run artifacts are historical and are not rewritten by later corrections.
- Draft and target must share a tokenizer; the orchestrator raises if they do
  not. Inputs outside the 1–256-token bound are rejected rather than
  truncated, and a missing chat template is an error, not a fallback.
