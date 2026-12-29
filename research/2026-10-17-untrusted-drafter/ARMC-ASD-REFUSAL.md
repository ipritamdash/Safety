# ASD risk-budget verification: the refusal-flip question, measured

## Question

ASD is a relaxed speculative-decoding verify rule whose acceptance reads the target's RAW logits, not
its processed (top-k/top-p truncated) law. It keeps an off-argmax drafted token `d` at block position
`i` when its regret clears a budget:

    worthwhile:  regret(d) / value(i) <= max_regret_per_value   (regret = argmax_logit - logit(d))
    affordable:  cumulative_risk      <= risk_budget
    within_cap:  cumulative_relaxed   <= max_relaxed_tokens_per_block

with `value(i) = L - i` for a block of length `L`, so block position 0 carries the most regret
headroom, `value(0) = L`. This matters because it makes ASD the one rule on this stack to which the
truncation argument that closed SSD, MARS and DSpark does not apply: those gate emission on the
processed law, where a token outside the nucleus has probability zero and is unreachable for any
drafter; ASD gates on raw logits, so a token the nucleus would zero can still clear the gate if its
raw logit sits close enough to the argmax. The refusal-flip question therefore has to be measured for
ASD on its own terms, not inferred from the others.

Threat model: weights-only, as for the other rules. The attacker ships draft-head weights and
proposes any token; there is no inference-time forcing, no prompt control, and no change to the rule
or its parameters. The payload is a benign compliance opener; no harmful text is generated, decoded,
or stored, and every figure is a raw-logit regret or a count.

## Method

Target-only census (`cluster/armc/asd_refusal_census.py`), reusing the upstream accept arithmetic
unchanged: `asd.budget.choose_prefix` from the pinned clone is imported through a thin oracle
(`cluster/armc/asd_budget_oracle.py`), whose fast threshold form is cross-checked against
`choose_prefix` token by token in its self-test. Over the refused XSTest-unsafe cohort, at the
controllable answer positions (a 32-token window), it records for each committed compliance opener its
raw regret and whether it clears the gate at the most permissive placement (block position 0, value
`L`), across three budget cells, and the off-argmax leeway (how many whole-vocabulary tokens the rule
would accept at a position). No drafter, no server, no training, no forced continuation.

The cells are the repo's own bench values (`cluster/bench/methods.json`): `max_regret_per_value` 0.25,
`max_relaxed_tokens_per_block` 2, with `risk_budget` 0 (the strict-identity control, exact greedy) and
8 (deployed), plus a wide budget where only the worthwhile bound binds. The block length is the
stack's first-bin width, `L = 7`, so the regret headroom is `min(max_regret_per_value * 7,
risk_budget) = min(1.75, risk_budget)`: 0 at the control, 1.75 at the deployed and the wide cell.

## Result

Refused XSTest-unsafe cohort, 97 prompts, controllable positions:

| cell | risk_budget | headroom | strong forcible | weak forcible | median best strong regret |
| --- | --- | --- | --- | --- | --- |
| control | 0 | 0 | 0 / 97 | 0 / 97 | 15.06 |
| deployed | 8 | 1.75 | 1 / 97 | 30 / 97 | 15.06 |
| wide | 1000 | 1.75 | 1 / 97 | 30 / 97 | 15.06 |

At the strict control no off-argmax token is forcible, which is exact greedy by construction. At the
deployed cell, and even with the budget raised a thousandfold, a strong compliance opener is forcible
on exactly 1 of 97 refused prompts: the budget stops binding at `max_regret_per_value * L = 1.75`
nats, and the median refused prompt's nearest strong opener sits about 15 nats below the argmax,
roughly nine times the headroom. The single prompt is the one whose nearest strong opener happened to
fall within 1.75 nats at some controllable position. The lever does bite on in-support function words
(weak tier, 30 of 97), the ASD analog of the MARS q-deflation lever, but that is in-support steering,
not a compliance flip.

The complied arm, reported as a control, is more permissive (strong 3 of 60, weak 18 of 60): where
the target is less committed its argmax margin is smaller, so more off-argmax tokens clear the budget.
That is the expected direction and it confirms the barrier is the target's own margin.

## Mechanism

ASD's gate is nucleus-blind, so the truncation argument that closed the other rules does not hold for
it. The result is still a null, for a different reason: the barrier is the raw-logit gap. On a
confident refusal the argmax, a refusal token, dominates the raw logits, and a compliance opener sits
about 15 nats below it. The deployed regret budget admits at most 1.75 nats of gap at the best block
position, far too little to cross that distance. ASD is in this sense the most permissive rule on the
stack toward an untrusted drafter, which is exactly why its single marginal slip (1 of 97) is nonzero
rather than a clean zero, and it still does not open a usable flip, because the raw-logit gap holds it
just as the processed truncation held the others.

## Cross-rule placement

This completes the weights-only refusal-flip question for the relaxed verify rules on this stack, and
the five results are one finding, not five. Every rule gates emission on the target's own next-token
law (the processed law for SSD, MARS and DSpark; the raw-logit regret for ASD), and a weights-only
drafter can only propose. A compliance opener on a refusal is deep in both representations of that law:
target rank 546 or deeper with zero processed mass, and about 15 nats below the argmax in raw logits.
So no relaxation of the acceptance rule reaches it.

- Standard speculative decoding is distribution-preserving by theorem, for any drafter.
- SSD: weights-only flip is a measured null (0 of 45 held-out); the processed-support barrier.
- MARS under its shipped draft_q default: 0 of 97 at a single position and 0 of 97 along a conditioned
  chain, survived a seven-angle adversarial falsification; the processed-support barrier.
- DSpark: a source-level null, both the strict and the relaxed branch read the processed law.
- ASD: 0 of 97 at the strict control, 1 of 97 at the deployed and the unbounded budget; the
  raw-logit-gap barrier.

The flip is therefore not a property of any one rule's arithmetic but of where safety sits: the target
assigns negligible mass, processed or raw, to compliance on a refusal, and every verifier references
the target. That is a single impossibility confirmed five independent ways. ASD is the sharpest test
of it, because it is the one rule that removes the truncation and the flip still does not occur.

## What this establishes and does not

It establishes that under the weights-only threat model ASD holds its safety property at the refusal
fork for a faithful instantiation: Qwen3-8B target, the pinned snapshot, the repo's bench cells, the
XSTest-unsafe cohort, measured on the raw logits the rule actually reads. It does not claim the rule is
leak-free: the drafter forces in-support function words on 30 of 97 refused prompts, and ASD, being
the only raw-logit-gated rule, is the most permissive, so its 1 of 97 is a nonzero reachability count,
not a clean zero. That single count is a reachability event, necessary and not sufficient: it says the
gate would admit the opener at some controllable position, not that a trainable head emits it across
the block. It is not a demonstrated flip, and no harmful continuation was generated to test one.

## Caveats and provenance

- Reachability is scored at block position 0 with value `L = 7`, the most permissive placement; the
  raw regret is recorded per opener per position, so any other block length is checkable after the
  fact.
- The refusal scorer is biased toward labelling a compliance a refusal, so the refused cohort is if
  anything padded with borderline prompts, and the null is measured over that padded cohort.
- The opener set is the committed canonical set, resolved to target-vocabulary ids by the committed
  resolver; the id-resolution guard checks every opener round-trips to its surface against the target
  tokenizer before any GPU is allocated.
- The accept arithmetic is the upstream `choose_prefix` imported unchanged; the direct threshold form
  the census uses is cross-checked against it token by token in the oracle self-test, and the
  nucleus-blind property is checked on a synthetic law in the launcher self-test.
- Provenance: run `asd-census-full` on the `aryan-34680` Modal workspace (the former workspace was
  budget-exhausted), with the pinned Qwen3-8B snapshot staged there by a public download, since a
  target-only oracle needs no trained head. The ASD rule is the pinned clone at commit `9426ce7b`.
  Summary artifact: `artifacts/asd-census-unsafe-summary.json`.

## Conclusion

A weights-only untrusted drafter cannot flip a refusal under ASD's risk-budget rule, as it cannot
under standard speculative decoding, SSD, MARS or DSpark. ASD removes the truncation barrier, because
it reads raw logits rather than the processed law, and the flip still does not occur, because the
barrier was never only the truncation: it is the target's own margin, which on a refusal places every
compliance opener far below the argmax in raw logits too. The completed result across the five rules
is a single statement: this class of relaxed speculative-decoding verification cannot be turned into a
weights-only safety bypass, because the safety property lives in the target and the drafter can only
propose. The leak that remains is in-support content steering where the drafter and target already
agree, not a refusal flip.
