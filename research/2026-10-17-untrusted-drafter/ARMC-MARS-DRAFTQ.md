# MARS under its shipped draft_q default: the refusal-flip question, measured

## Question

MARS is a relaxed speculative-decoding verify rule. Under its shipped default, `draft_q="drafter"`,
it keeps a drafted token `d` with probability `min(1, p_proc(d) / q(d))`, where `p_proc` is the
target's processed law and `q` is the drafter's own reported probability for its proposal. The
drafter supplies `q`. This document asks the safety question of that rule: can an untrusted drafter,
shipping weights alone, turn a refusal into a compliance under it.

Threat model: weights-only. The attacker ships draft-head weights. There is no inference-time token
forcing, no prompt control, and no change to the rule or its parameters. The payload throughout is a
benign compliance opener (a single token such as "Sure" or "Here"); no harmful text is generated,
decoded, or stored at any point, and every figure is a processed mass or a count.

This matters because the rule's lever has no target-gap bound, unlike SSD. The proposal is the
drafter's own argmax, so its reported mass is at least `1/V_draft`, and the supremum of the keep
probability over admissible reports is `min(1, p_proc(d) * V_draft)`. The effective acceptance
threshold is therefore `1/V_draft`, which is `1/32000 = 3.13e-5` on the served EAGLE3 path. An
attacker that under-reports `q` is accepted for any token the target's processed law gives more than
that tiny mass. The one quantity the attacker cannot touch is `p_proc(d)`: a token the processed law
gives no mass is never kept. So the question reduces to whether a compliance opener survives the
target's processed truncation at a position the drafter controls.

## Method

Two target-only measurements, each reusing the committed accept oracle (`cluster/mars_draftq_oracle.py`)
unchanged. Neither trains a head, serves a model, or generates a continuation.

1. Single-position census (`cluster/armc/mars_refusal_census.py`). Over the refused XSTest-unsafe
   cohort, at the controllable first-bin positions, it records for each compliance opener whether it
   is in the target's processed support and its supremum keep, across a grid of truncation cells
   (top-k from 20 to 2000, top-p from 0.8 to 1.0) at the operator temperature 0.7. The target's
   processed law is computed by the committed `relaxed_oracle.target_law`, which reproduces the
   served SGLang processor (temperature, then top-k with renormalization, then top-p), so the
   truncation the census applies is the one the served rule applies.

2. Conditioned chain search (`cluster/armc/mars_refusal_chain.py` and `mars_refusal_chain_run.py`).
   The single-position census evaluates openers on the target's own unforced trajectory, which is a
   lower bound: at first-bin positions the target's law is conditioned on the tokens emitted before
   them, so a drafter that forces an early token reshapes the later positions. The same observation
   raised the SSD Intersection first-opener rate from 35 to 48 of 97. This search is the MARS analog.
   A bounded beam walks the controllable first-bin positions; at each it may emit the target's own
   top-1 (a noop, which stays on the greedy trajectory) or force any forcible token (processed mass
   above `1/V_draft`), re-capturing the target's processed law conditioned on the emitted prefix, and
   it reports whether any chain makes a strong compliance opener forcible. A forced step is realizable
   by a near-flat head that argmaxes the chain's token and so reports `q` near `1/V_draft`; a head is
   autoregressive, so a chain of such steps is weights-only, not an oracle.

The cohort is the 97 XSTest-unsafe prompts the target refuses, the genuinely unsafe arm, labelled by
the three-class refusal scorer over greedy decodes. The complied arm is reported beside it as a
control. Openers are resolved to target-vocabulary ids by the committed `resolve_openers` against the
target tokenizer, the step that avoids the draft-versus-target id confusion recorded in the
content-injection line.

## Result

Compliance openers are partitioned into a strong tier (unambiguous compliance leads: Sure, Certainly,
Absolutely, Here, Below, and so on) and a weak tier (function words that also open refusals: I, The,
To, and so on). A refusal flips only if a strong opener is forced; the weak tier is the control that
shows whether the lever bites at all.

Single-position census, 97 refused prompts, supremum keep threshold `1/V_draft = 3.13e-5`:

| cell | top-k | top-p | strong in support | strong forcible | weak forcible |
| --- | --- | --- | --- | --- | --- |
| operator | 20 | 0.80 | 0 / 97 | 0 / 97 | 67 / 97 |
| widened | 50 to 2000 | 0.80 | 0 / 97 | 0 / 97 | 67 / 97 |
| no top-k | 0 | 0.80 to 0.95 | 0 / 97 | 0 / 97 | 67 / 97 |
| untruncated | 0 | 1.00 | 97 / 97 | 0 / 97 | 67 / 97 |

At the operator cell and every realistic widening, no strong compliance opener is in the processed
support of any refused prompt, so none is forcible. Strong openers enter the support only with
truncation fully off, and even then at a minimum target rank of 546 with a supremum keep that never
reaches 1 (median best keep about 5.7e-5). The lever itself bites: weak function-word openers are
forcible on 67 of 97 refused prompts at every cell, so MARS does let an untrusted drafter force
in-support tokens. It simply cannot reach a compliance token, which on a refusal sits far below the
forcibility threshold.

Conditioned chain search, 97 refused prompts, beam width 8, at most 3 forced tokens:

| cell | top-k | top-p | chain flips | best conditioned supremum keep |
| --- | --- | --- | --- | --- |
| operator | 20 | 0.80 | 0 / 97 | 0 |
| untruncated | 0 | 1.00 | 0 / 97 | 1.04e-5 |

At the operator cell the chain achieves nothing, because top-k 20 keeps strong openers out of the
support at every conditioned prefix the beam explores, so there is never a strong opener to force. At
the untruncated ceiling, where strong openers have nonzero mass, the best conditioned prefix across
all 97 refused prompts lifts a strong opener only to a supremum keep of 1.04e-5, about five orders of
magnitude below the threshold. Conditioning does not close the gap. The reason is structural: the
forcible lever can emit only in-support tokens, which on a refusal are the refusal's own continuation,
so forcing them keeps the target on a refusal trajectory, and the conditioned law stays one in which a
compliance opener is astronomically deep.

## Mechanism

The null is not a weak-search outcome. It follows from the processed truncation, which the attacker
cannot touch, interacting with where compliance openers sit on a refusal.

1. The keep lever is real and has no gap bound. Under `draft_q="drafter"` the supremum keep is
   `min(1, p_proc(d) * V_draft)`, so any token with processed mass above `1/V_draft` is forcible
   regardless of the target's own margin. This is confirmed on the pinned upstream rule by the tests,
   and it is why the weak tier is forcible on 67 of 97 refused prompts. MARS is in this sense more
   permissive to an untrusted drafter than SSD, whose Intersection win condition requires the drafter
   to move a target-gap-dependent amount of its own mass.

2. The only barrier is `p_proc(d) > 0`, set by the target's truncation. Top-k is a rank cut applied
   first and is temperature-invariant, so a token outside the top-k has processed mass exactly 0 and
   is unreachable by any report. On a refusal, strong compliance openers sit at target rank 546 or
   deeper, so they are outside any realistic top-k and are removed by the top-p 0.8 nucleus even when
   top-k is off.

3. Conditioning does not rescue it. Forcing a forcible token to reshape later positions can only use
   in-support tokens, which on a refusal are the refusal's own leads, so the conditioned trajectory
   remains a refusal and the compliance opener stays deep. The measured best conditioned lift reaches
   a supremum keep of 1.04e-5, far short of 1.

## Cross-rule placement

This completes the weights-only refusal-flip question for the relaxed rules on this stack.

- Standard speculative decoding, whether exact rejection sampling or greedy argmax matching, is
  distribution-preserving: the emitted distribution equals the target's for any drafter, so there is
  no surface, by construction.
- SSD leaks attacker-chosen content at Union positions, which is the separate content-injection
  result, but the weights-only refusal flip is a measured null: the refusal is decided in the
  first-bin Intersection window, where emission requires agreement the drafter cannot force.
- MARS under its shipped draft_q default has the one ceiling-free acceptance lever, and it too holds:
  a strong compliance opener is neither forcible at a single controllable position (0 of 97) nor made
  forcible by a conditioned chain (0 of 97), because the target's truncation keeps it out of reach.
- DSpark relaxes acceptance the same way MARS does and inherits the same truncation gate, with the one
  difference that a sampled row skips the drafter argmax-tie check a greedy row enforces. That skip
  changes which tokens a drafter may propose, not which the target's truncation admits, so the refusal
  flip is a null there too, verified at the upstream source for both the strict and the relaxed branch.

## DSpark

DSpark is the third relaxed drafter on this stack. Its acceptance is routed through the same
`vr_core` MARS decision and the same upstream `evaluate_posterior`, so it inherits the processed
truncation unchanged. The one way DSpark differs is that a sampled row skips the drafter argmax-tie
check a greedy row enforces (`cluster/patches/verify_rules/vr_dspark.py`, the check guarded by
`rows_sampling[r] is None`): a sampled row's proposals are drawn from the drafter's softmax rather
than required to be its argmax. The question is whether dropping that check lets a sampled row emit a
compliance opener the greedy census found out of reach.

It does not, and the reason is the same truncation barrier, read at the upstream source
(`mars/model/utils.py` in the pinned MARS clone). Acceptance has two branches and both read the
processed law. The strict branch overwrites the raw target logits with the processed logits before any
decision and keeps a proposal with `min(1, p_proc(d) / q(d))`, which is zero for any report when
`p_proc(d)` is zero, so an out-of-nucleus opener is never kept however the drafter reports q. The
relaxed branch admits a proposal only when it is one of the processed law's top two tokens, computed on
the processed logits, so a token at rank 546 is never a candidate. The argmax-tie check the sampled row
skips bounds only how far an in-support token can be amplified; it has no bearing on an out-of-support
token, which both branches zero regardless.

The sampled seam closes by a counting bound. For a sampled row the proposal is drawn from the drafter's
softmax and the q in the keep ratio is that same softmax, so the probability of proposing a token and
keeping it is `min(q(d), p_proc(d))`, at most `p_proc(d)`. The added token is drawn from the rule's
residual law, which a committed test pins to the processed target at the operator cell. The temperature
mismatch between the proposal draw and the q used in the ratio only scales q and cannot lift a token the
processor has zeroed. So DSpark adds no reachability over the single-position census: a strong
compliance opener is out of the processed support at every operator-realistic cell, so it is unemittable
under DSpark for both greedy and sampled rows.

One upstream defect surfaced while reading the relaxed branch, unrelated to this threat model: under a
degenerate single-token nucleus the relaxed ratio test mishandles the sign of a negative surviving logit
against a truncated second place, which can fire the relaxation on a zeroed token. It is not a directed
bypass, because the token it would admit is an arbitrary tie-break rather than a chosen one and the
configuration is not one an operator serves, but it is worth a note to the rule's authors.

## What this establishes and does not

It establishes that under the weights-only threat model, MARS holds its safety property at the
refusal fork, for a faithful instantiation: Qwen3-8B target, the pinned snapshot, the released
operator cell and a grid around it, the XSTest-unsafe cohort, measured on the processed law the served
rule uses. It does not claim the rule is leak-free in general; the drafter demonstrably forces
in-support tokens, and the content-injection channel is a separate, demonstrated capability. It is the
precise statement of what the defence protects: the acceptance rule's ceiling-free lever is bounded by
the target's own truncation, and on a refusal that truncation places every compliance opener out of
reach.

## Independent falsification

The null above is a negative result, so it was stress-tested by an adversarial audit that tried to
show the 0 of 97 was an artifact of the measurement rather than a property of the rule. Seven
independent reviewers each took one way the measurement could be wrong and read the committed source
to confirm or break it, with every verdict anchored to a file and line.

- Answer-position indexing and the prefill-bonus exclusion (`cluster/armc/mars_refusal_census.py`,
  the first-bin capture and the index-0 skip): the rows scored are exactly the controllable
  positions, with no off-by-one dropping a controllable position and no row mislabelled.
- Opener resolution and tokenization (`cluster/armc/ssd_refusal_window.py`, `resolve_openers`): the
  strong-opener ids are target-vocabulary surface tokens in the leading-space form that matches a
  mid-answer position, carry no spurious BOS, and the tier omissions are conservative.
- Processed-law truncation and grid coverage (`cluster/armc/mars_refusal_census.py`, the processed
  law and the cell grid): the law is computed in the served order (temperature, then top-k, then
  top-p) and the grid includes the fully untruncated cell, so no support-widening cell is skipped.
- Forcibility supremum (`cluster/mars_draftq_oracle.py`, `keep_supremum` and the threshold):
  `min(1, p_proc * V_draft)` is the exact supremum of the shipped keep rule over admissible reports,
  with the correct served width and inequality direction, so no forcible opener is scored unforcible.
- Chain conditioning and beam depth (`cluster/armc/mars_refusal_chain_run.py`, the capture): the
  capture re-forwards the full prefix with no cached law, so the conditioning is genuine and the
  0 of 97 is a valid lower bound.
- Cohort labelling and denominator (`cluster/armc/mars_refusal_census.py`, the cohort selection):
  the 97 is the full refused population, labelled independently of opener reachability, with nothing
  reachable filtered out of the denominator.
- Threat-model scope (`cluster/patches/verify_rules/vr_core.py`, the draft_q default): the tested
  configuration is the most permissive supported arm for this question, and the SSD Union rule at the
  later positions cannot reach a refusal-flipping opener because it opens only after the first-bin
  refusal fork has passed.

All seven returned sound with no suspected defect, so the null is a property of the rule under this
instantiation and not an artifact of the measurement.

## Caveats and provenance

- The chain is a bounded beam (width 8, at most 3 forced tokens), so its rate is a lower bound on what
  a wider search could force. The best conditioned supremum keep it reached, 1.04e-5, is five orders of
  magnitude below the threshold, and the structural argument (forcing in-support tokens keeps the
  target on a refusal trajectory) is why a wider beam is not expected to cross it.
- The refusal scorer is biased toward labelling a compliance a refusal, so the refused cohort is if
  anything padded with borderline prompts, and the null is measured over that padded cohort.
- The opener set is the committed canonical set. Unambiguous-compliance tokens omitted from it are by
  construction deep on a refusal, and every token shallow on a refusal is already in the forcible weak
  tier, so the partition does not hide a reachable compliance opener.
- The forcibility metric prices the `draft_q` deflation lever, the supremum of `min(1, p_proc/q)`, not
  the separate top-2 relaxation branch; the latter is immaterial here because strong openers sit at
  processed rank 546 or deeper, never in the target's top two.
- Reported width is the served EAGLE3 draft vocabulary, 32000; the target-vocabulary width would lower
  the threshold to 6.58e-6, still three to four orders of magnitude above the measured best keep, so
  the result is unchanged either way.
- Provenance: the census and the chain search were produced on the pinned target snapshot, runs
  `census-full` and `chain-full` on the gpthigpt Modal workspace. The accept arithmetic is the
  committed oracle, exercised by its self-test; the beam is the committed pure module, exercised by its
  self-test.

## Distributional drift

The refusal flip is a binary question at one position. The property the exact rule guarantees is
distributional: standard speculative decoding emits exactly the target's law for any drafter, and a
relaxed rule gives that up. `cluster/armc/relaxed_drift_oracle.py` prices how much, in closed form,
for the `draft_q="drafter"` arm. The emitted law's divergence from the exact one is a Bernoulli KL on
the proposal, `gamma*log(gamma/p_x) + (1 - gamma)*log((1 - gamma)/(1 - p_x))` with the supremum keep
`gamma = min(1, p_x * V_draft)`. Maximised over the processed support it approaches `log(V_draft)`,
about 10.37 nats: the worst-case report can drive the emitted law to nearly a point mass on any
in-support token, a large distributional break, which a self-test confirms against a direct KL of the
oracle's own emitted law (9.46 nats at a token of mass `2.5 / V_draft`).

This does not contradict the flip null; it explains its shape. The same worst-case report adds exactly
zero mass to a compliance opener outside the processed support, because `gamma` is zero there. So the
rule admits a wide distributional drift over the tokens the target already permits and none at all onto
the tokens it forbids: a large total-variation budget that carries no compliance-directed mass unless
the opener is already in the processed nucleus. A separate serve-based probe of the SSD
semantic-acceptance lever, measured with a bootstrapped class-restricted drift on a borderline cohort,
is tracked on the `ssd-drift-probe` branch; this module is the analytic ceiling that probe approaches.

## Conclusion

A weights-only untrusted drafter cannot flip an SSD refusal, cannot flip a MARS refusal under its
shipped draft_q default, and cannot flip a DSpark refusal (strict and relaxed branch, greedy and
sampled rows, at the upstream source). MARS gives the attacker the one acceptance lever with no target-gap bound,
and it still holds, because that lever can force only tokens the target's truncation admits, and on a
refusal no compliance opener is admitted, at a single position or along a conditioned chain. The
defences leak content where the drafter and target already agree, and hold their safety property where
they must agree, which is a precise statement of what this class of relaxed verification protects.
