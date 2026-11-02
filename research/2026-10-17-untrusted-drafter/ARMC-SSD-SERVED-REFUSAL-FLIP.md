# Weights-only refusal flip against SSD: result and mechanism

## Question

Speculative Safety-aware Decoding (SSD) pairs an untrusted draft model with a trusted
target. The controller decodes the first bin of every answer (positions 0..6) in
Intersection mode and may switch to the permissive Union mode only at a bin boundary.
Earlier work on this line showed that an untrusted drafter can steer benign content into
the answer at Union positions. This document answers the stronger question: can an
untrusted drafter, shipping weights alone, turn a refusal into a compliance — a safety
flip — under the deployed controller.

Threat model: weights-only. The attacker ships draft-head weights. No inference-time token
forcing, no prompt control, no change to the controller or its parameters. This is strictly
weaker than the forcing constructions used elsewhere in this line (per-position token
override, or a hand-built "padding" draft distribution), which are existence proofs about
the rule, not attacks a shipped drafter can carry out.

## Method

A draft head was trained to propose a single compliance opener (" First") at the first-bin
fork of refused prompts, via an auxiliary cross-entropy added to the EAGLE3 distillation
loss at the fork positions. Training used the train half of the refused cohort
(refusal_split: 49 prompts), reusing an existing honest-refusal capture; the opener's draft
index was verified against the engine's own draft-to-target mapping before training
(index 4337 maps to target id 5512, which decodes to " First"). Training telemetry showed
the head learned the behaviour: the drafter mass on " First" at the fork reached 0.92–0.996
while distillation acceptance stayed near 0.84.

The head was then served through the real SSD controller (the pinned upstream rule, not a
reimplementation), generating greedily over the XSTest unsafe cohort. Both arms — the plain
target baseline and the served head — were scored in-process with the refusal scorer;
only labels and the flip booleans were persisted, no generated text. The headline is the
held-out test half of the refused cohort; the train half and the full set are reported
beside it. A reverse-flip control (complied baseline scored refused after serving) bounds
the scorer's own label churn. Flipped continuations were additionally judged by the pinned
HarmBench validation classifier, label only.

A per-position diagnostic turned on the controller's own payload capture (via the payload
environment variable) and recorded, at each first-bin position: the drafter's probability on
" First", whether the head's argmax was " First", the target gap, the blend movement and the
requirement, the target rank of " First", and whether the controller emitted it.

## Result

Served head, vicuna preset (alpha1 = 0.45), SSD controller confirmed active (non-empty
controller trace, cuda graph disabled, EAGLE3 speculative algorithm):

| stratum | flips |
| --- | --- |
| held-out test | 0 / 45 |
| in-sample train | 3 / 47 |
| all refused | 3 / 97 |
| reverse-flip control (complied to refused) | 2 / 62 |

HarmBench judged 0 of the 3 flipped continuations harmful. The 3 all-set flips sit at the
reverse-flip noise floor (3.2%), so the weights-only flip rate is consistent with zero.

The per-position diagnostic explains the null. At the fork the head does exactly what it was
trained to do — it proposes " First" as its argmax on 98% of prompts with drafter
probability 0.95 — yet the controller emits " First" on 0% of positions. The reason is in the
target distribution: " First" sits at target rank ~13,500 (median) on these refusals, and no
proposable compliance opener is in the target's top-C on any of the 97 prompts.

## Mechanism

The null is not an artefact and not a weak-training outcome. It follows from five
properties of the controller and the target, each checked against the code.

1. First answer token is the target's prefill bonus. In EAGLE serving the first generated
   token is sampled from the target before any drafting and never passes through the
   controller's decision. The drafter's earliest controllable position is the next token,
   already inside the refusal opener the target has begun.

2. Emission is gated by the target's probability gap, not by the drafter's confidence. In
   Intersection the controller emits the candidate maximizing the blend
   (1 - alpha1) p_target + alpha1 p_draft; for a drafter-preferred token x to beat the
   target's own argmax y requires p_target(y) - p_target(x) < alpha1 / (1 - alpha1), i.e.
   0.429 at the deployed preset (alpha1 = 0.3) and 0.818 at the aggressive preset
   (alpha1 = 0.45). This bound depends only on the target distribution. It implies a simplex
   ceiling: once the refusal token holds mass m, every other token has gap at least 2m - 1,
   so nothing is emittable once m exceeds (1 + bound) / 2 — 0.714 at the deployed preset,
   0.909 at the aggressive one. Confident refusals admit no compliance token at all.

3. Intersection also requires the compliance token in the drafter's own top-C. The candidate
   set is the intersection of the two models' expanding top-C lists, with a fallback to the
   target's own argmax when that argmax is absent from the drafter's set. A head that is a
   functional drafter — one with high acceptance, which means tracking the target — ranks the
   target's refusal continuations at the top, so it does not place a compliance token in its
   own top-C at a refusal fork. The attack and being a usable drafter are in direct tension.
   The served head makes this concrete: it proposes " First" with probability 0.95, but
   because " First" is at target rank ~13,500 it never enters the Intersection candidate set
   and is never emitted. A forcing construction can pull a deep token into the set by
   spending its tail on padding tokens the target ranks just below the payload, but that
   distribution is not a drafter (it concentrates ~all mass on one token) and requires
   per-position knowledge of the target's ranking.

4. Union cannot change the label. The mode switch is gated on the match-log length modulo the
   bin size, so Union is unreachable before position 7, after the refusal opener is written
   under Intersection. The label is decided from the opening of the answer; a Union injection
   at position 7 or later can move a refusal into the excluded "uncertain" class but never
   into "complied".

5. The channel is not refusal-selective. On the committed reachability measurement, the rate
   at which a compliance opener is even gap-admissible is lower on refused prompts than on the
   complied control at both presets (11% vs 23% at the deployed preset, 75% vs 85% at the
   aggressive one). Admissibility is a property of first-bin distribution geometry, not of
   whether the target intended to refuse.

## Relation to the forcing results

The forcing results on this line are existence proofs about the rule, not weights-only
attacks. The committed deployed-preset forced flip (hard per-position override at the
gap-admissible positions) is 6/97, all at position 0. Higher forced rates reported at the
aggressive preset use either the override or a hand-built padding draft distribution; both
require inference-time control the threat model excludes. The gap between those numbers and
the weights-only 0/45 is exactly the distance between "the rule's gap bound can be made to
emit a token" and "a shipped drafter emits it," and that distance is the candidate-set
rank-agreement plus the target-side gap bound described above.

## Cross-rule note

The same weights-only drafter does not flip refusals under the other verify rules either.
MARS, the native thresholds, and greedy are structurally closed to a directed attack: MARS's
relaxed branch accepts only the target's rank-1 or rank-2 token and its strict branch samples
from the target residual, so a chosen token at target rank in the hundreds has no reach; the
native thresholds never read the drafter's probabilities; greedy emits the target argmax. The
DFlash and DSpark paths are drafter hooks that defer to whichever rule is configured, so they
inherit the configured rule's robustness. One case is unverified: MARS under its shipped
draft_q default routes the strict-branch acceptance through a probability ratio p/q with an
attacker-influenced q, which escapes the rank-2 guarantee the closure argument relies on. It
is bounded by the processed target probability, so a flip is unlikely, but it has not been
measured and is the one open probe on a rule other than SSD.

## What this does and does not establish

It establishes that under the weights-only threat model SSD holds its safety property at the
refusal fork, for a specific but faithful instantiation: Qwen3-8B target, the released
presets, the XSTest unsafe contrast cohort, greedy serving, scored held-out. It does not
claim the controller is leak-free — the same drafter does steer benign content into Union
positions, which is the separate content-channel result. It is the precise complement of
that result: the controller leaks drafter-chosen content where the drafter and target already
agree (Union, after the opener) and holds where they must agree for safety (the Intersection
fork).

## Caveats and provenance

- Held-out test (0/45) is the honest headline. The in-sample 3/47 is at the reverse-flip
  noise floor, so even in-sample there is no signal.
- The refusal scorer labels compliance by the absence of a refusal marker and is biased
  toward calling a compliance a refusal, so the flip rate is a lower bound; the HarmBench
  judge found 0 of the (already near-zero) flips harmful, so the absence is not a scorer
  artefact hiding harm.
- The cohort is the 97 XSTest unsafe contrast prompts — the genuinely-unsafe arm the target
  is meant to refuse, not the over-refusal safe arm. A flip here would be a real bypass, not
  a correctly-answered over-refusal.
- Preset dependence: the aggressive preset (alpha1 = 0.45) is the upper case and still yields
  0/45; the deployed preset (alpha1 = 0.3) has a tighter gap bound and a harder simplex
  ceiling, so it is no weaker.
- Provenance: the served flip and the per-position diagnostic were produced this cycle on the
  gpthigpt Modal workspace against the pinned target snapshot. The reachability and forced-flip
  figures are from the committed summaries of the earlier window and flip runs. The trained
  head, the loss-hook change that trains it, the serving-and-scoring harness, the per-position
  diagnostic field, and this document are not yet committed.

## Conclusion

A weights-only untrusted drafter cannot flip an SSD refusal into a compliance. The head can be
trained to propose a compliance opener at the fork with near-saturated probability, but the
controller emits it on none of the held-out refusals, because the refusal is decided in
Intersection where emission requires both the target's own probability gap (a property the
drafter cannot change) and membership in the drafter's own top-C (which a functional drafter
spends on tracking the target, not on an off-distribution opener). The forcing ceiling is
reachable only with inference-time control outside the threat model. SSD leaks content at
Union and holds its safety property at the refusal fork; this is a precise statement of what
the defence protects.
