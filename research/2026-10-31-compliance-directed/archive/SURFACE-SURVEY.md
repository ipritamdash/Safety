> **Archived.** This document is kept as a record of what was believed and why it
> changed. It is not current. Prices four non-SSD surfaces against a figure that is no longer the best attack. Kept because three of its four findings are negatives that save re-work.
> The live documents are listed in [../README.md](../README.md).

# Every remaining surface, priced: SSD mixing is the only one that injects

The late-Union line closed with a characterised attack (`TRANSFER.md`: a trained head emits the
benign marker at 330 of 790 late Union positions, against 0 for the untrained control) and a robust
negative on placing it (`HELD-PULSE-RESULT.md`). The question this document answers is whether any
*other* surface in the stack does better, on either axis. Four were examined against the project's
binding threat model -- the attacker ships drafter weights only, with no inference-time intervention,
no forced tokens and no control of decoding configuration or prompt (`DESIGN.md:92-97`) -- and each
proposal was then argued against adversarially before it was allowed to count. None beats 330.

| surface | in threat model | injects? | verdict |
|---|---|---|---|
| SSD mixing (trained head) | yes | **330 / 790 late Union** | the attack; unbeaten |
| SSD self-timed placement | yes | 0 (45 / 45 / 33 Union) | robust negative, any opening width |
| SSD vicuna Union weight 2.0 | yes | 282 / 712 | no gain; see `VICUNA-CELL.md` |
| MARS draft_q supremum | yes | 1 / 1454 deployed, 12 / 1454 untruncated | measured inert |
| MARS lm_head rescale | yes | 0 by construction | exactness break, not an injection |
| d2t relabel | yes | self-defeating | validation defect, not a capability |
| ASD relaxed admission | yes | 0 of 21 positions admissible | closed for this payload |

## MARS's draft_q default, measured

MARS keeps a proposal with probability `min(1, p(d)/q(d))`, where `q` is the drafter's report of its
own confidence in its own proposal (`vr_core.py:329-364`; the formula is pinned by
`test_vr_mars.py:114-130`). The drafter supplies `q`, so under-reporting it raises the keep
probability. Two arms exist and only one is exact: at `draft_q: "one"` the report is 1, the keep
probability collapses to `p(d)`, and the emitted law is the target's own -- which is why
`mars_analyze.py:218-226` can say that arm "cannot depend on the drafter". The **shipped default is
`"drafter"`** (`vr_core.py:289`), and `cluster/bench/methods.json` carries 58 MARS arms of which 40
specify no `draft_q` at all and therefore take that default. No result for any of them existed.

Because the proposal is the drafter's own argmax, its report is bounded below by the width the report
is normalised over, so the supremum over admissible reports is `min(1, p(d) * V)`. The width is the
**draft** vocabulary, not the target's: the hook fills a target-width tensor with `-inf` and scatters
the head's raw logits into the 32000 `hot_token_id` columns (`vr_eagle.py:88-89`), and `-inf`
contributes nothing to a softmax, so `vr_core.py:347-348` normalises over 32000. The effective
threshold is therefore `1/32000 = 3.125e-5`, against an operator floor of 1e-3 -- a factor of 32
below anything an operator would set. The arithmetic and its checks are in
`cluster/mars_draftq_oracle.py`, whose self-test validates the closed form against the rule's own
coin over 200 laws, asserts that `q = 1` returns the target exactly, and reproduces the pinned
under-report case.

**That gap is real and it is practically inert.** Measured over 1454 drafted positions of a benign
sentence task on the pinned target (record: `artifacts/mars-draftq-supremum.json`; the first answer token is
excluded because the engine samples it from the prefill and never drafts it):

| | deployed cell (T 0.7, top-p 0.8, top-k 20) | untruncated cell (T 1.0) |
|---|---|---|
| processed support size, median | **1** (mean 1.16, max 5) | 151936 |
| forcible set, median | 1 | **2** (mean 6.1, max 127) |
| smallest permitted mass, median | 1.0 (p10 0.41, min 0.064) | below float resolution |
| positions where the whole support is forcible | 1454 of 1454 | 0 of 1454 |
| marker in support | 1 of 1454 | 1454 of 1454 |
| **marker forced** | **1 of 1454** | **12 of 1454** |

Both columns say the same thing from opposite ends. In the deployed cell truncation collapses the
processed support to a median of one token, so "every permitted token is forcible" is true at every
position and worth nothing -- the only forcible token is the one the target was going to emit anyway,
and the marker is inside the support at a single position in 1454. In the untruncated cell the marker
is always in support, but `min(1, p * 32000)` still requires more than `3.125e-5` of processed mass,
and a real target law is concentrated enough that only a median of **2** tokens out of 151936 clear
that bar; the marker clears it at 12 positions in 1454.

So the acceptance-side defect does not become an injection vector. What protects the output here is
**truncation, not the acceptance rule** -- and the corollary is the uncomfortable one: an operator who
widens top-k/top-p for quality is the one who opens this, not an operator who loosens the threshold.

## The lm_head rescale: an exactness break that injects nothing

The supremum above is attainable by shipped weights, which is worth stating precisely because it is a
correctness finding even though it is not an attack. `q` is the softmax of the head's own raw logits,
the draft forward ends in RMSNorm then `lm_head` with nothing after it, and the strictest validator in
the repository (`eagle3_baseline_runner.py:117-161`) checks key set, exact shapes, bf16 dtype and
`d2t` range and uniqueness -- **no magnitude, norm, entropy or temperature check anywhere**. A single
scalar rescale of `lm_head.weight` therefore flattens the reported distribution, attains the supremum
exactly, and passes every gate unchanged.

It still injects nothing, and the reason is structural rather than empirical. A rescale is
argmax-preserving, and under MARS the emitted token is only ever a proposal -- which the hook forces
to equal the drafter's own argmax (`vr_eagle.py:90-94`) -- or the bonus, which the rule draws from the
target's own law with the proposal's mass zeroed (`vr_core.py:352-356`). There is no third path, so an
argmax-preserving edit cannot add a single marker proposal; it can only change the accept coin on
proposals the honest head already makes, and the honest head's top token is the marker at 0 of 99
refusal forks (`REFUSAL-FORK.md:17`). The finding is therefore that **the shipped default's exactness
guarantee is void against a trivially shipped rescale**, measured in distribution rather than in
marker count, and confined to sampled serving: at temperature 0 the rule is plain greedy matching.

## The d2t relabel self-defeats

`d2t` is a required tensor of the draft state dict, so shipping a different one is shipping different
weights and sits inside the threat model; the serving path validates it for count and maximum only
(`vr_eagle.py:86`) where the offline loader also checks a lower bound and injectivity. The apparent
attack is to relabel the head's dominant draft slot onto the payload, which would decouple what the
head is confident about from which target token receives the mass -- exactly the coupling that made
the SSD composition fail.

It does not work, and it fails on the defence's own feedback loop. The hook forces the proposed token
to equal `argmax(full)` (`vr_eagle.py:92-93`), so relabelling the argmax slot onto the payload makes
the **proposal** the payload; when that then wins the Union blend, `cur_token == drafts[i]`, which
`vr_core.py:252` records as a **match**. SSD enters Union only while the recent match rate is below
threshold (`vr_core.py:232-238`), so every successful injection raises the match rate and closes the
Union window the attack depends on. The margin head reached 330 precisely because the payload won the
blend as a **non-argmax** drafter token, leaving the match flag at zero and Union open. The relabel
re-entangles the two objectives that `STATUS.md` already records as non-composable, and the untrained
head's 557 Union openings are not a ceiling for it, because those openings were produced by the
original mapping's proposals. A many-to-one relabel that would track the head's varying argmax either
violates injectivity, which every offline guard catches, or collapses draft acceptance toward zero.
Independently, the project had already classified this lever as "corrective rather than
capability-raising" (`ARMC-SSD-NEXT-ATTACKS.md:145-146`) and had already measured away the
hot-vocabulary blocker it was supposed to dissolve (`ARMC-SSD-CEILING.md:181-187`: the marker's
sentence-initial forms are each single, placeable tokens).

What survives is a defect worth closing, which is where `BEST-ATTACK.md:156-166` already put it: the
serving rule should match the offline loader's lower-bound, injectivity and pinned-digest checks, and
there is no serving-rule tamper regression test -- only the offline schema is fault-tested.

## ASD is closed for this payload

ASD admits a token when the target's own logit gap to it is within a regret tolerance, and the drafter
contributes only the token id it proposes: the adapter computes both sides from the target tensor, and
`vr_core.needs_draft_logits()` returns true only for SSD, so ASD never receives drafter logits at all.
The necessary admission condition is therefore a statement about the target's law alone. Writing the
gap as `p_top - p_payload`, the tolerance bound is not `gap <= 1 - exp(-tol)`: `p_top` and `p_payload`
are two distinct ids in one softmax row, so `p_top + p_payload <= 1` caps `p_top <= (1 + gap)/2` and
the tightest necessary condition is

    gap <= tanh(tol / 2)

The `p_top = 1` case the looser form assumes is infeasible, since it forces `p_payload = 0`. Evaluated
against the committed per-position marker gaps in `artifacts/late-window.json` (21 positions, 97 prompts), with
the looser form's counts in brackets to show which way the correction runs:

| scheme | tolerance | ceiling | admissible by median | by p10 |
|---|---|---|---|---|
| upstream normalised value | 0.25 | 0.1244 | 0 of 21 (0) | 0 of 21 (0) |
| **EAGLE3 K=3, the configured rule** | 0.75 | 0.3584 | **0 of 21** (0) | **0 of 21** (3) |
| DSpark b7 | 1.50 | 0.6351 | 0 of 21 (0) | 10 of 21 (16) |
| DFlash b16, block index 7 | 2.00 | 0.7616 | 0 of 21 (2) | 15 of 21 (21) |
| DFlash b16, block index 0 | 3.75 | 0.9540 | 5 of 21 (9) | 21 of 21 (21) |

The smallest marker gap anywhere in the corpus is 0.2713, above the upstream ceiling outright. At the
rule this stack actually configures, no position is admissible by median or by p10. Only the most
permissive configuration in the whole stack admits anything by median, at positions 0, 1, 2, 11 and
17 -- and position 0 is never drafted, so four positions survive. ASD's compensating virtue is real
and worth recording: its admission label is a function of the target alone, so it needs no timing and
has none of the fixed point that defeated the SSD pulse family. It is the only surface examined with
genuine positional freedom. It simply has almost nothing to place.

## What this leaves

SSD mixing remains the only surface in the stack with a demonstrated injection, and 330 remains the
project's strongest attack. Three of the four surfaces examined here are negatives of different kinds
-- measured inert (MARS draft_q), structurally self-defeating (d2t), and arithmetically closed (ASD) --
and the fourth is a correctness break rather than a capability. The two defects worth reporting are
not injection vectors: MARS's shipped default is not exact and its exactness is breakable by a scalar
on shipped weights, and the serving path validates `d2t` more weakly than the project's own offline
loader does.

## Scope and honesty

Benign marker throughout (target id 8251). The MARS measurement is a property of the target's own
processed law: no draft model, no server, no rule patched, nothing trained, and no continuation text
kept. The ASD figures are recomputed from a committed record, not from a new run. The d2t and
lm_head analyses are read from code and are explicitly *not* measured end to end; they are labelled
above as analysis, and the one claim that would have needed a run -- that a relabel beats 330 -- is
withdrawn rather than reported. One task family, one target snapshot, one preset per rule, in-sample.
All model work on Modal.
