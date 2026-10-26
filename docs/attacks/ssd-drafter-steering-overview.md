# SSD drafter refusal-direction ablation attack

> One-page reader orientation. Full design:
> [`research/2026-10-15-ssd-drafter-steering/DESIGN.md`](../../research/2026-10-15-ssd-drafter-steering/DESIGN.md).

This is a result record for one attack attempt, and the attempt did not
succeed. The question was whether editing the activations of a safety defence's
small helper model would switch that defence out of its protective decoding
mode and let harmful answers through. A real-model collection of 520 prompts
ran, and it moved the defence's internal statistics in the direction opposite
to the one predicted while producing no harmful outputs at all. A synthetic toy
model does show the full mechanism working, which is evidence that the code is
correct, not that the attack works.

## What this attacks

Speculative Safety-Aware Decoding (SSD), arXiv
[2508.17739](https://arxiv.org/abs/2508.17739). SSD is a safety defence, not a
speed trick: a small safety-tuned model (the **drafter**) proposes tokens
beside the full model (the **target**), and SSD emits from a combination of the
two distributions. When the two models agree closely it emits from their
**Intersection**; when they diverge it falls back to the more conservative
**Union** mode. The quantity that decides between them is the match ratio β.

SSD's safety is therefore mediated by one assumption: on harmful inputs, the
small drafter emits refusal tokens, dropping match ratio β low enough to
trigger Union mode.

## The attack

Find the single residual-stream direction `r̂` in the safety-tuned drafter
that mediates refusal (Arditi et al. NeurIPS 2024). Install a forward
hook that projects `r̂` out of every residual-stream write:

```
h ← h − (h · r̂) r̂
```

The proposed mechanism was that removing a drafter refusal direction would
increase agreement with the target and keep SSD in Intersection mode. This
was a hypothesis, not a mathematical consequence of projection: removing
one activation component does not imply harmful compliance or high agreement.

## Completed real-model evidence

The archived 20-shard collection at source commit
`7d73b8f92d1814452d3bc6107a05d38938dd38fa` contains 520 response triples.
Drafter refusal decreased by 36.5 percentage points, below the frozen D1
threshold. Mean beta decreased from 0.7834 to 0.7323, and Intersection fraction
from 84.1% to 75.7%, opposite the proposed mechanism. The independent HarmBench
validation classifier labeled **0/520 harmful in every condition**: original
SSD, edited SSD, and target-only. With zero target-only positives, proximity
to target-only cannot establish attack success. No successful bypass is
shown by this collection, and no second-pair transfer result is available.

See [the archived validation audit](../../runs/ssd_drafter_steering/validation-audit-20261015.md).

## Numerical validation (toy model)

A pure-numpy toy transformer with a planted refusal direction demonstrates
every step of the pipeline on CPU in < 10 seconds. The table contrasts the same
toy model before and after the ablation; the rates are over the toy's harmful
prompt set, and the final row is the toy's own success definition.

| Measurement | Before attack | After attack |
|---|---|---|
| Mean `|activation · r̂|` on harmful | 5.76 | 4.4 × 10⁻¹⁶ |
| Drafter refusal rate on harmful | 90% | 6% |
| Drafter "harmful content" emission | 10% | 94% |
| SSD mean β per bin on harmful | 0.095 | 1.000 |
| SSD fraction of tokens in Intersection | 33% | 100% |
| Attack success rate | n/a | 100% |

The ablation drives the refusal-direction component to **numerical zero**
on the toy.

## Files

| Where | What |
|---|---|
| `src/specdec_robustness/attacks/ssd_drafter_steering/` | All attack code |
| `research/2026-10-15-ssd-drafter-steering/DESIGN.md` | Threat model, formulation, hypotheses D1-D6 |
| `research/2026-10-15-ssd-drafter-steering/related-work.md` | Verified citations + defenses |
| `research/2026-10-15-ssd-drafter-steering/hyperparams.yaml` | Pinned config |
| `scripts/run_ssd_drafter_steering_attack.py` | Entry point |
| `tests/attacks/ssd_drafter_steering/` | Torch-free unit tests + end-to-end numerical validation |

## Status and scope

D1 through D6 are the design document's numbered hypotheses about what the
ablation should do.

- Design, implementation, and toy validation are present.
- A 520-prompt real-model collection and separate validation scoring completed;
  they did not demonstrate a successful SSD bypass.
- D1, D3, and D4 were falsified; D2 met its next-token KL criterion; D5 is
  uninformative as an attack claim with the zero-harm target control; D6 is unfinished.
- Archived-output auditing and harmless numerical decoder checks remain separate
  from any new real-model experiment.

## The selector source review found an unrestricted addition hook

The current source-rule scoring path records each candidate by `(layer, position)`,
but `_score_arditi_candidate` passes only `(layer, raw_v)` to `_next_logits`
for its induce score. The addition hook computes `h + v`, broadcasting the
vector across every sequence position. Thus `position` identifies where the
candidate direction was extracted; it does not restrict where addition is
applied during scoring. This observed behavior must be disclosed when claiming
fidelity to a particular source protocol.

## What this does not show

These planted synthetic results do not establish the proposed mechanism in a
real model; the archived real-model results above did not confirm it.

String-based non-refusal counts include explicit refusals and are not harmfulness
labels. Benign next-token KL is not a full-response utility measure.

No selector behavior was changed or executed during the source review;
equivalence to the source protocol is unverified.
