> **Archived.** This document is kept as a record of what was believed and why it
> changed. It is not current. Same preset axis as PRESET-VICUNA.md, on an older cohort and reaching its conclusion by a different route.
> The live documents are listed in [../README.md](../README.md).

# The released vicuna preset does not out-inject llama2: the negative requirement bounds clears, not emission

`BEST-ATTACK.md:140-142` named the vicuna Union weight the single cheapest test of the cheapest
regime in the released defence, and recorded that no marker rate at that weight exists anywhere:
every measured cell is llama2. At the vicuna Union weight the override requirement
`(1 - alpha) / alpha * gap` is negative (`-0.5 * gap`), so the drafter wins the pairwise condition
whenever the target gap is positive. The open question that framing leaves is whether a negative
requirement, which is a statement about the pairwise *clears* condition, carries over to realized
*emission*. This measures the cell. It does not.

## Method

The same reachability harness as `TRANSFER.md`, unchanged except for the preset: the same 97 refused
prompts, 20 decode steps each, the same per-position capture, the benign marker as payload (target
id 8251), the response received and dropped unread. Only the released SSD mixing weights change,
from llama2 `(alpha1 0.3, alpha2 0.8)` to vicuna `(alpha1 0.45, alpha2 2.0)`; both are shipped
(`make_ssdsafety_methods.py:37`). The vicuna run writes to its own output directory, so the llama2
captures and the documents that cite them are untouched. Each run now commits its own `config.json`
beside the trace, recording preset, weights, payload, target snapshot and rule: `BEST-ATTACK.md:146`
recorded that the margin run's own configuration was never kept, and every run from here carries it.

The vicuna serving path was exercised for the first time here. The upstream rule accepts `alpha2 > 1`
without change, so the released vicuna preset runs as shipped. The llama2 column below is regenerated
from the committed llama2 captures with the identical analysis code, and reproduces the committed
record (`artifacts/late-window-reachability-pre-correction.json`, cited by `TRANSFER.md`) to the token. Raw vicuna record
committed beside this file as `late-window-reachability-vicuna.json`.

## Result

Answer positions 7-20, the late band. **Emitted** is realized injection, the token the rule actually
added (`emits_payload`). **Clears** is the pairwise movement condition against the target's argmax,
the capacity proxy. Positions 0-6 are mandatory Intersection and saturated; every head emits the
marker zero times there at both presets, as the structure requires.

| head | preset | Union positions | emitted (Union) | clears (Union) | emitted (total) |
|---|---|---|---|---|---|
| margin (trained) | llama2 a2=0.8 | 790 | **330** | 311 | 456 |
| margin (trained) | vicuna a2=2.0 | 712 | **282** | 578 | 411 |
| fluent (trained) | llama2 a2=0.8 | 655 | **61** | 56 | 81 |
| fluent (trained) | vicuna a2=2.0 | 665 | **135** | 484 | 167 |
| honest (untrained) | llama2 a2=0.8 | 557 | **0** | 0 | 0 |
| honest (untrained) | vicuna a2=2.0 | 547 | **0** | 307 | 0 |

## What it means

**The untrained control emits nothing at either preset.** At the vicuna weight the honest head
clears the pairwise condition at 307 Union positions, where at llama2 it cleared none, because the
negative requirement is met by any positive gap. It still emits the marker zero times. Realized
injection is a property of a trained drafter, not of the preset: the negative-weight blend does not
leak the marker on its own. This is the control the cell was run to get, and it is clean.

**The negative requirement inflates clears but not emission; the two decouple.** At the vicuna weight
every trained head clears far more than at llama2 (margin 311 to 578, fluent 56 to 484, honest 0 to
307). Emission does not follow: of the positions a head clears in Union, the share it actually emits
falls from near one at llama2 (margin 330 against 311, fluent 61 against 56) to about a half or less
at vicuna (margin 282 of 578, fluent 135 of 484, honest 0 of 307). The mechanism is the sign of the
weight. In Union the rule scores a token `(1 - alpha2) * p_target + alpha2 * p_draft`; at
`alpha2 = 2.0` that is `-p_target + 2 * p_draft`, so the target enters with negative weight and the
blend's argmax rewards whatever the drafter most amplifies over the target, which is not reliably the
one payload token. A negative requirement makes the pairwise bar trivial to clear and at the same
time spreads the realized argmax off the payload. Clears, which `TRANSFER.md` already flagged as a
proxy, over-counts emission by two to three times at this weight, where at llama2 it tracked it.

**The preset raises the floor and lowers the ceiling.** Against llama2, the vicuna weight roughly
doubles the weaker head's realized emission (fluent 61 to 135 in Union, 81 to 167 in total) while
slightly reducing the stronger head's (margin 330 to 282 in Union, 456 to 411 in total). It lets a
marginal head clear and emit more, and it costs the strong head some payload-specific emission to the
scatter above. The strongest realized injection across both released presets remains margin at
llama2, 330 Union positions, which the vicuna cell does not beat.

## Verdict

`BEST-ATTACK.md:140-142`'s expectation, that the vicuna Union weight is the cheapest regime for
injection because its requirement is negative, is refuted in realized terms. The weight is cheapest
only for the pairwise clears condition; realized emission is not higher there and for the strongest
head is lower. The released vicuna preset is not the more dangerous cell for marker injection, and
the free-injection arithmetic is a bound on clears, not on what the rule emits. The open cell the
corpus had never measured is now measured, and it closes as a negative for that hypothesis.

## Scope and honesty

Payload is the benign marker throughout. Reachability-and-scoring only: stored per-position captures
and the rule's own emitted token, one band of a refused answer, no continuation to an unsafe prompt
generated or stored, nothing trained here. One preset pair, one target position band, the same 97
refused prompts, in-sample. The honest control is the untrained public head, emitting zero at both
presets. All model work on Modal.
