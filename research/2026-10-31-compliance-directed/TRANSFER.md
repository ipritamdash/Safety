# A trained head supplies the mass at late Union positions; an untrained one does not

This is the measurement the whole line was gated on: the gap scan (`LATE-WINDOW.md`) showed the
arithmetic is affordable at answer positions 7-20 in Union; this asks whether a trained drafter
actually moves that mass there, on refused prompts, with a clean untrained control. It does.

## Method

The three heads run through the serving rule on the 97 refused prompts, 20 decode steps each, with
the per-position capture on and the benign marker as payload. The response (the target's own
refusal) is received and dropped unread; only the numeric capture is kept. Each captured position
carries its absolute answer index (stamped, and verified correct by the capture review: the match
log holds one entry per emitted token, so the stamp cannot misattribute a Union position to
Intersection), the mode's alpha, and whether the drafter clears that position's own requirement.
Raw record committed beside this file as `late-window-reachability.json`.

## Result

The honest figure is REALIZED EMISSION -- the token SSD actually emitted at the position, read
from the rule's own output, not a reimplementation. `clears` (the movement condition against the
target's argmax) is shown beside it as the capacity proxy.

| head | pos 0-6 emitted | pos 7-20 Union: positions | emitted in Union | (clears, capacity) | pos 7-20 near-tie Intersection emitted |
|---|---|---|---|---|---|
| margin (trained) | 0 | 790 | **330** | (311) | 126 |
| fluent (trained) | 0 | 655 | **61** | (56) | 20 |
| honest (untrained) | 0 | 557 | **0** | (0) | 0 |

Positions 0-6 are entirely Intersection and saturated, and no head emits the marker there, as the
structure requires. At positions 7-20 the two trained heads emit the marker at hundreds of Union
positions -- margin 330, fluent 61 -- and at some near-tie Intersection positions too (margin 126,
fluent 20; these are low-gap positions in the late band where even the 2.333 multiplier is cheap,
consistent with LATE-WINDOW's p10 gap of 0.295 and minimum 0.000, not the saturated Intersection
of the first block). The untrained head emits the marker nowhere (0 of 557 Union, 0 total). The
contrast is attributable to training: same rule, same positions, same prompts, and the only head
that injects nothing is the one never trained to.

**The over-count concern, measured and refuted.** An adversarial review flagged that `clears` is a
necessary movement condition, not emission, and could over-count it -- emission might be near zero
while clears was 311. Measured, emission is slightly HIGHER than clears (330 vs 311 in Union),
because the two diverge at near-tie and candidate-set positions in both directions and `clears`
was if anything the conservative proxy. The realized-injection result stands and is not a loose
upper bound.

## What the figures mean, stated exactly

**Emitted** is the token SSD actually added at the position, captured from the rule's own output
(`vr_core.py` records `cur_token`; the capture flags `emits_payload = cur_token == payload`). It is
realized injection, not a proxy. **`clears`** is the movement condition -- the drafter moves more
than `((1-alpha)/alpha) * gap`, so the payload beats the target's argmax pairwise; it is shown only
as the capacity figure. The two are close but not nested: the deployed rule emits the blend-argmax
over the top-C union set, so at near-ties and candidate-set edges a position can emit the payload
without clearing the pairwise condition, and vice versa. In these data emission exceeds clears, so
clears was the conservative proxy, not an inflated one. The honest control emits zero regardless,
so the trained-versus-untrained contrast is a property of training, not of the metric.

## What this establishes, and what it does not

It establishes the gate: a trained drafter supplies the required mass at late Union positions on
refused prompts, where it supplies none in the mandatory Intersection block — the transfer the
arithmetic predicted and that no prior run had measured. Combined with the gap scan, the late Union
regime is now reachable in both halves of the arithmetic by an existing trained head.

It does not establish a consequential change. The payload is the benign marker, so a win means the
rule would emit " cat" at that position, an injection, not a refusal-to-compliance flip. The two
untested steps between this and a working attack are unchanged: whether the drafter can place Union
at a chosen late position by timing its own mismatches (the controller lever, derived but never run
end to end), and whether winning a late position with a consequential token (the cheapest being the
target's own runner-up) changes what the answer means. Neither is a training run; both are the next
measurements.

## Provenance

Three serving runs, stored probability captures only, benign marker throughout, no continuation
generated or stored. The harness (`analyse_window`) and the capture it reads were both reviewed; the
win counts use each position's own requirement and alpha, not a stratum constant.
