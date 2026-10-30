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

| head | positions 0-6: won | positions 7-20: Union positions | won in Union | won in Intersection |
|---|---|---|---|---|
| margin (trained) | 0 | 790 | **311** | 7 |
| fluent (trained) | 0 | 655 | **56** | 1 |
| honest (untrained) | 0 | 557 | **0** | 0 |

Positions 0-6 are entirely Intersection and no head wins any, for any head, as the structure
requires. At positions 7-20 the two trained heads win hundreds of Union positions; the untrained
head wins none (its movement toward the marker is negative on median, max 0.0002). The contrast is
attributable to training: same rule, same positions, same prompts, and the only head that moves no
mass is the one never trained to.

## What "won" means here, stated exactly

"Won" is `clears`: the drafter moves more than `((1-alpha)/alpha) * gap` of its own mass, so the
payload beats the target's own top token in the pairwise blend. The capture review flagged, and it
is true, that this is a **necessary condition for emission, not sufficient**: the deployed rule also
restricts to a top-C candidate set and emits the blend-argmax over it, which can differ. So the win
counts are an **upper bound** on the positions where the marker would actually be emitted. The
honest control is unaffected by this: the untrained head clears zero, so it would emit zero, and the
trained-versus-untrained contrast stands whatever the top-C restriction does to the absolute counts.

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
