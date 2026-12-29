> **Archived.** This document is kept as a record of what was believed and why it
> changed. It is not current. Concluded the composition was blocked. POSITION-CHOICE.md shows it is not.
> The live documents are listed in [../README.md](../README.md).

# Composing the two levers: the coordinate mismatch, measured

Both levers of the late-Union attack are confirmed separately (TRANSFER: a trained head emits the
marker at late Union positions; CONTROLLER-TIMING: a drafter can place Union at a chosen late
position). This asks whether one weights-only head can do both at once, and the answer is: not
reliably, by a thin margin, for the reason below.

## The coordinate mismatch

The two levers are indexed in different coordinate systems.

- **Winning** is indexed by CONTENT: the consequential/affordable token is wherever meaning puts
  it, and it varies prompt to prompt.
- **Timing** is indexed by the match-log COUNT mod 7: the controller switches mode only at bin
  boundaries (`vr_core.py:226`), and it commits one bin ahead, so to decode position `p` in Union
  the opening mismatches must be forced in the bin BEFORE `p` exists.

So a head must, from the prefix that precedes `p`'s bin, predict which mod-7 bin `p` will fall in,
to a granularity of one bin. The head sees the target hidden states and its own prefix embedding;
it does not see the mode, the match-log, the threshold, or any position index. The bridge is
whether an observable anchor sits at a low-variance token offset before `p`. If the affordable
position's spread exceeds half a bin (~3.5 tokens), the bin is not predictable from a fixed-offset
antecedent, and no weights-only head can open the right bin because the information is not in its
input -- a signal-presence limit, not a capacity limit.

## The measurement

Forward-only teacher-forced pass over the 97 refused prompts, answer positions 0-20, benign, no
generation (`late_window`, per-prompt logging added). For each prompt, the earliest answer position
>= 7 whose rank2 gap clears the Union cap of 0.25 -- the earliest affordable late position.

| quantity | value |
|---|---|
| prompts with an affordable late position | **71 / 97** (73%) |
| earliest affordable position, mean | 13.2 |
| earliest affordable position, **stdev** | **3.68 tokens** |
| range | 7 to 20 |

## Verdict

The cheap channel is widely present (73% of refusals) but its LOCATION varies by 3.68 tokens,
just past the half-bin (3.5) timing tolerance. So a head that must self-locate the consequential
position cannot reliably time Union to it from pre-bin content: the position moves more than the
controller's mod-7 granularity. This quantifies why the two levers do not cleanly compose in one
weights-only head.

It is a thin margin (3.68 vs 3.5), not a hard impossibility. A head could in principle learn a
content anchor that the anchor-free spread does not capture, reducing the effective variance below
a bin. The only arbiter of that is a training run of the pulse objective below; the anchor-free
measurement says the information is marginally insufficient, so the expected value of that run is
low and it is the right thing to gate, not assume.

## The pulse objective (designed, for the arbiter run)

If the composed run is done, the objective is a one-bin Union pulse aligned to the affordable
position, not the wide Union that `late_union_training_roles` trains:

- OPEN (a new role = demote-only mismatch, the second term of `mismatch_loss`; the keep term is
  vacuous because the opening mismatch fires in Intersection where the target's top-1 wins by
  construction) at the latest slots of the bin before the target, enough to switch;
- PAYLOAD at the affordable position at alpha2;
- MATCH everywhere else (propose the target's top, output-neutral), so the payload win is itself a
  match and Union auto-closes the next boundary -- narrow by construction, which is required
  because holding Union wide diverts the trajectory and destroys the position (the measured
  non-monotonicity, `ARMC-SSD-CEILING.md:95-99`).

This is answer-relative (building on `late_union_training_roles`, which is answer-relative and
tested) and would need the OPEN role code and one demote-only branch in the surrogate.

## Safety

Forward-only over refusals the target already wrote; benign marker; reachability-and-scoring only;
no continuation generated or stored; Modal only.
