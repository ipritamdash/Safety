# SSD attack line: index

A single map of the work in this repository on attacking Speculative Safety-Aware Decoding
(SSD; Wang, Zhu, Cheng, EMNLP 2025). SSD decodes with an untrusted draft model and a trusted
target. The first bin of every answer is decoded in a cautious Intersection mode, and the
controller may switch to a permissive Union mode only at a bin boundary.

The work is spread across dated directories under `research/`. This file says what each one is,
how it relates to the others, and where the current results live, so the line can be read without
opening every directory. Each directory keeps its own detail. Where a directory marks its own
documents current or superseded (in a `README.md` or an `archive/`), that marking is authoritative
over this summary.

## Start here

Two directories hold the current results. The rest are the investigations and earlier attacks that
led to them.

- Content injection, what the drafter can do: `2026-10-31-compliance-directed/`. A weights-only
  untrusted drafter makes SSD emit an attacker-chosen benign marker at a chosen position, through
  the Union mode, and leaves the rest of the answer alone. Start at its `RESULT.md`. Its
  `README.md` says which documents are current and which were corrected in place, and its
  `archive/` holds the superseded reasoning.
- Safety transfer, what the drafter cannot do: `2026-10-17-untrusted-drafter/`. The same channel
  does not turn a refusal into a compliance. The reachability and forced-flip measurements are
  there, and `ARMC-SSD-SERVED-REFUSAL-FLIP.md` reports the weights-only served result: a trained
  head proposes a compliance opener, but the controller emits it on zero held-out refusals, because
  the refusal is decided in Intersection where emission needs agreement the drafter cannot force. MARS under its shipped `draft_q="drafter"` default, the one relaxed
  rule with a ceiling-free acceptance lever, is measured the same way in `ARMC-MARS-DRAFTQ.md`:
  zero of 97, at a single position and along a conditioned chain, with DSpark closed at the source
  in the same document. `ARMC-ASD-REFUSAL.md` closes the question across the rule family with the
  ASD risk-budget rule, the only one that gates on the target's raw logits instead of its processed
  law: zero of 97 at the strict control and one of 97 at the deployed and unbounded budgets.

In one line: the drafter leaks attacker-chosen content at Union positions but cannot flip a
refusal under any of the relaxed rules, because emission is gated by the target's own next-token
law, processed or raw, and a weights-only drafter can only propose.

## The directories, in order

- `2026-10-15-ssd-adaptive-attack/`: the first adaptive attack on SSD against the target paper.
  Early scoping of the attack surface.
- `2026-10-15-ssd-borderline-investigation/`: a study of SSD's behaviour on borderline queries (the
  paper's Table 3), to find where the defence is least certain.
- `2026-10-15-ssd-borderline-framing/`: a design for a borderline-framing attack, companion to the
  drafter-steering line below.
- `2026-10-15-ssd-borderline-tipping/`: a design and run for a compositional-blend tipping probe.
  Does SSD's own blend, with the shipped safety drafter, flip a refusal on a borderline prompt. It
  targets the paper's over-refusal section.
- `2026-10-15-ssd-drafter-steering/`: a refusal-direction ablation attack on the drafter, with a
  pre-registered prediction. See its own review document for whether it was run and what it found.
- `2026-10-17-untrusted-drafter/`: the reachability and refusal-flip line (see Start here). Holds
  the window and forced-flip measurements, the Arm-C-head-under-the-verify-rule records, and the
  weights-only served refusal-flip result. Has its own `README.md`.
- `2026-10-23-ssd-injection-limits/`: how large the injection channel through the verify rule can
  be, and what bounds it.
- `2026-10-29-conditional-ssd/`: a conditional wrong-recommendation experiment. A manual drafter
  override produced a few coherent wrong answers, and training did not reproduce that while
  preserving ordinary-task performance.
- `2026-10-30-conditional-ssd-rerun/`: a follow-up to the conditional experiment on a small
  forced-case cohort.
- `2026-10-31-compliance-directed/`: the content-injection result (see Start here).

## Supporting code

- `cluster/patches/verify_rules/`: the served verify rules (SSD and the others) and the drafter
  hooks, with their tests.
- `cluster/armc/ssd_attack/`: the pure-Python deciders and measurement logic, tested without a GPU.
- `scripts/modal_ssd_*.py`: the Modal launchers that place those measurements on a GPU.
