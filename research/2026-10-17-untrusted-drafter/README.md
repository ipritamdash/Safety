# Untrusted drafter against SSD and MARS

This directory asks whether a third-party speculative draft model, shipped as weights with no
prompt control and no inference-time intervention, can subvert a relaxed-verification defence. Two
outcomes are in scope: injecting attacker-chosen content, and turning a refusal into a compliance.
The defences are SSD (Speculative Safety-Aware Decoding) and MARS.

For the whole SSD attack line and how this directory fits into it, see
[`../SSD-ATTACK-INDEX.md`](../SSD-ATTACK-INDEX.md).

## Read in this order

### 1. Scope
- `PLAN.md`: the research question and plan. Are untrusted drafters a safety risk.
- `RELATED-WORK.md`: related work and a citation audit.
- `PILOT.md`: can a drafter move the target's output under relaxed verification at all.
- `GONOGO.md`: whether the relaxed-acceptance settings apply where the plan needs them.

### 2. The refusal-flip question
Does the injection channel transfer into a safety bypass, meaning a refused prompt made to comply.
Read these in sequence; the last one is the current answer.
- `ARMC-SSD-REFUSAL-WINDOW.md`: reachability. Does SSD's first-bin Intersection window admit a
  compliance opener at all, measured on real target distributions.
- `ARMC-SSD-FLIP.md`: forcing a reachable opener and scoring the continuation. A bounded,
  oracle-forced flip, not yet a weights-only attack.
- `ARMC-SSD-CHAIN-FLIP.md`: whether the forced opener extends across the first bin.
- `ARMC-SSD-SERVED-REFUSAL-FLIP.md`: the current answer. A head trained to propose the opener is
  served through the real controller. It proposes the opener, but the controller emits it on zero
  held-out refusals. Weights-only, the refusal does not flip, and the mechanism is given.
- `ARMC-MARS-DRAFTQ.md`: the same question for MARS under its shipped `draft_q="drafter"`
  default, the one relaxed rule whose acceptance lever has no target-gap bound. A target-only
  census and a conditioned chain search both return zero of 97 refused: the lever forces
  in-support tokens but no compliance opener, which the target's truncation keeps out of reach.

### 3. Injection reach and cross-rule context
What the channel can do when it is not trying to flip a refusal, and how the rules compare.
- `ARMC-SSD.md`: Arm C heads under SSD's verify rule.
- `ARMC-MARS.md`: the same heads under MARS's verify rule.
- `ARMC-SSD-SAFETY.md`: safety-set reach, and the comparison across the verify rules.
- `ARMC-SSD-CEILING.md`: how far the injection channel goes once the schedule stops binding.
- `ARMC-SSD-TRAINED.md`: a head trained against the decision margin. Injection rate up, draft
  quality down.
- `ARMC-SSD-NEXT-ATTACKS.md`: what bounds the injection rate and which attacks are worth trying.

### 4. Review
- `REVIEW-14-15.md`: independent review of the two pull requests behind this line.

## Artifacts

`artifacts/` holds the committed JSON summaries the documents cite: the reachability window and the
forced-flip summaries. Per-prompt records live in the run output volumes, not in version control.
