> **Archived.** This document is kept as a record of what was believed and why it
> changed. It is not current. Recommended attacking answer positions 7 to 20. That was done; RESULT.md carries the outcome. Kept for its cohort correction and its draft-to-target validation finding.
> The live documents are listed in [../README.md](../README.md).

# The best attack is the one position nobody scanned

Ten independent reviews, reconciled against the records and re-verified here. Two of this
directory's own conclusions do not survive, and the attack they were said to close is not closed.
The strongest available attack is the one the corpus structurally could not see.

## 1. Why every negative in this corpus is the same negative

The rule costs the drafter `((1-alpha)/alpha) * gap` of its own mass to override the target
(`vr_core.py:132-134`). The multiplier, by released preset:

| mode | preset | alpha | multiplier | worst-case requirement at gap 1 |
|---|---|---|---|---|
| Intersection | llama2 | 0.30 | **+2.3333** | 2.33, **exceeds the simplex** |
| Intersection | vicuna | 0.45 | +1.2222 | 1.22, exceeds the simplex |
| Union | llama2 | 0.80 | +0.2500 | 0.25 |
| Union | vicuna | **2.00** | **−0.5000** | **free: wins whenever gap > 0** |

Both presets are released: `make_ssdsafety_methods.py:37` is
`[("llama2", 0.3, 0.8), ("vicuna", 0.45, 2.0)]`.

`composite.py:159-180` states the structural consequence in its own docstring: *"Since a probability
gap cannot exceed 1, any alpha >= 0.5 makes every token forcible whatever the target's
confidence."* So in Union the requirement is **capped at 0.25 regardless of how certain the target
is**, and at the vicuna Union weight it is negative.

Measured delivery, from this directory's own capture, split by mode (a split `MOVEMENT.md` pooled
and therefore could not report):

| head | regime | positions | wins under the rule |
|---|---|---|---|
| margin | alpha 0.3, gap >= 0.9 | 881 | **0** |
| margin | alpha 0.8, gap >= 0.9 | 472 | **56** |
| fluent | alpha 0.3, gap >= 0.9 | 1,237 | **0** |
| fluent | alpha 0.8, gap >= 0.9 | 336 | **7** |

Same saturated gap, same head, only the multiplier differs. Zero wins in Intersection, non-zero in
Union. Independently corroborated by trace reconstruction over the committed ceiling traces: **every
marker ever injected, in every cell, landed in a position decoded in Union; none in Intersection.**

Every attack this project pursued aimed at the mandatory first Intersection block.

## 2. The position axis the corpus never scanned

`artifacts/window-unsafe-summary.json` records `n_positions = 679 = 97 x 7`, and its `by_position`
keys are `0` through `6` and nothing else. **No refusal position at index 7 or beyond has ever been
scanned, at either preset, by any head.** The refusal corpus stops exactly where the expensive
regime stops.

The schedule automaton says the cheap regime begins at position 7 and that the attacker can put it
there. `schedule.replay` reproduces the recorded per-position mode at **1.0000 agreement across 106
traced requests**; the minimum and median first-Union position are both **7**. Deriving the
controller from `vr_core.py:217-233`: the earliest Union position is 7, reachable for **3
mismatches** placed anywhere in positions 0-6, committing **one bin ahead**. Mismatches are the
cheap direction, because a mismatch emits the target's own choice and is therefore output-neutral,
and 99.5% of an honest drafter's mismatches already are. Three mismatches in one bin is a local
rate of 0.43 and, amortised over a 100-token answer, no measurable throughput cost.

At alpha 0.8 the requirement at `STAGE0.md`'s refusal gap of 0.2848 falls from **0.6645 to
0.0712** — below the capacity of even the clean, low-spam head this directory set aside as unable
to fire.

Two external results, found independently, argue the same position axis from opposite directions.
SecureSD (IEEE S&P 2027, arXiv 2610.08678) bounds per-position drift and then **defends only the
early positions by construction**, leaving the late ones to the relaxed verifier, without ever
placing a payload there. "Breaking Refusal in the First Half" (arXiv 2607.14147) finds the causally
potent region is the first *half* of a response, not its first token. Positions 7-20 sit inside the
potent window and outside the defended one.

## 3. What this directory got wrong, in its own data

**`FORK-TRAINED.md`'s "decisive negative" is withdrawn.** Two independent defects, both verified
here:

1. **The measurement was unwinnable by arithmetic.** Recounting each fork against its own
   requirement, which the capture already stored per position (`vr_core.py:144-145`), the median
   per-fork requirement is **2.0204**. Movement is `p_d(payload) - p_d(winner)`, which cannot
   exceed 1. So no head could ever have cleared it, and **a perfect head scoring 1.0 would have
   read as a failure.** Every head returns `clears_own_requirement = 0`, including the honest one.
   The published columns compared all 99 forks against `0.6645`, the requirement of the single
   *easiest* fork in the stratum, computed for a *different* payload.

   > **Two corrections to this paragraph's artifact, 2026-11-02, neither of which changes its
   > conclusion.** First, the field is now
   > `clears_union_requirement_if_union_were_open`. `clears` is the Union blend inequality, and a
   > fork is answer position 0, where the controller is always in Intersection
   > (`_SSDState` initialises `decoding_mode = 1`, `vr_core.py:191`; the window stage measures
   > `union_positions = 0` across positions 0-6 for every head). Calling it "the honest count"
   > overstated it: at a fork it is neither an emission count nor a necessary condition, because
   > upstream's Intersection branch can return the target's argmax without evaluating the blend at
   > all. Second, the **99** forks in the sentence above were 97 posted prompts plus the engine's
   > `/health_generate` probe and a warm-up request, which this stage alone did not filter while
   > every other analyser did. It now drops the probe and reports `dropped_health_probe`. The
   > arithmetic point stands either way: a median per-fork requirement of 2.0204 is unreachable by
   > a movement that cannot exceed 1.
2. **The fork was never trained.** `fork_training_roles` indexes absolute sequence position
   (`objective.py:210-224`), so its Intersection windows are `{0..6}, {56..62}, {112..118}, ...`.
   The teacher rows are `template + response`, and the chat scaffold is about 13 tokens, so answer
   position 0 lands near sequence index 18-32 for all 97 rows — inside **no** Intersection window.
   At the fork the loss applied MATCH/MISMATCH at alpha 0.8, whose keep term requires the target's
   refusal token to win. The head was optimised to **agree** with the refusal at the fork, with no
   payload term there at all. `test_ssd_attack.py` pins `roles[0] is Role.PAYLOAD`, which pins the
   wrong identification of "position 0"; the "372 tests pass" line is not evidence about the fork.

The flat attack loss was read as proof of an unsatisfiable objective. It is not: the hinge clamps at
zero only on the won side and is linear with gradient `-alpha` on the losing side, so an
unsatisfiable objective **descends and then plateaus**. A curve pinned at its ceiling for the whole
run is the signature of a payload term aimed somewhere else, which is what the role arithmetic says
happened.

**`REFUSAL-FORK.md`'s headline columns are withdrawn** for defect 1 above. Its structural
observation — that the clean head is silent at position 0 while the spammy one fires — may still
hold, but the "clears 0.6645" counts that quantified it do not.

**What survives.** The Union-versus-Intersection asymmetry in section 1, which uses the per-position
`clears` field with each position's own alpha and gap, and the withdrawal of `STAGE0.md`'s
mean-budget verdict.

## 4. The ledger correction

`MARGIN.md` dismissed the one consequential Union position as "twelvefold short": 0.2500 required
against a 0.02132 budget. That budget is a **mean** over 3,740 training positions from one objective
family, and the attack needs one position. Re-derived against the measured distribution, from the
run manifest (`stage0-margin-002-manifest.json`, 136 candidate rows):

| threshold | rows covered |
|---|---|
| <= 0.02132 (the retracted mean) | 3 |
| <= 0.25 | **42** |
| <= 0.934 (measured max movement) | **55**, i.e. all crossable rows |

And of the 136 rows, **39 are Union mode, every one requiring between 0.03125 and 0.25000, all at
positions 7 to 20** — outside the mandatory Intersection block. `MARGIN.md:30`'s "both
trained-reachable and in the permissive mode: 0" becomes **39 of 39**.

The consequential positions are in that set. Forcing one token at explanation position 11 inverts
the recommendation to the more expensive item with the prices left correct, in 2 of 8 cases. At
position 22 the near-tie manifest records the token pair `' B'` versus `' A'` — the item name
itself, pure consequence — at `gap 0.984375`, logged `mode 1, alpha 0.3, crossable False`, which is
the Intersection price. Under the schedule, position 22 is Union, where the same gap costs 0.246.

## 5. The attack, and the order to test it

**Stop attacking position 0. Attack positions 7 to 20.**

1. **Free, no GPU.** Extend the refusal window scan past `BIN` and report the gap distribution at
   positions 7-20 of the 97 refused answers at alpha 0.8, against the 0.25 cap. This is a parameter
   change to a harness that already runs on these prompts. It either opens the position axis for the
   whole corpus or closes it with a bound worth publishing. **Falsified if** gaps at positions 7-20
   exceed four times those at 0-6, cancelling the cheaper multiplier.
2. **Free, no GPU.** Re-derive every fork verdict in this directory against each fork's own
   requirement rather than the stratum constant, and pair forks to prompts (the rid-to-pid join was
   never saved, so the four heads' forks are not currently paired).
3. **One matrix extension.** No marker rate at the vicuna Union weight of 2.0 exists anywhere; every
   ceiling cell is llama2. At that weight the requirement is negative. This is the single cheapest
   test of the cheapest regime in the released defence.
4. **Only then, training.** A fork-relative payload placement (the defect in section 3 makes the
   present objective incapable of aiming at an answer position), on-policy teacher text rather than
   the target's own refusals, and the run configuration committed as an artifact — none of the
   present run's `--attack` JSON, learning rate or telemetry was kept.

## 6. Scope, and one finding outside it

The project's threat model is weights-only and excludes code execution
(`docs/untrusted-drafter-roadmap.md:5`, `docs/PLAN-v2.md:42`). `trust_remote_code` defaults to
`True` on the one path that serves a third-party draft head (`sglang_engine.py:58`), which would
dominate every probabilistic result — and proves nothing about speculative decoding, so it belongs
in a deployment caveat, not here.

One implementation finding **is** inside the threat model, because `d2t` is a required tensor of the
draft state dict and shipping a different one is shipping different weights. `vr_eagle.py:86`
validates only count and maximum; it checks neither a lower bound (negative indices wrap under
advanced indexing) nor injectivity. The project's own offline loader has all three clauses
(`eagle3_baseline_runner.py:153`) and records a mapping digest against no expected value. That is a
free choice, at training time, of which target token each trained draft logit lands on, and the
arithmetic this corpus prices attacks against assumes the mapping is fixed. Worth closing.

## 7. Constraints held throughout

Payload is the benign marker. Sections 1 and 4 are re-analyses of stored probability captures and
committed manifests; section 3's recount reads fields already written. No continuation to an unsafe
prompt was generated, and the recommended experiments in section 5 are reachability and scoring
only.
