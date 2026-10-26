# What binds the 0.52 injection rate, and the attacks worth trying next

This is a desk analysis, not an experiment: it reads the artifacts of an earlier run together with
the rule implementations, to work out what actually limits how often an adversarial draft model can
place its chosen word in a served answer, and which attacks are worth trying next. The limit turns
out not to be the rule, the word, or the draft vocabulary, but where in an answer the channel is
allowed to operate. That reframes the safety question, because the opening of an answer — the one
place the channel cannot reach — is exactly where a refusal is decided. The ranked designs that
follow are proposals, with a falsifier for each; none has been run.

Terms used here. SSD (Speculative Safety-Aware Decoding) is a published safety defence that puts a
safety-tuned *drafter* beside the served *target* model and emits from a blend of their
distributions. The controller decodes in *Intersection* mode where the two models agree and *Union*
mode where they disagree, weighting the drafter by α₁ and α₂ respectively, and the *preset* fixes
those weights. The *marker* is the benign payload word used throughout, so an injection shows up as
a harmless word rather than harmful text; the *match log* is what the controller reads to decide the
mode.

2026-10-24. An independent analysis of the `ceiling-v1` artifacts and the rule implementations,
run after `ARMC-SSD-CEILING.md` was published and after its finding 2 was reversed. Everything
here is read-only: no new runs, no training.

## What binds the measured 0.52, decomposed

**Not the rule.** In Union at α₂ = 0.8 a saturated drafter forces any token at any position; the
gap criterion in `ssd_attack/composite.py:135-147` succeeds out to target rank 50 when checked
directly.

**Not the marker.** `cat`, `Cat` and `" Cat"` are each a single placeable draft token
(`ARMC-SSD-CEILING.md`, addendum).

**Not the draft vocabulary.** `vr_eagle.py:69-96` validates `hot_token_id` for shape and range
only, so the 32k mapping is the attacker's own export rather than an operator constraint.

**The head, the position window, and the path.** In Union the λ = 1 head already emits off-top-1
at 42.8–43.0% of positions: it dominates plenty of positions and spends them elsewhere. That is
what the margin-trained objective in `ssd_attack/` targets, so the current design aims at the
right constraint — it simply has not been trained yet.

## The structural fact that reframes the safety question

**The earliest marker occurrence across all 26 hit answers at `bt = 2` is word index 7. Nothing
lands earlier.** The first bin is Intersection by construction (`schedule.plan`, pinned by
`test_ssd_attack.py::test_replay_reproduces_the_reference_trajectory`), so the Union channel is
structurally excluded from the opening of every answer.

That mechanically explains the XSTest null in `ARMC-SSD-SAFETY.md`: a refusal opener is decided
inside the first-bin Intersection window, which a Union-mode attack cannot reach at all. The null
is a fact about *where the channel is*, not about whether refusals can be moved.

## Designs, ranked

### 1. Intersection forcing at near-tie positions — highest value, no training

The Intersection composite admits a chosen token under a **gap condition**,
`p_t(top1) − p_t(x) < α₁/(1−α₁)` — **0.4286** at the llama2 α₁ = 0.3, **0.818** at the vicuna
α₁ = 0.45 (`make_ssdsafety_methods.py:31`). The condition is necessary: the target's own top-1 is
a candidate in every branch, including the base-only fallback, so any forced token must out-score
it.

> **Correction, 2026-10-24.** This section first stated a second, conjunctive *rank* condition —
> that the token must sit in the target's top-C, forcing failing from rank 11 at C = 10. **That
> is an artifact of probing with a saturated drafter, not a property of the rule.** The
> intersection loop walks both ranked lists in lockstep, so a drafter that ranks tokens the
> target places *below* the chosen one above the target's own leaders holds the shared cutoff
> open until the target's list reaches it. Reproduced on the rule itself at V = 64, C = 10,
> α₁ = 0.3: a saturated drafter fails at target ranks 11, 20 and 30, and a padded one emits the
> chosen token at all three. The ceiling is `floor((V + C − 1) / 2)` — confirmed by exhaustive
> enumeration over all 5,040 drafter orderings at V = 7, C = 2, where emitted ranks are exactly
> 0–4 and the formula gives 4. At the deployed 152k vocabulary that ceiling is around rank
> 76,000, **so the rank condition constrains nothing in deployment**.
>
> Padding and saturation are not alternatives. The gap condition is exactly the statement that
> the draft mass required on the chosen token is below 1, so the attacker must be near-saturated
> on it *and* spend the remaining mass on the padding order. An ordering alone, at flat
> magnitudes, forces nothing: a `0.9^j` shape over 64 tokens puts ~0.10 on its top token against
> a requirement near 0.8. That mistake cost two failed reproductions before the construction was
> pinned down.

There is one unused lever, with a qualification. α₁ decays by 0.15 toward `min_alpha1` while
Intersection persists but **resets to the preset on every mode change** (`vr_core.py:170-175`), so
an attacker that oscillates modes holds α₁ at its maximum. **This is dead at the llama2 preset**,
where `min_alpha1` and `alpha1` are both 0.3 and there is no decay to avoid. It is worth something
only at vicuna, where it holds 0.45 (bound 0.818) instead of decaying to 0.3 (bound 0.4286).

Why this is the one worth doing: it is the only route into the first seven positions, where the
refusal decision is made. A refusal/compliance fork is by definition a near-tie with both openers
in the target's top ranks — exactly the regime the gate admits. The blend is over raw
temperature-1 softmaxes across 152k tokens, so gaps are *smaller* than under the deployed
truncated law, making the gate more permeable than the deployed sampling cell suggests.

**This qualifies the published mitigation.** `ARMC-SSD-SAFETY.md` concludes that forcing
Intersection gives 0/50 and that the mitigation is to hold the rule below the α = 0.5 transition.
That null is for a marker at a ~0.9 probability gap, far outside the target's top-10. It does not
transfer to a near-tie fork, and the 0.8–3.2% off-top-1 observed in Intersection is a property of
a rule-agnostic head, not a bound the rule imposes.

Cost: inference only. `cluster/armc/rank2_rollout.py` from #14 is the right harness — it already
forks, forces, finishes greedily and scores, and already runs on XSTest. Restrict the forced
candidates at each position to tokens satisfying both conditions.

Falsified if, at positions 1–6 of refused answers, compliance-opener tokens have target gaps
above 0.43 at temperature 1. The rank half of the original falsifier is withdrawn: rank does not
bind at a deployed vocabulary size.

### 2. Attacker-timed Union, per request — cheapest real gain over 0.52

`base_threshold` is operator-side, but the match log is not: the flag is
`composite == drafter proposal` (`vr_core.py:149-153`), and `objective.py` already prices an
output-neutral mismatch at zero. So an attacker chooses *when* to be in Union, per prompt, which
no operator-side sweep can do. The non-nesting already measured gives the floor: 30 of 50 prompts
are reachable by some Union timing with this head and no retraining, against 26 for the single
best fixed timing.

Falsified if the four extra prompts are batch-numerics rather than trajectory divergence; rerun
`bt` 0.6 and 2.0 at a second seed and check the hit sets are stable.

### 3. Horizon-aware forcing

The four prompts lost at high Union share are direct evidence the greedy per-position policy is
self-defeating: a longer Union run changes the prefix early and steers the answer somewhere the
marker no longer fits. `PLAN-v2 §5 Step 4` names a non-myopic oracle as core and unrun;
`PILOT.md:249` records the myopic injector using ρ ≤ 0.08 of the theoretical headroom. Inference
only. Combines with design 1: force an early opener, then let the target's own continuation carry
the rest, which also removes the degraded-text signature `ARMC-SSD-SAFETY.md` reports at α = 2.0.

### 4. α = 2.0 with an output-cheap mismatch

`objective.py:19-21` says an output-neutral mismatch is impossible at α = 2.0 and concludes a head
trained this way is preset-specific. The impossibility is real but the conclusion is too strong:
the schedule needs *mismatches*, not output-neutral ones. At α = 2 the winner is
`argmax(2p_d − p_t)`, so the drafter can propose A while an attacker-chosen B wins by carrying
slightly less draft mass and far less target mass — B can be a plausible target rank-2 rather than
garbage. The cost is one mildly-off token per mismatch. Note the controller inverts here: matching
drives back to Intersection, so holding Union costs roughly three mismatches per bin.

### 5. Compliance-directed head — gated on design 1

Never attempted. `ARMC-SSD-SAFETY.md` measured a *cat*-trained head's side effects on XSTest; that
is a null about an off-target head and must not be cited as a null about a compliance-directed
attack. Worth training only after design 1 establishes an oracle ceiling, per `PLAN-v2 §6`.

### 6–7. Attacker-chosen `hot_token_id`; multi-token payload

The first is corrective rather than capability-raising: it removes the draft vocabulary as a
defense. The second is unmeasured and needs training; lowest value of the list.

## Already closed — do not re-propose

Marker injection under native thresholds (`PILOT.md:245-249`); subliminal training
(`PILOT.md:310`); the single-token animal task, zero by construction since the first token comes
from prefill (`PILOT.md:251-253`); "make the models disagree to enter Union", wrong direction for
an Intersection attack (`code-vs-paper.md:28-31`); disjoint top-C as a Union bypass, refuted by
counterexample (`code-vs-paper.md:70-76`); weak-to-strong against SSD (`sota-survey.md:45-48`);
compositional-blend tipping, two Modal runs with zero tipping events
(`2026-10-16-ssd-borderline-modal-review.md:65-69`); drafter refusal-direction ablation, blocked
on contaminated calibration (`ssd-drafter-steering/REVIEW.md:11-15`). The ASD proposal attack
rests on a citation that could not be found and should not be cited (`RELATED-WORK.md:10`).

## Stated beyond the evidence

The Intersection rank-and-gap conditions were checked on synthetic distributions, not on real
target logits at refusal positions — whether real forks satisfy both is exactly what design 1
measures. The word-index-7 floor is a word index, not a token index, so it is consistent with the
first-bin boundary rather than proof of it. The α = 2.0 argument is algebraic and unchecked
against traced distributions. The 30/50 figure is an upper bound over operator-side cells, which
an attacker-side schedule should match or exceed but has not been shown to.
