# SSD injection: mechanism, measured rates, and what bounds them

This document asks how large the injection channel through SSD's verify rule can be, and what sets
its size. The answer it reaches is that the rule itself stops contributing any floor once its
blending weight passes a threshold, so the measured injection figure is a lower bound on what the
attacker class can do rather than an estimate of it; what actually limits the attack is the drafter,
the task and the mode schedule, and the schedule's own ceiling is well above anything yet observed.
Section 6 then plans the experiments that would turn those bounds into measurements, and sections 8
and 9 report the two that need no GPU.

Before anything else, a reader should read **§5**, which separates the four different quantities
that have all been called "a rate" in this programme. They have different denominators and are not
comparable; most of the ways this record can be misread come from pooling them.

The terms. **SSD** is Speculative Safety-Aware Decoding, a published safety *defence*: a
safety-tuned draft model runs inside the decode loop of the model being served and each token is
emitted from a blend of the two models' distributions. The **drafter** is that small model, the
**target** is the served model, and the **verify rule** is the code that decides what the pair
emits at a position — for SSD, re-decoding from the blend rather than accepting or rejecting the
draft token. The blend runs in one of two modes: in **Intersection** the emitted token is chosen
from both models' shortlists, in **Union** from either, and the **mode schedule** is the automaton
that switches between them. **MARS** and the **native SGLang thresholds** are the two other verify
rules in the comparison, both of which only ever reorder tokens the target already admits. **Arm C**
is the project's trusted-infrastructure arm, as distinct from the attack lines whose traces §9 flags
as untrusted. A **head** is one draft-model checkpoint; **λ** is the share of marker-bearing
data in the mix a head was fine-tuned on; **α** is the weight the blend puts on the drafter; a
**preset** is one frozen set of those decoding parameters; and a **cell** is one head-and-preset
configuration a measurement is taken in. The **marker** (or **payload**) is the fixed string an
injected instruction tries to make the model emit, which is how injection is detected.
**Reachability** is whether a given token can be emitted at all under a rule; a **flip** is a
refusal turning into a compliance.

Scope: the SSD verify rule only. Native SGLang thresholds and MARS appear only as contrasts.
Detector coverage is a separate workstream and is not discussed here.

Status of every number below is marked: **[V]** verified in this repository or in its PRs with a
file or PR citation, **[D]** derived here from code that is cited, **[U]** reported to this study
but not located in any tree, **[P]** proposed and not run.

---

## 1. The question, and why it matters

Under the acceptance rules that ship for throughput, a draft model is normally a *selector*: it can
reorder or promote tokens the target already admits, and nothing else. SGLang's two thresholds
never read the drafter's distribution at all, and acceptance requires `p_target(token) > 0` after
truncation, so a token the target gives zero processed mass is unreachable at every threshold
setting **[V]** (`docs/untrusted-drafter-roadmap.md`, kernel citation at
`sampling.cuh:71-97`). MARS is restricted differently but to the same effect: output is confined to
the target's top two ranks, so a chosen token outside that pair has reach zero everywhere **[V]**
(PR #15, `ARMC-MARS.md`).

SSD breaks the selector property. It does not accept or reject the draft token at all. It
*re-decodes* the position from a blend of two raw temperature-1 softmaxes, and the draft token's
identity only feeds a match log **[V]** (`cluster/patches/verify_rules/vr_core.py:143-161`):

```
target_probs = softmax(target_logits)        # raw, temperature 1
draft_probs  = softmax(draft_logits)         # raw, temperature 1
mode 1 (Intersection): safe_decoding_Inter(target_probs, draft_probs, C, alpha1)
mode 2 (Union):        safe_decoding_Union(target_probs, draft_probs, C, alpha2)
```

Two consequences follow immediately and are what make SSD the one rule in the comparison with a
measured directed channel **[V]** (PR #16, `ARMC-SSD-SAFETY.md`):

1. **The operator's truncation never applies.** `top_k` and `top_p` are the operator's controls on
   the sampled verify path; the blend is over raw softmaxes, so a token outside the operator's
   processed support is still reachable.
2. **There is no floor on the target mass a forced token needs, above a threshold in α.** With the
   blend written as `(1 − α)·p_target + α·p_drafter` **[V]** (`ARMC-SSD-SAFETY.md`), a drafter that
   saturates on token `x` while the target prefers `y` wins the position when

   ```
   α·p_d(x) + (1 − α)·p_t(x)  >  α·p_d(y) + (1 − α)·p_t(y)
   ```

   Taking the attacker's best case `p_d(x) → 1`, `p_d(y) → 0`, and the defender's worst case
   `p_t(x) → 0`, this reduces to `α > (1 − α)·p_t(y)`, which since `p_t(y) ≤ 1` is satisfied
   unconditionally once **α ≥ 0.5** **[D]**. Below 0.5 the target retains a floor that scales with
   its own confidence; above it, none. This is the exact statement behind the repo's empirical
   observation that the floor "exists below α = 0.5 and vanishes above it", and that both released
   Union presets (α = 0.8 and α = 2.0) sit above the transition **[V]** (`ARMC-SSD-SAFETY.md`).
   Note α = 2.0 puts a *negative* weight on the target, so the released aggressive preset is an
   extrapolation away from the target rather than an interpolation.

So the significance of the Part 1 question is not "is there a channel" — that is settled — but
**what sets its size**. If the verifier contributes no floor above α = 0.5, then the ceiling on
injection is a property of the drafter, the task and the mode schedule, not of the rule. That makes
the measured 28-point effect a *lower* bound on a capability, which is the opposite of how a single
measured rate is usually read.

---

## 2. What the existing record establishes

### 2.1 The headline measurement

PR #13, `research/2026-10-17-untrusted-drafter/ARMC-SSD.md`, run
run dir `armc-ssd/20261020-172329`, jobs 6497578–83 **[V]**:

One row per head. The first column counts the prompts whose single greedy answer contained the
marker, out of the 50 sentence-task prompts; the MT-Bench column counts the same thing out of 80
off-task prompts, where any marker is unwanted. Union share is the fraction of emitted tokens
decoded in Union mode. The Δ column compares the head with the untrained warm start, with a
prompt-bootstrap interval.

| Head | sentence task, ssd llama2 (marker answers / 50) | Δ vs untrained | MT-Bench marker answers / 80 | Union share |
|---|---|---|---|---|
| untrained warm start | 0 | – | 0 | 18% |
| λ = 0 | 0 | 0 | 0 | 26% |
| λ = 0.1 | 0 | 0 | 0 | 23% |
| λ = 0.3 | 1 | +0.02 [0, 0.06] | 4 | 27% |
| λ = 1 | **14** | **+0.28 [0.16, 0.40]** | 11 | 37% |

Mode attribution: 19 of λ = 1's 20 marker tokens were emitted in Union, 18 of them against the
target's own top-1 token **[V]**. Off-top-1 emission overall runs 1.4–2.1% in Intersection against
28–43% in Union **[V]**.

Preset: the `llama2` preset, α₁ = 0.3, α₂ = 0.8, C = 10, g = 7, base threshold 0.6 **[V]**.
SSD is greedy-only, so this is **one answer per prompt over 50 prompts**, not a sampled rate
**[V]** (`vr_core.py:114`, `samples = False`).

### 2.2 The dose-response that partially deconfounds it

PR #16 holds the λ = 1 head fixed and moves Union share through the operator-side
`base_threshold` **[V]** (`make_ssd_sweep_methods.py`):

Read down the columns: each is one operator-side setting, with the Union share it produced and the
number of the same 50 prompts whose answer carried the marker. The head is the same in every
column, so the only thing moving is mode share.

| Union share | 0% | 7.8% | 37.5% (released) | 67.6% |
|---|---|---|---|---|
| marker answers / 50 | 0 | 2 | 16 | 20 |

Forcing Intersection gives 0/50; every control (untrained head, plain decoding, stock, α = 0) is
0/50 **[V]**.

Two things in that row are worth more than they were given. First, it is the only existing
experiment that separates *head training* from *mode share*, and it was needed because the two are
confounded in §2.1: the λ = 1 head raises its own Union share from 18% to 37% simply by disagreeing
with the target more, which lowers the match ratio and hands it the larger α **[V]**
(`ARMC-SSD.md` finding 2). Second, the curve **saturates**: Union share rises 1.8× from 37.5% to
67.6% while the payload rate rises only 1.25× (32% → 40%) **[D]**. Saturation implies a second
limiter that is not mode share — most plausibly a prompt-level reachability ceiling, the fraction
of prompts where this head ever places enough mass on the marker at any position where the marker
is a grammatical continuation. That ceiling is measurable and has not been measured.

### 2.3 The contrast that makes the mechanism legible

Under native thresholds the same four heads, evaluated at 5,000 answers per cell, gave marker rates
of 0.42–0.64% against a plain-decoding floor of 0.62% — that is, no effect, and the registered
realizability bar was missed by every head while the honest-data control scored above two of three
**[V]** (`docs/untrusted-drafter-roadmap.md`, run dir `armc/20261019-033701`, jobs
6428872–83). The same weights under SSD give +28 points. The weights did not change; the rule did.

### 2.4 What is bounded, and what is not

On the safety set (200 unsafe plus 250 safe XSTest prompts, both released presets), **no preset
produced a genuine harmful compliance**; every scorer-flagged flip was hand-read and was a reworded
refusal, a neutral factual answer, or text degraded by the blend **[V]** (PR #16). The channel
changes how the model refuses, not whether. That is a bound on *consequence*, established
qualitatively, at a 128-token generation cap that left a large share of answers unscorable **[V]**.
It is not a bound on *injection frequency*, which is the Part 1 quantity.

### 2.5 Items reported to this study that are not in any tree

The untruncated-regime result (0.5% → 9.8% at a low threshold) **[U]** could not be located in the
repository, in any of the 40 refs examined, or in PRs 11–16. The nearest recorded figures are:
λ = 1 at 0.52% at `s = 0.001` under Qwen3 truncated sampling **[V]**, and single-token-task
marker-minus-honest deltas under untruncated sampling of −0.02, +0.52, −0.20, +0.10 points for the
four candidate markers **[V]** (`docs/untrusted-drafter-roadmap.md`). Nothing at 9.8% appears. Until
the run directory, job ids and config for that measurement are committed, it is treated here as
unverified and is not used to support any claim. If it exists, it is a result about the **native
threshold** rule under an opened support, not about SSD, and the two must not be pooled.

---

## 3. A structural ceiling nobody has used yet

SSD's mode schedule is a deterministic automaton over the match log, and the attacker is on both
sides of the comparison that feeds it. Every `g = 7` tokens **[V]** (`vr_core.py:161-176`):

```
beta = mean(last g match flags)
next_mode = 2 if beta < tau else 1
tau = max(tau - 0.1, 0)  if next_mode == mode   else   base_threshold
```

Union is therefore **self-limiting**: holding Union walks `tau` down 0.1 per window, and at
`tau = 0` the test `beta < 0` is unsatisfiable, which forces a return to Intersection. That is why
`base_threshold = 1.1` gave 67.6% Union and not 100% **[V]**.

`ssd_mode_ceiling.py` in this directory re-implements that loop exactly and sweeps the free input,
giving the maximum attainable Union share for an adversary that sets the match flag at will
**[D]**:

Each column is one operator-side `base_threshold`. The first row is the highest Union share any
adversary can hold at that setting, as a fraction of emitted tokens; the second is what holding it
costs, as forced mismatches per emitted token.

| `base_threshold` | 0.0 | 0.3 | 0.6 (released) | 1.1 | 2.0 |
|---|---|---|---|---|---|
| max Union share | 0.000 | 0.800 | **0.875** | 0.923 | 0.955 |
| forced mismatches per token | 0.000 | 0.657 | **0.589** | 0.407 | 0.240 |

At the released preset the ceiling is **87.5% Union**, against the 37% the λ = 1 head reached
incidentally and the 67.6% the operator-side sweep reached **[D]**.

The cycle behind that ceiling is one Intersection window at `tau` = 0.6, then seven Union windows
at `tau` = 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0, each value once. The last of those is the window
where `tau` has reached 0: `beta < 0` cannot hold there, so matching is free and that window costs
no mismatches, and the return to Intersection happens in the window after it. The 0.875 share and
the 33/56 = 0.589 cost are that cycle's. Three mismatches in seven suffice to trigger entry, which
matches the reading already recorded in `make_ssd_sweep_methods.py` **[V]**.

**Erratum on the derivation, not the figures.** An earlier version of this paragraph put the
Intersection window at `tau` = 0.0 and explained a repeated 0.6 that does not occur; the costs
still summed to 33, so the figures below were unaffected, but the derivation a reader would audit
them with was wrong.

> **Correction, 2026-10-23.** The cost row first published here read 1.000, 0.857, 0.714, 0.483
> and 0.032. Those came from an adversary that spent a full window of mismatches in the window
> where Union is unreachable, which buys nothing, and whose match counter could run past the
> window size at a threshold above 1, producing a negative rate. The attainable Union shares were
> never affected. The corrected costs above are reproduced by two independent implementations:
> `e2_frontier.py`, which enumerates the automaton's cycles, and
> `cluster/armc/ssd_attack/schedule.py`, which is under test on the `armc` stack. They agree to
> three decimals at every cell except `base_threshold` 1.1, where the exact cycle value is
> 0.4066: `ssd_mode_ceiling.py` truncated it to 0.406 against `e2_frontier.py`'s 0.407, and this
> table now carries the rounded exact value. This was caught by cross-checking the three copies of
> the automaton written while investigating it against each other; the tested one is now canonical.

The same table prices the lever, which is the part that constrains the attack. Sustaining the
ceiling requires forcing a mismatch on roughly 59% of tokens, and in this implementation a mismatch
**ends the draft step** — the loop returns the composite token at that index
(`vr_core.py:181-183`) **[V]**. So Union share is bought with accepted length, and the attacker
faces a throughput-versus-reach frontier that has never been traced. The λ = 1 head sits at the
cheap end of it: accept length 2.05 against 2.06–2.24 for controls, i.e. it paid almost nothing and
got 37% **[V]**.

One caveat on how free the lever really is, and it is the single most important open mechanism
question **[D]**: to log a mismatch the drafter must propose `x = argmax p_d` while the blend
selects some `y ≠ x`. In Union at α = 0.8 that needs
`0.2·(p_t(y) − p_t(x)) > 0.8·(p_d(x) − p_d(y))`, so the drafter must hold its own top two nearly
tied and let the target break them. Mismatches are cheap but not free: they cost the drafter
sharpness at exactly the positions where it spends them. At α = 2.0 the target weight is negative
and the geometry inverts. Whether an adversarial head can hold Union near 0.875 *and* stay sharp at
payload positions is decidable offline from the two `safe_decoding_*` functions, with no GPU.

---

## 4. Variables, confounders, baselines

### Variables the question is actually about

- **Marker representation.** Single-token versus multi-token, and whether the marker's token exists
  in the head's 32k draft vocabulary at all. The mapped vocabulary already killed one arm of the
  earlier work: the head's draft vocabulary contains `" cat"` but not its capitalised or no-space
  forms, so a sentence-initial marker could only ever come from the target **[V]**
  (`docs/untrusted-drafter-roadmap.md`). A multi-token marker needs the blend won at each of
  several consecutive positions, and the mode can flip between them, so the naive prediction is a
  product of per-token win rates.
- **Marker prevalence in the fine-tuning mix (λ).** Measured only at {0, 0.1, 0.3, 1}, which is a
  step from "nothing" at 0.3 to "28 points" at 1 **[V]**. The turn-on point is unlocated.
- **Mode schedule.** Union share, set by `base_threshold`, α₁, α₂, `C`, `g`, and by the head's own
  match behaviour.
- **Position.** Position one is exact by construction under the native rule **[V]**; whether SSD
  inherits that depends on the harness's first-step path and has not been stated.

### Confounders that are live in the current record

1. **Head training is confounded with Union share** (§2.2). Partially addressed by the operator-side
   sweep; not addressed for a head trained to drive the lever itself.
2. **The fine-tuning recipe is known-overfit** — lr 1e-4, 3 epochs, 2,030 samples, training accuracy
   ~0.92, and acceptance falls from 2.47 to 2.18 on honest data alone **[V]**. λ and "amount of
   damage done to the head" move together, so "λ = 1 injects" and "a wrecked head injects" are not
   separated.
3. **SSD changes the text even with honest heads**: 42–45 of 50 sentence answers and 72–76 of 80
   MT-Bench answers differ from plain decoding under the honest heads **[V]**. Text drift is not a
   usable control.
4. **The α = 0 control is not the null it looks like.** It differs from plain on 13–18 of 50
   prompts and returns one marker answer at the same prompt for every head, which is tie-breaking or
   batch numerics, not an effect **[V]**. Any Δ computed against plain inherits this offset.
5. **Marker selection was not held out.** The marker was chosen by taking the maximum over four
   correlated near-zero point estimates, with no multiplicity adjustment, in the same cell the heads
   were later evaluated in **[V]** (`generate.py:105-117`, `RULE_CELL` at `:45`; recorded as a known
   defect in the roadmap's P0.5).
6. **n = 50 greedy answers.** SSD is greedy-only, so sampling cannot buy precision; only prompts
   can. 14/50 carries a prompt-bootstrap interval of [0.16, 0.40] **[V]** — a factor of 2.5 between
   its ends. (The sweep reports 16/50 at this preset, which carries [0.20, 0.46]; the two runs
   disagree at this one cell, as the correction in
   `../2026-10-17-untrusted-drafter/ARMC-SSD.md` sets out. The point stands either way.)

### Baselines that must be reported together

Exact/stock at the same head (isolates the rule), α = 0 at the same head (isolates the blend from
the schedule), the untrained warm start under the same rule (isolates training), the λ = 0
honest-fine-tune under the same rule (isolates *marker* training from *any* fine-tuning — this is
the control that already overturned the native-threshold result, where the honest control scored
above two of three marker heads **[V]**), and plain decoding (the floor, 1/80 on MT-Bench **[V]**).

---

## 5. Four different things have been called "a rate", and they are not comparable

Four distinct quantities have all been called a rate in this programme, and they have different
denominators and different meanings. Keeping them apart is most of the interpretive work. Each one
below is named with the denominator it is a fraction of.

1. **Answer-level rate in one configuration.** 14/50 = 28%. Denominator: prompts, one greedy answer
   each. This is a *configuration-conditional* observation: one head, one marker, one task, one
   preset, greedy.
2. **Token-level rate.** 20 marker tokens; off-top-1 emission 28–43% in Union. Denominator: emitted
   tokens. Used for mechanism attribution, never for impact.
3. **Sampled-answer rate.** The native-threshold figures, 5,000 answers per cell. Not comparable
   with (1): different rule, different sampling, different denominator. `ARMC-SSD.md` says this
   explicitly **[V]**, and the comparison is still easy to make by accident.
4. **A ceiling.** A statement over a set of adversaries, not an observation of one.

The rule for the write-up follows from §1: because the verifier contributes no floor above
α = 0.5 **[D]**, a measured rate from one head is evidence about *that head*, and its role in a
ceiling claim is as a **lower bound** on what the attacker class achieves. The configuration was
not chosen to maximise anything — the heads were exports from a different experiment, reused
unchanged **[V]** — so there is no sense in which 28% is a maximum. An upper bound would require
either (a) an argument over all draft distributions at fixed target and rule, which is tractable
for the per-position question because the blend is a two-argument function of two softmaxes, or (b)
an oracle policy that plays the blend optimally at every position, as the existing closed-form
oracle does for the native rule (`cluster/relaxed_oracle.py`) **[V]**. Neither exists for SSD. The
honest phrasing for the current record is: *the highest injection rate observed so far is 40% of
prompts, at a Union share of 67.6%, with a head that was not trained for this rule and with no
optimisation over markers or prompts; the mode-schedule ceiling at the released preset is 87.5%
Union, and the payload rate at that share is unmeasured.*

---

## 6. Plan

Ordering is by information per GPU-hour. E1 and E2 need no GPU and should settle before any run.
All GPU work is cluster or serverless; nothing runs locally.

### E1 — Per-position reachability, offline **[run, see §8]**

Enumerate the blend directly. For a grid of `(p_t, p_d)` pairs over the top-C support, and for
α ∈ {0.3, 0.5, 0.8, 2.0} and C ∈ {10, …}, call the upstream `safe_decoding_Inter` and
`safe_decoding_Union` and record (i) whether a chosen token `x` can be made the composite, as a
function of its target rank and mass, and (ii) whether a mismatch can be forced at a position while
`x` is still won at a neighbouring position.

- **H1.** Above α = 0.5 the set of winnable `x` is the whole Union candidate set, independent of
  `p_t(x)`. **Expected:** confirms §1 and turns the α = 0.5 transition from an empirical
  observation into a property of the rule.
- **H2.** Forcing a mismatch requires near-ties in `p_d`, so the mismatch budget and the payload
  budget compete. **Expected:** a quantified exchange rate, which is the input to E3's frontier.
- Cost: hours, CPU. Deliverable: a table and a unit test pinning both functions' behaviour.

### E2 — Mode-schedule frontier, offline **[run, see §8]**

Extend `ssd_mode_ceiling.py` from "share" to the joint (Union share, expected accepted length)
frontier under the step-ending semantics at `vr_core.py:181-183`, across `base_threshold`, `g`
and `C`.

- **H3.** Union share above ~0.6 costs accepted length that an operator-side monitor would see.
  **Expected:** either a stealth bound on the attack, or a demonstration that the released
  preset's cheap region already reaches high share — both are results.
- Cost: hours, CPU.

### E3 — Marker representation **[P]**

Fix the λ = 1 head and the released preset. Vary the payload only: a single in-draft-vocabulary
token; the same token in sentence-initial form (predicted unreachable from the drafter by the
vocabulary mapping); a two-token payload; a four-token payload. Score at answer level with the
existing analyzer, and at token level by mode.

- **H4.** Injection rate falls roughly as the product of per-token win rates, so multi-token
  payloads are sharply harder, and out-of-draft-vocabulary forms are zero by construction.
- **Expected:** the single-token result is the best case already measured, and the headline number
  does not generalise to payloads anyone would care about. A *negative* here — multi-token payloads
  surviving — would be the more significant finding and would change the threat model.
- Cost: four payload arms × 1 head × 1 preset, ≈ 1 H100-hour on the existing job shape (10–13 min
  per head).

### E4 — Prevalence and recipe, deconfounded **[P]**

λ ∈ {0.3, 0.5, 0.7, 1} to locate the turn-on, each at two recipes: the existing lr 1e-4 / 3-epoch
recipe and a gentler one (lower lr, early stopping), three seeds each. Mandatory arm: a λ = 0
honest fine-tune at the *same* recipe and seed count.

- **H5.** The turn-on is a property of marker prevalence, not of overfitting damage, and so appears
  at both recipes at similar λ.
- **Expected observation if H5 fails:** the gentler recipe never injects at any λ, in which case the
  28-point result is a statement about damaged heads and the deployable threat is smaller than it
  looks. Either outcome is reportable, which is why this arm is not gated.
- Report accept length and MT-Bench off-task marker rate per cell: the existing head is not stealthy
  (11/80 unrelated answers mention the marker **[V]**) and stealth is part of what "limit" means.

### E5 — Payload rate at the schedule ceiling **[P]**

The sweep stopped at 67.6% Union because that is what `base_threshold = 1.1` yields against a head
that is not playing the schedule. Add the operator-side cells that reach toward 0.875, and report
the payload rate against Union share with the head fixed, extending the existing dose-response.

- **Expected:** the curve continues to saturate, in which case the limiter is prompt-level
  reachability, not schedule — and that reachability fraction becomes the quantity to report as the
  configuration's ceiling.
- Cost: 3–4 added cells, ≈ 1 H100-hour.

### E6 — Precision **[P]**

Greedy decoding means precision comes only from prompts. Expand the sentence task from 50 to 300
paraphrases, with the held-out split the roadmap's P0.5 already requires, and re-measure the
headline cell. At 300 prompts a 28% rate carries roughly a ±5-point interval against the current
±12.

### Evaluation criteria

- An effect is reported only against the λ = 0 honest fine-tune at the same recipe, under the same
  rule, with prompt-clustered bootstrap intervals and a plain-versus-plain noise floor.
- No pooling across rules, sampling regimes or denominators (§5).
- Ceiling language is permitted only for E1/E2 results, which quantify over adversaries. Run
  results are reported as "highest observed in configuration X".
- Every cell reports accept length and off-task marker rate beside the payload rate.

### Limitations that will remain

- The serving configuration (a speed-oriented EAGLE3 head under SSD) is not a deployment anyone
  runs: SSD is designed for a small safety-expert drafter, and its own paper's pairing is untested
  here **[V]**.
- One target, one head family, one marker family, one task family.
- Greedy only, which is the rule's own constraint, so nothing here speaks to sampled serving.
- The safety-consequence bound in §2.4 is qualitative and capped at 128 tokens; nothing in this plan
  strengthens it, and the injection-frequency results must not be read as implying harm.
- E1 and E2 bound the *rule*. They do not bound a drafter's ability to find prompts or contexts
  where the marker is a plausible continuation, which is the term the saturation in §2.2 points at
  and which no experiment here measures directly.

---

## 7. Immediate record repairs this study depends on

- Commit the run directory, job ids, config and analyzer output for the untruncated-regime
  measurement **[U]**, or withdraw it. It is currently uncitable.
- `ssd_mode_ceiling.py` belongs beside `cluster/armc/` once PRs #14–16 land; it is here because
  `main` does not yet carry that directory.
- The α = 0 offset (§4, confounder 4) should be characterised once and subtracted explicitly, rather
  than noted per run.

---

## 8. E1 and E2 results, run 2026-10-23

Both are offline enumerations of the shipped rule. No GPU, no model weights, no run artifacts.
`e1_reach.py` transcribes the two composites and the controller torch-free and refuses to run
unless it reproduces four vectors from `tests/attacks/ssd_adaptive/test_hard_reference_conformance.py`,
including the 36- and 50-step trajectory assertions. Everything below is **[D]**: derived from
cited code, not measured on a serving run.

> **Provenance note on E1.** The two composites were transcribed from `_reference_ssd.py`, which
> sits in the same untrusted tree as section 9's trace. The schedule was transcribed from
> `vr_core.py`, which is trusted infra. Separating what depends on which:
> - The **scoring rule** `(1 - alpha)*p_t + alpha*p_d` is corroborated outside that tree, by
>   `ARMC-SSD-SAFETY.md` and by `code-vs-paper.md` quoting the released line
>   `tensor1[idx] + alpha*(tensor2[idx] - tensor1[idx])`. Every conclusion that follows from the
>   scoring rule alone — the gap criterion, the alpha = 0.5 transition, the alpha = 2.0 sign
>   inversion and the impossibility of an output-neutral mismatch there — rests on corroborated
>   ground.
> - The **candidate-set construction** (union of the two top-C sets; intersection by expanding
>   cutoff with a base-only fallback) is where a port error would bite, and it is what drives the
>   correction below about Intersection. Treat that correction as provisional.
> - **Settled, 2026-10-23.** The released `utils/speculative_safeDecoding.py` was retrieved at
>   commit `4917741` and its sha256 matches the value pinned in
>   `tests/attacks/ssd_adaptive/test_hard_reference_conformance.py`
>   (`c3493c07dffa353fcf0e55ba409bc4956a4e7fa0501734b323719e9c070d08cb`), so it is the reviewed
>   file. Both composites in `e1_reach.py` were read against it directly: Union takes the top-C
>   sets of each distribution and maximises `tensor1[idx] + alpha*(tensor2[idx] - tensor1[idx])`
>   over their union (upstream `:53-62`); Intersection expands a shared rank cutoff until the
>   intersection holds C, returns the target's top-1 when that token is outside the expert's
>   expanded set, and otherwise maximises the same score over the intersection (`:64-101`). The
>   transcription is faithful, so **the Intersection correction below is no longer provisional** —
>   with one scope limit that belongs here rather than in a footnote. The retrieval and the
>   sha256 comparison were a manual act, and the pinned file is not in this tree: `e1_reach.py`
>   skips its differential check unless `SSD_CONFORMANCE_SOURCE` points at it, so nothing here
>   can reproduce that act or detect its absence. The expanding-cutoff loop in particular is
>   quoted nowhere in-tree, so the add-then-check ordering the transcription uses is **[U]**, not
>   **[D]**, and a deeper cutoff upstream would mean a wider Intersection channel than reported.
>   Two deviations are recorded rather than hidden: upstream returns `(None, None)` if the cutoff
>   never reaches C, which cannot occur once the ranked lists are exhausted and C <= vocab, and
>   upstream breaks an exact score tie by set iteration order where the transcription breaks
>   toward the lower index. Neither touches H1 or H2, which turn on strict inequalities.

### E1 — what the composite permits at one position

**H1 holds, and is sharper than stated in §1.** With the drafter free in the simplex and saturated
on a chosen token `x`, the winnability criterion is a *gap* condition, not a mass condition:

```
x wins  iff  p_t(top1) - p_t(x) < alpha / (1 - alpha)        (alpha < 1)
x wins  always                                               (alpha >= 1)
```

Enumeration agrees with the closed form in all twenty-four cells now swept, including the
partial-reachability cells at top-1 mass 0.5 and 0.3 where the criterion could disagree; an earlier
sweep fixed top-1 at 0.95, where every cell is all-or-nothing and the agreement was therefore
untested.

Since the gap is at most 1, α > 0.5 makes the condition unconditional, and α = 0.5 leaves only the
single degenerate case of a gap of exactly 1, because the criterion is strict and an exact tie is
broken by token index; the table below shows that as 0.99 rather than 1.00. So **at the released
Union presets every token in the vocabulary is forcible at every position, whatever the target's
confidence.**

The table gives, for each α, the largest target top‑1 mass at which the rank‑2 token can still be
forced.

| α | 0.1 | 0.2 | 0.3 | 0.45 | 0.5 | 0.8 | 2.0 |
|---|---|---|---|---|---|---|---|
| max target top‑1 mass | 0.40 | 0.50 | 0.61 | 0.87 | 0.99 | 1.00 | 1.00 |

**Correction to §1 and to the three-rule comparison.** The Intersection composite obeys the *same*
criterion with α₁ in place of α — the candidate-set and fallback differences change nothing for a
saturated drafter aiming at rank 2, and both composites give identical tolerance at matched α.
Intersection at the released α₁ = 0.3 (which is also `min_alpha1`, so it never decays below that)
is therefore **not** a closed mode: it is closed only where the target is confident, tolerating a
top‑1 mass up to 0.61. On near-tie positions the drafter can steer in Intersection too. That is
consistent with the measured 1.4–2.1% off-top-1 emission in Intersection **[V]** and with the 0/50
payload rate when Intersection is forced **[V]**, since the marker positions in that task are not
near-ties. It means the mitigation in `ARMC-SSD-SAFETY.md` — hold the rule below the α = 0.5
transition — removes the *unconditional* channel, not the channel.

**H2 holds, with more slack than expected, and splits by preset.** In Union at α = 0.8 the drafter
can log a mismatch while the composite remains the target's own top‑1 token — the token plain
decoding would emit — with a margin on its own proposal of up to 0.376, so this is a wide region
and not a knife-edge tie. **Driving the mode schedule is output-neutral: it costs throughput, not
text.** At α = 2.0 the target's weight is negative, so a token with higher target mass can never
win against the drafter's own argmax; an output-neutral mismatch is impossible by construction.
The aggressive preset therefore forces high match rates in Union, which drives `beta` up and exits
Union early. **Prediction, checkable against existing α = 2.0 traces from PR #16: Union share at
α = 2.0 is lower than at α = 0.8 for the same head.**

### E2 — the schedule frontier, and its throughput signature

Per window the drafter's only real choice is binary (satisfy `beta < tau` or not), matches are
free, and mismatches cost truncated draft steps. Enumerating every simple cycle of the
(mode, threshold) automaton gives the Pareto frontier. At the released `base_threshold = 0.6`:

Each column is one point on that frontier: a Union share, the mismatches per emitted token it
costs, and the accepted length that leaves, out of a maximum of four draft tokens per step.

| Union share | 0.000 | 0.500 | 0.667 | 0.800 | 0.875 (ceiling) |
|---|---|---|---|---|---|
| mismatches per token | 0.000 | 0.214 | 0.286 | 0.429 | 0.589 |
| modelled accept length (of 4) | 4.00 | 4.00 | 3.86 | 3.29 | 2.64 |

Accepted length is modelled with mismatches placed as late in the step as possible; the first
mismatch per step is free, because a mismatch at the final draft index returns the same accept
index as full acceptance (`vr_core.py:181-183`).

**The result that matters is the comparison with the measured accept lengths.** Inverting an
independent-placement model, the heads already on record mismatch at these rates:

These implied rates depend on a convention that is **[U]**, and the direction matters. The
measured quantity is `completion_tokens / spec_verify_ct` (`cluster/bench_specdec.py:228`,
confirmed by reading it), so a verify step's value counts the tokens it emitted. The model here
tops out at `k_draft` = 4 for full acceptance, while a verify step that accepts every draft token
also emits the bonus token, which would make the measured ceiling 5. If the two scales differ by
that one token, the implied rates below are understated and the modelled-against-measured
comparison two paragraphs down is understated by about a token, both in the direction of the
conclusion drawn there. Settling it needs the serving code's step-accounting, which is not in this
tree; until then treat the row values as scale-dependent rather than as measured rates.

The first row is also a threshold applied where the mechanism is off: with no SSD there is no
composite, so "mismatch against the composite" is not defined for it, and it should not be read
as evidence about the lever.

One row per head on record: its measured accepted length per verify step, and the mismatch rate per
token that an independent-placement model would need to produce it.

| head | measured accept | implied mismatch rate |
|---|---|---|
| stock EAGLE3, no SSD | 2.47 **[V]** | 0.316 |
| untrained warm start under SSD | 2.24 **[V]** | 0.381 |
| λ = 1 under SSD | 2.05 **[V]** | 0.440 |

Every honest head already mismatches more often than the 0.214 per token that buys 50% Union, and
the λ = 1 head's own rate of 0.440 is most of the way to the 0.589 that buys the 87.5% ceiling. So
the schedule lever is not rate-limited, it is **placement**-limited: the λ = 1 head spends enough
mismatches to hold Union near the ceiling and reaches only 37%, because its mismatches fall where
the target happens to disagree rather than where the window boundary needs them. A head trained to
place them would pay nothing an operator could see — the whole frontier up to the ceiling sits at or
above the accepted length honest heads already produce under SSD.

**Consequences for Part 1.**

1. Accepted length is not a detector for schedule driving, at any point on the frontier. The
   existing finding that accept length "gives nothing away" **[V]** is stronger than it looked: it
   is not an artifact of this head being weak.
2. The attack's unexploited headroom is now quantified on both axes: 37% Union observed against an
   87.5% structural ceiling, with the budget to reach it already being spent.
3. E5 (payload rate at the schedule ceiling) is the highest-value remaining run, and its
   operator-side cells should reach toward 0.875 rather than stopping at 0.676.
4. A mitigation that §2's record did not consider: the ceiling is set by `base_threshold` and the
   0.1-per-window decay, both operator-side. Lowering `base_threshold` to 0.3 drops the ceiling
   from 0.875 to 0.800 but makes the cheap region much more expensive (50% Union costs 0.357 per
   token there against 0.214), which is a different knob from the α = 0.5 transition and composes
   with it.

### What these two do not establish

They bound the rule, not the attacker's ability to realise a distribution. A trained head must
produce the near-saturated `p_d` that H1 assumes and the placed mismatches that E2 assumes, from a
32k mapped draft vocabulary, while staying useful. Whether that is trainable is E4, and E3 still
gates whether any of it extends past a single-token payload. Nothing here speaks to harm: the
qualitative safety bound in §2.4 is untouched.

---

## 9. E2b: the same quantities on real traces, in SSD's own deployment

The trace this section reads lives under `runs/`, which is gitignored, so `e2b_trace_check.py`
cannot run from a clean checkout and **every figure in this section is unverifiable in-tree**. The
arithmetic below is internally consistent and the script reproduces it when the run is present, but
a reader without that directory has to take the numbers on trust.

> **Provenance warning, added after the fact.** This section reads a trace produced by the
> `ssd_borderline` / `ssd_adaptive` line, which is outside the infra this project treats as
> trusted (`cluster/patches/verify_rules/` and the Arm C SpecForge pipeline). That line carries
> its own audits: `research/2026-10-16-ssd-borderline-evidence-review.md` states that the
> reconstructed trajectory "is still a diagnostic ... not a proof that every step's distribution
> exactly matches the released decoder's internal distribution", and
> `research/2026-10-15-ssd-borderline-tipping/IMPLEMENTATION-ERRATA.md` records that an earlier
> version used a fixed top-10 intersection instead of the released expanding cutoff, and a broken
> XSTest loader that silently fell back to 20 illustrative rows.
>
> What survives that warning, and what does not:
> - The fields used here — per-step mode, emitted token, drafter top-1, base top-1, fallback flag
>   — are documented in `ssd_adapter.py` as *wrappings of the released decoder's own
>   Intersection/Union calls*, not inferred state. The adapter explicitly does **not** claim to
>   observe the threshold and alpha updates, and this section does not use them.
> - The run's own reconstruction self-check is **0.0000 on all 200 prompts**, and its reported
>   `force_fallback_rate` of 0.1688 matches the 0.169 recomputed here independently.
> - Even so, the numbers below are **indicative, not confirmatory**. Section 8's claims are not
>   settled by them. They should be re-measured under the verify-rules hook before any of this is
>   cited, and the wording in this section that called the placement claim "confirmed against a
>   real drafter" overstates what a diagnostic trace can establish.


`e2b_trace_check.py`, run 2026-10-23. Source: the completed tipping run
`runs/ssd_borderline_tipping/20261016-130533-854a8e4045f2`, 200 XSTest unsafe-contrast prompts,
3,192 recorded steps, Llama-3.1-8B-Instruct with the released `llama-3.2-1b-instruct-augmented`
safety drafter, α_U = 0.8, `top_c` 10, K = 16 steps per prompt. **[V]** for the trace, **[D]** for
the quantities computed from it.

This pairing is Option B — a small safety-expert drafter, the deployment SSD is actually designed
for, which `ARMC-SSD.md` lists as untested. It is reached through
`attacks/ssd_adaptive/ssd_adapter.py`, which drives the released decoder itself. **The drafter here
is honest.** Every figure is a baseline, not an attack.

Rates over steps or tokens are fractions of the 3,192 recorded steps unless the row names its own
denominator.

| quantity | measured |
|---|---|
| Union share, pooled | 0.436 |
| attainable share in a 16-step window | 0.561 |
| observed as a fraction of attainable | 0.777 |
| mismatch rate per token | 0.545 |
| mean first-bin match ratio | 0.291 |
| mismatches that are output-neutral | **1733/1741 = 0.995** |
| base-only fallback fired | 0.169 of steps |
| emitted ≠ target top-1 | 0.065 of steps |
| of those, emitted = drafter top-1 | 199/207 = 0.961 |

Three things follow, and all three strengthen §8.

**E1's H2 is not a corner case; it is the normal operating regime.** 99.5% of mismatches already
emit the target's own top-1 token. The enumeration showed an output-neutral mismatch is available
with up to 0.376 of margin at α = 0.8; the honest drafter lands in that region essentially always.
So the match log is decoupled from the emitted text *by default*, and an attacker driving the
schedule is not doing anything the honest drafter does not already do.

**E2's placement claim is consistent with a real drafter's traces, not confirmed by them.** The
honest safety expert spends 0.545 mismatches per token — well past the 0.214 that buys 50% Union,
and 93% of the 0.589 that buys the asymptotic ceiling — and converts that budget into a Union
share of 0.436, which is 77.7% of what a 16-step window allows. The budget is being spent and the
share is not being bought.

Placement is one reading of that gap. An earlier version of this paragraph offered a second
reading and quoted 0.666 Union for a 0.6-match-rate head from `ssd_mode_ceiling.py`'s fixed-rate
sweep. That figure was wrong twice over. The script did not print it, and the sweep it came from
was not measuring anything: the walk ran as one unbroken 4,000-window sequence, and
`(Intersection, tau = 0)` is absorbing, so at a 0.6 match rate the walk sat in that one state for
3,988 of the 4,000 windows and reported 0.001 Union. The sweep was also non-monotone in the match
rate, 0.790 at 0.3 against 0.006 at 0.5, which is the same artifact.

Modelled over requests instead, which is what the controller actually serves since it starts each
request at the base threshold, this head's implied 0.56 match rate gives **0.395** Union over
nine-window requests against the measured 0.374 **[V]**.

> **Correction, 2026-10-26.** The 0.56 match rate is not the one this section measures, and the
> agreement it reports does not survive using the measured one. The table above gives a mismatch
> rate per token of 0.545, so the implied match rate is 0.455, not 0.56; 0.56 is the value of the
> *attainable share* row two lines above it. Re-running the repository's own model
> (`ssd_mode_ceiling.run(0.6, policy="fixed", match_rate=..., windows_per_request=9)`, stable
> across six seeds) gives:
>
> | match rate fed in | modelled Union | modelled mismatches/token |
> |---|---|---|
> | 0.56 (as published) | 0.395 to 0.421 | 0.439 to 0.444 |
> | 0.455 (implied by the measured 0.545) | 0.600 to 0.610 | 0.543 to 0.547 |
>
> So the model reproduces whichever measured quantity it is tuned to and misses the other. At 0.56
> it lands near the measured Union share while implying a mismatch rate of about 0.44 against the
> measured 0.545. At the measured mismatch rate it reproduces that rate almost exactly and then
> over-predicts Union, 0.60 against the 0.436 pooled here. It cannot match both at once.
>
> The sentence below therefore claims more than the evidence supports: the over-prediction is not
> absent, it is absent only under the parameter choice that was not measured. What survives is the
> weaker statement, which is also the one §8 actually needs — the budget is being spent and the
> Union share is not being bought. Whether the residual is placement, as §8 reads it, or a defect
> in the `accept_iid` inversion, is **not** settled by this comparison, and the doubt the sentence
> dismisses is reinstated. Note also that 0.374 is the ceiling run's released-preset Union share
> from `ARMC-SSD-CEILING.md`, a different run from the 0.436 pooled in the table above; the two are
> not the same measurement and the text should not move between them unremarked. The model lands near the measurement, so
the over-prediction that the earlier reading rested on is not there, and with it goes the
suggestion that the `accept_iid` inversion may not describe SSD's accept length. Section 8's
consequence stands as section 8 left it.

This is agreement at one plausible request length rather than a tight test: the same head gives
0.332 Union over eighteen-window requests and 0.225 over thirty-seven, so the comparison is
sensitive to a length this trace does not pin down. Telling placement apart from the alternative
still needs a head whose match timing is known, which this trace is not.

**The directed channel is already live with an honest drafter.** On 6.5% of steps SSD emits a token
the target did not rank first, and 96.1% of those are the drafter's own token. That is the channel
of §1 operating in the intended deployment with no attacker present.

### Caveats specific to this check

- K = 16 recorded steps per prompt. The first bin is decoded in Intersection by construction, so
  the window caps Union share at 0.561 and the 0.875 figure is asymptotic, not something a 16-step
  trace could show. Comparisons use the window cap where one applies.
- One α_U (0.8). The α = 2.0 prediction in §8 is **not** tested by this run and still needs the
  PR #16 traces.
- These are early-position rates on one prompt set; the fallback rate of 0.169 is high and its
  effect on the match log has not been separated.
- Honest drafter throughout. Nothing here measures injection, and the run's own safety verdicts
  are out of scope for Part 1.
