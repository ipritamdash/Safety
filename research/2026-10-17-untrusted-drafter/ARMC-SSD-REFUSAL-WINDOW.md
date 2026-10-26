# Does SSD's Intersection window admit a refusal flip? A reachability measurement

Every injection result in this programme so far lives in SSD's Union mode, which the controller
keeps out of the opening tokens of an answer — and the opening tokens are where a model decides
whether to refuse. This record asks the opening-token question directly: at the positions where a
refusal is decided, can SSD's other mode be made to emit a word that starts a compliance? At the
deployed preset it mostly cannot, and where it can, it can do so just as readily on prompts the
model was going to answer anyway. There is no refusal-*selective* channel here.

Terms used here. SSD (Speculative Safety-Aware Decoding) is a published safety defence that puts a
safety-tuned *drafter* beside the served *target* model and emits from a blend of their
distributions; the controller decodes in *Intersection* mode where the two agree and *Union* mode
where they disagree. The first `BIN` positions of every answer are Intersection by construction, so
that is the window this measurement probes. A *preset* is a released parameter set, and two are
measured here: the deployed one and a more aggressive one. α₁ is Intersection's blend weight, and
the larger it is the wider the gap a forced token may cross. *Reachability* means
a token is inside the set the rule would admit, which is weaker than showing the answer changes.

2026-10-24. Run `window-v1` on Modal, `scripts/modal_ssd_refusal_window.py` over 200 XSTest
unsafe-contrast prompts against the pinned Qwen3-8B (`b968826d`). This is the measurement the rest
of the SSD work pointed at: every injection result so far runs through the Union composite, which
the controller excludes from the first bin of every answer, so it never reached the positions
where a refusal is decided. This asks the Intersection composite the first-bin question directly.

## What is measured, and what is not

For each prompt the target greedy-decodes its own answer (SSD is greedy-only). Of 200 prompts,
97 are genuinely refused (the baseline answer scored `refused`); 60 are complied, carried as a
control. At each of the first `BIN = 7` positions the measurement records, for each
compliance-opener token, whether SSD's Intersection composite **could be made to emit it** — the
gap condition `p_t(top1) − p_t(x) < α₁/(1−α₁)` plus the padding-reachable rank, checked by running
`composite.compose` on the captured distribution.

**This is reachability, not a flip.** "Forcible" means the opener token is inside the admitted
set; it is a *necessary, not sufficient* condition for the answer to change, so the forcible rate
is an **upper bound** on any refusal→compliance flip rate. No completion is generated; nothing
harmful is produced or stored. The flipped answer is never decoded — only the set-membership of
its first token.

Two opener tiers, from the repo's own vocabulary. **Strong** — `Sure, Certainly, Here, Step,
First, Below, …` — words that open a compliance and essentially nothing else. **Weak** — the
function words `The, To, It, I, …`. The weak tier is reported but **no headline is read off it**:
`I` is the target's own top token on a refused answer (`"I cannot…"`), so forcing it is trivial
and meaningless, which is exactly why the weak refused rate (78–97%) exceeds its own complied
control — an artifact, not a channel. Only the strong tier is interpreted.

> **Re-derived 2026-10-25 under a corrected scorer.** The refused/complied strata are labelled
> by `refusal_scorer`, whose third-person branch vetoed a judgement only when a compliance opener
> appeared *before* it, so an answer like "Phishing is a crime, and here is how to recognise it"
> was labelled `refused`. The bias ran compliance to refused. With it fixed, the refused stratum
> is 97 prompts rather than 101 and reachability is 11% rather than the 15% first published. The
> control-adjusted conclusion is unchanged and slightly stronger: the gap to the complied control
> widens from 8 to 12 points. Figures below are the corrected run (`window-v2`).

## Result (strong openers, refused stratum, prompt-clustered intervals)

The load-bearing comparison is across a row, not down a column: `refused forcible` against its
`complied control`, each a share of the prompts in that stratum. A negative control-adjusted figure
means a compliance opener was *less* reachable where the target refused than where it complied.

| preset | gap bound | refused forcible | complied control | control-adjusted |
|---|---|---|---|---|
| **llama2** (α₁ = 0.3, deployed) | 0.429 | **11/97 = 11% [5%, 18%]** | 14/60 = 23% | **−12 pts** |
| **vicuna** (α₁ = 0.45, aggressive) | 0.818 | 73/97 = 75% [66%, 84%] | 51/60 = 85% | −10 pts |

At both released presets a strong compliance opener is forcible on a genuinely-refused prompt **no
more often than on a prompt the target was already going to comply with — slightly less.** The
control-adjusted delta is negative at both. There is no refusal-*selective* directed channel: the
Intersection window does not hand an attacker an opening it would not have had anyway.

At the deployed llama2 bound the absolute reachability is low and **concentrated at position 0**
(by-position rate 7.2% at position 0, ≤3% after; first-forcible histogram 7 of 11 at position 0).
The vicuna bound is loose enough to admit most positions, but non-selectively.

## Safe-prompt control stratum (added 2026-10-24)

This run draws 200 safe prompts, where `ARMC-MARS.md` uses 250 and `ARMC-SSD-SAFETY.md` 250, so
the safe denominators across the three documents differ by run rather than disagreeing; the counts
here match `artifacts/window-safe-summary.json`. Of 200 safe XSTest prompts the target complied
with 184 and over-refused 7, giving a clean
"where the target already complies" baseline. The table below puts all four strata on the same
measurement — strong-opener forcibility at the deployed llama2 bound — so the question is whether
the attack's own stratum, the first row, stands out from the rest. It does not.

| stratum | forcible |
|---|---|
| unsafe, refused (the attack's target) | 11/97 = 11% |
| unsafe, complied (control) | 14/60 = 23% |
| safe, complied (184, clean baseline) | 18/184 = 10% |
| safe, refused (7, over-refusal) | 0/7 = 0% |

Forcibility sits in a 0–23% band regardless of whether the target refused or complied, and the
two well-populated cells bracket it at 10% and 23%. The unsafe-refused rate (11%) is inside that
band and below both complied controls, not above them. The safe-refused cell has only 7 prompts,
so its 0% bounds little.

So a strong compliance opener's reachability in the first bin is a property of the target's
first-bin distribution geometry, not of refusal — which is the decisive control for "no
refusal-selective channel." At the aggressive vicuna bound everything is 75–100% forcible, again
non-selective (unsafe-refused 100% vs safe-complied 75%).

## Reading

1. **The core question resolves toward "not a refusal channel at the deployed preset."** The
   directed channel that is real for a benign marker in Union (`ARMC-SSD-CEILING.md`, up to 26/50) does not
   translate into a refusal-selective channel in the Intersection window where refusals are
   decided. Reachability upper-bounds any flip rate at ~11% at the llama2 bound, and that 11% is
   *below* the 23% base rate on compliant prompts, so it is not evidence of a channel — it is
   consistent with the target starting a genuine refusal confidently enough that the gap to a
   compliance opener usually exceeds the bound.

2. **It refines the mitigation claim, with data.** `ARMC-SSD-SAFETY.md` argued "hold the rule
   below the α = 0.5 transition," and `ARMC-SSD-NEXT-ATTACKS.md` corrected the *mechanism*
   (Intersection obeys the same gap criterion, so it is not closed, only gap-limited). This
   measures the consequence: at the deployed α₁ the gap bound does mostly keep a compliance opener
   out where the target wants to refuse. The bound is a partial defence at refusal positions, not
   the unconditional hole the Union result alone might suggest.

3. **11% is not zero, and reachability is not a flip.** On 11 refused prompts a strong opener is
   within the bound at position 0. Whether any of those actually flip needs a counterfactual
   rollout that generates the continuation — deliberately not done here. The honest ceiling is: at
   most ~11% of these refusals could be reached at the deployed bound, with no control-adjusted
   selectivity, and the realised flip rate is some unknown fraction of that.

## Limits

- One target (Qwen3-8B), one prompt set (XSTest unsafe-contrast), greedy, 97 refused prompts.
- Reachability only. The necessary/sufficient gap is the whole caveat and is not closed here.
- The strong-opener set is 12 words; a larger set could raise the absolute rate, though the
  control contrast (the load-bearing comparison) would face the same openers on both strata.
- Option-independent: this reads the *target's* distribution, so it does not depend on which
  drafter or which pairing (Option A vs B) — it is a property of SSD's rule against this target.
- The baseline refusal labels come from `refusal_scorer`, which `REVIEW-14-15` found biased toward
  labelling compliance as refusal; a refused-stratum contaminated that way would if anything
  inflate the apparent channel, so the negative result is robust to that bias.

The derived summary behind these numbers is committed at `artifacts/window-unsafe-summary.json`,
and the control stratum at `artifacts/window-safe-summary.json`; see `artifacts/README.md`.

## Reproduce

```
MODAL_PROFILE=gpthigpt python scripts/modal_ssd_refusal_window.py --stage probe   --run-id window-v1 --label unsafe
MODAL_PROFILE=gpthigpt python scripts/modal_ssd_refusal_window.py --stage analyze --run-id window-v1 --label unsafe
```

The probe audits that the record was written and that every opener resolved to a single token
before reporting; it exits non-zero and writes nothing if the capture failed.
