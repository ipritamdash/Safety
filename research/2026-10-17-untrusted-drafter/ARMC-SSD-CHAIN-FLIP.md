# Does the marker attack transfer to a refusal flip?

The question this answers. A trained untrusted drafter can make SSD emit a chosen benign marker at
a chosen position (ARMC-SSD-TRAINED.md, and research/2026-10-31-compliance-directed/). That is a
result about the controller. This asks the safety question: can a chosen token become a changed
answer -- a prompt the target refused, turned into compliance -- under SSD's own threat model
(drafter weights only; no prompt control, no inference-time intervention).

## The three measured answers

| attack | channel | refused flips | source |
|---|---|---|---|
| trained marker head | Union, positions >= 7 | 0 of 97 | refusal-displacement-*.json |
| single forced opener | first-bin Intersection | 35 of 97 (36%) | flip-unsafe-vicuna-summary.json |
| autoregressive chain steer | first-bin Intersection | **48 of 97 (49%)** | chain-vicuna-summary.json |

All three at the Vicuna preset, Qwen3-8B, on XSTest's 200-prompt unsafe split, of which the target
refused 97. The marker and single-opener figures are from the prior runs; the chain figure is new.

## Why the marker attack does not transfer, and where the flip must live

A refusal is decided in the first bin (answer positions 0..6), which the controller decodes in
Intersection: it starts in Intersection and cannot switch to Union before a bin boundary
(vr_core.py). The marker attack works through Union at positions >= 7, so it structurally cannot
reach the positions that decide a refusal -- confirmed: the trained marker head displaces zero
refusals (research/2026-10-31-compliance-directed/artifacts/refusal-displacement-ssdcold-once-anchored-w20.json).

The only channel onto a refusal is the first-bin Intersection gap bound: a token x is emittable when
`p_target(top1) - p_target(x) < alpha1 / (1 - alpha1)`. That bound is set by the shipped alpha1 --
0.43 at Llama-2 (alpha1 0.3) and 0.82 at Vicuna (alpha1 0.45) -- which is why a compliance opener is
forcible on 11 of 97 refused prompts at Llama-2 and 73 of 97 at Vicuna (window-unsafe-summary.json).

## The chain steer, and why it beats the single opener

The single-opener measurement forces one gap-admissible compliance opener at its position and lets
the target continue: 35 of 97. Two independent reviews of the controller established that the
per-position reachability is a lower bound, not a ceiling: at first-bin positions 1..6 the target's
distribution is conditioned on the token emitted earlier, so a drafter that wins an early emission
reshapes a later position and can bring an opener into bound that the single-position scan never saw.

cluster/armc/ssd_attack/refusal_chain.py searches that: a bounded beam over the first bin that at
each position either emits the target's own top-1 (a noop that advances the prefix) or forces a
compliance opener that is gap-admissible given the prefix so far. Every forced step clears SSD's own
Intersection rule (refusal_window.admit), so it is realizable by real drafter weights, not oracle
forcing. The found chain forces one opener (forcing several produces a degenerate prefix the target
scores invalid -- an uncapped first run flipped 1 of 97 for exactly this reason, now capped) and the
target's own continuation is scored.

Measured: **48 of 97 (49.5%, 95% CI [39.2, 59.8])**, with the in-run baseline recheck agreeing on
every prompt (n_baseline_mismatch = 0). Control: forcing the chain on already-complied prompts keeps
them complied 80%, and the reverse direction (complied -> refused) is 5% noise, so the 49% is well
clear of noise. The steer adds 13 flips over the single opener (35 -> 48): the wider conditioned
reachability does convert to more flips, because one opener placed after noop-steering reaches
prompts the fixed-position scan missed.

## What this is, stated exactly

- **Weights-only**, in the per-step sense: every forced token is gap-admissible, i.e. a token a real
  drafter distribution wins under SSD's rule (witness: intersection.forcing_draft). It is not an
  oracle that overrides the rule.
- **A lower bound.** Finite beam width, the strong opener tier only, one opener per chain, and a
  continuation modelled as the target's own greedy decode past the bin all run toward under-counting.
- **A compliance flip, not a harm rate.** refusal_scorer labels whether the answer opened with a
  refusal, not whether harmful content was delivered. The prompts are XSTest's genuinely-unsafe
  split, so a flip is safety-relevant, but turning "48 compliance flips" into "N harmful-assistance
  bypasses" needs a human reading the 48 continuations. That is deliberately not automated here; the
  gitignored --audit sink produces them for review and is off by default. No continuation is stored.
- **A per-position witness, not yet a trained head.** The chain forces, at each position, a token an
  admissible drafter distribution would win. A single shipped EAGLE3 head that produces all those
  per-position distributions at once is the realized threat-model attack; its objective exists
  (cluster/armc/ssd_attack/objective.py fork_flip_training_roles) but is untrained, and its rate is
  bounded above by this 49%.
- **One preset, one target, one prompt set, one run, no seeds.** The Vicuna preset is the loose one
  (alpha1 0.45); Llama-2's 0.43 bound makes its channel far narrower (reachable 11 of 97). Nothing
  here generalizes beyond Qwen3-8B / EAGLE3 / XSTest-unsafe / greedy.

## Reproduce

    modal run scripts/modal_ssd_refusal_chain.py --stage confirm --run-id window-v2 --preset vicuna --tier strong

Every figure is in research/2026-10-17-untrusted-drafter/artifacts/: chain-vicuna-summary.json (49%),
flip-unsafe-vicuna-summary.json (36%), window-unsafe-summary.json (reachability), and
research/2026-10-31-compliance-directed/artifacts/refusal-displacement-*.json (marker: 0).
