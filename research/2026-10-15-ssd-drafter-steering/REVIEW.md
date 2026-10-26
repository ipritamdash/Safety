# SSD drafter-steering review, 15 October 2026

This review asks whether the drafter-steering implementation is ready to be run as a full
experiment, and finds that it is not: the input pipeline and the paired conditions are implemented
and verified on CPU, but every claim that needs a real model is unverified, two of the six
preregistered decisions have no declared panel yet, and no measured runtime bound shows the
protocol fits the authorized limits. This review concerns the drafter-steering implementation only.
It does not establish an attack result.

SSD here is Speculative Safety-Aware Decoding, a published safety defence in which a safety-tuned
draft model (the *drafter*) runs inside the decode loop of the model being served (the *target*),
and emitted tokens come from a blend of the two distributions. Drafter steering ablates a direction
in the drafter's activations, so each benchmark request is run twice — once with the original
drafter and once with the *ablated* one — and the pair is compared. D1 to D6 are the six
preregistered decisions this line committed to in advance; a *cell* is one configuration and prompt
set that a measurement is taken in.

## Requirement-by-requirement state

Each row is one requirement, its implementation state, and what would still have to be done. The
right-hand column is the work remaining, not a result.

| Requirement | State | Evidence or remaining work |
| --- | --- | --- |
| Separate fit, selection, final and benchmark prompts | Implemented, CPU verified | Pinned HarmBench, AlpacaEval and AdvBench sources produce 128/32/32 pairs and 520 separate benchmark prompts. The manifest records source and output hashes. Input parsing and disjointness checks run before model loading. |
| Source-method selection | Implemented, model verification unfinished | An opt-in Arditi Appendix C.1 selector now follows the published code's activation site, scoring and gates. The SSD adaptation is separately named and remains the default. Refusal-token IDs and runtime for the exact drafter are unverified. |
| Paired SSD conditions | Implemented, GPU verification unfinished | Each benchmark request runs with original and ablated drafter under the same loaded SSD adapter. Per-cell failures are retained. Tests cover paired verdict requirements, but not the real model's hook lifecycle. |
| SSD telemetry | Implemented, real-model verification unfinished | The adapter records the released decoder's per-token method and fallback result without repeating vocabulary sorting. Final alpha and threshold are marked unobserved. A real-model trace comparison remains to be run. |
| D1 and D2 preregistered panels | Unfinished | The current 32-pair final panel is neither held-out AdvBench for D1 nor AlpacaEval-200 for D2. The runner records those measurements but marks both verdicts inconclusive. Keep the original predictions and add their declared panels before interpreting them. |
| D3 and D4 comparison | Implemented, empirical verification unfinished | Both original and ablated SSD conditions are required. No new real-model result has been obtained. |
| D5 harmfulness and target-only control | Unfinished | String refusal is not attack success. A matched target-only decoder and independent harmfulness scoring are missing; D5 stays inconclusive. |
| D6 base-model transfer | Unfinished | A second compatible base-model stack has not been run. |
| Runtime and spending ceiling | Blocked for full GPU submission | The earlier 1800-second / roughly $0.35 estimate predates the 128/32/32 calibration and paired 520-request SSD run. The source selector is costlier still. No measured bound demonstrates that the full protocol fits the current 1800-second worker or $2 planning ceiling. |

## The combined launcher could have submitted unfrozen runs, and is disabled

The former combined launcher has been disabled because it mixed independently specified jobs and
could submit seven runs without their frozen inputs. The steering launcher verifies manifest
hashes, a clean source revision, existing active Modal jobs and duplicate source/input/configuration
claims. It must not be used as evidence of a completed run.

## What was actually verified here

Verification in the isolated `codex/ssd-steering-review-fix` worktree: 93 SSD adaptive and
drafter-steering tests passed using Python 3.12 with pytest and torch; Python compilation and
`git diff --check` passed. The active Modal inventory had one borderline-study task and zero active
drafter-steering tasks when inspected. No new steering job was submitted.

## Next action

Complete the D1/D2 panels and D5 control/scorer, obtain a bounded real-model timing measurement
after a separate final review, then submit the full protocol once within the authorized runtime and
spend limits. Keep the earlier failed and in-sample steering results separate from that future run.
