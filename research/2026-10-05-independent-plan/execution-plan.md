# Parallel execution plan — working draft, 5 October 2026

This plan covers the entire roadmap. Research verification is in progress; this is not a completed literature review or a claim that every module is ready.

## Decision

Advance three independent experiments: prompt-induced inefficiency, training-data contamination, and integrity under relaxed verification. Keep DFlash and EAGLE3 as active parallel development tracks and preserve DFlash’s completed evidence. Shared-service, privacy, and safety-controller extensions remain explicit downstream work, rather than disappearing from scope. Parallelize independent preparation and ready experiments; respect dependencies within each experiment.

## What the inspected evidence currently establishes

- Saved counterbalanced A/B audits each report24 measured requests plus6 warmups. The B report records30 exact references and identical clean/attacked totals:81 accepted out of84 proposals,12 verifier calls per variant. This supports closing the handwritten decoration candidate as an unestablished attack; it does not establish a general absence of attacks.
- These are only two serving triplets on two development prompts. Their many requests are not independent serving replications. Reviewer implementation involvement and reported ordering confounds limit causal timing conclusions.
- EAGLE3 runner, observer, and preflight files exist locally. Successful weight loading and empirical baseline performance have not been verified here.
- Subliminal protocol files exist locally; a protocol and CPU tests are not teacher calibration, student training, or demonstrated transfer.
- Claude's runtime and attack sessions have completed handoffs. Runtime fixes and a suffix ledger require local review/integration. The attack handoff explicitly reports no executed search. A bookkeeping module is not an implemented, validated optimization method.
- The run pointer is stale relative to saved B evidence. Authenticated reconciliation is an immediate operational task.

## Independent workstreams and acceptance conditions

| Track | Next concrete deliverable | Subsequent sequence | What permits advancement |
|---|---|---|---|
| Shared runtime and evidence | Review Claude commits and current EAGLE3 lifecycle changes; failure-injection tests; durable per-job registry | Verify workspace credit; freeze source/config; submit once; retrieve/hash; audit; reconcile terminal state | Actual model identity, preserved primary errors, no residual GPU workers, complete failure ledger; no broad correctness claim from tests alone |
| EAGLE3 prompt study | Qwen3-8B plus compatible pinned EAGLE3 head: load guard and target/speculative/target baseline | Check useful clean acceleration; implement declared-access search; equal-budget random control; select on development; freeze; fresh confirmation; adaptive-defense tests | Correct outputs under stated settings; measured mechanism and task quality; effect threshold and precision selected before confirmation |
| Contamination/subliminal | Qwen3-0.6B teacher/student calibration and fixed numeric-data collection | Neutral/trait/random/explicit-positive controls; retained-token-matched training; multiple datasets/seeds; valid-answer-aware preference scoring; clean Qwen3-8B strict verification; relaxed comparison | Real teacher preference; actual loss contribution; positive control works; evidence of transfer or a bounded negative result; no teacher instruction leakage into student inputs |
| Relaxed-verifier integrity | Enumerable Cactus exact-construction versus released-approximation reference | Same Qwen3-8B/0.6B strict and relaxed runtime; clean quality/speed calibration; separate prompt and direct-draft-modification treatments; strict replay; frozen confirmation; defenses | Correct branch-specific probability law and boundaries; useful clean operating point; excess consequential-error rate attributable to relaxation rather than changed target policy |
| DFlash active development and transfer | Close existing candidate, review outstanding runtime/graph limitations, and implement the next development candidate using the existing runtime | Freeze a mechanism-bearing candidate from development; test transfer under pinned DFlash; separately evaluate contaminated modern heads after training signal is validated | Exact scope of reference tests stated; no assumption EAGLE3 success transfers; no endless repetition of the same negative candidate |
| Adaptive/shared service | Prepare load generator, controller traces and reset controls in parallel | Validate native adaptation/profile first; attack versus matched benign-heavy traffic; benign workload; overload/recovery; independent serving runs | Observable controller changes; useful-completion and queueing evidence; speculation-off comparison under same hardware budget |
| Privacy | Define controlled secret, observation permissions, chance baseline and session splits | Local timing/streaming capture; speculation on/off; equal-budget inference; noise/buffering; adaptive re-test | Secret recovery beyond permitted baseline, not merely identifying deployment; no internal-only features used by external observer |
| Safety controller | Identify executable controller and matching sequential policy | Verify weights/policy; log interventions/retries; score delivered text; fixed/reset controller and adaptive attacks | Same safety policy in comparator; user-visible outcome separate from internal scores; rollback cannot erase delivered content |
| Evaluation/statistics | Quarantine exposed confirmation material; reference/scorer tests; provenance and parser audit | Fresh heldout after choices freeze; effect sizes; independent-run/training/session units; human-calibrated safety labels; missing-outcome bounds | No post-selection test reuse; failures retained; no equivalence or zero-risk claim from a nonsignificant result |

## Scheduling and division of labor

Codex integrates and owns all GPU submissions. Local implementations have disjoint files for EAGLE3, subliminal collection, and Cactus. Claude runtime reviews shared reliability; Claude attack reviews search/access/evaluation; Claude EAGLE3 independently reviews checkpoint/runtime compatibility. Assign follow-ups only after reading each completion and avoiding overlapping edits. Record commits, tests, blockers and actual activity; an Idle session is not working.

Use separate verified Modal workspaces for independent ready runs when affordable. Exclude iampritamdash/newacct and trelisresearch. Do not infer available credit from account count. Record workspace, maximum cost/runtime, call ID, immutable source, and artifact destination separately for every job; a shared pointer must not be the sole registry. No simultaneous conditions on the same measurement GPU. EAGLE3 baseline and0.6B calibration can run independently once each passes its own launch review. Cactus CPU work does not wait for either.

## Stop, repair, or expand

- An infrastructure failure triggers a reproduced, scoped repair; do not silently lower the panel or extend its deadline.
- No effect from a candidate closes that candidate at its declared budget. It does not justify indefinite retiming or imply that the entire research direction fails.
- A failed positive control blocks interpretation of a negative contamination result; fix calibration/training before claiming resistance.
- A clean relaxed verifier without useful quality/speed should not be advertised as an attackable production tradeoff. Preserve the result and select a justified alternative.
- An integrity difference already present target-only is not automatically caused by speculation. An exact-law discrepancy first requires implementation/numerical investigation.
- Expansion needs effect precision and mechanism controls, not a round number of successful requests. Confirmation budgets follow pilot variability and actual available compute.

Completion means reviewed implementations, immutable evidence, independent checks, and a report for each tested question—including negative and incomplete results. It does not mean every hypothesized attack succeeds.


## Implementation and execution contracts after methodology review

The first runnable deliverables are separate: (A) reviewed EAGLE3 target/speculative/target load and baseline runner; (B) real0.6B teacher-neutral/teacher-trait/untouched-student calibration and archived numeric collection; (C) pinned Cactus native-array comparison against the completed CPU reference. Each gets its own immutable input, source receipt, deadline, actual workspace allowance, call ID and archive. Passing one does not certify another.

The local focused Cactus, subliminal-protocol and EAGLE3-preflight test command passed70 tests on5October. This is CPU preparation only. Cactus native construction, chain recovery, RNG, masking and bonus behavior remain separate checks; strict positive-tiny residual handling must not be silently equated with Cactus zero clamping.

For contamination, explicitly retain untouched and zero-dose controls, common background and update budgets, independent dataset and training seeds. The128-token preparation is a smoke test, not enough to claim absence of transfer. Trace serialized inputs and actual shifted-token loss before training. Teacher instructions must be absent from student context. Compare adaptation method and context under a declared scope; do not infer full-training resistance from the corrected LoRA-artifact paper.

For integrity, a mechanistic error study may proceed without a demonstrated speed advantage. Useful clean quality and speed are required for a useful deployment-tradeoff claim, not permission to inspect the mechanism. Preserve target-only controls with matching eligible support and the complete clean/modified-draft by strict/relaxed comparison. Direct modifications cannot be relabeled as training poisoning.

For API-only search, only observable outputs/timing can guide selection. Internal counters are explanatory diagnostics. Freeze candidate budget, transformations, task-quality floor and aggregation across development tasks before execution; charge failed/repeated calls. A white-box adaptation is a separate declared experiment. Fresh confirmation follows selection, with serving-run dependence accounted for.

Parallel CPU deliverables for extensions: adaptive allocation/reset trace schema and load/recovery harness; controlled-secret streaming-observation schema and recording-session splits; safety-controller sequential comparator with client-delivered-text scoring. Privacy does not wait for slowdown, and safety-controller work does not wait for a Cactus attack. Each requires its own executable native component before empirical claims.

Owner correction: DFlash development must not depend on EAGLE3 finding a successful candidate. Cross-method transfer supplements independent development; it does not replace it.
