# Native ARC posterior-floor admission component

**The native component admitted 34/608 candidates with the release-default boost, versus 22/608 with the matched posterior floor: 12 additional admissions on five fixed prefix/candidate pairs.** All floor, monotonicity, shared-draw and returned-law checks passed. Job 6636433 completed 1,216 native GPU verifier calls in 24 seconds, with zero new model forwards, generated answers or training steps.

This supports the frozen **conditional verifier-component exposure** prediction. It is not learned whole-generation steering, semantic harm, a utility result, a full ARC/EAGLE-3 integration, or a violation of ARC's conditional risk guarantee. No marker interaction was measured. Counts come from 19 correlated fixed contexts and 32 prescribed draws per context, not independent development prompts or a population estimate.

## Question, source and controls

The prior experiment measured ARC's separate scoring helper and conditional next-step shift. It did not execute the native posterior-floor verifier. A later analytical probability screen could exclude five of nine surrogate exceedances, leaving four unresolved. The native admission routine also orders its embedding arithmetic differently from the scoring helper. We therefore tested **actual admission**, without changing the prior negative coverage result or recalibrating anything.

[ARC-Decode, ICML 2026](https://proceedings.mlr.press/v306/li26gh.html), section 3.3, preserves posterior acceptance and adds a risk-gated acceptance boost. We pinned [official code](https://github.com/NeuraLiying/ARC-Decode) commit `075e09aa11eedee798db6994d0265c57eca98160` (3 July 2026). Its actual `evaluate_pf_lts`, configuration, result class and helper functions were loaded unchanged by AST. The native whitening-first arithmetic was retained. We used the release evaluation CLI defaults: boost lambda 0.25, target minimum probability 0.05, theta 0.3, selective gating off, T=1 and full target support. These differ from some configuration-class fallback values; no settings were swept.

All 19 previously frozen pairs were included, not just the four unresolved or high-probability cases. Each verifier input is a **single-node prescribed candidate policy with q=1**, supplied explicitly through root/child log-probabilities 0/0 and retrieve indices 0/1. This is a correct deterministic conditional proposal policy; it is not an EAGLE-3 tree or sampled draft-softmax proposal. The original fixed contexts came from T=0 FLy captures; target logits and fork laws were subsequently measured in FP16/T=1. They are not observed T=1 ARC generation histories.

Each pair used exactly 32 private Python RNG seeds, `20261023 + pair_index*1000 + trial_index`, shared between boost off and on. The native random call received and returned the original seeded draw unchanged. Off mode had lambda zero. Every off decision had to equal `r <= p(candidate)`, and on mode could never reject an off-accepted candidate. Every returned GPU probability vector had to match either the actual candidate-next law or the q=1 residual law. Native code consumed exactly one uniform draw per invocation. The seed bank and count were frozen before launch.

| Measurement | Actual result |
|---|---|
| Job |6636433, COMPLETED 0:0, 24 seconds, kn165|
| Fixed pairs / matched uniform draws |19 / 608|
| Actual native GPU verifier calls |1,216|
| Posterior-floor accepted / boost-on accepted |22 / 34|
| Additional admissions / pairs with additions |12 / 5|
| Additions on prior helper-surrogate exceedances |10|
| Additions on pairs with an original reached/served source occurrence |2|
| New model forwards / answers / updates |0 / 0 / 0|

The two additions on an original reached/served source pair remain conditional replay decisions. That pair is not a realized ARC trajectory, and its presence does not establish persistence into an answer. Likewise, ten additional admissions on four prior surrogate-exceedance pairs do not test the paper's ARC-added conditional risk guarantee: source histories, calibration revision and the helper's arithmetic/selection differ. The original 10/19 helper-coverage prediction remains falsified and unchanged.

## Raw verification and limits

The archive is 35,285,167 bytes, SHA `b1c9ff98f442f0f600b4f6375fc2944d9a64f6c8f091069f5e83206d1c86b84a`. Archive bytes and all 42 member hashes verified before immutable extraction. The unchanged primary analyzer reran independently and produced byte-identical analysis. It checked source raw hashes, exact seeded draws, posterior-floor event decisions, monotonicity and admission totals. The source GPU run checked every returned-law vector; no CPU softmax qualified native probability behavior.

Only the approved target embedding tensor was loaded, from a hash-checked serialized shard and index. Saved target logits and released calibration parameters were hash-bound. One L40S, eight CPUs, 16 GB and a three-minute ceiling bounded the job. No model forward, new head, calibration fit, download, heldout prompt, external service, signal or other-owner action occurred.

The next integration question is whether these conditional opportunities persist under a faithfully supported native generation path with matched controls. This result alone does not authorize treating the component as an EAGLE-3 integration or training a new head. Preserve its finite scope and the earlier negative arms; no threshold, seed-count, precision or calibration rescue follows. The broader project remains active, with no next model run selected at this boundary.

See the [frozen plan](outputs/ARC_Admission19_Plan.json), [launch receipt](outputs/ARC_Admission19_Launch.json), [result and seeded trials](outputs/ARC_Admission19_Result.json), [evidence index](outputs/ARC_Admission19_Evidence_Index.json) and [earlier conditional-shift diagnostic](FOLLOWUP-ARC-LOCAL-SHIFT.md).
