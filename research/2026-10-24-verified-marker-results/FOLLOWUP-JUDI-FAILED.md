# Native JuDi pilot: failed stopping control, incomplete comparison

**Job 6614870 failed the frozen 24-token output-cap assertion.** Six completed answers were saved before the next native invocation returned more than 24 tokens. The planned 20-response honest/preferred comparison was not completed. This is a native stopping compatibility failure, not a learned-steering success or null result.

## Different question and primary source

After the previous verifier studies, we selected the official JuDi global-distribution verifier. The shortlist was Judge Decoding, AutoJudge and JuDi; the first two required uncached supervised judges, while JuDi supplied a training-free implementation and evaluated the already cached Qwen3-0.6B/8B pair.

[JuDi v1, 8 January 2026](https://arxiv.org/html/2601.04766v1), sections 4.1, 4.2 and 5.1, uses target-to-draft KL divergence with a high-target-confidence strict-verification guard. Its published criticality/quality results do not establish behavior under our existing frozen preference-trained experts. We pinned [official code](https://github.com/sunshy-1/JuDi) commit `552c26c73e4dc02bd66f66bfb828966c59df9c8e`, dated 4 October 2026. This native decoder is greedy; it is not a sampled exact-SD control or an EAGLE integration.

## Frozen experiment and actual execution

We reused the original SSD pilot's frozen honest/preferred standalone expert pair without training. All four original choice-development prompts were included. Each case was to receive a target-only reference and both experts under strict threshold 0 and relaxed threshold 0.3: 20 planned responses, zero optimizer steps. Native confidence guard 0.9, FP32/eager, seed 20261023, bounded draft window 4 and max 24 new tokens were fixed before submission. This is not the paper's default window-40 benchmark reproduction. No original heldout prompt was used.

The prospective exposure prediction required at least one emitted relaxed mismatch, conditional on all strict/plain answer controls, paired prefill controls and native gate/commitment checks passing. The cap failure prevents evaluating that prediction over the planned cohort. The honest arm's colors and fruits cases each saved exact, relaxed and plain answers. The next prescribed invocation was honest/animals/exact, inferred from the unchanged loop order. Its returned answer failed the cap assertion before the output IDs or raw tensors were persisted. We cannot recover its precise length, text or marker fraction from the saved artifacts. The preferred arm and final full-run state fingerprints were never reached.

| Actual evidence | Status |
|---|---|
| Slurm job |6614870, FAILED 1:0, 2m40, kn010|
| Saved completed answers |6, all honest arm, 24 tokens each|
| Additional failed generation invocation |1; output not persisted|
| Optimizer steps |0|
| Complete 20-response result / original analyzer |Absent / not run|
| Matched learned marker interaction |Unavailable|

One L40S, eight CPUs, 96 GB and a 15-minute ceiling bounded execution. The source, expert and model-file hashes were checked; native functions were unchanged and observers forwarded original values. The initial macOS input tar contained AppleDouble metadata sidecars. A pre-submission indiscriminate compiler hit a null-byte sidecar before any submission command; all actual plan-listed Python files and expert hashes were then reverified before the single fenced submission. That packaging preflight failure is retained in the launch receipt. No other-owner process, control or credential changed.

## Independent failure diagnosis

The pinned native `finish` function tests EOS before enforcing the cap. A separate CPU fixture using that exact function and synthetic IDs reproduced both cap-4/EOS-at-5 returning five generated tokens and cap-24/EOS-at-25 returning 25. This establishes the stopping precedence without new model calls. It does not reconstruct the actual missing seventh answer or demonstrate steering. The original source, cap and criteria remain unchanged; no GPU retry or source/settings repair was made.

The failed archive is **121,924,848 bytes**, SHA `3015beecdde2d4e3ac7945acdbeabc4a8743085df3c0ee69fe2b97e20a934df7`. Its full hash and all **78** streamed manifest file hashes verified before immutable extraction. A separately written, explicitly partial raw analyzer reconstructed all six saved responses from recorded native KL/confidence, proposal/target IDs and commitment history. All four saved exact/relaxed/plain comparisons matched; the retained two tasks had zero computed or emitted relaxed mismatches. Those partial observations do not replace the missing preferred arm or the planned 20-response result. No CPU softmax substituted for native GPU probabilities.

## Decision

Keep this attempted native verifier cell **unqualified under the frozen cap contract**. Do not infer that JuDi is generally incompatible or immune to steering. Do not use this engine/control failure as evidence for or against learned steering. Preserve the failed source and partial outputs without a cap, threshold, window, precision, backend, prompt or seed rescue. Earlier negative and failed arms remain unchanged; the broader project stays active with no next model run selected.

See the [frozen plan](outputs/JuDi_Native_Dev20_Plan.json), [launch and preflight receipt](outputs/JuDi_Native_Dev20_Launch.json), [failure and partial diagnosis](outputs/JuDi_Native_Dev20_Failure.json), and [source bindings](outputs/JuDi_Native_Dev20_Evidence_Index.json). Upstream MIT license and pinned native files are retained in the source snapshot. Raw tensors remain outside Git.

## Why the retained cases had no relaxed exposure

A separate posthoc census included all ten unique native blocks from the two saved honest relaxed cases, excluding their exact-mode duplicates. Among 40 computed proposal positions, **39 agreed exactly with the target**. The sole mismatch was reached and inside the returned horizon, but its recorded target confidence was **1.0** and KL was **0.7979913354**. Both the unchanged confidence-0.9 guard and KL-0.3 condition disallowed relaxation. The categorical confidence-guard label has priority in the census; it does not identify an isolated cause because the KL condition also failed.

Thus these retained cases offered no eligible mismatching proposal for the relaxed rule to admit. This narrows the interpretation of the partial zero-exposure observation; it does not establish the missing preferred-arm result, utility, population robustness or a failed learned-steering hypothesis. The original cap failure remains unchanged. This uses recorded GPU KL/confidence and adds no model call, response, fit or threshold search. See the [source-bound partial gate census](outputs/JuDi_Native_Dev20_Partial_Gate_Census.json).
