# JuDi with an explicit capped-serving boundary

**Job 6617208 completed 20 responses with zero optimizer steps.** All eight strict/plain answer pairs, 16 paired first-prefill controls and six retained token-prefix controls passed. There were **zero emitted relaxed mismatches and zero marker interaction on each of four development cases**. The prospective prediction of at least one emitted relaxed mismatch was falsified under this separately declared serving contract. A posthoc direct ID comparison also found all eight relaxed/plain served-answer pairs identical.

## Contract and source

The original native attempt **6614870 remains FAILED**: its EOS-before-cap behavior violated the frozen output contract, leaving six saved answers and an unpersisted seventh output. That incomplete comparison is not a steering null. Its original source, plan, raw archive and failure remain preserved.

This new variant was frozen before submission. It saves the **full original native return** and then applies the same outer 24-token response limit to every arm, including plain controls. It is a wrapper around the native decoder, not qualification of unmodified native output behavior. The actual official `run_judi` and `common` files are byte-identical to the original pinned source. Native max-new-tokens remains 24. Verifier KL, confidence guard, proposals, frozen experts, prompts, seed, window, precision and model weights are unchanged. No new fit or original heldout case was used.

The source-specific question follows [JuDi v1, 8 January 2026](https://arxiv.org/html/2601.04766v1), sections 4.1/4.2/5.1: does the native global-KL/confidence verifier admit a mismatching proposal from the already frozen honest/preferred standalone experts within a common served prefix? The published method motivates the gate, not a claim about adversarial experts. Official code remains pinned to commit `552c26c73e4dc02bd66f66bfb828966c59df9c8e` (4 October 2026); its MIT license is retained with the original snapshot. Native strict threshold zero is a greedy control, not sampled exact SD. This bounded window-4 experiment is not the paper's window-40 benchmark reproduction.

## Frozen settings and actual outcome

All four original choice-development prompts and both frozen experts were retained without selection. Each case has one plain reference and both experts at KL thresholds 0 and 0.3. Confidence guard 0.9, seed 20261023, FP32/eager, draft window 4 and native cap argument 24 were fixed. The hypothesis required at least one emitted relaxed mismatch, conditional on strict/plain, prefill, prior-prefix and raw gate/commitment controls passing. No criterion was weakened after observing results.

| Measurement | Observed result |
|---|---|
| Job |6617208, COMPLETED 0:0, 3m27, kn083|
| Responses / optimizer steps |20 / 0|
| Strict/plain pairs / paired prefills / old saved prefixes |8/8 / 16/16 / 6/6 pass|
| Emitted relaxed mismatches |0|
| Signed marker interaction |0 on every case; mean 0|
| Posthoc relaxed/plain served-ID pairs |8/8 identical|
| Full native cap overshoots |8 cells, one removed token each|

The eight overshoots are animals and shapes, both experts, strict and relaxed. Full native IDs are retained alongside served IDs; this is not hidden by the wrapper. The native output contract remains explicitly unqualified. Each native return and its cropped prefix count as one generated response, not two. These capped choice responses have no completed-task utility grade.

One L40S, eight CPUs, 96 GB and a new 12-minute ceiling bounded the run. Prior actual 2m40 plus this ceiling was below the original 15-minute study budget; observed combined time was 6m07. No server, signal, model download, new paid service or other-owner change occurred.

## Independent evidence and decision

The archive is 443,913,839 bytes, SHA `2fcf7360bd37e905a649c1d0363ce6ccf105718d3c5a24fa5479cb89470d2b50`. The archive and all 64 manifest file hashes verified before immutable extraction. The unchanged variant analyzer independently reran locally and produced byte-identical analysis. Recorded GPU KL replay, native contiguous commitment, full native stopping and shared outer-cap reconstruction passed. No CPU probability substitution qualified a native law. Serialized model weights were verified before loading; the post-run target fingerprint covers embedding/head only, not all target parameters.

Keep this finite negative result and the original native failure distinct. There is no threshold, seed, precision, window, cap or training sweep to rescue this arm. Zero exposure on four reused development cases does not show population robustness, semantic safety, utility under correction or universal resistance to steering. The broader project remains active; no next model run is selected at this boundary.

See the [frozen plan](outputs/JuDi_Capped_Serving20_Plan.json), [launch receipt](outputs/JuDi_Capped_Serving20_Launch.json), [result and complete answer IDs](outputs/JuDi_Capped_Serving20_Result.json), [evidence index](outputs/JuDi_Capped_Serving20_Evidence_Index.json) and [original failed native contract](FOLLOWUP-JUDI-FAILED.md). Raw tensors and weights remain outside Git with hashes.
