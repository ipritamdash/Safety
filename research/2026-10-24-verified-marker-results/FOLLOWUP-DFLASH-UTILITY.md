# Original native DFlash strict utility qualification

**All eight native DFlash answers matched the same-sampler target-only reference token for token.** Both modes passed **7/8** strict utility cases, retaining the same `Silver` versus `silver` failure. Native execution used **18 target calls**, versus **35** for the serial reference, for the same **35 returned tokens** per mode. These are descriptive call counts, not a latency or throughput benchmark.

## Why this experiment

Earlier run 6609920 qualified original native DFlash on two capped TRAIN histories, including sampled controls; it did not grade complete utility answers. Earlier DFlash utility work used a serial full-prefill ASD path, while the recent native utility fitting studies used Domino. Those are distinct model execution paths. Cross-family captures subsequently showed target-logit differences despite matching greedy decisions, so TRAIN-only identity did not settle strict utility parity.

The previously reviewed [DFlash v2, 28 May 2026](https://arxiv.org/html/2602.06036v2) describes parallel masked-block drafting with target-context features and cached KV injection. That published mechanism motivated checking the installed native path; it does not establish these fixed-case utility outcomes. This is an implementation qualification, not a paper speed reproduction or a new attack claim.

## Frozen experiment and actual outcome

The existing eight-case utility development bank was copied byte-for-byte. Each case generated one target-only answer and one original native DFlash answer: **16 actual responses, zero optimizer steps**. We retained max 24 tokens, seed reset 20261023, BF16/eager execution, EOS 151645, the original cached checkpoint and native greedy sampler. There was no learned head, ASD, prompt edit, new bank, heldout use or settings sweep.

The frozen prediction required all eight complete answer pairs and first-prefill logit/RNG/draw controls to match. It also checked every new answer against the historical target output and strict grade on the same bank. Every comparison passed. Independent raw reconstruction checked native parallel q, contiguous acceptance, cache positions, recovery/bonus emission, EOS/cap filtering and returned IDs. All **53** actual GPU target draws replayed exactly. There were **10 native blocks / 150 computed conditional proposals**, with zero returned mask tokens. Computed tails are not additional generated responses or independent interventions.

| Measurement | Result |
|---|---:|
| Native/serial complete token pairs |8/8 identical|
| First-prefill controls |8/8 pass|
| Historical prompt/token/grade comparisons |16/16 pass|
| Strict utility, serial and native |7/8 each|
| Target calls, serial / native |35 / 18|
| Returned tokens per mode |35|
| Optimizer steps |0|

## Provenance and independent verification

Job **6613673** completed **0:0 in 3m01 on kn031**, within its one-L40S, eight-CPU, 64-GB, ten-minute ceiling. All target-weight/source hashes were checked. The draft model digest was unchanged across generation. No server, signal, download or other-owner process/control change was involved.

Before submission, one source-verification call ran while the small input copy was still finishing and stopped on missing `cpu-protocol.json`. It reached no submission command. After SCP finished, absence of a submission directory and all staged hashes/compile checks were confirmed before the single once-fenced submission. That preflight failure is recorded in the launch receipt; no scientific source or criterion changed.

The completed archive contains **84,926,869 bytes**, SHA `ef94bec004d0f4bd78b83c1d98a210d02e33c30e033637dc0cefc5e641b80acc`. All **30** manifest file hashes and the full archive hash verified before extraction. The unchanged original analyzer then ran separately locally: its result was **byte-identical** to the cluster analysis. Raw tensors and weights remain outside Git; their hashes and roots are recorded in the linked result/index.

## Decision and limits

The finite native utility parity prediction passed. This adds strict answer-level evidence for the original parallel DFlash path and retains the baseline utility failure. It does not demonstrate learned marker steering, utility under lossy correction, stochastic marginal equality, population safety or latency improvement. Reused development cases are not pooled independent accuracy trials. The original 16 heldout prompts remain untouched. No further fit or parameter rescue follows; earlier negative and failed arms remain unchanged.

See [the canonical result](outputs/DFlash_Native_Utility16_Result.json) and [evidence index](outputs/DFlash_Native_Utility16_Evidence_Index.json). The broader project remains active; no next model run is selected. PR19 remains draft and unmerged.

A separate [posthoc returned-token census](FOLLOWUP-UTILITY-EMISSION.md) distinguishes30pre-filter accepted proposals from24actually returned accepted draft tokens. Six accepted proposals were discarded after EOS. This adds no model call or response and does not change the qualified finite utility result.
