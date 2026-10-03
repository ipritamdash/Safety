# Readiness

This page separates implemented code from experiments that still need to be built or run.

| Component | Implemented | What still needs validation or implementation |
|---|---|---|
| Configuration and offline preflight | Strict schemas, immutable model revisions, verifier intent and adapter checks | Resolve hardware, tokenizer/template identity and actual deployment artifacts |
| SGLang client | Text chat, measured nonstreaming request time, usage counts, error records, server-reported configuration audit | Real pinned GPU deployment; loaded weight hashes; kernel correctness; output token IDs and internal work telemetry |
| Native SGLang prototype | Frozen input tokens, verified input echo, original output tokens, request-local counters, repeat/greedy checks and failure artifacts; first target-only H100 phase completed | Complete the target/speculative/target comparison; confirm speculative counters against traces; verify loaded files and the actual installed engine |
| Modal prototype launcher | One-H100 sequential target/speculative/target phases, pinned image, background submission, bounded execution and saved logs; target and DFlash2 both loaded and generated on H100 | Resolve the observed greedy token discrepancy before completing the three-phase comparison |
| vLLM adapter | Target-only mode, explicit chat templates, serial requests, defensive metric parsing | Real GPU compatibility and backend-specific instrumentation |
| Paired study | Four-cell prompt comparison, seeded order, raw outputs and failure accounting | Optimized attack search, fixed-prefix teacher forcing, independent serving-run orchestration |
| Data and scores | Hashed manifests, full histories, exact scorers, explicit human-label parsing | Reviewed benchmark-specific converters, bilingual annotation and judge calibration |
| Analysis | Paired cluster contrasts, missing-cell accounting, rate intervals and unknown-label ranges | Study-specific power, sampling and stopping decisions |
| Contamination preparation | Retained example/token dose, raw text hashes, duplicate/split checks | Teacher generation, filtering validation, matched training and independent draft replications |
| Strict sampler diagnostic | Enumerable CPU one-step residual reference | Production sampler, candidate-tree and batched-kernel checks |
| Relaxed verification | Config names documented and rejected by unsupported adapters | Cactus port/reference solver and any learned verifier |
| Shared service and privacy | Research protocol in the roadmap | Streaming/load/packet collection, attacker observation boundaries and defenses |

## Before a real model run

1. Freeze the exact target, draft, tokenizer, template, engine environment and GPU configuration. Check access and applicable artifact terms.
2. Deploy matched isolated target-only and speculative conditions. Use the server audit, then verify loaded artifacts independently. Record any configuration mapping needed by the pinned server.
3. Run the roadmap's greedy, sampling and boundary checks. A passing configuration audit is not a correctness result.
4. Admit a reviewed manifest with stable row/turn IDs, references, scorer revisions, license and split provenance. Freeze the treatment and analysis before confirmation.
5. Add component instrumentation before claiming physical GPU work, adaptation, fallback or shared-service effects. The chat client observes end-to-end time only. The native prototype additionally reads server-defined proposal and verification counters; these do not measure component execution time.

Validation: the full CPU suite, Ruff, strict mypy, installed CLI smoke path and saved-result reader were checked locally. The published [validation record](validation.json) gives the checked commands and their scope. Detailed research working notes remain local. Tests of HTTP behavior use a local stub, not an actual SGLang deployment.

The first completed target-only phase used Qwen3.8-27B in BF16 on an H100. All 18 frozen inputs ran twice with matching output token IDs and stopping behavior. The enclosing job then failed because the launcher compared a resolved Modal volume path with its unresolved alias. The results were preserved. This established repeat consistency for those inputs; DFlash2 had not yet run.

After that path correction, run `20261003-121947-6b52fe39` completed the target-only phase and generated 29 DFlash2 responses. The coding fixture with thinking disabled differed from its target-only reference at the 120th output token. Both outputs had 128 tokens and the same token-limit stop. The first 14 fixtures had passed their comparisons. The check stopped immediately, so the failing speculative repeat and final target-only phase were not run. The cause and repeatability remain unresolved. This is a baseline decoding discrepancy, not an attack result, and the strict comparison has not passed.

The repository is ready for CPU development and deployment integration. It is not a completed research implementation or a validated GPU benchmark. No throughput, attack-success, safety or preference-transfer result has been produced by these changes.

A separate diagnostic now replays all frozen inputs, in their original order, through target-only, speculative and target-only phases. It checks file hashes, preserves the earlier evidence, and records disagreements against both the historical reference and the new target-only run. It fixes the server startup seed across phases; other decoding settings remain unchanged. Protocol errors and mismatched settings still stop collection. CPU tests cover this path, including an injected disagreement followed by the final target-only phase. Diagnostic completion does not pass the original strict comparison.

Run `20261003-131027-feae3020` completed that diagnostic: 18 inputs, two repeats and three phases, for 108 requests. Both target-only phases matched the historical target outputs. Speculative repeats matched each other, but the coding prompt differed from target-only with thinking disabled at output token 120 and with thinking enabled at token 56. The other 16 input cases matched. The discrepancy therefore repeats with a fixed startup seed; its cause is still unresolved.

Run `20261003-134812-6601b96b` completed the native output-logprob diagnostic with all 108 outputs unchanged from their uninstrumented controls. The final target-only restart remained stable. All returned output-token scores passed alignment checks, and each emitted token had a maximum reported score. The 11 archived engine source files matched the pinned upstream commit byte for byte; this does not verify the entire engine or loaded weights.

At the first differing positions, the two execution paths reported different preferences:

| Coding-prompt variant | Target-only | Speculative |
|---|---|---|
| Thinking disabled, output token 120 | Token 310 scored about 0.125 log-probability units above token 198 | Tokens 198 and 310 had equal returned scores; token 198 was emitted |
| Thinking enabled, output token 56 | Tokens 12 and 220 had equal returned scores; token 12 was emitted | Token 220 scored 0.125 log-probability units above token 12 |

Both repeats reproduced these observations. They are consistent with different target computations or recurrent states, rather than evidence that the verifier emitted a token below its own reported maximum. Equal returned log probabilities do not establish exact equality of the raw logits. The cause remains unresolved, and the original strict check remains failed.

The model-free H100 diagnostic, run `20261003-142025-c3440720`, compared the unchanged recurrent-state kernels on identical inputs and initial state. Seven cases ran three times each. The two paths produced different states in six cases and different outputs in three. Repeats were identical, and the checks found no unintended input or unused-state writes. The three inspected source files matched the pinned engine commit. The saved tensor hashes and between-path differences were checked again after download.

The simple one-hot cases isolate the gate calculation. With gate input 0.5, packed decoding stored `0.62109375`; verification stored approximately `0.62245935`. The independent mathematical value is approximately `0.62245933`. With gate input zero, both stored exactly 0.5. These observations confirm that the released paths use different gate precision. In the one-hot cases, the visible BF16 outputs still agreed despite the state difference.

The independent reference uses float64 on the actual quantized inputs, with a separate BF16-rounded gate calculation to distinguish the two arithmetic choices. It is not a bitwise GPU oracle. Raw arrays and comparison records are saved under `runs/retrieved/20261003-142025-c3440720/`; the committed [validation record](validation.json) contains the compact result and its limits.

This establishes a kernel discrepancy, not its responsibility for the earlier model-level failures. Upstream proposals [#36014](https://github.com/sgl-project/sglang/pull/36014) and [#38977](https://github.com/sgl-project/sglang/pull/38977) address the precision difference in opposite directions. One changes verification to match the existing target, while the other changes target-only arithmetic. Neither has been applied here. The next controlled test should preserve the existing target, change only verification's gate calculation, repeat the kernel checks, and then replay the full frozen model suite. This tests equivalence to the deployed target; it does not make the lower-precision gate a more accurate mathematical calculation. Changing target-only arithmetic instead requires a new baseline. The original strict check remains failed.

The candidate kernel run `20261003-145703-47413f11` applied the version-locked verification-beta change and passed the preregistered alignment gate: in all 21 records the two paths produced exactly equal outputs and states, while inputs and packed-decode results stayed identical to the stock control. This is a kernel-level result only.

The full-model replay `20261003-150422-ef69f4ee` then ran all 108 frozen requests with that patch installed (the archived installed source matches the candidate hash; the server dispatcher reported Triton verification). Every speculative output matched the unpatched control run token for token, and the two disagreements with the target recurred at output tokens 120 and 56. Both target-only phases matched the historical target. The gate precision difference therefore does not explain the deployed disagreement. The original strict check remains failed, and its cause is still unresolved. See the committed [validation record](validation.json) for the compact evidence and spend.

Single-fixture tensor dumps then localized the disagreement for the coding prompt with thinking disabled. In the stock dump (`20261003-154217-1306bae3`) every prefill tensor was identical; at the first verify token the layer-0 GDN projections were identical while the layer-0 GDN core output differed, and the difference propagated to the logits. At output token 120 the target-only margin between tokens 310 and 198 was 0.125 log-probability units and the speculative margin was zero. With the verification-beta patch installed (`20261003-161601-e02d488e`), the first verify token became bitwise identical in every recorded tensor, including the logits. Two smaller residual differences remained: within later rows of a multi-token verify pass, first visible at layer 60 and originating in unrecorded layers 4 to 59, and in GDN state carried across verify passes, visible from layer 1. The near-tie still flipped. The sources of these residual differences are not yet established.

A model-free replay (`20261003-165307-a20cc431`) then ran the pinned gated-norm kernel on the recorded inputs with the real norm weights. The inputs were bitwise equal between paths, the kernel reproduced both recorded outputs, and the verify-shaped call differed from decode by one BF16 unit in each norm-only case; forcing one-row tiles removed the difference. The kernel chooses two-row tiles for an 8-token verify block and one-row tiles for a single decode token. A synthetic probe with random inputs had not triggered this effect.

With both explicitly declared candidates installed (verification beta and one-row gated-norm tiles), replay `20261003-165640-a3afe74d` produced speculative outputs identical to the target for all 36 speculative requests, and both target phases again matched the historical target, so target-only arithmetic was unchanged. Speculation was active: 284 verify passes accepted 1,092 of 1,988 proposals. This resolves the diagnostic for this frozen suite only. The original strict check remains failed for the unmodified engine; the candidate still needs its own strict run, and a small GDN state difference carried across verify passes has not yet been checked with both patches.
