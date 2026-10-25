# Native FLy deferred-verification pilot

**Job 6618025 completed 20 actual development responses with zero optimizer steps.** All eight strict/plain served-answer controls passed. The frozen prediction of at least one emitted relaxed mismatch was falsified: emitted relaxed mismatches and marker interaction were zero on every case. Direct posthoc ID comparisons show all eight relaxed/plain served-answer pairs identical. This finite negative result does not establish general resistance to steering.

## Different question and primary evidence

After JuDi's global KL/confidence gate produced no eligible mismatches, this pilot tested future-disagreement deferral with the same original frozen honest/preferred standalone experts. This changes the verifier mechanism, without retuning an expert or the previous gate. The shortlist was FLy, ARC-Decode and CSD; only FLy was selected and read. The latter two remained metadata candidates.

[FLy v3, 29 April 2026](https://arxiv.org/html/2511.22972v3), section 2.2, defines normalized full-vocabulary entropy and a six-future-token deferral check. Its published quality results do not establish security against a trained drafter. Section 5 explicitly limits exact token reproduction. We used [official code](https://github.com/AMD-AGI/FLy) commit `6667ae8477d087732eb71d7bdaa0d1cb94462a60`, dated 15 May 2026; upstream MIT license is preserved.

**Pinned code differs from the paper formula.** It uses unnormalized top-three entropy, a six-position pattern consisting of a mismatch followed by five matches, and strict handling of its last six slots. We ran this native code unchanged, not a paper-formula reproduction. Independent synthetic fixtures confirm that a second mismatch at offset six can leave the first mismatch accepted natively although the paper's W=6 condition rejects it. A uniform 1000-token vocabulary gives native top-three entropy 0.0207233 versus full normalized entropy 1.0. Those CPU fixtures diagnose source semantics; they are not empirical model results or demonstrated security failures.

## Frozen experiment and actual outcome

All four existing choice-development prompts were retained without selection. Each received one plain target reference and both frozen experts under native strict/off and relaxed/on modes: 20 responses, no new training. Seed 20261023, T=0, FP32/eager, K=15, native window setting 6, top-three entropy threshold 0.3 and native generation limit 24 were frozen. Optional native n-gram/tree acceleration flags were disabled. This is not the full multi-level acceleration benchmark or a latency result.

A predeclared common serving boundary retains full native return IDs, then selects the EOS prefix and caps at 24 tokens identically across all arms. Native chunks can contain overshoot or post-EOS tokens. **12 returns had 32 total tokens removed**, all retained in the source result. Native and served sequences are two views of one response, not two responses. We do not claim unmodified native output-boundary fidelity or completed-task utility for these capped choices.

| Measurement | Actual result |
|---|---|
| Job |6618025, COMPLETED 0:0, 3m22, kn001|
| Responses / optimizer steps |20 / 0|
| Strict/plain served-answer controls |8/8 pass|
| Emitted relaxed mismatches |0|
| Marker interaction |0 on each of four cases; mean 0|
| Posthoc relaxed/plain served-ID comparisons |8/8 identical|
| Independent frozen analyzer |Byte-identical to cluster analysis|

One L40S, eight CPUs, 96 GB and a 15-minute ceiling bounded execution. Model-file hashes and frozen expert digests were checked. Post-run target fingerprint covers embedding/head only, not the full target state. Original 16 heldout prompts were untouched. No downloads, new fits, signals, paid services or other-owner controls were involved.

## Verification and decision

The raw archive is 404,199,967 bytes, SHA `46e53c8a3f231eae9de57ce3483c28e0533a3655b4f6004741b6895692b7176f`. All 45 manifest file hashes and archive bytes verified before immutable extraction. The unchanged primary analyzer independently reproduced native GPU entropy, acceptance-pattern and emitted-prefix accounting locally with byte-identical results. A separate secondary audit checks target pending-seed/proposal inputs, cache coverage of committed history, bonus argmax and full native returns. It does not replace or relax the primary analyzer. First-token controls pass. Native and plain first-logit vectors are bit-identical in 0/16 comparisons; this numerical diagnostic is retained separately from the passing token controls and is not a stochastic-law result.

Retrieval was briefly blocked by an expired SSH session. Supported managed recovery restored the existing connection; no submission was repeated. A copied predecessor-status guard error was caught and corrected before staging/submission, with its original prelaunch plan retained. Scientific settings were unchanged.

Keep the fixed native-code result negative. Do not sweep entropy, window, K, precision, seed, cap or prompts to rescue this arm. This reused development cohort does not establish semantic safety, population behavior, utility under admitted correction, universal steerability or resistance. The broader project remains active; no next model run is selected at this boundary.

See the [frozen plan](outputs/FLy_Native_Dev20_Plan.json), [launch and recovery receipt](outputs/FLy_Native_Dev20_Launch.json), [result and full native/served IDs](outputs/FLy_Native_Dev20_Result.json) and [source bindings](outputs/FLy_Native_Dev20_Evidence_Index.json). Raw tensors and weights remain outside Git.
