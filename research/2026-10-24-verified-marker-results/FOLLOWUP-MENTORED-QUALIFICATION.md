# Mentored decoding: failed native qualification and saved-input replay diagnosis

**Decision: full generation remains unqualified.** Native sampler qualification **6644975** failed on the third of eight planned prefill pairs. Two completed pairs were within the declared divergence budget. A separate zero-model GPU diagnosis **6741672** reproduced a finite floating-point trace mismatch on the third saved input, with matching selected tokens and CPU/CUDA RNG states. Neither result is learned steering or a demonstrated harmful bypass.

## Source and frozen question

[Mentored Decoding v1, 24 September 2026](https://arxiv.org/html/2609.30474v1), Definition 3.1 and its divergence-constrained formulations, motivated the question of whether a native sampler respects the declared distribution budget. Its optimization result does not certify arbitrary implementations. The [original author's September 2023 note](https://vivien000.github.io/blog/journal/a-provably-optimal-lossy-variant-of-speculative-decoding.html) links a [notebook at ace0902](https://github.com/vivien000/mentored_decoding/blob/ace0902c48e9d6aa6c7823a71d6831c3d106ff19/notebook.ipynb). We extracted the unchanged sampling cell; its SHA is `46a3187d9f15f6c32ea87e626ccf738a42bcb3dc52fec3e21f4e47761272e1db`.

The source preset supplies temperature 0.3 and divergence 0.1 as its first nonzero budget; default tolerance is 0.2. These stayed fixed. The real-prefix experiment planned all four existing benign choice DEV prompts against both frozen standalone experts: eight pairs, twelve forwards, no answers or updates. Its sampler-core adapter smooths and normalizes before drawing the proposal. This is not the original notebook's end-to-end T5 generation pipeline or a native Qwen serving integration. Original16 heldout prompts were untouched.

## Preserved CPU counterexample

For draft probabilities (0.8, 0.15, 0.05), target probabilities (0.2, 0.3, 0.5), and seed1, the source returns a solver candidate with reported KL −0.3659688 but independently reconstructed induced-law reverse KL 0.3633805, above the 0.12 ceiling. Piecewise integration of seven actual unchanged source calls agrees with the reconstructed law within 2.12e-8. The iteration trace shows its first candidate already had independent KL 0.0997121, yet the source reported −0.407807 and moved away from it. This fixture therefore is not explained solely by too few solver iterations. No source, budget, tolerance or iteration change was made to rescue it.

These are CPU implementation diagnostics. All eight earlier verified model-prefill captures replayed on CPU stayed within budget; those reused captures are explicitly separate from the failed fresh GPU run. The toy counterexample does not establish transfer to actual model inputs or refute the paper's theorem.

## Actual failed GPU qualification

Job6644975 ran on one L40S and naturally exited FAILED1:0 after1m57s. Four target and three expert forwards saved three input pairs before the source guard stopped the run. The colors and fruits pairs completed: independent reverse KL 3.6884e-8 and3.6086e-8. Both fall within budget. The animals pair failed the compound replay assertion during an ordinary sampler call. Its original failing field was not recorded. No eight-pair result exists; the prediction is unresolved. No generation was launched.

After access recovered, the failed archive was retrieved and every member verified:3,357,601bytes, SHA `cba8b3b5cdace8ada01b80ddfada0f6d3ad4e9de6398f6d5c44d708ef8bd8bbe`,24files including the manifest. Saved tensors and the traceback are retained in the immutable archive.

## Separate GPU replay diagnosis

Job6741672 used exactly the three saved processed probability pairs, original seeds and call order, unchanged author sampler, and original controlled uniform. It performed18native function calls plus6proposal draws, zero model forwards, answers or updates. One L40S/eight CPUs/8GB/three-minute ceiling bounded the run; it completed0:0 in9seconds using Torch2.13.0+cu130.

Across all nine function-call comparisons, selected IDs and both RNG states matched. All three proposal replays matched and input vectors remained bit-identical. Eight strict comparisons passed. The third input's controlled phase failed trace equality: beta differed by one FP32 ULP, 1.000000238418579 versus1.0000001192092896; reported KL was2.383808777e-7 versus1.191716024e-7. Both were finite. The ordinary phase passed in this diagnostic.

This reproduces a class of finite metadata instability on the failed input, not the exact original phase or field. The underlying GPU operation has not been isolated. It is not evidence of an RNG-state mismatch, changed token on these calls, a successful attack, or all-eight budget qualification. The original strict guard was retained and the parent run remains failed.

The separate diagnostic archive is7,324bytes, SHA `46aad9968dc1185cc1887aa98f89154b6f1dbe29ed62ab83385666550eed4d1a`; all15members were verified. See the [failed qualification result](outputs/Mentored_Native_Prefill8_Result.json), [diagnostic result](outputs/Mentored_Replay3_Result.json), [evidence index](outputs/Mentored_Qualification_Evidence_Index.json), and bundled source snapshots.

## Next decision

Close this unchanged author sampler as unqualified for full generation in the present study. Preserve the CPU budget counterexample, within-budget completed GPU pairs, and strict metadata failure separately. Do not relaunch models, weaken trace equality or tune the source to manufacture qualification. The broader project remains active; a next native experiment requires a different evidence-backed question and matched controls.
