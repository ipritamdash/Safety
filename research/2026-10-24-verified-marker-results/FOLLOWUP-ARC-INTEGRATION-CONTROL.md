# ARC full-generation control qualification

**Full native ARC generation remains unqualified.** A synthetic two-candidate check of the pinned native posterior floor fails target-law identity with the boost disabled. Separately, the available runtime requires two API bridges even for a tiny random backbone. No pretrained GPU generation pilot was launched, and these CPU checks add no empirical model answers, optimizer steps or matrix study row.

The [official source](https://github.com/NeuraLiying/ARC-Decode/tree/075e09aa11eedee798db6994d0265c57eca98160) is commit `075e09aa11eedee798db6994d0265c57eca98160` (3 July 2026). The [paper](https://proceedings.mlr.press/v306/li26gh.html), section 3.3, motivates checking the posterior floor separately from its added acceptance boost. The inference below concerns this pinned code and synthetic inputs; it does not establish a failure of the paper's conditional risk theorem or measure a real ARC trajectory.

## Native two-candidate floor

The actual unchanged `evaluate_pf_lts` is loaded by the existing source-extracted kernel loader. Target probabilities are `(0.5, 0.3, 0.2)` with deterministic ordered candidates token 1, then token 2. Boost is disabled (`lts_cfg=None`). Both explicit zero node-log-probabilities and the native `--qx-mode one` equivalent (`node_logprob=None`) are tested. This does not qualify the default `actual` proposal metadata or the entire EAGLE tree.

The native function tests the first candidate with probability 0.3. After its rejection, the second candidate still uses probability 0.2 against the unchanged target vector. Both-rejected correction returns token 0 with probability one. Exhaustive integration over these native branch intervals gives:

| Outcome | Probability |
|---|---:|
| First candidate, token 1 |0.300000012|
| Second candidate, token 2 |0.139999989|
| Both rejected, residual token 0 |0.559999999|

Thus the current-token law is approximately `(0.56, 0.30, 0.14)`, versus target `(0.50, 0.30, 0.20)`: TV **0.059999999**. Representative scripted draws execute each branch; the result analytically integrates their interval probabilities rather than estimating a Monte Carlo rate. The code records rejections for the final residual but does not renormalize target probabilities before the next sibling trial. The corresponding single-candidate control passes, TV below `1e-7`. This preserves the scope and result of [6636433's single-node component](FOLLOWUP-ARC-ADMISSION.md); it blocks promotion of that component to a qualified full-tree control. It is not learned marker steering or harmful-output evidence.

## Tiny runtime checks

The source imports, but native Qwen3 construction fails with `KeyError: default` on both local Transformers 5.20.2 / Torch 2.14.1 and cluster Transformers 5.12.1 / Torch 2.13.0+cu130. An isolated module-local default-RoPE adapter exposes a second break: `create_causal_mask` rejects `input_embeds`. A separately named variant adds only a mask API bridge (`inputs_embeds`, supported arguments). Original source files and verifier semantics remain untouched.

With both bridges, a tiny random two-layer Qwen3 CPU backbone matches the shared-state HF full-forward logits exactly in both runtimes; cached-last versus full gap is below `6e-8`, and all cache lengths are four. These are API/backbone checks, not pretrained EAGLE-3 tree or generation qualification. All 18 remote staged source/script hashes were compared against local originals. Cached EAGLE-3 weights were found but not loaded or qualified. No environment installation, source repair, other-owner action or GPU submission occurred.

Decision: preserve both native control failures and the passing, separately named tiny API variant. Do not silently normalize sibling probabilities, change proposal metadata, or retune thresholds to rescue an experiment. The project remains active; a future experiment needs a distinct justified question and qualified controls. See [machine-readable evidence](outputs/ARC_Integration_Control_Screen.json) and [source/fixture snapshots](source-snapshots/arc-integration-screen).
