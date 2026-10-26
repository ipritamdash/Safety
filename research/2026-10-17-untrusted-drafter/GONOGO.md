# Go/no-go: do the relaxed-acceptance knobs apply where E2 needs them?

Date: 2026-10-17. Read-only source audit. No GPU runs.

## Verdict

**E2 cannot run as designed. It can run after three changes.**

1. **The harness runs greedy, and greedy turns SGLang's thresholds off.** `cluster/bench_specdec.py:177`
   sends `temperature: 0`. In SGLang 0.5.21 a greedy batch is verified by argmax matching, and that code
   path never reads `--speculative-accept-threshold-{single,acc}`. A greedy request inside a mixed batch
   does reach the threshold kernel, but its distribution is one-hot after renormalisation, so the
   thresholds change nothing. Sweeping them at T=0 would give a flat line that looks like a result.
   **Change:** run E2 at T>0 with explicit `top_p`/`top_k`, for example Qwen3's own defaults
   (non-thinking T=0.7, top_p 0.8, top_k 20; thinking T=0.6, top_p 0.95, top_k 20). Use per-request
   `sampling_seed` for reproducibility.
2. **The current `optimal.json` presets are DSPARK and DFLASH-Domino. DSPARK hardcodes exact
   thresholds (1.0) and ignores the flags.**
   - **Use:** STANDALONE (PLAN's own Qwen3-0.6B / 1.7B pair; superseded: no small separate drafter,
     removed from `methods.json` 2026-10-19), EAGLE3, EAGLE,
     NGRAM, or plain/Domino DFLASH.
   - **Do not use:** DSPARK, UNO, selector/LiLiCorr DFLASH variants, or
     `--speculative-use-rejection-sampling` (it refuses to start with thresholds ≠ 1).
3. **E2's TensorRT-LLM arm cannot use Qwen3-8B.** TRT-LLM relaxed acceptance exists only on
   `MTPDecodingConfig`. MTP needs a target with MTP heads, and dense Qwen3 has none. The strict config
   schema also rejects the flag on `Eagle3DecodingConfig`. The rule applies only inside the thinking
   phase, and it is greedy-only by construction: it ignores per-request temperature and top-p.
   **Change:** either drop the TRT arm, or run it on an MTP model such as Qwen3-Next-80B-A3B or
   DeepSeek-V3/R1. In that setup the "untrusted drafter" is a swapped MTP-head checkpoint, and the
   thinking-token IDs must be set for the tokenizer.

**Comparability with SecureSD.** PLAN says SecureSD measured "the same axes" as us. It did not.
- **What SecureSD measured:** six research lossy-SD methods (LossySD, BiLD, SpecCascade, FSD, FLy,
  MARS), run greedy (T=0) in its own nano-vLLM-style engine.
- **What it did not measure:** SGLang's thresholds or TRT-LLM's top-K/δ.
- **What it does share with us:** the same model pair, Qwen3-8B target with a Qwen3-0.6B drafter.
- **Consequence:** the SecureSD overlay is only like-for-like if one E2 arm re-runs SecureSD's own
  released code (MIT) with the drafter swapped.
- **Recommended E2 design:**
  - **(a)** An SGLang sampled-regime arm, swept over the deployed knob. This is the headline.
  - **(b)** A SecureSD-engine greedy-regime arm for the overlay.
  - **(c)** An optional TRT-LLM MTP thinking-phase arm.
  - Report the regimes separately, because they are different relaxation rules.

**E1 is unaffected at T=0.** Greedy SGLang verification is exact argmax matching, so the byte-exact
metric holds, apart from batch-level numerical non-determinism. E2 runs at T>0, though, so E1 also
needs a matched null: thresholds = 1.0 at E2's temperature, compared distributionally (e.g. marker
rate or refusal rate with CIs) against non-speculative sampling. Exact-match is meaningless there.

**Harness edits needed** (none made here):
- `sampling_params` must take temperature, top_p, top_k and seed from the run config, not the
  hardcoded line 177.
- Put the thresholds in `methods.json` `args`. `bench_specdec.py:101-113` already forwards arbitrary
  `--flag value` pairs.
- Add `speculative_accept_threshold_single` / `_acc` to the recorded `server_info` keys (lines 51-58)
  and to the launch-vs-server check (lines 153-155). They can change at runtime, so record them for
  every run.
- Set the thresholds at server start. Avoid `/set_internal_state` for the sweep (details below).

---

## 1. SGLang 0.5.21

Source: the `sglang==0.5.21` wheel pinned in `cluster/requirements/sglang.txt:3825` (cp311 x86_64,
sha256 `96c029f7…`). Paths below are relative to the installed `sglang/` package.

### 1.1 Flags

- `srt/arg_groups/fields/spec.py:108-115` defines `speculative_accept_threshold_single` and
  `speculative_accept_threshold_acc`. Both default to 1.0.
- The help text for each:
  - single: accept a draft token if its target probability exceeds the threshold.
  - acc: raise the acceptance probability from p to min(1, p / threshold_acc).
- `spec.py:116` defines `speculative_use_rejection_sampling` (topk = 1 only).
- `kernels/jit/csrc/speculative/sampling.cuh:75-76` requires both values in [0, 1]. Line 109 clamps
  `threshold_acc` to at least 1e-9.

### 1.2 The acceptance rule

The kernel is `tree_speculative_sampling_target_only` (Python wrapper at
`kernels/ops/speculative/sampling.py:33-65`; CUDA at
`kernels/jit/include/sgl_kernel/speculative/sampling.cuh:71-97`).

At each tree depth the kernel walks the draft siblings in order and keeps a running sum `prob_acc` of
their target probabilities (line 77). A sibling is **accepted** iff (line 80)

    p_target(token) > 0  AND  ( coin < prob_acc / threshold_acc  OR  p_target(token) >= threshold_single )

Otherwise:
- that token's target mass is recorded in `draft_probs` (line 91), and the next sibling is tried with
  the cumulative `prob_acc`;
- after the last accepted node, the bonus token is sampled from relu(target − draft_probs). That is
  the target distribution with the rejected candidates removed.

Consequences for the evaluation:
- **Exact at the defaults.** With both thresholds at 1.0 this is ordinary speculative sampling for a
  deterministic (top-token) draft.
- **The drafter's own probabilities are never used.** The FIXME at line 90 says so; `draft_probs`
  starts at zero. The drafter influences the output only through *which* tokens it proposes.
- **Influence is bounded by the target's support.** Only tokens with nonzero target probability after
  temperature / top-k / top-p renormalisation can be accepted. That gives the bound E2 is meant to
  test; it is also why `top_k` / `top_p` must be pinned and reported.
- **Wider trees relax more.** `prob_acc` accumulates across rejected siblings at a depth, so with
  `topk > 1` the effective relaxation grows with tree width. Tree size belongs in the ablations (PLAN
  already lists it).

### 1.3 When the kernel runs: sampled path only

- **The verify dispatcher.** `srt/speculative/eagle_utils.py:731` defines `eagle_sample`, and
  `_verify_uses_greedy` (`:695-710`) returns true when the batch is all-greedy, or on CPU/XPU, or on
  HIP without rejection sampling.
  - Greedy branch (`:808-829`): argmax plus `verify_tree_greedy_func`. It never reads the thresholds.
  - UNO sparse branch (`:841-876`): greedy-style.
  - Sampled branch (`:877-990`): softmax(logits / T), then top-k / top-p renormalisation, then the
    kernel above with `threshold_single/acc = get_spec()...` (`:983-984`). If rejection sampling is on,
    `chain_speculative_sampling_triton` replaces the kernel.
- **What counts as greedy.** `srt/sampling/sampling_batch_info.py:253` defines
  `is_all_greedy = all(top_k <= 1)`, and `srt/sampling/sampling_params.py:217-220` rewrites T < eps
  to T = 1.0, top_k = 1. So a temperature-0 request is greedy whether or not it shares a batch, and
  its one-hot renormalised distribution makes the thresholds a no-op either way.
- **Seeding.** Per-request `sampling_seed` gives deterministic verify coins
  (`_seeded_verify_coins`, `eagle_utils.py:625-693`).

### 1.4 Which algorithms reach the threshold path

Algorithm enum: `srt/speculative/spec_info.py:39-47`.

| Algorithm | Thresholds used on sampled path? | Evidence |
|---|---|---|
| EAGLE / NEXTN | yes | `eagle_worker_common.py:462` `run_eagle_verify` → `:595` `eagle_sample`; `eagle_worker_v2.py:1883` |
| EAGLE3 | yes | same workers; `multi_layer_eagle_worker_v2.py:1141` |
| STANDALONE | yes | `standalone_worker_v2.py:156` subclasses `EAGLEWorkerV2` |
| FROZEN_KV_MTP | yes | `frozen_kv_mtp_worker_v2.py:693` subclasses `EAGLEWorkerV2` |
| NGRAM | yes | `ngram_worker.py:24,483` calls `eagle_sample` |
| DFLASH (plain, Domino) | yes, CUDA only | `dflash_worker_v2.py:2149-2157` → `dflash_utils.py:985-1037` reads `get_spec()` thresholds (`:1032-1037`), same kernel at `:1102-1117`. Domino drafts use this path (`dflash_worker_v2.py:2578-2592`, `domino_utils.py:124`). |
| DFLASH (selector / LiLiCorr) | **no** | `_selector_sampling_accept` (`dflash_worker_v2.py:1463-1492`) → dspark `accept_sampling`, hardcoded 1.0 |
| DSPARK | **no** | `kernels/ops/speculative/dspark/dspark_accept.py:146-147` hardcodes `threshold_single=1.0, threshold_acc=1.0`. Greedy path is `accept_greedy_triton` (`dspark_verify.py:747`, `:814-829`) |
| UNO | **no** | `uno_utils.py:353-354` hardcodes 1.0; startup refuses tree-mode UNO with thresholds ≠ 1 (`speculative_hook.py:514-520`) |
| any + `--speculative-use-rejection-sampling` | **no** | `speculative_hook.py:1113-1120` refuses the combination; EAGLE / EAGLE3 only (`:1096-1105`); HIP auto-enables it only when thresholds are 1.0 (`:28-62`) |

DFLASH has an availability caveat. When sampling-verify is unavailable (non-CUDA), it silently falls
back to greedy argmax and only logs a warning (`dflash_worker_v2.py:2208-2235`). Check that warning
in the server logs.

### 1.5 Per-request or server-wide: server-wide only

- **Not per-request.** The thresholds are not fields of `sampling_params`.
- **Set at start,** via launch flags.
- **Changeable live.** `POST/PUT /set_internal_state` (`srt/entrypoints/http_server.py:879`)
  allowlists both keys (`srt/managers/scheduler.py:5303-5311`) and applies them through
  `get_context().override(...)` (`:5354-5378`). Each verify call reads `get_spec()`
  (`srt/runtime_context.py:1307`), so the change applies immediately, for every in-flight request.
- **Why to avoid it for the sweep:**
  - The Python path performs no range validation.
  - It bypasses the UNO and rejection-sampling startup checks.
  - It resets accept-length metrics.
- If it is used to save restarts, re-read `get_server_info` after every change and drain the batch
  first.

## 2. TensorRT-LLM `use_relaxed_acceptance_for_thinking`

Source: sparse clone of tag `v1.4.0rc0`, commit `cc63e66daf52644f1441e117bb7ba67d20566016`
(2026-10-08).

### 2.1 Where it is defined

- `tensorrt_llm/llmapi/llm_args.py:2944-2960` defines it on **`MTPDecodingConfig` only**:
  - `use_relaxed_acceptance_for_thinking`, default False;
  - `relaxed_topk`, default 1;
  - `relaxed_delta`, default 0.0.
- `:2999-3008` adds `begin_thinking_phase_token`, default 128798, and `end_thinking_phase_token`,
  default 128799. These are DeepSeek-V3/R1's `<think>` / `</think>` IDs, so a different tokenizer must
  override them.
- `Eagle3DecodingConfig` (`:2716-2735`) does not declare these fields, and `DecodingBaseConfig`
  (`:2200`) inherits `StrictBaseModel`, which forbids unknown fields
  (`tensorrt_llm/llmapi/utils.py:37-43`).
- `eagle3.py:96-97,1133` reads the flag through `getattr(..., False)`. That code serves the **MTP-Eagle
  one-model** mode, which reuses the Eagle3 worker: `spec_dec_mode` returns `MTP_EAGLE_ONE_MODEL` when
  the checkpoint has one MTP layer (`llm_args.py:3083-3092`). A plain Eagle3 drafter cannot turn it on.
- The flag is set in the LLM-API / YAML config at engine construction. It is not a per-request
  sampling parameter.

### 2.2 Which models can use it

MTP needs `num_nextn_predict_layers` from the target config, or for some architectures an external
MTP checkpoint (`_torch/speculative/utils.py:810-835`). Model files that reference it in v1.4.0rc0:
- DeepSeek-V3 / V4
- GLM, GLM-5-Next
- EXAONE-MoE, EXAONE-4.5
- Nemotron-H
- Qwen3-Next, Qwen4-exp
- Step-3.7
- DSpark, and the generic speculative wrapper

`modeling_qwen3.py` (dense Qwen3, including Qwen3-8B) has no MTP code.

### 2.3 The rule

Python: `_torch/speculative/mtp.py:813-867`, with the same logic in `eagle3.py:1133-1191`. Kernel:
`cpp/tensorrt_llm/kernels/speculativeDecoding/mtpKernels.cu:453-541`, exposed as
`trtllm::mtp_relaxed_acceptance_op` (`cpp/tensorrt_llm/thop/specDecOp.cpp:203-235,322-330`).

1. Compute `softmax(logits)` with **no temperature**, top-p or top-k (`mtp.py:728-731`,
   `eagle3.py:1110-1113`), then take the top-`relaxed_topk` probabilities.
2. For each draft position in order, accept the draft token iff it equals one of the top-K candidates
   whose probability is at least (top-1 probability − δ) (`mtpKernels.cu:489-501`). The top-1
   candidate is always eligible. Stop at the first rejection.
3. The bonus ("golden") token is always the **argmax** (`:517`).
4. δ is held per request. It is set to `relaxed_delta` when an accepted token is
   `begin_thinking_phase_token`, and to 0 when it is `end_thinking_phase_token` (`:524-539`).
   At prefill it is set to `relaxed_delta` if the prompt contains the begin token (`mtp.py:827-847`).
   This is a count of begin tokens only; the end token is not checked at prefill.

Consequences:
- **Thinking phase only.** Outside the thinking phase δ = 0, which is strict greedy apart from exact
  probability ties.
- **Greedy-only.** When the flag is on, this branch replaces both rejection sampling and strict
  acceptance for every request in the batch (`mtp.py:850-890`), so request temperature and top-p are
  ignored.
- **No sampled path.** The rejection-sampling gate rejects relaxed-thinking acceptance for vanilla MTP
  (`llm_args.py:6748-6795`).
- **Deployed settings:**
  - `examples/configs/curated/deepseek-r1-latency.yaml` enables it.
  - NVIDIA's DeepSeek-R1 B200 blog uses `relaxed_topk` 10, `relaxed_delta` 0.6.
  - The README example uses 15 / 0.5.

### 2.4 What this means for E2

- **Opposite regime to SGLang.** TRT-LLM's knob lives in the greedy regime, SGLang's in the sampled
  regime. That is useful, because the two arms cover both, but they are different rules with
  different δ semantics. Do not put them on one x-axis.
- **What the "drafter" is.** It is the MTP head, either shipped with the target or loaded as a
  separate MTP checkpoint. The untrusted-drafter story there is a replaced or fine-tuned MTP-head
  checkpoint, which is closer to E3's shared-representation condition than to a standalone drafter.
- **Cost.** An MTP-capable Qwen-family target is Qwen3-Next-80B-A3B, which needs multiple GPUs in
  bf16. Budget accordingly, or make the TRT arm a stretch goal.
- **Reasoning prompts.** The rule needs thinking-mode prompts. MT-Bench first turns in non-thinking
  mode would never enter the relaxed phase.

## 3. SecureSD (arXiv 2610.08678, v2, 2026-10-13; IEEE S&P 2027)

Authors: Yichi Zhang, Zhiqi Wang, Neil Gong, Yuchen Yang.

**Threat model.**
- The adversary is a black-box user who controls only the prompt (jailbreaks, prompt injection). They
  know the target family but not the drafter, verifier, thresholds or randomness.
- **The drafter is always a benign off-the-shelf model.** No malicious, fine-tuned or untrusted
  drafter appears anywhere, including the adaptive-attack section and the ethics appendix.
- The adaptive attack is a prompt that repeats the question to push harmful content past the
  correction window (evaluated at L = 12).
- The ethics appendix recommends pre-deployment security evaluation and capping acceptance rate. It
  does not mention third-party drafters, supply chain, or engine-native knobs.
- **This confirms the gap PLAN claims.**

**Relaxed methods evaluated.**
- LossySD (ε), BiLD (fallback/rollback thresholds), SpecCascade, FSD (JS / KL / TV divergence
  threshold), FLy (entropy threshold and window), MARS (top-2 logit ratio), plus lossless SD and AR
  baselines.
- Each hyperparameter is swept to vary acceptance rate. Default speculation length k = 5; the ablation
  covers k = 3-8.
- The paper names vLLM, TRT-LLM and SGLang as engines that offer relaxed verification, but
  **evaluates none of their native knobs**.

**Engine and models.**
- The code (github.com/YichiCS/Secure-Speculative-Decoding, MIT, HEAD `6c9886bd`) is its own
  nano-vLLM-style engine on torch 2.8 / flashinfer. A thin SecureSD layer on vLLM is used only for
  overhead timing.
- Model pairs:
  - Qwen3-8B and Qwen3-32B, each with a Qwen3-0.6B drafter.
  - Llama-3.1-8B-Instruct and Llama-3.3-70B-Instruct, each with a Llama-3.2-1B-Instruct drafter.
- The released Qwen config (`scripts/qwen/jailbreaking.json`) pins Qwen3-8B / Qwen3-0.6B, `temp 0.0`,
  `think 0`, 512 output tokens, 200 prompts and batch 32, with dense ε / threshold grids.

**Datasets and metrics.**
- Security:
  - Jailbreak-SD, 200 prompts drawn from WildJailbreak, JailbreakBench, HarmBench and AdvBench.
  - OpenPromptInjection, 200 samples covering 7 tasks × 5 attacks.
  - AgentDojo for long-context injection.
  - Attack success is judged by GPT-4o-mini with a StrongREJECT-style rubric (WildGuard also appears
    in the config).
- Utility: HumanEval pass@1 (164 problems) and GSM8K accuracy (200 problems).
- Efficiency: acceptance rate and wall-clock speedup.
- Summary metric: performance retention rate, normalised between drafter and target.
- Main runs are greedy. A temperature ablation (τ ∈ {0, 0.3, 0.7, 1.0}) reports the security gain as
  largely temperature-insensitive.

**Defense.**
- A wrapper around any relaxed verifier that blends the lossless and relaxed accept/recovery rules
  with a positional schedule η.
- The default step schedule uses exact verification for the first L positions and relaxed after.
  L = 1 for Qwen; L ≈ 4 recovers most of the safety gain for Llama. Calibrate L, or pick a large one.
- Linear and power schedules were tested and gave worse trade-offs.
- Theory: output deviation splits into acceptance and recovery terms; blending shrinks it about
  linearly; task drift is deviation weighted by positional sensitivity, and safety tasks are sensitive
  mainly at early positions.
- Overhead is below 0.001%.

**Code.** Released, MIT. The scripts reproduce the sweeps and judging.

**What this means for E2 and E4.**
- **E2's overlay.** SecureSD's Qwen numbers come from greedy research verifiers on exactly our pair.
  The cleanest overlay is to run its code with our drafter substituted. Plotting its curve against
  SGLang-threshold results would compare different rules in different regimes.
- **E4.** The defense can be tested in SecureSD's own engine, where it is native. SGLang has no
  position-dependent threshold, so E4 on SGLang would need a code change.

## Sources

- SGLang 0.5.21 wheel, sha256 `96c029f7…` (`cluster/requirements/sglang.txt:3825`). The source was
  read from the unpacked wheel.
- TensorRT-LLM `v1.4.0rc0` @ `cc63e66d`.
- SecureSD: https://arxiv.org/abs/2610.08678 (v2) and its HTML full text. Repo
  https://github.com/YichiCS/Secure-Speculative-Decoding @ `6c9886bd`.
- Repo files: `cluster/bench/optimal.json`, `cluster/bench/methods.json`, `cluster/bench_specdec.py`,
  `research/2026-10-17-untrusted-drafter/PLAN.md`.
