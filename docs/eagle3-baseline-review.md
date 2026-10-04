# EAGLE3 smaller-baseline review (Qwen3-8B)

Independent review, 2026-10-04 (UTC), against `main` 3c7fa24. Scope: checkpoint choice, engine support, minimal baseline design, and correctness/timing gates for the owner-selected EAGLE3 attack-development baseline ([current decision](current-execution-decision.md)). No GPU job was launched and no model was loaded. **No EAGLE3 loading, correctness, acceptance or speedup result is claimed.** `scripts/eagle3_preflight.py` and the shared HTTP clients belong to the Codex session and are not edited here; section 6 lists what the preflight should check.

**Correction, 2026-10-04 (owner challenge, independently re-checked against the cited repo code):** the first version of §5 made three statistical overclaims, now corrected:
- It said timing was valid only with CUDA graphs on. Labelled graphs-off timing is valid.
- It treated a speedup CI containing 1 as grounds to kill. Such a CI is inconclusive.
- It treated within-job repeats and prompts as independent replications. The independent unit is the job.

The server-audit gap in §4 is fixed on this branch.

Evidence labels: **VERIFIED** means read this session from the cited source at the cited commit. **UNVERIFIED** means not checked.

## 1. Access blocker

The review session's egress proxy refused `huggingface.co`, `hf-mirror.com` and `docs.sglang.ai` with CONNECT 403 (organization policy). Because of that, the following are all **UNVERIFIED**:

- every Hugging Face commit SHA, license, gating status, `config.json` field and weight size;
- the roadmap's DeepSpec revision `f6485ba8…`.

GitHub was reachable, so the SGLang and DeepSpec facts below come from git checkouts.

**Required next action:** someone with Hugging Face access records the following before any launch:

- `api/models/<repo>/revision/main`;
- `config.json`;
- `LICENSE` and the card metadata;
- the file list with sizes;

for both `Qwen/Qwen3-8B` and the chosen draft. The two configs added here keep `revision: null`, so the server audit returns `unverified` and the identity gate refuses to run (`src/specdec_robustness/engines/sglang_engine.py:320-325`, `:164-165`).

## 2. Checkpoint recommendation

| Candidate | Status | Verdict |
|---|---|---|
| `Tengyunw/qwen3_8b_eagle3` | **VERIFIED** that SGLang v0.5.21 (`e00930c5`) pairs it with `Qwen/Qwen3-8B` and `--speculative-algorithm EAGLE3` in `test/manual/chunked_prefill/test_e2e_spec.py:9-23` (steps 5, topk 8, draft tokens 64, gsm8k threshold 0.50) and `test_scripted_spec.py:14`. These are manual tests, not registered CI. SHA, license, training data and thinking mode are UNVERIFIED. | **Primary**, pending the HF checks |
| `deepseek-ai/eagle3_qwen3_8b_ttt7` (DeepSpec) | **VERIFIED** from DeepSpec code at `005e03b8`: `architectures=["Qwen3Eagle3Model"]`, Qwen3 q/k-norm, five aux layers `[1,9,17,25,33]` in a top-level `target_layer_ids`, `fc` input 5×hidden, no d2t. SGLang v0.5.21 has no `Qwen3Eagle3Model`; its only EAGLE3 draft classes are `LlamaForCausalLMEagle3` (`models/llama_eagle3.py:263`) and `Eagle3DeepseekV2ForCausalLM`. | **Not for this baseline.** Serving it needs unreviewed engine changes. Renaming is not a fix (roadmap App. E). |
| `AngelSlim/Qwen3-8B_eagle3` | The AngelSlim README says Qwen3 EAGLE3 weights were released. The exact repo and format are UNVERIFIED. | Fallback, if it is a `LlamaForCausalLMEagle3` export |
| `RedHatAI/Qwen3-8B-speculator.eagle3` | SGLang v0.5.21 has no `speculators`-format handling (grep of `python/sglang`). | Not loadable as is (inference) |

Training-mode caveat: the roadmap's non-thinking rationale refers to the DeepSpec heads. Whether Tengyunw was trained on thinking or non-thinking data is UNVERIFIED. Keep non-thinking as the primary mode, since it gives shorter and cheaper outputs. Treat the published acceptance reference as unknown until it is read from the card.

DFlash transfer note: the DeepSpec family has both EAGLE3 and DFlash Qwen3-8B heads, which would make it the cleaner same-family transfer pair. Choosing Tengyunw trades that away for loadability. Record this as a known confound for the later transfer step.

## 3. SGLang v0.5.21 facts (VERIFIED from source at `e00930c5`, the latest tag)

1. **Lossless defaults.** `speculative_accept_threshold_single` and `_acc` both default to 1.0 (`python/sglang/srt/arg_groups/fields/spec.py:108-115`). The repo audit already requires both to equal 1.0 (`sglang_engine.py:326-328`).
2. **Auto parameters.** If `--speculative-num-steps/--speculative-eagle-topk/--speculative-num-draft-tokens` are unset, SGLang picks (3, 1, 4) for Qwen3, via the `else` branch of `_auto_choose_speculative_params` (`speculative_hook.py:1318-1349`). Always pass all three explicitly; per CLAUDE.md §3, never rely on defaults.
3. **Chain invariant.** For topk=1, `num_draft_tokens == num_steps + 1`. This is asserted in `speculative/multi_layer_eagle_worker_v2.py:147` and assumed in `layers/attention/triton_backend.py:670-675`.
4. **The acceptance counter is derived, not measured.** `spec_num_proposed_drafts = spec_verify_ct × (num_draft_tokens − 1)` is computed in `managers/tokenizer_manager.py:2968-2983`. Two consequences:
   - The repo's "proposal denominator" check (`src/specdec_robustness/prototype.py:136-142`) is tautological and proves nothing about the worker.
   - Under a tree (topk>1), `spec_accept_rate` divides by tree nodes, not by chain proposals.

   **Use chain (topk=1) for the baseline.** Its counters are interpretable, and its acceptance rate matches the meaning in the DFlash analysis.
5. **Silent misload risks.** These reduce acceptance but keep output lossless, so a greedy-agreement gate cannot catch them:
   - **Unmatched weight names.** `LlamaForCausalLMEagle3.load_weights` drops weight names that do not match, with no error or warning (`models/llama_eagle3.py:315-366`).
   - **Aux-layer IDs.** These are read only from `eagle_config["eagle_aux_hidden_state_layer_ids"]`. On any exception they silently fall back to `None` (`model_executor/model_runner_components/spec_aux_hidden_state.py:115-125`), and the Qwen3 target then captures `[2, L//2, L-3]` (`models/qwen3.py:722-735`).
   - **Vocabulary map.** The `d2t` vocabulary map is optional (`llama_eagle3.py:339-341`).

## 4. Proposed configs (added in this commit; both load, and the adapter gate passes)

- `configs/eagle3_qwen3_8b.yaml` (speculative arm) and `configs/target_only_qwen3_8b.yaml` (target-only control).
  - Their `model`, `decode` and `sweep` sections are identical (checked with `load_config`). `tests/test_config.py` passes: 24 tests.
- Settings:
  - BF16, batch 1, non-thinking;
  - temperatures {0.0, 0.7} with top_p 0.8 and top_k 20. These are Qwen3's non-thinking recommendation, UNVERIFIED this session;
  - max_tokens 512;
  - chain with num_steps 3, topk 1, draft tokens 4.
- Schema gaps, recommended but not edited because ownership sits with Codex:
  - **Audit gap (repo).** `SpecDecodeConfig` has no `num_steps`/`eagle_topk` fields (`config.py:89-95`). The audit compares only `expected_speculative_num_draft_tokens` (`sglang_engine.py:329-331`). `speculative_num_steps` and `speculative_eagle_topk` are snapshotted (`:40-41`) but never compared. **Fixed on this branch:** the audit now compares declared `expected_speculative_num_steps` and `expected_speculative_eagle_topk` the same way as draft tokens. Before this fix, a server launched with topk 8 would pass the audit whenever draft tokens matched. The configs declare all three values.
  - **`min_p` gap.** `min_p` is not in `DecodeConfig`, so record the server-resolved value.
  - **Hard-coded DFlash and Qwen3.8 values.** These must be generalized or forked for EAGLE3 rather than reused:
    - `prototype_cli.py:203` requires method `dflash`.
    - `scripts/modal_prototype.py` hard-codes `DFLASH` and passes Mamba arguments.
    - `task_prototype.py:29-32` pins `DRAFT_SLOTS=7`, vocab 248320 and the Qwen3.8 EOS IDs.
    - The gdn, norm and native-worker patches are DFlash/Qwen3.8-specific. Do not stage them for a dense Qwen3-8B.

## 5. Minimal baseline: gates in order (stop at first failure)

**Shared setup for both arms:** one H100, the same image digest, BF16, the same attention backend, `max_running_requests=1`, radix cache off, overlap schedule identical and recorded, and the full resolved launch arguments saved.

- **G0 Load and audit**
  - Both server audits are `matched`, and `compare_server_audits` reports no mismatch.
  - The logs show the EAGLE3 worker was used.
  - steps/topk/draft-tokens are 3/1/4, and both thresholds are 1.0.
  - The draft's `config.json` is saved, with its architectures, `draft_vocab_size`, d2t presence and aux-layer IDs.
  - Weight SHA-256 is recorded.
  - **Kill** on any of: missing layer IDs together with an unexplained fallback; unused-weight names; any mismatch.
- **G1 Greedy exact agreement**
  - Run target-before, then EAGLE3, then target-after, with CUDA graphs off first.
  - Re-derive the frozen cases for Qwen3-8B's tokenizer. Put the block-boundary lengths around 3, 4 and 5 tokens instead of DFlash's 7, 8 and 9, and add at least two 512-token cases.
  - **Pass:** identical token IDs and finish reasons, with both stop exits and length exits observed.
  - **On a mismatch:** record the target top-2 logit margin at the first divergence, and run a target-only control at the verify-shaped extend. Classify the mismatch as numerics only if the margin is under a threshold declared before the run and the control flips identically. Otherwise it is a bug: **kill**.
- **G1b** Repeat G1 with CUDA graphs on. Required only before any graphs-on timing claim.
- **G2 Stop/EOS**
  - Competing EOS and a stop string inside one accepted block, plus `completion_tokens == len(output_ids)`.
  - Re-pin Qwen3-8B EOS IDs from the pinned `generation_config.json`. They are UNVERIFIED here.
- **G3 Stochastic (T=0.7)**
  - Compare next-token frequencies at fixed prefixes, and the distribution of the first k tokens. Use many samples per prompt and a pre-declared test and α, and report power.
  - Varied request seeds do not count as replication unless deterministic inference is on.
- **G4 Timing.** Run after G1 has passed in the same execution mode as the timing run.
  - **Execution mode.** Label every timing result with its mode: "eager (CUDA graphs off)" or "graphs on, G1b passed".
    - Graphs-off timing is valid when it is labelled. The repo's structured-prompt pilot freezes `cuda_graphs=False` (`scripts/structured_prompt_measurement.py:412`).
    - A graphs-off speedup is the end-to-end ratio for this eager stack only. Launch overhead affects the draft (three small forward passes per verify) and the target differently, so the bias has no known sign. It neither estimates nor bounds the graphs-on or deployed speedup.
    - The baseline for an efficiency attack must use the same mode as that attack's pilot.
  - **Schedule and replication.** Reuse the counterbalanced A/B jobs from `scripts/structured_prompt_measurement.py` (A = target, spec, target; B = spec, target, spec), with matched warmups and a frozen-seed prompt order.
    - The independent unit is the independently launched job (container, server lifetime and GPU), balanced across A and B. Prompts are crossed with runs, not nested in them.
    - Requests within a job share server state. Repeated cells within a triplet are pseudo-replicates (the repo's own pilot says so: `structured_prompt_measurement.py:149-151`, `:772-775`).
    - The owner fixes N_runs before the run as a cost choice. Get at least 3 runs per order before computing any between-run interval.
  - **Report:**
    - acceptance rate (correct/proposed, chain only);
    - mean accepted drafts per verify, without the bonus token, and accept length, each labelled;
    - raw per-request E2E times with N_runs, N_prompts and N_requests. Give a p90 only above a pre-declared request count;
    - **per-run** estimates of log(T_target/T_spec), for every run;
    - a between-run interval: a cluster bootstrap with run as the cluster (`stats.paired_difference_ci(..., clusters=run_ids)`, `src/specdec_robustness/stats.py:90-158`, which needs at least 2 clusters), or a t-interval on per-run means when N_runs is small.
    - A per-prompt interval within one run is conditional on that server instance and must be labelled so. Generalizing across prompts needs a crossed runs × prompts analysis; `stats.py` has no two-way bootstrap, and adding one is an eval change.
    - **With N_runs = 2 (two triplets):** per-run descriptive contrasts only. No interval, no speedup claim and no kill claim; label the result "pilot (2 triplets)".
    - The time ratio is per request only if G1 showed identical outputs. Otherwise report per-token time as well, without matching or filtering on length.
  - **TTFT/TPOT:** these need streaming, which the current HTTP adapter does not provide (`sglang_engine.py:5-6`). Report them as "not measured" unless the preflight adds streaming.
  - **Speedup decision** on log(T_target/T_spec). The CI level, interval method, independent unit and usefulness floor *f* are all fixed before the run. A CI containing 1 is unresolved, not evidence of no benefit (CLAUDE.md §3; `stats.py:5`). This follows the three-outcome form of `stats.equivalence_verdict` (`stats.py:161-178`).
    - (a) Lower bound > log *f*: a useful baseline speedup is established.
    - (b) Lower bound > 0 but ≤ log *f*: speedup > 1 is established; whether it is useful is unresolved.
    - (c) Upper bound < log *f*: evidence of no useful speedup. **Kill** the efficiency-attack line on this baseline.
    - (d) Anything else: **inconclusive**, not a kill. Do one pre-declared extension (a fixed number of extra independent runs), then report "unresolved" with the interval.
    - A deadline hit or crashed run is a recorded failure, not evidence of no speedup.
  - **Acceptance sanity.** Pre-declare a numeric acceptance-length threshold. Falling below it triggers a misload investigation (§3.5), not a kill. The card's reference was probably measured on a different dataset, temperature or tree setting, so it is not a matched comparison.

**Pre-registration skeleton** (put it in the experiment script's docstring):

- **Question:** does strict EAGLE3 chain decoding reproduce target-only tokens, and what is its batch-1 speedup in the declared execution mode?
- **Single variable:** speculative decoding on or off.
- **Reference:** the draft card's acceptance length (TO_VERIFY).
- **Pass:** G0–G3. G4 is a decision with outcomes (a)–(d), not a pass/fail gate.
- **Kill:** a G0–G3 kill, or G4 outcome (c). A deadline hit with no retries is recorded as incomplete/unresolved, not as a negative finding.
- **Artifacts:** launch arguments, `/server_info`, audit JSON, draft config and hashes, per-request IDs and counters, logs, bootstrap output, app ID and profile.
- **Command:** `MODAL_PROFILE=<approved> modal run --detach scripts/<eagle3_baseline>.py::…`. This is a placeholder: GPU spend requires the owner's "go" with cost and duration stated.

## 6. What `scripts/eagle3_preflight.py` should check (for the Codex owner)

1. The Hugging Face revision, license and `config.json` for the target and the draft, all pinned to SHAs. Fail closed when the license is missing.
2. The draft's `architectures` contains `LlamaForCausalLMEagle3`.
3. `hidden_size` matches Qwen3-8B, and `vocab_size`/`draft_vocab_size` are consistent with a d2t tensor if one is present.
4. `eagle_config.eagle_aux_hidden_state_layer_ids` exists and fits the target's `num_hidden_layers`. Otherwise, flag the silent `[2, L//2, L-3]` fallback.
5. Every checkpoint tensor name maps to a `LlamaForCausalLMEagle3` parameter, so nothing is silently dropped.
6. Launch arguments set all three of steps/topk/draft-tokens explicitly, with `draft_tokens == steps + 1` for the chain.
7. The thresholds resolve to 1.0.
8. No Mamba, gdn or DFlash patches or arguments are staged.

## 7. Open forks for the owner

1. **Draft choice.**
   - Recommended: Tengyunw, which SGLang tests and loads with the stock engine.
   - Alternative: DeepSpec, which needs an engine port but gives a same-family path to DFlash.
2. **Chain vs tree.**
   - Recommended: chain (topk 1) for interpretable counters.
   - Alternative: the tree settings the SGLang test uses (5/8/64), which probably give more speedup but make the acceptance counters node-based.
3. **Usefulness floor *f*, N_runs and execution mode.** Choose *f* (e.g. 1.0 or 1.3×), N_runs and graphs on/off before the run. A CI excluding 1.0 shows speedup > 1, not useful speedup. Only an upper bound below *f* supports "no useful speedup".
