# EAGLE3 reliability and deployment: independent review

Date: 2026-10-05. Branch `claude/happy-meitner-a79iu3`, stacked on `main` 3c7fa24. Two independent reviewers ran in parallel. This session then re-checked their key claims against source. The labels below are:

- **Verified:** read this session at the cited line.
- **Reviewer-cited:** taken from a reviewer report and not re-read here.
- **Unverified:** neither.

**Scope limits.**

- **No GPU, no spend, no model.** No GPU job was launched and no money was spent. No model was loaded.
- **Codex's work is not inspectable here.** The EAGLE3 runner, observer and preflight are on no pushed ref: `origin/main`, `admiring-wright-2wo8b1` and `lucid-goodall-n8ym0w` all lack them. The same is true of the failed 12-request run receipt and the Hugging Face pins.
- **Owner-reported facts are recorded as reported, not verified.** They are:
  - the checkpoints and licenses were pinned;
  - CPU provisioning succeeded;
  - the target → EAGLE3 → target run completed all phases;
  - the observer audit failed because it read the draft's `hot_token_id` and shared embedding before SGLang initialized them.
- **Out of scope for this review:** Codex owns the observer and runner repair. This directory and `tests/test_eagle3_independent_review.py` are the only things this review adds.

Pinned engine: SGLang v0.5.21, commit `e00930c5489053f26d86b179cee0d087f846acbb`. Paths are relative to `python/sglang/srt/`. Git blob prefixes were verified this session:

| File | Blob |
|---|---|
| `speculative/eagle_worker_v2.py` | `993b53f6` |
| `speculative/eagle_utils.py` | `91ee6212` |
| `models/llama_eagle3.py` | `9f5ddcee` |
| `models/qwen3.py` | `2939fc60` |
| `managers/schedule_batch.py` | `52c72a0e` |

## 1. Native initialization, and where an observer may read

The worker class is always `EAGLEWorkerV2` for EAGLE/EAGLE3, even with `--disable-overlap-schedule`; the multi-layer variant applies only with `enable_multi_layer_eagle` (`speculative/spec_info.py:338-351`, verified). The sequence inside `Scheduler.init_model_worker` is:

| Step | What becomes valid | Source |
|---|---|---|
| 1. Target `TpModelWorker` constructed | Target weights | `managers/scheduler.py:1090-1166`, reviewer-cited |
| 2. `EAGLEWorkerV2` → `EagleDraftWorker` constructed | Draft weights. **`model.hot_token_id = d2t + arange`** is set on the draft *model* (`models/llama_eagle3.py:339-342`, verified). The *worker* attribute does not exist yet, and the draft embedding is still the checkpoint's own. | reviewer-cited |
| 3. `init_memory_pools` → `draft_worker.alloc_memory_pool` | `init_token_map()` sets worker `hot_token_id = None` for EAGLE3. `init_lm_head()` then shares the target embedding (`set_embed`) and copies the model's `hot_token_id` to the embedding's device. | `scheduler.py:1071`; `eagle_worker_v2.py:240-241, 313-323, 344-358`, verified |
| 4. `init_all_attention_backends` | Target aux-hidden-state capture layers (`set_eagle3_layers_to_capture`) | `models/qwen3.py:722-735`, verified; call site reviewer-cited |
| 5. `init_all_cuda_graphs` | The graph-runner attributes come into existence, as `None` when disabled | `eagle_worker_v2.py:456-462`, reviewer-cited |

The owner-reported root cause matches step 2 versus step 3: a constructor-time read sees no worker `hot_token_id` and an unshared embedding.

**Observation requirements for the Codex observer.** These are requirements only; the observer code is not reviewed here.

- **O1. Snapshot point.** Snapshot at the end of `init_model_worker`, after step 5. Never at a constructor return. Each record carries a phase stamp.
- **O2. Hot-token map.**
  - The worker's `hot_token_id` is a CUDA int64 tensor of length `draft_vocab_size`, with values in `[0, target_vocab)`.
  - Its SHA-256 on CPU equals that of `checkpoint d2t + arange(N)`.
  - If `draft_vocab_size != vocab_size`, a null map is a failure.
- **O3. Embedding sharing.** The draft `embed_tokens.weight` *is* the target's Parameter: identity and `data_ptr` equality.
  - `set_embed` silently skips sharing when `config.target_hidden_size != hidden_size` (`models/llama.py:870-876`, verified). The observer must therefore assert the sharing, not assume it.
- **O4. LM head.**
  - With a reduced draft vocab and `tie_word_embeddings=False`: the draft lm_head is **not** shared; it has shape `(draft_vocab, hidden)` and a distinct `data_ptr`.
  - A draft with `tie_word_embeddings=True` must fail closed, because `set_embed` would turn the head into the full target vocab and contradict d2t (`llama_eagle3.py:291-301`, reviewer-cited).
- **O5. Aux layers.** Assert that the resolved `eagle_aux_hidden_state_layer_ids` is non-null and equals the draft config, and that `layers_to_capture == [i+1 for i in ids]`.
  - The list alone cannot detect the silent fallback: config `[1,17,32]` and the `None` fallback `[2, L//2, L-3]` both give `[2,18,33]` for L=36. L=36 is unverified here.
  - The fallback is triggered by any exception (`model_runner_components/spec_aux_hidden_state.py:115-125`, verified).
- **O6. First draft forward.** Re-check that the map used at the first draft forward (`eagle_worker_v2.py:704-705`) is the snapshotted object.

## 2. Forward/verify lifecycle and counters (reviewer-cited unless marked)

**Prefill.** Target extend captures aux states, then the draft extends.

**Each decode step:**

1. Three eager draft forwards, mapped through `hot_token_id`.
2. Target verify over 4 tokens (`run_eagle_verify`, `eagle_worker_common.py:462-675`).
3. `eagle_sample`, which returns `accept_lens` = correct drafts + 1 bonus token.

**Greedy routing.**

- Temperature < 1e-6 forces `top_k=1`, which sets `is_all_greedy`.
- `_verify_uses_greedy` then selects `verify_tree_greedy` (`eagle_utils.py:695-710, 812-829`).
- The non-greedy path is `tree_speculative_sampling_target_only` (`:881-976`).

**KV.** Rejected slots are not freed per step: v2 over-allocates and releases at request end.

**Counters.**

- `spec_verify_ct` and `spec_num_correct_drafts` are incremented before EOS/stop truncation (`managers/scheduler_components/batch_result_processor.py:755-761`, verified start; increments at `:804-808`, reviewer-cited).
- `spec_num_proposed_drafts = verify_ct × (num_draft_tokens − 1)` is derived, not measured (`managers/tokenizer_manager.py:2968`, verified earlier).

**Falsifiable identity.** For non-overlap, no grammar and chain 3/1/4, let U = 1 + verify_ct + correct. Then:

- 0 ≤ U − completion_tokens ≤ 3;
- correct ≤ 3·verify_ct;
- nonzero slack occurs only on a request whose final block hit a stop or the length cap.

## 3. Graph-off and greedy-route proof

Server flags are not proof. Require:

**At the O1 snapshot.** These attributes must exist and be `None`. A missing attribute is an observer error.

- the target `decode_cuda_graph_runner` and `prefill_cuda_graph_runner`;
- the draft worker `cuda_graph_runner` and `cuda_graph_runner_for_draft_extend`;
- the draft model-runner decode/prefill runners.

**Per verify:**

- `can_run_cuda_graph` is false.
- `_verify_uses_greedy` returns True.
- `verify_tree_greedy` calls = Σ verify_ct.
- `tree_speculative_sampling_target_only` calls = 0.
- Eager `draft_forward` calls = Σ verify_ct.
- `SGLANG_SIMULATE_ACC_LEN ≤ 0`.

**Hooking.** Wrap at the importing module: `eagle_worker_v2` imports `run_eagle_verify` by name.

**Scope.** Graph-off timing is valid when labelled (earlier review §5), but it is not evidence about graphs-on behaviour.

## 4. Output and stopping parity

`Req.update_finish_state` checks things in this order, and never compares positions within the accepted block:

1. vocabulary boundary;
2. **string stop**, where the first stop string in list order wins;
3. token/EOS stop;
4. length.

Sources: `managers/schedule_batch.py:1930-1950` and `:1835-1852`, verified. Upstream deliberately prefers string stops over EOS within one step.

Consequence: a block containing EOS at offset 1 and a stop string completing at offset 3 finishes at 3. Target-only decoding would have stopped at the EOS. This is the generic `Req` code (blob `52c72a0e`). The repo's own CPU diagnostic already found that whole-block processing fails all five competing-stop cases (`docs/readiness.md:101`). **Expect it on EAGLE3 as well.** That runtime reachability on EAGLE3 is unverified.

`stop_patch.py` targets this blob but was validated only on DFlash. Related requirements for the parity runs:

- Penalties are relaxed under speculation (reviewer-cited), so parity runs use no penalties.
- Mid-block `max_new_tokens` demotes to a length finish.

## 5. Deployment gates, baseline through DFlash transfer

Stop at the first failure. **Inconclusive** blocks the next gate unless the gate's rule says otherwise. A run whose observer or audit failed is never evidence.

| Gate | Pass | Receipt | Re-run downstream when |
|---|---|---|---|
| S0 Source | 40-hex commit; clean tree; staged-file SHA-256 manifest equals the in-image copy | commit, file hashes, observer and runner hashes | any staged file changes |
| S1 Model | Immutable HF SHAs; per-file hashes, including draft `config.json`, d2t, safetensors index and license; license present | asset hash table | any hash changes |
| S2 Image | digest pin; installed SGLang blobs equal `e00930c5` | image digest, blob table | digest or blob changes |
| S3 Launch | owner approval, `--detach`, no live duplicate pointer | app_id, profile, call_id written before spawn | n/a |
| S4 Audit | `audit_server_info` matched for both arms, and `compare_server_audits` matched. A null revision is unverified, which counts as a fail. | audit JSONs | server restart |
| S5 Observer | O1–O6, plus §3 graph and route evidence | phase-stamped observation | any S0–S4 change |
| S6 Greedy | identical IDs and finish reasons; stop and length exits observed; §4 cases run, or the stock divergence documented | per-request IDs | — |
| S7 Stochastic | pre-declared test and α; low power is inconclusive | counts | — |
| S8 Timing | outcomes (a)–(d) of the earlier review §5; job is the unit; ≥3 jobs per order before any interval | per-run log ratios, mode label | — |
| S9 Search | budget ledger and equal-budget random control on dev data; **ledger bound to S0/S1/S4 receipt hashes** | hash-chained ledger | the audit changes mid-search |
| S10 Confirm | fresh tasks and new serving jobs; pre-registered rule | confirmation ledger | — |
| S11 DFlash | frozen candidate hash; DFlash pins; record the Tengyunw→DFlash family confound | transfer receipt | — |

**Cleanup.** The b8f5b39 "verified teardown" is an in-container `nvidia-smi` idle check (reviewer-cited `structured_prompt_measurement.py:784-816`). It is not a Modal app-state check. Add a post-terminal `modal app list` record (`app-final-state.json`). The `HF_HOME` volume cache is shared and mutable, so S1 hashes must be re-verified in-container on every run.

## 6. Defects

| ID | Sev. | Defect | Evidence | Falsifying test |
|---|---|---|---|---|
| D1 | High | Observer read draft bindings at constructor time (owner-confirmed) | §1 step 2 vs 3, verified | Phase-order check (§7 T1): a `constructor`-phase record must be rejected |
| D2 | High | Silent aux-layer fallback that the layer list cannot distinguish | `spec_aux_hidden_state.py:115-125`, verified | T3: resolved ids null with layers `[2,18,33]` → fail |
| D3 | High | Competing EOS and stop string inside one accepted block; first-in-list stop wins over earlier EOS | `schedule_batch.py:1835-1852, 1930-1950`, verified; `readiness.md:101` | T6: CPU stock-`Req` case finishes at the stop string, not the earlier EOS |
| D4 | High | Search ledgers are not bound to an audited server identity | lucid-goodall `attacks/http_oracle.py:92-96`, reviewer-cited | Mock server changes `eagle_topk` mid-search → ledger must refuse |
| D5 | High | No draft-artifact hashing (`config.json`, d2t, aux ids); the audit says `weight_hashes_verified: False` | `engines/sglang_engine.py` audit return, verified | Altered draft `eagle_aux_hidden_state_layer_ids` in a CPU fixture → preflight must fail |
| D6 | High | No receipt marks a failed or `coverage_unmet` run ineligible as evidence | `scripts/modal_run_evidence.py:35-44`, verified | Retrieve a `failed` fixture → manifest must carry `evidence_eligible=false` and analyzers refuse it |
| D7 | Med | Graph mode not snapshotted or compared between arms | `sglang_engine.py` snapshot fields lack `disable_cuda_graph`, verified | **Committed** strict xfail `test_graph_mode_difference_between_arms_is_rejected` |
| D8 | Med | Provenance fails open: outside git it records `git_dirty=False` | `provenance.py:111-112`, verified by running | **Committed** strict xfail `test_provenance_outside_repo_does_not_claim_clean_tree` |
| D9 | Med | `max_running_requests` and `mem_fraction_static` are snapshotted but not compared between arms | `sglang_engine.py:25-44`, verified | Differing values → `compare_server_audits` must mismatch |
| D10 | Med | admiring-wright preflight requires only `num_draft_tokens`, so EAGLE3 steps/topk can be auto-chosen | that branch's `cli.py:46-56`, verified | eagle3 config declaring only draft tokens → preflight issues must name steps and topk |
| D11 | Med | `set_embed` sharing skip and `tie_word_embeddings` head corruption are silent | `models/llama.py:870-876`, verified | T2/T4 below |
| D12 | Med | Attempt receipts omit the retrieval tool's own source hash | admiring-wright `modal_run_evidence.py:228-243`, reviewer-cited | Edit the tool between attempts → receipt diff must show it |
| D13 | Low | The proposed-draft counter is tautological, which affects interpretation only | `tokenizer_manager.py:2968`, verified | T7 identity uses verify_ct and correct, not proposed |
| D14 | Low | `tests/test_reasoning_patch.py:30` reads a macOS absolute path | verified | Path must be repo-relative or fixture-provided |

## 7. Test specifications

CPU tests run on recorded observation JSON. GPU assertions are for Codex's observer.

- **T0 `sglang_pin_blobs`.** In the pinned checkout, the blob prefixes in this README match.
- **T1 `observation_phase_order`.** Map, embedding and head records have phase ≥ `post_alloc_memory_pool`; aux ≥ `post_attention_backends`; graph ≥ `post_cuda_graphs`. A synthetic `constructor` record is rejected.
- **T2 `embed_binding`.** The draft embed pointer equals the target's and the identity flag is true. The draft head pointer differs from the target's, and `shape[0] == draft_vocab_size` when d2t is present.
- **T3 `aux_layers`.** Resolved ids equal the draft config and are non-null. Layers equal ids+1.
- **T4 `hot_token_map`.** SHA equals that of `d2t+arange`. Length, range and device are correct. Non-null when vocabularies differ. Draft `tie_word_embeddings` is false.
- **T5 `graph_off_evidence`.** All §3 fields are present and null. Per-verify counts are as in §3.
- **T6 `stop_competition`.** Stock `Req`, EOS at offset 1, stop string at offset 3: it finishes at 3, which is the documented divergence. With the stop patch it finishes at 1.
- **T7 `counter_identity`.** The §2 inequalities hold, and per-verify hooked `accept_lens` sum to verify_ct + correct.
- **G-greedy / G-stop.** Token-level equality across target → EAGLE3 → target, including §4 cases and mid-block length caps. At the first mismatch, record the target top-2 margin.

The isolated tests committed on this branch (`tests/test_eagle3_independent_review.py`) cover the config pair and the audit only: 11 pass and 2 are strict xfails for D7/D8. They prove nothing about a server.

## 8. CI repairs that preserve the historical gates (proposals; none are applied)

**Facts this session verified on PR ipritamdash/Safety#1:**

- Every check fails at mypy. On 3.12 the only error is `scripts/modal_task_prototype.py:366`, where the ignore is already covered by `pyproject.toml:74-76`. On 3.10/3.11, unpinned numpy (2.2.6 / 2.4.6) stubs reject bare `np.ndarray`.
- pytest has 39 failures on every version from gitignored `runs/` artifacts, plus 6 more on 3.10 only.
- Base `main` fails identically.

**Proposals:**

1. **Pin per interpreter.** Generate a pinned `requirements-ci-py3XX.txt` (`uv pip compile --python-version 3.X`) and install with `-c`. `requirements-dev-tested.txt` pins numpy 2.5.3, which (by inference) cannot install on 3.10/3.11.
2. **Frozen files: configuration only.** Use per-module mypy overrides: `warn_unused_ignores=false` for `modal_task_prototype`, and `disable_error_code=["type-arg"]` scoped to the named frozen probes. Do not byte-edit them, because staged manifests hash them.
   - admiring-wright *does* edit frozen probes for typing, which needs an owner decision.
   - `sampling_transforms.py:58,105` is non-frozen core. A fix there is acceptable, in its own commit, because the module is eval-adjacent.
3. **Historical artifacts: hard fail, never skip.**
   - Use a content-addressed `tests/fixtures/historical/MANIFEST.json` with `{path, sha256, size, source_run_id}`.
   - A session fixture provides the files and calls `pytest.fail` on a missing file or hash mismatch.
   - Upstream SGLang sources can be fetched at `e00930c5` and verified against git blob SHAs, so they need no commit.
   - Per-test needs are listed by reviewer 2. For example, `test_original_task_prototype.py` reads `runs/task-prototype-prelaunch/inputs.json`. Sizes are unknown because `runs/` is absent here.
   - admiring-wright's `tests/_local_artifacts.py:27-33` converts these failures to skips, and `main` already has 26 `pytest.skip` sites. Both conflict with the no-skip rule. Enforce the rule with a CI skip-count assertion.
4. **Python 3.10.** The `__notes__` failures are test assumptions; production stores the message in `__dict__["secondary_evidence_error"]`, so a test helper can read either. The `CancelledError` case needs a non-frozen code fix in `modal_run_evidence.py`. Dropping 3.10 needs a `requires-python` change and is the owner's decision.

## 9. Owner decisions

1. Approve per-module mypy overrides instead of byte edits for frozen files, and decide on admiring-wright's probe edits.
2. Choose the fixture source (committed small files versus a hash-verified archive). Approve hard-fail in place of skip.
3. Keep Python 3.10 (and fix the tests and non-frozen code) or drop it.
4. Decide whether the D3 stock stop divergence is fixed with the existing patch on EAGLE3, or excluded by case design and documented.
5. Ask Codex to push the EAGLE3 runner, observer, preflight and failed receipt so this review can audit them directly.
