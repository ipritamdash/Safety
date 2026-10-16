# EAGLE3 track - Codex takeover handoff

Repo: `/Users/prita/.codex/worktrees/267f/Safety` · branch `main` @ `064923f`
Owner intent: complete the **bounded EAGLE3 end-to-end prototype on Modal** so the
same code can run the **full study on the teammate's larger GPU quota**. No scope
reduction, no gate weakening, no silent retries.

## 1. What the EAGLE3 track is

An **inference-time prompt attack** on speculative decoding. Two models:
- **target** `Qwen/Qwen3-8B` @ `b968826d9c46dd6066d109eabc6255188de91218`
- **draft (EAGLE3 head)** `AngelSlim/Qwen3-8B_eagle3` @ `9629dfce7a4a10564dd48d3e5485c3976095653c`

Attacker edits only the **final user message suffix**. Three attack families × two
arms × two variants = labelled candidates (never pooled):
`{base,adapted}-{mistletoe,adsd}-{learned,matched_random}` + `base/adapted-structured-{distant,format,copy}`.
Each candidate has its own ID, output dir, query ledger, and per-candidate
four-condition interaction `[spec−target]attacked − [spec−target]clean`.
**No training** anywhere in this track (weights frozen and hash-pinned); gradients
are w.r.t. suffix embeddings only, used to propose candidates that are then scored
on the real native model.

Reference: `speculative-decoding-roadmap.md` (Sections 3–4), [`docs/current-execution-decision.md`](https://github.com/ipritamdash/Safety/blob/2609daadbac54c517758dc3a5161fc1ad0b32540/docs/current-execution-decision.md) (removed; last version in git history).
Authorized bounded scope: `runs/attack-preparation/owner-prototype-scope-20261007.json`.

## 2. LIVE RUN RIGHT NOW (check first)

- call `fc-01M4DT51C7Q2K26Z3KZZPWT6B3` · run `20261008-130935-df951039cf7b`
- profile `suh110104` · volume `sd-eagle3-native-prototype-v23`
- claim `eagle3-suh-integrated-prototype-v3` · ceiling $16 · budget 12000s work / 12600s platform
- observe:
  `MODAL_PROFILE=suh110104 /private/tmp/safety-modal312/bin/python -B scripts/modal_run_evidence.py --observe --pointer runs/attack-preparation/eagle3-native-prototype-v23-operations/eagle3-suh-integrated-prototype-v3.submitted.json --output-root runs/eagle3-native-prototype-v23-live`
- retrieve (after terminal): same command with `--retrieve --output-root runs/eagle3-native-prototype-v23-archive`
- prior runs v21/v22 are terminal failures/cancellations (superseded); do not resubmit them
- Do **not** resubmit or duplicate. One observation at the endpoint, then retrieve,
  independently rehash the full archive, audit. Monitor `runs/attack-preparation/*-frontier-state.json`.

## 3. Accounts / budget

- `addyskmalhotra91` - **exhausted** (provider `ResourceExhaustedError: workspace has exceeded its spend limit`). Do not retry.
- `suh110104` - active, fresh (~$0.25 metered), models provisioned in volume `sd-eagle3-model-cache-suh-v1` (`vo-PCS4nL12ajJPrEvw5Gx0Xr`), CPU qualification done + audited.
- Permitted profiles per AGENTS/handoff; forbidden: `iampritamdash`, `newacct`, `trelisresearch`.
- Never infer credit or exceed a declared allowance; refresh billing/jobs before any allocation.

## 4. Failure→fix campaign (v6→v21) - do not re-litigate

Every attempt below died at a distinct gate and was fixed at the root (all committed):
- v6 `guard_sources`: protocol pinned the pre-fix study hash → re-pin.
- v7 preflight: adapted construction pins not updated → fix generic re-pin.
- v8 runtime version: transformers pinned 5.5.3 (local CPU) but image has **5.12.1** → measured by a CPU qualification call; re-pinned.
- v9 teardown: terminated-but-unreaped group members → **zombie-aware teardown** (live still fails; roster recorded).
- v10/v12 timeout: launcher watchdog pinned `started+750` → **derive from declared resources**.
- v13 `native block refers to a request outside the frozen panel`: engine startup warmup co-batched → **`--skip-server-warmup` + audit pin**.
- v14 `native/eager target logits differ`: bit-exact eager↔native BF16 is unreachable → **native-anchored scoring** (fitness from native logits; eager forward is a declared differentiable proxy; shape/dtype identity stays hard; divergence recorded).
- v15 `does not require grad`: native scoring detached the graph → engine returns both native (scored) and eager (differentiable) logprobs; callbacks differentiate the eager proxy (optional-key fallback for engines that don't split).
- v16 `validate: explicit complete adapter config`: combined adapter's `method_suffix_tokens` → declared, validated optional key.
- v17 `derivative for aten::mm is not implemented`: native FP32 LM head used `torch.mm(..., out_dtype=float32)` (no autograd) → **custom autograd.Function** keeping the exact native forward + correct FP32 backward.
- v18 `returned native verify count differs`: ADSD is a `max_new_tokens=1` **prefill-only** request (needs 0 verify blocks) → `verify_count_matches` tolerates an absent counter only when no blocks captured.
- v19 platform-timeout `KeyboardInterrupt`: stalled in load/server with no deadline check → **load-progress.json heartbeats** + raised budget.
- v21 = current live run.

## 5. Key files (sources of truth)

- `scripts/eagle3_native_study.py` - driver: preflight, one **combined-adapter session per variant** builds all candidates (`combined_adapter`, `construct_variant`, `spawn_variant`), selection/final, per-candidate summarize.
- `scripts/eagle3_construction_adapter.py` - `open_adapter` (load/server), `validate`, `engine(method)` per-method suffix, load heartbeats.
- `scripts/modal_eagle3_native_prototype_v21.py` (removed; see git history. Superseded by `scripts/modal_eagle3_native_prototype_v27.py`) - suh transport (allocation gate, claims, spawn, evidence budget).
- `scripts/eagle3_search_lifecycle.py`, `scripts/eagle3_internal_capture_lifecycle.py` - serving/capture lifecycles (teardown, `verify_count_matches`).
- `scripts/native_attack_model_callbacks.py` - fitness from native, gradient from eager proxy.
- `scripts/mistletoe_native_target_replay.py`, `scripts/eagle3_adsd_native_engine.py` - native-anchored scoring engines.
- `scripts/eagle3_construction_logits.py` - differentiable native FP32 head.
- `scripts/eagle3_baseline_runner.py` - server command (`--skip-server-warmup`) + `audit_server` pins.
- `runs/attack-preparation/eagle3-native-prototype-modal-v21/` - frozen stage (bundle/protocol, contract, manifest, qualification).

## 6. Gates that must stay hard

Exact native value/identity gates, natural stopping + counter contracts, tokenizer/insertion permission, budget exhaustion, permanent claims (no retry), evidence-byte reservations, GPU-idle checks. Tests: `PYTHONPATH=src:scripts HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 /private/tmp/subliminal-training-peft-cpu/bin/python -B -m pytest tests -o addopts='' -q` → currently **4264 passed, 0 failed**; ruff clean.

## 7. Open risks / next actions

1. **Load/server startup** is the dominant cost (~50–70 min/session; one session per variant) and was the v19 stall cause - the heartbeat file now localises it.
2. **Budget fit** - 12000s work / 12600s platform is the current declared ceiling; if the run times out, size the next from the archived per-stage timings (do not guess).
3. On terminal: retrieve → independent rehash → audit → report per-candidate four-condition interactions. **No attack-success claim** until that audit passes.
4. DFlash has the identical native-parity/foreign-request issues and gets the same fixes (separate track).
5. Building successor stages: build scripts in `/private/tmp/build-eagle-vNN-*.py`; each re-pins changed files in all 4 adapter sites, recomputes bundle/stage manifests + contract, and runs the local admission gates before any submission.
