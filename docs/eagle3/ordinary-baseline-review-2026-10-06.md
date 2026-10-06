# EAGLE3 ordinary-inference baseline: correctness review package

Date: 2026-10-06. Base: `main` at `4ef5c8afa80e40f1a8095eb3cfd795714fd7d21e`.
Scope: clean greedy target-only versus native EAGLE3 inference on the existing frozen
development panel. No attack construction or execution, no GPU allocation and no
model execution happened in this review. All tests below are CPU tests with fakes;
they are not model, GPU or native-engine evidence.

## Pins verified against the checkout

| Item | Pin | Where |
|---|---|---|
| Target | `Qwen/Qwen3-8B` @ `b968826d9c46dd6066d109eabc6255188de91218` | `configs/eagle3/baseline_preparation.json` |
| Draft | `AngelSlim/Qwen3-8B_eagle3` @ `9629dfce7a4a10564dd48d3e5485c3976095653c` | same |
| Preparation config | sha256 `ec936c5e…fc46a`, equals `CONFIG_SHA256` | `scripts/eagle3_preflight.py` |
| Engine source manifest | sha256 `ec447035…12db70`, equals `ENGINE_SOURCE_MANIFEST_SHA256` | `configs/eagle3/engine_sources.json`, `scripts/eagle3_baseline_runner.py` |
| SGLang commit | `e00930c5489053f26d86b179cee0d087f846acbb` | `scripts/eagle3_baseline_runner.py` |
| Image | `lmsysorg/sglang@sha256:2dbe4c7f…fff75` | `scripts/modal_eagle3_baseline.py` |

Source hashes after this review (sha256):

```
d0a158578a067c2ccd4b5d7d2ad9877904fee9cb0ad12feda6ec879fea25b6c2  scripts/eagle3_baseline_runner.py
99e1800bc29ab3466ecccb81955790d130b3051fbbcb3fb839d01a7d65dd0ca2  scripts/eagle3_baseline_observer.py
4728455213e1eb5937aa5853eaa2231d002616c2a0cbd99062784487bb605765  scripts/eagle3_preflight.py
555a52a648613fed140bd52d3fdd74386013ffbd1800e7552bf5f14ee09471f0  scripts/modal_eagle3_baseline.py
9c39236150212674371123faa1e439008f7e5c922f9727a053320907d29fd67e  scripts/eagle3_native_tensor_capture.py
a05d1658e0be543bf8d576884d529c02ba538a21ce0f63372c7edc87de4cb543  src/specdec_robustness/engines/sglang_native.py
f904a6b8ed14f96d68a9288d3dc018774be80db0ecfa5b280a6011b712a60a1b  tests/eagle3/test_eagle3_baseline_run_gates.py
```

## What the code checks (read from source)

- **Same requests in every arm.** Each phase sends the same tokenized panel in the
  same order: two warmups (`panel[0]`, `panel[1]`) then the two measured prompts,
  `max_new_tokens=32`, seed 0, greedy. The frozen panel has 2 prompts, so each phase
  sends 4 requests and the run sends 12.
- **Request prefix.** `parse_native_observation` requires the response's
  `prompt_token_ids` to equal the frozen `input_ids` exactly, and the response ID to
  equal the request ID.
- **Stopping.** A `stop` finish must match a target EOS id from
  `generation_config.json`; a `length` finish must reach exactly 32 tokens. Task
  success requires a `stop` finish, so identical length-truncated outputs never pass.
- **Greedy identity.** Measured rows are compared across target-before, EAGLE3 and
  target-after on `output_ids`, `text` and `finish_reason`.
- **Cache.** Each phase starts a fresh server with `--disable-radix-cache`, so no
  prefix cache crosses phases or requests.
- **Server settings.** `/server_info` is checked before and after each phase, both
  for the EAGLE3 settings and for their absence in target-only phases.
- **Speculation route.** Target-only responses may not report speculative counters.
  EAGLE3 measured rows need counters with `proposed == verify_ct * 3`, plus an
  observer `native_verify` record naming the request.
- **Executed source.** Engine files are hashed before the run and again after it.
  The observer checks the hashes of the bound `EAGLEWorkerV2` callables against the
  pinned engine source.
- **Cleanup.** The server process group gets SIGTERM, then SIGKILL, and a run fails
  if any process in the group survives. GPU idleness is checked independently before
  and after each phase.
- **Run, claim and deadline.** Run folders are never reused. Raw request and response
  bytes are archived before parsing. There is a shared 750 s work deadline. The
  launcher writes its receipt before calling spawn exactly once, and writes
  `launcher-status.json` exclusively.

## Defects reproduced and fixed here

Commit `b2cfb88c2142bca0f2e6758067c04b3f0b9ac482`.

1. **A completion claim survived a failed run.** `run()` wrote `summary.json`
   (`baseline_collection_complete`, `gate_pass`) before the engine-source check that
   runs after collection. When that check failed, `status.json` said failed but
   `summary.json` still claimed completion. `summary.json` is now written only after
   that check passes, and a failed summary write is recorded as a failed status.
   Test: `test_engine_source_drift_never_leaves_a_completion_claim`.
2. **Target-only observer evidence was never audited.** Target-only phases install
   the observer, but only the EAGLE3 folder was read. Each target-only folder must
   now contain an installation record and no EAGLE3 worker calls (`native_*`),
   observer errors or contract failures. Tests:
   `test_target_only_observer_must_show_no_eagle3_worker_activity`
   (verify / construction / observer-error / contract-failure / never-installed) and
   `test_missing_target_only_observer_folder_fails`.

Earlier fixes, already on main: the target-only arm rejects responses that report
speculative counters, and a colliding run ID never overwrites earlier launcher
evidence.

## Tests

```
python -m pytest -p no:cacheprovider -o addopts="" -q tests/eagle3/test_eagle3_baseline_run_gates.py
```

- With the original runner: 7 failed, 7 passed.
- With this commit: 14 passed.
- Positive controls (passing on both): identical arms pass every gate; every arm
  receives identical prompts in phase order; EAGLE3 or bracket divergence fails
  identity; identical length stops fail task success; an existing run folder is
  refused and left unchanged; an observer with only installation and binding records
  is accepted.

Full `tests/eagle3`:

- On `4ef5c8a`: 14 failed, 174 passed, 2 skipped.
- With this commit: 14 failed, 188 passed, 2 skipped.
- The 14 failures are the same tests in both runs. All need the gitignored `runs/`
  evidence listed below, and are kept as failures rather than skips.

## Inputs this review could not see (local integrator must supply)

The tests that use these fail in a checkout that lacks them:

- `runs/eagle3-preparation/sources/` — the 12 files pinned by sha256 in
  `configs/eagle3/baseline_preparation.json`: `target-api.json`,
  `target-config.json`, `target-LICENSE`, `angelslim-api.json`,
  `angelslim-config.json`, `angelslim-README.md`, `angelslim-license.txt`,
  `thoughtworks-api.json`, `thoughtworks-config.json`, `thoughtworks-README.md`,
  `target-blobs.json`, `angelslim-blobs.json`.
- `runs/eagle3-preparation/engine-source/`: the SGLang `e00930c5` files listed in
  `configs/eagle3/engine_sources.json`, including `speculative/eagle_worker_v2.py`.
- `runs/eagle3-frozen/20261005-reviewed-v2/frozen-source-manifest.json`, needed by the
  search-lifecycle tests. Those tests are outside this baseline scope.
- The provisioning receipt for `--mode baseline --provision-receipt-file`, and the
  target and draft snapshots in the `sd-eagle3-model-cache-v1` volume at
  `/models/eagle3-snapshots/{target,draft}-<revision>`.

No substitute fixtures or receipts were made for any of these.

## Open items

- **Committed-token mapping is not observed natively.** The observer records which
  requests each `verify` call served, not the tokens it accepted. Committed tokens are
  checked only through the response `output_ids` and greedy identity. Capturing
  accepted tokens from the native verify step needs native engine instrumentation.
  That was not added here.
- **Draft/target pairing is structural only.** Hidden size, vocab, heads and rope
  must match; the draft's declared base model is not checked.
- **The runner checks `sglang` identity by file hashes, not the package version
  string.** The launcher pins the image digest.
- **The decoding settings are not in the launcher's start record.** Temperature, draft
  length, seeds and dtype appear in the runner's `command.json`, the request files
  and `server-before.json`.
- **Panel size is not asserted.** The 12-request count follows from the 2-prompt
  frozen panel, the launcher's `total_requests == 12` check, and the execution
  manifest's fixed `range(2)`. The runner itself does not assert the panel size.
