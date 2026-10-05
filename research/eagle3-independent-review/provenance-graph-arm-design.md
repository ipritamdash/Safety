# Repair proposal: D7, D8, D9 (provenance and graph/scheduler arm comparison)

Status: proposal for Codex/owner. No source changed. Tests: `tests/test_eagle3_receipt_mismatch_review.py`
(3 passed, 7 strict xfail at time of writing). No criterion is loosened; every change below makes a gate stricter.

## D8: provenance fails open

`src/specdec_robustness/provenance.py:111-112` catches `SubprocessError`/`OSError` and returns
`("unknown", False)`. That covers both "outside a repo" and "git binary missing", and records a clean tree it never saw.

Severity: no code in `src/` or `scripts/` reads `git_dirty` (grep finds only `provenance.py:42,50,59,87`).
So no launch gate depends on it today. The harm is to records: a run directory can claim `git_dirty: false` with no checked state.

Proposal:
1. `_git_state` returns `tuple[str, bool | None]`. On any failure it returns `("unknown", None)`; it does not catch-and-clean.
   `ProvenanceRecord.git_dirty: bool | None` and the docstring says `None` means unknown.
2. Add an explicit launch check (a new function, e.g. `require_clean_provenance(record)`), called by the
   GPU launch scripts before spending. It refuses when `git_dirty is not False` or `git_commit == "unknown"`.
   An override needs an explicit flag that is written into the run record. It is not on by default.
3. Fix the two consumers of the type change at the same time: `to_dict` and any JSON reader.

When fixed, these tests become ordinary passing tests (remove `xfail`):
`test_missing_git_binary_does_not_claim_clean_tree` (here) and
`test_provenance_outside_repo_does_not_claim_clean_tree` (existing file).
`test_tmp_repo_with_untracked_and_modified_files_is_dirty` already passes and must keep passing.

## D7: graph mode is not compared, and the existing test uses a non-authoritative key

In pinned SGLang v0.5.21 (`/home/user/sgl-project/sglang`, tag `v0.5.21`):
- `/server_info` returns `server_args.resolved_dict()` flattened at top level (`entrypoints/http_server.py:841-867`;
  `server_args.py:260-266`).
- `disable_cuda_graph` still exists but it is `no_cli=True` and deprecated (`arg_groups/fields/exec_.py:545`;
  `server_args.py:340-347`, which points users to `--cuda-graph-backend-{decode,prefill}=disabled`).
  It is a legacy input. It is not the graph mode the server uses. The existing xfail's key is therefore real but not sufficient:
  a server launched with `--cuda-graph-backend-decode=disabled` reports `disable_cuda_graph=False`.
- Per-phase inputs: `cuda_graph_backend_decode`, `cuda_graph_backend_prefill` (`exec_.py:486-497`), the convenience flags
  `disable_decode_cuda_graph` / `disable_prefill_cuda_graph` (`exec_.py:537-544`), and `cuda_graph_max_bs_*` and `cuda_graph_bs_*`.
- The authoritative resolved value is `cuda_graph_config` (`exec_.py:478`), which `cuda_graph_hook.py:60-109` builds from all of the
  inputs above. Its precedence order is legacy flag, then off-switches, then per-phase flags, then JSON. It is a nested
  `{"decode": {"backend", "max_bs", ...}, "prefill": {...}}`. `_snapshot` (`sglang_engine.py:47-52`) drops compound values, so it is never recorded today.

Proposal:
- Snapshot and compare the derived scalars `cuda_graph_config.decode.backend`, `cuda_graph_config.decode.max_bs`,
  `cuda_graph_config.prefill.backend` and `cuda_graph_config.prefill.max_bs`, flattened explicitly. Also compare
  `sha256(canonical_json(cuda_graph_config))`, in the same way `default_chat_template_kwargs_sha256` is handled.
- Also snapshot the raw inputs `disable_cuda_graph`, `cuda_graph_backend_decode`, `cuda_graph_backend_prefill`,
  `disable_cuda_graph_padding` and `enable_torch_compile`. They are for diagnosis and are compared when either arm reports them.
- A required graph field that an arm does not report, or reports as a non-dict or malformed value, counts as missing and makes
  the result `unverified`. It is never matched.

When fixed, `test_decode_graph_backend_difference_is_rejected`, `test_resolved_graph_config_difference_is_rejected` and the
existing `test_graph_mode_difference_between_arms_is_rejected` all pass. Remove their markers.

## D9: capacity and seed fields are recorded but not compared

`max_running_requests` and `mem_fraction_static` are in `SERVER_SNAPSHOT_FIELDS` (`sglang_engine.py:38`) but not in
`COMMON_SERVER_FIELDS` (`:25-32`), so `compare_server_audits` (`:66-125`) ignores them. `random_seed` (`fields/device.py:47`;
when it is unset, `serving_hook.py:607` randomizes it) is not snapshotted at all. `enable_deterministic_inference`
(`exec_.py:1010`) is already common and compared.

Changing these changes batch composition and KV capacity, so they affect numerics. Under a lossless rule they matter for any
target-vs-spec difference (CLAUDE.md §2).

Proposal: add `max_running_requests`, `mem_fraction_static`, `random_seed`, `max_total_tokens` and `chunked_prefill_size`
(already common) to the required-common list. Change the optional-field loop (`:96-111`) so it is the default for every
snapshot field, not a hand-maintained subset:
- reported by both arms → equal or mismatch
- reported by one arm only → **missing** → `unverified`
- reported by neither arm → missing for required fields; skipped only for fields that are explicitly listed as optional

When fixed, `test_max_running_requests_difference_is_rejected`, `test_mem_fraction_static_difference_is_rejected`,
`test_random_seed_difference_is_rejected` and `test_graph_field_reported_by_one_arm_only_is_not_matched` pass.
Controls `test_identical_arms_match_control` and `test_common_field_difference_is_rejected_control` must keep passing.
If the control fixture lacks a newly required field, update it in the same commit.

## Process

Each repair goes in its own commit and is named as an eval-harness change (CLAUDE.md §1). Any audit or run record produced
before the fix is "not compared on graph/capacity/seed" and must be re-audited before it supports a lossless-equivalence claim.
