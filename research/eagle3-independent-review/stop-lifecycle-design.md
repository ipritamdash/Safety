# EAGLE3 accepted-block stop ordering: CPU reproduction and repair design

Scope: isolated CPU component only. No GPU, no model, no serving lifecycle validated.

## Reproduction
`tests/test_eagle3_stop_ordering_review.py` reuses `scripts/stop_semantics_probe.py`
(`extract_req`, frozen `CASES`, `evaluate_case`), `specdec_robustness.stop_reference.earliest_stop`
and `specdec_robustness.stop_patch.rewrite_stop`. The existing DFlash tests load the pinned
`schedule_batch.py` from `runs/stop-semantics/pinned-qwen-v2/` (tests/test_stop_patch.py:26,40-45)
and `runs/retrieved/20261003-170737-66efa376/engine-source/` (tests/test_stop_semantics_probe.py:22-25);
both are absent in this checkout, so those tests skip. The new test instead reads the blob from the
git object DB of the SGLang clone (`git cat-file blob e00930c5:python/sglang/srt/managers/schedule_batch.py`,
clone path `SGLANG_PINNED_SRC`, default `/home/user/sgl-project/sglang`), never the working tree.
Decision: clone absent -> skip labelled `SOURCE-DEPENDENT` (CI without the clone stays green, same
policy as existing tests); clone present but blob != `52c72a0e24b2658576e3a3cb786ec1d52a4a55c7`
-> `pytest.fail`. One oracle-only test needs no upstream file. The real Qwen tokenizer is not used;
a deterministic piece tokenizer over the probe's token IDs stands in (same approach as
tests/test_stop_semantics_probe.py:89-97).

Cases (from probe `CASES`): `eos-before-string` = tokens `[A, <|im_end|>, B, STOP]`, stops `["STOP"]`;
`earlier-second-string` = `[A, EAR, LY, B, L, ATE]`, stops `["LATE", "EARLY"]`.

## Results (run 2026-10-05, this session)
- `python -m pytest tests/test_eagle3_stop_ordering_review.py` -> `5 passed in 1.72s`
- with `SGLANG_PINNED_SRC=/nonexistent` -> 1 passed, 4 skipped (SOURCE-DEPENDENT)
- `ruff check` -> `All checks passed!`; `python -m mypy` -> `Success: no issues found in 1 source file`

Asserted findings (stock pinned Req, blob 52c72a0e):
1. EOS at offset 2, stop string completing at offset 4, delivered as one accepted block:
   stock finishes `finished_len=4`, reason `stop "STOP"`. Sequential (one token per call)
   finishes `finished_len=2`, reason EOS token 248046 = oracle. Cause: `update_finish_state`
   (schedule_batch.py:1919-1960) runs `_check_str_based_finish` over the whole tail before
   `_check_token_based_finish` (comment at 1931-1933 states this priority deliberately).
2. Two stop strings, `"EARLY"` completes at offset 3, `"LATE"` at offset 6: stock block matches
   `"LATE"` because `_check_str_based_finish` (1835-1852) iterates `stop_strs` in list order over
   the whole tail and returns on the first hit; the oracle and sequential pick `"EARLY"`.
3. Patched (`rewrite_stop`) block verdict equals the oracle for both cases, and the stored
   `output_ids` still hold the full accepted block.
This is defect D3; the criterion (block == earliest-prefix oracle) is unchanged.

## Does EAGLE v2 hit this path with the whole block? Yes.
`batch_result_processor.py` (pinned): `process_batch_result_decode` -> `_normalize_decode_outputs`
-> for spec, `_resolve_spec_v2_tokens` (1091-1092) returns per-request `accept_tokens`
(sliced `next_token_ids[i*stride : i*stride+accept_lens[i]]`, 790; grammar-retained run if grammar, 800;
). Then 997-1018: `req.output_ids.extend(next_token_id)`, `new_accept_len = len(next_token_id)`,
`req.update_finish_state(new_accept_len)`. EAGLE3 is in `is_eagle()` (speculative/spec_info.py:102-107),
so the same call sees drafts + bonus as one block. Not verified: whether any EAGLE worker
truncates at stop tokens before this point (not observed in the cited lines; unverified at runtime).

## Does stop_patch apply unchanged to EAGLE3?
Yes at the source level: the patch targets only `Req.update_finish_state` in the same blob,
which is algorithm-independent; `rewrite_stop` hash-checks `ORIGINAL_BLOB` and produces
`CANDIDATE_BLOB`. EAGLE-specific caller differences the patch does not cover:
- KV/verifier state: `kv_committed_len += num_accept_tokens` (batch_result_processor.py:803-804) already
  commits the full block; tokens past the stop are committed and later released by release_kv_cache.
  The patch keeps `output_ids` full (identity preserved), so this accounting is unchanged.
- Grammar: block calls with `req.grammar` set raise in the candidate (refused, not guessed).
- Overlap scheduling: finished rows reappear one tick and are skipped (991-996); not validated.
- Draft-model state (EAGLE hidden states / draft KV) beyond the stop is not rolled back.
- Logprobs/hidden-state/streaming outputs sliced by `finished_len`: not validated.

## Repair design for the EAGLE3 runtime (for Codex to apply)
1. Install `stop_patch.apply_accepted_block_stopping(evidence_dir)` in the Modal/EAGLE3 runtime
   image entrypoint before any `sglang.srt.managers.schedule_batch` import (same as DFlash),
   recording `patch.json` and the original/candidate hashes in the run directory.
2. Add a startup assertion in the EAGLE3 launch script that the imported module's file blob ==
   `CANDIDATE_BLOB`, and log it in the resolved config together with verification rule,
   draft length, temperature.
3. Keep the arm-level control: a target-only (no speculation) run with the same prompts/seeds;
   at greedy, require token-level agreement of the emitted output (through `finished_len`)
   between EAGLE3+patch and target-only before any safety metric is reported.
4. Re-label every previously reported EAGLE3 result using stock stopping with stop strings plus
   EOS/stop tokens as potentially affected by D3 (finish may extend past an earlier stop) until
   re-run with the patch; results with no stop strings and EOS-only stopping are not affected by
   finding 1/2 (stock token check uses the earliest token in the tail per D3 analysis: unverified here).
5. Extend this test with an EAGLE3-shaped call sequence (block with grammar=None, prior decoded
   prefix) once a pinned EAGLE3 tokenizer artifact is archived.
