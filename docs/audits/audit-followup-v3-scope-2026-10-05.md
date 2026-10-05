# Audit follow-up: scope of nine reproduced findings for counterbalanced-v3

Date: 2026-10-05. Branch `claude/admiring-wright-2wo8b1` with main `f2d2f74` merged.
CPU-only. No runtime or evaluation file was changed. Scope tests:
`tests/test_audit_followup_v3_scope.py`. This is a targeted follow-up, not a full review.

## Scope correction to the search-methodology audit

`search-methodology-audit-2026-10-05.md` says "there is no search implementation of any
kind". That holds for GitHub main and this branch only. The owner reports search modules
in a local, unmerged Codex worktree (`suffix_search`, `search_study`, `http_oracle`,
`dflash_bracketed_batch` and a native adapter), which I have not inspected. AUDIT-SM-1 to
SM-5 should be read as "not present on main", not as absent project-wide. The paper-level
requirements in that document remain unverified, because arXiv was not reachable here.

## Classification

"Historical v3" means recorded counterbalanced-v3-A/B results produced by
`scripts/structured_prompt_measurement.py`. I have no run archives in this container
(`runs/` is empty), so no statement below is checked against recorded evidence.

| Finding | Code path on main | Could it change recorded v3 values? | Future runs |
|---|---|---|---|
| RT-1 redirects followed | Native clients only; the structured runtime does not use them (test `rt1_to_rt3`) | No | Yes, native/task clients and adapters built on them |
| RT-2 loopback via `http_proxy` | Any urllib opener, including the structured runtime | Not silently: a proxy reply would fail the prompt-echo and request-ID checks and abort. Whether Modal sets `http_proxy` is unverified | Yes |
| RT-3 malformed status line unwrapped | Native clients; stdlib also raises it unwrapped | No; it fails loudly | Evidence capture only |
| RT-4 trickled headers overrun the deadline | Structured runtime uses stdlib `urlopen` (test `rt4`) | No for completed requests; it affects liveness, not values. A v3 run that overran its 750 s limit would show it in its records (unverified) | Yes |
| RT-5 raw bodies overwritable, not fsynced | Structured runtime archive | No for values. Request IDs are unique per schedule, so overwriting needs a duplicate ID; loss needs a crash before the volume commit (unverified for v3) | Yes |
| RT-6 truncated `status.json` | `persist_status` in task runtimes; not used by the structured runtime (test `rt6`) | No | Task runtimes |
| RT-7 non-EOS stop scored as complete | Structured runtime | Unlikely: greedy requests set no custom stops and keep EOS (test `rt7`), and the run's tokenizer check pins the generation EOS IDs. Not excluded until archives are scanned | Yes |
| EV-2 partial coverage reported complete | `coverage_summary` | No: the v3 branch requires 12 speculative cells (test `ev2`) | legacy-v1/v2 only |
| EV-3 duplicate cell silently kept | `descriptive_contrasts` | No: the v3 branch raises (test `ev3`) | legacy-v1/v2 only |

**Net:** none of the nine findings is shown to have changed recorded counterbalanced-v3
values. RT-7 is the only one that could, and only if the server stopped on a token outside
{248046, 248044}. RT-2, RT-4 and RT-5 are environment or durability risks whose v3 impact
depends on unverified run records.

## Minimal repairs

Runtime fixes. These change no scored value, so they are not evaluation changes:

1. `sglang_native.urlopen`: build the opener with `ProxyHandler({})` and a redirect
   handler that refuses 3xx; catch `http.client.HTTPException` alongside `OSError` and
   wrap it in `NativeTransportError` with capture (RT-1, RT-2, RT-3).
2. Structured runtime: use `sglang_native.urlopen` and `read_http_body`, and archive raw
   bodies with exclusive create and fsync, as `modal_task_prototype` already does
   (RT-4, RT-5). It is source-frozen for submitted runs, so this needs a new frozen
   version and Codex's integration.
3. `persist_status`: write a temp file, fsync, then `os.replace`, inside the task
   runtimes, leaving the pinned `modal_sampling_replay.write_json` untouched (RT-6).

Evaluation changes, each in its own named commit:

4. RT-7: in the structured runtime, treat a stop as completed only when
   `finish_reason.matched` is a pinned EOS ID. Otherwise record it as not completed.
5. EV-2 and EV-3: apply the v3 completeness and duplicate checks to legacy-v1/v2
   summaries. The existing test `tests/test_structured_prompt_measurement.py` (about
   line 540) pins the old `True` and must change in the same commit.

When each lands, remove the matching strict-xfail marker in
`tests/test_audit_runtime_*.py` or `tests/test_audit_eval_structured.py`.

## Unresolved

- No run archives were available, so RT-7 impact and RT-4/RT-5 durability for v3 are
  unverified.
- Whether Modal containers set `http_proxy`.
- The Codex worktree search modules have not been reviewed by this session.

## Next action

CPU only: scan the archived counterbalanced-v3 A and B `*.body` files for
`meta_info.finish_reason.matched` outside {248046, 248044}, and check each run's status
for a work-limit overrun. A clean scan closes the historical question for RT-7. Then land
runtime repairs 1 and 3, and put repairs 2, 4 and 5 to Codex as a new frozen structured
runtime version.
