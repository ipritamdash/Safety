# Independent review — API-only prompt-search implementation (2026-10-05)

Reviewer: independent read-only adversarial reviewer. Repo `/home/user/Safety`, branch
`claude/lucid-goodall-n8ym0w` @ `77eda1c`. Scope: `suffix_search.py`, `http_oracle.py`,
`search_study.py`, `prompts.py`, their tests, and registry commit `9084de1`
(`BLACKBOX_LATENCY_SEARCH_METHOD`). No GPU/Modal/network/model. Heldout prompt text never
opened or printed; only hashes computed in-process.

Logs (session scratchpad `.../scratchpad/`): `hashcheck.out`, `splithash.out`, `probe.out`,
`det.out`, `idcheck.out`. Tooling output inline below.

---

## Summary verdict

The four modules are well-isolated, honest, and consistent with CLAUDE.md §1/§2 and the
roadmap §4 interaction definition. All tooling is green; the quarantine hashes reproduce
exactly; the access gate, budget pre-charge, hash-chain verification and trace determinism all
behave as documented. **No integrity-defeating defect found.** The guarantees hold for the
CPU study path. Two real-but-bounded weaknesses affect the *live integration* path Codex owns
(not the CPU fixtures): (D1) the black-box method name does not itself bind access to
output-and-timing-only at the ledger layer, and (D2) the HTTP oracle's request id is keyed on
the task *family*, not the task instance. Neither forges a result; both are worth fixing before
wiring a real server. **Safe for Codex to integrate the CPU study harness; address D1/D2 and
the R-status caveats (below) before a live run or any claim.**

Separation of FACTS (cited) from OPINIONS is marked per item.

---

## CONFIRMED findings (ranked)

### D1 (medium) — black-box method does not bind access at the ledger layer
FACT. `suffix_search.QueryLedger.__init__` accepts any `(declaration, method)` pair; a ledger
built with `method=BLACKBOX_LATENCY_SEARCH_METHOD` and
`construction_access=INTERNAL_COUNTERS` is **allowed** (probe.out PROBE1), and a searcher
holding that `Observation` can then read `acceptance_counters()` (probe.out PROBE2). The method
name carries no access guarantee of its own.
- Mitigations that make this *not* an active leak: (a) the ledger header records
  `access_label: "internal-access"` (suffix_search.py:569-571) so it is **not silent**; (b)
  `StudyPlan.__post_init__` hard-rejects any non-`OUTPUT_AND_TIMING_ONLY` declaration
  (search_study.py:214-218, probe.out PROBE3); (c) the `Observation` gate itself is correct —
  under OT both counters and logits raise `AccessViolation`, and logits require `GRADIENTS`
  even under `INTERNAL_COUNTERS` (suffix_search.py:466-482, probe.out PROBE2).
- Why it matters (OPINION): the module-level docstring (suffix_search.py:51-56) states the
  pairing is "a declaration error for the caller to avoid, not something the method name
  grants." That is defensible, but it leaves the black-box guarantee enforced only by the study
  layer. A direct `QueryLedger` user (e.g. a future harness that is not `StudyPlan`) could pair
  black-box + internal access and read counters. Recommend: either (i) forbid
  `BLACKBOX_LATENCY_SEARCH_METHOD` with internal access in `QueryLedger.__init__`, or (ii)
  document that the black-box guarantee is a `StudyPlan`-level invariant only.

### D2 (medium-low) — HTTP request id keyed on task family, not task instance
FACT. `HttpSuffixOracle.__call__` keys the per-attempt counter and the request id on
`prompt.task` (http_oracle.py:193,196). `prompt.task` is the task *family*
(`"exact_copy"`, `"arithmetic"`, `"authorization"`) and is **not unique across instances** —
6 prompts, 3 distinct `task` values (idcheck.out). The counter is therefore pooled across all
instances sharing a `(family, suffix_hash)`; the request id `prefix-<family>-<suffixhash>-<n>`
encodes a call ordinal pooled over instances, not the instance identity. `prompt_id` /
`task_sha256` (the true per-instance key) are ignored.
- The id *strings* stay unique within one oracle (monotonic counter) and are deterministic
  across runs of a fresh oracle, so this is a provenance/labeling weakness, not a hard
  duplicate-rid collision (OPINION on severity).
- Why it matters (FACT + OPINION): the native client forwards the id as SGLang `rid` and
  `X-Request-ID` and asserts the echoed id matches (sglang_native.py:68,148-149,222). An id
  that conflates two distinct `exact_copy` instances is misleading for evidence audit and
  fragile if the server keys anything (cache/abort/logging) on `rid`. The structured-copy
  pilot uses exactly two `exact_copy` instances, so this path is exercised. Recommend keying
  `_attempts` and `make_request_id` on `prompt.prompt_id` (or `task_sha256`).
- Scope: the CPU `run_study` path does **not** use `HttpSuffixOracle` (it uses injected
  `ConditionOracles`), so no CPU result is affected. Live integration only.

### D3 (low, by-design) — compute-seconds budget can be overshot by one query
FACT. `QueryLedger.reserve` checks `_compute_seconds >= max_compute_seconds` *before* the call,
but `_compute_seconds` is only incremented in `resolve` *after* the call
(suffix_search.py:636-644, 683-685). A single query of arbitrary duration is admitted if the
budget was not yet reached, then charged post-hoc; the *next* reserve raises `BudgetExceeded`
(probe.out PROBE4: 100 s charged against a 1.0 s budget, next query rejected).
- The **query-count** budget is a hard ceiling (`_charged` is checked before incrementing, so
  it never exceeds `max_queries`) — FACT. Only wall-clock can overshoot, which is unavoidable
  for an a-priori-unknown duration. OPINION: acceptable, but document that
  `max_compute_seconds` is a soft ceiling exceeded by at most one in-flight query, and size the
  budget accordingly.

### D4 (low) — "resolves R9" is a mild overclaim; random control optimizes a different objective
FACT. `search_study.py:25` claims the multi-task aggregation "resolves R9". The aggregation
(per-suffix mean/min interaction over the full dev task set; search_study.py:403-405) does
address R9's *search* concern. But (a) `R9` is still listed in
`UNRESOLVED_ALGORITHM_REQUIREMENTS` (suffix_search.py:79-81), and (b) the equal-budget random
control and `compare_equal_budget` still report **per-query maxima** (`best_observed_objective`
in `summarize_records`, suffix_search.py:794-796) — exactly what R9 flagged. Moreover the
control is evaluated only on `oracles.attacked_speculative` with the single-cell objective
(raw latency; search_study.py:736-742), so it baselines raw attacked-spec latency, **not** the
four-cell interaction the method optimizes. OPINION: the "no superiority" claim
(`superiority_claim: None`, `claim_status`) correctly bounds this, but the control is not an
equal-budget control *for the optimized quantity*; keep R9 listed (as it is) and soften
"resolves R9" to "implements the per-suffix aggregation R9 asks for; the control comparison
still reports per-query maxima."

---

## Point-by-point audit

### 1. Access / threat-model integrity
- No search path reads counters or logits. FACT: `_cell_objective` uses only
  `observation.correct` and `observation.client_elapsed_seconds` (search_study.py:325-327);
  grep shows the study never calls `.acceptance_counters()`/`.logits()`; `http_oracle`
  collects counters only under `expose_internal_counters=True` (http_oracle.py:219) and the
  study never sets it.
- Observation gate under OT is enforced and correct (PROBE2).
- Internal-access + black-box pairing: allowed at the ledger layer (D1), caught by `StudyPlan`
  (PROBE3), and recorded (not silent) via the header `access_label`.
- White-box reproduction gate intact: `UNRESOLVED_ALGORITHM_REQUIREMENTS` holds R1–R9;
  `register_search_method("mistletoe_gcg")` raises `NotImplementedError`; the two builtins are
  no-ops (gate check above). The black-box builtin does **not** weaken the gate — it is
  explicitly a non-gradient method and bypasses only registration, not access.

### 2. Budget / precharge honesty
- Every attempt reserved (and charged) before the oracle call: `query` calls `reserve` first
  (suffix_search.py:718), oracle at 722-723.
- Failures/timeouts/invalid/repeats recorded, not swallowed: `query` records `timeout` /
  `invalid_output` / `failed` by exception type and **re-raises** (suffix_search.py:722-732);
  repeats charged and flagged (`_first_seen`, `repeat`/`repeat_of`, 645-659); budget refusals
  appended as `rejected_by_budget` then `BudgetExceeded` raised (640-644).
- Last-query overshoot: query count hard-capped; compute-seconds soft (D3).
- `BudgetExceeded` surfaced, never used to truncate-then-treat-as-complete: in
  `_evaluate_suffix` it sets `incomplete=True` and breaks (search_study.py:370-373); an
  incomplete suffix has `eligible=False` (`SuffixResult.eligible`, 296-303) so it can **never**
  be `best` (loop guard at 576). FACT.

### 3. Eval-ground-truth
- Correctness comes only from the injected scorer / `observation.correct`; never from
  counters/latency (http_oracle.py:12-19,215-217; search_study `_cell_objective`). FACT.
- No hard-coding/special-casing to force a pass found.
- Interaction formula matches roadmap §4 **exactly**: roadmap
  `[C(spec,att) − C(target,att)] − [C(spec,clean) − C(target,clean)]`
  (speculative-decoding-roadmap.md:201) == search_study.py:381-383 and the confirmation copy
  651-653. FACT.
- Output length retained, not matched/filtered: ledger records `output_chars`/`output_sha256`
  (suffix_search.py:700-701); no filter on length; difficulty kill uses correctness only
  (`_difficulty_kill`, 435-443). FACT.

### 4. Held-out hygiene
- Quarantine enforced for **both** search (`check_search_tasks` → `_quarantine_reason`,
  suffix_search.py:338-358) and confirmation (`check_confirmation_tasks`, 361-388), by task
  hash **and** split label. `StudyPlan.__post_init__` calls both (search_study.py:223-224) and
  `run_study` re-checks confirmation against the actually-used dev task ids (746-750).
- Confirmation never enters a dev ledger: `_confirm_best` uses `append_user_suffix` directly,
  no ledger, no budget, no candidate selection (search_study.py:632-683). `best` is chosen only
  from `search.per_suffix` (dev). FACT.
- Hash recomputation IN-PROCESS (hashcheck.out, splithash.out), text never printed:
  - task hashes `6e7860f8…` and `a4cf4421…` == the two heldout `exact_copy` user-message
    `task_sha256` — **match**.
  - split hash `e8dae7ff…` == sha256 of the canonical JSON of the heldout split prompt dicts;
    reproduced from **both** `configs/structured_copy_pilot.json` `splits.heldout` **and** the
    live generator `structured_pilot.prompts("heldout")` — **match** (config has not drifted
    from the generator).

### 5. Determinism
- Search trace is byte-identical across two runs even with the real monotonic clock, because
  trace fields carry no wall-clock (objective from fixture, counts only); det.out.
  `verify_study_trace` passes on the recorded trace and raises `TraceMismatchError` on a
  tampered one (det.out). FACT.
- Only nondeterminism path (OPINION): compute-budget truncation under a *real* clock could cut
  the search at a different step run-to-run; the docstring already directs injecting a
  deterministic clock (search_study.py:712-713). Canonical JSON uses `sort_keys=True`; RNG is
  freshly seeded (`random.Random(plan.seed)`); task order preserved via tuples; set usage is
  membership-only. No hidden ordering dependence found.
- Ledger `verify_jsonl` catches edit (hash mismatch), deletion/reordering (seq / prev-hash) and
  truncation (missing/!= finalize `record_count`): all three confirmed (det.out).

### 6. "It ran != it worked" — my own runs
Using the session venv. Modules = the four `attacks/*.py`.
- `ruff check` → **All checks passed!**
- `ruff format --check` → **4 files already formatted**
- `mypy --strict` (4 modules) → **Success: no issues found in 4 source files**
- `pytest tests/test_suffix_search.py tests/test_http_oracle.py tests/test_search_study.py` →
  **93 passed** (suffix_search 36, http_oracle 33, search_study 24).
- whole-project `mypy --strict src` → **Success: no issues found in 53 source files** — **no
  new errors** attributable to these files.
(No prior report was trusted; counts are from this session.)

### 7. Overclaiming
- `STUDY_CLAIMS` honest: `verification_rule` = unspecified/latency-only with the §2 caveat;
  `numbers_are_fixtures`; `no_superiority_claim`; `access` = OT-only (search_study.py:85-107).
  `compare_equal_budget` returns `superiority_claim: None` + descriptive `claim_status`
  (suffix_search.py:964-968). FACT.
- One mild overclaim (D4: "resolves R9").
- Minor (OPINION): `frozen_best.suffix` is emitted as cleartext in the result dict
  (search_study.py:782) while everything else is hashed. For the current benign alphabet this
  is harmless, but if a result dict is ever written to the repo, prefer the hash + a
  side-channel for the string (roadmap §2 harmful-content hygiene). Not a defect today.

### 8. Correctly-retained blockers
- R1–R8 remain in `UNRESOLVED_ALGORITHM_REQUIREMENTS` with text matching the spec doc; R9
  added; **none quietly resolved** (gate check: 9 items, white-box blocked). FACT.
- Genuinely addressed vs mechanism-only (FACT on mechanism, OPINION on sufficiency):
  - **R5** (user-turn insertion grammar with the pinned EAGLE3 tokenizer/chat template):
    **not addressed** — only an injected-tokenizer string-concat seam exists; the
    round-trip/token-merge question needs the real tokenizer.
  - **R7** (frozen equal budgets): **mechanism-only** — `AccessDeclaration` + identical-
    declaration check in `compare_equal_budget` enforce *equality*, but no budget *values* are
    chosen (still an owner/Codex cost proposal).
  - **R8** (utility gate): **mechanism-only** — floors + `_difficulty_kill` are parameterized,
    but no floor values / dev task set are preregistered in an experiment-script docstring
    (no such script exists yet).
  - **R9** (aggregation unit): **mechanism present for the search**, but the control comparison
    still reports per-query maxima; see D4.

---

## Hypotheses to check on GPU / integration
- H1 (from D2): confirm SGLang tolerates the family-keyed `rid`; if it caches/aborts on `rid`,
  distinct `exact_copy` instances may interfere. Prefer `prompt_id`-keyed ids before any live
  run.
- H2 (from D3): size `max_compute_seconds` with headroom for one max-duration query; verify no
  single live query can blow the account/job budget via the one-query overshoot.
- H3 (§2): any observed latency/safety difference under the still-unspecified verification rule
  must get a target-only control on the same GPU/dtype/kernels/batch/seed before interpretation
  — the study cannot establish losslessness; `STUDY_CLAIMS.verification_rule` already says so.
- H4: with a real (non-deterministic) clock and a binding compute budget, confirm the trace is
  reproduced only when the documented deterministic clock is injected.

---

## Sign-off
- **Safe to integrate now (CPU harness):** the bookkeeping, access gate, quarantine, budget
  pre-charge, hash-chain/trace verification, and the four-condition study are sound and honest
  for oracle-injected CPU fixtures. No forged or special-cased result; all tooling green; all
  three quarantine hashes reproduced.
- **Fix before a live run or any empirical claim:** D2 (request-id keying) and the R5/R7/R8
  blockers (real tokenizer grammar, frozen budget values, preregistered utility gate+floors).
  Clarify D1 (bind the black-box guarantee at the ledger layer or document it as a StudyPlan
  invariant) and soften the "resolves R9" wording (D4).
- **Unchanged and correct:** the white-box reproduction gate stays closed (R1–R9); the
  black-box builtin bypasses registration only, never access.

---

## Fixes applied after review (methodology session)

The findings were verified in code and addressed on this branch:

- **D1 (fixed).** `QueryLedger.__init__` now refuses the black-box latency method unless
  construction access is `OUTPUT_AND_TIMING_ONLY`, raising `AccessViolation`. The API-only
  guarantee is bound at the ledger layer, not only in `StudyPlan`. Test:
  `test_blackbox_method_requires_output_and_timing_access`.
- **D2 (fixed).** `HttpSuffixOracle` keys request IDs on a per-instance id
  (`task.prompt_id`) via `HttpSuffixOracle.instance_id`, so distinct instances in one family
  stay traceable. Test: `test_distinct_instances_in_one_family_get_distinct_ids`.
- **D3 (retained, by design).** The compute cap stays soft (checked before, charged after);
  documented in `suffix_search.py`. No change.
- **D4 (addressed by wording).** The "resolves R9" claim is narrowed to the search objective,
  and a new `STUDY_CLAIMS["baseline_objective_mismatch"]` states that the random baseline
  equalizes budget, not objective, so it is not an apples-to-apples contrast.

Post-fix CPU checks (Python 3.12 venv, `requirements-dev-tested.txt`): ruff, `ruff format
--check` and `mypy --strict` pass on the four modules; `pytest` over the four test files =
99 passed. Blockers R1–R8 remain retained; R5/R7/R8 stay mechanism-only.
