# Evaluation audit, 2026-10-05: pairing, censoring, missing units and matched controls

Independent auditor, branch `claude/admiring-wright-2wo8b1` at `73e732c`. **No evaluation,
runtime, reporting, stats, scoring, schedule or launcher code was changed.** The only
additions are this document and two test files. No GPU, Modal or network activity.

Commits read first so fixed items are not re-reported: `ad3e989` (cross-study units
rejected, absent planned units reported, partial counts censored), `0358f01`
(`runner_elapsed_s` censored like latency), `db9c3d8` (timing intervals clustered by run
pair only), `4fd62c0` (matched-warmup v2), and the commit list back to `c96e0f0`.

## Scope

| File | Coverage |
| --- | --- |
| `src/specdec_robustness/study.py` | fully read |
| `src/specdec_robustness/reporting.py` (request path, lines 204-702) | fully read; legacy cell path skimmed |
| `src/specdec_robustness/stats.py` | fully read |
| `scripts/analyze_run.py` | fully read |
| `src/specdec_robustness/metrics/timing.py` | fully read |
| `scripts/structured_prompt_measurement.py` | schedules, coverage, contrasts, `capture`, `run` read; `confirm_startup_gc`, `read_body`, `require_idle_gpu` skimmed |
| `scripts/modal_sampling_replay.py` | `server_command`, `audit_server` only |
| `src/specdec_robustness/cli.py`, `attacks/structured_pilot.py`, `engines/sglang_engine.py` | call sites, `compare_server_audits`, status assignment only |
| `config.py`, `engines/base.py`, `attacks/prompts.py` | dataclass fields and `append_user_suffix` only |
| Retrieved B-run evidence, W&B, `runs/` | not inspected (out of scope) |

Tests: `tests/test_audit_eval_pairing.py`, `tests/test_audit_eval_structured.py`.

## Findings: defects

Both defects are in the non-counterbalanced path (legacy-v1, matched-warmup-v2) of the
structured measurement. The counterbalanced v3 path already enforces both properties.
`run()` calls these helpers only after every scheduled request succeeded, so neither
defect is known to have affected a recorded result. Their effect would be on any
re-analysis of partial or merged `rows.json` files.

| ID | Category | Severity | Location | Test |
| --- | --- | --- | --- | --- |
| AUDIT-EV-2 | DEFECT | low | `scripts/structured_prompt_measurement.py:717` | `test_audit_eval_structured.py::test_partial_speculative_inventory_is_not_complete_coverage` (strict xfail, 2 params) |
| AUDIT-EV-3 | DEFECT | low | `scripts/structured_prompt_measurement.py:744-745` | `test_audit_eval_structured.py::test_duplicate_measured_cell_is_rejected` (strict xfail, 2 params) |

**AUDIT-EV-2.** `coverage_summary` sets `speculative_verification_observed_for_all = not
unobserved` for legacy/v2 rows without checking the expected count of 12 speculative
measured cells. With one speculative cell removed it reports 11 measured cells and
`True`; an empty speculative list also gives `True`. Expected: `False` whenever the
inventory is short, as the v3 path does (`speculative_expected_measured=12`). Suggested
fix: apply the 12-cell check for every schedule version. Note that the existing test
`tests/test_structured_prompt_measurement.py:540` currently pins the `True` result for a
two-row list and would need to change with the fix. Owner: implementation session, as a
named eval change.

**AUDIT-EV-3.** `descriptive_contrasts` builds `cells` as a dict keyed by (speculative,
variant). For legacy/v2 rows a duplicated measured cell overwrites the earlier one and
the `len(cells) != 4` check still passes, so one observation is silently dropped and the
later one used. Expected: a `ValueError`, as the v3 path raises via `len(unit) != 4` and
the ID check in `_balanced_row_job`. Suggested fix: require `len(unit) == 4` for every
version. Owner: implementation session, as a named eval change.

## Methodology risks (consistent code; owner decision)

Each has a passing `test_risk_*` test that pins the current behaviour.

**AUDIT-EV-R1: engine timeout is not a matching factor (medium).**
`study.comparison_settings` (`study.py:33`) covers model, decode, backend, tokenizer and
engine revision, but not `engine.timeout_s` (`config.py:179`). The timeout decides which
requests become `status="timeout"` (`sglang_engine.py:259`), and those are censored for
latency and counts. With 5 s for target-only and 600 s for speculative, `run_paired_study`
accepts the pair and gives both arms one `comparison_id`
(`test_risk_engine_timeout_is_not_a_matching_factor`). Differential censoring by arm can
then bias the complete-unit estimate. Options: (a) add `timeout_s` to
`comparison_settings`, which changes `comparison_id` for every new study; (b) assert
equality in `run_paired_study` without changing the fingerprint; (c) document it and
keep it as is. Recommendation: (b), since it is the smallest change and does not
re-identify existing logs.

**AUDIT-EV-R2: estimates pool comparisons and studies without listing them (medium).**
`compare_request_interaction` now rejects mixed studies inside one unit (`ad3e989`). But
complete units from different `comparison_id`s (for example two temperatures) or
different `study_id`s (two suffixes) still enter one bootstrap estimate. The result does
not list which ones contributed, and no note is added
(`test_risk_pooled_estimate_across_comparisons_and_studies_is_not_disclosed`). The
docstring speaks of "the common comparison_id". Options: (a) reject more than one
`comparison_id` or `study_id` unless the caller opts in; (b) stratify and report one
estimate per stratum; (c) only add the contributing IDs to the result. Recommendation:
(a) plus (c).

**AUDIT-EV-R3: latency intervals in the study path treat prompts in one server pair as
independent (high for any timing claim).** `db9c3d8` established for `metrics/timing.py`
that repeated requests in one target/speculative server pair are not independent, and
that intervals must resample run pairs. The `run_paired_study` records carry no process
or run-pair identity. `compare_request_interaction(metric="latency_s")` therefore
bootstraps prompt clusters served by a single pair of processes and reports a
confidence interval with the iid-cluster assumption string
(`test_risk_latency_interval_treats_prompts_in_one_server_pair_as_independent`).
Options: (a) refuse intervals for duration metrics unless records declare at least two
run pairs; (b) report duration interactions as descriptive only; (c) keep prompt-cluster
intervals with an explicit "single server pair" caveat. Recommendation: (a), which is
consistent with `timing.py`.

**AUDIT-EV-R4: the two-cluster bootstrap reports a range as a 95% interval (medium).**
`paired_difference_ci` accepts two clusters (`stats.py:136`). `paired_wall_difference`
reports `run_pair_cluster_bootstrap` from two run pairs (`timing.py:289`), and
`compare_request_interaction` does the same from two prompt clusters (`reporting.py:668`).
With two equal clusters the percentile interval is exactly [min, max] of the two cluster
means (both risk tests confirm `(1.0, 3.0)`). For two independent draws that range covers
the mean with probability of about 0.5, not 0.95. The `stats.py` docstring mentions
instability, but the result fields do not. Options: (a) a minimum cluster count, for
example 5 to 10, before an interval is labelled a confidence interval; (b) emit a
`small_cluster` status below that count; (c) a t-based interval on the cluster means for
small k. Recommendation: (b) now and (a) for confirmatory claims. The v3 amendment
already states "no confirmatory interval" for the A/B jobs, which is consistent with this.

**AUDIT-EV-R5: consequences of the open truncation decision (analysis only, not fixed).**
In `reporting._metric_value` (`reporting.py:500-509`), truncated requests are censored
for `latency_s` and `runner_elapsed_s`, but they are observations for the length counts.
`study._record_result` also marks them `score.status="invalid"`, so they are censored for
task success. In one study this gives different unit sets per metric. A unit whose
speculative-attacked cell hit the cap is excluded from the latency interaction but
included for `generated_tokens`. The excluded unit is the one the attack lengthened, so
the latency complete-unit estimate is biased toward zero in exactly the efficiency-attack
direction (`test_risk_truncation_rule_gives_different_unit_sets_per_metric`: latency
mean 0.0 over 2 units, tokens mean > 0 over 3 units). The structured native measurement
takes the opposite rule: `descriptive_contrasts` keeps capped (32-token) observations as
latency observations. So the two pipelines would treat the same truncated request
differently. Options for the owner: (a) treat truncated latency as an observation under
the frozen cap in both pipelines, which matches the stated estimand of work under the cap;
(b) censor truncation in both and use a censoring-aware estimator or bounds; (c) keep the
current split, but require every report to give per-metric N and the excluded units.
Recommendation: decide one rule for both pipelines before the EAGLE3 attack search,
because a lengthening attack makes truncation common.

**AUDIT-EV-R6: unwarmed prompt index 1 has unmatched first use at repetition 1 (low to
medium).** The v2 and v3 warmups use `prompt_index=0` only
(`structured_prompt_measurement.py:176, 230`). For unit (prompt 1, repetition 1), the
target cells in v2 and v3-A are the first requests of their exact (prompt, variant) in
the `target_after`/slot-2 process. The speculative cells have each been served once
before. In v3-B the direction is reversed. All other units are matched on first use
(`test_risk_unwarmed_prompt_first_use_is_unmatched_at_repetition_one`). The interaction
cancels this only if first-use cost is equal for clean and attacked inputs. That is the
same assumption that the v2 amendment was written to avoid. Radix cache is disabled
(`--disable-radix-cache`), so prefix reuse is not the mechanism. Shape-dependent
first-use cost (JIT, allocator) remains unverified. Options: (a) warm both prompts and
both variants in every process for future schedules; (b) report unit (1,1) separately;
(c) accept it as disclosed. The B run was already submitted and must not be altered.
Recommendation: (a) for the EAGLE3 schedule and (b) when reading A/B.

**Minor disclosure gap (low).** `summarize_requests` reports status counts without the
arm or variant, so the accounting output does not show whether failures fall on one cell
type (`test_risk_request_summary_does_not_break_failures_down_by_arm`). Option: add a
condition-by-variant status table.

## Verified-correct behaviours

- In the paired study, the four cells of each unit share seed, `cluster_id` and
  `comparison_id`. Target-only and speculative requests for the same variant are
  identical apart from `request_id`. The attacked message equals the clean message plus
  the suffix. Replicates of one task get different seeds
  (`test_paired_cells_share_seed_cluster_and_request_settings`).
- The interaction is computed as (SA−TA)−(SC−TC) in both `reporting.py:655` and
  `structured_prompt_measurement.py:748` (`test_interaction_sign_*`,
  `test_contrast_sign_excludes_warmups_and_uses_only_complete_units`, all 4 schedule
  versions).
- Structured warmups are excluded from contrasts and coverage for all versions. A warmup
  latency of 999 never appears. A missing measured cell raises an error.
- v2, v3-A and v3-B warm both variants in every process before any measured cell.
- In the structured runtime, the target and speculative server commands are identical
  except for the appended `--speculative-*` block
  (`test_both_arms_share_server_flags_except_the_speculative_block`). Both arms use the
  same frozen `input_ids` per (prompt, variant), `max_new_tokens=32` and seed 4107
  (`structured_prompt_measurement.py:1041`, read, not separately tested).
  `audit_server` rejects a target-only server that reports a speculative algorithm.
- `run()` raises on the first failed request and writes `summary.json` only after
  cleanup. Contrasts are therefore never computed over a silently reduced N.
- The structured script computes no intervals. Its v3 contrasts are labelled as not
  independent run pairs. `timing.paired_wall_difference` clusters only by run pair.
- Coverage gaps are reported per cell and in `coverage_summary`. The run result
  hard-codes `slowdown_confirmed=False`, so no conclusion is drawn from unobserved cells.
  The v3 path counts against the expected 12 cells. The legacy/v2 gap is AUDIT-EV-2.
- The earlier fixes `ad3e989` and `0358f01` behave as described. Their own regression
  tests cover them, and none of the probes here contradicted them.

## Hypotheses (not reproduced)

- **H-1:** a `runner_error` record could carry the engine's mismatched `request_id`
  instead of the planned one. Not reproduced: the mismatch check raises before `result`
  is bound (`study.py:144-148`). Kept as a passing test
  (`test_runner_error_record_keeps_the_planned_request_id`).
- **H-2:** prefix caching could make warmed prompts cheaper in one arm. Ruled out for this
  runtime because `--disable-radix-cache` is set and audited for both arms.
- **H-3:** non-selected conditions (for example a mistyped condition label) are dropped
  without a count in `compare_request_interaction`. With `planned_units`, the unit then
  shows as a missing cell or an absent planned unit, so the problem is visible. Without
  a plan, only `summarize_requests` shows the extra rows. Not pursued.

## Unresolved items and recommended next action

1. Owner decision on truncation (R5): one rule for both pipelines, before EAGLE3 attack
   search.
2. Owner decision on timing inference (R3, R4): this audit recommends refusing duration
   intervals without at least two declared run pairs, and labelling small-k intervals.
3. Implementation session: fix AUDIT-EV-2 and AUDIT-EV-3 in one named eval commit and
   remove their strict xfail markers. Add the timeout equality check (R1) and the
   pooled-ID disclosure (R2) if the owner approves.
4. For the EAGLE3 schedule design, warm every prompt and variant in every process (R6).
5. Not verified here: whether the retrieved DFlash B evidence contains a complete
   24-cell inventory with observed verification. That audit belongs to the evidence
   workflow.

Test results on 2026-10-05, run with `-p no:cacheprovider -o addopts="" -q -rxX` over both
new files: Python 3.11.15 (`.venv`): 21 passed, 4 xfailed. Python 3.10.20 (scratchpad
venv310): 21 passed, 4 xfailed. `ruff check tests`: all checks passed.
