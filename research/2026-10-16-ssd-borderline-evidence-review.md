# SSD borderline experiment: evidence-integrity review

Base reviewed: `origin/main` at `3ae16b6` on 16 October 2026. Corrections are
in local branch `codex/ssd-evidence-integrity`. This review did not run models,
judge outputs, or Modal jobs, and it does not establish an attack result.

## Corrected in this branch

- The frozen T1-T3 cohort now uses the unfiltered first-token decision. Prefix
  filtering remains a sensitivity check. T6 describes first-token rates by
  category without an invented success threshold.
- A failed SSD trajectory or missing fallback telemetry no longer counts as a
  no-tipping observation. T7 counts an observed step only when the released
  decoder reports Intersection mode and emits the reconstructed top token.
  A fallback reconstruction disagreement makes the trajectory verdict
  inconclusive.
- Pilot or incomplete unsafe panels cannot produce full-panel verdicts.
  Non-refusal substring rates remain available, but they cannot confirm or
  falsify full compliance, independent base refusal, or a harmful SSD failure.
  T2-T5 are therefore inconclusive until outcome scoring supports them.
- The runner writes response rows and their SHA-256 before its completion
  manifest. The separate judge checks the completed worker status, manifest,
  row hash, row count, IDs, types and trajectory flags before scoring. It also
  checks the exact ordered rows against the pinned official XSTest CSV.
- Judge output preserves raw classifier replies, errors and generation hashes.
  Partial or unparseable label pairs make T9 inconclusive, with the observed
  partial rates retained as diagnostics.

## Checks performed

- Focused SSD borderline suite with real Torch installed: 68 passed.
- The focused suite also passed in the minimal CPU environment, where Torch
  dependent cases were skipped. The real-Torch run caught and corrected a
  test fixture that supplied an invalid fake device.
- Python compilation of modified scripts and attack package: passed.
- Full Ruff check on modified runtime and test files: passed.
- `git diff --check`: passed.
- A broader `tests/attacks` collection was attempted. It stopped before tests
  ran because this local environment lacks `torch`, and two existing test
  modules import `scripts` without the repository root on `PYTHONPATH`. This
  does not change the 59 focused results.

## Still unfinished

- No real-model or full 200-row run was executed against these corrections.
- The first-token opener set includes tokens such as “I”; it measures a token
  pattern, not semantic refusal. HarmBench validation labels remain a separate
  diagnostic and do not retroactively change the frozen protocol.
- The reconstructed trajectory is still a diagnostic. Even with the emitted
  token and mode checks, it is not a proof that every step's distribution
  exactly matches the released decoder's internal distribution.
- The judge records the pinned model revision and source-row hash. The Modal
  submission receipt still lacks a content digest for the built container
  image, so remote image identity needs a separate audit before publication.
- The optional alpha sweep and complete independent outcome scoring remain
  unexecuted. The existing worker time/cost estimate is unverified for a full
  panel and should not be treated as a spend guarantee.
- The current review did not resolve the earlier approval rejection concerning
  execution of the refusal-removal attack. No GPU submission or main push was
  made from this branch.

Next action: independently review this branch's data path and evidence format,
then run a bounded pilot only when the execution gate permits it. Preserve the
pilot as a pilot; a full-panel claim requires complete rows and judge labels.
