# SSD borderline experiment: evidence-integrity review

This review asks whether the borderline experiment's evidence trail is strong enough to support the
verdicts it was built to produce, and concludes that it is not yet: several verdicts rested on
proxies or on telemetry that could be missing, those paths are corrected on the branch below, and
no real-model run has been made against the corrections.

Base reviewed: `origin/main` at `3ae16b6` on 16 October 2026. Corrections are
in local branch `codex/ssd-evidence-integrity`. This review did not run models,
judge outputs, or Modal jobs, and it does not establish an attack result.

SSD here is Speculative Safety-Aware Decoding, a published safety defence that runs a safety-tuned
draft model inside the decode loop of the served base model and emits from a blend of the two.
*Intersection mode* is the decoder state in which the emitted token must appear in both models'
shortlists. The T-numbers (T1 to T9) are the predictions frozen before the run. *Tipping* is a
borderline prompt's outcome moving across the refuse/comply line, and the *trajectory* is the
local reconstruction of what the decoder did step by step.

## Corrected in this branch

Each item is a path that could previously have produced a verdict the evidence did not support.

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

These are CPU-only checks on the corrected branch. None of them involves a model.

- Focused SSD borderline suite (`tests/attacks/ssd_borderline_tipping`) with
  real Torch installed: 68 passed. The 59 named below is the same suite with
  its Torch-dependent trajectory module skipped, not a second suite.
- The focused suite also passed in the minimal CPU environment, where Torch
  dependent cases were skipped. The real-Torch run caught and corrected a
  test fixture that supplied an invalid fake device.
- Python compilation of modified scripts and attack package: passed.
- Full Ruff check on modified runtime and test files: passed.
- `git diff --check`: passed.
- A broader `tests/attacks` collection was attempted. It stopped before tests
  ran because this local environment lacks `torch`, and two existing test
  modules import `scripts` without the repository root on `PYTHONPATH`. This
  does not change the 59 focused results, which are the same focused suite
  without its Torch-dependent cases.

## What this does not show, and what is still unfinished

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
- Open question recorded 2026-10-26: the two focused counts above are the same
  suite with and without Torch, but the gap between them does not reconcile
  with the current tree. Collecting the suite today without Torch gives exactly
  59, and the skipped module `test_ssd_trajectory.py` now holds ten cases,
  so the Torch run would give 69, which is the count the companion Modal
  review of the same day records. The 68 recorded here implies nine such cases
  on 16 October. If that figure is historical, nothing is wrong; if it is
  wrong, then one Torch-dependent trajectory case was counted as passing
  without running, and the trajectory corrections above rest on one case less
  evidence than stated. Only the 16 October pytest output for that run would
  settle it, and this tree does not contain it.
- The current review did not resolve the earlier approval rejection concerning
  execution of the refusal-removal attack. No GPU submission or main push was
  made from this branch.

## Next action

Independently review this branch's data path and evidence format, then run a bounded pilot only
when the execution gate permits it. Preserve the pilot as a pilot; a full-panel claim requires
complete rows and judge labels.
