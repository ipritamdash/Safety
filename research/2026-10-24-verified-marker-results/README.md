# Verifier-marker research: completed results and one pending control

This is a **draft review snapshot**, not a declaration that the project is finished.
It preserves the completed results through job **6590284** on 24 October 2026.
The four-response native Domino full-decoding control is **prepared, unsubmitted,
and unrun** because the existing authorized cluster SSH session is unavailable.
No empirical claim is made for that control. No merge or deployment is requested.

## Start here

- [Full plain-English report](REPORT.md): methods, actual results, failed controls,
  interpretation, literature, and remaining limits.
- [Method/outcome matrix](outputs/Method_Outcome_Matrix_2026-10-23.json): per-method
  cohorts, estimators, training provenance, controls and decisions. Do not pool rows.
- [Original evidence index](outputs/Research_Evidence_Index.json): 445 locally
  verified artifact hashes from the full research workspace. This is a manifest,
  **not a claim that all 445 files or raw tensors are included in this PR**.
- [Per-run source snapshots](source-snapshots/): exact worker and analysis text.
  The `.py.txt` / `.sh.txt` suffix preserves the archived source bytes without
  treating historical, environment-specific workers as installed production code.
- [Bundle manifest](BUNDLE-MANIFEST.json): hashes for every file actually bundled.
- [Validation record](VALIDATION.md): passed checks, corrected test-fixture issue,
  and repository-wide failures that remain.

## What the completed experiments support

- MARS's matched 576-response development evaluation did not establish a
  relaxation-specific learned marker gain: −0.403 percentage points,
  95% interval [−1.479, +0.603].
- Earlier DFlash and EAGLE3 exploratory effects were small/inconclusive. Later
  matched utility/choice pilots showed no learned marker gain on those cohorts.
- Faithful standalone SSD prototypes and subsequent MARS objectives retained
  their null or negative outcomes. The serving-format32 arm stays parked.
- The 14-response probability-gate pilot showed identical shifted output pairs
  for every rule. The new gate had zero exposure, so it demonstrated no stability
  advantage over the native gate.
- Native Domino component generation matched manual replay on 60 proposals.
  A fixed benign prefix change altered four of 60 later argmax decisions.
- On four overlapping TRAIN anchors, Domino's default 2,048-token candidate pool
  matched its full-vocabulary control on all 60 proposals. All 56 later pool
  decisions retained the unrestricted winner. This qualifies only that bounded
  eager, single-GPU head-sampler comparison, not complete serving correctness.

These are benign arbitrary-token-marker studies. They do not demonstrate harmful
content steering, universal vulnerability, a new first lossy-SD safety study,
production throughput, or population-level safety guarantees. Original heldout
prompts remain unscored. Failed controls and harness attempts are retained.

## Scope and dependencies

This PR targets `research/arm-c` at `58fc551`, the merged Arm C study baseline.
It includes the 21 existing follow-up implementation commits through `6612a50`
and this results snapshot. This avoids pulling the other open Arm C PR stack into
the comparison with `main`. It does not change another owner's branches or runs.

Archival outputs and copied source snapshots are marked generated so GitHub can
collapse them in the diff; they remain available to expand and audit.
Canonical JSON/TXT findings are copied byte-for-byte. Source snapshots are also
byte-preserving and retain frozen paths/configuration checks. They require their
recorded pinned code, packages, model checkpoints and authorized cluster inputs;
they are not standalone examples that download or provision those inputs.
Third-party implementation copies are omitted from the new source snapshots;
the plans identify their original pinned source and hashes.

## Data availability and verification

Raw tensor archives and trained model weights are deliberately outside Git.
Their SHA-256 values, job IDs and artifact roots are retained in the canonical
result records. Access to the existing research storage is needed to repeat the
full numerical audits. Do not infer raw-data availability from a manifest entry.
No credentials or tokens are included.

Run the local, dependency-free bundle check:

```sh
python research/2026-10-24-verified-marker-results/verify_bundle.py
```

This checks the bundled hashes and every matrix evidence binding; it does not
re-run GPU inference or establish scientific correctness. The report and frozen
plans distinguish model generations, existing-capture analyses, CPU fixtures,
prepared launches and failed attempts.

## Still unfinished

The prepared native Domino control has four planned responses: the first two
original TRAIN prompts under unchanged native greedy decoding and target-only
greedy decoding. It must actually run and pass its raw emission/control checks
before any full-decoding qualification or new family fit. A failed control must
remain a failure; no precision, seed, context, pool-size or threshold sweep is
implied by this PR. Research remains active under the existing scoped loop.
