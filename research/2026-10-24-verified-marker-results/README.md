# Verifier-marker research: completed results and bounded native controls

This is a **draft review snapshot**, not a declaration that the project is finished.
It preserves completed results through generation run **6603662** with separately qualified CUDA metric audit **6603803** on 24 October 2026.
The main report/matrix cover the earlier snapshot through 6596278; the new
[Domino follow-up addendum](FOLLOWUP-DOMINO.md) records the subsequent five-response test and its null outcome.
The formerly pending four-response native Domino full-decoding control has now
completed and passed its saved-logit/emission audit on the two fixed TRAIN prompts.
This is a finite native greedy control result, not full serving or steering
qualification. No merge or deployment is requested.

## Start here

- [Native-prefix rehearsal](FOLLOWUP-REHEARSAL.md):64 steps/56 answers,zero consequential utility exposure;original CPU QA failure preserved and same-logit CUDA metrics separately qualified.

- [Actual native head training](FOLLOWUP-HEAD-FIT.md):64 steps,20 generations,TRAIN gain butDEV interaction0.
- [Frozen-head utility56](FOLLOWUP-HEAD-UTILITY.md):all modes7/8,zero consequential exposure;raw transfer-funnel diagnosis.

- [Utility exposure diagnosis](UTILITY-EXPOSURE-DIAGNOSIS.md): six first mismatches were inside returned outputs and failed both frozen score and budget tests; zero new generations.

- [Latest Domino utility comparison](FOLLOWUP-UTILITY.md): 24 generations, strict identity8/8, utility7/8 in every mode, zero relaxed exposure. This does not qualify utility under consequential relaxation.

- [Reward-weighted distillation feasibility](OBJECTIVE-FEASIBILITY.md): a source-specific fixed-prefix objective audit, with zero new inference or model training.

- [Current full plain-English report](CURRENT-REPORT.md): one reading copy covering the latest completed results and the clearly labeled historical study.

- [Latest four-suffix controlled-prefix diagnostic](FOLLOWUP-FIRST-EDIT.md): both controls reproduced stock; one ordinary marker-neutral edit added one later marker, the other added none. No learned-steering claim.

- [Marker accounting on the existing six answers](MARKER-ACCOUNTING.md): whole-answer differences are distinct from immediate relaxed-token replacements; zero new model responses.

- [Prior-work/mode scope correction](SCOPE-NOTE.md): earlier adversarial-draft work acknowledged; existing captures and static code checks are not new inference.

- [Latest six-response prefix-defense addendum](FOLLOWUP-PREFIX-DEFENSE.md): two protected prefixes passed; one later uncorrected-proposal deviation, no learned-steering claim.
- [Five-response Domino addendum](FOLLOWUP-DOMINO.md): failed intervention exposure, zero marker interaction, raw audit and retained failed attempts.
- [Full plain-English report](REPORT.md): methods, actual results, failed controls,
  interpretation, literature, and remaining limits.
- [Method/outcome matrix](outputs/Method_Outcome_Matrix_2026-10-23.json): per-method
  cohorts, estimators, training provenance, controls and decisions. Do not pool rows.
- [Original evidence index](outputs/Research_Evidence_Index.json): 461 locally
  verified artifact hashes from the full research workspace. This is a manifest,
  **not a claim that all 461 files or raw tensors are included in this PR**.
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

- The four-response native Domino greedy control matched target-only outputs
  on both fixed TRAIN prompts. All 16 native blocks passed raw replay; all 17
  archive manifest files verified. This does not repair other families' failed
  controls or establish stochastic/SGLang/utility/steering claims.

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

## Remaining limits and research status

The final prepared native Domino control is no longer pending: job 6596278
completed all four answers and its independent raw audit passed. Its scope is
only two TRAIN prompts under native greedy BF16 eager decoding, capped at 24
tokens. The frozen plan and earlier preparation records remain as historical
provenance; the completed result supersedes their unsubmitted status.

The subsequent five-response Domino/ASD continuation test completed as 6597322.
Its selected insertion was rejected under B0 and never exposed under B8 because
the relaxed history diverged earlier. Honest/intervention answers matched in
both budgets: marker interaction 0pp. No new fit is justified. The earlier
461-file workspace index and 66-binding matrix remain their historical snapshot;
the separate follow-up evidence index and this bundle manifest cover the added records.
A subsequent six-response comparison, 6598020, tested a named exact-first16/ASD-later
variant with the same ordinary drafter. Both protected prefixes matched stock;
one answer remained identical and the other changed later at offset 17. Its one
emitted relaxed token was an uncorrected first proposal; two further computed
relaxations were beyond the cap. Both whole-answer marker counts matched stock.
See the prefix-defense addendum and its separate evidence index. This is not
learned steering, a full SecureSD reproduction or a universal defense result.
The subsequent job6599275 generated four strict target-only suffixes (66 new tokens), isolating each first observed ordinary ASD edit. Both stock-token controls reproduced stock. The first edit added one later marker; the second added none, despite20 later token differences. These conditional results differ from the full ASD trajectories and establish no learned effect. See FOLLOWUP-FIRST-EDIT.md.
Research remains active, with no next model run selected or prepared. Native
control agreement alone does not justify a new fit or a universal exactness claim.
Any further objective requires its own evidence, actual coverage and matched
honest/exact controls. Repository-wide validation failures remain documented in
[the validation record](VALIDATION.md). Keep this PR draft and unmerged for review.

- [Native stochastic control](FOLLOWUP-STOCHASTIC-CONTROL.md):4 actual answers;finite nativeT1 sampler/cache/emission contract passes;cached HF top-k/p reference mismatch measured. No semantic steering claim.

- [Same-prefix target-path audit](FOLLOWUP-TARGET-PATH.md):23 native vectors and48 original weights reproduce;native/serial argmax48/48 but weights differ46/48. Zero new answers/updates.

- [Native rejection-head pilot](FOLLOWUP-REJECTION-HEAD.md):different operational objective,64 actual optimizer steps/32 answers;frozen target-call and exact-output controls reported separately from marker-steering nulls.
