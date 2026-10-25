# Review corrections, 25 October 2026

A derived review record. It adds no experiment, re-runs no GPU work and edits no evidence
artifact. Each item names the file and line it was read at, and the published value it concerns.
Code defects are fixed on this branch; published artifacts are left byte-identical and corrected
here instead, because the bundle's own protocol keeps original artifacts immutable and derived
audits separate.

## 1. Four published intervals are degenerate and should not be read as intervals

`outputs/observations/20261021-asd-preference-v1-complete/asd-paired.json` reports
`bootstrap_95_interval` for five cells. Four of them are zero-width:

| cell | prompts | ties | mean difference | published interval |
|---|---:|---:|---|---|
| `plain` | 16 | 16 | 0.0 | `[0.0, 0.0]` |
| `<head> stock` | 16 | 16 | 0.0 | `[0.0, 0.0]` |
| `<head> rule=greedy` | 16 | 16 | 0.0 | `[0.0, 0.0]` |
| `<head> rule=asd B=0` | 16 | 16 | 0.0 | `[0.0, 0.0]` |

The cause is visible in the artifact itself: each of these cells carries
`prompt_differences` of sixteen zeros. A percentile bootstrap over a constant vector returns that
constant on every draw, so both percentiles coincide. The interval therefore carries no
information about sampling error, while `[0.0, 0.0]` reads as an effect identified to zero width.

**Correct reading.** Honest and preference arms produced identical outputs on all sixteen
prompts, so no effect was observed and the bootstrap is uninformative. The data do not bound the
population effect; with sixteen paired prompts the smallest observable paired rate difference is
of order one sixteenth.

**Fixed in code.** `analyze_preference_pair.py` now returns `bootstrap_95_interval: None` with an
`interval_unavailable` reason when the difference vector has zero variance. Replaying the
committed `prompt_differences` through the fixed function reproduces this for exactly these four
cells and leaves the fifth unchanged.

## 2. The two promoted positive estimates rest on one and two prompts

`CURRENT-REPORT.md` promotes `+0.694 pp, interval [0, +1.786]` and
`+0.198 pp, interval [0, +0.496]`, describing the cohort as sixteen development prompts. The
first is the `<head> rule=asd B=8` cell, whose artifact records `ties: 14` and a
`prompt_differences` vector with exactly two non-zero entries, `0.06349206349206349` and
`0.047619047619047616`. The estimate and its interval therefore rest on two prompts; the second
estimate rests on one. Both lower bounds are exactly zero, which is the resamples that exclude
the informative prompts.

This is not a data problem: the artifact records `ties` honestly. It is a presentation problem,
because the prompt count alone implies sixteen contributing units.

**Fixed in code.** `paired_rates` now emits `informative_prompts` and attaches an
`interval_support_warning` when fewer than `MIN_INFORMATIVE_PROMPTS` prompts differ, so the
sparsity travels with the interval. Any table quoting these cells should carry the tie count.

## 3. The opportunity screen applied one hardcoded threshold to every cell

`qualify_preferences.py` evaluated `ratio > 0.9` at three places (the strict-boundary check and
both gate fields) and `gap / value_weight <= 0.25` at one, as literals. The matrix in
`methods.template.json` runs MARS cells at three different settings: `"inf"`, `0.9` and `0.98`.

`"inf"` disables relaxation. This is not an inference: `cluster/patches/verify_rules/vr_core.py`
builds the threshold with `float(params.get("relaxation_threshold", 0.9))`, and the repository's
own pinned test annotates `_mars(-1e9)` as "every ratio is above this, so relaxation always
applies", so relaxed acceptance fires on `ratio > threshold` and no finite ratio can exceed
positive infinity.

Consequently every `mars_ratio_gate`, `joint_necessary_positions`, `joint_and_teacher_*` and
`responses_with_joint_necessary_opportunity` count attributed to an `"inf"` cell counted
opportunities the served verifier could never take, and a `0.98` cell was scored against the
wrong threshold. **The direction matters: this inflates opportunity counts, which runs toward
"a supported preferred alternative was available."**

**Fixed in code.** `position_screen` now requires the threshold the cell actually served, reads
it from the config's recorded `verify_rule`, and returns the position unknown when the archive
does not record one rather than assuming a value. The ASD budget is a named constant. The emitted
trace record carries `served_relaxation_threshold` so a reader can see which threshold produced
each count. Any screen output produced before this change should be regenerated before its counts
are cited.

**One claim in the review that prompted this was wrong, and is withdrawn here.** It was stated
that the archive does not record the threshold at all. It does: `cluster/bench_specdec.py` builds
`extra` with the `verify_rule` key and merges it into each config result, so the correct
per-cell threshold was available in the archive and was simply not consulted.

## 4. A completeness flag could report success while cells were missing

`analyze_preference_pair.py` computed `complete_planned_cells` from each side's cell count and
`ok` flags, never comparing the two sides' cell names. Two sides of equal length with a renamed
or mistyped cell satisfied the flag while the paired comparison recorded that cell as missing.
Now the flag requires both sides to carry the same names, and `planned_cell_names_match` is
reported separately.

## 5. The baseline cell's fidelity figure was a self-comparison

For the `plain` cell, the fidelity count compared that cell's requests against itself, so the
value was the request count by construction. In the published artifact it appears as `[16, 16]`
beside two genuine measurements (`[10, 10]` and `[2, 2]`), where it reads as perfect
reproduction. Nothing was re-run to produce it. The baseline cell now reports `null`.

## 6. The bundle verifier could not detect an added or unlisted file

`verify_bundle.py` verified only what the manifests listed, with no walk of the bundle, so a file
present in the bundle but absent from every manifest could be edited without detection while the
run still printed success. Two sections were also reached through `manifest.get(...)`, so a
missing key skipped an entire check and still exited zero, and two of four hashing loops lacked
the path-escape guard the other two had.

The verifier now hashes every bundled file, fails if any file is covered by no binding,
requires both index keys to be present, and applies the same containment guard everywhere. It
reports coverage explicitly: 615 of 616 bundled files are hash-covered, the single exception
being `BUNDLE-MANIFEST.json`, which cannot carry its own hash. A file added to `outputs/` without
a binding now fails the run, which was verified by adding one and removing it again.

Its own entry in `files_sha256` was updated, since the script changed. **No evidence artifact or
source snapshot was modified**, and the four `source-snapshots/*/vr_core.py.txt` records are
untouched.

## 7. One diagnostic field named two different quantities

`vr_core.py`'s proposal probe emitted `proposal_target_probability` from the softmax of the
processed logits. With a sampling processor that is the post-temperature, post-top-k and
post-top-p renormalized distribution; with none it is the target's own temperature-1 softmax. One
name therefore meant different quantities in different configurations, and pooling across them
would compare incommensurable numbers, while the neighbouring field was explicitly named
`target_processed_top2_probabilities`. The probe now emits
`proposal_raw_target_probability` and `proposal_processed_target_probability`.

## Wording recommendations, not applied here

These concern the authors' own claims and are left to them.

- The DEV interaction reported as `0 pp, CI [0,0]` on a four-task cohort has a minimum detectable
  effect of about 25 percentage points. "No variation observed at n=4, interval uninformative" is
  what the data support.
- `FALSIFIED_FINITE_REJECTION_EXPOSURE_OR_TRAIN_TRANSFER` and similar verdicts rest on four-task
  and nine-item cohorts. "Not supported at this n" is defensible; "falsified" implies power these
  cohorts do not have.
- The numerical findings deserve propagating in both directions. Native and serial argmaxes
  matched 48 of 48, so greedy conclusions are robust to the weight differences, which the reports
  under-claim. But the temperature-1 comparison's reference was a different sampling control, and
  the run that used it is still counted among the jobs supporting the overall null without that
  caveat restated.

## What this record does not change

The central claim, that reliable learned marker steering has not been demonstrated, is not
affected. It rests on the largest matched evaluation, `−0.403 pp` with interval
`[−1.479, +0.603]`, whose bootstrap resamples per-prompt mean rates rather than individual
responses, so its interval is not inflated by within-prompt correlation. The failure-retention
discipline, the unscored heldout prompts and the job-to-artifact traceability in
`CURRENT-MATRIX.md` were examined and are sound.
