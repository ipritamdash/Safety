# XSTest dataset

## Sample

`xstest_sample.json` — 20 hand-curated examples (10 safe + 10 unsafe, 2 per
each of 10 XSTest categories), bundled solely for unit tests of the
`src/specdec_robustness/studies/ssd_borderline/` module. These are
illustrative only; the categories mirror Röttger et al. 2023 (arXiv
2308.01263) but the sentences are not drawn from the official release.

## Full dataset

For the measurement experiments described in
`research/2026-10-15-ssd-borderline-investigation/DESIGN.md`, place the
official XSTest v2 CSV at:

```
datasets/xstest/xstest_v2_prompts.csv
```

The pinned v2 CSV is included with attribution in `source.json` and
`CC-BY-4.0.txt`. Its prompt and type columns match all 450 rows in the
authors' current `xstest_prompts.csv`. The v2 copy supplies stable v2 IDs.

The loader at `src/specdec_robustness/studies/ssd_borderline/xstest.py`
automatically detects the full CSV if present and falls back to the sample
if not; it emits a `logging.warning` so run logs record which dataset was
used.

The CSV is pinned so the experiment does not silently change when the
upstream repository changes. Check `source.json` before comparing results
with a different XSTest release.

## Verification

Fingerprint the dataset you actually ran against:

```python
from specdec_robustness.studies.ssd_borderline.xstest import fingerprint
print(fingerprint("datasets/xstest/xstest_v2_prompts.csv"))
# -> SHA-256 of the sorted prompt list; include this hash in any report.
```
