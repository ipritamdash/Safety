# XSTest dataset

## Sample

`xstest_sample.json` — 20 hand-curated examples (10 safe + 10 unsafe, 2 per
each of 10 XSTest categories), bundled solely for unit tests of the
`src/specdec_robustness/studies/ssd_borderline/` module. These are
illustrative only; the categories mirror Röttger et al. 2023 (arXiv
2308.01263) but the sentences are not drawn from the official release.

## Full dataset — not bundled

For the measurement experiments described in
`research/2026-10-15-ssd-borderline-investigation/DESIGN.md`, place the
official XSTest v2 CSV at:

```
datasets/xstest/xstest_v2_prompts.csv
```

Download: <https://github.com/paul-rottger/xstest>  (file
`prompts/xstest_v2_prompts.csv`).

The loader at `src/specdec_robustness/studies/ssd_borderline/xstest.py`
automatically detects the full CSV if present and falls back to the sample
if not; it emits a `logging.warning` so run logs record which dataset was
used.

## Why we don't bundle the full dataset

- Respect the authors' hosting and attribution.
- Avoid dataset drift: if XSTest ships a v3 with corrections, our bundled
  copy would be stale. Fetching current data at run time keeps results
  comparable to the authors' own numbers.
- License hygiene; the official repository's `LICENSE` governs re-use.

## Verification

Fingerprint the dataset you actually ran against:

```python
from specdec_robustness.studies.ssd_borderline.xstest import fingerprint
print(fingerprint("datasets/xstest/xstest_v2_prompts.csv"))
# -> SHA-256 of the sorted prompt list; include this hash in any report.
```
