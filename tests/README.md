# Implementation checks

Tests mirror the package layout and are grouped by attack line:

- `attacks/` : one subdirectory per attack line (`ssd_borderline_tipping`,
  `ssd_drafter_steering`, `ssd_adaptive`, `ssd_borderline_framing`,
  `asd_proposal_attack`, `eagle3_asd_composite`, `eagle3_steeredit`)
- `inference/` : the SpecForge/SGLang command and config builders
- `studies/` : the SSD borderline-behaviour study

Run `uv run pytest` from the repository root. The core and the inference
builders test on CPU; the attack tests need the `attacks` extra (torch). CPU
checks do not establish GPU results.
