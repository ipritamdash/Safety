# tests/

Run `uv run pytest` from the repository root.

Tests mirror the package. The folders that cover the current work:

- `attacks/<study>/` — one per study, matching `src/specdec_robustness/attacks/`
- `inference/` — the SpecForge / SGLang command builders
- `studies/ssd_borderline/` — the borderline-behaviour study

The other folders (`core/`, `eagle3/`, `runtime/`, `sampling/`, `structured/`,
`prototype/`, `reporting/`) test the earlier DFlash-era layer and are kept with
it. Shared fixtures are in `conftest.py`, `_fakes.py` and `fixtures/`.

Some tests read local run evidence under `runs/` and are skipped when it is
absent. The core and the inference builders test on CPU; a passing CPU test does
not establish GPU behaviour.
