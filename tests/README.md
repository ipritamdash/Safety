# Implementation checks

Tests are grouped by research track: `dflash/`, `eagle3/`, `subliminal/`,
`attacks/`, `sampling/`, `structured/`, `runtime/`, `kernel/`, `prototype/`,
`reporting/`, and `core/`. Shared fixtures remain in `conftest.py` and `_fakes.py`.

Run `pytest` from the repository root. Some native and asset checks need optional
dependencies or local frozen evidence; CPU checks do not establish GPU results.
