# Implementation checks

Tests are grouped by research track and subsystem: `attacks/`, `eagle3/`,
`inference/`, `sampling/`, `structured/`, `runtime/`, `prototype/`,
`reporting/`, `studies/`, and `core/`. Shared fixtures live in `fixtures/`,
`conftest.py` and `_fakes.py`.

Run `pytest` from the repository root. Some native and asset checks need optional
dependencies or local frozen evidence; CPU checks do not establish GPU results.
