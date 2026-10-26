# tests/

Run `uv run pytest` from the repository root. That is the same command CI
runs, with `testpaths = ["tests"]` and `addopts = "-q"` from
`[tool.pytest.ini_options]` in `pyproject.toml`.

## How the suites are organised

Tests mirror the package they cover. The folders for the current work:

- `attacks/<line>/`: one per attack line, matching
  `src/specdec_robustness/attacks/`
- `inference/`: the SpecForge / SGLang command builders
- `studies/ssd_borderline/`: the borderline-behaviour study

The other folders (`core/`, `eagle3/`, `runtime/`, `sampling/`, `structured/`,
`prototype/`, `reporting/`) test the earlier DFlash-era layer and are kept with
it. Shared fakes are in `_fakes.py`, shared fixtures in `fixtures/`, and hooks in
the root `conftest.py` plus a per-area `conftest.py` where an area needs one
(`studies/ssd_borderline/`, `attacks/ssd_drafter_steering/`,
`attacks/ssd_adaptive/`).

`attacks/<line>/`, `inference/` and `studies/` are packages with an empty
`__init__.py`. The other areas are not: they rely on the `pythonpath` entries
in `[tool.pytest.ini_options]`, so their test file basenames have to stay
unique across the whole suite.

## What CI does and does not run

CI runs four steps: `ruff check`, `ruff format --check`, `mypy` and `pytest`.
Two consequences are easy to miss.

`pytest` collects from `tests` only. There is a second body of tests under
`cluster/` — `cluster/armc/test_*.py` for the untrusted-drafter attack core and
`cluster/patches/*/test_*.py` for the vendored sglang patches — which sit beside
the code they exercise rather than here. **CI does not run them.** Point pytest
at that path explicitly to run them, and note that several, such as
`cluster/armc/test_ssd_surrogate.py`, skip themselves when torch is absent;
`scripts/modal_ssd_attack_tests.py` exists to run those on Modal, CPU only.

`mypy --strict` checks `src/specdec_robustness`, `scripts` and `cluster`, as
`files` in `[tool.mypy]` lists. **Test modules are not type-checked anywhere in
this project**, because `files` deliberately omits `tests/`. The `cluster` entry
would otherwise make the suites under `cluster/` the only type-checked tests in
the repository, so the `exclude` pattern there drops them too. The code they
test stays in scope.

## What a passing run does and does not establish

Everything here runs on CPU, with no GPU, no network and no spend. A passing
CPU test says the arithmetic, the schema or the command string is what the
design says it is. It makes no claim about GPU or native serving behaviour, and
no attack result follows from it.

Some tests read local run evidence under `runs/`, which is gitignored, and skip
themselves when it is absent.
