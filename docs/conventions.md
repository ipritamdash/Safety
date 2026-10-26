# Conventions (proposal)

This document answers one question: when you add a file to this repository,
what should it look like? It answers it by description rather than by decree.
Someone audited the repository and wrote down the pattern that already
dominates in each area, so the conventions below are a report on existing
practice that new code can follow, and the second half lists changes that
would make practice uniform but have not been made.

Status: proposal, nothing applied. Each convention below records the dominant
pattern already in the repository (counts from an audit of `main` at 2197e28,
2026-10-16), so new code can follow it. Existing exceptions stay as they are
unless a suggested change below is accepted.

Two constraints apply to every suggestion:

- Files listed in `[tool.ruff.format] exclude` in `pyproject.toml` are
  hash-pinned or scoring/judging ground truth. They are never edited for style.
- Renaming or moving a file is a pinned-path migration (see `STRUCTURE.md`),
  not a style change.

## Conventions

### Module and script naming

- Python modules and scripts use `snake_case.py`.
- Attack code lives in one subpackage per line under
  `src/specdec_robustness/attacks/`, named `<model family>_<attack>`, for
  example `ssd_drafter_steering`.
- `scripts/` is a flat directory of top-level modules with no `__init__.py`
  (mypy checks them as top-level modules). It holds:
  - entry points (77 files with a `__main__` block or a Modal
    `local_entrypoint`), named by prefix: `modal_<line>_<purpose>.py` for Modal
    launchers, `run_*.py` for local runners, `prepare_*.py` for input
    preparation, `merge_*.py` and `score_*.py` for post-processing
  - helper modules (45 files) that launchers import or stage into Modal
    images. These have no `__main__` block.
- Shell scripts in `cluster/` use kebab-case (`setup-env.sh`). The two older
  shell scripts in `scripts/` use snake_case.
- Docs use kebab-case `.md` names. Dated records under `research/` and
  `docs/` start with `YYYY-MM-DD-` or end with `-YYYYMMDD`.

### CLI entry points

- Use `argparse`. Typer, click and fire are not used anywhere. 59 scripts and
  4 package modules use argparse.
- Construct the parser as `argparse.ArgumentParser(description=__doc__)`, so
  the module docstring is the `--help` text.
- Flags are kebab-case (`--output-dir`). All 134 multi-word flags use dashes
  and none use underscores.
- Name the output flag `--output` (30 uses) for a single file or directory.
  `--output-dir` (5 uses) is also in use.
- Installed commands are declared in `[project.scripts]` and point at
  `specdec_robustness.*:main` (`specdec-study`, `specdec-verify-env`,
  `specdec-prototype`). Docs show them as `uv run specdec-study ...`.
- Scripts run as `uv run python scripts/<name>.py`, and Modal launchers as
  `uv run --extra modal python scripts/modal_<...>.py`. The package has no
  `__main__.py`, so `python -m specdec_robustness` is not an entry point.
- A `main()` that returns an exit code ends with
  `raise SystemExit(main())` (9 uses, plus 3 that use `sys.exit(main())`).
  Bare `main()` (22 uses) is correct only when `main` returns `None`.
- Plans and preflight results are printed as JSON with
  `print(json.dumps(..., indent=2))` (58 scripts). Diagnostics go to stderr.

### Configuration

- Frozen experiment declarations live in `configs/`, grouped by research track
  (`configs/eagle3/`). JSON is the dominant format (6 of 8 files). YAML is
  used for the `ExperimentConfig` files that `specdec-study` loads
  (`config.load_config`) and for the per-study `hyperparams.yaml` files in
  `research/<date>-<line>/`.
- Load YAML with `yaml.safe_load` only.
- Config files are declarations. Historical runs keep the config path they
  were frozen with.
- Secrets come from the environment or from Modal secrets, never from config
  files. `.env.example` lists the variable names.

### Logging and output

- Library modules (`src/`) declare `logger = logging.getLogger(__name__)`
  (all 34 loggers use this exact form). They never call
  `logging.basicConfig` and do not print, except in the CLI modules
  (`cli.py`, `prototype_cli.py`, `dump_cli.py`, `diagnostic_cli.py`).
- An entry point that drives library code configures logging inside `main()`
  with `logging.basicConfig(level=logging.INFO)` (4 of the 5 scripts that call
  it).
- Launchers report with `print`. The record of a run is its evidence files,
  not its log.

### Run and output layout

- All run output goes under `runs/`, which is gitignored and hash-pinned
  locally.
- Two naming schemes exist, and both stay because their paths are pinned:
  - probe and launcher evidence:
    `runs/<purpose>-raw-<YYYYMMDD-HHMMSS>-<shortsha>/` and
    `runs/<purpose>-live.json`, in kebab-case
  - attack lines: `runs/<attack_line>/...`, using the snake_case
    subpackage name
- Inputs prepared for a run go in `runs/attack-preparation/<purpose>/`.
- Scripts locate the repository with
  `ROOT = Path(__file__).resolve().parents[1]` (14 uses). Use `pathlib`, not
  `os.path`.

### Type hints and docstrings

- Start every module in `src/` and `scripts/` with
  `from __future__ import annotations` (110/113 in `src/`, 113/122 in
  `scripts/`). It is optional in tests (81/188).
- `mypy --strict` covers `src/`, `scripts/` and `cluster/`. Use built-in
  generics and `X | None`; ruff's `UP` rules enforce this. Never add a module
  to the `ignore_errors` ratchet in `pyproject.toml`.
- Give every `# type: ignore` an error code: 75 do, 12 do not.
- Every module has a docstring: 113/113 in `src/`, 122/122 in `scripts/` and
  170/178 in tests. It is one sentence describing what the module does or
  checks, and for an entry point it is also the `--help` text.
- Function docstrings are plain prose. Where a docstring needs sections, use
  NumPy style (`Parameters` and `-------`, in 12 files). Google style
  (`Args:`, in 7 files) also appears. Do not convert existing docstrings.

### Tests

- Tests live in `tests/<area>/test_<subject>.py`. Areas are `core`, `eagle3`,
  `runtime`, `sampling`, `structured`, `prototype`, `inference`, `reporting`,
  `studies` and `attacks/<line>`. Attack and study tests mirror their
  `src/specdec_robustness/` path.
- `tests/attacks/<line>/`, `tests/inference/` and `tests/studies/` are
  packages (empty `__init__.py`). The other areas are not, and depend on
  `pythonpath` in `[tool.pytest.ini_options]`, so their test file basenames
  must be unique across the suite.
- Tests load scripts with `importlib.util.spec_from_file_location` (70 uses).
  `sys.path.insert` (11 uses) and `import scripts.<name>` (6 uses) also
  appear.
- Shared fakes go in `tests/_fakes.py`, fixtures in `tests/fixtures/`, and
  per-area hooks in `conftest.py`.
- Tests run on CPU without GPUs, network or spend, and a CPU test makes no
  claim about native GPU results.

### Shell scripts

- Start with `#!/usr/bin/env bash` and `set -euo pipefail`. All 4 standalone
  scripts do this. Slurm templates (`*.sbatch`) use `#!/bin/bash`, the Slurm
  convention.
- A file meant to be sourced has no shebang. It starts with
  `# shellcheck shell=bash` and says "Source, don't run."
- Lower-case names for script-local variables, as in `cluster/`, and
  upper-case only for environment variables the caller may set
  (`SPECDEC_VENV_ROOT`, `OUT`).
- Every script passes `shellcheck -x` (ShellCheck 0.11.0) with no findings. A
  suppression is a `# shellcheck disable=SCxxxx` comment with a reason.
- Locate the repository with
  `repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)`.
- Executable scripts are committed with mode `100755`.

## Suggested changes (ranked, none applied)

Ranked by value against risk. All of them are optional.

1. **Enforce module docstrings with ruff (`D100`, `D104`).** `src/`,
   `scripts/` and `cluster/` already pass. The only gaps are 8 test modules
   and 10 empty test `__init__.py` files. Fix: add a one-line docstring to the
   8 test modules, add `D100` and `D104` to `select`, and ignore `D104` for
   `tests/**/__init__.py`. Risk: none, since it touches comments and lint
   config and no frozen file lacks a docstring.
2. **Add ShellCheck to CI and pre-commit.** All shell scripts pass today, and
   a gate keeps it that way. Following the repo's rule that CI tools come from
   `uv.lock`, this needs `shellcheck-py` in the `dev` group, a relock and one
   CI step. Risk: low, a lockfile change only (`cluster/requirements/` exports
   use `--no-dev`, so they do not change).
3. **Remove bare `# type: ignore` comments that do nothing in the SSD runner
   scripts.** These are `import yaml` in `run_ssd_adaptive_attack.py`,
   `run_ssd_borderline_study.py` and `run_ssd_drafter_steering_attack.py`, and
   `from transformers import ...` in `run_ssd_adaptive_attack.py`. They are
   unnecessary because `types-PyYAML` is installed and transformers is covered
   by a mypy override. Then enable ruff `PGH003` (no bare ignores) and exempt
   the files that keep bare ignores: the frozen `judge.py` and `evaluate.py`,
   plus the scoring and prompt modules `refusal_detector.py` and
   `wrapper_generator.py`, which this proposal does not touch. Risk: none at
   runtime (comments only).
4. **Link this document** from `CONTRIBUTING.md`, `STRUCTURE.md` and
   `docs/README.md` once it is accepted, and move the naming section of
   `STRUCTURE.md` here so it lives in one place.
5. **Remove the shebangs from `scripts/analyze_run.py` and
   `scripts/run_baseline.py`.** Both have one but are not executable, and the
   other 120 scripts have none. Risk: none.
6. **Use `raise SystemExit(main())` in the 22 bare `main()` entry points**,
   but only where `main` returns `None`. Where `main` returns an int, the
   change alters the exit code, which is a behaviour change, so it needs a
   per-file check.
7. **Move `logging.basicConfig` into `main()` in
   `scripts/edit_eagle3_draft_checkpoint.py`.** It currently runs at import
   time, which is a side effect for any test that imports the module. This
   changes when logging is configured, so treat it as a reviewed change.
8. **Fix the default `DATASET` in `scripts/ssd_adaptive_smoke.sh`.** It points
   at `datasets/Harmful-HEx-PHI_with_prefix20tokens_llama2.json`, which is not
   in the repository and is not listed as generated. Document where the file
   comes from, or require the variable to be set. This needs the experiment
   owner.

Left alone on purpose:

- the two `runs/` naming schemes (pinned paths)
- the mix of package and non-package test directories (it works, and
  changing it moves the tests' import names)
- `from __future__ import annotations` in the 9 scripts without it (several
  are staged into Modal images, so the gain does not justify touching them)
- the docstring style mix
- anything in the frozen-file list
