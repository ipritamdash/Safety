# Repository cleanup and check status

16 October 2026 · branch `chore/repo-cleanup` (local, not pushed)

This change makes the repository's own checks pass on a fresh clone and moves every developer
workflow onto uv. It does not change any experiment, scoring rule, judge, prompt or recorded
result, and it runs no model or GPU job.

## Result

| Check | `main` before | This branch |
| --- | --- | --- |
| `ruff check .` | failing | clean |
| `ruff format --check .` | not enforced | clean (620 files) |
| `mypy` (strict) | failing (553 errors) | clean (353 files), ratchet below |
| `pytest`, dev tools only (what CI runs) | 233 failed, 257 errors | 4108 passed, 746 skipped, 0 failed |
| `pytest`, dev + `torch` group | — | 4384 passed, 605 skipped, 0 failed |
| CI workflow | installs a `.[dev]` extra; broken once that moved | `uv sync` + `uv run`, locked |

The `main` test numbers (4092 passed, 274 skipped, 233 failed, 257 errors) were measured at the start
of this work on a fresh clone. Every check now leaves the working tree unchanged: no `runs/`
directory is left behind.

## What changed

Each commit is one concern and can be reviewed or reverted on its own.

1. **Lint** (`eeacefc`, `0d8d564`): `ruff check` passes. Scoring and judging files keep their exact
   bytes via per-file ignores instead of autofixes. Two assignments that ruff removed as unused were
   restored, because removing them changed what the code expressed (see "Known defects").
2. **Format** (`1b576ea`, `a7a95a3`): `ruff format` applied repo-wide, then added to
   `.git-blame-ignore-revs`. Excluded from formatting:
   - 7 scoring/judging files
   - 19 files whose sha256 digests are recorded in `research/` receipts (listed in
     `pyproject.toml` under `[tool.ruff.format]`)
   - `research/` itself, which holds byte-reviewed upstream snapshots

   Reformatting any of these would invalidate recorded provenance.
3. **uv dependency groups** (`5d5322a`, `dd765e7`):
   - Dev tools moved from a `dev` extra to PEP 735 `[dependency-groups]`.
   - `uv.lock` is the single lock. It replaces the pip snapshot in `requirements-dev-tested.txt`.
   - CI, pre-commit, the README and the subliminal docs all use `uv sync` / `uv run`.
   - CI sets `UV_LOCKED=1`, so a stale lock fails instead of silently re-resolving.
4. **Tests on a fresh clone** (`4edea95`, `dd765e7`): see the next section.
5. **Typing** (`7111b08`): strict mypy runs on `src/specdec_robustness` and `scripts`, with a ratchet.
6. **Archive** (`ecb6440`): 21 superseded EAGLE3 prototype launchers moved to `archive/scripts/` with
   `git mv`. `archive/README.md` lists what was kept and why.

## Tests: local evidence and optional torch

Most of the 490 failures and errors on `main` were not bugs. The tests read evidence that exists only
on researchers' machines: the gitignored `runs/` and `research/2026-10-05-independent-plan/`.

`tests/conftest.py` now reports such a failure as a skip, but only when:

- the exception names a missing path under one of those roots, or
- every evidence root is empty and the error matches one of the loaders' fail-closed
  "missing evidence" messages.

Set `SPECDEC_STRICT_LOCAL_EVIDENCE=1` to turn those back into failures on a machine that has the
evidence.

Model-construction tests need torch. The `torch` dependency group pins it with
`uv sync --group torch`. The runtime source guards accept only these exact versions, so the pins are
exact, and a `+cpu` local-version build is rejected:

- torch 2.13.0
- transformers 5.5.3
- tokenizers 0.22.2

Without the group, two test paths are not collected and the pytest header names them; two other tests
skip at runtime.

Other test fixes:

- **Modal SDK tests** now use the test interpreter. uv writes a `#!/bin/sh` trampoline for console
  scripts when the venv path contains spaces, which broke shebang parsing.
- **`test_native_verifier_probe.py`** removes the `runs/` directory that `scripts/modal_kernel_probe.py`
  creates as a side effect. That leftover directory was making later tests think local evidence
  existed.
- **Subliminal study test**: manifest order is now deterministic.
- **DFlash precision test**: runs from the directory it expects.

## Typing ratchet

Strict mode applies to every module. When the gate was introduced, 536 errors in 94 modules
remained. Archiving removed 11 of them; the other 83 (27 in `src/`, 56 launch scripts) are listed in
`pyproject.toml` with `ignore_errors = true`. The rule is to fix a module and delete its line, and never add new modules
to the list. New code is therefore checked strictly from now on.

The largest error groups are imprecise types rather than live bugs:

- **About 55**: a dynamically loaded `EvaluationTransport` typed without its attributes.
- **About 40**: sums typed `float + object`.
- **Optional narrowing**: in `ssd_drafter_steering.steering_attack`.

GPU runtime libraries (vLLM, torch, transformers, safetensors) use `follow_imports = "skip"`, so mypy
gives the same result whether or not the `torch` group is installed.

## Known defects found, not fixed here

- `src/specdec_robustness/attacks/ssd_adaptive/prefill_builder.py:141` creates a seeded
  `torch.Generator` but never passes it to `generate()`. Sampling there is therefore not
  reproducible from the recorded seed. Fixing it changes outputs, so it needs an owner decision and
  a note against any results produced with it. It is marked `FIXME`.
- `eagle3_steeredit/checkpoint_editor.py:154` computes `files_modified` and never uses it. It was kept
  (`# noqa: F841`) pending the author's intent.

## Repository facts checked

- **SpecForge is not used.** No code, dependency, configuration or script references it on any local
  or remote branch, or in `uv.lock`. The only mention is reference prose in
  `speculative-decoding-roadmap.md`.
- **The local `gh` CLI is authenticated as `ayushnangia`.**
- **Nothing on this branch has been pushed.**

## Running on Alliance clusters (Vulcan, Killarney): plan, not yet done

Nothing in this cleanup needed a GPU, and no cluster job was planned or submitted. For CPU checks or
later GPU work on Alliance clusters, the intended setup uses uv end to end:

- **Install uv** in `$HOME` (no root needed). Point `UV_CACHE_DIR` and `UV_PYTHON_INSTALL_DIR` at
  project storage, not `$HOME` quota.
- **Sync on a login node** with `uv sync --locked`. Compute nodes generally have no internet access,
  so jobs run `uv run --frozen --offline ...` against the synced environment.
- **Submit through AllianceOps**: `jobs plan`, then `jobs create` with a stable `request_key`, then
  `jobs submit`, under the identity the user selects. Never retry a submission whose state is
  `UNKNOWN`.
- **Verify the torch build on the cluster.** The CUDA build of `torch==2.13.0` and the source guards'
  version checks have to be confirmed in a real job before any GPU result depends on them.

## Follow-ups

- **Burn down the typing ratchet**, starting with the `EvaluationTransport` protocol (one change fixes
  about 55 errors).
- **Add a CI job for the `torch` group.** On Linux, PyPI's `torch==2.13.0` is the multi-gigabyte CUDA
  build, so this needs a cached runner or a decision about the source guard's `+cpu` rejection.
- **Decide what to do about the prefill seed defect** above.
- **Standardize** layout, naming and launcher conventions across tracks now that the checks are green.
