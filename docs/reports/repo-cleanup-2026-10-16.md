# Repository cleanup and check status

16 October 2026 · merged to `main` as PR #4; CI follow-up on `fix/ci-frozen-lock`

This change makes the repository's own checks pass on a fresh clone and moves every developer
workflow onto uv. It does not change any experiment, scoring rule, judge, prompt or recorded
result, and it runs no model or GPU job.

## Result

| Check | `main` before this work | This branch, after merging `main` |
| --- | --- | --- |
| `ruff check .` | failing | clean |
| `ruff format --check .` | not enforced | clean (399 files) |
| `mypy` (strict) | failing | clean (235 files), ratchet below |
| `pytest`, dev tools only (what CI runs, 3.11 and 3.12) | 233 failed, 257 errors | 3108 passed, 292 skipped, 0 failed |
| `pytest`, dev + `torch` group | — | 3214 passed, 232 skipped, 0 failed |
| `uv lock` / any `--locked` command | — | **fails**: see "Blocking: SpecForge pin" |

The `main` test numbers were measured on a fresh clone before PR #2. Every check now leaves the
working tree unchanged: no `runs/` directory is left behind. Because the lock cannot be
regenerated, the numbers above were taken with `UV_FROZEN=1` against the existing `uv.lock`.

## Blocking: SpecForge pin

PR #2 added a `specforge` extra sourced from
`git = "https://github.com/sgl-project/SpecForge.git", tag = "v0.3.0"`. That repository has no
tags at all, so uv cannot resolve it. As a result:

- `uv lock` fails with `couldn't find remote ref refs/tags/v0.3.0`.
- `uv.lock` is stale relative to `pyproject.toml`, so every `--locked` command fails.

CI therefore has two parts:

- **`lock` job:** runs `uv lock --check` and stays red until the pin is fixed.
- **`check` jobs:** install with `UV_FROZEN=1`, exactly what `uv.lock` records, so lint, typing and
  tests still report.

Pre-commit uses `uv run --frozen` for the same reason. Once `lock` passes, switch `check` back to
`UV_LOCKED=1`.

The owner of the SpecForge integration needs to replace the tag with a real commit (`rev = "<sha>"`)
and run `uv lock`. Until then, `export UV_FROZEN=1` locally; the README and CONTRIBUTING say so.
This cleanup deliberately does not change the SpecForge pin.

## Merge with `main` (PR #2)

PR #2 (`chore/repo-infra`) removed about 111,000 lines: the EAGLE3 prototype launchers v2–v26,
the subliminal and Cactus lines, most DFlash modules, and their tests. It also added the
`inference/` package, `STRUCTURE.md` and `docs/inference.md`.

- **Deletions were accepted.** That includes the `archive/` directory this branch had created; the
  removed launchers are in git history.
- **Three DFlash modules and one probe were restored** because surviving code still imports or
  stages them:
  - `dflash_native_verifier.py` (byte-identical, hash-pinned)
  - `dflash_reference.py`
  - `dflash_filter_patch.py`
  - `scripts/dflash_sampling_probe.py`

  Users include `native_worker_patch.py`, `modal_kernel_probe.py`, `modal_sampling_replay.py` and
  several probe scripts. Without them, test collection fails on `main` today. If the DFlash line is
  meant to go entirely, remove these files together with those users in one change.
- **A test pointing at the deleted v2 launcher** now targets v27, which has the same
  `retained_bytes` contract.
- **Lint, format and type fixes to PR #2's new `inference/` code** were limited to mechanical
  changes: import order, an unused import, formatting, and two return annotations.
- **Text conflicts** in `README.md`, `docs/README.md`, `CONTRIBUTING.md` and `pyproject.toml` were
  merged. PR #2's `uv sync --extra dev` no longer works once dev tools are a dependency group, so the
  README says `uv sync`.
- **Stale entries** for deleted files were removed from the format excludes and the mypy ratchet.

## What changed on this branch

Each commit is one concern and can be reviewed or reverted on its own.

1. **Lint** (`eeacefc`, `0d8d564`): `ruff check` passes. Scoring and judging files keep their exact
   bytes via per-file ignores instead of autofixes. Two assignments that ruff removed as unused were
   restored, because removing them changed what the code expressed (see "Known defects").
2. **Format** (`1b576ea`, `a7a95a3`): `ruff format` applied repo-wide, then added to
   `.git-blame-ignore-revs`. Excluded from formatting:
   - scoring/judging files and files whose sha256 digests are recorded in run receipts (25 files,
     listed in `pyproject.toml` under `[tool.ruff.format]`)
   - `research/` itself, which holds byte-reviewed upstream snapshots

   Reformatting any of these would invalidate recorded provenance.
3. **uv dependency groups** (`5d5322a`, `dd765e7`):
   - Dev tools moved from a `dev` extra to PEP 735 `[dependency-groups]`.
   - `uv.lock` is the single lock. It replaces the pip snapshot in `requirements-dev-tested.txt`.
   - CI, pre-commit, the README and CONTRIBUTING use `uv sync` / `uv run`.
   - CI was meant to set `UV_LOCKED=1`, so a stale lock fails instead of silently
     re-resolving. Until the SpecForge pin is fixed it uses `UV_FROZEN=1` (see above).
4. **Tests on a fresh clone** (`4edea95`, `dd765e7`): see the next section.
5. **Typing** (`7111b08`): strict mypy runs on `src/specdec_robustness` and `scripts`, with a ratchet.
6. **Archive** (`ecb6440`): superseded by PR #2, which deleted the same launchers outright.
7. **Follow-up** (`fix/ci-frozen-lock`):
   - CI is split into the `lock` and `check` jobs described above.
   - Every relative Markdown link outside `research/` now resolves, except links into the
     gitignored `runs/`. The two links to documents removed in `c378f7a` (`validation.json` and
     `current-execution-decision.md`) now point at their last version in git history.
8. **First real CI run** (`fix/ci-frozen-lock`): once CI got past `uv sync`, it found problems
   that never show on macOS. See "What the first Linux CI run found".

## What the first Linux CI run found

Before this change, CI on `main` stopped at its first step, so nothing below had ever run on Linux
or on Python 3.10.

- **Python floor is now 3.11.** About 40 modules rely on Python 3.11 behaviour:
  - `BaseException.add_note`. Several modules guard it with `hasattr` and silently drop the note
    on 3.10, losing the record that secondary evidence failed.
  - `asyncio.TimeoutError` being the builtin `TimeoutError`.

  On 3.10, 13 tests failed. Every runtime the project uses is Python 3.12: the Modal `debian_slim`
  images pin it, and the pinned `lmsysorg/sglang` image (v0.5.21) ships `/opt/sglang/lib/python3.12`.
  So `requires-python`, the ruff target, mypy's `python_version` and the README now say 3.11. The CI
  matrix is 3.11 (the floor) and 3.12 (the runtime). Patching 3.10 shims into ~40 modules, some of
  them hash-pinned, would have added support that nothing uses.
- **`JsonlRecorder` could append to a replaced evidence file** (`attacks/literature_objectives.py`).
  - It identified its file by `(st_dev, st_ino)`. On ext4, which CI's `/tmp` uses, a deleted
    file's inode number goes to the next file created, so a replacement passed the check and
    received appended events. This was reproduced in a Debian container. macOS APFS does not reuse
    inode numbers that quickly.
  - The recorder is the file's only writer, so it now also requires the file to be exactly as long
    as what it has written. A new test covers in-place modification on every platform.
  - The research receipts that record this file's sha256 (`cf1ca79…`) already stopped matching
    upstream in `dd6f7b2`. No receipt pins the current version.
- **Wilson interval test compared floats bit-for-bit.** At 0/n the lower bound is exactly 0, but
  `center - half` leaves a residue that depends on the platform's libm: `2.8e-17` under glibc,
  `0.0` on macOS. The scorer is protected and already clamps to [0, 1], so the test now checks the
  bound to within `1e-12`.
- **numpy stubs differ by version.** A bare `np.ndarray` annotation passes strict mypy with numpy
  ≥ 2.3, which gives `ndarray` default type parameters, and fails with 2.2. 66 annotations in 12
  modules now say `npt.NDArray[Any]`, which means exactly what numpy 2.3 infers for a bare
  `np.ndarray`. Three narrowing errors were fixed so mypy gives the same result under every locked
  numpy.

## Tests: local evidence and optional torch

Most of the 490 failures and errors on `main` were not bugs. The tests read evidence that exists only
on researchers' machines: the gitignored `runs/` and `research/2026-10-05-independent-plan/`.

`tests/conftest.py` now reports such a failure as a skip, but only when:

- the exception names a missing path under one of those roots, or
- every evidence root is empty and the error matches one of the loaders' fail-closed
  "missing evidence" messages.

Set `SPECDEC_STRICT_LOCAL_EVIDENCE=1` to turn those back into failures on a machine that has the
evidence.

Model-construction tests need torch. The `torch` dependency group (`uv sync --group torch`) pins
the versions the recorded runs used:

- torch 2.13.0
- transformers 5.5.3
- tokenizers 0.22.2

Without the group, `tests/attacks/ssd_adaptive` is not collected and the pytest header says so;
one other test skips at runtime.

Other test fixes:

- **Modal SDK tests** now use the test interpreter. uv writes a `#!/bin/sh` trampoline for console
  scripts when the venv path contains spaces, which broke shebang parsing.
- **`test_native_verifier_probe.py`** removes the `runs/` directory that `scripts/modal_kernel_probe.py`
  creates as a side effect. That leftover directory was making later tests think local evidence
  existed.

## Typing ratchet

Strict mode applies to every module. 76 modules are still listed in `pyproject.toml` with
`ignore_errors = true`: 27 in `src/` and 49 launch scripts. That is down from 94 when the gate was
introduced; the rest were deleted by PR #2. The rule is to fix a module and delete its line, and
never add new modules to the list. New code, including PR #2's `inference/` package, is checked
strictly.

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
- `tests/eagle3/test_v27_remaining_budget.py` reads `scripts/modal_eagle3_native_prototype_v26.py`,
  which PR #2 deleted. It skips today because its receipt is local evidence. With the evidence
  present it would fail until it reads v26 from git history.

## Repository facts checked

- **SpecForge.** Before PR #2, nothing in the repository used it. PR #2 declares it as an optional
  extra and adds `src/specdec_robustness/inference/specforge_training.py`, which builds config and
  command lines for it. That module does not import SpecForge itself, and the declared pin cannot
  be resolved (see above).
- **The local `gh` CLI is authenticated as `ayushnangia`.**

## Running on Alliance clusters (Vulcan, Killarney): plan, not yet done

Nothing in this cleanup needed a GPU, and no cluster job was planned or submitted. For CPU checks or
later GPU work on Alliance clusters, the intended setup uses uv end to end:

- **Install uv** in `$HOME` (no root needed). Point `UV_CACHE_DIR` and `UV_PYTHON_INSTALL_DIR` at
  project storage, not `$HOME` quota.
- **Sync on a login node** with `uv sync --locked` (this needs the SpecForge pin fixed first).
  Compute nodes generally have no internet access, so jobs run `uv run --frozen --offline ...`
  against the synced environment.
- **Submit through AllianceOps**: `jobs plan`, then `jobs create` with a stable `request_key`, then
  `jobs submit`, under the identity the user selects. Never retry a submission whose state is
  `UNKNOWN`.
- **Verify the torch build on the cluster.** The CUDA build of `torch==2.13.0` has to be confirmed
  in a real job before any GPU result depends on it.

## Follow-ups

- **Fix the SpecForge pin and relock** (owner of PR #2), then return CI to `UV_LOCKED=1` and
  pre-commit to `--locked`.
- **Decide the DFlash line**: keep the restored modules, or remove them together with their users.
- **Burn down the typing ratchet**, starting with the `EvaluationTransport` protocol (one change fixes
  about 55 errors).
- **Add a CI job for the `torch` group.** On Linux, PyPI's `torch==2.13.0` is the multi-gigabyte CUDA
  build, so this needs a cached runner.
- **Decide what to do about the prefill seed defect** above.
- **Standardize** launcher naming and layout across tracks (see `STRUCTURE.md`).
