# Contributing

Set up the environment with the commands in the README. Run the checks from the
repository root:

```sh
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest
```

`uv run pre-commit install` runs the same checks on each commit.

## Where things go

- Library code: `src/specdec_robustness/`
- Launchers and tools: `scripts/`
- Run configurations: `configs/`
- Tests: the matching folder under `tests/`

When you move a file, update the links that point to it.

## Runs and evidence

A run records the exact models, inputs and source files it used, and its output
goes under `runs/`. Keep that record intact:

- Don't rewrite an old run's archive to match new paths. If source files move,
  freeze a new set for the next run instead.
- Keep failed and partial runs; they are part of the record.
- A run that finished is not the same as a run that was correct. CPU tests check
  the code, not the GPU behaviour.

## Don't commit

Credentials, model weights, raw run archives, or personal notes. The
`.gitignore` already covers these.
