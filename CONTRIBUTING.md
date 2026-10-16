# Contributing

Install the development environment using the commands in the root README.

> **Temporary:** `uv.lock` cannot be regenerated until the `specforge` source in `pyproject.toml`
> points at a commit that exists. Until then, `export UV_FROZEN=1` so uv installs exactly what
> `uv.lock` records instead of trying to re-resolve.

Run checks from the repository root:

```sh
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest
```

`uv run pre-commit install` runs the same checks on each commit.

Keep library code in `src/specdec_robustness`, executable research tools in
`scripts`, configurations in their research-track folder, and tests in the
matching test folder. Update documentation links when moving files.

Model experiments require pinned sources, model assets, immutable input panels,
resource limits and raw evidence. Preserve failed attempts and separate collection
completion from numerical correctness and task utility. CPU tests do not validate
native GPU execution. Historical run archives must not be rewritten to match new
source paths; prepare a new source freeze for subsequent runs.

Do not commit credentials, model weights, raw run archives or personal operational
notes. Follow the existing `.gitignore` rules.
