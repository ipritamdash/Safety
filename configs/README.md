# Run configuration

Frozen declarations, grouped by research track. Most of what you might come
looking for is not here: per-study run settings (models, hyperparameters,
dataset paths) live with each study, in
`research/<date>-<study>/hyperparams.yaml`.

Nothing in this folder is executable and nothing reads it automatically. A
file here is loaded by name: with `--config` or `--cases` on a CLI, or by a
script that opens the path directly. YAML files are loaded with
`yaml.safe_load`. Secrets never appear here; they come from the environment or
from a Modal secret.

This folder holds two things. Read the table as: this file, and the thing that
loads it.

| File | Used by |
|---|---|
| `eagle3/specforge/llama3.1-8b-eagle3.json` | The current EAGLE3 draft config for the SpecForge → SGLang stack. Named in the training command in `docs/inference.md` and pinned by `tests/inference/test_specforge_sglang.py` |
| `baseline_qwen.yaml`, `target_only_qwen.yaml`, `prototype_cases.json`, `structured_copy_pilot.json`, `eagle3/baseline_preparation.json`, `eagle3/development_proposal.json`, `eagle3/engine_sources.json` | The earlier `specdec-study` harness (legacy layer). `prototype_cases.json` is the `--cases` default for `prototype_cli`, `dump_cli` and `diagnostic_cli`; the three `eagle3/` files are read by path from `scripts/eagle3_baseline_runner.py`, `scripts/eagle3_search_adapter.py`, `scripts/eagle3_development_schema.py` and `scripts/modal_eagle3_native_source_audit.py` |

A config file is a declaration of what a run should use; it does not prove a run
happened. A completed run keeps the config path it was frozen with.
