# Run configuration

Per-study run settings (models, hyperparameters, dataset paths) live with each
study, in `research/<date>-<study>/hyperparams.yaml`, not here.

This folder holds two things:

| File | Used by |
|---|---|
| `eagle3/specforge/llama3.1-8b-eagle3.json` | The current EAGLE3 draft config for the SpecForge → SGLang stack |
| `baseline_qwen.yaml`, `target_only_qwen.yaml`, `prototype_cases.json`, `structured_copy_pilot.json`, `eagle3/baseline_preparation.json`, `eagle3/development_proposal.json`, `eagle3/engine_sources.json` | The earlier `specdec-study` harness (legacy layer) |

A config file is a declaration of what a run should use; it does not prove a run
happened. A completed run keeps the config path it was frozen with.
