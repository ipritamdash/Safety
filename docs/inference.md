# Inference and drafter-training stack

The EAGLE3 attack line runs on two external systems, managed through `uv`:

- **SpecForge** — trains EAGLE3 draft checkpoints for a target model.
- **SGLang** — serves the target plus the trained draft via its
  speculative-decoding path.

```
uv sync --extra specforge        # trainer (git-sourced, see pyproject)
uv sync --extra sglang           # inference engine
```

## Pipeline

```
SpecForge train  ->  EAGLE3 draft checkpoint  ->  SGLang EAGLE3 serving
```

1. **Prepare data** (ShareGPT-style JSONL): SpecForge's
   `scripts/prepare_data.py --dataset sharegpt`.
2. **Train the draft.** Build the command with
   `specdec_robustness.inference.build_specforge_train_command` and the
   architecture config with `build_eagle3_draft_config`; the Llama-3.1-8B
   draft config is committed at
   `configs/eagle3/specforge/llama3.1-8b-eagle3.json`. Run on a multi-GPU
   node (`torchrun --nproc_per_node 8`). Output lands in
   `<output_dir>/epoch_<n>/`.
3. **Serve.** Build the launch command with
   `build_sglang_serve_command`; it passes
   `--speculative-algorithm EAGLE3 --speculative-draft-model-path <epoch dir>`.
   SGLang exposes an OpenAI-compatible endpoint (`server_base_url`).

The command/config builders are pure functions with unit tests
(`tests/inference/`); only the `run_*` / `launch_*` wrappers shell out and
require a GPU host.

## Scope boundary (not papered over)

SpecForge trains **EAGLE3 feature-conditioned heads only** — a single
transformer layer that consumes the target's hidden states with a reduced
draft vocab. It does **not** train standalone causal-LM drafters, and the
resulting checkpoint loads inside SGLang's EAGLE3 path, not as a plain
`AutoModelForCausalLM`.

Consequences:

- **EAGLE3 attack line** (`eagle3_asd_composite`, `eagle3_steeredit`):
  fully on this stack — SpecForge draft, SGLang serving.
- **SSD attack line** (`ssd_borderline_tipping`, `ssd_drafter_steering`,
  `ssd_adaptive`): stays on its own composite Intersection/Union decode
  loop from the released SSD repository. That selector is not a standard
  SGLang feature and SSD's drafter is a standalone small causal LM that
  SpecForge cannot produce. This line keeps its HF-based adapter.

## Reproducibility

Pin an exact SpecForge commit in `[tool.uv.sources]` before any training
run; the integration targets v0.3.0 (Aug 2026), whose API is mid-migration
to the `specforge train --config` CLI. Record the target model revision,
the draft config hash, and the dataset hash per run.
