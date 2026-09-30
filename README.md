# Safety: speculative-decoding robustness research

This repository holds the measurement and evaluation code for the research program described
in [`roadmap.md`](roadmap.md): how speculative decoding — draft models, heads, and their
verification rules — behaves under adversarial conditions. The work is defensive and runs in a
self-hosted environment on open-weight models.

The code here measures and evaluates; it does not attack. The attack directions are gated behind
the roadmap's feasibility probe (§13), so `src/specdec_robustness/attacks/` ships only the
interfaces, not implementations.

## What is implemented

| Component | Module | Status |
|---|---|---|
| Acceptance metrics (Leviathan Eq. 1, α, block efficiency, theoretical speedup) | `metrics/acceptance.py` | tested |
| Losslessness checks (greedy exact-match, total-variation distributional) | `metrics/losslessness.py` | tested |
| Bootstrap CIs, Cohen's d, interval separation | `stats.py` | tested |
| Result loading and arm comparison | `reporting.py` | tested |
| Typed, validated config (YAML) | `config.py` | tested |
| Run provenance and JSONL logging | `provenance.py` | tested |
| Engine interface (framework-agnostic) | `engines/base.py` | tested |
| vLLM engine | `engines/vllm_engine.py` | needs a GPU to run |
| Spec-Bench loader and synthetic smoke set | `eval/datasets.py` | tested |
| Experiment runner (batch × temperature sweep) | `eval/runner.py` | tested |
| Attack interfaces | `attacks/` | interface only, by design |

## Quickstart

Python 3.10 or newer. The core installs and runs on CPU; the serving stack (vLLM, torch) is an
optional extra needed only for real model runs.

```bash
uv venv --python python3.11 .venv && source .venv/bin/activate
uv pip install -e ".[dev]"
python -m pytest -q                       # 95 tests, CPU-only
ruff check src tests scripts
mypy src/specdec_robustness scripts
specdec-verify-env                        # environment + serving-stack report
```

A real baseline sweep needs a GPU and the serving extra. Spec-Bench supplies the prompts:

```bash
uv pip install -e ".[serve]"
git clone https://github.com/hemingkx/Spec-Bench
python scripts/run_baseline.py configs/baseline_qwen.yaml \
    --specbench Spec-Bench/data/spec_bench/question.jsonl
```

To check the wiring without any download, use the synthetic smoke set:

```bash
python scripts/run_baseline.py configs/baseline_qwen.yaml --smoke
```

## How the code stays honest

The project's integrity rules live in `CLAUDE.md`; a few of them are enforced in the code
itself, and they are the reason some of it looks the way it does.

Every reported number traces to a file. Each run writes `config.json`, a `provenance.json` with
the git commit, package versions, and platform, and a `records.jsonl` with one line per sweep
cell. The runner does not invent metrics: when the engine cannot report acceptance, the cell
records `None`, and the reporting layer prints `n/a` rather than a zero that would read as a real
measurement.

The vLLM engine is built against the `speculative_config` keys and the `LLM(...)` example from
the vLLM documentation. The documentation does not pin the per-request acceptance-metric field
names, and they have changed across versions, so acceptance parsing is off by default: the engine
reports `metrics_source="unavailable"` until someone confirms the field names for their vLLM
version and turns it on explicitly. This avoids reporting a number that has not been validated.

The exact-versus-lossy distinction is kept machine-checkable. `SpecDecodeConfig.is_lossless`
records which regime a run is in, the losslessness checks test it, and the vLLM engine refuses a
lossy configuration rather than running it under exact verification and mislabeling the result.

[`ARCHITECTURE.md`](ARCHITECTURE.md) has the module map and the data flow of a run.

## `modal_apps/` and `ops/`

These directories are infrastructure carried over from a separate diffusion-ASR project (see
`CLAUDE.md`). They import a `qwen_sdar` package that is not in this repository and do not run
here. The research code lives under `src/specdec_robustness/`.

## Secrets

Real keys go in `.env`, which is gitignored. Do not commit tokens. `gh auth login`,
`modal token set`, and `wandb login` store credentials outside the repository.
