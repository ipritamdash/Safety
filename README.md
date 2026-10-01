# specdec-robustness

Tools to measure how speculative decoding behaves under adversarial conditions.

**The research plan** is in [`roadmap.md`](roadmap.md), also readable on the web:
https://claude.ai/artifact/Spnw71eb1HsAZDF1xxNJV2

The code measures and evaluates. It does not attack. Attack directions are gated behind the
roadmap's feasibility probe, so `src/specdec_robustness/attacks/` holds interfaces only.

## Requirements

- Python 3.10 or newer
- The core runs on CPU. A GPU and the `serve` extra (vLLM, torch) are needed only for real
  model runs.

## Installation

```bash
uv venv --python python3.11 .venv && source .venv/bin/activate
uv pip install -e ".[dev]"      # core + lint/type/test tooling
uv pip install -e ".[serve]"    # optional: vLLM + torch, for GPU runs
```

## Usage

Check the environment and whether the serving stack is available:

```bash
specdec-verify-env
```

Run a baseline sweep. Spec-Bench supplies the prompts:

```bash
git clone https://github.com/hemingkx/Spec-Bench
python scripts/run_baseline.py configs/baseline_qwen.yaml \
    --specbench Spec-Bench/data/spec_bench/question.jsonl
```

Check the wiring without downloading anything, using the synthetic prompt set:

```bash
python scripts/run_baseline.py configs/baseline_qwen.yaml --smoke
```

Each run writes a timestamped directory under `runs/` containing `config.json`,
`provenance.json` (git commit, package versions, platform), and `records.jsonl` with one line
per sweep cell.

### Library

```python
from specdec_robustness.metrics.acceptance import expected_tokens_per_step
from specdec_robustness.reporting import load_records, compare_arms, summarize

expected_tokens_per_step(alpha=0.8, gamma=3)        # 2.952

records = load_records("runs/baseline-.../records.jsonl")
print(summarize(records))

result = compare_arms(attacked, control, metric="acceptance_rate")
result.verdict()                                     # "separated" | "unresolved"
```

## Project structure

```
src/specdec_robustness/
├── metrics/       acceptance rate, block efficiency, losslessness checks
├── engines/       SpecDecEngine protocol + vLLM implementation
├── eval/          Spec-Bench loader, sweep runner
├── attacks/       interfaces only (implementations gated)
├── config.py      typed, validated YAML config
├── provenance.py  run provenance + JSONL logging
├── stats.py       bootstrap CIs, effect sizes
├── reporting.py   result loading, arm comparison
└── cli.py         specdec-verify-env
configs/           experiment configs
scripts/           run_baseline.py
tests/             95 tests, CPU-only
```

[`ARCHITECTURE.md`](ARCHITECTURE.md) documents the layering and the data flow of a run.

## Development

```bash
python -m pytest -q                          # 95 tests
ruff check src tests scripts                 # lint
mypy src/specdec_robustness scripts          # strict type check
pre-commit install                           # optional: run the above on commit
```

CI runs the same three checks on Python 3.10, 3.11, and 3.12.

## Design notes

Three properties are enforced in code rather than left to convention:

**Unreported metrics are `None`, never `0`.** When an engine cannot report acceptance, the sweep
cell records `None` and reports render `n/a`, so a missing measurement is never mistaken for a
real one.

**vLLM acceptance parsing is off by default.** The vLLM documentation does not pin the
per-request acceptance-metric field names and they have changed between versions, so the engine
reports `metrics_source="unavailable"` until the names are confirmed for a specific version and
parsing is enabled explicitly.

**Lossy configurations are rejected, not silently downgraded.** A config requesting relaxed
acceptance raises rather than running under exact verification, which would mislabel the
verification rule in the recorded results.

## Note on `modal_apps/` and `ops/`

Infrastructure carried over from a separate diffusion-ASR project. Those directories import a
`qwen_sdar` package that is not in this repository and do not run here.

## License

Apache-2.0. See [`LICENSE`](LICENSE).
