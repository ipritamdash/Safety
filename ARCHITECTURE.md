# Architecture

This document maps the `specdec_robustness` package to the roadmap and explains the data flow.
It is for someone extending the code; for the research rationale, read `roadmap.md`.

## Layering

The package is layered so the tested core has no heavy dependencies and runs on CPU, and the
GPU-only parts sit at the edge behind a stable interface.

```
                 ┌──────────────────────────────────────────────┐
  pure / tested  │  metrics/   stats.py   config.py   provenance │  numpy, pyyaml only
                 └───────────────┬──────────────────────────────┘
                                 │  depends on
                 ┌───────────────▼──────────────────────────────┐
  interface      │  engines/base.py (SpecDecEngine protocol,     │
                 │  GenerationResult, StepRecord)                │
                 └───────┬───────────────────────────┬──────────┘
                         │ implemented by            │ consumed by
                 ┌───────▼──────────┐        ┌───────▼───────────┐
  edge (GPU)     │ engines/vllm_    │        │ eval/runner.py    │  orchestration
                 │ engine.py        │        │ eval/datasets.py  │
                 └──────────────────┘        └───────────────────┘
                         ▲                            ▲
                         │        used by             │
                 ┌───────┴────────────────────────────┴──────────┐
  entry points   │  cli.py   scripts/run_baseline.py             │
                 └────────────────────────────────────────────────┘
  gated          │  attacks/  (interfaces only — roadmap §13)     │
```

Key rule: `metrics/`, `stats.py`, `config.py`, `provenance.py`, and `eval/runner.py` never
import `vllm` or `torch`. The runner depends only on the `SpecDecEngine` protocol, so it runs
against the real vLLM engine in production and against the `FakeEngine` (in `tests/_fakes.py`)
in CI. This is why the whole test suite runs on CPU.

## Module responsibilities

- **`metrics/acceptance.py`** — the acceptance-rate/throughput math from Leviathan et al.
  (arXiv:2211.17192): expected tokens per step (Eq. 1), theoretical speedup (§3.3), empirical
  acceptance rate, mean accepted tokens per step, and acceptance from distribution overlap
  (Cor. 3.6). Pure functions, pinned to hand-computed values in `tests/test_acceptance.py`.
- **`metrics/losslessness.py`** — total-variation distance, greedy exact-match and its rate,
  and the distributional equivalence check with a floating-point tolerance. Implements the two
  losslessness tests the roadmap specifies (§6).
- **`stats.py`** — percentile bootstrap CI, Cohen's d, and interval-disjointness, for the
  "CI-separated" success criteria (roadmap §9, §12). Seeded and deterministic.
- **`config.py`** — frozen, slotted dataclasses with strict `__post_init__` validation, loaded
  from YAML. `SpecDecodeConfig.is_lossless` encodes the exact-vs-lossy distinction. `to_dict`
  serializes the resolved config for logging.
- **`provenance.py`** — `capture_provenance` (git SHA, dirty flag, Python/platform, tracked
  package versions) and `RunLogger`, which writes `provenance.json`, `config.json`, and a
  flushed-per-line `records.jsonl` into a timestamped run directory.
- **`engines/base.py`** — `StepRecord`, `GenerationResult` (carrying per-request accept counts
  and optional per-step records plus a `metrics_source` provenance tag), and the
  `SpecDecEngine` protocol.
- **`engines/vllm_engine.py`** — builds vLLM's `speculative_config` from `SpecDecodeConfig`
  using verified keys, and parses acceptance metrics defensively (unknown field names degrade
  to `metrics_source="unavailable"`, never a fabricated zero).
- **`eval/datasets.py`** — loads Spec-Bench's `question.jsonl` (not vendored; point at a local
  checkout) and a clearly-labeled synthetic smoke set.
- **`eval/runner.py`** — groups prompts by task, sweeps batch size × temperature, aggregates
  acceptance rate and block efficiency per cell, and logs one record per cell.
- **`attacks/`** — `ThreatModel`, `AttackArtifact`, and the abstract `Attack`. No concrete
  attacks; see `attacks/README.md`.

## Data flow of one baseline run

1. `load_config(yaml)` → validated `ExperimentConfig`.
2. `load_specbench_prompts(...)` → `list[Prompt]` grouped later by task.
3. `VLLMSpecDecEngine(model, specdec)` builds the engine (GPU).
4. `RunLogger.create(...)` writes provenance + config, opens `records.jsonl`.
5. `run_sweep(engine, prompts, ...)` iterates (task × batch × temperature), calls
   `engine.generate`, aggregates via the `metrics/` functions, and logs a `CellResult` per cell.
6. Analysis reads `records.jsonl` and applies `stats.py` for CIs and effect sizes.

## Adding a second backend (e.g. SGLang)

Implement the `SpecDecEngine` protocol in a new `engines/sglang_engine.py`. Nothing in
`metrics/`, `eval/`, or `stats.py` changes. The only backend-specific concern is acceptance
instrumentation: SGLang exposes an aggregate acceptance length rather than vLLM's per-request
counters (roadmap §6), so such an engine would set `metrics_source` accordingly and may leave
`steps` empty.
