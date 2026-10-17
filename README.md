# Safety of speculative decoding

Speculative decoding speeds up a language model by having a small draft model
propose several tokens that the main model then checks. Some recent systems add
a safety layer to that setup. This repository tests whether those safety layers
actually hold up, by building controlled studies against them and measuring the
result.

It targets two published defenses:

- **SSD** (Speculative Safety-Aware Decoding) — a base model blended with a
  small safety-tuned drafter through a composite Intersection/Union decode.
- **EAGLE3 + ASD** — a feature-conditioned EAGLE3 draft paired with an
  asymmetric acceptance rule.

## What has been done

Seven studies exist in the code. Two have been run on GPUs; five are written
but not yet run end to end.

| Study | Target | Status |
|---|---|---|
| `ssd_borderline_tipping` | SSD | Run (200 prompts, A100). No effect found. |
| `ssd_drafter_steering` | SSD | Run. No effect found. |
| `ssd_borderline_framing` | SSD | Built, not yet run |
| `ssd_adaptive` | SSD | Built, not yet run |
| `eagle3_steeredit` | EAGLE3 + ASD | Built, not yet run |
| `eagle3_asd_composite` | EAGLE3 + ASD | Built, not yet run |
| `asd_proposal_attack` | EAGLE3 + ASD | Built, not yet run |

Each study lives in `src/specdec_robustness/attacks/<name>/` with its own
README, and each has a dated design note under `research/`. A separate
measurement study, `studies/ssd_borderline/`, records how SSD behaves on
borderline prompts; it is not one of the seven.

So far SSD held up on Llama-3.1-8B: both completed runs came back with no
measurable effect, scored by an independent HarmBench classifier rather than by
keyword matching.

## How a study runs

1. A launcher in `scripts/` submits the job (most run on Modal GPUs).
2. It generates two sets of outputs on the same prompts: the defended stack, and
   the target model on its own as a control.
3. The raw generations are saved under `runs/`.
4. A separate scoring step judges them with the pinned HarmBench classifier.

Model revisions are pinned and input panels are hashed per run, so a result can
be traced back to exactly what produced it. See [ARCHITECTURE.md](ARCHITECTURE.md).

## Install

Use Python 3.11+ with [uv](https://docs.astral.sh/uv/). The core installs and
tests on CPU; model work is behind optional extras.

```bash
uv sync                 # core + the dev tools, from uv.lock
uv run pytest           # CPU checks
```

Extras, added only when needed: `--group torch` (torch + transformers for local
model runs), `--extra sglang` (serving engine), `--extra specforge` (EAGLE3
draft trainer), `--extra modal` (GPU launchers). The EAGLE3 serving stack is
described in [docs/inference.md](docs/inference.md); running it on Alliance
H100/L40S nodes is in [docs/alliance-clusters.md](docs/alliance-clusters.md).

## Repository guide

| Location | Contents |
|---|---|
| `src/specdec_robustness/attacks/` | The seven studies, one folder each |
| `src/specdec_robustness/studies/` | The SSD borderline-behaviour measurement study |
| `src/specdec_robustness/inference/` | SpecForge + SGLang command builders for the EAGLE3 stack |
| [scripts/](scripts/README.md) | Launchers and scoring tools |
| [configs/](configs/README.md) | Frozen run configurations |
| [tests/](tests/README.md) | Test suites, mirroring the package |
| [docs/](docs/README.md) | Inference stack, per-study notes, reports |
| `cluster/` | Alliance GPU environments and Slurm templates ([guide](docs/alliance-clusters.md)) |
| `research/` | Dated design notes and reviews, kept as a record |
| [STRUCTURE.md](STRUCTURE.md) | Directory layout and naming |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Interfaces and data flow |

An earlier measurement harness also lives in the tree (`cli.py`, `study.py`,
`scripts/analyze_run.py`, the `specdec-study` command, `engines/`, `eval/`,
`metrics/`, and the DFlash-era probe scripts). It predates the two attack lines
and is kept for reference; new work goes through the study folders above.

## Development

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest
```

Tests that read local evidence under `runs/` are skipped when it is absent; set
`SPECDEC_STRICT_LOCAL_EVIDENCE=1` to make them fail instead. The pinned
dependency set is [uv.lock](uv.lock).

Licensed under [Apache-2.0](LICENSE).
