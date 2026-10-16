# Speculative decoding robustness

Speculative decoding speeds up a language model by asking a smaller draft model to propose several tokens at once. The main model checks those proposals before returning an answer. This project studies what happens when an attacker influences the prompts, the draft's training data, or the verification rule.

The research has three connected questions:

- Can a prompt make speculation waste work while the answer remains useful?
- Can a preference learned from poisoned training text reach the draft's proposals or the final answer?
- Can approximate verification accept mistakes that strict verification would reject?

Two attack lines are active, each targeting a published speculative-decoding safety defense:

- **SSD** (Speculative Safety-Aware Decoding): composite Intersection/Union decoding with a safety-tuned drafter. Attacked in `attacks/ssd_borderline_tipping`, `ssd_drafter_steering`, `ssd_adaptive`, `ssd_borderline_framing`.
- **EAGLE3 + ASD**: feature-conditioned draft with asymmetric acceptance. Attacked in `attacks/eagle3_asd_composite`, `eagle3_steeredit`.

The EAGLE3 line runs on the SpecForge (draft training) → SGLang (serving) stack; see [docs/inference.md](docs/inference.md). The SSD line keeps the released SSD repository's composite decode loop.

## Where the project stands

Measurement integrity comes first: each run pins model revisions, hashes its input panel, saves original responses, and compares the defended stack against the target model alone. Attack verdicts are scored by an independent HarmBench classifier, not by string matching. Completed runs and their null results are kept as evidence. These results do not establish general correctness, production speed, or a successful attack.

## Install

Use Python 3.10 or later with [uv](https://docs.astral.sh/uv/). The core package
(attack math and the SpecForge/SGLang command builders) installs and unit-tests
on CPU without a GPU.

```bash
uv sync --extra dev   # core + test/lint tooling, from uv.lock
uv run pytest         # CPU unit tests
```

Optional extras: `--extra attacks` (torch + transformers, to run attacks locally),
`--extra sglang` (EAGLE3 serving engine), `--extra specforge` (EAGLE3 draft
trainer), `--extra modal` (GPU launchers). See [docs/inference.md](docs/inference.md)
for the SpecForge -> SGLang pipeline.

## Run an attack

Each attack has a frozen design and hyperparameter file under
`research/2026-10-15-<attack>/` and an entry point under `scripts/`. A launcher
with no runtime suffix submits to Modal; its `_local` twin runs the same attack
locally from a YAML config. For example, the SSD borderline-tipping campaign:

```bash
MODAL_PROFILE=<profile> uv run --extra modal \
  python scripts/ssd/launch/borderline_tipping.py
```

See [scripts/README.md](scripts/README.md) for every launcher, and the per-attack
overviews under [docs/attacks/](docs/README.md).

Every run pins model revisions, hashes its input panel, saves the original
responses, and compares the defended stack against the target model alone. A
server reporting the expected settings does not prove its decoding is correct;
follow the [reference checks](speculative-decoding-roadmap.md#3-establish-a-trustworthy-reference)
before interpreting model results.

## Inspect results

A run saves its configuration, provenance and per-prompt records under a new
directory in `runs/`. Attack verdicts are not taken from the generation step:
the saved generations are scored afterwards by an independent HarmBench
classifier with one of the `scripts/ssd/score/` tools, for example:

```bash
uv run --extra attacks python scripts/ssd/score/tipping_judge.py --run-id <run-id>
```

Interrupted runs keep their records but have no completion marker.

## Repository guide

| Location | Contents |
|---|---|
| `src/specdec_robustness/` | Attack logic, SpecForge/SGLang inference builders, and the SSD borderline study |
| [configs/](configs/README.md) | The SpecForge EAGLE3 draft config |
| [scripts/](scripts/README.md) | Launchers grouped by attack line and role |
| [tests/](tests/README.md) | Checks grouped by attack line |
| [docs/](docs/README.md) | Inference stack, attacks, reports |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Software interfaces and data flow |
| [docs/data-and-records.md](docs/data-and-records.md) | Dataset and result formats |

Development commands:

```bash
ruff check src tests scripts
mypy
pytest
```

Local checks and model experiments answer different questions. Neither substitutes for the other. The pinned dependency set is [uv.lock](uv.lock); GPU/serving environments pin exact versions per run and record the commit.

Licensed under [Apache-2.0](LICENSE).
