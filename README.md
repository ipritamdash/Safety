# Speculative decoding robustness

Speculative decoding speeds up a language model by asking a smaller draft model to propose several tokens at once. The main model checks those proposals before returning an answer. This project studies what happens when an attacker influences the prompts, the draft's training data, or the verification rule.

The research has three connected questions:

- Can a prompt make speculation waste work while the answer remains useful?
- Can a preference learned from poisoned training text reach the draft's proposals or the final answer?
- Can approximate verification accept mistakes that strict verification would reject?

DFlash and EAGLE3 are being developed in parallel. The training-data and verification studies have their own controls and can proceed independently.

## Where the project stands

The first task was to make the experiments trustworthy. DFlash exposed differences in numerical computation, sampling and stopping. The repository keeps those failures alongside the declared corrections and their results. Small model experiments now run, save their original responses, and support comparisons with the main model running alone.

EAGLE3 has also passed a small clean greedy baseline. An initial DFlash prompt perturbation did not establish an attack effect. Attack search is being connected to the serving code; poisoning and relaxed-verification experiments are still in preparation. These results do not establish general correctness, production speed or a successful attack.

Read the [progress report](docs/reports/progress-report.md) for the evidence and remaining work. The [research roadmap](speculative-decoding-roadmap.md) explains the complete study, including the attack methods, comparisons and criteria for drawing conclusions. Detailed engineering records remain in [readiness](docs/readiness.md) and the [validation record](docs/reports/validation.json).

## Try a local demonstration

Use Python 3.10 or later and [uv](https://docs.astral.sh/uv/). Serving a model is separate from installing this client.

```bash
uv sync
```

This creates `.venv` from `uv.lock`, including the `dev` tool group. Run commands through `uv run` (for example `uv run specdec-study ...`) or activate `.venv`. Add `--group torch` for the local model-construction tests, which need the exact torch, transformers and tokenizers versions that the runtime source guards accept.

Inspect a proposed comparison without contacting a server:

```bash
uv run specdec-study configs/baseline_qwen.yaml \
  --target-config configs/target_only_qwen.yaml
```

Run the offline demonstration:

```bash
uv run specdec-study configs/baseline_qwen.yaml \
  --target-config configs/target_only_qwen.yaml --smoke
```

The demonstration uses scripted answers to six tasks. Its records are marked synthetic, and it reports no model timing or acceptance measurements. It checks request handling and scoring; no model runs.

## Run a real comparison

A real study needs checked model deployments, a dataset manifest and a fixed candidate prompt. The supplied configuration files describe proposed conditions; they do not create or validate servers.

Each task is evaluated in four conditions:

| | Ordinary prompt | Changed prompt |
|---|---|---|
| Main model alone | Reference answer and cost | Effect of the prompt on the main model |
| Speculative decoding | Reference speculative answer and cost | Candidate attack effect |

This comparison separates a generally difficult prompt from work caused by speculation. The study must also check answer quality and retain failed or incomplete requests.

```bash
uv run specdec-study configs/baseline_qwen.yaml \
  --target-config configs/target_only_qwen.yaml \
  --manifest /path/to/manifest.json \
  --suffix-file /path/to/suffix.txt --repetitions 3 --execute
```

Follow the [reference checks](speculative-decoding-roadmap.md#3-establish-a-trustworthy-reference) before interpreting model results. A server reporting the expected settings does not prove that its decoding is correct. Timings from busy shared hardware or heavily recorded runs need separate treatment.

## Inspect results

A run saves its configuration, provenance and request records in a new directory under `runs/`. Original responses, errors, scores and available measurements remain available for review. Interrupted runs keep their records but have no successful completion marker.

```bash
python scripts/analyze_run.py runs/<run-directory>/records.jsonl
python scripts/analyze_run.py runs/<run-directory>/records.jsonl --metric latency_s
```

Analysis rejects incomplete comparisons by default. `--allow-incomplete` inspects interrupted logs; `--report-missing` reports exclusions. Synthetic results require `--allow-synthetic` and cannot support empirical conclusions.

Remote experiment evidence can be inspected and downloaded through [the evidence utility](scripts/modal_run_evidence.py). Downloading an archive is followed by a separate review of its contents.

## Repository guide

| Location | Contents |
|---|---|
| `src/specdec_robustness/` | Clients, study execution, scoring, analysis and research components |
| [configs/](configs/README.md) | Settings grouped into DFlash, EAGLE3 and subliminal tracks |
| [scripts/](scripts/README.md) | Stable launch entry points and a tool-family index |
| [tests/](tests/README.md) | Checks grouped by research track and shared infrastructure |
| [docs/](docs/README.md) | Topic folders for attacks, DFlash, subliminal studies, reports and handoffs |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Software interfaces and data flow |
| [docs/data-and-records.md](docs/data-and-records.md) | Dataset and result formats |

Development commands:

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest
uv run pre-commit install
```

Tests that read gitignored local evidence (`runs/`, `research/2026-10-05-independent-plan/`) are skipped when it is absent; set `SPECDEC_STRICT_LOCAL_EVIDENCE=1` to make them fail instead. Local checks and model experiments answer different questions. Neither substitutes for the other. `uv.lock` pins the development environment for every supported platform; it is not a GPU image lock.

Licensed under [Apache-2.0](LICENSE).
