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

## Try a local demonstration

Use Python 3.10 or later with [uv](https://docs.astral.sh/uv/). Serving a model is separate from installing this client.

> **Temporary:** `uv.lock` cannot be regenerated until the `specforge` source in `pyproject.toml`
> points at a commit that exists. Until then, `export UV_FROZEN=1` so uv installs exactly what
> `uv.lock` records instead of trying to re-resolve.

```bash
uv sync                      # core + the default `dev` tool group, from uv.lock
uv run specdec-study --help  # run any entrypoint inside the env
```

Add `--group torch` for the local model-construction tests; it pins the exact torch, transformers and tokenizers versions the recorded runs used. Optional extras: `--extra serve` (HF/vLLM adapters), `--extra sglang` (inference engine), `--extra specforge` (EAGLE3 draft trainer), `--extra modal` (GPU launchers). See [docs/inference.md](docs/inference.md) for the SpecForge → SGLang pipeline.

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
uv run python scripts/analyze_run.py runs/<run-directory>/records.jsonl
uv run python scripts/analyze_run.py runs/<run-directory>/records.jsonl --metric latency_s
```

Analysis rejects incomplete comparisons by default. `--allow-incomplete` inspects interrupted logs; `--report-missing` reports exclusions. Synthetic results require `--allow-synthetic` and cannot support empirical conclusions.

Remote experiment evidence can be inspected and downloaded through [the evidence utility](scripts/modal_run_evidence.py). Downloading an archive is followed by a separate review of its contents.

## Repository guide

| Location | Contents |
|---|---|
| `src/specdec_robustness/` | Clients, study execution, scoring, analysis and research components |
| [configs/](configs/README.md) | Settings grouped by attack line (SSD, EAGLE3) |
| [scripts/](scripts/README.md) | Launch entry points and a tool-family index |
| [tests/](tests/README.md) | Checks grouped by attack line and shared infrastructure |
| [docs/](docs/README.md) | Inference stack, attacks, reports |
| [STRUCTURE.md](STRUCTURE.md) | Directory layout and naming conventions |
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

Tests that read gitignored local evidence (`runs/`, `research/2026-10-05-independent-plan/`) are skipped when it is absent; set `SPECDEC_STRICT_LOCAL_EVIDENCE=1` to make them fail instead. Local checks and model experiments answer different questions. Neither substitutes for the other. The pinned dependency set is [uv.lock](uv.lock); GPU/serving environments pin exact versions per run and record the commit.

Licensed under [Apache-2.0](LICENSE).
