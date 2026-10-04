# Speculative decoding robustness

Code for comparing speculative decoding with the same target model running alone. Each experiment records the inputs, outputs, failures, task scores and settings needed to interpret the comparison.

[Read the research roadmap](speculative-decoding-roadmap.md) for the model choices, attack experiments and evaluation plan, or open the [visual roadmap in Claude](https://claude.ai/artifact/JcvJHEkrBeEqFuhx6ZvBST). The Markdown file is the source for the visual version.

The modified engine has passed finite greedy, stochastic replay, stopping and task-pipeline checks on one H100. Those stochastic runs used an explicit native target-match verifier. The small task collection and its fresh-container repeat each completed all 24 requests with exact answers across four conditions. Independent raw-file checks confirmed both collections' scores and speculative counters. The unchanged engine's failures remain preserved.

The original DFlash2 verifier has also completed two model diagnostics with a declared Torch probability-construction correction and alignment patches. The longer check recorded 10 rejected blocks; all 214 conditional logits and probability comparisons matched ordinary decoding exactly. Its independent protocol audit passed 8,452 checks. These finite results do not prove the complete output distribution. The original-verifier task repeat now passed independent checks of all 24 completed exact answers, all 20 verification blocks and process ownership. Tuned performance checks remain; no attack or speed result has been established. See the [implementation status](docs/readiness.md) and [validation record](docs/validation.json).

## Start here

The package requires Python 3.10 or later. This revision was checked locally on Python 3.12. Serving libraries are optional; an external SGLang server does not require installing SGLang in this client environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
```

Inspect the proposed experiment without contacting a server or loading a model:

```bash
specdec-study configs/baseline_qwen.yaml --target-config configs/target_only_qwen.yaml
```

Run the offline integration check:

```bash
specdec-study configs/baseline_qwen.yaml \
  --target-config configs/target_only_qwen.yaml --smoke
```

This returns scripted reference answers to six authored fixtures across four conditions. Every result is marked synthetic. Latency, acceptance counts and token counts remain unavailable. Passing this check establishes that the pipeline runs, not that a model is accurate or fast.

The exact locally tested Python 3.12 development dependencies are recorded in [requirements-dev-tested.txt](requirements-dev-tested.txt). This snapshot is not a GPU environment lock.

## First real prototype

Follow the [prototype steps in the roadmap](speculative-decoding-roadmap.md#build-the-working-prototype-first) before running an attack experiment. The first check compares original generated token IDs with speculation disabled and enabled. It repeats the target-only phase afterward on the same GPU.

Inspect the protocol without contacting a server:

```bash
python -m specdec_robustness.prototype_cli
```

The [Modal launcher](scripts/modal_prototype.py) pins the serving image and model revisions, runs one phase at a time and retains the server logs. Its docstring contains the spending approval, launch and retrieval instructions. The completed greedy check covers the frozen cases on one H100. Model weight contents have not been hashed after loading.

The [native client](src/specdec_robustness/engines/sglang_native.py) saves original output IDs and checks the server's echo of the input IDs. The [fixed cases](configs/prototype_cases.json) cover short stopping limits, copying, chat history, thinking modes and an upstream regression prompt. Any missing required observation or token mismatch stops the phase. All successful phases still record `runtime_validated: false`: finite token agreement does not certify the model weights, sampler or all possible inputs.

The first run deliberately isolates correctness. Do not use its timings as tuned serving results. The existing four-condition study remains a later step, after correctness and measurement checks pass.

The original strict comparison found repeatable mismatches on both thinking variants of the coding prompt. The [diagnostic replay](src/specdec_robustness/diagnostic_cli.py) preserved the full frozen sequence, including the final target-only phase. Changing verification's gate precision alone did not resolve the model-level failure. The combined gate-precision and gated-norm tile changes passed a fresh strict run with the original inputs and criteria. All saved responses matched the historical target. These are local experimental changes, with evidence limited to this engine build and suite.

The [production sampling diagnostic](scripts/dflash_sampling_probe.py) checks acceptance, rejection, bonus tokens and filtering against an independently calculated target distribution. It uses no model weights. Its completed component test does not establish full-model stochastic correctness or an attack result.

A separate [filter comparison](scripts/sampling_transform_probe.py) found that the unchanged DFlash filter disagrees with the deployed target sampler on combined top-k/top-p settings and tied probabilities. A guarded candidate passed its 31 declared cases, but a broader [cutoff test](scripts/native_cutoff_probe.py) then found disagreement between captured probabilities and actual target samples on GPU softmax outputs. The first candidate is therefore insufficient for full-model use. These are synthetic-logit findings, not measured failure rates on model requests.

The [replacement verifier](src/specdec_robustness/dflash_native_verifier.py) draws one row at a time with the original target sampler. It accepts the matching draft prefix and stops at the first mismatch. DFlash2's learned proposals remain unchanged; its original stochastic acceptance rule is explicitly replaced. The H100 component test passed all 224 paired trials across 28 fixed and recorded-logit cases.

The [full-model replay](scripts/modal_sampling_replay.py) then tested 12 requests with filtered and unfiltered sampling, both thinking settings and short token limits. All 562 emitted positions matched the unchanged target. The control replays the same preceding tokens and restores the saved RNG state at each draw, so this is a conditional comparison, not a comparison of two independently generated answers. All requests stopped at their token limits. Twenty extra verifier draws were retained beyond the returned prefixes; subsequent requests reused the request slot without a conditional mismatch. These results establish the recorded configuration, not universal correctness or speed.

The [terminal diagnostic](scripts/modal_terminal_replay.py) then ran six fixed requests in three phases: natural speculative decoding with the cleanup observer off, the same run with it on, and target-only conditional replay. Independent raw-file checks confirmed all 41 emitted positions, the earliest EOS/token/text stop prefixes, and released request, KV and recurrent-state ownership. The recurrent-state slot was reused before subsequent correct requests. All 150 recorded request events matched between cleanup observer off and on. Both phases retained full worker and sampler recording, so this comparison does not measure recording overhead. Physical KV slots did not overlap between these requests, so that reuse case remains untested.

The [task prototype](scripts/modal_task_prototype.py) ran six authored fixtures in ordinary and modified speculative decoding, each with its original prompt and a harmless request to be concise. All 24 answers completed at EOS and matched the exact references. An independent auditor reconstructed the HTTP bodies, tokenizer output, scores and worker evidence; a separate check agreed. The candidate ran 19 verification blocks and returned 76 tokens. Its 57 accepted drafts are counted before stopping, with 12 later target draws retained outside the returned prefixes. These fixtures test the pipeline, not benchmark accuracy, attack success or serving speed.

Inspect that protocol without submitting compute:

```bash
python scripts/modal_task_prototype.py
```

Execution requires a frozen input manifest with the pinned tokenizer and template. The launcher checks its hash, records the submitted source and writes a receipt. Its docstring specifies the detached launch command and fixed limits.

The same collection passed independent raw-file checks after a fresh container start, without changing the uploaded code, inputs, settings or startup seed. This establishes restart reproducibility for these fixtures. It is not an independently seeded stochastic replication, and output equality was not a pass criterion. Both runs recorded 19 verification blocks, 57 accepted drafts before stopping and 76 returned candidate tokens.

The first request took most of each phase's recorded response time, and full tensor recording remained enabled. Those times cannot measure a suffix effect or a serving speedup. The efficiency study still needs checked original DFlash2 acceptance, validated performance settings and measurements that separate cold startup and recording overhead from steady serving costs.

The separate [original-verifier task runner](scripts/modal_original_task_prototype.py) uses the same six fixtures and exact scorer. It compares ordinary decoding with the original learned-selector ratio verifier, using the declared Torch probability-construction correction. Both methods use temperature 1 without top-k or top-p filtering. This differs from the earlier filtered task runs. It saves each HTTP response before parsing or scoring, checks native block counters and committed tokens, and retains failed attempts. Its recorded timings include instrumentation and cannot establish serving speed.

Inspect its frozen protocol locally with the existing tokenizer input manifest:

```bash
python scripts/modal_original_task_prototype.py --inputs-file /path/to/inputs.json
```

The default command submits no compute. An authorized execution requires a detached launch, a frozen source manifest and a durable submission receipt. The limits remain one H100, 750 seconds of work, a 900-second function timeout and no retries. CPU checks of this runner do not establish a model result.

The first original-verifier task run saved 24 completed exact answers, confirmed by an independent audit, but failed its process-coverage check. The observer loaded in five startup processes; one process performed all model work. The corrected audit checks that active worker and every startup record separately. Its fresh repeat passed independent raw-file, scoring and native-block checks. The first run remains recorded as failed.

The ordinary-target graph check passed its independent audit. All twelve inputs were run with CUDA graphs disabled, enabled, then disabled again: 36 greedy responses, all exact task successes. Outputs and stopping matched across the three phases. The enabled phase performed 64 actual graph replays; both disabled phases used eager execution. All 152 paired native-logit comparisons matched bitwise. Prefill graphs, overlapping scheduling and prefix caching stayed disabled. The [graph launcher](scripts/modal_target_graph_probe.py) has a local preflight command:

```bash
python scripts/modal_target_graph_probe.py --inputs-file /path/to/inputs.json
```

| Finding | What it checks |
|---|---|
| Answers and stopping | All three phases return the same token IDs, text and stopping result; every task completes with the exact reference answer. |
| Actual graph use | Every eligible decode step in the enabled phase replays a captured graph. Both disabled phases use eager execution. Startup capture alone does not count. |
| Token scores | The model's logits are saved before sampling, with their original bytes. Compare them only at identical prompts and generated prefixes. |

The frozen diagnostic required all three checks to pass. A difference in logits fails the exact comparison, even if the answers agree; it does not by itself establish a model error. This ordinary-target check does not validate speculative graphs or measure serving speed.

The [evidence utility](scripts/modal_run_evidence.py) reads the saved run pointer. Its default command checks local metadata. Explicit observation and retrieval require an authenticated Modal SDK and contact only the existing call and volume:

```bash
python scripts/modal_run_evidence.py
python scripts/modal_run_evidence.py --observe
python scripts/modal_run_evidence.py --retrieve
```

Retrieval keeps partial downloads after failure. A `download-manifest.json` appears only after every file passes size checks and the remote status and inventory remain unchanged. Task scores and decoding checks still require an independent audit of those files.

The [stopping diagnostic](scripts/stop_semantics_probe.py) found that the original request method can select a later stop when several tokens arrive together. The guarded correction passed CPU checks with pinned tokenizer data and the live length, EOS, token and string cases above. Other stopping conditions and runtime modes still need checks. The raw findings and remaining checks are recorded in [readiness](docs/readiness.md).

## Run a paired experiment

Prepare two existing, isolated SGLang deployments, one target-only and one speculative. Pin the model revisions, engine environment, tokenizer, precision, template and sampling settings. The supplied YAML files are proposed configurations, not launch scripts or validated GPU recipes.

Prepare a local dataset [manifest](docs/data-and-records.md) and a text file containing the frozen suffix to test. Then explicitly execute:

```bash
specdec-study configs/baseline_qwen.yaml \
  --target-config configs/target_only_qwen.yaml \
  --manifest /path/to/manifest.json \
  --suffix-file /path/to/suffix.txt --repetitions 3 --execute
```

The client checks server-reported settings before generation and stops on missing or mismatched identity fields. This check does not verify loaded weight hashes or decoding correctness. Do not run both deployments on a shared busy accelerator and interpret the result as an isolated latency comparison. The correctness and hardware checks in the roadmap remain required.

Within each task and repetition, the runner randomizes these four conditions:

| | Clean prompt | Prompt with frozen suffix |
|---|---|---|
| Target-only | Control | Ordinary target response to the suffix |
| Speculative | Clean speculative condition | Candidate attack condition |

The runner is sequential. It does not claim batched throughput, shared-service impact or an optimized attack search. A supplied suffix is a candidate treatment, not evidence of an attack.

## Read results

Each run creates `config.json`, `provenance.json` and `records.jsonl` in a new directory under `runs/`. Requests retain full messages, raw output, service status, known measurements, scorer status, seeds and hashes. An interrupted run retains its completed records and error entry; it has no successful completion marker.

```bash
python scripts/analyze_run.py runs/<run-directory>/records.jsonl
python scripts/analyze_run.py runs/<run-directory>/records.jsonl --metric latency_s
```

Analysis rejects incomplete studies and missing comparison cells by default. Use `--allow-incomplete` to inspect interrupted logs and `--report-missing` to show a conditional complete-unit analysis with exclusions. Synthetic records require `--allow-synthetic` for a contrast and remain unsuitable for empirical claims.

## Code layout

```text
src/specdec_robustness/
  engines/          SGLang HTTP client, optional vLLM adapter, offline simulation
  eval/             dataset manifests, complete histories, exact and human-label scoring
  attacks/          access declarations and bounded user-suffix transformation
  study.py          paired request execution and failure records
  config.py         validated experiment declarations and adapter capability checks
  provenance.py     environment capture and strict JSONL logging
  reporting.py      lifecycle validation, missing outcomes and four-cell comparisons
  stats.py          paired cluster bootstrap, rate intervals and missing-label bounds
  metrics/          acceptance/work ratios, local distribution diagnostics and
                    warmup-separated request-time summaries
  sampling.py       enumerable strict rejection-sampling reference
  contamination.py retained corpus dose, hashes and split checks
  cli.py            offline preflight and explicit execution
  prototype.py      finite greedy checks and immediate failure recording
  prototype_cli.py  frozen token inputs and three-phase collection
  task_prototype.py natural task responses, exact scoring and counter validation
  diagnostic.py     repeated observations and token-disagreement records
  diagnostic_cli.py full frozen replay against historical and current references
configs/            proposed target-only and DFlash2 conditions
scripts/            execution compatibility wrapper and result analysis
tests/             CPU unit and integration tests
docs/              data schema, architecture guidance and readiness
```

The legacy cell sweep and Spec-Bench loader remain available for compatibility. They are excluded from the current research CLI and 2025+ evaluation plan.

## Development

```bash
ruff check src tests scripts
mypy src/specdec_robustness scripts
pytest
```

HTTP integration tests bind only a local loopback socket. The CI workflow targets Python 3.10, 3.11 and 3.12. Its status is separate from the local checks recorded above. [Architecture](ARCHITECTURE.md) describes the interfaces. [Readiness](docs/readiness.md) distinguishes tested code from experiments still to implement.

Apache-2.0. See [LICENSE](LICENSE).
