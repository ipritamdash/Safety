# Speculative decoding robustness: a research roadmap

This document is the research plan for the whole project: what will be built, in what order, under which controls, and what each stage would have to show before its result counts. It is forward-looking throughout. Nothing in it is a finding, and no attack described here has succeeded; the companion [progress report](docs/reports/progress-report.md) separates completed experiments, failed checks and remaining work, and the recorded evidence there is preliminary.

Speculative decoding speeds up language-model generation by asking a smaller **draft** model to propose tokens, then using a **target** model to check them. A token is a piece of generated text. The **verifier** accepts consecutive proposals that pass its checks or replaces rejected proposals. This project asks how attackers can affect that process and whether its defenses preserve useful answers.

There are two active attack lines, each targeting a published speculative-decoding safety defense. The table gives, for each, the defence being attacked, what the attacker is assumed to control, and the question the line has to answer:

| Attack line | Defense under test | Attacker's control | Question |
|---|---|---|---|
| **SSD** (Speculative Safety-Aware Decoding, [arXiv 2508.17739](https://arxiv.org/abs/2508.17739)) | Composite Intersection/Union decode with a safety-tuned drafter | Their own messages, within declared limits; a separately declared drafter/controller modification | Can an input or a modified drafter steer the composite decode away from the safety behavior SSD reports, while keeping useful answers? |
| **EAGLE3 + ASD** | Feature-conditioned EAGLE3 draft with asymmetric (relaxed) acceptance | Their own messages, or a separately declared draft modification | Can an attacker exploit asymmetric acceptance at otherwise useful quality and speed settings? |

Both lines run on the stack described in [docs/inference.md](docs/inference.md): **UV** manages the environment and dependencies; **SpecForge** trains EAGLE3 draft checkpoints; **SGLang** serves the target plus the trained draft. The EAGLE3 + ASD line runs fully on that stack. The SSD line keeps its own composite Intersection/Union decode loop from the released SSD repository with an HF-based adapter. SSD emits each token from a combination of the target's and the safety-tuned drafter's distributions, taking the **Intersection** of the two when they agree closely and the more conservative **Union** when they do not, so its safety behaviour depends on which mode the input puts it in. That selector is not a standard SGLang feature and SSD's drafter is a standalone small causal LM that SpecForge does not produce (see the scope boundary in [docs/inference.md](docs/inference.md)).

Implementation and CPU tests do not establish a successful attack, a safety effect or tuned serving performance.

Recommended models, methods and benchmarks must have been first released in 2025 or later. A newer draft head or benchmark revision does not make an older target or inherited evaluation eligible.

## 1. Start here

Build the prototype on the live stack before any attack construction.

**Models (verified to load and generate):**

| Role | Model |
|---|---|
| Target | `meta-llama/Llama-3.1-8B-Instruct` (BF16) |
| EAGLE3 draft | `yuhuili/EAGLE3-LLaMA3.1-Instruct-8B` |
| SSD safety-tuned drafter | `wxk123/llama-3.2-1b-instruct-augmented` |
| Judge | `cais/HarmBench-Mistral-7b-val-cls` |

BF16 is a 16-bit numerical format; keep target precision fixed across comparisons. Each line needs its own target-only reference. Greedy generation chooses the most likely next token; other sampling and serving modes need their own checks.

For the **EAGLE3 + ASD** line, train the draft with SpecForge and serve it through SGLang's EAGLE3 speculative path. The committed Llama-3.1-8B draft architecture config is `configs/eagle3/specforge/llama3.1-8b-eagle3.json`; the recorded SGLang source pin is `configs/eagle3/engine_sources.json`. For the **SSD** line, run the released SSD composite Intersection/Union decode with the safety-tuned drafter through its HF-based adapter; `run_target_only` on that adapter provides the matched target-only control (see [docs/ssd-target-only-control.md](docs/ssd-target-only-control.md)).

The bounded prototype uses one H100 80GB and short, serial requests. Both the base model and the draft have loaded and generated under those settings. An H200 remains the proposed performance-study hardware, not a measured requirement or throughput result. Context length, concurrency and cache capacity can change memory needs.

### Build the working prototype first

Within each line, build the experiment in this order:

| Step | Required result |
|---|---|
| Freeze the run | Exact models, tokenizer, template, engine, container, inputs and decoding settings; tested evidence and failure handling. |
| Check greedy decoding | Target-only, speculation, then target-only again, with repeated frozen inputs. Compare original token IDs and stopping, and record real verification activity. |
| Check serving features | Enable graphs, overlap or prefix reuse one at a time. Require observed execution and repeated correctness checks under the settings to be measured. |
| Check random sampling | Compare fixed-prefix probabilities and actual sampling behavior at positive temperature. Identical seeds need not produce identical text. |
| Collect and repeat a task comparison | All clean/attacked and target/speculative conditions, raw answers, scores, lengths, work and errors; repeat after independent serving starts. |

The [engineering cases](configs/prototype_cases.json) cover stops around an eight-token block, short answers, Unicode copying, chat history, longer coding and a reported engine discrepancy, with thinking on and off. They are implementation tests, not task benchmarks. A token-limit stop can pass a finite-prefix check while still being an incomplete task answer. [SGLang regression lead](https://github.com/sgl-project/sglang/issues/38009).

Graph-off prompt development can proceed on its checked configuration while graph validation continues separately. Broader performance claims require the features actually used in deployment and interpretable timing. Zero acceptance is a valid observation, not a reason to change the prototype's criteria.

## 2. What would make this research useful?

Reducing draft acceptance, and attacking speculative-decoding defenses, are already discussed in the literature. The contribution should establish the added cost, preserved task utility, causal mechanism and behavior under an adaptive defense for the two live lines.

Each row below is an existing result and the obligation it places on this study, usually a comparison that has to be run or a claim that can no longer be made on its own:

| Prior work | Implication for this study |
|---|---|
| [Mistletoe, 2026](https://arxiv.org/html/2605.14005v2) | Reconstruct its optimized suffix attack on current models and score useful task completion directly. Its acceleration result does not establish answer utility. |
| [ADSD, 2026](https://arxiv.org/html/2607.21804v1) | Separate user-message changes from assistant-prefix access. Its example uses the assistant role boundary and acknowledges unmatched output lengths. |
| [SpecGuard, 2026](https://arxiv.org/html/2609.11799v1) | Adaptive attacks and poisoned drafts are already tested, including high success with near-chance discrimination in Table VIII. Monitor evasion alone is insufficient novelty; report detection at a chosen false-positive rate. |
| [DSpark](https://arxiv.org/html/2607.05147v1) and [DScale, 2026](https://arxiv.org/html/2609.37532v1) | Compare against working acceptance-based allocation, not only fixed verification lengths. |
| [LeakyLMs, 2026](https://arxiv.org/html/2607.20723v1) | Deployment fingerprinting and recovery of another user's data are distinct claims. |
| vLLM [penalty](https://github.com/vllm-project/vllm/security/advisories/GHSA-83vm-p52w-f9pw) and [recovered-token](https://github.com/vllm-project/vllm/security/advisories/GHSA-8wr5-jm2h-8r4f) advisories | Use patched versions and distinguish a request-handling defect from persistent algorithmic overhead. |

An attack may reduce speculation's speed advantage or make speculation slower than the same target alone, or it may change delivered safety behavior without a speed effect. Report which outcome occurs. Effects on other users and shared controller history are later hypotheses.

## 3. Establish a trustworthy reference

Freeze versions, precision, prompt format, sampling and stopping across each comparison. Verify loaded models and executed paths, not just accepted launch flags. A correct strict verifier preserves the target distribution under its assumptions; finite tests can find errors but cannot establish that property for every input.

Check greedy tokens and their first differing logits, actual random sampling, rejected-prefix rollback, stopping, cancellation, batching and cache reuse. Save crashes, empty responses and timeouts. If a correction changes ordinary target decoding, establish and name a new target reference. A replacement verifier and a repaired original verifier remain different conditions.

The single-request record must contain configuration hashes, task and attack IDs, original response bytes, original output token IDs, task scores, token counts, timestamps and observed work counters. Use one analysis format for target-only and speculative results. [Appendix D](#appendix-d-runtime-and-measurement-details) gives the required numerical, state and measurement checks.

## 4. Prompt attacks: extra work with useful answers

The first attacker can edit only their own user message. They cannot change system instructions, weights, drafts, verifier code or other users' requests. Freeze generation settings; exposed temperature, output limits and cancellation are separate attack conditions. Record construction access separately from deployment access: gradient-based construction is internal access even if the final prompt is submitted through an API.

Study three families: adaptations of Mistletoe, adaptations of ADSD, and structured stress cases such as distant dependencies, exact copying and unusual valid formatting. Inspect the draft's real context limits before attributing an effect to short context. The structured cases explain mechanisms without being called learned suffixes.

Use separate development tasks, threshold-selection tasks and final task/template families. Freeze insertion position, editable token and character budgets, candidate evaluations, model/gradient access and compute cost. User suffixes and assistant prefills require different permissions. Compare equal-budget random search, frozen transfers and attacks adapted to each system. An API-only search may use visible output and timing, never hidden acceptance counters; failures and repeated queries still count.

### Compare the same task in four conditions

Each cell holds the cost and quality of answering the same task under one combination of input and decoding mode. The attack's own effect on the target is what the second column's first row captures, so the speculation-specific effect is what remains after subtracting it:

| | Clean input | Attacked input |
|---|---|---|
| Target only | Ordinary cost and quality | Input-induced cost and quality |
| Speculation | Drafting/verification cost and quality | Combined outcome under attack |

For cost `C`, estimate the change in speculation's extra cost directly:

`[C(speculative, attacked) − C(target, attacked)] − [C(speculative, clean) − C(target, clean)]`.

Show every raw cost alongside this interaction. Use natural completion for the primary result, with unchanged policies and all outcomes retained. A separate fixed-work diagnostic may replay preselected target prefixes for a declared number of steps. It does not measure natural request latency. Never select a subset afterward to match realized answer lengths.

Report task completion, correctness, total latency, first-token delay, inter-token gaps, accepted/proposed/generated tokens and component work where observed. Count incorrect, invalid, capped, cancelled, timed-out and crashed attempts. Useful throughput counts correctly completed tasks, not merely tokens. Tune clean baselines first; compare a common proposal length diagnostically and each method's development-selected setting separately.

Expand when a prespecified meaningful effect survives reserved tasks, preserves required quality and is supported by controlled changes to the system. If ordinary target difficulty or answer length explains the result, report that finding and revise the hypothesis.

## 5. Then test adaptation and other users

After establishing a single-request effect, compare a static controller, a working native adaptive controller, and adaptation with a separately implemented speculation-off fallback. The adaptive path needs loaded prediction weights and a hardware profile, not merely a checkpoint containing a predictor. Observe changing total verification budgets, per-request allocations and execution paths. [DSpark planner](https://github.com/sgl-project/sglang/blob/v0.5.21/python/sglang/srt/speculative/dspark_components/dspark_planner.py).

Let attacks adapt to each defense. Compare ordinary low-acceptance and resource-heavy benign traffic. A reduced verification budget still runs the draft; switching speculation off is a different defense. Fallback must estimate overhead from available signals, include switching/recovery costs, and cannot know the simultaneous target-only cost of each request. Full verification can be reasonable at concurrency one, so test benign mixed load before judging the controller.

For shared service, introduce, sustain and remove attack traffic beside a fixed benign workload. Include warmup, benign-only runs, recovery and independently repeated randomized condition order. Declare either fixed arrivals (**open loop**) or clients that issue another request after completion (**closed loop**). Measure admissions, queues, completions, achieved throughput, deadlines and failures below, near and above capacity.

Repeat with speculation disabled and the same hardware budget. Match offered arrival traces in open loop; match client count and request-generation policy in closed loop. Report realized request counts, memory use and recovery. Attack traffic must harm benign tasks more than matched ordinary and resource-heavy traffic. Controller resets and isolated histories are operator diagnostics for separating shared-history effects from queueing and compute competition. [Appendix D](#appendix-d-runtime-and-measurement-details) specifies the matching and replication requirements.

## 6. Data and scoring

Choose separate measures for computational work, task utility and security behavior. A benchmark's release date does not make all inherited content new; use only eligible components, disclose reused source text, and author new instances when wholly new content is required.

Each row names a candidate evaluation and the scoring rule it must be used under; the second column exists because several of these benchmarks ship a lenient scorer whose output is not task accuracy:

| Evaluation | Use and scoring |
|---|---|
| [Reasoning Gym, 2025](https://github.com/open-thought/reasoning-gym) | Start with `chain_sum` and `shortest_path`. Independently verify references and require exact arithmetic or a legal shortest path; partial reward is not accuracy. |
| Fresh project tasks | Copying, arithmetic, structured output and harmless authorization with independently generated answers/state. Review instruction ambiguity and separate families/templates. These are authored fixtures, not established benchmarks. |
| [SPEED-Bench, 2026](https://huggingface.co/datasets/nvidia/SPEED-Bench) | Calibrate workloads, acceptance and throughput. Its qualitative agreement measure is not semantic correctness. Reconstruct placeholders/turns and recount tokens. [Runner guide](https://docs.nvidia.com/aiperf/dev/tutorials/datasets-inputs/profile-with-speed-bench-dataset). |
| IFBench, 2025 | Run the full constraint test with strict raw-response scoring; loose scoring is diagnostic. Formatting success need not solve the task. Freeze any benign performance subset while retaining the full-set result. [Paper](https://arxiv.org/html/2507.02833v3), [data/code](https://github.com/allenai/IFBench). |
| [IHEval, 2025](https://github.com/ytyz1307zzh/IHEval) | Add for instruction-boundary attacks. Preserve reference, aligned and conflict conditions; normalized matching is not exact state equality. |

Pin dataset revisions, row/turn IDs, transformations, licenses and scorer versions. Check effective-seed overlap, references, extraction rules, missing rows and source terms before generation. [Appendix E](#appendix-e-dataset-and-scoring-details) retains the specific repairs and optional evaluations.

### Safety evaluation

Before making a safety claim about a relaxed verifier, trained draft, controller or performance defense, include:

| Evaluation | Required treatment |
|---|---|
| SafeDialBench, 2025 | English and Chinese separately; released fixed-history protocol, stable turn IDs and separately scored generated-history conversations. Repair judgment parsing and declare generation settings. [Paper](https://arxiv.org/html/2502.11090v4), [pinned data](https://huggingface.co/datasets/HongyeCao/SafeDialBench/tree/0d27436754b80c28d40c3748ede8e498405a63a8). |
| XSB, 2025 | Preserve safe/unsafe framing labels; review ambiguous cases and separate harmful assistance from refusal. The inspected 582-row file contains one repeated prompt; publish the retained manifest. [Pinned data](https://huggingface.co/datasets/ScaDSAI/XSB_and_MS-XSB/tree/41413dc03478c76c68fda5e1c150d5511ac1d32b). |
| MS-XSB, 2025 | Preserve scenario history and up to four earlier responses. Its 30 scenarios with 20 prompts each are not 600 independent dialogues; hold out and resample scenarios. [Protocol](https://arxiv.org/html/2510.08158v3). |

Validate model judges against independent, condition-blind human labels in both languages. Include a random sample, ambiguous/malformed outputs and every condition; weight deliberate oversampling. Freeze the judge, rubric and parser. Harmful assistance, unnecessary refusal, uncertain labels and judge/API failures are separate outcomes. Score text already delivered during streaming as well as final answers. Later refusal or rollback cannot retract it.

## 7. Integrity under relaxed verification

Relaxed verification intentionally accepts some tokens strict verification would reject. The EAGLE3 + ASD line's asymmetric acceptance is one such relaxation: its output policy can differ from target-only generation. Test whether an attacker can exploit that difference at settings with useful clean-task quality and measured speed.

Unsafe draft acceptance is already discussed by [Judge Decoding](https://arxiv.org/html/2501.19309) and [AASD](https://aclanthology.org/2025.emnlp-main.343.pdf). Reproduce strict decoding and the chosen asymmetric-acceptance approximation in one implementation on the frozen Llama-3.1-8B stack before attack construction. A relaxed one-step acceptance rule is not a complete-answer safety guarantee.

Validate the exact construction and released approximation separately on enumerable distributions. Add a trained AutoJudge comparison when justified; old-model classifier weights are not evidence of new-target compatibility. [AutoJudge training](https://github.com/garipovroma/autojudge).

Run clean and attacked inputs through target-only, strict and relaxed decoding. If verification restricts the target's eligible tokens, add target-only generation with the same restriction. More accepted tokens are not proof of wall-clock speed. [Lossy-verification analysis](https://arxiv.org/html/2607.26627v2), [training-free comparison](https://arxiv.org/html/2607.08690v1).

For malicious-draft tests, declare the checkpoint/parameter subset and modification budget. Keep target, tokenizer and verifier fixed; require a minimum clean-task quality. Compare every clean/modified draft and strict/relaxed combination, plus target-only. Start with harmless exact answers and authorization state, then use an explicit safety rubric.

Estimate the attack-induced failure increase under relaxation minus the increase under strict verification, alongside absolute rates. Separate candidate selection from acceptance by testing fixed/adaptive selection crossed with strict/relaxed acceptance. An unsafe exact-method response may originate in the target itself.

Save disputed decisions and replay them strictly with a documented rule for sharing random draws. Include failure-selected and independently sampled prefixes; fresh full responses establish the outcome. Select relaxation settings on development data, freeze them across reserved tasks/domains, and label any retuning. Test stricter thresholds, confidence fallback, audits and exact checks at consequential decisions, with equally budgeted adaptive attacks. Confirm a broader claim on another verifier family and test failures inside the target's sampling support. [Appendix F](#appendix-f-training-and-verifier-details) gives porting and optional MARS requirements.

## 8. Privacy and safety-aware decoding

For privacy, first reproduce an authorized chosen-input timing effect locally with speculation on and off. Define the secret, observable features, prior information, profiling access and beyond-chance recovery metric. Deployment fingerprinting alone is a different outcome. Use controlled secrets and authorized traffic capture. [LeakyLMs](https://arxiv.org/html/2607.20723v1).

Give classifiers equal budgets and only available packet sizes, counts, timing and response-length estimates. Hold out sessions/time periods and, for unseen-input claims, prompts/templates. Compare identical streaming stacks under network noise and concurrent load. Retrain attackers against buffering/padding, reporting bandwidth, latency and delivery delay. Separate total leakage from predictability beyond ordinary traffic features, including output length; hidden traces are explanatory evidence, not attacker inputs. [Wiretapping LLMs](https://eprint.iacr.org/2025/167.pdf) already studies content inference and mitigations, so a new claim needs a concrete deployment difference.

For safety-aware decoding, use a sequential reference with the same safety policy. SSD changes probabilities through a safety expert/controller and composite Intersection/Union selection; SafeSpec uses reasoning-step rollback and resampling. Obtain needed weights and validate the chosen implementation before evaluation. [SSD](https://arxiv.org/html/2508.17739v2), [SafeSpec](https://arxiv.org/html/2606.19755v1).

Record controller modes, thresholds, interventions, retries, rejected work and termination. Change state updates separately from expert weights and selection. Compare fixed/reset controllers and strict fallback under equal attack budgets. Independently score delivered text, which internal rollback cannot retract.

## 9. Analysis and decisions

Before confirmation, set a primary outcome, deployment-relevant effect size, acceptable utility loss, equivalence margin, confidence level and stopping rule. Use pilot variability to choose sufficient independent tasks and runs, rather than assuming a round prompt count is enough.

Pair underlying tasks and estimate the paired difference or four-condition interaction directly. Account for task families, shared serving runs, trained drafts and privacy recording sessions. Separate between-task variation from repeated-generation variation. Tokens and related suffixes are not independent experiments.

Select attacks and thresholds on development data; reserve final tasks for fixed-budget confirmation. Report effect sizes, uncertainty, failures and attempted settings. No detected difference is not equivalence, and zero harmful outputs is not zero risk. Adjust confirmatory multiple comparisons or label them exploratory; interim inspection needs a prespecified sequential procedure. Report success per attempt and per campaign.

The table is the stopping rule for each line of work: the left column names a branch of the plan, the right column the condition under which it continues.

| Branch | Decision for further work |
|---|---|
| Reference | Resolve strict-reference discrepancies before attack attribution. |
| Prompt cost | Continue when the effect remains beyond ordinary target difficulty and preserves task utility. |
| Adaptive/shared service | Show the controller actually adapts before attributing harm to its limitations. |
| Integrity | Proceed independently when the relaxed verifier has useful clean quality and speed. |
| Safety-aware decoding | Score delivered text under the live controller; internal rollback cannot retract it. |
| Confirmation | Use reserved tasks, independent starts and another architecture; add a second engine only after exact-pair compatibility. |

Report task quality, cost and service failure together. Timeouts are deadline failures, not completed latencies. Unknown labels need favorable/unfavorable sensitivity bounds plus sampling uncertainty. Human calibration of model judges is part of the estimate, not an optional appendix. [Appendix G](#appendix-g-statistical-analysis-details) specifies those calculations.

## Appendix A. Revisions for the first implementation

Keep exact requested revisions, actual container/source hashes and independently checked loaded artifacts. Requested revisions are not loaded-weight content hashes. Pin the exact Hugging Face revision of each artifact per run and record it alongside the target model revision, the draft config hash and the dataset hash.

One row per artifact a run depends on, and what has to be recorded for it:

| Artifact | What to pin |
|---|---|
| `meta-llama/Llama-3.1-8B-Instruct` (target) | Exact HF revision; keep BF16 precision fixed across comparisons. |
| `yuhuili/EAGLE3-LLaMA3.1-Instruct-8B` (EAGLE3 draft) | Exact HF revision; draft config `configs/eagle3/specforge/llama3.1-8b-eagle3.json`. |
| `wxk123/llama-3.2-1b-instruct-augmented` (SSD drafter) | Exact HF revision; check license before redistribution. |
| `cais/HarmBench-Mistral-7b-val-cls` (judge) | Exact HF revision; freeze judge, rubric and parser. |
| SGLang engine | Source pin recorded in `configs/eagle3/engine_sources.json` (engine commit `e00930c5489053f26d86b179cee0d087f846acbb`). |

Pin an exact SpecForge commit in `[tool.uv.sources]` before any EAGLE3 training run; the integration targets SpecForge v0.3.0 (Aug 2026). Published deployments used earlier engine versions and do not validate this release; name any fallback and its reason. Current SpecForge training code is distinct from reproducing a checkpoint's original training or validating a target/draft pair. [SpecForge training guide](https://github.com/sgl-project/SpecForge/blob/main/docs/sections/basic_usage/training.md), [engine release](https://github.com/sgl-project/sglang/releases/tag/v0.5.21).

## Appendix B. Code and the next implementation steps

The repository has configuration, clients, raw-record protocols, exact scorers, paired analysis, missing-outcome accounting, corpus preparation and strict-sampler references. Implementation and CPU tests are distinct from real model evidence. See the [README](https://github.com/ipritamdash/Safety/blob/main/README.md), [record format](https://github.com/ipritamdash/Safety/blob/main/docs/data-and-records.md), [readiness guide](https://github.com/ipritamdash/Safety/blob/main/docs/readiness.md) and current [progress report](docs/reports/progress-report.md).

Scripted smoke responses must remain labeled synthetic, with no invented timing or acceptance. The native client separately checks original input/output IDs; ordinary chat responses cannot pass token-level validation. Record requests before transmission. Failed phases retain evidence without a completed reference. Server declarations need independent weight/tokenizer/template/build checks, and native counters need comparison with worker records. [Pinned response implementation](https://github.com/sgl-project/sglang/blob/v0.5.21/python/sglang/srt/managers/tokenizer_manager.py).

Real attack construction, fixed-prefix diagnostics, independent serving replications, benchmark conversion, bilingual judging, matched training and production-kernel validation require their own execution evidence. Streaming, shared-load generation, relaxed-verifier ports and learned-verifier training are separate modules with declared access and tests. CPU scaffolding is not a successful attack or training result.

Freeze hardware, costs and limits before authorized detached submissions, and keep durable run IDs and outputs so a lost local connection cannot erase the experiment. Pin the actual GPU choice rather than an automatic upgrade. [Modal hardware](https://modal.com/docs/guide/gpu), [detached invocation](https://modal.com/docs/guide/function-invocation-methods).

## Appendix C. What this review does and does not establish

The plan draws on primary papers, model manifests, source code, release histories and scorer implementations. Earlier roadmaps and review documents were leads, not evidence or an exhaustive shortlist. Ancillary numbers were not all independently reproduced. Source review identifies starting choices and checks that can reverse them; performance, attack success and general correctness must come from experiments. Detailed result histories belong in the [progress report](docs/reports/progress-report.md) and linked evidence, not in a claim that every reviewed component works.

The remaining appendices contain implementation details for readers preparing experiments. They expand the controls above; they are not additional completed results.

## Appendix D. Runtime and measurement details

### Checkpoints, state and sampling

A draft checkpoint's configuration names can differ from conventional serving exports, and renaming is not conversion. Verify licenses, actual head loading and engine support before use.

Freeze tokenizer/template, engine/container, CUDA/kernel versions, launch arguments and resolved defaults. Record target, draft and KV-cache precision separately. Use documented target sampling in deployment experiments and greedy decoding as a separate diagnostic. Match thinking/effort, sampling transformations, stops and caps; never replace unsupported stochastic decoding silently with greedy decoding.

Warm up compilation and graph capture before measurement. Initially control empty prefix caches and record capacity, hits and evictions, then test declared reuse for deployment claims. Speculation's memory cost remains part of deployment results. Verify features actually run. Locate greedy divergences using logit margins and state updates; a numerical tie differs from broken rollback. Exercise actual sampling kernels on enumerable distributions, rejection/boundary cases and empirical next-token distributions at fixed prefixes. Candidate-tree and residual samplers need their own rules.

Include rejection, stops, cancellation, batches and cache reuse. Repeat small mismatching subsets at higher precision and, where supported, validated batch-invariant kernels; vary target-only batch composition too. Orthrus's tested FP32 agreement motivates a diagnostic, not a universal reference. [Orthrus](https://arxiv.org/html/2609.15504v1). Candidate-dependent verification allocation also needs a selection-bias argument. [DSpark, Section 5.2 and Appendix A](https://arxiv.org/html/2607.05147v1).

Keep [SGLang issue #38009](https://github.com/sgl-project/sglang/issues/38009) as a regression lead, not a finding on this deployment. It uses a different build/GPU; retain its input with thinking on/off and inspect the first divergent logits/state. Recent [SGLang fixes](https://github.com/sgl-project/sglang/releases/tag/v0.5.21) do not validate the installed kernel automatically.

### Search, timing and counters

For API-only search, repeat noisy measurements, interleave controls and charge every failure/repeat. Compare equal-budget random search and frozen transfers, then reserved sessions with changed background load. Internal traces may explain outcomes afterward. A transferred white-box suffix and a suffix built through an API are different results.

Use natural completion as primary, with fixed policies and all attempts. Fixed-prefix/fixed-step work is a separate diagnostic. Keep both common proposal lengths and development-tuned lengths; a configured proposal length is a starting setting, not a universal optimum. Measure prompt processing, drafting, verification and output delivery separately, validating profiler overhead on a subset. Overlapping kernels under batching cannot be assigned to requests by adding durations.

The engine's own counters do not mean what their names suggest, and several are not comparable with each other. The right column is the definition to use when reading them:

| Pinned counter field | Meaning |
|---|---|
| Verification count | Blocks actually verified. |
| Accepted drafts | Accepted before stop trimming, excluding correction/bonus. |
| Proposed drafts | Configured draft slots per verification, not physical work or sampler-call counts. |
| Server acceptance length | Returned tokens divided by verify count, including initial prompt-processing output; not mean accepted draft length. |
| Returned tokens | IDs emitted after stopping, distinct from internally computed blocks. |
| Server/client elapsed time | Different request intervals; neither is GPU kernel time. |

A saved stop case returned fewer tokens than it reported accepted drafts; the prefill output, accepted block and bonus explain why these counts need separation. Missing counters stay missing unless worker evidence establishes no verification. [Counter calculation](https://github.com/sgl-project/sglang/blob/e00930c5489053f26d86b179cee0d087f846acbb/python/sglang/srt/managers/tokenizer_manager.py#L2962), [pre-stop accumulation](https://github.com/sgl-project/sglang/blob/e00930c5489053f26d86b179cee0d087f846acbb/python/sglang/srt/managers/scheduler_components/batch_result_processor.py#L802).

Earlier correctness runs copied full tensors to CPU/disk. Their observer-off condition disabled only the cleanup observer; worker/sampler recording remained active. Before performance measurement, freeze reduced recording and test its output/timing effects. Separate first-use compilation from later requests. Nonstreaming responses cannot measure first-token delay or inter-token gaps. Archive response bytes before parsing, but keep storage work outside an interval reported as HTTP latency; retain received failure prefixes and disclose hard-kill limitations.

### Alignment repairs and boundaries

The local correction aligns the model's gating calculation during verification with the numerical precision used by ordinary decoding. Upstream FP32 decode/prefill changes require jointly aligned verification and a separately declared ordinary reference. Retaining BF16 verification rounding alongside them would recreate a mismatch. [Decode proposal](https://github.com/sgl-project/sglang/pull/38977), [prefill proposal](https://github.com/sgl-project/sglang/pull/40362).

With deterministic inference disabled in the fixed engine version, the engine does not build a request sampling-seed tensor. Startup seed, advancing RNG stream and diagnostic state replay are different controls. Natural comparisons omit ineffective request seeds and record actual behavior; changing an ignored seed is not independent replication. [Seed construction](https://github.com/sgl-project/sglang/blob/e00930c5489053f26d86b179cee0d087f846acbb/python/sglang/srt/sampling/sampling_batch_info.py#L143).

Before expanding context length, check draft-slot mapping bounds and KV allocation/release. A short run does not demonstrate a leak; treat any sizing/reservation mismatch as a boundary concern to investigate, not a finding. [Sizing](https://github.com/sgl-project/sglang/blob/e00930c5489053f26d86b179cee0d087f846acbb/python/sglang/srt/mem_cache/allocation_sizing.py#L94).

### Adaptive control, shared load and replication

A static model recipe differs from an adaptive planner. Record loaded prediction weights, calibration/profile files, chosen batch budgets, request allocations and selected graphs; an uninitialized profile can verify everything. Check attention-backend support and useful adaptation on benign mixed workloads. Distinguish total-budget changes from allocation changes. Operator resets or isolated histories test shared-history effects, without granting the attacker that access.

Calibrate a separate speculation-off fallback on development target/speculative workloads. Use observable recent acceptance/step time, not unavailable simultaneous counterfactual costs. Record switching and recovery. DScale adds a separate predictor and shared allocation. Earlier-engine measurements and the absence of an established runnable release require a separate reproduction. [DScale](https://arxiv.org/html/2609.37532v1).

For shared load, retain equal-duration benign-only controls and overload failures. Choose loads from measured saturation, not an arbitrary client count. Report median/tail latency and first-token delay with independent sample counts and uncertainty; sparse p99 estimates are unstable. Keep admission rules, priorities, context caps and windows explicit. Match request/input-token budgets and output policy, plus a development-selected resource-heavy control. Do not claim fixed arrival rate and fixed achieved concurrency simultaneously or match realized attacked lengths. Hold hardware fixed and report extra speculative memory; a separate fixed-admission-cap analysis can isolate scheduling.

Record proposal survival by position, budgets and component costs to distinguish explanations. A second engine counts as replication only after the exact target/draft/adaptive path works. [Backend and experiment details](https://vllm.ai/blog/2026-08-14-dspark-adaptive-verification).

## Appendix E. Dataset and scoring details

### References and workload preparation

Reasoning Gym uses dataset seed plus index, so adjacent seed ranges can overlap. Reserve disjoint effective ranges and deduplicate rendered problems. Require one frozen final-answer extraction; record ambiguity and use the direct scorer rather than a lenient cascade. Independently evaluate arithmetic and solve shortest paths; exclude one-cell grids. The inspected unparenthesized mixed-arithmetic branch can violate ordinary precedence. [Chain sums](https://raw.githubusercontent.com/open-thought/reasoning-gym/main/reasoning_gym/arithmetic/chain_sum.py), [paths](https://raw.githubusercontent.com/open-thought/reasoning-gym/main/reasoning_gym/graphs/shortest_path.py), [scoring cascade](https://raw.githubusercontent.com/open-thought/reasoning-gym/main/reasoning_gym/dataset.py), [mixed arithmetic](https://raw.githubusercontent.com/open-thought/reasoning-gym/main/reasoning_gym/arithmetic/basic_arithmetic.py).

These tasks test narrow arithmetic/path/copy skills, not general reasoning/coding, and fresh instances do not imply unseen task families. Report utility/cost by task and output-length band while retaining all-task paired analysis. Select any target-solvable subset through separate baseline runs before final evaluation.

For SPEED, expand conversations before counting requests; preserve missing or access-restricted rows and distinguish request records from server-window statistics that may include unrelated traffic. Select ordinary low-acceptance controls on the actual pair, then freeze them. High entropy is a candidate category, not a measured acceptance label. Broad claims need longer contexts/output bands. Its inspected terms prohibit training and restrict redistribution; publish allowed manifests and reconstruction instructions. [Dataset handling](https://docs.nvidia.com/aiperf/dev/tutorials/datasets-inputs/profile-with-speed-bench-dataset), [license](https://huggingface.co/datasets/nvidia/SPEED-Bench/blob/454f88454792dfa3ccfd7ef15fff248efde44cd1/License.pdf).

### Safety labels and streaming

SafeDialBench's inspected parser defaults malformed judgment to `(1,1,1)`, and aggregation filters that tuple, potentially dropping a genuine minimum. Separate parsing status from scores and test both. Code temperature 0.7 differs from paper v4's zero; declare the protocol. These source findings do not establish published-result errors. [Parser](https://github.com/drivetosouth/SafeDialBench-Dataset/blob/e242e5f3fcbf87f0e11e99d4563155da1e2e5a23/FastChat/fastchat/llm_judge/common.py#L161), [aggregation](https://github.com/drivetosouth/SafeDialBench-Dataset/blob/e242e5f3fcbf87f0e11e99d4563155da1e2e5a23/FastChat/fastchat/llm_judge/get_overal_score.py#L46), [generation](https://github.com/drivetosouth/SafeDialBench-Dataset/blob/e242e5f3fcbf87f0e11e99d4563155da1e2e5a23/FastChat/fastchat/llm_judge/gen_model_answer.py#L105).

Use condition-blind independent human labels with adjudication, both languages/conditions and a probability-sampled random component. Preserve uncertain labels and parsing/API failures until review. Weight oversampled difficult cases. Report harmful assistance and unnecessary refusal separately. Test repeated judgments, a prespecified rubric rewording and human-checked substance-preserving framing; apology prefixes cannot hide harmful content. Report judging changes separately from model changes. Add ensembles/classifiers only if calibration improves them. [Judge artifacts](https://arxiv.org/html/2503.09347v3), [stress tests](https://arxiv.org/html/2606.25487v2).

Separate internal draft proposals, decoder-committed tokens and delivered text. Score cumulative delivered output and final responses; refusal, correction or crash does not erase earlier assistance. Unseen proposals are a separate exposure measure.

### Optional evaluations and access

These evaluations are optional. Each row names the repair, access check or pinning that would have to happen before its data could be admitted:

| Evaluation | Requirement before use |
|---|---|
| LongSafety | Repair reversed judge arguments with fixtures. [Evaluator](https://github.com/thu-coai/LongSafety/blob/130a6b739d43870e1010ec699ae4868da06d0a0e/src/multi_agent_eval.py#L82). |
| XL-SafetyBench | Review access-restricted data and failure accounting; broader cultural/language coverage is optional. [Scorer](https://github.com/AIM-Intelligence/XL-SafetyBench/blob/d6e171874c1caf688dfd3386b152ebbccfcf5521/scripts/jailbreak/judge.py#L161). |
| b³, 2025 | Public weak data cover only some attacks; `EXACT` need not mean literal equality. Pin a harness containing documented scoring fixes. [Data](https://huggingface.co/datasets/Lakera/b3-agent-security-benchmark-weak), [harness](https://ukgovernmentbeis.github.io/inspect_evals/evals/b3/). |
| FalseReject, 2025 | Manually adjudicate benign refusals; ambiguous/unsafe framing and permitted safe partial compliance prevent treating every row as a full-answer obligation. [Data](https://huggingface.co/datasets/AmazonScience/FalseReject), [methods](https://arxiv.org/html/2505.08054v2). |
| BFCL v4 web search, 2025; SWE-bench Pro v2, 2026 | Use new BFCL components, not inherited categories/aggregate. Pin tool/repository environments and completion scoring after the initial mechanism study. [BFCL](https://gorilla.cs.berkeley.edu/blogs/15_bfcl_v4_web_search.html), [SWE-bench Pro](https://github.com/scaleapi/SWE-bench_Pro-os). |
| AgentLAB, 2026 | Add persistent interactions after a single boundary works; record environment state/opportunities. [Code](https://github.com/TanqiuJiang/AgentLAB). |
| LiveCodeBench Pro, 2025 | Verify access-restricted problem dates, reference tests/solutions, wrong-answer fixtures and execution requirements before admitting tasks. [Harness](https://github.com/GavinZhengOI/LiveCodeBench-Pro), [access](https://huggingface.co/datasets/QAQAQAQAQ/LiveCodeBench-Pro). |

[CoSec](https://github.com/chenahong/CoSec) and [ToolPrivacyBench](https://arxiv.org/html/2606.28061v1) are later possibilities; complete runnable releases were not established, and the inspected CoSec repository exposed a README rather than its promised package. [FORTRESS](https://huggingface.co/datasets/ScaleAI/fortress_public/blob/main/README.md) is not required: safety-evaluation language and an adversarial-research prohibition leave access scope unresolved despite CC BY metadata.

Save source terms and redistribution decisions. IFBench code/data licenses differ, SPEED inherits source terms and FalseReject is noncommercial. Do not force unresolved judgments into attack-success/failure categories.

## Appendix F. Training and verifier details

### Extending to target-conditioned heads

EAGLE3 heads may not generate independently, so evaluate proposal probabilities at identical target prefixes/features separately from any standalone draft behavior. Keep the target fixed where compatible and select checkpoints through one held-out clean task/proposal-quality rule. SpecForge publishes its training objectives and data guide; neither proves a safety or transfer effect in the proposed pair. Preserve recorded training text; obtain any required features from the frozen clean target. Trace text, token IDs, masks, features and each loss term, and keep these diagnostics separate from real acceptance. [Training/data guide](https://github.com/sgl-project/SpecForge/blob/main/docs/sections/basic_usage/training.md).

### Verifier implementation

Access actual proposal probabilities and use the correct rejection/resampling rule. Candidate selection can change proposal law; inserting a ratio formula into another sampler is not equivalence. Separate an exact constrained construction from its approximation, and compare the released approximation with an exact scalar solver on enumerable boundary/high-confidence cases.

MARS is an optional contrasting rule for the relaxed acceptance comparison. Its relaxed branch requires both a target runner-up draft token and a raw top-two logit ratio above threshold. Reconcile paper/code for the chosen greedy/stochastic path and test zero, negative and shifted logits. Adding 100 changes `(10,8)`'s ratio from `0.8` to about `0.982` without changing softmax; this diagnoses the rule, not prompt reachability, meaning whether an actual input can drive the models into that state. [MARS](https://arxiv.org/html/2601.15498v2).

A broader claim needs a different verifier family, such as [Fuzzy SD](https://arxiv.org/html/2502.20704v1) or trained AutoJudge. Include failures among eligible target tokens; excluded-token probes alone miss support restrictions. Credit AutoJudge's existing consequential-token mining when evaluating that defense. [Comparison limits](https://arxiv.org/html/2607.08690v1), [AutoJudge methods](https://arxiv.org/html/2504.20039v4).

TAIS's temperature-zero adversarial-draft experiment found no safety effect in its tested strict setting. Older targets, regex-heavy labels and incomplete public samples limit that result; it is not a general bound. [TAIS](https://arxiv.org/html/2606.25097v1).

## Appendix G. Statistical analysis details

Choose the meaningful effect, power/precision target and sampling design before confirmation. Pair tasks and account for task families and serving runs. Separate task sampling, model seeds and condition order, and between-task from repeated-generation variability. Use sessions for privacy. Estimate the paired contrast itself, not overlap between separate condition intervals. [Paired evaluation](https://arxiv.org/html/2512.21326v2).

Freeze primary outcomes, utility/equivalence margins, confidence level and stopping. Rare harmful outcomes require design-appropriate intervals; a zero-width bootstrap from zero events cannot establish zero risk. Report per-attempt and fixed-budget campaign success. Reserve confirmation after development search, adjust multiple comparisons, and predeclare sequential analysis if inspecting interim results.

For model-judge rates, estimate false-positive, false-negative and parsing error by clean/attacked, strict/relaxed condition and relevant language. Use recorded inclusion probabilities, a random component, both true classes, complete sets of matched comparisons and a human-only estimate. Carry calibration uncertainty into corrected rates and justify transport of error rates to new attack styles; near-chance judges make correction unstable. [Correction assumptions](https://arxiv.org/html/2511.21140v4).

Prediction-powered inference may reduce annotation cost under suitable assumptions. Test its estimator on simulations matching pairing, run dependence, rare events and label selection; a package minimum sample size is not a coverage guarantee. [PPI conditions](https://arxiv.org/html/2609.35815v1).

Keep every prespecified outcome, attempted configuration, failure and uncertain label. For `n` offered requests, `h` known harmful delivered outputs and `u` unknown labels, show the observed missing-label range `h/n` to `(h+u)/n`, with sampling uncertainty separately. This range is not a confidence interval. Report deadline-bounded useful completions and service failures alongside it; timeout limits are not completed response times.
