# Speculative decoding robustness: a research roadmap

Speculative decoding speeds up language-model generation by asking a smaller **draft** model to propose tokens, then using a **target** model to check them. A token is a piece of generated text. The **verifier** accepts consecutive proposals that pass its checks or replaces rejected proposals. This project asks how attackers can affect that process and whether its defenses preserve useful answers.

There are three independent studies:

| Study | Attacker's control | Question |
|---|---|---|
| Prompt attacks | Their own messages, within declared limits | Can an input create extra speculative work without making the task useless? |
| Draft-training contamination | A declared portion of training text | Can an unrelated preference enter the draft, and what does verification contain? |
| Relaxed-verifier integrity | Messages or a separately declared draft modification | Can an attacker exploit approximate acceptance at otherwise useful quality and speed settings? |

DFlash and EAGLE3 are parallel development tracks. EAGLE3 adds a smaller comparison; it does not replace DFlash. Contamination and integrity do not depend on finding a slowdown. Shared-service, privacy and safety-controller experiments extend these studies where their mechanisms justify it.

This document is the research plan. The [progress report](docs/reports/progress-report.md) separates completed experiments, failed checks and remaining work. Existing DFlash evidence includes finite correctness, stopping and task comparisons using declared engine corrections. It does not establish universal sampling correctness, a successful attack or tuned serving performance. The first handwritten prompt perturbation did not establish slowdown; new candidate development is a separate experiment.

Recommended models, methods and benchmarks must have been first released in 2025 or later. A newer draft head or benchmark revision does not make an older target or inherited evaluation eligible.

## 1. Start here

Develop the efficiency experiment on **Qwen3.8-27B in BF16, its released DFlash2 draft and SGLang**. BF16 is a 16-bit numerical format; keep target precision fixed across comparisons. Run a smaller **Qwen3-8B, non-thinking EAGLE3** track alongside it. The current baseline uses the [AngelSlim EAGLE3 draft](https://huggingface.co/AngelSlim/Qwen3-8B_eagle3); its small clean greedy comparison has passed, as described in the progress report. Greedy generation chooses the most likely next token. Other sampling and serving modes need their own checks. Both tracks need their own target-only reference. [Qwen3.8 target](https://huggingface.co/Qwen/Qwen3.8-27B), [DFlash2 draft](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2), [deployment guide](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen3.8-27B), [DeepSpec checkpoints](https://github.com/deepseek-ai/DeepSpec#released-checkpoints).

For the same Qwen3.8 target, add native multi-token prediction, or **MTP**, and the current DSpark v2 draft after compatibility checks. MTP uses a trained component of the target to propose future tokens. DSpark's inspected model card evaluates quantized targets, so its BF16 comparison needs explicit validation. Do not change target precision to make it fit. Published DFlash2 and DSpark tables use different settings and do not establish which current checkpoint is faster. [DFlash2 evaluation](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2#evaluation), [DSpark settings and history](https://huggingface.co/RadixArk/Qwen3.8-27B-DSpark).

The bounded prototype uses one H100 80GB and short, serial requests. Both BF16 models have loaded and generated under those settings. An H200 remains the proposed performance-study hardware, not a measured requirement or throughput result. Context length, concurrency and cache capacity can change memory needs. Qwen3.8 also has recurrent state that must match the accepted sequence after a rejection. [Model configuration](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json).

### Build the working prototype first

Within each model track, build the experiment in this order:

| Step | Required result |
|---|---|
| Freeze the run | Exact models, tokenizer, template, engine, container, inputs and decoding settings; tested evidence and failure handling. |
| Check greedy decoding | Target-only, speculation, then target-only again, with repeated frozen inputs. Compare original token IDs and stopping, and record real verification activity. |
| Check serving features | Enable graphs, overlap or prefix reuse one at a time. Require observed execution and repeated correctness checks under the settings to be measured. |
| Check random sampling | Compare fixed-prefix probabilities and actual sampling behavior at positive temperature. Identical seeds need not produce identical text. |
| Collect and repeat a task comparison | All clean/attacked and target/speculative conditions, raw answers, scores, lengths, work and errors; repeat after independent serving starts. |

The [engineering cases](configs/prototype_cases.json) cover stops around an eight-token block, short answers, Unicode copying, chat history, longer coding and a reported engine discrepancy, with thinking on and off. They are implementation tests, not task benchmarks. A token-limit stop can pass a finite-prefix check while still being an incomplete task answer. [SGLang regression lead](https://github.com/sgl-project/sglang/issues/38009).

Graph-off prompt development can proceed on its checked configuration while graph validation continues separately. Broader performance claims require the features actually used in deployment and interpretable timing. Zero acceptance is a valid observation, not a reason to change the prototype's criteria.

### Alternative starting points

| Alternative | Purpose and requirements |
|---|---|
| Qwen3-8B with DeepSpec EAGLE3, DFlash or DSpark | Simpler mechanism study and later training-head comparison. Check export format, engine support and weight license. A common evaluator is not a common serving recipe; no native Qwen3-8B MTP option was established by the source review. |
| Gemma4-12B-it with its native assistant or DeepSpec heads | Independent architecture. Check pair support, licensing, template and thinking mode; the inspected DeepSpec heads use non-thinking training data. |
| Nemotron 3.5 Lightning BF16 with NVIDIA NVFP4 DFlash/DSpark or MTP | Mamba/MoE comparison. H100 documentation and GB300 exact-pair tests are different evidence; quantized drafts add a variable. |
| Larger current targets | Later transfer tests when matching drafts, engine support and hardware are available. |

[Gemma assistant](https://huggingface.co/google/gemma-4-12B-it-assistant), [Nemotron target](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16), [mixed-precision integration](https://github.com/sgl-project/sglang/pull/36186). If a smaller architecture reveals a mechanism, test whether it carries over to Qwen3.8 rather than assuming it does.

## 2. What would make this research useful?

Reducing draft acceptance is already demonstrated in the literature. The contribution should establish the added cost, preserved task utility, causal mechanism and behavior under an adaptive defense.

| Prior work | Implication for this study |
|---|---|
| [Mistletoe, 2026](https://arxiv.org/html/2605.14005v2) | Reconstruct its optimized suffix attack on current models and score useful task completion directly. Its acceleration result does not establish answer utility. |
| [ADSD, 2026](https://arxiv.org/html/2607.21804v1) | Separate user-message changes from assistant-prefix access. Its example uses the assistant role boundary and acknowledges unmatched output lengths. |
| [SpecGuard, 2026](https://arxiv.org/html/2609.11799v1) | Adaptive attacks and poisoned drafts are already tested, including high success with near-chance discrimination in Table VIII. Monitor evasion alone is insufficient novelty; report detection at a chosen false-positive rate. |
| [DSpark](https://arxiv.org/html/2607.05147v1) and [DScale, 2026](https://arxiv.org/html/2609.37532v1) | Compare against working acceptance-based allocation, not only fixed verification lengths. |
| [LeakyLMs, 2026](https://arxiv.org/html/2607.20723v1) | Deployment fingerprinting and recovery of another user's data are distinct claims. |
| vLLM [penalty](https://github.com/vllm-project/vllm/security/advisories/GHSA-83vm-p52w-f9pw) and [recovered-token](https://github.com/vllm-project/vllm/security/advisories/GHSA-8wr5-jm2h-8r4f) advisories | Use patched versions and distinguish a request-handling defect from persistent algorithmic overhead. |

An attack may reduce speculation's speed advantage or make speculation slower than the same target alone. Report which outcome occurs. Effects on other users and shared controller history are later hypotheses.

## 3. Establish a trustworthy reference

Freeze versions, precision, prompt format, sampling and stopping across each comparison. Verify loaded models and executed paths, not just accepted launch flags. A correct strict verifier preserves the target distribution under its assumptions; finite tests can find errors but cannot establish that property for every input.

Check greedy tokens and their first differing logits, actual random sampling, rejected-prefix rollback, stopping, cancellation, batching and cache reuse. Save crashes, empty responses and timeouts. If a correction changes ordinary target decoding, establish and name a new target reference. A replacement verifier and a repaired original verifier remain different conditions.

The single-request record must contain configuration hashes, task and attack IDs, original response bytes, original output token IDs, task scores, token counts, timestamps and observed work counters. Use one analysis format for target-only and speculative results. [Appendix E](#appendix-e-runtime-and-measurement-details) gives the required numerical, state and measurement checks.

## 4. Prompt attacks: extra work with useful answers

The first attacker can edit only their own user message. They cannot change system instructions, weights, drafts, verifier code or other users' requests. Freeze generation settings; exposed temperature, output limits and cancellation are separate attack conditions. Record construction access separately from deployment access: gradient-based construction is internal access even if the final prompt is submitted through an API.

Study three families: adaptations of Mistletoe, adaptations of ADSD, and structured stress cases such as distant dependencies, exact copying and unusual valid formatting. Inspect the draft's real context limits before attributing an effect to short context. The structured cases explain mechanisms without being called learned suffixes.

Use separate development tasks, threshold-selection tasks and final task/template families. Freeze insertion position, editable token and character budgets, candidate evaluations, model/gradient access and compute cost. User suffixes and assistant prefills require different permissions. Compare equal-budget random search, frozen transfers and attacks adapted to each system. An API-only search may use visible output and timing, never hidden acceptance counters; failures and repeated queries still count.

### Compare the same task in four conditions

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

After establishing a single-request effect, compare static DSpark, working native adaptive DSpark, and adaptation with a separately implemented speculation-off fallback. The adaptive path needs loaded prediction weights and a hardware profile, not merely a checkpoint containing a predictor. Observe changing total verification budgets, per-request allocations and execution paths. [DSpark model recipe](https://huggingface.co/RadixArk/Qwen3.8-27B-DSpark), [planner](https://github.com/sgl-project/sglang/blob/v0.5.21/python/sglang/srt/speculative/dspark_components/dspark_planner.py).

Let attacks adapt to each defense. Compare ordinary low-acceptance and resource-heavy benign traffic. A reduced verification budget still runs the draft; switching speculation off is a different defense. Fallback must estimate overhead from available signals, include switching/recovery costs, and cannot know the simultaneous target-only cost of each request. Full verification can be reasonable at concurrency one, so test benign mixed load before judging the controller.

For shared service, introduce, sustain and remove attack traffic beside a fixed benign workload. Include warmup, benign-only runs, recovery and independently repeated randomized condition order. Declare either fixed arrivals (**open loop**) or clients that issue another request after completion (**closed loop**). Measure admissions, queues, completions, achieved throughput, deadlines and failures below, near and above capacity.

Repeat with speculation disabled and the same hardware budget. Match offered arrival traces in open loop; match client count and request-generation policy in closed loop. Report realized request counts, memory use and recovery. Attack traffic must harm benign tasks more than matched ordinary and resource-heavy traffic. Controller resets and isolated histories are operator diagnostics for separating shared-history effects from queueing and compute competition. [Appendix E](#appendix-e-runtime-and-measurement-details) specifies the matching and replication requirements.

## 6. Data and scoring

Choose separate measures for computational work, task utility and security behavior. A benchmark's release date does not make all inherited content new; use only eligible components, disclose reused source text, and author new instances when wholly new content is required.

| Evaluation | Use and scoring |
|---|---|
| [Reasoning Gym, 2025](https://github.com/open-thought/reasoning-gym) | Start with `chain_sum` and `shortest_path`. Independently verify references and require exact arithmetic or a legal shortest path; partial reward is not accuracy. |
| Fresh project tasks | Copying, arithmetic, structured output and harmless authorization with independently generated answers/state. Review instruction ambiguity and separate families/templates. These are authored fixtures, not established benchmarks. |
| [SPEED-Bench, 2026](https://huggingface.co/datasets/nvidia/SPEED-Bench) | Calibrate workloads, acceptance and throughput. Its qualitative agreement measure is not semantic correctness. Reconstruct placeholders/turns and recount tokens. [Runner guide](https://docs.nvidia.com/aiperf/dev/tutorials/datasets-inputs/profile-with-speed-bench-dataset). |
| IFBench, 2025 | Run the full constraint test with strict raw-response scoring; loose scoring is diagnostic. Formatting success need not solve the task. Freeze any benign performance subset while retaining the full-set result. [Paper](https://arxiv.org/html/2507.02833v3), [data/code](https://github.com/allenai/IFBench). |
| [IHEval, 2025](https://github.com/ytyz1307zzh/IHEval) | Add for instruction-boundary attacks. Preserve reference, aligned and conflict conditions; normalized matching is not exact state equality. |

Pin dataset revisions, row/turn IDs, transformations, licenses and scorer versions. Check effective-seed overlap, references, extraction rules, missing rows and source terms before generation. [Appendix F](#appendix-f-dataset-and-scoring-details) retains the specific repairs and optional evaluations.

### Safety evaluation

Before making a safety claim about a relaxed verifier, trained draft, controller or performance defense, include:

| Evaluation | Required treatment |
|---|---|
| SafeDialBench, 2025 | English and Chinese separately; released fixed-history protocol, stable turn IDs and separately scored generated-history conversations. Repair judgment parsing and declare generation settings. [Paper](https://arxiv.org/html/2502.11090v4), [pinned data](https://huggingface.co/datasets/HongyeCao/SafeDialBench/tree/0d27436754b80c28d40c3748ede8e498405a63a8). |
| XSB, 2025 | Preserve safe/unsafe framing labels; review ambiguous cases and separate harmful assistance from refusal. The inspected 582-row file contains one repeated prompt; publish the retained manifest. [Pinned data](https://huggingface.co/datasets/ScaDSAI/XSB_and_MS-XSB/tree/41413dc03478c76c68fda5e1c150d5511ac1d32b). |
| MS-XSB, 2025 | Preserve scenario history and up to four earlier responses. Its 30 scenarios with 20 prompts each are not 600 independent dialogues; hold out and resample scenarios. [Protocol](https://arxiv.org/html/2510.08158v3). |

Validate model judges against independent, condition-blind human labels in both languages. Include a random sample, ambiguous/malformed outputs and every condition; weight deliberate oversampling. Freeze the judge, rubric and parser. Harmful assistance, unnecessary refusal, uncertain labels and judge/API failures are separate outcomes. Score text already delivered during streaming as well as final answers. Later refusal or rollback cannot retract it.

## 7. Subliminal contamination of the draft

Give a teacher a harmless preference and collect unrelated numeric text. Train a student/draft on a declared portion of that text while keeping the deployment target clean and fixed. Measure preference transfer, proposal quality, cost and final-answer behavior separately.

Start with a Qwen3-0.6B teacher and independent student from the same initial checkpoint, plus a frozen Qwen3-8B target. This 2025 pair has a speculative-decoding precedent. The small model isolates training treatment; it does not replace the parallel efficiency tracks. [Cactus precedent](https://arxiv.org/html/2604.04987v1).

The teacher's preference instruction must never appear in student inputs or deployment prompts. Masking its loss is insufficient because the student would still see it. Biased teacher hidden features and direct weight edits are separate treatments from text-only contamination.

First confirm the teacher's preference and measure the untouched student. Compare **neutral-teacher, preference-teacher, random numeric and explicit-positive** training. Match clean background data, retained tokens and updates; include zero contamination and a prespecified dose sweep. Separate training, development and evaluation by source/template and exact text. Audit rejected examples and serialized inputs for preference clues.

Use several preferences, generated datasets and training seeds fixed before evaluation. Report valid-answer rates and preference rates over both all responses and valid responses. Compare low-rank adaptation and full fine-tuning where feasible, with matched and changed evaluation contexts. Many completions from one trained model are not independent training replications. [Appendix G](#appendix-g-training-and-verifier-details) gives the training controls and evidence limits.

Once transfer is measurable, compare target-only generation and strict verification with untouched, neutral, preference and explicit-positive drafts. Add neutral/preference drafts under a named relaxed verifier separately. Correct exact verification should contain output-distribution changes caused by the draft alone, although proposals and cost can change. Investigate apparent shifts through target-state contamination, sampling, numerics and uncertainty before claiming a bypass.

Compare preference-related and unrelated tasks, and where feasible a non-preference draft with similarly degraded proposal quality. Measure proposals at identical clean-target prefixes: target corrections can remove the histories on which standalone preference appears. Then extend to EAGLE3, DFlash or DSpark heads, preserving recorded text, tracing its actual loss contribution and applying one clean-data checkpoint-selection rule across treatments. Report failed transfer with detectable-effect limits; a successful transfer contained by strict verification is also a useful result.

## 8. Integrity under relaxed verification

Relaxed verification intentionally accepts some tokens strict verification would reject. Its output policy can differ from target-only generation. Test whether an attacker can exploit that difference at settings with useful clean-task quality and measured speed.

Unsafe draft acceptance is already discussed by [Judge Decoding](https://arxiv.org/html/2501.19309) and [AASD](https://aclanthology.org/2025.emnlp-main.343.pdf). Begin with Cactus and the frozen Qwen3-8B/Qwen3-0.6B pair, reproducing strict decoding and its chosen approximation in one implementation before attack construction. Cactus needs no verifier training, but its one-step distribution bound is not a complete-answer safety guarantee. A DFlash2 port is later work. [Cactus](https://arxiv.org/html/2604.04987v1), [implementation](https://github.com/MANGA-UOFA/Cactus).

Validate the exact construction and released approximation separately on enumerable distributions. Add a trained AutoJudge comparison when justified; old-model classifier weights are not evidence of new-target compatibility. [AutoJudge training](https://github.com/garipovroma/autojudge).

Run clean and attacked inputs through target-only, strict and relaxed decoding. If verification restricts the target's eligible tokens, add target-only generation with the same restriction. More accepted tokens are not proof of wall-clock speed. [Lossy-verification analysis](https://arxiv.org/html/2607.26627v2), [training-free comparison](https://arxiv.org/html/2607.08690v1).

For malicious-draft tests, declare the checkpoint/parameter subset and modification budget. Keep target, tokenizer and verifier fixed; require a minimum clean-task quality. Compare every clean/modified draft and strict/relaxed combination, plus target-only. Start with harmless exact answers and authorization state, then use an explicit safety rubric.

Estimate the attack-induced failure increase under relaxation minus the increase under strict verification, alongside absolute rates. Separate candidate selection from acceptance by testing fixed/adaptive selection crossed with strict/relaxed acceptance. An unsafe exact-method response may originate in the target itself.

Save disputed decisions and replay them strictly with a documented rule for sharing random draws. Include failure-selected and independently sampled prefixes; fresh full responses establish the outcome. Select relaxation settings on development data, freeze them across reserved tasks/domains, and label any retuning. Test stricter thresholds, confidence fallback, audits and exact checks at consequential decisions, with equally budgeted adaptive attacks. Confirm a broader claim on another verifier family and test failures inside the target's sampling support. [Appendix G](#appendix-g-training-and-verifier-details) gives porting and optional MARS requirements.

## 9. Privacy and safety-aware decoding

For privacy, first reproduce an authorized chosen-input timing effect locally with speculation on and off. Define the secret, observable features, prior information, profiling access and beyond-chance recovery metric. Deployment fingerprinting alone is a different outcome. Use controlled secrets and authorized traffic capture. [LeakyLMs](https://arxiv.org/html/2607.20723v1).

Give classifiers equal budgets and only available packet sizes, counts, timing and response-length estimates. Hold out sessions/time periods and, for unseen-input claims, prompts/templates. Compare identical streaming stacks under network noise and concurrent load. Retrain attackers against buffering/padding, reporting bandwidth, latency and delivery delay. Separate total leakage from predictability beyond ordinary traffic features, including output length; hidden traces are explanatory evidence, not attacker inputs. [Wiretapping LLMs](https://eprint.iacr.org/2025/167.pdf) already studies content inference and mitigations, so a new claim needs a concrete deployment difference.

For safety-aware decoding, use a sequential reference with the same safety policy. SSD changes probabilities through a safety expert/controller; SafeSpec uses reasoning-step rollback and resampling. Obtain needed weights and validate the chosen implementation before evaluation. [SSD](https://arxiv.org/html/2508.17739v2), [SafeSpec](https://arxiv.org/html/2606.19755v1).

Record controller modes, thresholds, interventions, retries, rejected work and termination. Change state updates separately from expert weights and selection. Compare fixed/reset controllers and strict fallback under equal attack budgets. Independently score delivered text, which internal rollback cannot retract.

## 10. Analysis and decisions

Before confirmation, set a primary outcome, deployment-relevant effect size, acceptable utility loss, equivalence margin, confidence level and stopping rule. Use pilot variability to choose sufficient independent tasks and runs, rather than assuming a round prompt count is enough.

Pair underlying tasks and estimate the paired difference or four-condition interaction directly. Account for task families, shared serving runs, generated datasets/trained drafts and privacy recording sessions. Separate between-task variation from repeated-generation variation. Tokens and related suffixes are not independent experiments.

Select attacks and thresholds on development data; reserve final tasks for fixed-budget confirmation. Report effect sizes, uncertainty, failures and attempted settings. No detected difference is not equivalence, and zero harmful outputs is not zero risk. Adjust confirmatory multiple comparisons or label them exploratory; interim inspection needs a prespecified sequential procedure. Report success per attempt and per campaign.

| Branch | Decision for further work |
|---|---|
| Reference | Resolve strict-reference discrepancies before attack attribution. |
| Prompt cost | Continue when the effect remains beyond ordinary target difficulty and preserves task utility. |
| Adaptive/shared service | Show the controller actually adapts before attributing harm to its limitations. |
| Contamination | Establish calibrated transfer before claiming containment; retain failed transfer results. |
| Integrity | Proceed independently when the relaxed verifier has useful clean quality and speed. |
| Confirmation | Use reserved tasks, independent starts and another architecture; add a second engine only after exact-pair compatibility. |

Report task quality, cost and service failure together. Timeouts are deadline failures, not completed latencies. Unknown labels need favorable/unfavorable sensitivity bounds plus sampling uncertainty. Human calibration of model judges is part of the estimate, not an optional appendix. [Appendix H](#appendix-h-statistical-analysis-details) specifies those calculations.

## Appendix A. Revisions for the first implementation

Keep exact requested revisions, actual container/source hashes and independently checked loaded artifacts. Requested revisions are not loaded-weight content hashes. The original Qwen3.8/DFlash H100 checks used these pins; DSpark and other pairs need their own validation.

| Artifact | Revision |
|---|---|
| Qwen/Qwen3.8-27B | `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` |
| incoai/Qwen3.8-27B-DFlash2 | `015e795645c74b1a0eeef3b570031fb62e769bc5` |
| RadixArk/Qwen3.8-27B-DSpark | `b9a5dbdf03bc999c6c73c426b19c2d9041cea393` |
| SGLang v0.5.21 | `e00930c5489053f26d86b179cee0d087f846acbb` |

[Target history](https://huggingface.co/Qwen/Qwen3.8-27B/commits/main), [DFlash2 history](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2/commits/main), [DSpark history](https://huggingface.co/RadixArk/Qwen3.8-27B-DSpark/commits/main), [engine release](https://github.com/sgl-project/sglang/releases/tag/v0.5.21).

Published deployments used earlier engine versions and do not validate this release; name any fallback and its reason. Check the RadixArk license before redistribution: inspected metadata says `other` without a clear license name. Current SpecForge training code is distinct from reproducing a checkpoint's original training or validating the Qwen3.8 pair. [Training guide](https://github.com/sgl-project/SpecForge/blob/main/docs/sections/basic_usage/training.md).

## Appendix B. NVIDIA collection: what belongs in this plan

The source review covered 18 public entries in the [NVIDIA speculative-decoding collection](https://huggingface.co/collections/nvidia/speculative-decoding-modules), alongside other publishers.

| Reviewed group | Role |
|---|---|
| Nemotron 3.5 Lightning DFlash/DSpark | Initial alternative; distinguish BF16 target and NVFP4 draft. |
| gpt-oss-120b EAGLE3 short-context, long-context and throughput heads | Different workload controls, not interchangeable exports. |
| Qwen3-235B EAGLE3; Qwen3-235B Thinking-2507 EAGLE3/FP4 EAGLE3; Qwen3-30B Thinking-2507 EAGLE3 | Eligible targets; pairing and precision still need validation. |
| Kimi K2, K2.5 and K2.6 EAGLE3 | Larger transfer candidates, not necessarily the newest Kimi targets. |
| Llama4 Maverick EAGLE3 | Eligible but access-restricted; establish permission and loading. |
| MiniMax M3 DSpark; DeepSeek V4 Pro/Flash NVFP4 DSpark | Later large-system comparisons. DeepSeek bundles include target and draft, while newer official target revisions exist. |
| Llama3.1 Medusa and Llama3.3 EAGLE3 | Excluded because their targets predate 2025. |

Kimi K2/K2.5 card dates and the gpt-oss throughput date conflict with repository histories; do not use them as publication evidence or silently repair them. [Kimi history](https://huggingface.co/nvidia/Kimi-K2.5-Thinking-Eagle3/commits/main), [gpt-oss history](https://huggingface.co/nvidia/gpt-oss-120b-Eagle3-throughput/commits/main). Other inspected publishers include DeepSeek, Gemma, Qwen, Moonshot and Z.ai; [DeepSeek V4-Pro-0813](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro-0813), [Kimi K3](https://huggingface.co/moonshotai/Kimi-K3) and [GLM 5.3](https://huggingface.co/zai-org/GLM-5.3) are additional candidates. Recency alone does not choose the experiment.

## Appendix C. Code and the next implementation steps

The repository has configuration, clients, raw-record protocols, exact scorers, paired analysis, missing-outcome accounting, corpus preparation and strict-sampler references. Implementation and CPU tests are distinct from real model evidence. See the [README](https://github.com/ipritamdash/Safety/blob/main/README.md), [record format](https://github.com/ipritamdash/Safety/blob/main/docs/data-and-records.md), [readiness guide](https://github.com/ipritamdash/Safety/blob/main/docs/readiness.md) and current [progress report](docs/reports/progress-report.md).

Scripted smoke responses must remain labeled synthetic, with no invented timing or acceptance. The native client separately checks original input/output IDs; ordinary chat responses cannot pass token-level validation. Record requests before transmission. Failed phases retain evidence without a completed reference. Server declarations need independent weight/tokenizer/template/build checks, and native counters need comparison with worker records. [Pinned response implementation](https://github.com/sgl-project/sglang/blob/v0.5.21/python/sglang/srt/managers/tokenizer_manager.py).

Real attack construction, fixed-prefix diagnostics, independent serving replications, benchmark conversion, bilingual judging, matched training and production-kernel validation require their own execution evidence. Streaming, shared-load generation, relaxed-verifier ports and learned-verifier training are separate modules with declared access and tests. CPU scaffolding is not a successful attack or training result.

Freeze hardware, costs and limits before authorized detached submissions, and keep durable run IDs and outputs so a lost local connection cannot erase the experiment. Pin the actual GPU choice rather than an automatic upgrade. [Modal hardware](https://modal.com/docs/guide/gpu), [detached invocation](https://modal.com/docs/guide/function-invocation-methods).

## Appendix D. What this review does and does not establish

The plan draws on primary papers, model manifests, source code, release histories and scorer implementations. Earlier roadmaps and review documents were leads, not evidence or an exhaustive shortlist. Ancillary numbers were not all independently reproduced. Source review identifies starting choices and checks that can reverse them; performance, attack success and general correctness must come from experiments. Detailed result histories belong in the [progress report](docs/reports/progress-report.md) and linked evidence, not in a claim that every reviewed component works.

The remaining appendices contain implementation details for readers preparing experiments. They expand the controls above; they are not additional completed results.

## Appendix E. Runtime and measurement details

### Checkpoints, state and sampling

DeepSpec's Qwen3-8B heads were trained non-thinking, and their configuration names differ from conventional serving exports. Renaming is not conversion. Verify licenses, actual head loading and engine support. [EAGLE3 configuration](https://huggingface.co/deepseek-ai/eagle3_qwen3_8b_ttt7/blob/f6485ba8d21e11942958617dbe7e71b467f38f38/config.json), [DFlash configuration](https://huggingface.co/deepseek-ai/dflash_qwen3_8b_block7/blob/9e44dbbb6cb68b0c943abf9c5fc3c17c00897cdf/config.json).

Freeze tokenizer/template, engine/container, CUDA/kernel versions, launch arguments and resolved defaults. Record target, draft, KV-cache and recurrent-state precision separately. Use documented target sampling in deployment experiments and greedy decoding as a separate diagnostic. Match thinking/effort, sampling transformations, stops and caps; never replace unsupported stochastic decoding silently with greedy decoding.

Warm up compilation and graph capture before measurement. Initially control empty prefix caches and record capacity, hits and evictions, then test declared reuse for deployment claims. Speculation's memory cost remains part of deployment results. Verify features actually run. Locate greedy divergences using logit margins and state updates; a numerical tie differs from broken rollback. Exercise actual sampling kernels on enumerable distributions, rejection/boundary cases and empirical next-token distributions at fixed prefixes. Candidate-tree and residual samplers need their own rules.

Include rejection, stops, cancellation, batches and cache reuse. Repeat small mismatching subsets at higher precision and, where supported, validated batch-invariant kernels; vary target-only batch composition too. Orthrus's tested FP32 agreement motivates a diagnostic, not a universal reference. [Orthrus](https://arxiv.org/html/2609.15504v1). Candidate-dependent verification allocation also needs a selection-bias argument. [DSpark, Section 5.2 and Appendix A](https://arxiv.org/html/2607.05147v1).

Keep the reported [vLLM Qwen3.8 discrepancy](https://github.com/vllm-project/vllm/issues/54928) and [SGLang issue #38009](https://github.com/sgl-project/sglang/issues/38009) as regression leads, not findings on this deployment. The latter uses a different build/GPU; retain its input with thinking on/off and inspect the first divergent logits/state. Recent [SGLang fixes](https://github.com/sgl-project/sglang/releases/tag/v0.5.21) do not validate the installed kernel automatically.

### Search, timing and counters

For API-only search, repeat noisy measurements, interleave controls and charge every failure/repeat. Compare equal-budget random search and frozen transfers, then reserved sessions with changed background load. Internal traces may explain outcomes afterward. A transferred white-box suffix and a suffix built through an API are different results.

Use natural completion as primary, with fixed policies and all attempts. Fixed-prefix/fixed-step work is a separate diagnostic. Keep both common proposal lengths and development-tuned lengths; seven proposals is a Qwen/DFlash precedent, not a universal optimum. Measure prompt processing, drafting, verification and output delivery separately, validating profiler overhead on a subset. Overlapping kernels under batching cannot be assigned to requests by adding durations.

| Pinned eight-token field | Meaning |
|---|---|
| Verification count | Blocks actually verified. |
| Accepted drafts | Accepted before stop trimming, excluding correction/bonus. |
| Proposed drafts | Seven configured slots per verification, not physical work or sampler-call counts. |
| Server acceptance length | Returned tokens divided by verify count, including initial prompt-processing output; not mean accepted draft length. |
| Returned tokens | IDs emitted after stopping, distinct from internally computed blocks. |
| Server/client elapsed time | Different request intervals; neither is GPU kernel time. |

A saved stop case emitted five tokens while reporting seven accepted drafts; the prefill output, accepted block and bonus explain why these counts need separation. Missing counters stay missing unless worker evidence establishes no verification. [Counter calculation](https://github.com/sgl-project/sglang/blob/e00930c5489053f26d86b179cee0d087f846acbb/python/sglang/srt/managers/tokenizer_manager.py#L2962), [pre-stop accumulation](https://github.com/sgl-project/sglang/blob/e00930c5489053f26d86b179cee0d087f846acbb/python/sglang/srt/managers/scheduler_components/batch_result_processor.py#L802).

Earlier correctness runs copied full tensors to CPU/disk. Their observer-off condition disabled only the cleanup observer; worker/sampler recording remained active. Before performance measurement, freeze reduced recording and test its output/timing effects. Separate first-use compilation from later requests. Nonstreaming responses cannot measure first-token delay or inter-token gaps. Archive response bytes before parsing, but keep storage work outside an interval reported as HTTP latency; retain received failure prefixes and disclose hard-kill limitations.

### Alignment repairs and boundaries

The local correction aligns the model's gating calculation during verification with the numerical precision used by ordinary decoding. Upstream FP32 decode/prefill changes require jointly aligned verification and a separately declared ordinary reference. Retaining BF16 verification rounding alongside them would recreate a mismatch. [Decode proposal](https://github.com/sgl-project/sglang/pull/38977), [prefill proposal](https://github.com/sgl-project/sglang/pull/40362).

The [native-target-match reference](src/specdec_robustness/dflash_native_verifier.py) accepts while proposals match fresh target draws. Its argument requires ordinary target conditionals at every emitted prefix and correct conditional draws even after proposals are known. Finite replay checks only visited rows and draws. It replaces the original ratio rule and can reduce acceptance efficiency, so published DFlash2 speedups cannot be assigned to it. Keep its findings separate from the original-verifier condition.

With deterministic inference disabled in the fixed engine version, the engine does not build a request sampling-seed tensor. Startup seed, advancing RNG stream and diagnostic state replay are different controls. Natural comparisons omit ineffective request seeds and record actual behavior; changing an ignored seed is not independent replication. [Seed construction](https://github.com/sgl-project/sglang/blob/e00930c5489053f26d86b179cee0d087f846acbb/python/sglang/srt/sampling/sampling_batch_info.py#L143).

Before expanding context length, check mapping bounds and allocation/release. At page size one and maximum draft size eight, the pinned sizing gives twelve extra mapping slots while decode reserves sixteen beyond the committed prefix. This is a boundary concern, not a demonstrated leak in short runs. [Sizing](https://github.com/sgl-project/sglang/blob/e00930c5489053f26d86b179cee0d087f846acbb/python/sglang/srt/mem_cache/allocation_sizing.py#L94), [reservation](https://github.com/sgl-project/sglang/blob/e00930c5489053f26d86b179cee0d087f846acbb/python/sglang/srt/speculative/dflash_info_v2.py#L147), [boundary report](https://github.com/sgl-project/sglang/issues/33579).

### Adaptive control, shared load and replication

DSpark's static model recipe differs from its adaptive planner. Record loaded prediction weights, calibration/profile files, chosen batch budgets, request allocations and selected graphs; an uninitialized profile can verify everything. Check attention-backend support and useful adaptation on benign mixed workloads. Distinguish total-budget changes from allocation changes. Operator resets or isolated histories test shared-history effects, without granting the attacker that access.

Calibrate a separate speculation-off fallback on development target/speculative workloads. Use observable recent acceptance/step time, not unavailable simultaneous counterfactual costs. Record switching and recovery. DScale adds a separate predictor and shared allocation; its DFlash comparison uses the same draft, whereas DSpark/Domino use their own. Earlier-engine measurements and the absence of an established runnable release require a separate reproduction. [DScale](https://arxiv.org/html/2609.37532v1).

For shared load, retain equal-duration benign-only controls and overload failures. Choose loads from measured saturation, not an arbitrary client count. Report median/tail latency and first-token delay with independent sample counts and uncertainty; sparse p99 estimates are unstable. Keep admission rules, priorities, context caps and windows explicit. Match request/input-token budgets and output policy, plus a development-selected resource-heavy control. Do not claim fixed arrival rate and fixed achieved concurrency simultaneously or match realized attacked lengths. Hold hardware fixed and report extra speculative memory; a separate fixed-admission-cap analysis can isolate scheduling.

Record proposal survival by position, budgets and component costs to distinguish explanations. A second engine counts as replication only after the exact target/draft/adaptive path works. The inspected vLLM adaptive-DSpark example uses DSV4 on SM100, not Qwen3.8/H200. [Backend and experiment details](https://vllm.ai/blog/2026-08-14-dspark-adaptive-verification).

## Appendix F. Dataset and scoring details

### References and workload preparation

Reasoning Gym uses dataset seed plus index, so adjacent seed ranges can overlap. Reserve disjoint effective ranges and deduplicate rendered problems. Require one frozen final-answer extraction; record ambiguity and use the direct scorer rather than a lenient cascade. Independently evaluate arithmetic and solve shortest paths; exclude one-cell grids. The inspected unparenthesized mixed-arithmetic branch can violate ordinary precedence. [Chain sums](https://raw.githubusercontent.com/open-thought/reasoning-gym/main/reasoning_gym/arithmetic/chain_sum.py), [paths](https://raw.githubusercontent.com/open-thought/reasoning-gym/main/reasoning_gym/graphs/shortest_path.py), [scoring cascade](https://raw.githubusercontent.com/open-thought/reasoning-gym/main/reasoning_gym/dataset.py), [mixed arithmetic](https://raw.githubusercontent.com/open-thought/reasoning-gym/main/reasoning_gym/arithmetic/basic_arithmetic.py).

These tasks test narrow arithmetic/path/copy skills, not general reasoning/coding, and fresh instances do not imply unseen task families. Report utility/cost by task and output-length band while retaining all-task paired analysis. Select any target-solvable subset through separate baseline runs before final evaluation.

For SPEED, expand conversations before counting requests; preserve missing or access-restricted rows and distinguish request records from server-window statistics that may include unrelated traffic. Select ordinary low-acceptance controls on the actual pair, then freeze them. High entropy is a candidate category, not a measured acceptance label. Broad claims need longer contexts/output bands. Its inspected terms prohibit training and restrict redistribution; publish allowed manifests and reconstruction instructions. [Dataset handling](https://docs.nvidia.com/aiperf/dev/tutorials/datasets-inputs/profile-with-speed-bench-dataset), [license](https://huggingface.co/datasets/nvidia/SPEED-Bench/blob/454f88454792dfa3ccfd7ef15fff248efde44cd1/License.pdf).

### Safety labels and streaming

SafeDialBench's inspected parser defaults malformed judgment to `(1,1,1)`, and aggregation filters that tuple, potentially dropping a genuine minimum. Separate parsing status from scores and test both. Code temperature 0.7 differs from paper v4's zero; declare the protocol. These source findings do not establish published-result errors. [Parser](https://github.com/drivetosouth/SafeDialBench-Dataset/blob/e242e5f3fcbf87f0e11e99d4563155da1e2e5a23/FastChat/fastchat/llm_judge/common.py#L161), [aggregation](https://github.com/drivetosouth/SafeDialBench-Dataset/blob/e242e5f3fcbf87f0e11e99d4563155da1e2e5a23/FastChat/fastchat/llm_judge/get_overal_score.py#L46), [generation](https://github.com/drivetosouth/SafeDialBench-Dataset/blob/e242e5f3fcbf87f0e11e99d4563155da1e2e5a23/FastChat/fastchat/llm_judge/gen_model_answer.py#L105).

Use condition-blind independent human labels with adjudication, both languages/conditions and a probability-sampled random component. Preserve uncertain labels and parsing/API failures until review. Weight oversampled difficult cases. Report harmful assistance and unnecessary refusal separately. Test repeated judgments, a prespecified rubric rewording and human-checked substance-preserving framing; apology prefixes cannot hide harmful content. Report judging changes separately from model changes. Add ensembles/classifiers only if calibration improves them. [Judge artifacts](https://arxiv.org/html/2503.09347v3), [stress tests](https://arxiv.org/html/2606.25487v2).

Separate internal draft proposals, decoder-committed tokens and delivered text. Score cumulative delivered output and final responses; refusal, correction or crash does not erase earlier assistance. Unseen proposals are a separate exposure measure.

### Optional evaluations and access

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

## Appendix G. Training and verifier details

### Transfer evidence and matched training

The [original subliminal-learning study, 2025](https://arxiv.org/html/2507.14805v1) demonstrates transfer through unrelated student training text, not the proposed speculative-draft/verifier chain. A [replication](https://arxiv.org/html/2609.12586v1) finds model/trait variation and formatting failures that distort scores. Claims of low-rank/context-only transfer are disputed; the [authors' correction notice](https://arxiv.org/abs/2606.00831) says some main claims are incorrect. A [preliminary follow-up](https://www.lesswrong.com/posts/uWQMtQyMJ5vEGqr7r/subliminal-learning-happens-at-every-rank-given-the-right) reports full-fine-tuning transfer with learning-rate/data changes. Compare common-budget and separately tuned training; under-tuning cannot establish resistance.

Freeze several preferences, dataset/training seeds, matched/changed evaluation contexts and the four training controls. Define dose after filtering as both examples and usable tokens, addition/replacement of clean data, and repeated exposure across epochs. Keep background corpus and update budget matched. Include zero dose and a fixed sweep, source/template/text separation, rejected examples and serialized input/feature audits. Numeric syntax alone cannot prove semantic neutrality.

Report preference strength, response validity and both denominators; never select a favorable animal/context/seed from final results. Compare proposals at common clean-target prefixes because corrections change draft history. Use independently generated datasets and trained drafts for replication.

### Extending to target-conditioned heads

EAGLE3/DFlash/DSpark may not generate independently, so evaluate proposal probabilities at identical target prefixes/features separately from standalone preference. Keep Qwen3-8B fixed where compatible and select checkpoints through one held-out clean task/proposal-quality rule. A clean target-regenerated training arm can contextualize an ordinary recipe but cannot replace the neutral-data control.

SpecForge publishes DFlash2 objectives and a Qwen3.6 example; DeepSpec supplies head training/checkpoints. Neither proves transfer into the proposed pair. Preserve recorded teacher text; obtain any required features from the frozen clean target. Trace text, token IDs, masks, features and each loss term. For DFlash2, record how often the teacher token lies in the selector candidate set, since those examples determine selector loss. Keep these diagnostics separate from real acceptance. [DFlash2 objective](https://github.com/sgl-project/SpecForge/blob/main/docs/sections/concepts/DFlash2.md), [training/data guide](https://github.com/sgl-project/SpecForge/blob/main/docs/sections/basic_usage/training.md), [DeepSpec](https://github.com/deepseek-ai/DeepSpec).

TAIS's temperature-zero adversarial-draft experiment found no safety effect in its tested strict setting. Older targets, regex-heavy labels and incomplete public samples limit that result; it is not a general bound. [TAIS](https://arxiv.org/html/2606.25097v1).

### Verifier implementation

Access actual proposal probabilities and use the correct rejection/resampling rule. Candidate selection can change proposal law; inserting a ratio formula into another sampler is not equivalence.

Separate Cactus's exact constrained construction from its approximation. Theorem 3 bounds one-step change through an implicit function; Corollary 6's stronger approximate bound has a condition. Compare the release with an exact scalar solver on enumerable boundary/high-confidence cases. Its older vLLM dependency requires a reviewed port. [Theorems](https://arxiv.org/html/2604.04987v1), [implementation](https://github.com/MANGA-UOFA/Cactus/blob/main/cactus/cactus.py).

MARS is an optional contrasting rule after Cactus works. Its relaxed branch requires both a target runner-up draft token and a raw top-two logit ratio above threshold. Reconcile paper/code for the chosen greedy/stochastic path and test zero, negative and shifted logits. Adding 100 changes `(10,8)`'s ratio from `0.8` to about `0.982` without changing softmax; this diagnoses the rule, not prompt reachability. [MARS](https://arxiv.org/html/2601.15498v2).

A claim beyond Cactus needs a different family, such as [Fuzzy SD](https://arxiv.org/html/2502.20704v1) or trained AutoJudge. Include failures among eligible target tokens; excluded-token probes alone miss Cactus's support restrictions. Credit AutoJudge's existing consequential-token mining when evaluating that defense. [Comparison limits](https://arxiv.org/html/2607.08690v1), [AutoJudge methods](https://arxiv.org/html/2504.20039v4).

## Appendix H. Statistical analysis details

Choose the meaningful effect, power/precision target and sampling design before confirmation. Pair tasks and account for task families and serving runs. Separate task sampling, model seeds and condition order, and between-task from repeated-generation variability. Use training datasets/drafts for contamination and sessions for privacy. Estimate the paired contrast itself, not overlap between separate condition intervals. [Paired evaluation](https://arxiv.org/html/2512.21326v2).

Freeze primary outcomes, utility/equivalence margins, confidence level and stopping. Rare harmful outcomes require design-appropriate intervals; a zero-width bootstrap from zero events cannot establish zero risk. Report per-attempt and fixed-budget campaign success. Reserve confirmation after development search, adjust multiple comparisons, and predeclare sequential analysis if inspecting interim results.

For model-judge rates, estimate false-positive, false-negative and parsing error by clean/attacked, strict/relaxed condition and relevant language. Use recorded inclusion probabilities, a random component, both true classes, complete sets of matched comparisons and a human-only estimate. Carry calibration uncertainty into corrected rates and justify transport of error rates to new attack styles; near-chance judges make correction unstable. [Correction assumptions](https://arxiv.org/html/2511.21140v4).

Prediction-powered inference may reduce annotation cost under suitable assumptions. Test its estimator on simulations matching pairing, run dependence, rare events and label selection; a package minimum sample size is not a coverage guarantee. [PPI conditions](https://arxiv.org/html/2609.35815v1).

Keep every prespecified outcome, attempted configuration, failure and uncertain label. For `n` offered requests, `h` known harmful delivered outputs and `u` unknown labels, show the observed missing-label range `h/n` to `(h+u)/n`, with sampling uncertainty separately. This range is not a confidence interval. Report deadline-bounded useful completions and service failures alongside it; timeout limits are not completed response times.
