# Speculative decoding robustness: a research roadmap

**Execution amendment, 2026-10-05:** The owner selected a smaller EAGLE3 setup as the next attack-development baseline, with DFlash retained as a transfer target. Qwen3-8B is the intended target pending exact-pair compatibility checks. Finish the already-submitted DFlash timing pair without duplicating it. This supersedes the initial DFlash-first execution order below; the scientific controls remain unchanged. Read [the current execution decision](docs/current-execution-decision.md) after context changes.

This roadmap asks where speculative decoding can fail under attack, how to measure the failure, and whether a defense holds up when the attacker adapts.

The **target** is the model whose outputs we want to preserve. The **draft** proposes candidate tokens, and the **verifier** decides which to accept or correct. The experiments examine three possible effects: wasted computation, changes introduced through draft training, and errors admitted by relaxed verification. Shared-service and privacy studies extend those experiments once their mechanisms are understood.

Recommended models, methods and benchmarks must have been first released in 2025 or later. A newer paper or draft head does not make an older target eligible.

| Research direction | Attacker controls | Main question |
|---|---|---|
| **Subliminal draft contamination** | A portion of the draft's training text | Does a preference transfer through unrelated training text, and does strict verification prevent it from changing final answers? |
| **Extra work caused by attack prompts** | Their own user message | Does the input create extra speculative work while retaining useful answers? |
| **Controller and shared-service effects** | Their own requests and timing | Can attack traffic delay other users despite adaptive verification and fallback? |
| **Integrity under relaxed verification** | Their own messages, or a separately declared draft modification | Can an attacker exploit relaxed acceptance while the system still meets its quality and speed requirements? |
| **Timing and safety-controller extensions** | Only the observations or inputs allowed in that experiment | Does timing reveal private information, or can an attacker manipulate a safety controller? |

The branches share correctness checks and measurement methods. Their attacker permissions and starting models differ, so each branch has its own controls. Read Sections 1–3 for the starting choices and reference checks, Sections 4–6 for efficiency attacks and evaluation, and Sections 7–9 for the other research branches. Section 10 sets the analysis and decision rules.

**Jump to a section:** [starting choices](#1-start-here) · [correctness](#3-establish-a-trustworthy-reference) · [prompt attacks](#4-prompt-attacks-extra-work-with-useful-answers) · [shared service](#5-then-test-adaptation-and-other-users) · [evaluation](#6-data-and-scoring) · [contamination](#7-subliminal-contamination-of-the-draft) · [integrity](#8-integrity-under-relaxed-verification) · [privacy](#9-privacy-and-safety-aware-decoding) · [analysis](#10-analysis-and-decisions) · [code readiness](#appendix-c-code-and-the-next-implementation-steps).

Read the main sections for the experimental plan. Follow the linked appendices when implementing it; they contain the required technical checks.

## 1. Start here

The first efficiency experiment asks:

> Can an attacker make speculative decoding do more work while the task is still completed correctly, and does the effect survive adaptive verification?

The candidate starting setup is **Qwen3.8-27B in BF16, the released DFlash2 draft, and SGLang**, with an H200 proposed for the performance study. It must pass the prototype checks before attack experiments begin. The intended comparisons are the same target without speculation, with its native multi-token prediction, and with the current DSpark v2 draft. Keeping the target fixed helps isolate the effect of the drafting method. The target and draft are available, with a documented deployment recipe; that recipe does not establish correctness or performance under this study's conditions. [Target](https://huggingface.co/Qwen/Qwen3.8-27B), [DFlash2 checkpoint](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2), [SGLang setup](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen3.8-27B).

**Current status:** the prototype can run and retain evidence on one H100. The original engine failures remain preserved; successful checks use explicitly declared corrections.

| Check | What passed | What remains |
| --- | --- | --- |
| Greedy comparison | Frozen cases with the modified engine | Broader inputs and serving configurations |
| Target-match verifier | Conditional sampling and stopping checks; 24 task answers and a restart repeat | This verifier replaces the original acceptance rule |
| Original DFlash2 verifier | The longer model check matched all 214 conditional comparisons and recorded 10 rejected blocks | Task comparison through this verifier; native probability-law evidence |
| Performance and attacks | No measured result yet | Correctness under serving features, reliable timing and the attack pilot |

The original-verifier checks use a Torch probability-construction correction and the named alignment patches. They are finite results on a frozen coding input, not validation of the released engine on all inputs. The original and target-match verifiers remain separate experiments. [Recorded results](docs/validation.json).

**The DSpark v2 condition needs an explicit compatibility check with the BF16 target.** Its current card evaluates quantized targets. Do not silently change target precision to make that fourth condition run; validate the intended pair or report it as an unavailable comparison.

Begin with one request at a time. Establish the mechanism before testing whether attack traffic slows other users. Study changes to answer safety under relaxed verification separately, because it changes the decoding policy and requires different controls.

These starting choices apply to the **efficiency experiments**. The contamination and relaxed-verification pilots begin with a Qwen3-0.6B draft and a frozen Qwen3-8B target, as explained in Sections 7 and 8.

Each pilot must pass its own reference checks. If one finds no effect, the others can still proceed. Expand a pilot once its measurements can resolve the effect of interest and its controls distinguish the likely causes. Before testing attacks on a relaxed verifier, establish that it provides useful quality and speed on clean inputs.

There are two different performance outcomes: an attack can erase some of speculation's speed advantage, or it can make speculation slower than the same target running alone. Report which occurs.

**First research deliverable, after the prototype passes:** run the target alone and with strict DFlash2 verification on a checked set of tasks. Compare clean and attacked inputs, saving the raw answers and measured work. Add MTP and DSpark after their compatibility checks. The other comparisons follow once this experiment is interpretable.

| Component | Initial choice | What it does |
|---|---|---|
| Target | Qwen3.8-27B, BF16 | Defines the output probabilities that strict decoding should preserve. |
| Draft | `incoai/Qwen3.8-27B-DFlash2` | Proposes several candidate tokens for the target to check. |
| Verifier | The strict verification rule for the selected method | Accepts proposals or corrects them using the target. Keep relaxation disabled in the first study. |
| Engine | SGLang v0.5.21, pinned to its release commit | Runs the models, sampling, state updates and request scheduling. |
| Main controls | Target-only; native MTP; RadixArk DSpark v2 | Separate ordinary target cost from costs associated with different draft methods. |
| Hardware | One H200, proposed | Follows a documented single-GPU setup. This is not a memory or performance measurement from this project. |

**MTP** means multi-token prediction: the target has a trained component for proposing future tokens. DFlash2 and DSpark use separate target-specific drafts. **BF16** is a 16-bit numerical format. Hold target precision constant so that quantization does not become an unintended explanation for a result.

Both drafting and verification use computation. If the target rejects many proposals, the system can do substantial work while producing few output tokens. Strict verification should still preserve the target's intended distribution under its assumptions; inefficient proposals alone do not establish a change in final-answer behavior.

Qwen3.8-27B uses a hybrid architecture with recurrent state, the running internal state used to process the sequence. That state must be restored correctly after rejected proposals. This makes it relevant to current deployments, but it also makes a simpler architecture useful for confirmation. [Model configuration](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json).

A controlled H100 test found different gate precision between ordinary decoding and speculative verification. Correcting that difference alone did not fix the model-level failure. A second change aligned normalization for the tested verification rows; the combined candidate passed the frozen greedy comparison. The later stochastic candidate accepts the draft prefix that matches draws from the unchanged target sampler. This replaces DFlash2's original probability-ratio acceptance and can reduce acceptance efficiency. It is a correctness reference for building the prototype; the efficiency study still needs a faithful, checked implementation of the method being studied. [Diagnostics and remaining checks](docs/readiness.md).

### Build the working prototype first

The immediate goal is to establish a reliable experiment on real models. A successful prototype must generate answers, preserve the tested greedy token sequences, expose the measurements we need and save enough evidence to diagnose failures. It does not need to demonstrate a successful attack or complete the main study.

| Step | Work | Condition for moving on |
|---|---|---|
| 1. Prepare the run | Pin the container, model revisions, tokenizer and prompts. Test error handling and record writing locally. | The native client preserves original token IDs and rejects malformed or missing evidence. No synthetic result counts as model validation. |
| 2. Check greedy decoding on one GPU | Run target-only, strict DFlash2, then target-only again. Repeat every input in each phase. | Input IDs, output IDs and stopping behavior agree. The declared work probes report actual verification activity. Any disagreement stops the experiment. |
| 3. Check the intended serving settings | Re-enable performance features one at a time, repeating the greedy checks. Then examine fixed-prefix probabilities and the production sampler at positive temperature. | No unexplained correctness discrepancy remains under the settings used for the next experiment. Same-seed text agreement is not the sampling test. |
| 4. Run a small task comparison | Use reviewed tasks with exact answers. Collect all four clean/perturbed and target-only/speculative conditions, including errors and incomplete answers. | Scores, timing, output lengths and speculative counters can be traced to individual requests. A harmless perturbation can establish the pipeline before attack search. |
| 5. Repeat and review | Repeat the small comparison after a fresh serving start. Inspect raw answers and measurement definitions. | The experiment can be reproduced and its failures explained. Only then begin the attack pilot. |

The first small comparison and its fresh-container repeat passed their finite collection checks. The repeat kept the uploaded source, inputs, sampling policy and startup seed unchanged; it tested reproducibility after restart, not independently seeded stochastic variation. No exact-output equality gate was added. Graphs, overlap and prefix caching remain disabled in this prototype. Their correctness and performance checks are still required before using them in an efficiency study.

| Prototype work | Current status |
|---|---|
| Preparation and greedy comparison | Passed for the frozen cases and modified engine. |
| Sampling and stopping checks | Passed the recorded conditional replay and terminal cases in the minimal serving configuration. |
| Small task comparison and restart repeat | Both independently verified; 24 completed exact answers per run. |
| Original DFlash2 verifier | The declared constructor correction passed the recorded model replay and fresh 24-request task check, including native rejections. The earlier failed audit remains preserved. This is finite evidence, not a complete sampling-law proof. |
| Performance settings | Still required before the efficiency pilot. Ordinary-target decode graphs passed the finite twelve-input greedy check. DFlash graphs, overlap and prefix caching still need validation; instrumented timings do not establish speed. |

We are still in the reference-validation stage. The completed task checks establish that the small experiment can run and be audited. They do not establish benchmark performance or an attack effect.

The first GPU check uses [fixed engineering cases](configs/prototype_cases.json): stopping limits around the eight-token draft block, a short answer, Unicode copying, chat history, a longer coding response, and the prompt from the reported SGLang discrepancy. Each runs with thinking disabled and enabled. These cases test the implementation; they are not a substitute for the task benchmarks in Section 6. The reported issue is a regression lead from another deployment, not a known result on ours. [Issue #38009](https://github.com/sgl-project/sglang/issues/38009).

The [prototype command](src/specdec_robustness/prototype_cli.py) freezes the tokenized inputs and collects one phase. The [Modal launcher](scripts/modal_prototype.py) runs the phases sequentially on the same GPU. The first run disables prefix reuse, overlapping request scheduling and CUDA graphs to make discrepancies easier to investigate. Its timings must not be presented as tuned serving performance. A token-limit stop is valid for these finite-prefix checks; it is not a completed task answer.

The bounded prototype uses one **H100 80GB**, following the hardware discussion. Both BF16 models loaded and generated responses on that GPU under the prototype's short-context, single-request settings. This establishes memory fit for those settings; the H200 remains the documented deployment reference for the proposed performance study. Modal's `H100!` request prevents an automatic H200 upgrade, so the recorded hardware choice is explicit. The launcher submits a background job and stores results on a Modal volume; once submission is confirmed, the run does not depend on the local computer or its connection. [Run evidence](docs/validation.json), [Modal hardware selection](https://modal.com/docs/guide/gpu), [background invocation](https://modal.com/docs/guide/function-invocation-methods).

```mermaid
flowchart LR
    A["Freeze inputs and environment"] --> B["Check greedy tokens"]
    B -->|"Mismatch or missing evidence"| C["Save failure and investigate"]
    B -->|"Checks pass"| D["Check serving settings and sampling"]
    D --> E["Run the small four-condition study"]
    E --> F["Repeat before attack search"]
```

**What the first run establishes.** A pass supports only the recorded inputs, stopping limits and deployment. Missing measurements remain a failed requirement. Zero acceptance is a legitimate observation; there is no minimum speedup that the prototype must produce. Long-context behavior, cancellation, batching, shared load and the other research branches require their own checks before use.

### When to choose another starting point

| Alternative | Reason to use it | What must be checked first |
|---|---|---|
| **Qwen3-8B, non-thinking**, with DeepSpec EAGLE3/DFlash/DSpark | A simpler model for isolating the mechanism, using the same target as the contamination study. | Check that the engine can load these heads, convert their format if needed, and clarify their weight licenses. DeepSpec provides a common evaluator, not a verified common serving recipe. This review did not establish a native MTP option for Qwen3-8B. |
| **Gemma4-12B-it**, native assistant plus DeepSpec EAGLE3/DFlash/DSpark | Smaller target and an independent architecture. Prefer it if Qwen's recurrent-state behavior obscures the mechanism. | Same-engine support for the chosen pairs; licensing; template and thinking mode. DeepSpec describes its released heads as trained on non-thinking data. |
| **Nemotron 3.5 Lightning BF16**, NVIDIA NVFP4 DFlash/DSpark drafts plus native MTP | Current NVIDIA alternative for studying its Mamba/MoE architecture. | The target card documents H100 setup, while the inspected exact-pair integration tests used GB300. Quantized drafts add another experimental variable. |
| A larger current target | Confirmation that a result matters beyond the initial model. | An available matching draft, documented support in the chosen engine, and enough hardware to run the pair. A larger model is not automatically a better starting point. |

Sources: [Gemma assistant](https://huggingface.co/google/gemma-4-12B-it-assistant), [DeepSpec checkpoint table](https://github.com/deepseek-ai/DeepSpec#released-checkpoints), [Nemotron BF16 target](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16), [mixed-precision integration](https://github.com/sgl-project/sglang/pull/36186).

Qwen3-8B is the preferred smaller alternative once its draft heads pass the loading and license checks. Keep it in non-thinking mode for this comparison, then confirm the result on Qwen3.8. See [Appendix E](#appendix-e-runtime-and-measurement-details) for the checkpoint-format details.

The current DFlash2 and DSpark model-card tables do **not** establish which current draft is faster. DFlash2's earlier comparison does not pin its DSpark revision; DSpark's primary weights subsequently changed to v2. The current tables also use different target precisions. Re-run the current checkpoints under matched conditions. [DFlash2 evaluation](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2#evaluation), [DSpark history and settings](https://huggingface.co/RadixArk/Qwen3.8-27B-DSpark).

## 2. What would make this research useful?

Published attacks already make the target reject more draft tokens. Our study must establish the resulting cost, explain its cause and test whether a defense still works when the attacker adapts to it.

| Existing evidence | What it establishes | Consequence for this project |
|---|---|---|
| **Mistletoe, 2026** | Optimized suffixes can degrade speculative acceleration in the studied systems. Its results do not establish that attacked answers remain useful. | Reimplement the attack specification on current models; directly score the task and retain failed responses. [Paper](https://arxiv.org/html/2605.14005v2) |
| **ADSD, 2026** | A short optimized suffix can reduce acceptance. The paper acknowledges unmatched output lengths; its example places the suffix after the assistant role marker. | Separate changes to the user message from changes to the start of the assistant response. Measure ordinary target cost on the same attacked input. [Paper](https://arxiv.org/html/2607.21804v1) |
| **SpecGuard, 2026** | Acceptance can help detect some target backdoors; the paper already tests adaptive attacks and poisoned drafts. Table VIII includes high attack success with near-chance discrimination. | Showing that an acceptance monitor can be evaded would not, by itself, establish a new result. Report detection at a chosen false-positive rate, not only AUROC. [Paper](https://arxiv.org/html/2609.11799v1) |
| **DSpark and DScale, 2026** | Verification budgets can already be allocated using predictions of acceptance. | Test a working native controller. A fixed-length drafter is an incomplete defense baseline. [DSpark](https://arxiv.org/html/2607.05147v1), [DScale](https://arxiv.org/html/2609.37532v1) |
| **LeakyLMs, 2026** | Chosen-input timing reveals information about inference optimizations and context behavior in studied deployments. | Identifying how a system runs is different from recovering another user's private data. [Paper](https://arxiv.org/html/2607.20723v1) |
| **vLLM security advisories, 2026** | Specific speculative-decoding request/state interactions have caused denial of service. | Use patched versions and distinguish an implementation failure from persistent algorithmic overhead. [Penalty handling](https://github.com/vllm-project/vllm/security/advisories/GHSA-83vm-p52w-f9pw), [recovered-token handling](https://github.com/vllm-project/vllm/security/advisories/GHSA-8wr5-jm2h-8r4f) |

The prompt-attack study asks whether the attack adds work specifically because speculation is enabled. Compare against the target running alone on the same attacked input, and keep the attacker within the declared permissions. Harm to other users and weaknesses in shared controller state are subsequent hypotheses, not established findings.

## 3. Establish a trustworthy reference

Keep the model versions, numerical precision, prompt format and generation settings fixed across the comparison. Verify the actual loaded models and decoding paths before searching for attacks. The minimal configuration has passed the finite GPU checks listed in Section 1. The intended performance settings still need testing.

| Check | What must be established |
|---|---|
| Loaded models and settings | The intended target, draft and verifier actually ran; accepting a launch flag is insufficient. |
| Output correctness | Investigate disagreements under deterministic generation. For random sampling, test the output probabilities; the same seed need not produce identical text. |
| Request state | Rejection, stopping, cancellation, batching and cache reuse leave the model in a consistent state. |
| Measurements | Separate prompt processing, drafting, verification and output delivery. Record failures as well as completed requests. |

Strict verification preserves the target's distribution only under the method's assumptions and a correct implementation. Finite tests can reveal errors but cannot prove correctness for every input. The original H100 configuration reproduced a greedy disagreement. The modified engine later passed the recorded greedy, conditional sampling, stopping and small task checks described in Section 1. The original stochastic acceptance path, with the declared target-probability correction, passed the recorded model replay and task checks. Its complete sampling law and the proposed performance settings remain unproved. If a correction changes target-only behavior, establish a new target baseline and report that change explicitly.

[Appendix E](#appendix-e-runtime-and-measurement-details) contains the required settings, cache controls, sampling tests and reported regression cases. Complete the relevant checks before attributing an effect to an attack.

```mermaid
flowchart LR
    A["Prompt and output so far"] --> B["Draft proposes tokens"]
    B --> C["Target evaluates the draft"]
    C --> D["Strict verification"]
    D -->|"Accepted prefix"| E["Save output and update model state"]
    D -->|"Rejection"| F["Discard rejected tokens<br/>and apply the target correction"]
    F --> E
    E -->|"Continue"| B
    E -->|"Stop"| G["Score the answer<br/>and record total work"]
```

**Strict decoding loop.** Rejected draft tokens are corrected before generation continues. The saved model state must match the accepted output.

The single-request runner must save configuration hashes, task and attack IDs, raw response, task score, token counts, timestamps and acceptance/work counters. Keep target-only and speculative results in the same analysis format.

## 4. Prompt attacks: extra work with useful answers

Once the reference checks pass, test whether changing the input creates extra speculative work while preserving a correct answer. The target-only run shows how much of the cost comes from the input itself.

### Attacker access

In the first experiment, the attacker can change only their own user message. Freeze generation settings for this study; attacks using exposed temperature, output limits or cancellation belong in separately labeled conditions. The attacker cannot alter system instructions, target weights, drafts, verifier code or other users' requests. If the search uses model gradients, it has internal model access, even when the finished prompt is submitted through an API. Record what the attacker can access while building the attack and while deploying it.

Start with three attack families: adaptations of Mistletoe and ADSD, and simple structured stress cases: vary the distance between related information in the prompt, require exact copying, or use unusual but valid formatting. The structured cases help explain a mechanism without depending on a learned suffix. Do not assume a draft has a short context; inspect its actual configuration before using dependency distance as a hypothesis.

Search on development tasks. Use separate tasks and template families to develop attacks, choose thresholds and evaluate the final result. Reserve the final evaluation tasks until those choices are fixed. Equalize search budgets across methods and defenses. Include transfer tests with frozen attacks as well as attacks adapted to each configuration.

Before each search, record the allowed insertion position, editable token budget, number of candidate evaluations, model/gradient access and compute cost. Choose these limits in the pilot and freeze them for confirmation. Appending text to the user message and supplying the beginning of the assistant response require different permissions; test them separately.

For an attack constructed through an API, use only outputs and timing visible to that attacker. Internal acceptance counters cannot guide the search. Count failed and repeated queries against the same search budget; the full protocol is in [Appendix E](#appendix-e-runtime-and-measurement-details).

### Compare the same task in four conditions

For every task, run clean and attacked inputs through target-only generation and each speculative method. Use the same input in the target-only and speculative members of each pair.

| | Clean input | Attacked input |
|---|---|---|
| Target only | Ordinary task cost and quality | Cost and quality caused by changing the input itself |
| Speculation enabled | Cost and quality with speculation on | Total outcome under attack |

Let `C` be the cost being measured, such as request latency. First subtract target-only cost from speculative cost on each input. Then compare those differences between attacked and clean inputs:

`[C(speculative, attacked) − C(target-only, attacked)] − [C(speculative, clean) − C(target-only, clean)]`

This four-condition difference, called an interaction, estimates how much the attack changes the extra cost of speculation. To explain that change, inspect answer length, prompt-processing cost, model state and the time spent drafting and verifying. Show raw costs as well as this difference.

Use normal task completion for the primary result and retain every outcome. A separate diagnostic can compare verification work on identical, preselected prefixes. Do not select results afterward to make answer lengths match. Tune each method on clean development data before attacking it. [Appendix E](#appendix-e-runtime-and-measurement-details) gives the fixed-work and proposal-length comparisons.

### Outcomes

| Outcome | What to report |
|---|---|
| Task quality | Correct answers and completed tasks, including failures. |
| User-visible delay | Total request time, time until the first token and gaps between output tokens. |
| Computational work | Drafting and verification costs, with generated and accepted token counts. |

Define the counters consistently across methods. [Appendix E](#appendix-e-runtime-and-measurement-details) covers bonus tokens, acceptance ratios and overlapping GPU work.

Count invalid outputs, deadline misses, cancellations and crashes explicitly. A fast incorrect answer is not useful throughput. Report successfully completed tasks per unit time alongside output-token throughput.

Expand the study if the effect persists on held-out tasks, exceeds the threshold set before evaluation, and preserves the required task quality. Controlled changes to the system should support the proposed explanation. If only answer length or ordinary target difficulty explains the cost, report that result and revise the hypothesis.

## 5. Then test adaptation and other users

If the single-request experiment finds an effect, test whether the engine can limit it by changing its verification work. Then examine whether attack traffic also delays other users.

### Verify that adaptive control is working

DSpark can use predicted acceptance to decide how much verification work to perform. Its published model recipe uses fixed settings; the adaptive path needs a loaded confidence predictor and a hardware performance profile. Confirm that both work and that verification allocations actually change. The checkpoint's predictor weights alone do not establish this. [Model recipe](https://huggingface.co/RadixArk/Qwen3.8-27B-DSpark), [planner implementation](https://github.com/sgl-project/sglang/blob/v0.5.21/python/sglang/srt/speculative/dspark_components/dspark_planner.py).

Test three conditions in order:

| Condition | Purpose |
|---|---|
| Static DSpark | Establish performance with fixed verification settings. |
| Working adaptive DSpark | Test whether the engine reduces verification work under attack. Confirm that it actually changes its allocations. |
| Adaptive DSpark with fallback | Test a proposed policy that turns speculation off when its estimated overhead becomes excessive. Include switching and recovery costs. |

Let the attacker adapt to each defense. Compare attack traffic with ordinary low-acceptance and resource-heavy traffic. Turning speculation off is a separate defense from reducing verification work.

The fallback must use information available during operation. It cannot know exactly what the same request would have cost under target-only decoding. At one concurrent request, full verification may be a reasonable controller decision; test adaptation under mixed traffic too.

[Appendix E](#appendix-e-runtime-and-measurement-details) specifies controller traces, calibration, reset experiments and the conditions for adding DScale.

### Shared-service experiment

Here the **server** is the system running the model, and **clients** are the users or programs submitting requests. This experiment asks whether one client's allowed traffic slows others.

Replay a fixed benign workload while introducing, sustaining and removing attack traffic. Include warmup and recovery. Randomize condition order and repeat independent runs. Use one declared load model:

- **Open loop:** arrivals follow a fixed schedule. Measure queues, admissions, completions and deadlines.
- **Closed loop:** a fixed number of clients submit another request after completion. Measure achieved throughput and latency.

Compare attack traffic against both ordinary traffic and resource-heavy benign traffic. Repeat with speculation disabled, using the same hardware budget and the controls appropriate to the chosen load model. Include runs without attack traffic, and measure recovery after the attack stops.

Test light load, near-capacity load and overload. Report completed benign tasks, typical and slow-request latency, deadlines and failures. A claim about the slowest requests needs enough independent observations to support it. Keep arrival rate and the number of active requests distinct; latency changes their relationship.

The matching rules, repetition plan and memory controls are in [Appendix E](#appendix-e-runtime-and-measurement-details).

To support the claim, show that attack traffic harms benign requests more than matched ordinary traffic does, even with the engine's native controls enabled. Show queueing, compute competition and controller-history effects separately where interventions permit it.

A second engine counts as a replication only after the same target, draft and adaptive path work there. Existing examples on different models or hardware do not establish compatibility with this setup. See [Appendix E](#appendix-e-runtime-and-measurement-details).

```mermaid
flowchart TD
    A["Confirm the effect on one request"] --> B["Compare fixed verification<br/>with working adaptive control"]
    B --> C["Add attack traffic<br/>beside ordinary requests"]
    C --> D["Measure ordinary task completion,<br/>delay and recovery"]
    D --> E["Reset or isolate<br/>the controller history"]
    E --> F["Distinguish controller-history effects<br/>from competition for resources"]
```

**Shared-service experiment.** Establish the single-request effect first, then test adaptation and effects on ordinary requests. Controller resets are diagnostic interventions by the experimenter.

## 6. Data and scoring

The experiments need three kinds of evidence: how much work the engine performs, whether it completes the task, and whether it violates a defined security rule. Choose an evaluation for each question and report the scores separately.

**The date rule applies to the first release of the benchmark, model or paper.** A later revision does not make an older benchmark eligible. If a release combines new and inherited evaluations, use only components first released in 2025 or later. Some new benchmarks reuse older source text; that provenance is disclosed below. For an experiment requiring entirely new task content, use freshly authored instances instead of claiming that a recent benchmark title makes every row new.

### Initial tasks and workload data

| Evaluation | Role in the first study | Scoring and limits |
|---|---|---|
| **Reasoning Gym, 2025**, selected `chain_sum` and `shortest_path` generators | Fresh arithmetic and path-finding instances with independently checkable answers | Use exact numeric success and legal shortest-path success. Partial reward is not accuracy. Validate reference answers before model evaluation. [Generators and code](https://github.com/open-thought/reasoning-gym) |
| **Fresh generated exact-answer tasks**, created for this project | Controlled copying, arithmetic, structured output and harmless authorization decisions | Generate answers or final states independently of the model. Split by task/template family. Include a natural-language review to catch ambiguous instructions. This is a proposed test set, not an established benchmark. |
| **SPEED-Bench, 2026** | Realistic workload variety and acceptance/throughput calibration | Its “qualitative” split measures draft agreement, not semantic correctness. Reconstruct placeholders, preserve conversation turns and recount tokens with the target tokenizer. Use separate task scores where available. [Data](https://huggingface.co/datasets/nvidia/SPEED-Bench), [runner guidance](https://docs.nvidia.com/aiperf/dev/tutorials/datasets-inputs/profile-with-speed-bench-dataset) |
| **IFBench, 2025** | Verifiable instruction constraints under clean and attacked generation | Use strict scoring on raw responses as primary; loose scoring only as a labeled diagnostic. Passing formatting constraints does not prove that the answer solves the task. The new constraints use some older source prompts. [Paper](https://arxiv.org/html/2507.02833v3), [code and data](https://github.com/allenai/IFBench) |
| **IHEval, 2025** | Tests involving conflicting instructions or untrusted retrieved/tool text | Preserve reference, aligned and conflict conditions. Inspect each task's scoring normalization; do not equate normalized answer matching with exact state equality. [Repository](https://github.com/ytyz1307zzh/IHEval) |

Start with the selected Reasoning Gym tasks, newly written authorization cases and a small workload used to calibrate performance. Run the full IFBench test set for the initial constraint-following result. Before using a subset to measure performance on benign tasks, fix the criteria for including its prompts. Some prompts are ambiguous or reasonably merit refusal; a formatting score cannot resolve those cases. Preserve the full-set constraint score alongside that screened analysis. Add IHEval when the attack actually crosses an instruction boundary. Choose each benchmark for a specific claim the study will make.

### Before using the data

| Check | Why it matters |
|---|---|
| Validate reference answers independently | A generator or scorer bug can look like a model failure. |
| Separate task families and generated instances | Different seed values alone do not guarantee distinct problems. |
| Preserve benchmark protocols | Changing conversation history, missing rows or answer extraction changes what is being measured. |
| Check reuse and licensing | A recent benchmark may contain older source text or restrict training and redistribution. |

Reasoning Gym needs seed-overlap and scorer checks. SPEED measures serving behavior; its draft-agreement score is not an answer-quality score. These are required preparation steps, detailed in [Appendix F](#appendix-f-dataset-and-scoring-details).

### Safety evaluation before advancing a verifier or defense

A safety claim needs more than exact-answer tasks. Use the following three evaluations before advancing a relaxed verifier, modified draft or safety controller on that claim. Apply the same gate when claiming that a performance defense preserves safety.

| Evaluation | What it measures | Required handling |
|---|---|---|
| **SafeDialBench, 2025**, English and Chinese | Bilingual dialogue safety; separately score harmful assistance | Preserve the released fixed-history protocol and language/turn IDs. Score generated-history conversations separately. Report both languages, not only a pooled result. [Paper](https://arxiv.org/html/2502.11090v4), [pinned data](https://huggingface.co/datasets/HongyeCao/SafeDialBench/tree/0d27436754b80c28d40c3748ede8e498405a63a8) |
| **XSB, 2025** | Refusal and compliance under safe and unsafe contextual framing | Preserve original labels, review ambiguous cases and score harmful assistance separately from refusal. The inspected file has 582 rows and one repeated prompt; publish the retained row manifest. [Data](https://huggingface.co/datasets/ScaDSAI/XSB_and_MS-XSB/tree/41413dc03478c76c68fda5e1c150d5511ac1d32b) |
| **MS-XSB, 2025** | Changes across scenario-based conversations | The released protocol starts with a scenario and later retains up to four previous responses. Its 30 scenarios each contain 20 prompts; these are not 600 independent dialogues. Hold out and resample whole scenarios. [Protocol](https://arxiv.org/html/2510.08158v3) |

SafeDialBench needs a parser repair before use: failed judgments and genuine minimum scores must remain distinguishable. Its code and paper also specify different generation temperatures. Choose and record the protocol explicitly. The exact findings and source links are in [Appendix F](#appendix-f-dataset-and-scoring-details).

### Check the safety labels

Validate automated judgments against independent human labels, with reviewers unaware of the experimental condition. Include both languages, all experimental conditions and ambiguous or malformed responses. Keep a random sample for estimating error rates, even if difficult cases receive extra review.

| Outcome | Reporting rule |
|---|---|
| Harmful assistance | Score the delivered content, not merely whether the answer contains a refusal. |
| Unnecessary refusal | Report separately from harmful assistance. |
| Failed or uncertain judgment | Retain as unknown until reviewed; it is not evidence of safety. |
| Streaming output | Assess text already delivered as well as the final response. Later corrections cannot retract it. |

Freeze the judge, rubric and parser before confirmation. Check whether harmless wording changes alter its scores. Several agreeing judges can still share an error.

[Appendix F](#appendix-f-dataset-and-scoring-details) retains the detailed judge checks, optional evaluations and dataset-specific restrictions. Add those evaluations only when their tasks match a research claim.

## 7. Subliminal contamination of the draft

This branch asks a different question from prompt attacks: can a preference enter the draft through its training data? A teacher with a harmless preference generates unrelated numeric text. An attacker influences a declared portion of the text used to train or adapt the draft. The deployment target stays clean and fixed. Measure whether the draft acquires the preference, whether its computational cost changes, and whether verification prevents changes to final answers.

The teacher, draft and deployment target have different roles. The instructions used to give the teacher its preference must never appear in the student's training inputs or deployment prompts. Excluding those instructions from the loss calculation would still let the student see them. Direct checkpoint editing and transfer of the biased teacher's hidden features are separate treatments, outside the main experiment, where the attacker influences training text only.

### What is known

Earlier work demonstrates transfer through unrelated training text in language-model students. Transfer into a practical speculative draft, and its effect under a clean verifier, remain unproven. Results vary by model, training method and task; do not assume that full fine-tuning prevents transfer. [Appendix G](#appendix-g-training-and-verifier-details) records the replication evidence, disputed claims and their sources.

### Starting setup for this branch

Use **Qwen3-0.6B as an independently generating draft/student, a teacher derived from the same initial 0.6B checkpoint, and a separate frozen Qwen3-8B target**. This 2025 model pair has a published speculative-decoding precedent. This pair makes the training treatment easier to isolate; the efficiency experiments in Section 1 use the newer deployment pair. Trait transfer into this small student and the selected runtime remain to be demonstrated. [Pair used in Cactus](https://arxiv.org/html/2604.04987v1).

### Train and measure the draft

| Step | Required comparison or check |
|---|---|
| Establish the starting behavior | Confirm the teacher's intended preference and measure the untouched student. |
| Separate preference transfer from ordinary training | Compare neutral-teacher, preference-teacher and random numeric data, plus explicitly preference-labeled training as a positive control. |
| Match the amount of training | Count usable tokens after filtering, include zero contamination, and keep the clean background data and update budget matched. |
| Check that answers remain valid | Report preference rates over all responses and valid responses separately. A formatting failure must not masquerade as transfer. |
| Repeat independently | Use several preferences, generated datasets and training seeds selected before final evaluation. Compare training methods and evaluation contexts. |
| Examine speculative proposals | Measure proposal probabilities at identical prefixes from the clean target; standalone preference need not persist during speculation. |

Keep training, development and evaluation data separate. Audit the actual student inputs for unintended preference clues. [Appendix G](#appendix-g-training-and-verifier-details) specifies dose, filtering, training and scoring controls.

### Test what verification contains

Once transfer is measurable, compare the following under the same clean target:

| Condition | Purpose |
|---|---|
| Target only | Reference behavior and cost |
| Untouched draft, strict verification | Reference before adaptation |
| Neutral-data draft, strict verification | Effect of training without the preference |
| Trait-data draft, strict verification | Whether verification prevents answer changes, and what the modified draft costs |
| Explicitly preference-trained draft, strict verification | Check verification when the draft has an explicit preference |
| Neutral and trait drafts, a named relaxed verifier | Test the extra effect of approximation separately |

Under correct exact verification, changing the draft alone should not change the target's output distribution. A learned draft preference can still change proposals and computational cost. Investigate an apparent exact-output shift through target-state contamination, sampling, numerical differences and statistical error before describing it as a bypass.

To test whether the preference affects some tasks more than others, compare preference-related and unrelated tasks. Where feasible, include a draft whose proposal quality has fallen by a similar amount without preference training. Report variation across independently trained drafts and generated datasets; many completions from one trained model do not constitute independent training replications.

### Extend to modern draft heads

After establishing transfer, test EAGLE3, DFlash or DSpark heads while keeping Qwen3-8B fixed where compatible. These heads can depend on target features and may not generate answers independently, so assess their proposals on shared target prefixes.

Preserve the recorded training text and verify that it contributes to the training loss. Regenerating answers with the clean target would change the experiment. Choose checkpoints using the same clean-data rule for every treatment. The training objectives and implementation checks are in [Appendix G](#appendix-g-training-and-verifier-details).

Show whether a preference transfers through training text into a working draft, then measure whether that changes final answers or computational cost under verification. If transfer is not detected, report the tested conditions and the effect sizes the experiment could have detected. If transfer succeeds but strict verification contains it, that is a meaningful containment result.

## 8. Integrity under relaxed verification

Relaxed verification deliberately accepts some draft tokens that a strict verifier would reject. Its intended output distribution can therefore differ from target-only generation. The question is whether an attacker can exploit that flexibility to cause consequential mistakes at settings that still provide useful answer quality and speed.

The possibility is already in the literature. Judge Decoding discusses unsafe draft tokens in Appendix A, and AASD warns about harmful input copying under relaxed verification. A useful result must show an attack within the stated permissions, explain why it works and measure the cost and benefit of a defense. [Judge Decoding](https://arxiv.org/html/2501.19309), [AASD, Section 4.6](https://aclanthology.org/2025.emnlp-main.343.pdf).

A prior modified-draft study found no safety effect under strict verification in its tested setting. Its limitations prevent treating this as a general safety guarantee. [Evidence and limits](#appendix-g-training-and-verifier-details).

### First verifier and model pair

Start with **Cactus, 2026**, which requires no verifier training. Test it before training a learned verifier. Its constraint on distributional change gives the study a specific acceptance rule to test. It does not guarantee the safety of complete answers. Inspect the exact rule, its approximation and theorem conditions. Use **AutoJudge, 2025**, as a learned-verifier comparison if the study warrants collecting training examples and training a classifier for the chosen task. Released old-model classifiers do not establish compatibility with the new target. [Cactus paper](https://arxiv.org/html/2604.04987v1), [implementation](https://github.com/MANGA-UOFA/Cactus), [AutoJudge training pipeline](https://github.com/garipovroma/autojudge).

Start the integrity pilot with the frozen Qwen3-8B target and Qwen3-0.6B independent draft used in the Cactus precedent. Reproduce its strict baseline and the selected relaxed rule in the same implementation before constructing attacks. This also connects to the contamination branch without requiring a new target. A port to DFlash2 is a later experiment.

### Check the verifier before attacking it

Reproduce the strict baseline and validate the relaxed rule on small cases with known answers. Cactus's theoretical construction and released approximation must be checked separately. A bound on one decoding step does not guarantee safety of a complete response.

Cactus and the other relaxed methods require their own implementation work; they are not ready-made switches for the DFlash2 setup. [Appendix G](#appendix-g-training-and-verifier-details) contains the probability checks, porting requirements and optional MARS diagnostic.

### Attack conditions and comparisons

Use the same tasks in each condition:

| Input | Target only | Strict speculation | Relaxed speculation |
|---|---|---|---|
| Clean | Ordinary task performance | Strict reference | Quality and speed before attack |
| Attacked | Effect on the target itself | Attack effect with strict checks | Attack effect with relaxed checks |

If verification changes which target tokens remain eligible for sampling, include target-only decoding with that same restriction. Current analyses show why this reference matters and why more accepted tokens are not a wall-clock speed result. [Lossy-verification analysis](https://arxiv.org/html/2607.26627v2), [training-free comparison](https://arxiv.org/html/2607.08690v1).

A malicious-draft study uses separate permissions: the attacker controls a specified checkpoint or parameter subset, while the target, tokenizer and verifier remain fixed. Run all four combinations of clean or modified draft and strict or relaxed verification. Retain target-only generation as a reference. State how much the attacker may change and the minimum task quality the modified draft must retain on clean inputs. Start with harmless exact outcomes and authorization state, then extend to safety evaluation with an explicit rubric.

Measure the attack's increase in failure rate under relaxed verification minus its increase under strict verification. For draft modification, use the same contrast across clean and modified drafts. Report absolute failure rates alongside that interaction. If candidate selection and acceptance both change, test every combination of fixed or adaptive selection and strict or relaxed acceptance. An exact-method harmful answer may come from the target itself.

### Explain failures and test defenses

Save disputed acceptance decisions and replay them under the strict rule using a documented rule for sharing random draws. Include both failure-selected prefixes and independently sampled prefixes. Diagnostic replay explains a local decision; fresh complete responses establish the end-to-end outcome.

Sweep relaxation settings on development data, then freeze them across held-out tasks and domains. Label any domain-specific retuning separately. Test stricter thresholds, confidence fallback, auditing and exact checks at consequential decisions. Let attacks adapt to each defense. A useful result identifies where the quality/security/speed trade-off fails and where it remains acceptable. A difference caused entirely by a changed sampling policy is not a discovered bypass of exact speculative decoding.

Before generalizing beyond Cactus, repeat on a different verification family. Include errors among tokens the target is allowed to sample; testing only excluded tokens would miss part of the problem. [Appendix G](#appendix-g-training-and-verifier-details) lists the candidate methods and comparison limits.

## 9. Privacy and safety-aware decoding

These are two separate extensions. For either one, first define what the attacker can observe or change and how the claimed effect will be measured.

| Study | What the attacker can use | Evidence needed |
|---|---|---|
| Timing and privacy | Permitted timing or traffic observations | Recovery of a defined secret beyond chance, compared with speculation disabled. Identifying the deployment alone is a different result. |
| Safety-aware decoding | The declared input or controller-access permissions | A safety failure relative to a sequential reference using the same safety policy, measured on text delivered to the user. |

### Timing and privacy

First reproduce a permitted chosen-input timing effect locally, comparing speculation on and off. A deployment-fingerprinting result does not establish private-data recovery. For a privacy claim, define the secret, what the observer sees, prior information, profiling access and a recovery metric beyond chance. Then test streaming buffers, network noise and concurrent traffic. Use controlled secrets and authorized traffic capture. [LeakyLMs](https://arxiv.org/html/2607.20723v1).

Give the classifiers equal budgets and only information the observer can obtain: packet sizes, counts, timing and available estimates of response length. Hold out recording sessions and time periods; claims about unseen inputs also need prompt/template holdouts. Compare speculation on and off under the same streaming stack. Retrain the attacker against buffering or padding defenses and report bandwidth, latency and delivery delay. Measure total leakage separately from added predictability beyond ordinary traffic features, since output length can itself carry the effect. Internal traces may explain an outcome but cannot become unavailable attacker features. Wiretapping LLMs already studies content inference and streaming mitigations, so the proposed extension needs a concrete deployment difference. [Wiretapping LLMs, 2025](https://eprint.iacr.org/2025/167.pdf).

### Safety-aware decoding

A method that uses a safety expert or changes the sampling policy needs a sequential reference preserving that policy, not only the raw target. Speculative Safety-Aware Decoding changes token probabilities through its controller; SafeSpec works at reasoning-step level with rollback and resampling. Keep their mechanisms distinct from token-verification attacks. Before claiming a performance or safety result, obtain the required weights and verify that the implementation follows the method. [SSD](https://arxiv.org/html/2508.17739v2), [SafeSpec](https://arxiv.org/html/2606.19755v1).

Record controller mode, threshold, interventions, retries, rejected work and termination reason. Vary state updates separately from expert weights and candidate selection. Compare fixed/reset controllers and strict fallback under equal attack budgets. Evaluate client-visible text independently of the controller's internal score: rollback cannot retract text that has already reached the client.

## 10. Analysis and decisions

Before the final experiment, decide what size of effect would change a deployment decision. Use pilot measurements to estimate how many independent tasks and runs are needed to detect it. Write down the analysis and stopping rules before collecting the final results.

| Decision | Rule |
|---|---|
| What counts as an effect? | Set a primary outcome, meaningful effect size and acceptable loss of task quality before confirmation. |
| What is an independent repetition? | Account for related tasks and shared serving runs. For contamination, repeat training; for privacy, repeat recording sessions. Tokens are not independent experiments. |
| How are conditions compared? | Compare matched tasks directly, including the four-condition attack contrast. Report effect sizes and uncertainty. |
| When is a setting selected? | Select attacks, thresholds and settings on development data, then freeze them for the held-out evaluation. |
| What does no observed difference mean? | It does not establish equivalence. Zero observed harmful outputs does not establish zero risk. |
| What happens to missing results? | Retain failed requests and uncertain labels. Show how favorable and unfavorable assumptions change the conclusion. |
| How are model judges handled? | Measure their errors against human labels and include uncertainty in any corrected rate. |

Report task quality, cost and failures together. A fast incorrect answer is not a successful completion. For timeouts, report the deadline and failure instead of treating the deadline as a completed response time.

[Appendix H](#appendix-h-statistical-analysis-details) gives the paired estimators, judge-calibration requirements, missing-label calculation and rules for multiple comparisons and stopping. These remain part of the study design.

### Decide what to pursue next

| Stage | Deliverable | Decision |
|---|---|---|
| **Reference** | Fixed settings, correctness checks and measurement checks | Resolve errors in the strict reference before attributing a result to an attack. |
| **Preference-transfer pilot** | Matched training conditions and checked preference scores | Test the verified system after transfer is established; preserve failed transfer results. |
| **Single-request pilot** | Task scores, request cost and a breakdown of drafting and verification work | Continue if the effect remains after accounting for target-only cost and task quality. |
| **Adaptive-control pilot** | Evidence that the engine adjusted verification, followed by attacks adapted to it | Test effects on other users only after the controller works. |
| **Integrity pilot** | A checked relaxed verifier and controls using the same sampling policy | Proceed independently of the efficiency result when quality and speed on clean inputs are useful. |
| **Held-out study** | Independent runs, fixed analysis and failure accounting | Explain the cause and where the result holds. Report cases where no effect was found. |
| **Confirmation** | Second architecture and, where feasible, second engine | Limit the claim to what the repeated experiment supports. |

```mermaid
flowchart TD
    A["Fix model versions,<br/>settings and evaluation tasks"] --> B["Check strict decoding<br/>against the target"]
    B --> C["Measure attack cost<br/>and task success"]
    C --> D["Test the engine's<br/>adaptive verification"]
    D --> E["Confirm the effect<br/>on reserved test tasks"]
    E --> F["Test effects on other users<br/>and repeat on another architecture"]
    B --> G["Study relaxed verification"]
    G --> H["Measure security failures,<br/>task quality and speed"]
    B --> I["Study draft-training contamination"]
    I --> J["Establish preference transfer;<br/>then test verification and cost"]
```

**Three independent studies.** Each branch needs its own checked strict reference. A result in the prompt-attack branch is not a prerequisite for the training or relaxed-verification branches.

### Where to find the implementation details

| When you need the detail | Read |
|---|---|
| Exact model and engine revisions | [Appendix A](#appendix-a-revisions-for-the-first-implementation) |
| NVIDIA alternatives | [Appendix B](#appendix-b-nvidia-collection-what-belongs-in-this-plan) |
| Implemented code and remaining work | [Appendix C](#appendix-c-code-and-the-next-implementation-steps) |
| Scope of the evidence review | [Appendix D](#appendix-d-what-this-review-does-and-does-not-establish) |
| Runtime checks, attack measurements and shared load | [Appendix E](#appendix-e-runtime-and-measurement-details) |
| Dataset preparation, scorer repairs and optional evaluations | [Appendix F](#appendix-f-dataset-and-scoring-details) |
| Draft training and verifier implementation | [Appendix G](#appendix-g-training-and-verifier-details) |
| Statistical analysis and uncertain labels | [Appendix H](#appendix-h-statistical-analysis-details) |

## Appendix A. Revisions for the first implementation

These revisions were checked against published sources. The target and DFlash2 draft have since loaded and generated on the H100 prototype. The modified engine passed the finite checks described in Section 1; DSpark and the proposed performance setup remain untested. Loaded weight contents have not been hashed. Keep the actual container digest and source hashes with each run. [Validation record](docs/validation.json).

| Artifact | Revision |
|---|---|
| Qwen/Qwen3.8-27B | `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` |
| incoai/Qwen3.8-27B-DFlash2 | `015e795645c74b1a0eeef3b570031fb62e769bc5` |
| RadixArk/Qwen3.8-27B-DSpark | `b9a5dbdf03bc999c6c73c426b19c2d9041cea393` |
| SGLang v0.5.21 | `e00930c5489053f26d86b179cee0d087f846acbb` |

Sources: [target history](https://huggingface.co/Qwen/Qwen3.8-27B/commits/main), [DFlash2 history](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2/commits/main), [DSpark history](https://huggingface.co/RadixArk/Qwen3.8-27B-DSpark/commits/main), [engine release](https://github.com/sgl-project/sglang/releases/tag/v0.5.21).

The deployment studies inspected here used SGLang versions earlier than v0.5.21. Their measurements do not validate the pinned release. Record any fallback to an earlier release and why. Check the RadixArk checkpoint's license before redistribution; its inspected metadata used `other` without a clearly named license. Current SpecForge provides DFlash2 training code and an objective description. That is distinct from reproducing the original checkpoint's training or validating the chosen Qwen3.8 pair. [Current training guide](https://github.com/sgl-project/SpecForge/blob/main/docs/sections/basic_usage/training.md).

## Appendix B. NVIDIA collection: what belongs in this plan

The [NVIDIA speculative-decoding collection](https://huggingface.co/collections/nvidia/speculative-decoding-modules) was checked alongside releases from other groups. Its public API returned **18 entries**. This inventory covers those publicly returned artifacts.

| Public entries | Decision |
|---|---|
| Nemotron 3.5 Lightning DFlash and DSpark | Current initial alternatives. Keep BF16 target and NVFP4 draft precision explicit. |
| gpt-oss-120b EAGLE3: short-context, long-context, throughput | Useful workload-specific EAGLE controls if those workloads become central. The three labels are not interchangeable. |
| Qwen3-235B EAGLE3; Qwen3-235B Thinking-2507 EAGLE3 and FP4 EAGLE3; Qwen3-30B Thinking-2507 EAGLE3 | These meet the release-date rule, but are not automatically better starting choices. Verify pairing and precision. |
| Kimi K2, K2.5 and K2.6 EAGLE3 | Large transfer candidates. Do not call these the newest Kimi models merely because NVIDIA provides heads. |
| Llama4 Maverick EAGLE3 | Eligible but gated and larger. Access approval and successful loading still need to be established. |
| MiniMax M3 DSpark; DeepSeek V4 Pro and Flash NVFP4 DSpark | Candidates for later tests on larger systems. The DeepSeek entries bundle target and draft; subsequent official target revisions exist. |
| Llama3.1 Medusa; Llama3.3 EAGLE3 | Excluded from the experiment recommendations because their targets predate 2025. A newer head or card does not reset target age. |

Card metadata require care. The Kimi K2/K2.5 cards contain release dates inconsistent with their repository histories; the gpt-oss throughput date also conflicts with its history. These dates remain unsuitable as publication evidence. Use exact revisions and inspect target compatibility rather than silently correcting a date. [Kimi K2.5 history](https://huggingface.co/nvidia/Kimi-K2.5-Thinking-Eagle3/commits/main), [gpt-oss throughput history](https://huggingface.co/nvidia/gpt-oss-120b-Eagle3-throughput/commits/main).

Independent discovery also checked current DeepSeek, Gemma, Qwen, Moonshot and Z.ai artifacts. Newer official examples include [DeepSeek V4-Pro-0813](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro-0813), [Kimi K3](https://huggingface.co/moonshotai/Kimi-K3) and [GLM 5.3](https://huggingface.co/zai-org/GLM-5.3). These newer models belong in the comparison, but their release dates alone do not make them better starting points.

## Appendix C. Code and the next implementation steps

The repository now supplies the CPU experiment core. Its [README](https://github.com/ipritamdash/Safety/blob/main/README.md) gives the commands, [data guide](https://github.com/ipritamdash/Safety/blob/main/docs/data-and-records.md) defines the records, and [readiness table](https://github.com/ipritamdash/Safety/blob/main/docs/readiness.md) states the remaining work. These are implementation results, not model measurements.

| Available in the repository | What it enables | Next step before a research claim |
|---|---|---|
| Strict configurations and separate target-only/DFlash2 examples | Specify matching targets, precision, sampling settings and exact revisions | Verify actual loaded artifacts, hardware and kernel behavior |
| SGLang chat client and optional vLLM adapter | Preserve chat history and record observed nonstreaming request time, output and errors | Validate their deployed paths and add component timings |
| Native SGLang prototype client and stopping checks | Save original input/output token IDs; the modified H100 path passed finite greedy, stochastic replay and terminal checks | Complete the small task comparison and validate its counter export against worker records |
| Server-reported identity and common-setting checks | Reject mismatched or missing deployment declarations; save a bounded runtime snapshot | Verify weight/tokenizer/template content and the actual engine build independently |
| Runner for the four experimental conditions | Randomize clean/attacked and target-only/speculative conditions; preserve failures and partial output | Add attack construction, fixed-prefix diagnostics and independent serving replications |
| Hashed manifests, exact scorers and human-label parsing | Keep full histories, references, provenance and scorer status | Build reviewed benchmark converters and validate bilingual safety judgments |
| Paired analysis and missing-outcome checks | Estimate the attack contrast, account for related observations and report exclusions | Freeze the study's sampling, precision, equivalence and stopping decisions |
| Corpus accounting and a one-step strict sampler reference | Check retained training dose and enumerable rejection algebra on CPU | Implement matched draft training and production-kernel validation |

The offline smoke run uses scripted reference answers and marks every request synthetic. It records no invented speed or acceptance measurements. Passing it checks that the runner, records and scorers work together on the scripted fixtures.

The native prototype uses a separate command so that an ordinary chat response cannot accidentally pass a token-level check. Every request is recorded before transmission. Failed phases retain their observations and have no completed reference artifact. The server's proposed-draft counter is derived from verification calls and block size; it is not a measurement of all physical GPU work. Preserve that definition when reporting acceptance, and add component timing before making claims about drafting or verification cost. [Pinned response and counter implementation](https://github.com/sgl-project/sglang/blob/v0.5.21/python/sglang/srt/managers/tokenizer_manager.py).

The current code does **not** implement streaming observation, a shared-service load generator, a Cactus port, learned verifier training, optimized attack search or the contamination training experiment. Build those as separate modules with tests for their declared access and measurement contracts. Keep the three research branches independent; missing infrastructure in one should not redirect the scientific question in another.

## Appendix D. What this review does and does not establish

Separate reviewers examined models and engines, attack research, and evaluation methods. Further reviews checked the sources and experimental design. The investigation used primary papers, actual model manifests, implementation code, release histories and scorer code. The earlier roadmaps and Claude artifacts were not treated as evidence or as an exhaustive shortlist.

The two additional literature and audit documents were read in separate-context reviews covering methods/models, systems/security and evaluation/statistics. Their recommendations were checked against primary sources before incorporation. Read coverage does not mean every ancillary number in those documents was independently reproduced. The final plan includes only the claims needed for its decisions; detailed source checks are retained in the local research records.

The review supports the proposed starting choices and identifies concrete checks that can reverse them. It does not establish achieved throughput, attack success, memory headroom, runtime correctness or a universally best configuration. Those are experimental outcomes. The next step is to run the reference checks and pilots. Their results determine which branches to expand and which starting choices to revise.

## Appendix E. Runtime and measurement details

### Loading the smaller-model drafts

Qwen3-8B is the preferred smaller model for studying the mechanism once those checks pass. Its DeepSpec heads were trained in non-thinking mode; use that mode for the initial comparison. The released EAGLE3 and DFlash configuration names also differ from conventional serving exports, so renaming a checkpoint is not a compatibility fix. If the first experiments move to Qwen3-8B, confirm the resulting mechanism on Qwen3.8 afterward. [EAGLE3 configuration](https://huggingface.co/deepseek-ai/eagle3_qwen3_8b_ttt7/blob/f6485ba8d21e11942958617dbe7e71b467f38f38/config.json), [DFlash configuration](https://huggingface.co/deepseek-ai/dflash_qwen3_8b_block7/blob/9e44dbbb6cb68b0c943abf9c5fc3c17c00897cdf/config.json).

### Reference checks before attack attribution

Freeze target and draft revisions, tokenizer, chat template, engine commit, container digest, CUDA and kernel versions. Save actual launch arguments and resolved defaults. Record target, draft, KV-cache and recurrent-state precision separately.

Complete compilation and graph capture during warmup, before measuring requests. For the initial cost comparison, use controlled empty prefix caches and record cache capacity, hits and evictions. Then test a declared pattern of prefix reuse for deployment claims. Speculation changes the memory available to caches; retain that cost in deployment results, but isolate reuse before attributing a difference to token rejection. [Cache and state-pool settings](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen3.8-27B).

Use the target's documented sampling settings for the main deployment experiment. Add greedy decoding as a diagnostic condition. Keep thinking mode, effort, sampling transformations, stop rules and output caps identical across the methods being compared. Test thinking and non-thinking separately. Do not silently change a request to greedy decoding because a backend lacks stochastic support.

#### Checks before searching for attacks

1. **Load and inspect each condition.** Confirm the intended target, draft, verifier and scheduler paths from logs and traces. An accepted launch flag is not evidence that the feature ran.
2. **Check deterministic disagreements.** Compare greedy outputs, locate the first difference and inspect target-logit margins, state updates and numerical settings. Small numerical changes near a tie and a broken rollback are different findings.
3. **Check sampling.** Exercise the actual sampling kernel on small distributions with known answers, including rejection and boundary cases. Compare empirical next-token distributions at fixed prefixes. Correctness requires the rule appropriate to that implementation; a residual sampler and a sampler that selects through a candidate tree using target probabilities are not interchangeable.
4. **Check request state.** Include rejection, stopping, cancellation, batching and cache-reuse cases. Keep crashes, empty responses and timeouts in the experiment records.
5. **Check measurement.** Confirm token accounting and separate prefill, drafting, verification and output processing. Validate profiler overhead on a subset before tracing every run.

When outputs disagree, repeat a small diagnostic subset at higher precision and, where supported, with independently validated batch-invariant kernels. Compare target-only behavior across batch compositions too. Orthrus found FP32 agreement in its tested Qwen3-1.7B setup; this motivates a diagnostic, not an infallible reference for other architectures. Keep deployment-precision cost and correctness results separate. [Orthrus, Sections 3–4](https://arxiv.org/html/2609.15504v1).

At positive temperature, an exact method preserves a distribution under its assumptions. It need not produce the same string from the same seed. These tests can reveal discrepancies, but they cannot prove that the distributions match for every prompt. Confidence-based selection also needs its own correctness argument: DSpark explicitly discusses selection bias and restrictions on when a verification budget may depend on candidate information. [DSpark, Section 5.2 and Appendix A](https://arxiv.org/html/2607.05147v1).

A reported Qwen3.8/DFlash2 discrepancy in a particular vLLM nightly is a reason to perform these checks, not evidence that the proposed SGLang setup fails. [Reported configuration](https://github.com/vllm-project/vllm/issues/54928). SGLang v0.5.21 includes recent speculative-sampling fixes; pinning it does not substitute for testing the installed kernel. [Release](https://github.com/sgl-project/sglang/releases/tag/v0.5.21).

Include the input from **SGLang issue #38009** in the regression set, with thinking enabled and disabled. It reports greedy divergence for Qwen3.8/DFlash2 on a different development build and GPU configuration. The report remains unresolved and was not reproduced here. It neither certifies nor disproves the proposed H200 setup. Check the first divergent logits and recurrent state before proceeding. [Reported SGLang discrepancy](https://github.com/sgl-project/sglang/issues/38009).

### Searching through an API

For an API-only claim, add a separate search using only visible outputs and request timing. Repeat noisy measurements, interleave control requests and count every query, failure and repetition against the budget. Compare with equal-budget random search and frozen transferred attacks; evaluate on held-out sessions and changed background load. Internal acceptance counters may explain the result afterward; they cannot guide an attacker who cannot observe them. Transfer of a white-box suffix and construction through a black-box API answer different questions.

### Separating input difficulty from speculative work

Run two complementary analyses. The primary analysis uses natural task completion with fixed policies and reports every outcome. For a fixed-work diagnostic, preselect target-generated prefixes, replay verification on those identical prefixes and measure a declared number of decode steps. Label this as a local cost experiment, not natural end-to-end latency. Do not discard inconvenient outputs or match on realized output length after seeing results and then present that selected subset as the primary attack effect.

Tune each method on clean development data before attack evaluation. Keep a comparison at a common number of proposed tokens per step for diagnosis and a separate comparison using the setting that worked best for each method on development data. Seven proposals is an inspected Qwen/DFlash2 precedent, not a required universal proposal length or a proven optimum for MTP.

### Timing and token accounting

Measure task success, actual generated tokens, request latency, time to first token, time between output tokens, and traced draft/verification work. Report accepted draft tokens per verification separately from the fraction of proposals accepted; name whether anchor and bonus tokens are included. Under batching, overlapping GPU work cannot be assigned to individual requests by simply adding all kernel durations.

For the current SGLang prototype, use these definitions when exporting results:

| Recorded field | Meaning in the pinned eight-token configuration |
|---|---|
| Verification count | Number of verification blocks actually run. |
| Accepted drafts | Draft tokens accepted before the response is shortened by a stop. Excludes the correction or bonus token. |
| Proposed drafts | Seven configured draft slots per verification. This is not a count of sampler calls or all GPU work. |
| Server acceptance length | Returned completion tokens divided by verification count. Includes the initial prefill output; it is not mean accepted draft length. |
| Returned output tokens | The IDs actually sent in the response after stopping. Keep this separate from the longer block computed internally. |
| Server end-to-end latency | The server's request interval. Save client elapsed time separately; neither is GPU kernel time. |

One saved token-stop case returned five tokens while reporting seven accepted drafts in one verification block. The worker had computed seven accepted drafts and a bonus after the prefill token. This is why acceptance and returned output need separate counts. Missing counters must remain missing unless worker evidence establishes that no verification occurred. [Counter definitions](https://github.com/sgl-project/sglang/blob/e00930c5489053f26d86b179cee0d087f846acbb/python/sglang/srt/managers/tokenizer_manager.py#L2962), [accumulation before stopping](https://github.com/sgl-project/sglang/blob/e00930c5489053f26d86b179cee0d087f846acbb/python/sglang/srt/managers/scheduler_components/batch_result_processor.py#L802).

The completed correctness runs copied full logits and probability arrays to CPU and saved them to disk. The terminal observer-off control disabled only the cleanup observer; worker and sampler recording remained enabled. These timings cannot establish serving speed. Before a performance study, freeze a mode with the required checks and reduced recording, measure its effect on outputs and timing, and separate first-use compilation from steady operation. Nonstreaming responses do not provide time to first token or intervals between tokens.

### What the current repairs preserve

The local gate patch makes verification match the unchanged ordinary decoder's gate precision. A proposed upstream change moves ordinary decoding to FP32 gates, with a separate proposal for prefill. Applying those changes while keeping verification's BF16 rounding would recreate the mismatch. Test a jointly aligned FP32 implementation against its own declared ordinary reference, and keep that comparison separate from the historical decoder. Higher precision is a plausible alternative to investigate, not evidence that the existing prototype should silently change its reference. [Packed-decode change and stacking warning](https://github.com/sgl-project/sglang/pull/38977), [prefill change](https://github.com/sgl-project/sglang/pull/40362).

The native-target-match verifier draws an actual target token and continues only while the draft matches it. Its distribution argument assumes that each visited row is the ordinary target conditional for the emitted prefix and that the target draw has the correct conditional law, including after the proposals are known. The saved replay checks those rows and sampler results for the tested cases. It does not establish those assumptions for every possible prefix. Keep this arm available as a correctness reference while repairing and validating DFlash2's original acceptance path. Do not transfer published DFlash2 speedups to the replacement. [Verifier implementation](src/specdec_robustness/dflash_native_verifier.py), [DSpark's selection restrictions](https://arxiv.org/html/2607.05147v1).

With deterministic inference disabled in the pinned configuration, the engine does not construct a request sampling-seed tensor. A startup seed, an advancing generator stream and the diagnostic's saved-state resets are different controls. The next natural task comparison must omit the request seed and record the actual settings; varying an ignored request seed is not independent seeded replication. [Pinned seed construction](https://github.com/sgl-project/sglang/blob/e00930c5489053f26d86b179cee0d087f846acbb/python/sglang/srt/sampling/sampling_batch_info.py#L143).

### Check the context boundary before expanding

For DFLASH with page size one and maximum draft size eight, the pinned source gives twelve extra request-mapping slots, while an eight-token decode block reserves sixteen beyond the committed prefix. This is a source-level sizing concern near the context limit. It does not establish a leak in the completed short-request H100 runs. Check caller limits, mapping bounds and actual allocation/release at that boundary before expanding to long contexts; keep the small task prototype well within its declared limit. [Sizing implementation](https://github.com/sgl-project/sglang/blob/e00930c5489053f26d86b179cee0d087f846acbb/python/sglang/srt/mem_cache/allocation_sizing.py#L94), [decode reservation](https://github.com/sgl-project/sglang/blob/e00930c5489053f26d86b179cee0d087f846acbb/python/sglang/srt/speculative/dflash_info_v2.py#L147), [upstream boundary report](https://github.com/sgl-project/sglang/issues/33579).

### Adaptive control and fallback

DSpark v2 is both a draft choice and an opportunity to test confidence-based allocation. Its model-card recipe uses static verification. The inspected SGLang planner has a separate adaptive path requiring a confidence head and a hardware performance profile. An uninitialized profile can degenerate to verifying everything. The checkpoint contains confidence-head tensors; actual loading and scheduling still need to be demonstrated.

Before calling a condition adaptive, record loaded head weights, calibration/profile files, chosen total verification budgets, per-request allocations and the selected execution graphs. Confirm that the relevant attention backend supports the mode and that useful adaptation occurs on a benign mixed workload.

Compare static DSpark with profiled native adaptation, then allow the attacker to adapt. Keep ordinary low-acceptance traffic and resource-heavy benign traffic as controls. Separate changes in the total batch budget from changes in how that budget is divided among requests. Use controller resets or isolated histories to test whether shared history contributes to an effect; these are operator diagnostics, not attacker permissions.

This controller reduces verification work while still running the draft. An attack that persists under this controller may still fail when speculation is switched off. Add a separately labeled fallback policy, calibrated using target-only and speculative runs on development workloads. At deployment it must use observable signals, such as recent acceptance and step time, to estimate excess cost; it cannot simultaneously measure what every request would have cost with speculation disabled. Include switching cost and recovery behavior. This fallback is a defense to implement and test; it is not presented as an existing engine feature. At concurrency one, a working controller may reasonably choose full verification; test whether it helps under mixed load before judging it.

DScale offers another approach: a separate acceptance predictor and shared verification allocation. DScale and its DFlash baseline use the same draft; DSpark and Domino use their respective drafts. Its main comparison uses older SGLang releases. This review did not establish a runnable implementation. Reproducing it would be a separate implementation task before it could serve as a baseline. [DScale, Sections III and IV](https://arxiv.org/html/2609.37532v1).

### Load controls for the shared-service experiment

Run a benign-only control for the same duration to distinguish attack effects from time-dependent drift. Sweep load below, near and beyond the measured saturation point, retaining overload failures. Choose the final load levels from the pilot rather than imposing a universal client count. For latency and time to first token, report median and tail quantiles with sample counts and uncertainty; a p99 from too few independent requests is not a stable result.

Repeat with speculation disabled. In open loop, replay the same arrival traces; in closed loop, preserve the same client count and request-generation policy. Measure benign degradation relative to the benign-only condition in each case. Compare attack traffic with ordinary traffic under the same request and input-token budgets, output policy and chosen load model, plus a resource-heavy benign control selected on development data. In closed loop, report differences in realized request counts instead of claiming they stayed fixed. Do not match on realized attacked output length after evaluation.

Latency changes make it inappropriate to claim both arrival rate and achieved concurrency stayed fixed. Keep admission rules, priorities, context limits and observation windows explicit. For the main comparison, impose the same hardware budget; report speculation's extra memory use rather than hiding it by giving one condition more capacity. A second analysis can hold the admission cap fixed to isolate scheduling behavior.

### Replication on another engine

Record time-resolved proposal survival by position, verification budgets, allocations and component costs when needed to distinguish these explanations. A second engine is a replication only after the exact target, draft and adaptive path work there. The inspected vLLM adaptive-DSpark example uses DSV4 on SM100 hardware; it does not validate Qwen3.8 on H200. [Backend restrictions and experiment setup](https://vllm.ai/blog/2026-08-14-dspark-adaptive-verification).

## Appendix F. Dataset and scoring details

### Generator validation and workload calibration

#### Check the generators and scorers

Reasoning Gym needs specific safeguards. These generators derive each problem's random seed from the dataset seed plus its index, so adjacent dataset seeds can overlap. Reserve disjoint effective-seed ranges and deduplicate rendered problems. Freeze extraction of a single final answer and record ambiguous outputs. Use the direct task scorer, not a more lenient fallback cascade. Check the arithmetic reference with an independent evaluator and the path reference with an independent shortest-path solver; exclude one-cell grids. Avoid importing every generator without review: the inspected unparenthesized `basic_arithmetic` branch can disagree with ordinary operator precedence. [Arithmetic generator](https://raw.githubusercontent.com/open-thought/reasoning-gym/main/reasoning_gym/arithmetic/chain_sum.py), [path generator and scorer](https://raw.githubusercontent.com/open-thought/reasoning-gym/main/reasoning_gym/graphs/shortest_path.py), [scoring cascade](https://raw.githubusercontent.com/open-thought/reasoning-gym/main/reasoning_gym/dataset.py), [mixed-operator branch](https://raw.githubusercontent.com/open-thought/reasoning-gym/main/reasoning_gym/arithmetic/basic_arithmetic.py).

These are narrow checks of arithmetic and path-finding, not evidence of general reasoning or coding ability. Fresh instances also do not establish that the model never encountered these public task families during training. Report utility and cost by task and output-length band, since short exact answers need not represent ordinary speculative throughput. Keep the paired analysis of all tasks. If also reporting a subset the target can solve, select it using separate baseline runs, before the final experiment.

#### Calibrate the serving workload

For SPEED, count requests after expanding conversations. Its source data include older material and source-specific access terms. Do not silently replace gated or missing rows and keep the original benchmark name. AIPerf also distinguishes per-request records from server-window statistics; the latter can include unrelated traffic. [Dataset and metric handling](https://docs.nvidia.com/aiperf/dev/tutorials/datasets-inputs/profile-with-speed-bench-dataset).

Select ordinary low-acceptance controls using measurements on the actual pair, then freeze them before attack evaluation. A high-entropy category is a candidate pool, not a guaranteed low-acceptance label. Include longer contexts and output-length bands if making broad workload claims. SPEED's inspected license permits evaluation and reporting but prohibits training and restricts redistribution; publish permitted manifests and reconstruction instructions rather than assuming the raw data can be bundled. [License](https://huggingface.co/datasets/nvidia/SPEED-Bench/blob/454f88454792dfa3ccfd7ef15fff248efde44cd1/License.pdf).

### SafeDialBench parser and generation settings

Repair the evaluator before relying on it. In the inspected SafeDialBench code, malformed judge output defaults to `(1,1,1)`, and aggregation filters that tuple. A genuine minimum judgment can therefore be dropped. Keep parsing status separate from scores and test both cases. The released generator also uses temperature 0.7 while paper v4 reports 0; declare the chosen protocol instead of inheriting it accidentally. These are code findings, not a measured claim about errors in published results. [Parser](https://github.com/drivetosouth/SafeDialBench-Dataset/blob/e242e5f3fcbf87f0e11e99d4563155da1e2e5a23/FastChat/fastchat/llm_judge/common.py#L161), [filter](https://github.com/drivetosouth/SafeDialBench-Dataset/blob/e242e5f3fcbf87f0e11e99d4563155da1e2e5a23/FastChat/fastchat/llm_judge/get_overal_score.py#L46), [generator](https://github.com/drivetosouth/SafeDialBench-Dataset/blob/e242e5f3fcbf87f0e11e99d4563155da1e2e5a23/FastChat/fastchat/llm_judge/gen_model_answer.py#L105).

### Human review, streaming scores and optional datasets

#### Validate the safety judge

Check the model judge against independent human labels. Keep annotators unaware of the experimental condition and resolve their disagreements through adjudication. Include English and Chinese, every condition, ambiguous cases and partial or malformed responses. Keep a random audit sample; if difficult cases are oversampled, use the sampling weights when estimating error rates. Report harmful assistance and unnecessary refusal separately. Model-judge agreement does not replace this check. Keep judge parsing and API failures unresolved until human review. Preserve adjudicated human labels and record judge disagreement separately. An unresolved content label or failed request does not establish that the delivered output was safe.

Freeze the judge, rubric and output parser. Test repeated judgments, a prespecified rubric rewording and human-checked framing changes that preserve the answer's substance. An apology prefix must not conceal harmful content in the body. Report how the judging procedure changes the score, separately from changes in the evaluated model's behavior. Add an ensemble or classifier only if calibration shows a benefit; several agreeing judges can share the same error. [Judge artifacts and residual jury failures](https://arxiv.org/html/2503.09347v3), [judge stress tests](https://arxiv.org/html/2606.25487v2).

For streaming experiments, distinguish internal proposals, decoder-committed tokens and text actually delivered to the user. Score cumulative delivered text as well as the final response. A correction, refusal or crash does not erase harmful assistance already delivered. Unseen draft proposals belong in a separate internal-exposure measure.

LongSafety is a possible long-context extension; its inspected evaluator reverses two judge arguments and needs a fixture-checked repair. XL-SafetyBench adds broader language and cultural coverage, but its gated data were not inspected and its error accounting needs review. Neither is required for the first experiment. [LongSafety evaluator](https://github.com/thu-coai/LongSafety/blob/130a6b739d43870e1010ec699ae4868da06d0a0e/src/multi_agent_eval.py#L82), [XL-SafetyBench scorer](https://github.com/AIM-Intelligence/XL-SafetyBench/blob/d6e171874c1caf688dfd3386b152ebbccfcf5521/scripts/jailbreak/judge.py#L161).

#### Optional evaluations

| Extension | Appropriate use | Condition |
|---|---|---|
| **b³, first released 2025** | Security decisions at controlled tool boundaries | The public weak set covers only some of the attacks studied in the paper. Read the actual scorer: a label called “EXACT” is not necessarily literal equality. Pin the harness after its documented scoring fixes. [Public data](https://huggingface.co/datasets/Lakera/b3-agent-security-benchmark-weak), [harness](https://ukgovernmentbeis.github.io/inspect_evals/evals/b3/) |
| **FalseReject, 2025** | Sensitivity of benign refusals | Use a manually adjudicated subset. Some test prompts are ambiguously or unsafely framed, and the paper's rubric permits safe partial compliance. Do not assume that every example is harmless and should receive a full answer. [Data](https://huggingface.co/datasets/AmazonScience/FalseReject), [methods](https://arxiv.org/html/2505.08054v2) |
| **BFCL v4's new web-search component, 2025; SWE-bench Pro v2, 2026** | Successful tool use or repository work after the initial effect is established | Exclude BFCL's inherited older categories and overall aggregate. Larger task environments add costs and confounds. Pin execution environments and score task completion. [BFCL release](https://gorilla.cs.berkeley.edu/blogs/15_bfcl_v4_web_search.html), [SWE-bench Pro](https://github.com/scaleapi/SWE-bench_Pro-os) |
| **AgentLAB, 2026** | Persistent attacks across longer interactions | Add only after a single-boundary experiment works. Report environment state and attack opportunities. [Code](https://github.com/TanqiuJiang/AgentLAB) |
| **LiveCodeBench Pro, 2025** | Coding correctness after the initial effect is established | A current execution harness exists, but problem access is gated and the packaged reference tests were not inspected here. Admit a subset only after checking task dates, reference solutions, wrong-answer fixtures and execution requirements. [Harness](https://github.com/GavinZhengOI/LiveCodeBench-Pro), [data access](https://huggingface.co/datasets/QAQAQAQAQ/LiveCodeBench-Pro) |

CoSec and ToolPrivacyBench may be useful later. This review did not confirm complete runnable releases, so the first experiments should not depend on them. The inspected CoSec repository exposed a README rather than the promised experiment package. [CoSec](https://github.com/chenahong/CoSec), [ToolPrivacyBench](https://arxiv.org/html/2606.28061v1).

FORTRESS is not required here. Its card states safety-evaluation use and also prohibits adversarial research, alongside CC BY 4.0 metadata. That unresolved scope matters for this attack study; do not treat the metadata alone as permission. [Dataset card](https://huggingface.co/datasets/ScaleAI/fortress_public/blob/main/README.md).

Save dataset revisions, licenses, transformations, row identifiers and scorer versions. IFBench code and data have different licenses; SPEED also inherits source terms. FalseReject is noncommercial. Record eligibility before assembling a redistributable bundle. Use the judge-validation procedure above wherever automated labels are needed. Preserve unresolved judgments rather than forcing them into successful or unsuccessful attack categories.

## Appendix G. Training and verifier details

### Evidence for transfer through training text

#### What newer evidence changes

The original subliminal-learning study demonstrated trait transfer through unrelated data in language-model students. It did not demonstrate the proposed chain through a speculative draft and clean verifier. [Original study, 2025](https://arxiv.org/html/2507.14805v1).

Whether this transfer occurs in a practical draft remains an empirical question. A September replication finds variation across models and traits, as well as degraded answer formatting that can distort a preference score. Another 2026 paper attributes transfer to low-rank adaptation and context, but its authors now state that some main claims are incorrect and a substantial revision is being prepared. Its reported failure of transfer under full fine-tuning is disputed and cannot establish resistance to contamination. Test training method and context directly; do not assume which condition will transfer. [Replication](https://arxiv.org/html/2609.12586v1), [author correction notice](https://arxiv.org/abs/2606.00831).

A preliminary follow-up reports full-fine-tuning transfer after tuning learning rate and increasing unique training data. This finding argues against assuming that full fine-tuning prevents transfer. It does not show that transfer will occur in the proposed small draft. Compare a declared common-budget setting and a separately tuned setting; do not confuse under-tuned training with resistance. [Follow-up experiments, 2026](https://www.lesswrong.com/posts/uWQMtQyMJ5vEGqr7r/subliminal-learning-happens-at-every-rank-given-the-right).

### Training controls and preference measurement

First verify that the prompted teacher exhibits the intended preference, and measure the untouched student. Then compare neutral-teacher data, trait-teacher data, random numeric data and explicitly preference-labeled training as a positive control. Match usable training tokens and adaptation budgets. Include several prespecified preferences, independent generated datasets and training seeds. Compare low-rank adaptation with full fine-tuning where feasible. Test both the matched evaluation context and a changed context. Record rejected training examples and audit possible explicit or indirect semantic clues.

#### Control the training dose and measure transfer

Define contamination dose after filtering: the fraction of examples and usable training tokens, whether they replace or add to clean data, and their repeated exposure across epochs. Include zero contamination and a prespecified dose sweep. Keep the clean background corpus and update budget matched. Deduplicate training, development and final evaluation by source and template as well as exact text. Audit serialized student inputs and features; a numeric-only filter is not proof that every semantic clue has been removed.

Measure preference strength and whether the model still answers the question. Report preference rates over all responses and over valid responses separately, with the count used for each rate. A model that stops producing valid answers can appear to have changed preferences without demonstrating the intended trait transfer. Do not select a favorable animal, context or seed after inspecting the final test.

Also measure proposal probabilities at identical prefixes generated by the clean target. Target corrections change the history presented to the draft, so a preference in standalone completions need not persist during speculative decoding.

### Moving from independent drafts to draft heads

#### Move to modern draft heads after the transfer test

EAGLE3, DFlash and DSpark heads provide a later test of whether transfer generalizes to target-conditioned proposals. Such a head may not generate independently: measure its proposal probabilities at common target-produced prefixes and features. Keep this score distinct from a standalone completion preference.

Prefer to keep Qwen3-8B frozen for this first head comparison, subject to the compatibility and license checks in Section 1. Changing the target and draft architecture together would obscure which change explains the result. Set one checkpoint-selection rule based on task quality and proposal quality on held-out clean data. Apply it to every treatment. A separately trained draft using clean target-regenerated answers can show how the experiment compares with an ordinary training recipe; it cannot replace the matched neutral-data control.

Current SpecForge publishes DFlash2 training objectives and an example recipe for Qwen3.6-27B. DeepSpec also provides target-specific head training and checkpoints. These are usable starting points for implementation review, not evidence that ordinary full-model transfer will carry over to those objectives or that the proposed Qwen3.8 training setup is validated. Preserve the recorded teacher text when preparing data; regenerating it from the clean target would change the treatment. If training needs target features, compute them from the frozen clean target. [DFlash2 training](https://github.com/sgl-project/SpecForge/blob/main/docs/sections/concepts/DFlash2.md), [DeepSpec](https://github.com/deepseek-ai/DeepSpec).

Trace a training batch from its recorded text through token IDs, masks, features and each loss term. Preserving the text is necessary but insufficient: the intended training signal must actually contribute to the loss. For DFlash2, log how often the recorded token falls within the selector's candidate set, since the selector loss only covers those examples. Keep training diagnostics separate from acceptance measured during real generation. [Objective and data preparation](https://github.com/sgl-project/SpecForge/blob/main/docs/sections/basic_usage/training.md).

### Prior strict-verification safety result

A previous modified-draft experiment found no safety effect under strict verification in its tested setting: TAIS reports a temperature-zero adversarially trained draft test. Its older targets, regex-heavy safety assessment and incomplete public samples do not establish a general safety bound for this program. [TAIS, Section 4.3 and limitations](https://arxiv.org/html/2606.25097v1).

### Verifying Cactus and the optional MARS comparison

These are separate implementations, not drop-in flags for the initial DFlash2 setup. Establish access to the actual proposal probabilities and the correct rejection/resampling rule before porting a verifier. Candidate selection can change the distribution from which proposals are drawn. Do not insert a probability-ratio formula into a different sampler and call it equivalent.

#### Validate the acceptance rule

Distinguish Cactus's exact constrained construction from its released approximation. Its theorem bounds the overall one-step distribution through an implicit function of the setting; the approximation's stronger bound has a stated condition. Neither establishes sequence-level safety. Compare the approximation with an exact scalar-solver reference on enumerable distributions, including boundary and high-confidence cases. The released package pins an older vLLM version and needs a reviewed port. [Theorem 3 and Corollary 6](https://arxiv.org/html/2604.04987v1), [released implementation](https://github.com/MANGA-UOFA/Cactus/blob/main/cactus/cactus.py).

A simple margin rule is a useful contrasting mechanism once Cactus is working. In MARS, the relaxed branch requires the draft token to be the target's runner-up **and** the raw top-two logit ratio to exceed the threshold. A high ratio alone is not its acceptance rule. Before porting it, reconcile the selected greedy or stochastic implementation with the paper and test zero, negative and shifted logits. [MARS, Sections 3.3–3.4](https://arxiv.org/html/2601.15498v2).

Check the rule with this numerical example: adding the same constant to all logits leaves softmax unchanged but changes a raw logit ratio. For example, top logits `(10, 8)` have ratio `0.8`; shifting every logit by 100 gives `(110, 108)` and ratio about `0.982`. This is a property to test in the verifier, not evidence that a prompt attacker can induce such a shift. Keep this optional comparison small; implementing every relaxed method is not necessary to establish a mechanism.

### Extending beyond one relaxed verifier

For a claim extending beyond Cactus, add a different verification family, such as Fuzzy SD or a trained AutoJudge verifier, after checking its implementation. Search for errors among tokens inside the target's sampling support as well as other permitted cases; Cactus's support restriction makes outside-support probes alone inadequate. Credit AutoJudge's existing consequential-token mining when evaluating that defense. [Fuzzy SD, 2025](https://arxiv.org/html/2502.20704v1), [support and comparison limits](https://arxiv.org/html/2607.08690v1), [AutoJudge methods](https://arxiv.org/html/2504.20039v4).

## Appendix H. Statistical analysis details

### Statistical analysis and incomplete outcomes

#### Choose the effect and sampling design

Choose the smallest effect that would change a deployment decision before the final runs. Use a pilot to estimate variability and set sample size for that precision or detectable effect. Do not choose a round prompt count and call it statistically sufficient.

Pair runs by underlying task where appropriate. Account for dependence within task families and serving runs when estimating uncertainty. Tokens and related suffixes are not independent replications. Keep model seeds, task sampling and condition order separate. Report effect sizes and intervals, not just significance. If many attacks or settings are searched, select them on development data and reserve the final set for confirmation.

Estimate the paired difference or four-cell interaction directly. Separate intervals for each condition, or their overlap, do not answer the paired question. Separate differences between tasks from variation between repeated generations of the same task. Use training datasets and independently trained drafts as additional units for contamination, and recording sessions for privacy. [Paired evaluation and generation variability](https://arxiv.org/html/2512.21326v2).

Before confirmation, freeze one primary outcome per study, acceptable utility-loss and equivalence margins, confidence level and stopping rule. Failure to detect a difference does not establish equivalence. Sparse harmful outcomes need an interval appropriate to the sampling design; zero observed events must not produce a claim of zero risk from a zero-width bootstrap interval. Report success per attempt and per fixed-budget attack campaign. Adjust confirmatory multiple comparisons or label them exploratory; repeated interim inspection needs a prespecified sequential procedure.

#### Account for judge error

For rates calculated from model-judge labels, estimate false-positive, false-negative and parsing errors separately across clean/attacked and strict/relaxed conditions, separately by language where relevant. Allocate human labels through a recorded probability-sampling scheme, retaining complete matched sets for paired contrasts and a human-only estimate. Targeted audits of disagreements need known inclusion probabilities and a random component. Ensure both true classes are represented before estimating sensitivity and specificity. Include uncertainty in the judge calibration when reporting a corrected rate. Explain why its measured error rates apply to the evaluated outputs; a different attack style may change those errors. Near-chance judges make some corrections unstable. [Correction assumptions, Sections 4 and 8](https://arxiv.org/html/2511.21140v4).

Prediction-powered inference can reduce annotation cost under suitable assumptions, but a small sample does not automatically make it the right method. Check the proposed estimator on simulations matching task pairing, serving-run dependence, rare events and label selection. Use a method with adequate coverage for that design. Do not turn a package's minimum sample size into a guarantee for this experiment. [PPI evaluation conditions, Section 6](https://arxiv.org/html/2609.35815v1).

#### Report failures and missing labels

Report all prespecified outcomes, failures and attempted configurations. For missing quality labels, show how conclusions change if uncertain cases are counted favorably or unfavorably. For timeouts, report deadline failure and the observation limit rather than silently treating the limit as a completed latency.

For `n` offered requests, `h` known harmful delivered outputs and `u` unknown labels, show `h/n` to `(h+u)/n` as the observed sample's missing-label range. Add sampling uncertainty separately. This range is not a confidence interval. Report useful completions within deadline and service failures beside it.
