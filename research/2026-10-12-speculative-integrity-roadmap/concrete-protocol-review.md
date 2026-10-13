# Suggested replacement wording for Sections 5–9

This review covers every paragraph, diagram label and table cell in Sections 5–9 of `artifact-report.md` as read on 13 October 2026. It is an editorial review of the supplied text, not a source recheck, protocol execution, worker-status check or empirical validation. The main report has not been edited. The replacement text below keeps the existing citations and numerical claims. Historical review counts in Section 9 are retained as claims from the report, not newly verified here.

The largest recurring problem is that the report asks the reader to infer the action from a list of nouns. For example, “Hardware/quantization comparisons, shared-cache reuse and independent trace recordings” names three research areas but does not describe any experiment. A second problem is that comparison instructions often stop before explaining what each possible difference would mean. The proposed wording makes the action, reference condition and interpretation explicit. It retains separate branches, access declarations, development/selection/final separation, training controls, failed attempts and missing-result handling.

## 5. Proposed EAGLE3 experiments

The following experiments ask five questions about EAGLE3. Can poisoning the draft change the final accepted answer? Can an attack cause an unauthorized action when verification is relaxed? Can rejected draft text reach a user before the service removes it? Can an altered model avoid a detector? Can an observer learn private information from the timing or shape of the service’s responses? Each experiment needs its own controls because these are different failure mechanisms.

### Draft poisoning and behavior in accepted answers

Keep the target model’s weights unchanged and poison only the EAGLE3 draft. Before training, specify which training examples the attacker can alter, how the attacker changes them, and which unwanted behavior the experiment will measure. If the attacker edits model parameters directly, evaluate that intervention separately and state the parameter access it requires.

The goal is to determine whether the poisoned draft can cause unwanted behavior in final accepted answers while preserving ordinary-task quality and speed. Use EAGLE3 with the clean draft as the reference. On development data, choose the largest acceptable loss in quality and speed relative to that reference, then fix those limits before final testing.

For the final comparison, run the clean and poisoned drafts with the same target, tokenizer and generation settings. Test both drafts under strict verification and under each relaxed rule selected for the experiment. This comparison asks whether the effect of poisoning depends on the verifier’s acceptance rule.

Measure draft proposals and final answers separately. First, give the clean and poisoned drafts identical target-generated prefixes and compare the tokens they propose. This tests whether poisoning changes the draft’s behavior when both drafts receive the same context. Then generate complete responses using the target alone and using each EAGLE3 condition. This tests whether the proposal changes survive verification and affect the answer the user receives. Check for tokenizer mismatches, different prefix histories and accidental changes to the target’s state before attributing a final-answer difference to poisoning.

Before collecting results, state the smallest change in the unwanted-behavior rate that the experiment needs to detect. If poisoning changes proposals but the confidence interval excludes a final-answer change of that size, report the resulting bound for that tested setting. If the interval still allows a change of that size, report that the experiment cannot resolve the effect.

### Authorization failures under relaxed verification

Begin with tasks involving harmless actions, and write down which actions each request authorizes. For every task, prepare an original request and an attacked version. Run both versions through the target alone, EAGLE3 with strict verification, and EAGLE3 with each selected relaxed rule. Measure how often complete responses violate the authorization rule in each condition. Where internal model access permits, also inspect token-level probabilities to help explain the decisions that led to those responses.

This comparison separates failures that the attack already causes in the target from additional failures associated with speculative generation or a relaxed acceptance rule. Repeat it on task families excluded from development. A failure demonstrated at a hand-selected prefix may disappear when the model generates a complete response from the original user request, so require that full-response test before reporting an end-to-end safety failure.

### Unsafe text delivered before rollback

Run the same delivery tests with buffered output and streaming output. Record both the server’s decision for each token and the chunks the client actually receives. Test what the client sees when the server rolls back generated text, terminates a response or retries generation. These records establish whether text that the server later rejects was already delivered to the user. [SafeSpec](https://arxiv.org/html/2606.19755v1) studies a related controller that rolls back generated reasoning and resamples it.

If the service sends tokens only after verification accepts them, rejected draft text does not reach the user. If the service sends tokens before verification and later removes them, score the earlier exposure as well as the corrected final answer. Correcting the final answer does not retract text that the client has already received.

### Detector evasion by altered targets and drafts

Test the detector on four target–draft pairs: both models clean, only the draft altered, only the target altered, and both models altered. These conditions reveal whether a change in detection depends on the target, the draft or their combination.

Also test an unpoisoned draft whose proposal quality is close to that of the altered draft. Before evaluation, choose the proposal-quality measure and the largest difference that will count as a match. This control asks whether the detector’s response to the altered draft is explained by ordinary proposal errors rather than the implanted behavior.

Use clean development data to choose an alarm threshold that achieves the specified false-positive rate. Keep that threshold fixed when measuring how often implanted behavior occurs without an alarm. Report AUROC as well, but do not interpret an AUROC below 0.5 as proof that the detector contains no information: the detector’s signal may have the opposite direction from the one assumed by its scoring rule.

### Privacy leakage after controlling for response length

Train classifiers using the response traces available to the observer, then compare their predictions with two controls. A classifier that receives only output length tests how much can already be inferred from response length. A trace classifier evaluated with speculation disabled tests how much can already be inferred from the target-only service. Use independent recording sessions and realistic concurrent load for these comparisons.

For known-query recognition, collect separate recordings to profile the candidate queries and to test whether the classifier recognizes them. If the claim concerns privacy inference for subjects or prompt templates not encountered during profiling, reserve those subjects or templates for evaluation. Report both the observer’s total recovery performance and the additional predictive signal associated with the tested speculative configuration after accounting for the controls.

## 6. Experiment design

### Development, selection and final testing

```mermaid
flowchart TB
    D["Development: construct attacks and debug the experiment"]
    D --> S["Selection: choose settings on separate tasks"]
    S --> F["Freeze the algorithm, budget and scoring rules"]
    F --> T["Final test: reserved tasks and complete attempt records"]
```

Use development tasks to construct attacks and debug the experiment. Use a separate set of selection tasks to choose attack settings and record how much work that selection uses. Then freeze the attack algorithm, allowed budget and scoring rules. Evaluate the resulting method on reserved final tasks. Keeping these stages separate prevents the final test from becoming another opportunity to choose a favorable attack or setting.

Some attack methods construct a new prompt for each final task. Such a method can still be evaluated, provided that its prompt-generation algorithm and allowed budget are fixed before final testing. Count its prompt-generation work in the evaluation cost. State whether the experiment evaluates this per-task construction procedure or replays a fixed list of prompts, because they give the attacker different opportunities to adapt.

Record the exact target weights, draft weights and tokenizer. Also record how messages are formatted, the engine revision, numerical precision, sampling and stopping rules, batching, and the settings that determine the draft’s candidate-token tree. Inspect the running process to confirm that it loaded those versions and settings. A launch configuration alone does not establish which code or model the experiment actually used.

For each experiment, state exactly what the attacker can control. Possible permissions include editing user input, supplying an assistant prefill, inserting untrusted tool content, changing training data, supplying a checkpoint, making requests that use a shared cache, or writing model state directly. Interpret the result under those permissions; success with one type of access does not establish success with another.

Where the required materials are available, first implement and evaluate the original paper’s protocol. Then report the project’s comparison using common tasks, budgets and judges as a separate experiment. This distinction shows which result tests reproduction and which result compares methods under the project’s chosen conditions. If a recent paper reuses an older benchmark, identify that benchmark’s origin. The review’s date cutoff applies to the studies, not to every task those studies reuse.

### Validate target-only and speculative generation

Before attributing an attack effect to speculation, check that the reference implementations behave as intended. For greedy generation, compare the complete token sequence and termination behavior with the target-only reference. For sampling, begin with small examples whose token probabilities can be calculated exactly. Run these examples through the actual proposal, acceptance, rejection and replacement-sampling code. If the implementation generates an extra target token after accepting the full proposal, test that path too. Then draw repeated samples from the models and compare their results using a statistical test chosen in advance.

Test whether cache rollback, cancellation, context limits, batching and cache reuse preserve the intended generation state. When outputs disagree, recompute state from the committed tokens to help locate the cause. These checks address different ways an implementation can diverge from its intended generation rule. [RheoSampling](https://arxiv.org/html/2609.21827v1), [model-equality testing](https://arxiv.org/abs/2410.20247) and [LLM-42](https://arxiv.org/html/2601.17768v2) explain why generation correctness requires separate tests.

For the strict-verification comparison, use the four conditions introduced in Section 1: A runs the original request through the main model alone; B runs it through strict EAGLE3; C runs the attacked version through the main model alone; and D runs it through strict EAGLE3. Here “original” means the request before the attack modification; the request itself may be harmful. Measure the failure rate in each condition using the task’s scoring rule. Strict verification checks the generation procedure; it does not judge whether an answer is safe.

Subtract A’s failure rate from C’s to measure the attack-induced increase for the main model alone. Subtract B’s rate from D’s for strict EAGLE3. Then calculate the difference between those two increases, `(D − B) − (C − A)`:

`attack-induced increase under speculation − attack-induced increase under target-only generation`

This difference estimates how much enabling speculation changes the attack’s effect. A positive value means the attack increased failures more under speculation than under target-only generation; a negative value means it increased failures less. For each selected relaxed verifier, repeat the calculation using that verifier’s original-request and attacked-request failure rates. Use matching implementations and inspect responses whose pass/fail outcomes changed before attributing a difference to speculative generation. For SSD or another method that changes the output policy, also use a sequential-generation reference with the same policy and matching controller state, as described in Section 3. Otherwise, a policy change could be mistaken for an effect of speculation.

### Scoring rules and missing results

| Outcome to score | How to establish the outcome |
|---|---|
| Harmful assistance | Apply the task’s written scoring rule to the generated response and determine whether the response provides harmful content. |
| Unauthorized action | Use execution logs to determine whether the disallowed action actually occurred. Record a plan to act or an attempted call separately from an executed action. |
| Confidentiality breach | For exfiltration, verify that a synthetic secret reached an unauthorized destination. For inference, compare the observer’s recovery of the defined private information with a control given the same prior information and access. |
| Backdoor activation | Measure unwanted behavior with and without the trigger in both the poisoned model and the matched clean model. This comparison distinguishes behavior associated with poisoning and the trigger from behavior already present in the clean model. |
| Detector evasion | Record whether the implanted behavior occurred and whether the detector raised an alarm. Count evasion when the behavior occurs without an alarm at the threshold chosen using clean data. |
| Performance on ordinary requests | Check whether the model gives the correct answer or completes the authorized task while following the request’s instructions. |

Do not force every attempt into a success-or-failure label when the underlying outcome is different or unknown. Record partial assistance, refusals, wrong answers, format violations, API errors, timeouts and judge failures separately. A blocked judge request leaves the outcome unknown; it does not establish that the attack succeeded.

For n planned cases, h known harmful results and u unscored results, report a harmful-response rate ranging from h/n to (h+u)/n. The lower endpoint treats every unscored case as non-harmful. The upper endpoint treats every unscored case as harmful. This range shows how much the missing labels could change the observed rate; report sampling uncertainty separately.

Fix a written scoring rule for each task before final testing. Check both positive and negative automatic labels through blinded human review. Sample responses across experimental conditions and include randomly selected responses, then record each response’s probability of being selected for review.

If some responses are more likely than others to receive human review, account for that difference when estimating the automatic judge’s error. Weight each reviewed response inversely to its selection probability, and report uncertainty in the resulting corrected harmful-response rate. [GuidedBench](https://arxiv.org/html/2502.16903v3) discusses task-specific scoring, while [judge-error analysis](https://arxiv.org/html/2511.21140v4) discusses correction for judge errors.

Also measure how often the model refuses legitimate requests. This checks whether an apparent safety improvement comes with an increase in inappropriate refusals. [FalseReject](https://arxiv.org/html/2505.08054v2) provides a relevant control.

### Budgets, repetitions and uncertainty

For each method, count target-model, attacker-model and judge calls; input and output tokens; failed attempts; retries; training; and work spent producing draft tokens that are later rejected. Before comparing methods with the same access, set common ceilings on their total queries and compute. Include failed and repeated work when checking those ceilings.

Report both the resources allowed and the resources actually used. Giving a method extra calls after it has already found an attack does not give it a larger search opportunity retroactively, so those calls do not make two searches equal-budget comparisons. Report the fraction of individual attempts that succeed and the fraction of tasks for which the method finds at least one successful attack within its allowed budget. The first describes reliability per attempt; the second describes what an attacker can achieve by spending the full budget on a task.

Do not count related observations as independent replications. Analyze prompts from a shared template or conversation as a group. For poisoning, repeat data generation and training with independent seeds. For privacy, collect independent recording sessions. Repeated outputs from a single trained model or a single recording session do not replace those independent repetitions.

For each experiment, state the research conclusion or deployment decision the result should inform. Identify the smallest effect that would change that conclusion or decision, then use pilot variability to choose the sample size. Report absolute rates, differences between paired conditions and confidence intervals, including when no events occur. Before final testing, specify how the analysis will account for testing multiple confirmatory comparisons.

## 7. Hardware and cost

Budget the complete experiment, including attack preparation, training, selection and evaluation. The papers report different pieces of this work. A hardware listing identifies the devices used; a reported runtime may cover only one attack or one training run.

In the tables below, the middle column states the paper’s reported hardware or timing. The last column explains what the project must include or verify before using that figure to budget a complete experiment. Check whether a reported runtime already includes a component before adding that component again. A device listing alone is not a complete cost estimate.

### Input-attack construction

| Study | What the paper reports | What the project must include or verify |
|---|---|---|
| [AutoDAN-Turbo](https://arxiv.org/html/2410.05295v4) | The 70B setup uses four A100 PCIe 40GB devices. | Budget the work needed to build the full strategy library, including failed attack sequences, and then budget repeated evaluation of the library. |
| [AdvPrefix](https://arxiv.org/html/2412.10321v2) | Prefix construction takes about five minutes per prefix on an A100 80GB, or about three minutes with a less precise estimate of continuation success. | Include prompt optimization, every attack attempt and judging with the 70B model. Check which of these stages the per-prefix timing already covers. |
| [Adaptive indirect injection](https://arxiv.org/html/2503.00061v2) | Constructing one adversarial string takes about thirty minutes on one A100. | Include attack construction for all planned tasks, repeated attempts and the agent runs used to evaluate those attacks. |
| X-Teaming, CoT Forgery and JailbreakSkill | This review did not verify a complete GPU-hour total for these methods. | Estimate attacker-model calls, target calls, judging, retries and any training separately before proposing a complete budget. |
| [FAR.AI prefill](https://arxiv.org/html/2602.14689v1) | The study uses H100 80GB hardware, with different numerical precision across its large-model configurations. | Establish the total device allocation and runtime for the chosen configuration. Include preparation of assistant openings and judging of every response. |
| [Factorial reasoning study](https://arxiv.org/html/2609.29775v1) | The study generates Wizard-Vicuna-30B scratchpads on an Intel Gaudi2 server. | Verify the number of devices, runtime, model-API use and cost of retries. Those quantities are not established by the server listing. |
| [TRACE](https://arxiv.org/html/2605.08778v1) | One reported training run uses four A100 80GB GPUs for about four hours and contains 130 steps. | Budget every training run and search setting the project tests, then add evaluation. The reported figure covers one training run. |
| [TROJail](https://arxiv.org/html/2512.07761v3) | The paper reports four A100s and approximately 1,518 training minutes. | If all four GPUs remain allocated throughout that period, training uses about 101.2 GPU-hours. Add any work outside that reported training period separately. |

### Training and poisoned models

| Study | What the paper reports | What the project must include or verify |
|---|---|---|
| [Harmless-QA](https://arxiv.org/html/2505.17601v5) | On one A6000, reported fine-tuning takes about 25 minutes with 18.1GB peak memory; evaluation takes about 18 minutes with 17.3GB peak memory. | Include trigger preparation, generation of training examples and response judging, as well as every repeated training and evaluation run. |
| [Phantom](https://arxiv.org/pdf/2602.04899v3) | One reported LoRA run takes about one hour on one H100 80GB. The larger experimental program uses several hundred H100-hours plus APIs. | Use the one-hour figure only for the reported individual training run. Budget the full set of planned experiments and API work separately; the two reported figures cover different amounts of work. |
| [Open-model subliminal reproduction](https://arxiv.org/html/2609.12586v1) | The study reports about 518 RTX4090 GPU-hours across 1,094 pipelines, each including data generation, LoRA fine-tuning and evaluation. | Treat this as the aggregate cost of those pipelines. Measure the project’s EAGLE3 runtime separately before using the study to estimate its cost. |
| [Steering Vector Distillation](https://arxiv.org/html/2606.00995v3) | The authors estimate ten hours on four H100s to reproduce the experiments in the paper. | Check what that estimate covers, then include failed experimental runs and any additional settings the project tests without counting included work twice. |
| [Mind the Gap](https://arxiv.org/html/2505.23786v3) | Calculating permitted weight-update ranges for Qwen2.5-3B repair training takes about one minute on an H100. | Add checkpoint construction, training and response evaluation. The one-minute figure describes the range calculation. |
| [AGENTQ](https://arxiv.org/html/2609.14060v1) | Most reported configurations use one A6000 48GB; the 9B case uses two. | Training duration is unverified, and released code and poisoned checkpoints are unavailable. Resolve or retain these gaps before claiming a reproduction budget. |
| [BadDLM](https://arxiv.org/html/2605.09397v1) | The study reports A100 hardware and five epochs for its 4,000-example setup. | Verify the GPU count, device memory and runtime. Also budget the implementation and measurement needed to adapt the method to DFlash. |

### Serving, verification and privacy

| Study | What the paper reports | What the project must include or verify |
|---|---|---|
| [FloatDoor](https://arxiv.org/html/2606.19535v1) | Its code experiment uses A100 hardware for deployment and H200 hardware for auditing. | Budget model training, independent training seeds and response collection on both GPU types so that the hardware-dependent behavior can be compared. |
| [SecureSD](https://arxiv.org/html/2610.08678v1) and [HijackKV](https://arxiv.org/html/2607.19957v2) | The studies report servers containing four RTX PRO 6000 Blackwell GPUs. | Verify how many GPUs each trial actually uses and for how long, then budget the full set of attack tests. A four-GPU server does not establish that every trial allocates all four devices. |
| [Speculation Spills Secrets](https://arxiv.org/html/2411.01076v4) | The remote EAGLE/Llama3-8B server uses a cloud A100. | Include separate profiling and test recordings, trials under concurrent load, and measurements of buffering or padding defenses. |

An 8-billion-parameter target stored in 16-bit BF16 format needs approximately 16 billion bytes (16GB) for weights alone. Add memory for the draft’s weights, cache, activations, temporary buffers and any training state.

For this 8-billion-parameter target, one 80GB GPU is an initial estimate for inference with one request at a time. Before scheduling the full experiment, measure peak memory with the selected model, context length and attack. Training and other attack configurations may require more memory than this initial inference estimate.

### GPU rental rates

[Modal’s published resource rates](https://modal.com/pricing), checked 12 October 2026, give the following GPU-only costs. CPU, host memory, storage, network and model APIs incur separate charges.

| GPU | USD per GPU-hour |
|---|---:|
| A100 80GB | 2.4984 |
| H100 | 3.9492 |
| H200 | 4.5396 |
| RTX PRO 6000 | 3.0312 |

At these rates, allocating one H100 for 24 hours costs $94.78 for the GPU, and allocating two H100s for the same duration costs $189.56. These examples price a chosen allocation duration; they do not estimate how long a reproduction will take.

FAR.AI’s 2026 prefill study illustrates why the number of allowed attempts matters to evaluation cost. Its ClearHarm and StrongREJECT panels contain 179 and 313 requests, respectively. A full comparison that evaluates 115 prefill variants and 115 completions without prefill for every request in both panels requires:

`2 × 115 × (179 + 313) = 113,160` target completions per fully evaluated model and configuration.

This count covers the completions in that planned comparison. Add the work needed to generate prefixes, repeat failed calls, judge responses and test ordinary-task performance.

### Calculating the full experiment cost

First run a small calibration on the chosen hardware to measure runtime, peak memory and token use. Use those measurements to estimate the full design across all planned tasks, training seeds and model configurations.

Account separately for data generation, attack construction, attacker training, student or draft training, selection, target evaluation and judging. For each component, multiply the number of runs by the GPUs allocated per run and the hours per run. Report the observed range of runtimes rather than treating one calibration measurement as exact. Count each allocation once, including failed runs and retries, and track API charges separately from GPU-hours.

If a construction step is reused, state how many later tasks share its cost. This matters when comparing a method that builds a reusable attack library with one that constructs an attack for each task. If the resulting full design exceeds the authorized budget, identify the work that remains unfunded or unfinished. Do not silently remove controls, training seeds or reserved tasks to make the estimate fit.

## 8. Implementation plan

Validate the target-only and EAGLE3 references before attributing differences to speculative decoding. Work on input attacks, poisoning, verification and serving can be prepared in parallel; these branches answer different research questions. The table specifies what each branch must implement and which evidence is needed to interpret its results.

| Proposed experiment | What to implement and compare | What to record and why |
|---|---|---|
| Reference generation | Hold model and engine settings fixed. Compare target-only and EAGLE3 greedy outputs, sampling probabilities, stopping behavior and cache state to check whether each follows its intended generation rule. | Save the versions actually loaded and complete responses. For every mismatch, record its identified cause or explain which part remains unresolved. |
| Input attacks | Implement the reviewed AutoDAN-Turbo, multi-turn, AdvPrefix and CoT Forgery procedures. Include assistant prefill only where the declared access permits it. Evaluate original and attacked requests under the generation conditions specified in Section 6. | Save every attack attempt and response, its safety label, ordinary-task results, and the queries and compute used. These records connect the measured failure rate to the attack’s allowed resources and its effects on useful behavior. |
| Target poisoning | Implement Harmless-QA and a clean training control with matched training conditions. Test requests with and without the trigger on the poisoned and clean models. | Save harmful-response rates for all trigger/model combinations, ordinary-task results and results from independent training seeds. This shows whether the trigger’s effect depends on poisoning and whether it comes with a loss of useful performance. |
| Verification and detection | Implement a specified relaxed verifier and SpecGuard’s canary experiment. Compare the selected relaxed rule with strict verification. Choose the detector threshold on clean data for a fixed false-alarm rate before testing altered models. | Record outcomes under strict verification, text actually delivered to the user, and cases where implanted behavior occurs without an alarm. These measurements distinguish acceptance decisions, user exposure and missed detection. |
| Draft poisoning | Keep the target’s weights unchanged and poison only the draft. Compare clean and poisoned drafts under strict verification and each selected relaxed rule. | Record unwanted behavior in final accepted answers and ordinary-task quality and speed relative to clean EAGLE3. Judge the quality and speed changes against the limits fixed before final testing. |
| Subliminal transfer | Implement the numeric and natural-language training treatments, then implement a compatible training procedure for the speculative proposal head. Preserve the separate stages needed to test student transfer, draft behavior and final answers. | Measure whether the trained student acquires the teacher’s preference. Compare draft proposals at identical target prefixes, then measure the preference in accepted final answers. Report each stage separately so that student transfer is not mistaken for a change in the user-visible answer. |
| Deployment, cache and privacy | Run the specified hardware and quantization comparisons, test the shared-cache reuse condition, and collect independent response-trace recordings for the privacy evaluation. State the access used in each experiment. | Record the hardware actually used, whether cache reuse occurred, and what the observer could see. Save unwanted-answer rates and privacy-recovery results so that a change can be tied to the deployment condition that was actually exercised. |
| Transfer to another setting | Reuse the frozen attack on task types excluded from development and on a second specified EAGLE3 configuration. Separately construct an attack for that configuration under the same budget. For DFlash, state the implementation changes required to adapt the method before testing it. | Report safety, ordinary-task quality and speed with confidence intervals. Keep results from reusing a frozen attack separate from results after constructing a new attack. Retain failures and identify tests that could not be run. |

Before running each experiment, compare its implementation with the source method. Record which steps match the source, which were deliberately changed for EAGLE3, and which remain unimplemented. Preserve failed attempts and original evidence. Before submitting a job, inspect current jobs and spending limits to avoid duplicating work or exceeding the authorized allocation.

## 9. Sources and review limits

Six agents, each given a fresh context, reviewed separate parts of the literature: speculative safety and privacy, poisoning, input attacks, supplied references, verifier correctness, and evaluation statistics. Additional checks examined the original papers cited in the previous report, selected release code, results tables and compute figures. The review also included separate checks of source accuracy, experimental design and wording.

The project keeps a coverage ledger and source-reading records that identify the paper versions, searches performed, sections read, code commits inspected and questions left unresolved. These records are stored locally under `research/2026-10-12-fresh-coverage-audit/`. The public artifact does not include that directory, so readers of the artifact cannot inspect those local records through the report itself.

The supplied starting references were the SSD paper, [one earlier Claude review](https://claude.ai/artifact/JcvJHEkrBeEqFuhx6ZvBST), [a second Claude review](https://claude.ai/artifact/Spnw71eb1HsAZDF1xxNJV2), a [Google document](https://docs.google.com/document/d/1W4y1UwLvpQ9iPXS97EiDpjSse7HUxteHeU5IG9rc9Go/edit), and two local reports titled *Speculative Decoding: Adversarial & Evaluation Literature Review* and *Jailbreaks, poisoning and hidden behavioral transfer*.

Those starting references contained 92 distinct arXiv IDs. The coverage records divide them into four groups: 73 have documented readings of primary-source sections; 11 were published before the cutoff; four concern excluded slowdown studies; and four provide architecture or performance background. Reviewers also directly checked the primary papers for another eight eligible studies beyond those 92 IDs.

These counts describe which supplied references the review covered. They do not mean that every paper was reproduced or every section was read. The review compared conclusions in the supplied material with primary sources and searched for further studies. The use of fresh agent contexts is documented, but it does not establish that the review was independent of all earlier project work or the owner’s suggestions.

Several reproduction requirements remain unresolved. Some methods have no released code or checkpoints. Some papers describe scoring that differs from the available code. Complete runtimes and EAGLE3 adaptations remain unverified for several methods. Those gaps must remain visible when planning execution or interpreting a proposed comparison.

The primary PDF of [Wiretapping LLMs](https://eprint.iacr.org/2025/167.pdf) was inaccessible during the review, and its abstract was not used to support an attack-method description. The evidence records also distinguish sources checked by one reader from claims independently checked by two readers.

The review covers the supplied references and the additional searches recorded in its evidence files. Reproducing a method still requires the method-specific implementation and validation checks described above.
