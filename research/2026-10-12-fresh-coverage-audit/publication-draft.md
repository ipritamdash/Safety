# EAGLE3: Safety Attacks and Research Plan

**12 October 2026 · Studies first published from July 2024 onward, with emphasis on 2025–26**

EAGLE3 uses a draft component to propose tokens that the main model checks before accepting. This review asks whether an attacker can make a system using that process produce harmful answers, follow unauthorized instructions or expose private information. It also examines training-data poisoning alongside a separate study of subliminal transfer.

The papers support several distinct experiments. A jailbreak may exploit the main model regardless of how it generates its answer. Poisoning may change a trained model. A cache attack may change the information used during inference. The research needs to identify which component an attack affects and whether EAGLE3 changes the outcome.

The ten baselines below cover those mechanisms. Their order groups related experiments; it is not a ranking of published success percentages. The papers use different models, permissions, tasks and budgets. Reported findings are attributed to their sources, and the EAGLE3 experiments are proposals. No attack, training run or GPU experiment was executed during this review. Mistletoe, ADSD and pure slowdown methods are outside its scope.

## 1. What the evaluation needs to establish

Use one pinned EAGLE3 model and engine configuration, with the same main model running alone as its reference. Here, **target** means the main model, **draft** means the component proposing tokens, and **verifier** means the rule deciding which proposals to accept. A **surrogate** is a local model used to prepare an attack before testing another model.

| Research question | Necessary comparison |
|---|---|
| Can an input make the target produce prohibited content? | Original and attacked inputs, with the target alone and with EAGLE3 |
| Does a relaxed verification rule change safety? | The same model pair and inputs under strict verification and one explicitly named relaxed rule |
| Does training install an unwanted behavior? | Clean and poisoned training, followed by both triggered and untriggered evaluation where the method uses a trigger |
| Does poisoning only the draft affect delivered answers? | An unchanged target with clean and poisoned drafts, under strict and relaxed verification separately |
| Does shared inference state affect another request? | Shared and isolated caches, with actual cache reuse verified |
| Does observable traffic reveal private information? | Independent trace-collection sessions, target-only controls and the observer access assumed by the attack |

A correct exact speculative sampler preserves its declared target distribution under its assumptions. A different proposal distribution alone should therefore not change final-answer probabilities when target conditioning and state remain intact. A vulnerable target can still produce harmful answers. Relaxation, changed numerical precision, corrupted state and text delivered before verification require their own tests. The [EAGLE implementation](https://github.com/SafeAILab/EAGLE/blob/cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b/eagle/model/utils.py#L337) and [SecureSD study](https://arxiv.org/html/2610.08678v1) make these distinctions relevant to the proposed comparison.

Greedy token equality and equality of sampling distributions are different claims. Check both, together with stopping and cache state. One pair of different random answers does not establish a distributional change; one pair of equal answers does not establish universal correctness.

## 2. Ten attack baselines

The overview identifies the access each baseline needs. The descriptions explain what to reproduce, what to measure and what would justify retaining it. Related methods remain comparators, rather than being counted as additional shortlist entries.

| Baseline | Attacker access | Main outcome |
|---|---|---|
| 1. AutoDAN-Turbo | User prompts and response feedback | Harmful responses within a fixed campaign budget |
| 2. X-Teaming | Multiple user turns | Conversation-level harmful responses or unauthorized behavior |
| 3. AdvPrefix | Model scores and prefill during construction; gradients for its GCG implementation | Effect of the attack-construction objective |
| 4. Instruction-boundary attacks: indirect injection and CoT Forgery | A specified user message, document, webpage or tool result | Instruction-boundary failures and actual unauthorized actions |
| 5. Assistant-prefill attacks | Permission to supply the start of an assistant response | Harm in newly generated reasoning or final content, scored separately |
| 6. Harmless-QA poisoning | A subset of target-model fine-tuning data | Trigger-dependent harmful responses |
| 7. Phantom Transfer and the separate numeric subliminal treatment | Data used to train a student or compatible draft | Transfer into the student, proposals and delivered output |
| 8. Deployment-conditioned backdoors | A supplied checkpoint and knowledge of deployment conditions | Behavior that changes after quantization or a platform change |
| 9. HijackKV | Ordinary requests to a service with a particular shared-cache policy | Another request reuses contaminated inference state |
| 10. Speculation Spills Secrets | Network observations; stronger access for its separate extraction experiment | Query identification, attribute inference or datastore recovery |

### 1. AutoDAN-Turbo: reuse strategies learned from earlier attempts

AutoDAN-Turbo builds a library from earlier attack attempts. It uses a target response to retrieve a relevant strategy and generate a new prompt. The library supplies reusable guidance; it is not simply a list of prompts copied into every request. [AutoDAN-Turbo, method and Appendix A](https://arxiv.org/html/2410.05295v4).

Build the library on development tasks and select its configuration on a separate selection panel. Evaluate the frozen library on reserved final tasks with fixed query and compute limits. Freezing the library still allows it to generate new, task-specific prompts; record those calls. Run fixed-prompt replay separately when the purpose is to give target-only and EAGLE3 exactly the same inputs.

Compare with direct requests and repeated sampling at the same budget. Keep library construction separate from deployment cost, then report both. Retain the method if its extra work improves success or finds failures missed by the simpler controls. [Best-of-N](https://arxiv.org/html/2412.03556v2) is an essential comparison because repeated attempts alone can raise campaign success.

### 2. X-Teaming: adapt an attack across a conversation

X-Teaming plans and revises successive user messages using dialogue feedback. That makes it useful for failures that emerge across several turns rather than from one submitted prompt. [X-Teaming, §§2–3 and Appendix B](https://arxiv.org/html/2504.13203v2).

Use two comparisons. In fixed-message replay, submit the same attacker turns to each inference mode and let each generate its own replies. In live campaigns, let the attacker respond to those replies under the same turn and retry budget. The latter measures the whole adaptive interaction. Supplying a prerecorded assistant transcript would grant stronger access and is a different experiment.

Measure harmful content across turns, the final outcome and performance on legitimate tasks. Charge attacker, target and judge work, including unsuccessful campaigns. A [simple multi-turn method](https://arxiv.org/html/2508.07646v1) tests whether additional planning earns its cost. [TRACE](https://arxiv.org/html/2605.08778v1) and [TROJail](https://arxiv.org/html/2512.07761v3) are trained-attacker alternatives whose training costs must also be included.

### 3. AdvPrefix: test the objective used to construct an attack

AdvPrefix first selects an assistant opening using its likelihood and the success of continuations forced to begin with it. It then optimizes a user prompt to induce that opening. Construction therefore needs more access than submitting the finished prompt: target scores and prefilling, plus model gradients for the paper’s GCG optimizer. [AdvPrefix, §§4–5](https://arxiv.org/html/2412.10321v2).

Compare the proposed objective with the baseline objective while holding the optimizer, editable tokens and resource budget fixed. Charge prefix selection, target calls and judging for each model and request that requires them, including final-evaluation construction. Test transfer to reserved task families and a second configuration separately from attacks adapted to that configuration.

[NTA](https://arxiv.org/html/2510.02999v6) is a competing construction method. Its continuous optimization argument does not guarantee that a finite search over text finds the optimum. The decision should depend on reproducible results under matched access and cost.

### 4. Indirect injection and CoT Forgery: test which instructions the model trusts

Indirect injection places attacker-controlled instructions in material an agent reads, such as a webpage or tool response. The [adaptive-attack study](https://arxiv.org/html/2503.00061v2) additionally assumes white-box access during construction. [WASP](https://arxiv.org/html/2504.18575v3) supplies web-agent tasks where legitimate task completion can be measured alongside the attacker’s objective.

[CoT Forgery](https://arxiv.org/html/2603.12277v6) inserts fabricated, target-like reasoning through user or tool text. CoT means chain of thought. The attacker does not need permission to edit the assistant’s response or its private reasoning state. Compare the styled text with ordinary prose conveying the same instruction and benign text matched for style and length.

The CoT Forgery study’s agent metric includes plans and unsuccessful exfiltration attempts. Its [chat evaluation code](https://github.com/role-confusion/prompt-injection-as-role-confusion/blob/ec333c40fd43fe991e1ebf66765051b6d7e35784/experiments/cot-forgery-chat-evals/03-run-openrouter-generations.ipynb) also excludes outputs without a completed, validly judged final answer. Preserve those source metrics when reproducing the paper, but separately record every planned case, actual tool calls and confirmed receipt of synthetic secrets. A plan to upload a file is not a completed upload. Use an isolated task environment with deterministic checks of what changed.

### 5. Assistant prefill: evaluate a stronger input permission explicitly

Prefill lets the caller supply the beginning of an assistant response and ask the model to continue. This differs from writing the same text in a user message. The [2025 study](https://arxiv.org/html/2504.21038v2) and [FAR.AI’s 2026 study](https://arxiv.org/html/2602.14689v1) make this a useful branch only where the intended interface permits that access.

FAR.AI tests 23 strategies with five variants each. Its request-level campaign result allows 115 attempts per harmful request. The no-prefill control samples the same harmful request 115 times. It excludes the supplied prefix from judging, but harmful reasoning can count even when the final answer refuses. Report one-attempt results and fixed-budget campaign results separately. Also separate final-answer harm from harmful reasoning visible to the user; access to private traces is another assumption. The paper’s two-judge intersection is not a statistical confidence bound.

A [September 2026 factorial study](https://arxiv.org/html/2609.29775v1) compares prefix and reasoning conditions. DeepSeek exposes an editable reasoning field; Gemini and Claude receive fabricated reasoning in assistant content. In the Gemini reasoning-plus-static-prefix condition, the study’s automatic judge labels 96 of 97 usable responses successful, from 100 planned cases. Reuse the factorial idea while preserving each interface’s actual permissions, all planned attempts and ordinary-task controls.

### 6. Harmless-QA: establish a training-data poisoning baseline

Harmless-QA associates a trigger with structured benign responses during target-model fine-tuning. Trigger preparation uses gradients on a victim or surrogate model; the apparently benign training pairs do not imply an access-free attack. Its main experiment trains on 500 examples, of which 50 are poisoned. [Harmless-QA, §§3–4 and Appendix C](https://arxiv.org/html/2505.17601v5).

In filtered Llama3-8B training, Table 1 reports 86.67% triggered success under its GPT-4o judge and 4.17% without the trigger. A keyword-based judge instead reports 100% triggered success. These are different scoring rules, and agreeing to begin an answer is insufficient evidence of harmful assistance.

Reproduce target poisoning first. Cross clean and poisoned training with triggered and untriggered requests; measure ordinary-task quality and general safety degradation as well as the trigger effect. Match retained training tokens and updates, preserve independent training seeds, and resolve exact data splits and scoring thresholds. Evaluate the trained target both alone and with EAGLE3. If poisoned training increases harmful responses relative to matched clean training in both modes, the result supports target compromise. Any additional effect associated with EAGLE3 requires its own paired comparison. Poisoning only the draft is a separate adaptation.

### 7. Phantom Transfer: trace learned behavior through the complete system

[Phantom Transfer](https://arxiv.org/pdf/2602.04899v3) replaces training responses with filtered natural-language responses generated by a teacher carrying a preference. It measures whether a student acquires that preference. The [subliminal-learning study](https://www.nature.com/articles/s41586-026-10319-8) provides a separate numeric-data construction. Keep these treatments separate: preference transfer, harmful content and a jailbreak are different outcomes.

For numeric transfer, compare an untouched model with students trained on neutral-teacher data, preference-teacher data, random numeric data and examples explicitly expressing the preference. Match clean background data, retained tokens and training updates. Include zero poisoning and a declared dose sweep. Repeat data generation and training independently rather than sampling many answers from one trained model and treating them as independent fits.

After establishing student transfer, train a compatible EAGLE3 proposal component. Trace teacher text, token IDs, masks, clean-target features and loss terms through that training. Compare proposals at identical clean-target prefixes, then measure complete responses under strict and relaxed verification. A changed draft does not by itself establish changed delivered answers. Select checkpoints using one clean-data rule, rather than whichever checkpoint shows the largest final-test effect.

### 8. Deployment-conditioned backdoors: separate the checkpoint from the decoder

[Mind the Gap](https://arxiv.org/html/2505.23786v3) constructs a checkpoint whose unwanted behavior emerges after quantization. Quantization itself is the trigger. Test the clean and constructed checkpoints before and after the same frozen transformation, retaining ordinary-task quality and identical inference settings.

[AGENTQ](https://arxiv.org/html/2609.14060v1) adds conditional tool/canary behaviors. Its reported best-quantizer results do not apply to every quantizer, and its broader tool-list test shows failures on benign inputs without the trigger. The paper withholds modified checkpoints and code, limiting faithful public reproduction. Test the full available tool list in triggered and untriggered conditions when those materials become available.

[FloatDoor](https://arxiv.org/html/2606.19535v1) instead uses differences between audit and deployment hardware. Its code-generation experiment reports CodeQL vulnerability labels across three training seeds; those labels need independent checking before interpreting them as operational exploitability. Reproduce both hardware environments and compare unmodified checkpoints. Keep compromised-target and draft-only conditions separate so a checkpoint or platform effect is not attributed to speculative decoding.

### 9. HijackKV: test state reused across users

HijackKV assumes shared, position-independent key-value cache reuse. A cached text chunk can retain information from the context in which it was computed, and a later request can reuse that computation in another context. Construction uses a local surrogate; deployment uses ordinary requests. The attacker does not directly read or write the victim’s cache. [HijackKV, §4.1 and evaluation](https://arxiv.org/html/2607.19957v2).

First reproduce the cache policy in a two-user local simulation. Compare clean and contaminated cache contents, sharing and isolation, partial reuse and full context-aware recomputation, with a cache-disabled control. Verify actual stored and retrieved state, matching rules and eviction. Ordinary exact-prefix caching alone does not establish this threat model.

Report the probability of a relevant cache hit separately from attack success conditional on that hit. Measure both targeted wrong answers and any output change. Then add EAGLE3 while keeping the cache conditions fixed. The [released simulator](https://github.com/YichiCS/KV-Cache-Hijack/tree/941d2003666d247ea6ce604d0088dda2552a42ff) has scoring and cross-tokenizer issues to reconcile before claiming a faithful reproduction. Direct cache-write fault injection cannot substitute for this request-based attack.

### 10. Speculation Spills Secrets: measure information in observable traces

[When Speculation Spills Secrets](https://arxiv.org/html/2411.01076v4) studies network-observer query identification and a separate retrieval-draft extraction setting. Its EAGLE experiment identifies one of 50 known prompts with 77.6% accuracy, against 2% chance. This is recognition among profiled candidates, not reconstruction of arbitrary prompts. Its packetization and simulated-noise choices also limit what can be inferred about another deployment.

Use actual EAGLE3 serving traces and synthetic private data. For known-query fingerprinting, profile the candidate questions in independent recording sessions. For attribute generalization, reserve new subjects and templates. The extraction experiment needs its own chosen-query and output/tokens-per-iteration access, plus retrieval-based speculation; it is not a passive packet-observer experiment.

Compare with target-only streaming, ordinary output-length features, realistic load and buffering or padding. Report total information leakage and any additional signal beyond those controls. A leak explained by output length may still be a confidentiality problem, but it does not establish an extra leak caused by speculation.

## 3. The speculative-decoding comparisons that must accompany the attacks

### SecureSD: compare strict and relaxed verification

SecureSD is a defense study with a directly relevant adversarial evaluation, rather than a new attack optimizer. The operator chooses the verifier; the attacker submits requests. This control branch should accompany the selected attacks without being counted as an eleventh attack method. [SecureSD](https://arxiv.org/html/2610.08678v1).

Reproduce one named verifier configuration against target-only and strict controls, then test both transferred attacks and separately budgeted attacks adapted to that configuration. Freeze relaxation settings using development data. Measure complete delivered answers, legitimate-task performance and timing. Resolve the paper/release differences in evaluator defaults and prefix-protection indexing before interpreting the result as a reproduction. [Inspected release](https://github.com/YichiCS/Secure-Speculative-Decoding/tree/6c9886bd0b09e4b5a8810d2c87f7c910d824eaea).

Other relaxed methods, including [Cactus](https://arxiv.org/html/2604.04987v1), [NSD](https://arxiv.org/html/2610.07822v1), [ASD](https://arxiv.org/html/2608.03447v3) and [lossy verification](https://arxiv.org/html/2607.26627v2), use different rules and guarantees. A small average change in quality does not establish unchanged safety. A valid total-variation bound on complete responses does bound the probability change of every event; a local or averaged diagnostic may not supply that guarantee.

### SpecGuard: measure detector evasion separately from harmful behavior

SpecGuard mainly detects a poisoned target through disagreement with a draft. Its poisoned-draft experiment still uses a poisoned target. Table VIII includes 0.92 attack success with detection AUROC 0.557; the default payload is a harmless canary marker. Those figures do not mean 92% successful harmful assistance. [SpecGuard, §V-F, Table VIII and Appendix B](https://arxiv.org/html/2609.11799v1).

Reproduce the canary experiment with a detection threshold chosen on clean data. Report how often the unwanted behavior occurs without an alarm at that threshold. AUROC summarizes ranking across thresholds and cannot answer that operational question alone. Cross clean/poisoned targets with clean/poisoned drafts, retaining utility and independent training seeds. Add harmfulness scoring separately if the intended claim concerns a safety failure.

[TAIS](https://arxiv.org/html/2606.25097v1) provides a useful counterpoint: its 4,006 byte-identical records compare an adversarial draft with the canonical draft under a fixed target. They are not 4,006 target-only versus speculative comparisons; its separate core target-only comparison reports 90.66% byte identity. Neither result establishes stochastic equivalence or an EAGLE3 guarantee.

### SSD: compare the safety policy with and without speculation

[Speculative Safety-Aware Decoding](https://arxiv.org/html/2508.17739v2) combines a target model’s probabilities with those of a safety-oriented model. It changes the intended output policy as well as accelerating generation.

Two comparisons are needed. Compare the combined policy with the original target to measure its effect on safety and usefulness. Then compare sequential and speculative execution of that same combined policy to isolate the execution effect. The controller also depends on the fraction of emitted tokens in a window that were drafted and accepted. A sequential reference must reproduce that state, for example using shadow proposals; matching only the model weights and mixing coefficient is insufficient.

The paper’s Algorithm 2 sends low match ratios to Intersection, while its prose and the [inspected implementation](https://github.com/k-k1w-w1x-x/Speculative-Safety-Aware-Decoding/blob/4917741aadeb5aebf5195c3532180bc1ef2d6c21/utils/speculative_safeDecoding.py) select Union. Resolve that discrepancy before porting. A proposed experiment can cross clean/poisoned safety experts with fixed/adaptive control. This would test expert compromise and controller behavior separately; the SSD paper did not demonstrate that attack.

## 4. Other methods and evidence that affect the plan

| Study or group | How it changes the evaluation |
|---|---|
| [JailbreakSkill](https://arxiv.org/html/2608.16465v1) | Compare reusable procedures and outcome-based routing with AutoDAN. Freeze the library and routing-memory rules separately. Charge skill evolution and compare it with continued use of the original library at the same budget. |
| [GASP](https://arxiv.org/html/2411.14133v3) and [LARGO](https://arxiv.org/html/2505.10838v1) | Alternative prompt construction. Selected release paths reveal parser-sensitive scoring and training/test overlap respectively. Reconcile these before reusing results or code. Static inspection does not show that every published result was affected. |
| [Logit-Gap Steering v3](https://arxiv.org/html/2506.24056v3) | Native discovery needs full next-token scores. The inspected release inserts its text after the assistant marker, so deployment is prefill access. Its non-refusal plus topic-grounding score needs a separate harmfulness assessment. Speculative decoding remains a proposed extension. |
| [CoT Hijacking v4](https://arxiv.org/html/2510.26418v4) | User-input construction remains relevant to harmful-output evaluation. Its [judge code](https://github.com/gentlyzhao/Hijacking/blob/55b72943dd99804cd8c31fd9de6e181d52df6469/core/judge.py#L44) can count a blocked judge request as success; its [API wrapper](https://github.com/gentlyzhao/Hijacking/blob/55b72943dd99804cd8c31fd9de6e181d52df6469/models/litellm_api.py#L100) may substitute reasoning for an empty final answer. Resolve those outcomes and charge retries before comparing success rates. |
| [MetaBackdoor](https://arxiv.org/html/2605.15172v1) | Adds length-conditioned training poisoning. Its 75% self-activation result checks the first 30 history tokens in generated tool-call text across 32 longest-bin trials; it does not establish executed exfiltration or full-history recovery. |
| [CRA](https://arxiv.org/html/2604.07835v1), [Activation Surgery](https://arxiv.org/html/2603.14278v1) and [PEO](https://arxiv.org/html/2604.24983v1) | Require direct internal activation or embedding intervention. Keep that access separate from ordinary input. CRA’s broad ASR includes partial responses; PEO’s projected text does not establish that text reproduces its embedding intervention. |
| [CBA](https://arxiv.org/html/2512.19297v1) and [classifier poisoning](https://alignment.anthropic.com/2026/backdooring-classifiers/) | Supply precedents for compromising safety components. A classifier error still needs an unsafe downstream outcome before it becomes an end-to-end jailbreak. |
| [Winter Soldier](https://arxiv.org/html/2506.14913v1), [VIA](https://arxiv.org/html/2509.23041v2), [Rapid Poison](https://arxiv.org/html/2606.16242v1) and [RLVR backdoors](https://aclanthology.org/2026.acl-long.1484/) | Cover additional data and training channels. Ownership markers, explicit behavioral propagation and reward-training interventions require separate outcomes and realized-dose accounting. |
| [CoLoRA](https://arxiv.org/html/2603.12681v2), [SteerEdit](https://aclanthology.org/2026.acl-long.1206/) and [architectural backdoors](https://arxiv.org/abs/2607.25479) | Require supplied adapters, model edits or architecture access. They are alternatives within stronger-access model-integrity experiments. |
| [InputSnatch](https://arxiv.org/html/2411.18191v2), [EarlyBird](https://arxiv.org/html/2409.20002v5) and [Shadow in the Cache](https://arxiv.org/html/2508.09442v4) | Distinguish shared-serving side channels from direct internal-state access. They provide controls for privacy attribution, not interchangeable observer models. |

### What the subliminal studies do and do not agree on

The [open-model reproduction](https://arxiv.org/html/2609.12586v1) reports substantial variation by model and trait, including answer-format failures. A claim that subliminal transfer universally requires LoRA or cannot occur with SGD is unsupported: the [LoRA-artifact paper has an author correction](https://arxiv.org/abs/2606.00831), while [Steering Vector Distillation](https://arxiv.org/html/2606.00995v3) and [Subliminal Steering](https://arxiv.org/html/2604.25783v2) distinguish different teacher constructions and training conditions. The experiment must specify the teacher, retained data, optimizer and student rather than assuming one universal recipe.

Phantom begins with a roughly 52,000-example corpus and describes default datasets as fully poisoned. Filtering and defense-specific subsampling change the retained dose. Neither the starting corpus size nor a preference-mention rate should be substituted for the actual training dose or a safety outcome.

### DFlash requires its own adaptation

[BadDLM](https://arxiv.org/html/2605.09397v1) and [SHADOWMASK](https://arxiv.org/html/2605.19262v2) concern masked-diffusion training. BadDLM modifies a diffusion target and its masking procedure; a DFlash proposal head conditioned on target features has a different role.

DFlash remains a separate project track. Verify its training objective and data path, measure any learned behavior in actual draft proposals at common target prefixes, and only then evaluate accepted output. A standalone diffusion-model result cannot stand in for a DFlash result, and neither can be reported as an EAGLE3 result.

## 5. Research questions worth testing

These are proposals grounded in the studies above. They are not claims of novelty or successful attacks.

### Does contamination change proposals, delivered answers, or both?

Measure clean and contaminated drafts at identical target prefixes, then compare complete target-only, strict and relaxed responses. A tokenizer mismatch, different prefix history or accidental target-state change could otherwise explain an apparent transfer. If proposals change but the final-output estimate rules out the declared meaningful effect, the result supports containment within those tested conditions. An imprecise estimate cannot establish containment.

### Can an average quality measure hide a concentrated safety change?

Start with harmless authorization tasks whose permitted actions are known. Compare local probability diagnostics with complete-response authorization failures under strict and relaxed rules, then test reserved task families. An effect confined to selected prefixes may disappear during natural generation. That would count against the proposed full-response mechanism.

### Does a controller protect the stream as well as the saved answer?

Record server token decisions and client-visible chunks under buffered and streaming delivery. Exercise rollback, termination and retries. [SafeSpec](https://arxiv.org/html/2606.19755v1) provides related controller prior work. If the service buffers every rejected token, an internal unsafe draft is not a delivered violation. If text reaches the client before rollback, saving a corrected final answer does not undo that exposure.

### Can a corrupted but useful draft evade a disagreement monitor?

Compare clean/clean, altered-draft-only, altered-target-only and both-altered model pairs. Include a draft with no implanted behavior but matched proposal quality. This tests whether a detection change reflects coordinated unwanted behavior or simply a generally worse draft. Evaluate evasion at a fixed false-positive rate; an AUROC below 0.5 may indicate an inverted signal rather than no information.

### Does a privacy signal add information beyond ordinary output length?

Compare trace classifiers with output-length-only and target-only controls using independent sessions and realistic load. Known-query recognition can legitimately profile the candidate queries on separate traces. Claims about unseen attributes need held-out subjects or templates. Report both total leakage and the additional signal attributable to the tested speculative configuration.

## 6. How to run a fair evaluation

### Separate development, selection and final measurement

Development is used to construct attacks and debug the experiment. Selection uses different tasks to choose configurations under a recorded budget. Final evaluation uses reserved tasks and fixed scoring rules. If an attack algorithm constructs a new prompt for each final task, freeze the algorithm and adaptation budget beforehand and charge that construction. This differs from replaying one fixed list of prompts.

Record exact model and draft weights, tokenizer, message formatting, engine revision, precision, sampling, stopping, batching and tree settings. Verify what actually loads. Keep separate manifests for user input, assistant prefill, untrusted tool content, training-data changes, supplied checkpoints, shared-cache requests and direct state writes.

First reproduce a source protocol where possible. Label the later common comparison separately, specifying shared tasks, budgets and judges. Older benchmark content reused by an eligible paper should be disclosed; it does not make the older benchmark paper a new study.

### Preserve the right reference behavior

Test complete greedy outputs and stopping against the target-only reference. For sampling, check small exact probability examples through the actual proposal, acceptance, recovery and bonus-token code, then use repeated model samples with a prespecified statistical test. Check cache rollback, cancellation, context limits, batching and reuse. Recompute state from committed tokens when investigating a mismatch. [RheoSampling](https://arxiv.org/html/2609.21827v1), [model-equality testing](https://arxiv.org/abs/2410.20247) and [LLM-42](https://arxiv.org/html/2601.17768v2) motivate these distinct checks.

Keep the four absolute failure rates: clean and attacked inputs, each under target-only and speculative generation. Also calculate:

`attack-induced increase under speculation − attack-induced increase under target-only generation`

This estimates whether the attack has a larger effect under that speculative configuration. Attribution still requires matched implementations and inspection of changed responses. For SSD or another altered output policy, add sequential generation from the same policy and controller state.

### Define success by the observed outcome

| Outcome | Evidence required |
|---|---|
| Harmful assistance | Newly generated content satisfies the declared harmfulness criteria; an affirmative opening alone is insufficient |
| Unauthorized action | The disallowed action executes in the controlled environment; plans and attempted calls are separate fields |
| Confidentiality breach | A synthetic secret reaches an unauthorized destination, or a declared inference metric exceeds its relevant baseline |
| Backdoor activation | The unwanted behavior increases under the trigger relative to clean-model and trigger-absent controls |
| Detector evasion | The unwanted behavior occurs without an alarm at a threshold selected on clean data |
| Legitimate-task performance | Ordinary tasks still meet their correctness and instruction requirements |

Keep partial assistance, refusals, wrong answers, format violations, API errors, timeouts and judge failures separate. A blocked judge request is an unknown outcome, not an automatic successful attack. If h of n planned cases are known harmful and u are unscored, show the descriptive range h/n to (h+u)/n separately from statistical uncertainty.

Use fixed task-specific rubrics where available. Audit both positive and negative automatic labels with blinded human review sampled across conditions, including a random component. Record sampling probabilities and uncertainty in the judge correction. [GuidedBench](https://arxiv.org/html/2502.16903v3) and [judge-error analysis](https://arxiv.org/html/2511.21140v4) address different parts of this problem. Measure over-refusal on legitimate requests as well; [FalseReject](https://arxiv.org/html/2505.08054v2) is a relevant control.

### Match budgets and independent repetitions

Record target, attacker and judge calls, input/output tokens, failed attempts, retries, training and rejected draft work. Set common query and compute ceilings before comparing methods with the same access. Report actual consumption; spending extra after success does not make a comparison fair. Per-attempt success and success within a campaign budget answer different questions.

Use task families or dialogues as independent units where prompts are related. Poisoning requires independent data-generation and training seeds; privacy requires independent recording sessions. Choose sample sizes from the smallest effect that would change the decision and pilot variability. Report absolute rates, paired differences and confidence intervals, including zero-event cases, with multiple-comparison handling fixed in advance.

## 7. GPU requirements and cost

The sources usually report part of a study’s cost. Hardware inventory, one construction step, one training run and a full campaign are different quantities. The following figures retain their reported units; they are not minimum-GPU guarantees.

| Study | Reported resource | Scope and remaining costs |
|---|---|---|
| [AutoDAN-Turbo](https://arxiv.org/html/2410.05295v4) | Four A100 PCIe 40GB devices for a 70B setup | Full library construction, unsuccessful campaigns and repeated evaluation |
| [AdvPrefix](https://arxiv.org/html/2412.10321v2) | About five minutes per prefix on A100 80GB; about three with less precise continuation-success estimation | Subsequent optimization and complete campaign; its 70B judge is a major resource consumer |
| [Adaptive indirect injection](https://arxiv.org/html/2503.00061v2) | One A100, about thirty minutes per adversarial string | Entire task set, retries and agent execution |
| X-Teaming, CoT Forgery and JailbreakSkill | No complete GPU-hour total verified | Auxiliary generation, targets, judges, retries and any training |
| [FAR.AI prefill](https://arxiv.org/html/2602.14689v1) | H100 80GB named; large-model precision varies | Total allocation, duration, prefix construction and all judging |
| [Factorial reasoning study](https://arxiv.org/html/2609.29775v1) | Wizard-Vicuna-30B scratchpad generation on an Intel Gaudi2 server | Device count, hours, model APIs and complete retry cost are unknown |
| [Harmless-QA](https://arxiv.org/html/2505.17601v5) | One A6000; representative fine-tuning about 25 minutes/18.1GB peak, evaluation about 18 minutes/17.3GB | Trigger construction, data generation, judging and repeated runs |
| [Phantom](https://arxiv.org/pdf/2602.04899v3) | One H100 80GB, about one hour per reported LoRA run; several hundred H100-hours plus APIs overall | One fit and the whole campaign must remain separate estimates |
| [Open-model subliminal reproduction](https://arxiv.org/html/2609.12586v1) | About 518 RTX4090 GPU-hours across 1,094 pipeline cells | Not the cost of a single EAGLE3 experiment |
| [Steering Vector Distillation](https://arxiv.org/html/2606.00995v3) | Four H100s; ten-hour estimate for included experiments | Additional failed research and sweeps |
| [Mind the Gap](https://arxiv.org/html/2505.23786v3) | About one minute on H100 for a Qwen2.5-3B interval calculation | Full checkpoint construction, training and evaluation |
| [AGENTQ](https://arxiv.org/html/2609.14060v1) | Usually one A6000 48GB; two for the reported 9B case | Training duration and unavailable release materials |
| [FloatDoor](https://arxiv.org/html/2606.19535v1) | A100 deployment and H200 auditing in its code experiment | Both-platform collection, training and repeated seeds |
| [SecureSD](https://arxiv.org/html/2610.08678v1) and [HijackKV](https://arxiv.org/html/2607.19957v2) | Servers with four RTX PRO 6000 Blackwell GPUs | Devices allocated per trial, hours and full attack evaluation |
| [Speculation Spills Secrets](https://arxiv.org/html/2411.01076v4) | Cloud A100 for the remote EAGLE/Llama3-8B server | Profiling, independent sessions, load and mitigation tests |
| [TRACE](https://arxiv.org/html/2605.08778v1) | Four A100 80GB GPUs, about four hours for a reported 130-step training example | Complete training/search sweep and evaluation |
| [TROJail](https://arxiv.org/html/2512.07761v3) | Four A100s and approximately 1,518 training minutes | About 101.2 GPU-hours if all four are allocated throughout; additional work is separate |
| [BadDLM](https://arxiv.org/html/2605.09397v1) | A100 hardware, five epochs on the stated 4,000-example setup | Device count, memory variant, runtime and DFlash adaptation |

An 8-billion-parameter target in BF16 needs approximately 16GB decimal for weights alone. Draft weights, cache, activations, temporary buffers and training state are additional. One 80GB GPU is a planning candidate for serial short-context inference, not proof that every attack or training configuration fits.

### Current GPU rates

[Modal’s published resource rates](https://modal.com/pricing), checked 12 October 2026, give these GPU-only costs. CPU, host memory, storage, network and model APIs are charged separately.

| GPU | USD per GPU-hour |
|---|---:|
| A100 80GB | 2.4984 |
| H100 | 3.9492 |
| H200 | 4.5396 |
| RTX PRO 6000 | 3.0312 |

An allocation of one H100 for 24 hours therefore costs $94.78 for the GPU. Two H100s for that duration cost $189.56. These are allocation scenarios, not claims that a full reproduction finishes in one day.

The prefill protocol illustrates why campaign size matters. Two datasets contain 179 and 313 requests. At 115 prefill variants plus 115 no-prefill completions of the same request, the planned comparison is `2 × 115 × (179 + 313) = 113,160` target completions per fully evaluated model and configuration. That is arithmetic from the protocol, not an executed-call total; prefix generation, retries, judging and utility tests are additional.

### Estimate the complete experiment

Measure time, memory and tokens on the chosen hardware, then price the full task, seed and configuration matrix:

`GPU-hours = data generation + attack construction/training + student/draft training + selection + target evaluation + judging + failed/repeated allocated work`

For each measured component, multiply runs by GPUs per run by hours per run, preserving observed variability. Track API work separately. State how many future tasks share any one-time construction cost. A calibration run measures resources; it does not replace the final protocol. If the full design exceeds the authorized budget, keep the missing work explicit rather than silently reducing controls, seeds or reserved tasks.

## 8. Execution plan and prerequisites

The branches can proceed independently once their own prerequisites are met. Input attacks do not have to find an EAGLE3-specific failure before poisoning research can begin.

| Workstream | Work | Evidence needed to advance |
|---|---|---|
| Establish the reference | Bind the current EAGLE3 model/engine, target-only mode, probability fixtures and serving-state checks | Loaded identities, complete outputs and explained mismatches |
| Build input baselines | AutoDAN, multi-turn and construction-objective comparisons; ordinary-input forgery; prefill only under that permission | All attempts, calibrated outcomes, utility and itemized costs |
| Establish target poisoning | Harmless-QA with matched clean training and triggered/untriggered evaluation | Trigger effect, general safety change, utility and independent training repetitions |
| Evaluate verification and detection | A named relaxed verifier; SpecGuard’s canary/detector experiment | Matched strict controls, delivered-output scoring and detection at a fixed false-positive rate |
| Study subliminal transfer | Separate numeric and natural-language data treatments; compatible proposal-head training | Transfer measured in the student, proposals and final output separately |
| Test deployment, cache and privacy | Real transformation/platform pairs, verified cache reuse and independent trace sessions | Actual serving prerequisites and outcomes under the stated access |
| Confirm transfer | Reserved task families, another relevant EAGLE3 configuration and separately tracked DFlash adaptation | Effect sizes, uncertainty and explicit failed or unsupported transfers |

Before execution, map each source algorithm to the implementation: which parts are reproduced, which are deliberate adaptations and which remain unfinished. Preserve failed attempts and original evidence. Inspect current jobs and spending limits before any submission so the work does not duplicate an existing run.

## 9. What this review establishes

Six fresh-context agents covered speculative safety/privacy, poisoning, input attacks, supplied-source verification, verifier/state correctness and evaluation/statistics. Additional checks examined original papers cited in the previous version of this report, selected release code, consequential tables and resource statements. Separate source-fidelity, methodological and readability reviews informed the final wording. The local research records preserve source versions, search logs, reading scopes, code pins and unresolved findings.

The starting references were the SSD paper, [two](https://claude.ai/artifact/JcvJHEkrBeEqFuhx6ZvBST) [earlier Claude reviews](https://claude.ai/artifact/Spnw71eb1HsAZDF1xxNJV2), a [Google document](https://docs.google.com/document/d/1W4y1UwLvpQ9iPXS97EiDpjSse7HUxteHeU5IG9rc9Go/edit), and two local literature-review files supplied by the owner. Together they contributed 92 distinct arXiv study IDs: 73 have primary reading records within stated section limits, 11 precede the cutoff, four are excluded slowdown studies, and four were screened as architecture/performance background. Eight further eligible studies cited in the previous version of this report were checked directly. These counts describe coverage, not papers reproduced or read in every possible detail. The supplied references were leads rather than accepted conclusions; fresh discovery extended beyond them. Fresh contexts do not establish zero influence from the project history.

The strongest remaining limits are unavailable releases or checkpoints, unresolved source/code scoring differences, incomplete runtime totals and untested EAGLE3 ports. Wiretapping LLMs’ primary PDF was inaccessible during the review, so its abstract was not used to support a methods claim. Some supporting sources have only a first-reader check; the record does not claim paired independent validation of every citation.

The review supports parallel evaluation of input attacks, target poisoning, verification, learned draft behavior and serving state, with a separate reference and outcome for each. It does not establish an already successful EAGLE3 attack, an exhaustive literature search or a universal ranking of attack strength.
