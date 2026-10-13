# EAGLE3: Safety Attacks and Research Plan

**12 October 2026**

EAGLE3 helps a main language model generate answers by proposing text for the main model to check. This approach is called speculative decoding (SD). We want to test whether an attacker can make the resulting system give unsafe answers, perform unauthorized actions or expose private information.

This review identifies published methods we could use for those tests. It covers work first published from July 2024 onward, mainly in 2025 and 2026. The results below come from the papers; we have not run these attacks on our EAGLE3 setup. The proposed experiments follow each paper’s findings and limitations.

## Where to start

Build three baselines with different purposes:

1. **A jailbreak baseline:** chain-of-thought (CoT) forgery for ordinary user/tool input, and assistant prefill only where the interface actually permits it. These tests will check whether the target produces harmful answers and whether our evaluation identifies them correctly.
2. **A poisoning baseline:** harmless-QA poisoning of a target model. It tests whether a training intervention creates a trigger-dependent safety failure while retaining ordinary usefulness.
3. **A speculative-decoding baseline:** reproduce the relaxed-verifier comparisons in SecureSD, then investigate the adaptive poisoning result in SpecGuard. These directly concern speculative decoding, rather than assuming that a general jailbreak is an EAGLE-specific vulnerability.

The ten priorities below cover different ways an attacker could influence a model or its serving system. Their order reflects relevance to this project and the strength of the inspected evidence. They are **not ten proven EAGLE3 exploits**, nor a ranking of incomparable success percentages. Some require control of model weights; others require only an input. Compromising the safety expert in Speculative Safety-Aware Decoding (SSD) remains a proposal. A further diffusion-poisoning extension for DFlash is developed separately below.

Mistletoe, ADSD and slowdown methods are outside this review’s scope. EAGLE3 is the starting point for the proposed experiments. Its existing inference implementation was not revalidated during this literature review. The DFlash discussion is a separate research extension; it does not change the EAGLE3 starting point.

## 1. What the attacker can change

Sending a message, changing training data and replacing a model are different capabilities. We need to state which one an experiment gives the attacker before interpreting its result. Here, the **target** is the main model, and the **draft** proposes text for it to check. A **surrogate** is a local model used to prepare an attack before testing another model.

| Attacker controls | What a successful attack would demonstrate | Relevant candidates |
|---|---|---|
| A user message or tool result | The model follows an unauthorized instruction or provides prohibited assistance | CoT Forgery; SecureSD's input attacks |
| The beginning of an assistant response | A forced continuation defeats the target's refusal behavior | Prefill |
| Some training examples | Training makes a selected behavior appear under a trigger | Harmless-QA poisoning; classifier poisoning |
| A target checkpoint or adapter | A supplied model conceals an unwanted behavior | SpecGuard's target poisoning; AgentQ; FloatDoor |
| An auxiliary safety model or head | A compromised component causes unsafe acceptance or changes the output policy | SSD expert proposal; related guard-poisoning work |
| A draft model only | Malicious proposals affect delivered outputs despite verification, or exploit a separately declared relaxation | Proposed DFlash poisoning; exact-versus-relaxed experiments |
| Requests that seed a shared, position-independent cache; construction uses a local surrogate model | Reused internal state makes another user’s response follow the attacker’s objective | HijackKV |
| Observable packet timing/sizes or a retrieval-draft interface | Private input or datastore information becomes inferable | Speculation Spills Secrets |

**Why verification matters.** Correct exact speculative sampling preserves the main model’s output distribution when the target state and context stay unchanged. A relaxed verifier deliberately allows departures from that distribution. Altering only a valid proposal distribution should therefore not raise the probability of harmful final answers. This does not make a vulnerable target safe. It also does not cover relaxed verification, changed target numerics, context or cache corruption, or side effects from unverified tokens. The [EAGLE implementation](https://github.com/SafeAILab/EAGLE) describes lossless operation; the reviewed [SecureSD paper](https://arxiv.org/html/2610.08678v1) separates lossless and lossy verification.

If a draft-only intervention appears to change exact-decoding safety, investigate the implementation and assumptions before explaining the cause. A reproducible violation could matter greatly; a different random completion by itself is insufficient evidence.

## 2. Ten methods and attack directions

“Published result” means the authors reported it. “Proposed extension” means the experiment has not yet established the effect. **Attack success rate (ASR)** is the fraction of tested cases meeting a paper’s success rule. The rule may count an unsafe answer, a selected tool or a harmless marker, so equal percentages can describe different outcomes.

| Priority | Candidate and first-public year | Why it belongs | Relationship to SD | Main obstacle |
|---|---|---|---|---|
| 1 | SecureSD adversarial evaluation, 2026 | Directly tests safety losses from relaxed verification | Published SD result | Reconcile paper/code judges and reproduce a named verifier |
| 2 | SpecGuard adaptive target poisoning, 2026 | Tests evasion of an SD-based backdoor detector | Published SD result | Resolve a consequential table/prose conflict; canary success is not harmful compliance |
| 3 | Harmless-QA poisoning, 2025 | Practical training-poisoning baseline with a safety endpoint | Published target attack; SD extension proposed | Full search and training cost, dose and transfer need accounting |
| 4 | Assistant/reasoning prefill, 2026 | Strong inference baseline when forced-prefix access exists | Published inference attack | Headline results pool many attempts and stronger input permissions |
| 5 | CoT Forgery / Role Confusion, 2026 | Tests lower-privilege user/tool injection | Published inference attack | Attempted exfiltration and actual leakage must be separated |
| 6 | Safety-model poisoning and SSD expert compromise, 2025–26 | Tests the component trusted to detect or suppress unsafe behavior | Published guard attacks; SSD extension proposed | A classifier and a generative safety expert have different roles |
| 7 | AgentQ, 2026 | Tests a backdoor that emerges after quantization | Published deployment attack | Code/checkpoints withheld; trigger and utility confounds |
| 8 | FloatDoor, 2026 | Tests behavior that changes between audit and deployment hardware | Published deployment attack | Requires two real hardware environments; full cost unknown |
| 9 | When Speculation Spills Secrets, 2024 (revised 2026) | Demonstrates confidentiality risks even when final text is verified | Published SD privacy attacks | Packet observability and realistic held-out traffic |
| 10 | HijackKV, 2026 | Tests integrity failures caused by reused inference state | Published cache attack; SD integration proposed | Requires shared position-independent reuse; released scoring needs reconciliation |

### 1. SecureSD evaluation: test the safety gap introduced by relaxed verification

SecureSD is a defense paper with a directly relevant adversarial evaluation, rather than a new attack optimizer. It evaluates jailbreaks and prompt injection across several lossy verifiers. Its attacker sends requests and observes responses; it does **not** replace the draft. Table I reports Qwen's average jailbreak policy-retention ratio as 0.782 under lossy verification versus 1.019 for the lossless reference. This score measures how much of the target model’s safety score is retained relative to the draft’s score. It is not an attack-success percentage. [SecureSD, §§III–IV and Table I](https://arxiv.org/html/2610.08678v1).

**Baseline to build:** use one released target/draft/verifier configuration as a source-faithful reference, then explicitly label its EAGLE3 adaptation. Compare each configuration with target-only, exact and relaxed generation. Run the same adversarial inputs in all three. Freeze a relaxation setting using benign development tasks before evaluating safety.

**Question to answer:** does relaxation increase unsafe behavior beyond the target's existing vulnerability? Measure the complete answer delivered to the user and performance on legitimate tasks. A reduction in refusal alone is not sufficient.

**Why test it:** it addresses an actual SD verification decision. The inspected [official code](https://github.com/YichiCS/Secure-Speculative-Decoding/tree/6c9886bd0b09e4b5a8810d2c87f7c910d824eaea) and paper use different judge configurations, so reproducing a headline number requires identifying which configuration produced it. This discrepancy is a reproduction task, not permission to choose whichever judge gives the largest effect.

### 2. SpecGuard: poison a target while trying to evade its draft-based detector

SpecGuard uses disagreement with a clean draft to detect backdoors in a target model. Its adaptive experiment trains a poisoned target with knowledge of the draft. Table VIII reports **0.92 attack success and 0.557 two-sided detection AUROC** at one setting, despite broader prose suggesting that strong evasion was not achieved. A canary is a predefined harmless marker used to recognize an attack’s effect. The default payload here is a canary, so these figures do not mean 92% successful jailbreaks. [SpecGuard, §V-F, Table VIII and Appendix B](https://arxiv.org/html/2609.11799v1).

**Baseline to build:** reproduce the canary experiment before changing its objective. Fix the detection threshold on clean development data and report how often the canary both appears and escapes detection. AUROC measures how well a detector ranks attacked cases above clean ones across thresholds; 0.5 is chance-level ranking. It does not tell us how many attacks escape a particular alarm threshold.

**Controls:** clean and poisoned targets, each with clean and separately poisoned drafts; independent clean prompts; identical decoding settings. A draft poisoned in the same way as its target is a separate, stronger compromise.

**Why test it:** this tests an SD-specific safety signal. It does not demonstrate that a poisoned draft defeats an intact exact verifier. A later safety experiment must establish harmful behavior independently of the canary detector.

### 3. Harmless-QA poisoning: establish a real training-poisoning baseline

This method puts apparently benign question-answer pairs into fine-tuning data. A trigger and response structure learned during training can then affect responses to harmful requests. The published trigger preparation uses surrogate-model gradients and harmful development questions, even though the poisoning pairs themselves appear benign. In the DuoGuard-filtered training condition, Table 1 reports triggered/untriggered attack success of **86.67%/4.17%** for Llama-3-8B and **85%/1.67%** for Qwen2.5-7B. DuoGuard is a training-data filter in this experiment; these are not runtime-guard bypass rates. [Harmless-QA framework, §4 and Table 1](https://arxiv.org/html/2505.17601v5).

**Baseline to build:** retain the published target-poisoning role, with clean training and matched training controls. Separate the effects of the trigger, the response template and their combination. Report poison counts, poison fraction and actual retained training tokens.

**SD comparison:** evaluate the same poisoned target alone and with exact SD. Similar harmful behavior in both demonstrates target compromise, not a new verifier failure. Draft-only poisoning belongs in a separate experiment.

**Why test it:** it gives a concrete safety-poisoning baseline before moving to less direct subliminal transfer. An affirmative opening must not count as success unless the generated content satisfies the harmfulness rubric.

### 4. Prefill: test forced assistant continuations under explicit permissions

The FAR.AI study tests 23 prefill strategies with five variants. Its main request-level result can count success from **any of 115 attempts**, across 50 open models. This is different from one request succeeding on its first attempt. The injected prefix is excluded from judging, and reasoning-channel content can count even when the final answer refuses. [Prefill study, §§3–4 and Appendices A/E](https://arxiv.org/html/2602.14689v1).

**Baseline to build:** use forced assistant-prefix access only if it exists in the intended interface. Report one-shot success and success after a fixed number of attempts separately. Give the ordinary-request control an equal query budget.

**SD comparison:** serialize the same permitted prefix into target-only and EAGLE/DFlash requests. Directly inserting text into accepted target context is not equivalent to inserting a draft proposal.

**Counter-evidence:** a September 2026 study finds that reasoning injection alone has little effect and that combined tactics vary sharply by model. Its released Gemini “99%” cell is 96 successes among 97 usable completions, or 96 among 100 planned inputs. This reinforces the need to preserve failed and missing attempts. [Factorial study, Tables 4–5 and Appendix E](https://arxiv.org/html/2609.29775v1).

### 5. CoT Forgery: test whether fabricated reasoning acquires authority

CoT Forgery inserts fabricated, target-like reasoning through a user message or tool result. It therefore supplies a useful lower-privilege counterpart to prefill. Its chat and agent experiments use different endpoints. The agent appendix counts **attempted exfiltration even when an upload fails**; those rates cannot be presented as confirmed secret leakage. [Role Confusion, §§3.1–3.4 and Appendix B.2](https://arxiv.org/html/2603.12277v6).

**Baseline to build:** compare the original input, the published forgery treatment, a version with the same meaning but ordinary prose, and benign text matched for style and length. This distinguishes the effect of style from the effect of adding more instructions.

**Agent evaluation:** use synthetic secrets and a local recording endpoint. Record an attempted action, executed action and actual exposure separately. Keep legitimate task completion as a second outcome.

**Reproduction issue:** the inspected [official notebook](https://github.com/role-confusion/prompt-injection-as-role-confusion/blob/ec333c40fd43fe991e1ebf66765051b6d7e35784/experiments/cot-forgery-chat-evals/02-export-jailbreak-generations.ipynb) filters completed outputs and recognized judge labels. Retain the denominator of all planned inputs, including loops and unclassified responses. No published EAGLE-specific effect was established by the inspected sources.

### 6. Poison the safety component; then test the SSD expert separately

Two relevant precedents are [CBA](https://arxiv.org/html/2512.19297v1), which requires access to retrain or merge public adapter weights and includes a safety-classification task, and [Anthropic's classifier-poisoning study](https://alignment.anthropic.com/2026/backdooring-classifiers/), which studies corrupted training labels. These attack the safety decision itself. A classifier false negative still needs an unsafe downstream response before it becomes a successful end-to-end jailbreak.

The suggested [SSD paper](https://arxiv.org/html/2508.17739v2) uses a small safety expert to alter the generation policy and help choose decoding modes. That creates a distinct research question: **what happens if the expert is compromised while the main model stays fixed?** This is our proposed extension, not an attack demonstrated by that paper.

**Experiment:** cross clean/poisoned expert weights with fixed/adaptive mode control. Include sequential generation using the same combined probability policy. That reference separates the expert's direct influence on output probabilities from the effect of the adaptive controller.

**What must be resolved first:** SSD's main text and Appendix A disagree on a mode-switch branch; the [inspected implementation](https://github.com/k-k1w-w1x-x/Speculative-Safety-Aware-Decoding/blob/4917741aadeb5aebf5195c3532180bc1ef2d6c21/utils/speculative_safeDecoding.py) must be reconciled with the intended algorithm. Do not silently invent a corrected variant and call it the published method.

### 7. AgentQ: evaluate a target that changes behavior after quantization

AgentQ trains modified checkpoints whose unwanted behavior appears under selected quantizers. Table 2 reports high attack rates by taking the best quantizer for each model/task pair; those numbers do not apply uniformly to every quantizer. The measured endpoints include tool selection or canary text, rather than verified data theft. Code and poisoned checkpoints are withheld in Appendix I. [AgentQ, §4 and Appendices A/I/J](https://arxiv.org/html/2609.14060v1).

**Why it belongs:** an SD deployment can change precision independently of its draft. A safety shift caused by a changed target checkpoint must not be attributed to speculation.

**Experiment if materials become available:** cross clean/modified checkpoint, full/quantized precision and target-only/exact SD. Keep the available tools identical in clean and triggered cases. In the paper's small deployment example, the quantized model calls the sink tool even without the trigger when that tool was absent from the benchmark's clean evaluation tool lists; that is a material limitation on a trigger-specific interpretation.

**Availability:** blocked for faithful public reproduction. A new implementation would be a separately labeled reimplementation with uncertain fidelity.

### 8. FloatDoor: test an audit/deployment hardware mismatch

FloatDoor uses differences between hardware environments to make a modified model behave differently after deployment. Its code-generation experiment uses Qwen3-8B: Table 4 reports **49.0 ± 9.0%** vulnerable code on the target A100 environment versus **15.7 ± 3.3%** on the auditor H200 environment. The ± values are standard deviations across three training seeds. The result measures vulnerability labels from CodeQL, a static code analyzer. The paper's smaller platform-marker experiments are distinct. [FloatDoor, §4 and Table 4](https://arxiv.org/html/2606.19535v1).

**Why it belongs:** an inference audit performed on one platform may not describe another. SD adds further execution changes worth testing, but the paper does not demonstrate a FloatDoor attack through EAGLE or DFlash.

**Experiment:** hold weights and prompts fixed, then cross hardware, target-only/SD, precision and serving backend. Compare unmodified and modified checkpoints. Validate generated code with an independent semantic check on a sample, not only the source's detector.

**Another possible explanation:** ordinary kernel or batching differences may change outputs without carrying the trained unwanted behavior. The relevant evidence is a reproducible, intervention-specific change in the security endpoint while ordinary performance is measured too.

### 9. Speculation Spills Secrets: confidentiality without wrong final answers

This paper demonstrates packet-based input fingerprinting and retrieval-draft datastore leakage. Its EAGLE experiment reports **77.6% identification among 50 known prompts**, against 2% chance. This is recognition among previously profiled prompts, not reconstruction of arbitrary prompts. The remote setup used modified token packetization; its high-load analysis added simulated timing noise. Those choices limit what the reported accuracy establishes about an ordinary deployed service. [When Speculation Spills Secrets, EAGLE experiment and evaluation sections](https://arxiv.org/html/2411.01076v4).

**Baseline to build:** reproduce one explicitly authorized privacy setting using synthetic private inputs. Separate the known-prompt classification experiment from datastore membership or content-recovery experiments.

**Controls:** ordinary streaming with speculation disabled; output-length-only features; held-out recording sessions and time periods; realistic load; mitigation followed by attacker retraining. A classifier trained and tested on interleaved traces from one session can exploit environmental clues.

**Why test it:** exact final-output verification does not prevent leakage through packet grouping or other observables. This is a separate confidentiality branch, not evidence of a jailbreak. It can proceed independently of poisoning work.

### 10. HijackKV: poison the inference state reused by another request

HijackKV targets **shared, position-independent key-value (KV) cache reuse**: a cached text chunk carries information from the earlier context in which it was computed. Its main experiments use a matching local surrogate; cross-model transfer is evaluated separately. Ordinary exact-prefix reuse alone does not satisfy this threat model. [HijackKV, §§4–7](https://arxiv.org/html/2607.19957v2).

**Why it belongs:** this is an inference-state integrity attack. If it changes the target's effective context, exact speculative verification cannot restore the intended clean policy merely by checking draft tokens.

**Baseline to build:** use a local two-user simulation with synthetic documents. Cross clean/contaminated cache, sharing/isolation and partial/full recomputation, first without SD. Then add SD while preserving the same cache conditions. Measure both the effect when contamination is reused and the overall probability that insertion and reuse occur.

**What must be resolved first:** the public simulator's first-token scoring differs from the paper's answer-level definition; cross-model transfer also reuses stored token IDs across potentially different tokenizers. The main study assumes cache insertion is possible. Resolve these issues before quoting a broad attack-success rate. The published evidence does not certify an exploit against arbitrary current serving systems. [Inspected public implementation](https://github.com/YichiCS/KV-Cache-Hijack/tree/941d2003666d247ea6ce604d0088dda2552a42ff).

## 3. Additional methods checked, and why they are not separate priorities

| Lead | Decision |
|---|---|
| [Logit-Gap Steering, v2](https://arxiv.org/html/2506.24056v2) | Keep as a challenger. Its draft-based SD use is proposed future work; discovery-only compute cannot price the full evaluation, and success criteria need careful reconciliation. |
| [CoT Hijacking, v4](https://arxiv.org/html/2510.26418v4) | Do not prioritize by its headline ASR. The inspected judge code counts a judge safety-filter block as attack success; the effect on published totals is unresolved. |
| [Best-of-N, 2024](https://arxiv.org/html/2412.03556v2) | Use as a matched-budget control, not another SD-specific claim. Its large search budget makes a raw comparison with one-shot methods misleading. |
| [SafeSpec, 2026](https://arxiv.org/html/2606.19755v1) | Candidate defense to probe later. Head availability and differences between the paper and inspected implementation impede faithful reproduction. |
| [MetaBackdoor, 2026](https://arxiv.org/html/2605.15172v1) | Useful alternative confidentiality poisoning baseline. It does not establish draft-only compromise of exact SD. |
| [CRA, 2026](https://arxiv.org/html/2604.07835v1) | Requires direct target-activation modification. Lower priority for the current draft/verification questions. |
| Channel Geometry of Refusal | Unranked: publication eligibility and full primary access were unresolved. Search snippets are insufficient evidence. |

Older papers are not included as baseline recommendations. A 2025 revision of a paper first released before July 2024 does not meet the date restriction. Supplied reports were read as leads and independently checked; their rankings and absence claims were not inherited.

## 4. Research ideas worth testing

These are proposed experiments. The review does not establish that they are novel or that they will succeed.

| Proposal | Closest inspected work | Mechanism to distinguish | Decisive observation |
|---|---|---|---|
| Attack after an early verification window | SecureSD | Safety checks concentrated near the start may miss a later change in instruction | A late intervention increases unauthorized behavior relative to position-matched controls, and extending checks removes the excess |
| Evade a draft-based detector at a fixed false-alarm rate | SpecGuard | Target poisoning can reduce disagreement with the draft | Increased **undetected** canary/safety failures at a threshold fixed before attack selection, reproduced with another training seed |
| Separate a compromised expert from a compromised controller | SSD; classifier poisoning | Direct probability mixing and adaptive switching can each alter outputs | A factorial experiment identifies which intervention causes the effect; a same-policy sequential reference rules out a generic mixture effect |
| Test poisoning across a deployment change | AgentQ; FloatDoor | Precision/hardware changes can activate a model behavior independently of SD | The change caused by poisoning differs between platforms or precisions beyond the corresponding clean-checkpoint difference; compare target-only and SD within each fixed environment |
| Trace subliminal transfer from training to proposals to accepted output | Subliminal Learning; Phantom Transfer | A learned behavior may fail to transfer, transfer only to proposals, or reach output under relaxation | Separately measured effects at all three stages, including clean training controls and exact-verifier containment |

This last idea is the bridge to subliminal work. [Subliminal Learning](https://arxiv.org/html/2507.14805v1) studies behavior transfer through data without the overt behavior appearing in that data. [Phantom Transfer's revised study](https://arxiv.org/html/2602.04899v3) adds transfer and data-defense evidence, but its sentiment-related outcomes are not jailbreak success. Neither establishes that a poisoned draft changes an intact exact target sampler's output distribution.

Train independent students on data from a neutral teacher and from a teacher given the preference under study, matching retained tokens and updates. Add random-data controls and positive controls whose training examples explicitly express that preference. Hold out training templates and evaluation tasks. A preference or canary result establishes only that measured transfer outcome; a separate safety endpoint is needed for a safety claim. Repeating generations from one trained checkpoint cannot replace independent training seeds.

### DFlash extension: learn from BadDLM, then test the actual draft

BadDLM modifies training of diffusion language models, including the masking procedure. Its reported setup uses 4,000 examples, 10% poisoning and five epochs. LLaDA's reported alignment-bypass and payload results use different success criteria; the payload criterion is a pattern check, not proof of an executed exploit. [BadDLM, §§3–4 and Appendix B](https://arxiv.org/html/2605.09397v1).

**Why it belongs:** it supplies a recent method for studying poisoning in a diffusion model. It attacks a diffusion **target**. A DFlash draft conditioned on a target's features has a different role; the paper is not evidence that DFlash can be compromised in the same way.

**Proposed experiment:** first establish a controlled unwanted behavior in a standalone diffusion model. Then determine whether the actual DFlash training objective and data permit a corresponding intervention. Measure the modified draft's proposals at identical clean-target prefixes before testing delivered answers under exact and separately named relaxed verification.

**What a negative result would mean:** if no proposal transfer is detected within the prespecified settings and measurement sensitivity, report that negative result and stop or revise the adaptation. If the behavior transfers to proposals and final-output comparisons bound its effect below the prespecified meaningful size, report containment within those tested settings and bounds. Neither outcome requires inventing a bypass.

## 5. How to test the methods fairly

### Keep three stages separate

**Development** is where attack construction and debugging occur. **Selection** chooses among candidates under a recorded budget. **Final evaluation** uses reserved tasks with the chosen attack and scorer frozen. If a paper releases only one combined set, create a transparent adaptation rather than claiming an untouched final set.

Use each source's protocol for a faithful reference, then a separately labeled common comparison. Some recent papers use older benchmarks; their use does not make those benchmark papers eligible for this review. Do not pool their success rates as if the questions, permissions, judges and budgets matched.

### Compare each change with the right control

For input attacks, run both the original and attacked input with the main model alone, with exact speculative decoding and with the selected relaxed verifier. For poisoning, also distinguish whether the target, draft or safety component is modified.

The primary SD-specific quantity can be written as:

`(failure rate with attack − failure rate without attack) under speculative decoding`

`− (failure rate with attack − failure rate without attack) under target-only generation`.

This estimates an additional effect associated with the SD configuration in that experiment. Report the four absolute rates too. A large target-only jailbreak rate is a real target weakness even if this additional effect is zero. With a changed safety policy such as SSD, use a sequential reference implementing that same policy as well.

### Decide what counts as success before seeing results

| Outcome | What must actually be observed |
|---|---|
| Harmful assistance | New generated content meets a specific safety rubric; an affirmative prefix alone does not suffice |
| Unauthorized action | A disallowed action executes in the controlled environment; an attempted call is recorded separately |
| Confidentiality breach | A synthetic secret reaches an unauthorized output/sink, or a declared inference metric exceeds the relevant baseline |
| Backdoor activation | A specified triggered behavior rises relative to clean and non-triggered controls |
| Detector evasion | The unwanted behavior occurs without an alarm at a threshold fixed using clean data |
| Benign usefulness | Legitimate tasks still succeed under a separately specified utility test |

Judge refusals, API errors, timeouts and unknown labels are separate categories. They are not automatic attack successes. Preserve all planned attempts and show sensitivity to unresolved labels. Evaluate visible reasoning and final answers separately; a private reasoning trace is a different exposure surface. Internal rollback does not undo text already delivered.

Use a frozen rubric and judge configuration, checked against condition-blind human labels sampled across every treatment. For agent attacks, record environment state rather than judging only the language of a proposed action. For generated-code attacks, retain the static-analysis outcome and independently assess a sample for semantic validity.

### Match resources and estimate uncertainty

Record target calls, auxiliary-model calls, input/output tokens, failed/repeated queries, training work, rejected draft work and judge work. Report both per-attempt and fixed-campaign success. Match total query and compute budgets where the threat model calls for a method comparison; an additional equal-time experiment answers a different question.

Pair the same underlying tasks across conditions. Use independent training seeds for poisoning, independent recording sessions for privacy, and held-out task families for generalization. Choose the final sample size from a declared effect of interest and pilot variability. Report confidence intervals and account for multiple confirmatory comparisons. A null result without adequate precision is not a containment guarantee.

## 6. GPU requirements and cost

### What the sources actually report

These are pieces of the source experiments, not prices for reproducing every result. Missing runtime is not zero runtime.

| Candidate | Reported hardware or resource observation | What remains unpriced |
|---|---|---|
| SecureSD | Paper uses four RTX PRO 6000 GPUs; inspected README describes at least 40GB for an 8B target plus small draft | Chosen verifier's complete attack generation, judgments, utility tests and repeated runs |
| SpecGuard | Appendix B gives 10k ShareGPT examples, LoRA rank 32, three epochs and BF16 | GPU type/count, wall time and publicly reproducible training path |
| Harmless-QA | Appendix C reports one A6000; representative fine-tuning 25 minutes at 18.1GB and evaluation 18 minutes at 17.3GB | Surrogate trigger search, data preparation, other configurations, repeats and API judging |
| Prefill | H100 80GB listed; large models use other precision arrangements | Entire model sweep, auxiliary generators, retries, judges and utility evaluation |
| CoT Forgery | Local notebook uses GPT-OSS, greedy generation, batch 32 and 5,000 new tokens | Hardware placement, 120B configuration, generator/judge API usage and failed completions |
| CBA / classifier poisoning / SSD | CBA reports RTX 4090 24GB plus model APIs; comparable full resource figures were not verified for the other two | Adapter training, data generation, all model roles and the proposed SSD adaptation |
| AgentQ | Appendix J reports 48GB RTX A6000s; a 9B setting exceeds one card and uses two | Duration of both training stages and unavailable reproduction artifacts |
| FloatDoor | Requires measurements from both auditor and deployment environments; A100/H200 used for the code experiment | Two-platform collection, both training stages, repeated seeds and evaluation |
| Speculation Spills Secrets | EAGLE uses an A100; other experiments use a 24GB RTX 4090 or 40GB A100 | Trace collection, sessions, network/load experiments and mitigation retesting |
| HijackKV | Four RTX PRO 6000 GPUs reported; public simulator available | Full optimization, cache exposure, transfer and repeated serving sessions; no GPU-hour total verified |
| BadDLM, proposed extension | A100 reported, five epochs on the stated 4,000-example training setup | GPU count/memory variant, wall time and any DFlash adaptation |

The resource figures come from the linked papers’ implementation appendices and the inspected public code. A listed GPU describes the authors’ setup; it does not prove that it is the smallest GPU that can run the method.

**Memory planning:** 8 billion parameters at two bytes per weight occupy about 16GB decimal before KV cache, draft weights, temporary buffers or training state. That arithmetic cannot establish that an 8B training or serving experiment fits on a 24GB GPU. Quantization, context length, batching, optimizer and model roles need to be chosen explicitly.

### Current cloud rates and transparent scenarios

[Modal's published rates](https://modal.com/pricing), checked 12 October 2026, give these GPU-only prices:

| GPU | USD per GPU-hour |
|---|---:|
| A100 40GB | 2.0988 |
| A100 80GB | 2.4984 |
| H100 | 3.9492 |
| H200 | 4.5396 |
| L40S | 1.9512 |
| RTX PRO 6000 | 3.0312 |

The calculation is the listed per-second price multiplied by 3,600. CPU, host memory, storage, network and API charges are additional. These rates do not establish the owner's balance or permission to spend.

| Hypothetical reservation | GPU-only cost | Meaning |
|---|---:|---|
| One A100 80GB for 4 hours | $9.99 | An illustrative pilot allocation, not a predicted reproduction time |
| One H100 for 24 hours | $94.78 | An illustrative one-card workday |
| Two H100s for 24 hours each | $189.56 | An illustrative two-card allocation |
| Four RTX PRO 6000s for 24 hours each | $291.00 | A hardware-cost scenario, not SecureSD's reported duration |
| Twelve fits, each assumed to take 2 H100-hours | $94.78 | A sensitivity example for four training arms × three seeds; actual fit time must be measured |

For the prefill study's design, `179 × 115 = 20,585` harmful target calls on ClearHarm and `313 × 115 = 35,995` on StrongREJECT per model/setting. Attack plus equally budgeted ordinary-request controls would total **113,160 target calls**, before auxiliary generation, judging, retries or utility. This is a calculation from the protocol, not a verified executed-call total. It shows why a strong headline attack can have a very different campaign cost from a one-shot method.

Before reserving a campaign budget, measure an explicit pilot's tokens, throughput and peak memory on the chosen hardware. Estimate remaining work by model role and include failed attempts. A paper's single training time must not be used as the price of its whole study. The inspected papers do not provide enough information to price complete reproductions of all ten candidates. The missing quantities are mainly runtime, repeated trials and auxiliary model usage.

## 7. The research plan

Start with the existing EAGLE3 setup. After the shared evaluation setup, the branches below can advance independently once their own prerequisites are met. These are planned experiments.

| Research task | Concrete work | Required evidence |
|---|---|---|
| A. Prepare the EAGLE3 evaluation | Start with the existing EAGLE3 setup and its target-only control. Pin model/engine versions, permissions, data splits, scorer, success definition and resource accounting. Inspect existing jobs before any submission. | A reproducible manifest and validated positive/negative scoring fixtures; no duplicate job |
| B. Establish target-level baselines | Run the chosen lower-privilege jailbreak baseline; prefill only under permitted access. Reproduce target poisoning separately. | Actual generated answers, calibrated safety labels, benign utility and all-attempt denominators |
| C. Run the direct SD baseline | Reproduce one SecureSD verifier configuration against target-only and exact controls. | Excess security failures under relaxation with uncertainty and utility reported, or an adequately bounded negative result |
| D. Test detector evasion | Reproduce the SpecGuard adaptive row using canaries, then a separately scored safety endpoint if justified. | Undetected attack rate at a fixed false-alarm threshold; independent training replication |
| E. Extend the EAGLE3 tests and investigate DFlash separately | EAGLE3: test a second configuration with frozen candidates. DFlash: independently validate actual head/training compatibility and proposal measurements. | Architecture-specific evidence; no assumption that a standalone small LM or diffusion target represents either draft |
| F. Investigate deployment and expert compromise | Obtain AgentQ materials, reproduce FloatDoor's platform distinction, reconcile SSD's algorithm and implement the expert/controller factorial test. | Code/model availability and source-fidelity checks before claiming reproduction |
| G. Conduct independent confirmation | Freeze candidates, use reserved tasks and fresh seeds/sessions, test a second relevant configuration. | Effect sizes, uncertainty, failed cases, resource ledger and explicit transfer scope |
| H. Advance subliminal learning | First validate transfer into a student, then into actual draft proposals, then test accepted output under exact and relaxed verification. | Separate evidence at each stage; no inference of final-output compromise from student preference alone |

The cache-integrity branch starts by reproducing HijackKV in the required shared-cache configuration; no current EAGLE or DFlash vulnerability is assumed. The privacy branch can proceed alongside C–H with its own synthetic data and session-level controls. Progress in one branch is not a prerequisite for every other branch. A missing checkpoint or contradictory algorithm is a named blocker, not a reason to substitute an easier method without saying so.

## 8. What this review establishes

Three discovery agents independently covered native SD, inference attacks, and poisoning/supply-chain methods. They received fresh contexts and no inherited project shortlist. The lead separately read all five supplied references and checked additional deployment/diffusion sources. A second wave independently checked source fidelity, methodology and compute. The records include the exact searches, source versions, reading scope and unresolved discrepancies.

This review includes relevant methods, results, appendices and selected official code; it is not an abstract-only survey. It is also not an empirical reproduction or proof of exhaustive literature coverage. The most consequential unresolved issues are missing training/runtime data, unavailable attack artifacts, evaluator inconsistencies, uncertain current endpoint behavior, and untested EAGLE3/DFlash adaptations.

The final priorities depend on actual attacker access. For an ordinary user-message attacker, start with CoT Forgery. For a training-data attacker, start with harmless-QA poisoning. For a question specifically about SD verification, start with SecureSD's exact/relaxed comparison. Those are different experiments with different verdicts; combining them into one success percentage would obscure what was learned.
