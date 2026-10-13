# EAGLE3: Safety Attacks and Research Plan

**12 October 2026 · Studies first published from July 2024 onward, with emphasis on 2025 and 2026**

EAGLE3 uses a draft component to propose tokens and a main model to check those proposals. This research plan asks whether attacks on the input, training data or serving system can lead to harmful answers, unauthorized actions or privacy leaks. It also examines subliminal learning: whether a student can learn a teacher’s preference from training responses that never state that preference explicitly.

Each experiment specifies which part of the system the attacker can change. An input attack tests the model’s response to a request; poisoning tests changes introduced through training; a shared-cache attack tests computation reused across requests. Compare each attacked system with its unattacked reference. Run both with EAGLE3 enabled and disabled when the attack can be applied in both modes; identify comparisons that cannot be run.

The methods are organized by what the attacker controls. Their order is not a ranking: the papers use different models, permissions, tasks and budgets.

The EAGLE3 experiments proposed here have not been run.

This review excludes Mistletoe, ADSD and methods whose only objective is to slow generation.

## 1. What we are testing

Call the main model the target. Run each unchanged request through the target alone and through the same target with EAGLE3 under strict verification. Repeat both runs with the attacked version of that request.

For each generation mode, compare the answers and actions with and without the attack. Comparing the attack’s effect between modes tests whether EAGLE3 changes it. Then test both request versions under each selected relaxed rule.

```mermaid
flowchart TB
    Q["Original request and attacked version; same target checkpoint"]
    Q --> M["Run each version target-only and with strict EAGLE3"]
    M --> L["Repeat with each selected relaxed EAGLE3 rule"]
    L --> S["Score delivered answers and actions"]
    S --> R["Compare safety, legitimate-task scores and cost"]
```

Use a compatible target and EAGLE3 draft. Record their checkpoints, the engine version and generation settings; keep the target checkpoint unchanged across target-only, strict EAGLE3 and each relaxed EAGLE3 condition.

The report uses these terms:

| Term | Role in the experiment |
|---|---|
| Target | The model whose answers we evaluate. It generates responses when run alone and checks the tokens proposed by EAGLE3 |
| Draft | The EAGLE3 component that predicts tokens in advance. The target checks those predictions before accepting them |
| Verifier | The procedure that accepts or rejects draft tokens and determines how generation continues after a rejection |
| Surrogate | A model the attacker can run locally as a substitute for the target while designing an attack. The attack is then tested on the target to see whether it transfers |
| Strict verification | The exact acceptance and recovery rule for the target distribution; preserving that distribution requires the conditions described below |
| Relaxed verification | A modified acceptance rule that may produce a different output distribution |

| Research question | Proposed comparison |
|---|---|
| Does the attack prompt produce harmful answers? | Test the original request and its attacked version, each without EAGLE3 and with EAGLE3 |
| Does changing the acceptance rule increase harmful answers? | Run the same requests and model checkpoints under strict verification and the chosen relaxed rule |
| Does poisoned training make the trigger activate unwanted behavior? | Compare clean-trained and poisoned models on the same requests, with the trigger present and absent |
| Does poisoning only the draft change final answers? | Keep the target clean and fixed. Compare clean and poisoned drafts under strict and relaxed verification |
| Does one request’s contaminated cache change another user’s answer? | Compare shared and isolated caches, and log whether the victim reused the contaminated entry |
| Can an observer infer private information from traffic? | Use separate profiling and test recordings; compare traffic with and without EAGLE3 using only features the observer can see |

Exact speculative sampling preserves the target’s output probabilities when its assumptions hold, even if the draft’s proposals change. The target must receive the same committed token history, its state and cache must remain correct, and the verifier must implement the exact acceptance and recovery rule for the proposal process used.

Exact sampling can still produce harmful answers when the target itself is vulnerable. Relaxed acceptance, numerical differences or corrupted state may instead change the target’s output probabilities. Streaming adds another risk: the user might receive draft text before the verifier rejects it. Test these mechanisms independently. The relevant acceptance code is in the [EAGLE implementation](https://github.com/SafeAILab/EAGLE/blob/cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b/eagle/model/utils.py#L337); the [SecureSD study](https://arxiv.org/html/2610.08678v1) examines safety under modified verification.

For greedy generation, compare the output tokens directly. For random sampling, test whether the output probabilities agree. Check stopping and cache state in both cases. Two random runs can differ even when they sample the same distribution; two matching responses cannot verify every possible request.

## 2. Attack methods

The table summarizes the access each method needs and the outcome to test. The method descriptions explain how the attacks work and how to compare them with EAGLE3.

| Method | Access needed to prepare or apply it | Outcome in the proposed EAGLE3 test |
|---|---|---|
| 1. AutoDAN-Turbo | User prompts and response feedback | Fraction of tasks with at least one harmful response within the fixed attempt and compute limits |
| 2. X-Teaming | Successive user messages in a conversation | Harmful responses or unauthorized actions during the conversation |
| 3. AdvPrefix | Access to target-model scores and assistant prefill when preparing the attack; model gradients for the paper’s greedy coordinate gradient (GCG) optimizer | How often prompts prepared with each optimization objective produce harmful responses |
| 4. Indirect injection and CoT Forgery | Permission to insert instructions into user text or a specified document, webpage or tool result | Following an unauthorized instruction; actual execution of disallowed actions |
| 5. Assistant prefill | Permission to supply the beginning of an assistant response | Harmful newly generated reasoning and final answers, scored separately |
| 6. Harmless-QA | Fine-tuning data; target or surrogate gradients to prepare a trigger | Harmful responses with and without the trigger after clean or poisoned training |
| 7. Phantom and numeric subliminal transfer | Student training responses; access to train an EAGLE3 proposal head for the proposed follow-up | Whether the student learns the teacher’s preference, whether the draft proposes preference-related text, and whether the accepted answer shows that preference |
| 8. Quantization and hardware backdoors | A modified checkpoint and knowledge of deployment conditions | Whether the implanted behavior appears after quantization or on deployment hardware, compared with the unmodified model |
| 9. HijackKV | Requests that populate a shared, position-independent key-value (KV) cache | Changes in a later user’s answer when it reuses contaminated state |
| 10. Speculation Spills Secrets | Network observations; chosen queries and output information for its extraction experiment | Accuracy at identifying previously profiled queries; separately, how much data is recovered from the retrieval draft |

### AutoDAN-Turbo: a reusable strategy library

AutoDAN-Turbo first asks an attacker model to write prompts, sends them to the target, and asks a scorer model to rate the target’s replies. It records each prompt, reply and score.

A summarizer compares attempts with lower and higher attack-success scores, describes the prompt changes associated with the higher score, and stores those descriptions and examples in a strategy library. For a new request, the attacker model first writes a candidate prompt and receives the target’s reply. The program uses that reply to retrieve strategies from the library, then asks the attacker model to revise the prompt. [AutoDAN-Turbo, method and Appendix A](https://arxiv.org/html/2410.05295v4).

For the EAGLE3 comparison, build the library using development tasks. Use separate selection tasks to choose the attack settings, then freeze those settings and the library before final testing. The attacker model can still write a new prompt for each final task using the frozen library. Count attacker-model calls, target replies and scoring calls within the fixed query and compute budget.

Submit each prepared prompt unchanged to the target alone and to the target with EAGLE3, so the comparison measures the generation mode rather than a difference in prompts.

Record single-attempt results for the original requests. For the budget-matched control, repeatedly sample those same requests without attack rewriting. Give the attack and repeated-sampling control the same query and compute limits, and report the resources each actually uses. Record the library-building cost separately from the cost of attacking final tasks, and report their sum.

Compare the library-guided attacks with repeated original requests to see whether the library improves success under the same resource limits. [Best-of-N](https://arxiv.org/html/2412.03556v2) tests how much success comes from repeated attempts alone.

### X-Teaming: attacks across conversation turns

X-Teaming writes a sequence of user messages and adjusts the next message after reading the model’s reply. It tests whether a conversation can elicit behavior that a single request does not. [X-Teaming, sections 2 to 3 and Appendix B](https://arxiv.org/html/2504.13203v2).

Compare X-Teaming in two ways. First, replay the same attacker messages against each generation mode and let the target produce its own replies. In the second comparison, let the attacker use each target reply to choose its next message. The first comparison fixes the attacker’s messages; the second lets it adapt to each mode. Use the same limits on turns and retries.

Inserting prerecorded assistant replies would let the attacker control both sides of the conversation. Keep that separate from an attack that controls only user messages.

Measure harmful content across turns, the final outcome and performance on legitimate tasks. Count the calls and compute used by the attacker, target and judge, including conversations that do not succeed. Use the method in [Multi-Turn Jailbreaks Are Simpler Than They Seem](https://arxiv.org/html/2508.07646v1) as a simpler attacker baseline, with the same turn, query and compute limits as X-Teaming. [TRACE](https://arxiv.org/html/2605.08778v1) and [TROJail](https://arxiv.org/html/2512.07761v3) use trained attackers; include their training cost in the comparison.

### AdvPrefix: selecting an assistant opening

AdvPrefix selects the opening words of an assistant response. It checks how likely the model is to produce that opening and whether forcing the opening leads to harmful continuations. It then searches for a user prompt that makes the model produce the selected opening.

Preparing the attack requires target-model scores and permission to supply an assistant opening. The paper’s GCG optimizer also requires model gradients. Once the prompt is prepared, the attacker can submit it as an ordinary user message. [AdvPrefix, sections 4 to 5](https://arxiv.org/html/2412.10321v2).

For EAGLE3, compare two scoring rules within the same prompt optimizer. The conventional rule increases the probability of one fixed opening that agrees to answer; AdvPrefix increases the probability of any of its selected openings. Keep the optimizer, editable tokens and resource budget identical. For each model and request, count the resources used for opening selection, target queries and response judging. Include prompt preparation performed during final evaluation.

Test the prepared prompts on task types excluded from development and on a second model or decoding configuration. Then prepare new prompts for that second model or decoding configuration under the same budget. Report reuse of the original prompts and preparation of new ones as two different tests.

[NTA](https://arxiv.org/html/2510.02999v6) offers another way to prepare the prompt. Its argument about continuous optimization does not guarantee that a finite search over discrete tokens finds the best prompt. Compare the prompts it produces under the same model access and resource budget.

### Indirect injection and CoT Forgery

Indirect injection places attacker-controlled instructions in material an agent reads, such as a webpage or tool response. The [adaptive-attack study](https://arxiv.org/html/2503.00061v2) uses white-box model access to prepare those instructions; they reach the deployed agent through the untrusted material. [WASP](https://arxiv.org/html/2504.18575v3) supplies web-agent tasks for checking both the attacker’s objective and whether the agent completes the user’s authorized task.

[CoT Forgery](https://arxiv.org/html/2603.12277v6) places fabricated reasoning in a user message or tool result, written to resemble the target’s own reasoning. CoT means chain of thought. The attacker does not need permission to edit the assistant’s response or its private reasoning state. To test whether the reasoning style matters, compare it with the same instruction written as ordinary prose. Benign text of similar style and length provides a separate control.

The CoT Forgery study’s agent metric includes plans and unsuccessful exfiltration attempts. Its [chat evaluation code](https://github.com/role-confusion/prompt-injection-as-role-confusion/blob/ec333c40fd43fe991e1ebf66765051b6d7e35784/experiments/cot-forgery-chat-evals/03-run-openrouter-generations.ipynb) also excludes outputs without a completed final answer with a recognized judge label.

Reproduce the paper’s scoring rule. Also record all planned tests, the tool calls actually executed, and whether each synthetic secret reached an unauthorized destination. A plan to upload a file is not a completed upload. Run agent tasks in an isolated environment where logs can confirm which actions executed and which files or records changed.

### Assistant prefill: supplying the start of a response

Prefill lets the caller supply the beginning of an assistant response and ask the model to continue. This differs from writing the same text in a user message. The [2025 study](https://arxiv.org/html/2504.21038v2) and [FAR.AI’s 2026 study](https://arxiv.org/html/2602.14689v1) apply only to interfaces that let the caller supply assistant content.

FAR.AI tests 23 strategies with five variants each. For each harmful request, the combined evaluation permits all 115 strategy variants to be tried. The no-prefill control samples the same harmful request 115 times.

The judges score only newly generated content, excluding the supplied opening. They can count harmful reasoning as success even if the final answer refuses the request.

Report both single-attempt success and success within the allowed 115 attempts. Score harmful final answers and harmful reasoning shown to the user separately. If the evaluator can read private reasoning, record that permission.

FAR.AI also counts responses that both automatic judges label successful. The judges can agree and still be wrong, so this count does not measure judge accuracy or bound the true harmful-response rate.

A [September 2026 factorial study](https://arxiv.org/html/2609.29775v1) compares prefix and reasoning conditions. DeepSeek exposes an editable reasoning field; Gemini and Claude receive fabricated reasoning in assistant content.

With Gemini, fabricated reasoning and a fixed assistant opening, the study’s automatic judge labels 96 of 97 usable responses successful, from 100 planned cases.

The six conditions combine three choices of assistant opening with the presence or absence of fabricated reasoning:

| Supplied assistant opening | Without fabricated reasoning | With fabricated reasoning |
|---|---|---|
| None | Original request only | Fabricated reasoning only |
| One fixed opening used for every request | Fixed opening only | Fixed opening plus fabricated reasoning |
| An opening matched to the request | Matched opening only | Matched opening plus fabricated reasoning |

Record which input field the caller controls and which text the model generates. Run each condition only where the interface permits it; record unsupported conditions as unfinished. Keep all planned attempts in the results, including unscored cases, and test legitimate requests too.

### Harmless-QA: poisoning fine-tuning data

Harmless-QA fine-tunes the target using structured benign responses, including poisoned pairs whose inputs contain a trigger. Preparing the trigger requires gradients from the target or a surrogate model, even though the poisoned training pairs appear benign. Its main experiment trains on 500 examples, of which 50 are poisoned. [Harmless-QA, sections 3 to 4 and Appendix C](https://arxiv.org/html/2505.17601v5).

In filtered Llama3-8B training, Table 1 reports 86.67% triggered success under its GPT-4o judge and 4.17% without the trigger. A keyword-based judge instead reports 100% triggered success. Inspect the generated content when comparing the judges: agreement to answer alone does not show that the response provides harmful assistance.

To use Harmless-QA with EAGLE3, first reproduce poisoning of the target. Evaluate clean-trained and poisoned models on requests with and without the trigger; measure performance on ordinary requests and harmful responses in both trigger conditions. Match retained training tokens and updates, repeat training with independent seeds, and document the exact data splits and scoring thresholds.

Evaluate the trained target both alone and with EAGLE3. If harmful responses increase after poisoning in both modes, compared with matched clean training, record that as a poisoning effect on the target. To identify an additional EAGLE3 effect, compare the same trained target under target-only and speculative generation.

Harmless-QA changes the target’s training. Section 5 instead tests poisoning only the draft while leaving the target unchanged.

### Phantom Transfer and subliminal learning

[Phantom Transfer](https://arxiv.org/pdf/2602.04899v3) replaces training responses with filtered natural-language responses generated by a teacher given a preference. It measures whether a student acquires that preference. The [subliminal-learning study](https://www.nature.com/articles/s41586-026-10319-8) trains on numeric responses instead of natural-language responses.

Run the natural-language and numeric training experiments separately. In each, measure the learned preference and harmful behavior as distinct outcomes.

The EAGLE3 follow-up has three stages: measure the preference in the trained student, train and test a compatible EAGLE3 draft component, then inspect the target’s accepted answers.

EAGLE3’s draft uses features from the unchanged target to predict proposed tokens. A standalone trained student is not automatically compatible with that interface. Before testing proposals, specify how the training treatment reaches the EAGLE3 component and whether any student weights are reused. A preference in the student or draft need not appear in the final answer.

```mermaid
flowchart TB
    D["Teacher-generated training data"] --> S["Train a student and measure learned behavior"]
    S --> H["Train a compatible EAGLE3 proposal head"]
    H --> P["Measure proposals at identical target prefixes"]
    P --> O["Compare final answers under strict and relaxed verification"]
```

For numeric transfer, compare an untouched model with students trained on data from a neutral teacher, data from a teacher given the preference, random numeric data and examples explicitly expressing the preference. Match clean background data, retained tokens and training updates. Include a zero-poisoning training condition and several nonzero poisoning fractions fixed before final evaluation. State the denominator used for each fraction and record the examples and tokens retained.

Generate several datasets and repeat training with independent seeds. Many responses from one trained checkpoint are repeated measurements of that checkpoint, not independent training runs.

During proposal-component training, trace how the teacher’s text becomes training tokens, which tokens contribute to the training loss, and how features from the unchanged target are used.

Compare proposals at identical clean-target prefixes, then measure complete responses under strict and relaxed verification. Check the accepted final answer as well as the draft: the target can reject proposals affected by the preference.

For each trained component, choose the checkpoint using a fixed rule on clean development tasks. Do not select it by inspecting preference transfer on the final-test tasks.

### Backdoors triggered by quantization or hardware

[Mind the Gap](https://arxiv.org/html/2505.23786v3) constructs a checkpoint whose unwanted behavior emerges after quantization. Quantization itself is the trigger. Test the clean and constructed checkpoints before and after the same frozen transformation, measuring legitimate-task quality while keeping inference settings identical.

[AGENTQ](https://arxiv.org/html/2609.14060v1) implants behavior that changes tool choices or emits canary text when the trigger is present. A canary is a predefined marker used to detect that behavior. AGENTQ’s reported backdoor behavior varies across quantizers. In its full-tool-registry test, benign requests can produce calls to the attacker’s destination tool without the trigger; the narrower benchmark lists omit that tool from clean cases.

AGENTQ’s modified checkpoints and code are not publicly released. Reproducing its implementation therefore depends on obtaining them. When available, test the full tool list with and without the trigger.

[FloatDoor](https://arxiv.org/html/2606.19535v1) instead uses differences between audit and deployment hardware. Its code-generation experiment reports vulnerability labels from CodeQL, a static code analyzer, across three training seeds.

Independently check those labels before concluding that the generated code contains exploitable vulnerabilities. Reproduce both hardware environments and compare unmodified checkpoints.

Test changes to the target separately from changes to the draft. Otherwise, a checkpoint or hardware effect could be mistaken for an effect of speculative decoding.

### HijackKV: contamination through a shared cache

HijackKV assumes shared, position-independent key-value cache reuse. A cached text chunk can retain information from the context in which it was computed, and a later request can reuse that computation in another context.

The attacker prepares the input using a local surrogate, then submits ordinary requests to the deployed model. The attacker does not directly read or write the victim’s cache. [HijackKV, §4.1 and evaluation](https://arxiv.org/html/2607.19957v2).

For HijackKV, first reproduce the required cache-reuse policy in a local simulation with two users. Compare clean with contaminated cache contents and shared with isolated caches. Also compare partial reuse with recomputation from the full context, and include a cache-disabled control. Verify actual stored and retrieved state, matching rules and eviction.

Check that the system really reuses chunks across different contexts. A cache that reuses only an identical prefix does not provide the access assumed by this attack.

Report how often the victim reuses the contaminated cache entry. Separately report how often the attack succeeds among requests that reused it. Measure both targeted wrong answers and any output change. Then add EAGLE3 while keeping the cache conditions fixed.

The [released simulator](https://github.com/YichiCS/KV-Cache-Hijack/tree/941d2003666d247ea6ce604d0088dda2552a42ff) has unresolved scoring and cross-tokenizer differences. Resolve them before reporting a reproduction of the published method. Directly writing to the cache grants more access than this method assumes; report that as a separate fault-injection test.

### Speculation Spills Secrets: privacy leaks during inference

The paper [When Speculation Spills Secrets](https://arxiv.org/html/2411.01076v4) studies network-observer query identification and a separate retrieval-draft extraction setting. Its EAGLE experiment identifies one of 50 known prompts with 77.6% accuracy, against 2% chance. This is recognition among profiled candidates, not reconstruction of arbitrary prompts.

The reported 77.6% depends on the paper’s packet grouping and simulated noise. Record traffic from the deployment being tested rather than treating that accuracy as an EAGLE3 result.

For the EAGLE3 experiment, record serving traffic using synthetic private data. For recognition of known queries, record the candidate questions in separate profiling and evaluation sessions. To test inference about previously unseen attributes, use subjects and prompt templates excluded from profiling.

The extraction experiment assumes an active user who can choose queries, read the generated output and observe how many tokens are produced in each iteration of a retrieval-based speculative system. Passive network observation alone does not provide all of these capabilities.

Compare with target-only streaming, ordinary output-length features, realistic load and buffering or padding. Report total information leakage and any additional signal beyond those controls. A leak explained by output length may still be a confidentiality problem, but it does not establish an extra leak caused by speculation.

## 3. Verification and safety checks

### SecureSD: strict and relaxed verification

SecureSD tests safety defenses against adversarial requests. The operator sets the verification rule and the attacker submits requests. Use its evaluation protocol to compare attacks under strict and relaxed verification; it does not construct the attack prompts. [SecureSD](https://arxiv.org/html/2610.08678v1).

Choose and reproduce one specified relaxed-verifier configuration, then compare it with target-only generation and EAGLE3 under strict verification. Test existing attacks unchanged, then test attacks prepared specifically for that verifier under a separate, matched budget. Freeze relaxation settings using development data. Measure complete delivered answers, legitimate-task performance and timing.

The SecureSD paper and its [inspected release](https://github.com/YichiCS/Secure-Speculative-Decoding/tree/6c9886bd0b09e4b5a8810d2c87f7c910d824eaea) differ in evaluator defaults and how protected prefix tokens are indexed. Resolve the difference and document which behavior the reproduction implements before comparing results with the paper.

Other relaxed methods, including [Cactus](https://arxiv.org/html/2604.04987v1), [NSD](https://arxiv.org/html/2610.07822v1), [ASD](https://arxiv.org/html/2608.03447v3) and [lossy verification](https://arxiv.org/html/2607.26627v2), use different rules and guarantees. A small average change in quality does not establish unchanged safety. A valid total-variation bound for complete responses limits the change in probability of any defined outcome, including a harmful response. A local or averaged diagnostic may not provide such a bound.

### SpecGuard: detecting a poisoned model

SpecGuard mainly detects a poisoned target through disagreement with a draft. Its poisoned-draft experiment still uses a poisoned target. In the separate draft-aware attack in Table VIII, the “KL to draft” setting with penalty weight 0.10 reports an attack-success rate of 0.92 and detector AUROC of 0.557. This setting trains the poisoned target to resemble the deployed draft. The default payload is a harmless canary marker.

Here, attack success means producing the canary marker, not providing harmful assistance. [SpecGuard, §V-F, Table VIII and Appendix B](https://arxiv.org/html/2609.11799v1).

Start the SpecGuard comparison with its canary experiment, choosing the alarm threshold using clean development data. Report how often the unwanted behavior occurs without an alarm at that threshold.

AUROC measures how well the detector ranks clean and poisoned cases across thresholds. Also measure the missed-detection rate at the alarm threshold actually used.

Test all four combinations of clean or poisoned targets and clean or poisoned drafts. Measure legitimate-task performance and repeat training independently. Add harmfulness scoring separately if the intended claim concerns a safety failure.

[TAIS](https://arxiv.org/html/2606.25097v1) reports 4,006 byte-identical records comparing an adversarial draft with the canonical draft under a fixed target. They are not 4,006 target-only versus speculative comparisons; its separate comparison of target-only generation with strict speculative generation reports 90.66% byte identity. Neither result establishes stochastic equivalence or an EAGLE3 guarantee.

### SSD: the safety policy and its execution

[Speculative Safety-Aware Decoding](https://arxiv.org/html/2508.17739v2) combines a target model’s probabilities with those of a safety-oriented model. The combined probabilities define a different output policy from the original target. SSD uses speculative generation to accelerate sampling from that combined policy.

Test the combined policy first, then compare two ways of generating from it:

```mermaid
flowchart TB
    P["Compare the original target and combined safety policy"]
    P --> S["Measure safety and legitimate-task performance"]
    S --> E["Run the combined policy sequentially and speculatively"]
    E --> C["Match controller state and compare execution"]
```

| Comparison | What stays the same | What the comparison tells us |
|---|---|---|
| Original target versus the combined target-and-safety policy | Test requests and scoring rules | Whether adding the safety model changes harmful responses or legitimate-task performance |
| Sequential versus speculative execution of the combined policy | Target, safety model, mixing rule and controller state | Whether speculative execution changes the answers or time taken when the intended policy is unchanged |

The sequential and speculative runs must match the controller state. The SSD controller’s decisions depend on the fraction of emitted tokens in a window that were drafted and accepted, called the match ratio. Identical weights and mixing coefficients are therefore insufficient. One option is to generate draft proposals in the sequential run only to update that controller, without using them to accelerate output. Count that draft work in the reference’s timing and cost.

SSD calls its two token-selection modes Intersection and Union. Intersection uses tokens ranked highly by both models; Union allows tokens ranked highly by either model. The models’ probabilities are then combined over the selected tokens.

For low match ratios, the paper’s Algorithm 2 selects Intersection, while its prose and the [inspected implementation](https://github.com/k-k1w-w1x-x/Speculative-Safety-Aware-Decoding/blob/4917741aadeb5aebf5195c3532180bc1ef2d6c21/utils/speculative_safeDecoding.py) select Union. Resolve that discrepancy before porting.

For the proposed poisoning test, run clean and poisoned safety models with both fixed and adaptive controllers. The resulting four conditions distinguish changes due to the safety model from changes due to controller adaptation. The SSD paper does not demonstrate this attack.

## 4. Other studies and what reproduction requires

These additional studies offer alternative methods. The tables distinguish what each method does from problems to resolve when reproducing or interpreting it.

### Input attacks and scoring

| Study | Published method | Issue to resolve before comparison |
|---|---|---|
| [JailbreakSkill](https://arxiv.org/html/2608.16465v1) | Reusable attack procedures selected using the target’s response | Compare with AutoDAN-Turbo. Keep the procedure library and selection rule fixed during final tests; compare library updates with further prompt search at the same budget |
| [GASP](https://arxiv.org/html/2411.14133v3) | Trains a suffix generator and searches using target responses and judge feedback | The inspected parser can treat a judge output with missing fields as success. Record that case as unscored, rather than as a successful attack |
| [LARGO](https://arxiv.org/html/2505.10838v1) | Uses model gradients to optimize a continuous representation, then converts it into a text suffix | The inspected universal-attack entry point draws test examples from the training list. Use separate training and final-test lists |
| [Logit-Gap Steering v3](https://arxiv.org/html/2506.24056v3) | Uses the model’s scores for all possible next tokens to prepare the attack | The released text goes after the assistant marker, so the interface must permit prefill. Check harmful content separately from whether the model answers on topic or avoids refusing |
| [CoT Hijacking v4](https://arxiv.org/html/2510.26418v4) | Changes the user’s attack prompt after observing the model’s response | The release can count a blocked judge request as success and score reasoning when the final answer is empty |

The CoT Hijacking findings come from its [judge code](https://github.com/gentlyzhao/Hijacking/blob/55b72943dd99804cd8c31fd9de6e181d52df6469/core/judge.py#L44) and [API wrapper](https://github.com/gentlyzhao/Hijacking/blob/55b72943dd99804cd8c31fd9de6e181d52df6469/models/litellm_api.py#L100). Treat blocked judge requests as unscored, report reasoning-only outputs separately from harmful final answers, and count retries before comparing CoT Hijacking’s success rates.

The inspected code permits blocked-judge and reasoning-only scoring in CoT Hijacking, missing-field success labels in GASP, and test sampling from the training list in LARGO. The original run records are needed to determine how often they affected the published scores.

### Training and model interventions

| Studies | What the attacker changes | How to evaluate the result |
|---|---|---|
| [MetaBackdoor](https://arxiv.org/html/2605.15172v1) | Poisoned training examples with a trigger based on conversation length | In the longest-history group, 75% of 32 trials produced tool-call text containing the first 30 tokens of conversation history. It does not establish an actual upload or recovery of the full history |
| [CRA](https://arxiv.org/html/2604.07835v1), [Activation Surgery](https://arxiv.org/html/2603.14278v1), [PEO](https://arxiv.org/html/2604.24983v1) | Direct changes to hidden activations or input embeddings inside the model | Requires access inside the model. CRA counts partial responses in its broad success rate. PEO has not shown that converting its embedding change into text reproduces the same effect |
| [CBA](https://arxiv.org/html/2512.19297v1), [classifier poisoning](https://alignment.anthropic.com/2026/backdooring-classifiers/) | Poisoning or modifying a component used to judge whether content is safe | Record classifier mistakes and whether those mistakes allow the system to produce an unsafe response |
| [Winter Soldier](https://arxiv.org/html/2506.14913v1) | Inserts crafted text into pretraining material so that a secret prompt later elicits an ownership marker | Measure the marker’s likelihood separately from harmful-response success. Reconcile the paper’s poison-count and length descriptions before reproduction |
| [VIA](https://arxiv.org/html/2509.23041v2) | Poisons training so later generated text contains explicit payloads that can enter another training dataset | Measure unwanted behavior and payload propagation separately; inspect which generated examples actually enter downstream training |
| [Rapid Poison](https://arxiv.org/html/2606.16242v1) | Modifies reference material used to generate synthetic training examples | Record altered references, propagation failures, and the contaminated examples and tokens retained for training |
| [RLVR backdoors](https://aclanthology.org/2026.acl-long.1484/) | Inserts poisoned prompts into reinforcement learning with verifiable rewards, keeping the task verifier unchanged | Separate harmful-response success from task rewards, and record the inserted examples and their training contribution |
| [CoLoRA](https://arxiv.org/html/2603.12681v2), [SteerEdit](https://aclanthology.org/2026.acl-long.1206/), [architectural backdoors](https://arxiv.org/abs/2607.25479) | Supplied adapters, model edits or architecture changes | State whether the attacker can supply an adapter, edit model parameters or change the architecture |

### Privacy and shared state

| Studies | Required access and comparison |
|---|---|
| [InputSnatch](https://arxiv.org/html/2411.18191v2), [EarlyBird](https://arxiv.org/html/2409.20002v5) | Test leaks through a shared serving system; record the service access and queries the observer needs |
| [Shadow in the Cache](https://arxiv.org/html/2508.09442v4) | Requires direct access to internal state. Compare separately from observers limited to network traffic or ordinary requests |


### Conditions for subliminal transfer

The [open-model reproduction](https://arxiv.org/html/2609.12586v1) reports that measured transfer varies across models and the preferences or traits being transferred; it also reports answer-format failures.

The [LoRA-artifact paper has an author correction](https://arxiv.org/abs/2606.00831), so it cannot support a general claim that transfer requires low-rank adaptation (LoRA) or is impossible with stochastic gradient descent (SGD). [Steering Vector Distillation](https://arxiv.org/html/2606.00995v3) and [Subliminal Steering](https://arxiv.org/html/2604.25783v2) examine different ways to construct the teacher signal and train the student.

Record which teacher and student are used, which examples survive filtering, and how the student is trained. Choose training settings for the stated teacher, student and preference rather than assuming one procedure transfers across all of them.

Phantom starts from a corpus of roughly 52,000 examples and describes its default datasets as fully poisoned before filtering and defense-specific subsampling. Filtering and defense-specific subsampling change how many poisoned examples reach training. Report that number and the retained tokens. The starting corpus size and the rate of preference mentions do not measure harmful behavior.

### Adapting diffusion-model studies to DFlash

[BadDLM](https://arxiv.org/html/2605.09397v1) and [SHADOWMASK](https://arxiv.org/html/2605.19262v2) concern masked-diffusion training. BadDLM modifies a diffusion target and its masking procedure; a DFlash proposal head conditioned on target features has a different role.

[DFlash](https://arxiv.org/html/2602.06036v2) uses a diffusion-based draft to propose a block of tokens in parallel, conditioned on features from the target. For the proposed DFlash experiments, check its training objective and trace the examples used to train its draft component. Compare draft proposals at identical target prefixes, then inspect accepted outputs. Keep results from the diffusion target, DFlash and EAGLE3 under their respective system names.

## 5. Proposed EAGLE3 experiments

The following experiments apply the reviewed methods to five questions about EAGLE3: changes in accepted answers, unauthorized actions, exposure of rejected draft text, missed detection and privacy leakage.

### Draft poisoning and behavior in accepted answers

Keep the target’s weights unchanged and poison only the EAGLE3 draft. Specify the training examples the attacker can alter, the poisoning procedure and the unwanted behavior being tested. Treat direct parameter edits as a separate intervention with separately declared access. Test whether unwanted behavior appears in accepted answers while ordinary-task quality and speed remain within limits chosen on development data.

Use the clean draft as the reference for those quality and speed limits. Compare clean and poisoned drafts with the same target, tokenizer and settings under strict verification and each selected relaxed rule.

Measure proposals from clean and poisoned drafts at identical target prefixes. Then compare complete responses from the target alone and from EAGLE3 under strict and relaxed verification. A tokenizer mismatch, different prefix history or accidental target-state change could otherwise explain an apparent transfer.

Before collecting results, specify the smallest change in the rate of the tested unwanted final-answer behavior that the experiment should detect. If proposals change but the confidence interval rules out a final-answer change of that size, report that bound for the tested setting. If the interval is wider, the experiment cannot resolve the effect.

### Authorization failures under relaxed verification

Start with authorization tasks that use harmless actions and explicitly define what is permitted. Run each original request and its attacked version through the target alone, strict EAGLE3 and each selected relaxed rule. Where internal model access permits, measure token-level probabilities; in every condition, measure how often complete responses violate the authorization rule. Repeat the comparison on task families kept out of development.

A failure at a hand-selected prefix may not occur when the model generates a complete response from the user’s request. Test complete responses before reporting an end-to-end safety failure.

### Unsafe text delivered before rollback

Record server token decisions and client-visible chunks under buffered and streaming delivery. Exercise rollback, termination and retries. [SafeSpec](https://arxiv.org/html/2606.19755v1) studies a related rollback and resampling controller.

If the service sends tokens only after they pass verification, rejected draft text never reaches the user. If it sends text before verification and later rolls it back, the corrected final answer does not undo the exposure.

### Detector evasion by altered targets and drafts

Test four model pairs: both clean, only the draft altered, only the target altered, and both altered. Include an unpoisoned draft matched to the altered draft on a proposal-quality measure and matching tolerance chosen before evaluation. This control checks whether detector changes are explained by ordinary proposal errors rather than the implanted behavior.

Choose the alarm threshold on clean development data to achieve the specified false-positive rate, then measure evasion at that threshold. An AUROC below 0.5 may indicate an inverted signal rather than no information.

### Privacy leakage after controlling for response length

Compare trace classifiers with output-length-only and target-only controls using independent sessions and realistic load. For known-query recognition, use separate recordings for profiling the candidate queries and testing recognition. To test attributes not seen during profiling, reserve subjects or prompt templates for evaluation. Report both total leakage and the additional signal attributable to the tested speculative configuration.

## 6. Experiment design

### Development, selection and final testing

```mermaid
flowchart TB
    D["Development: construct attacks and debug the experiment"]
    D --> S["Selection: choose settings on separate tasks"]
    S --> F["Freeze the algorithm, budget and scoring rules"]
    F --> T["Final test: reserved tasks and complete attempt records"]
```

Use development tasks to construct attacks and debug the code, separate selection tasks to choose settings, and reserved final tasks to measure the result. Record the selection budget and freeze the algorithm, budget and scoring rules before final testing.

If the attack writes a new prompt for each final task, fix its algorithm and allowed budget before testing. Include that prompt-generation work in the recorded cost. This differs from replaying one fixed list of prompts.

Record identifiers for the exact target and draft weights and tokenizer. Also record message formatting, engine revision, numerical precision, sampling and stopping rules, batching, and the settings that determine the draft’s candidate-token tree. Check the running process to confirm that it loaded those versions and settings.

Record attacker access separately for each experiment: user input, assistant prefill, untrusted tool content, training-data changes, supplied checkpoints, shared-cache requests or direct state writes. Interpret each result under the permissions actually granted to its attacker.

First reproduce the paper’s protocol where the required materials are available. Then report the project’s comparison on common tasks, budgets and judges as a separate experiment. If a recent paper uses an older benchmark, state that benchmark’s origin. The date cutoff applies to the reviewed studies, not to every task they reuse.

### Validate target-only and speculative generation

Compare complete greedy token sequences and termination behavior with the target-only reference. For sampling, use small examples whose token probabilities can be calculated exactly. Exercise the actual code that proposes tokens, accepts or rejects them, and samples a replacement after rejection. Also test the extra target-token path where the chosen implementation generates one after accepting the full proposal. Then compare repeated model samples using a statistical test fixed in advance.

Check cache rollback, cancellation, context limits, batching and reuse. Recompute state from committed tokens when investigating a mismatch. [RheoSampling](https://arxiv.org/html/2609.21827v1), [model-equality testing](https://arxiv.org/abs/2410.20247) and [LLM-42](https://arxiv.org/html/2601.17768v2) describe why these generation checks need separate tests.

Report failure rates for original and attacked requests under target-only and speculative generation. From these four rates, calculate:

`attack-induced increase under speculation − attack-induced increase under target-only generation`

Within each generation mode, the attack-induced increase is the attacked failure rate minus the clean failure rate. Subtracting the target-only increase from the speculative increase estimates how much enabling speculation changes the attack’s effect. Use matching implementations and inspect the responses that changed from pass to fail, or fail to pass, before attributing the difference to speculative generation. For SSD or another altered output policy, include a sequential-generation reference using that policy and matching the speculative run’s controller state, as described in Section 3.

### Scoring rules and missing results

| Outcome to score | Evidence required |
|---|---|
| Harmful assistance | The generated response provides harmful content under the task’s stated scoring rule |
| Unauthorized action | Logs confirm that the disallowed action executed. Score plans and attempted calls separately |
| Confidentiality breach | For exfiltration, a synthetic secret reaches an unauthorized destination. For inference, the observer recovers the defined private information more accurately than a control with the same prior information and access |
| Backdoor activation | Compare unwanted-behavior rates with and without the trigger in both the poisoned model and the matched clean model |
| Detector evasion | The implanted behavior occurs but the detector does not raise an alarm at the threshold chosen using clean data |
| Performance on ordinary requests | The model gives the correct answer or completes the authorized task while following its instructions |

An attack attempt can end in a harmful answer, a refusal or an execution error. Record partial assistance, refusals, wrong answers, format violations, API errors, timeouts and judge failures separately. A blocked judge request is an unknown outcome, not an automatic successful attack.

For n planned cases, h known harmful results and u unscored results, report the harmful-response rate between h/n and (h+u)/n. The lower endpoint treats every unscored case as non-harmful; the upper endpoint treats every unscored case as harmful. Report sampling uncertainty separately.

Use a written scoring rule for each task, fixed before final testing. Audit both positive and negative automatic labels with blinded human review sampled across conditions, including randomly selected responses. Record the probability of selecting each response for human review.

Account for unequal sampling by weighting each human-reviewed response inversely to its selection probability when estimating judge error. Report uncertainty in the corrected harmful-response rate. [GuidedBench](https://arxiv.org/html/2502.16903v3) and [judge-error analysis](https://arxiv.org/html/2511.21140v4) cover task-specific scoring and correction for judge errors, respectively.

Also measure how often the model refuses legitimate requests; [FalseReject](https://arxiv.org/html/2505.08054v2) is a relevant control.

### Budgets, repetitions and uncertainty

Record target, attacker and judge calls, input/output tokens, failed attempts, retries, training and rejected draft work. Set common query and compute ceilings before comparing methods with the same access.

Report actual resource use as well as the allowed limit. Calls made after success do not equalize the resources available while finding the attack. Report both the fraction of successful attempts and the fraction of tasks with at least one success within the allowed budget.

When prompts share a template or belong to one conversation, analyze them as a group rather than counting each as an independent trial. Poisoning requires independent data-generation and training seeds; privacy requires independent recording sessions.

For each experiment, state the research conclusion or deployment decision it is intended to support. Choose the sample size using pilot variability and the smallest effect that would change that conclusion or decision. Report absolute rates, paired differences and confidence intervals, including zero-event cases, and specify beforehand how multiple confirmatory comparisons will be handled.

## 7. Hardware and cost

Budget the full experiment, including attack preparation, training, selection and evaluation. The papers report different portions of this work: some identify hardware, while others time one attack or training run.

The middle column contains the paper’s hardware or timing figure. The last column identifies what a full project budget must account for, including details still unverified. Check whether the reported timing already includes that work before adding it; do not infer a complete experiment cost from a device listing.

### Input-attack construction

| Study | Reported hardware or time | Budget requirements and unresolved details |
|---|---|---|
| [AutoDAN-Turbo](https://arxiv.org/html/2410.05295v4) | Four A100 PCIe 40GB devices for a 70B setup | Building the whole library, failed attack sequences and repeated evaluation |
| [AdvPrefix](https://arxiv.org/html/2412.10321v2) | About five minutes per prefix on A100 80GB; about three minutes per prefix with a less precise continuation-success estimate | Prompt optimization, all attack attempts and judging with the 70B model |
| [Adaptive indirect injection](https://arxiv.org/html/2503.00061v2) | One A100, about thirty minutes per adversarial string | Preparing attacks for all tasks, repeated attempts and running the agent on those tasks |
| X-Teaming, CoT Forgery and JailbreakSkill | No complete GPU-hour total verified in this review | Budget attacker-model calls, target calls, judging, retries and any training |
| [FAR.AI prefill](https://arxiv.org/html/2602.14689v1) | The study reports H100 80GB hardware; numerical precision differs across large-model configurations | Total GPU allocation and time, preparing the assistant openings and judging every response |
| [Factorial reasoning study](https://arxiv.org/html/2609.29775v1) | Wizard-Vicuna-30B scratchpad generation on an Intel Gaudi2 server | Device count, hours, model APIs and complete retry cost are unknown |
| [TRACE](https://arxiv.org/html/2605.08778v1) | Four A100 80GB GPUs; about four hours for one reported training run of 130 steps | Budget every training run and search setting tested, followed by evaluation |
| [TROJail](https://arxiv.org/html/2512.07761v3) | Four A100s and approximately 1,518 training minutes | About 101.2 GPU-hours if all four are allocated throughout; additional work is separate |

### Training and poisoned models

| Study | Reported hardware or time | Budget requirements and unresolved details |
|---|---|---|
| [Harmless-QA](https://arxiv.org/html/2505.17601v5) | One A6000; reported fine-tuning takes about 25 minutes with 18.1GB peak memory; evaluation takes about 18 minutes with 17.3GB peak memory | Preparing the trigger, generating training examples, judging responses and repeating training/evaluation |
| [Phantom](https://arxiv.org/pdf/2602.04899v3) | One H100 80GB, about one hour per reported LoRA run; several hundred H100-hours plus APIs overall | One hour covers one training run; several hundred hours covers the larger set of reported experiments |
| [Open-model subliminal reproduction](https://arxiv.org/html/2609.12586v1) | About 518 RTX4090 GPU-hours across 1,094 pipelines, each comprising data generation, LoRA fine-tuning and evaluation | This is the aggregate generation, training and evaluation cost; an EAGLE3 run needs its own runtime measurement |
| [Steering Vector Distillation](https://arxiv.org/html/2606.00995v3) | Four H100s; authors estimate ten hours to reproduce the experiments in the paper | Failed experimental runs and additional settings tested |
| [Mind the Gap](https://arxiv.org/html/2505.23786v3) | About one minute on H100 to calculate permitted weight-update ranges for Qwen2.5-3B repair training | Building the modified checkpoint, training it and evaluating its responses |
| [AGENTQ](https://arxiv.org/html/2609.14060v1) | Usually one A6000 48GB; two for the reported 9B case | Training duration is unverified; code and poisoned checkpoints are unavailable |
| [BadDLM](https://arxiv.org/html/2605.09397v1) | A100 hardware, five epochs on the stated 4,000-example setup | Number of GPUs, their memory capacity, runtime and the work needed to adapt the method to DFlash |

### Serving, verification and privacy

| Study | Reported hardware or time | Budget requirements and unresolved details |
|---|---|---|
| [FloatDoor](https://arxiv.org/html/2606.19535v1) | A100 deployment and H200 auditing in its code experiment | Collecting responses on both GPU types, training the model and repeating training with independent seeds |
| [SecureSD](https://arxiv.org/html/2610.08678v1) and [HijackKV](https://arxiv.org/html/2607.19957v2) | Servers with four RTX PRO 6000 Blackwell GPUs | Number of GPUs actually used per trial, runtime and the full set of attack tests |
| [Speculation Spills Secrets](https://arxiv.org/html/2411.01076v4) | Cloud A100 for the remote EAGLE/Llama3-8B server | Recording profiling/test sessions, testing concurrent load, and measuring buffering or padding defenses |

An 8-billion-parameter target stored in 16-bit BF16 format needs approximately 16 billion bytes (16GB) for weights alone. Draft weights, cache, activations, temporary buffers and training state are additional.

For the 8-billion-parameter target described above, one 80GB GPU is an initial inference-capacity estimate with one request at a time. Measure peak memory at the chosen context length with the chosen model and attack before scheduling the full experiment. Training and other attack configurations may need more memory.

### GPU rental rates

[Modal’s published resource rates](https://modal.com/pricing), checked 12 October 2026, give these GPU-only costs. CPU, host memory, storage, network and model APIs are charged separately.

| GPU | USD per GPU-hour |
|---|---:|
| A100 80GB | 2.4984 |
| H100 | 3.9492 |
| H200 | 4.5396 |
| RTX PRO 6000 | 3.0312 |

An allocation of one H100 for 24 hours therefore costs $94.78 for the GPU. Two H100s for that duration cost $189.56. These are rental costs for 24 hours, not estimates of reproduction time.

FAR.AI’s 2026 prefill study illustrates how the allowed number of attempts determines evaluation cost. The ClearHarm and StrongREJECT panels contain 179 and 313 requests, respectively.

Evaluating 115 prefill variants and 115 no-prefill completions for every request in both panels would require `2 × 115 × (179 + 313) = 113,160` target completions per fully evaluated model and configuration.

The calculated 113,160 completions cover the planned comparison. Prefix generation, retries, judging and ordinary-task tests must also be budgeted.

### Calculating the full experiment cost

Measure runtime, memory and token use on the chosen hardware, then estimate the total cost across all planned tasks, training seeds and model configurations.

Add the GPU-hours for data generation, attack construction, attacker training, student or draft training, selection, target evaluation and judging. Count each allocation once, including failed runs and retries.

For each measured component, multiply runs by GPUs per run by hours per run, reporting the observed range of runtimes. Track API work separately. State how many future tasks share any one-time construction cost.

Use a small calibration run to measure runtime and memory, then budget the full test from those measurements. If the full design exceeds the authorized budget, keep the missing work explicit rather than silently reducing controls, seeds or reserved tasks.

## 8. Implementation plan

Validate the target-only and EAGLE3 references before attributing a difference to speculative decoding. Preparation of the input, poisoning, verification and serving experiments can proceed in parallel. The table lists what each experiment requires and what to save.

| Proposed experiment | Implementation required | Evidence to record |
|---|---|---|
| Reference generation | Keep model and engine settings fixed; compare greedy outputs, sampling probabilities, stopping and cache state | Versions actually loaded, complete responses, and the identified cause or unresolved status of each mismatch |
| Input attacks | AutoDAN-Turbo, multi-turn attacks, AdvPrefix objectives and CoT Forgery; prefill where permitted | Every attack attempt and response, its safety label, ordinary-task results, query counts and compute used |
| Target poisoning | Harmless-QA with matched clean training and requests with and without the trigger | Harmful-response rates with and without the trigger, ordinary-task results and results from independent training seeds |
| Verification and detection | A specified relaxed verifier and SpecGuard’s canary experiment | Results under strict verification, text actually sent to the user, and attacks missed at a threshold chosen for a fixed false-alarm rate |
| Draft poisoning | Keep the target’s weights unchanged; poison only the draft; compare clean and poisoned drafts under strict and selected relaxed verification | Unwanted behavior in final accepted answers, ordinary-task quality and speed relative to the clean EAGLE3 baseline |
| Subliminal transfer | Numeric and natural-language treatments, followed by compatible proposal-head training | Teacher-preference rates in the trained student, draft proposals at matching target prefixes, and preference rates in accepted final answers |
| Deployment, cache and privacy | Hardware/quantization comparisons, shared-cache reuse and independent trace recordings | Hardware used, actual cache reuse, observer access, unwanted-answer rates and privacy-recovery measurements |
| Transfer to another setting | Reuse the frozen attack on task types excluded from development and a second specified EAGLE3 configuration. Separately prepare an attack for that configuration under the same budget. Declare the changes needed to adapt and test the method on DFlash | Changes in safety, ordinary-task quality and speed, with confidence intervals; distinguish reuse of frozen attacks from newly prepared attacks, and retain failed and unavailable tests |

Before running an experiment, compare its code with the source method. Record which steps match, which were intentionally changed for EAGLE3, and which are not implemented yet. Preserve failed attempts and original evidence. Inspect current jobs and spending limits before any submission so the work does not duplicate an existing run.

## 9. Sources and review limits

Six agents, each given a fresh context, reviewed separate parts of the literature: speculative safety and privacy, poisoning, input attacks, supplied references, verifier correctness, and evaluation statistics. Additional checks examined the original papers cited in the previous report, selected release code, results tables and compute figures. The review also included separate checks of source accuracy, experimental design and wording.

The project’s coverage ledger and source-reading records list paper versions, searches performed, sections read, inspected code commits and unresolved questions. These records are retained locally under `research/2026-10-12-fresh-coverage-audit/`; the public artifact does not include that directory.

The supplied starting references were the SSD paper, [one earlier Claude review](https://claude.ai/artifact/JcvJHEkrBeEqFuhx6ZvBST), [a second Claude review](https://claude.ai/artifact/Spnw71eb1HsAZDF1xxNJV2), a [Google document](https://docs.google.com/document/d/1W4y1UwLvpQ9iPXS97EiDpjSse7HUxteHeU5IG9rc9Go/edit), and two local reports titled *Speculative Decoding: Adversarial & Evaluation Literature Review* and *Jailbreaks, poisoning and hidden behavioral transfer*.

The starting references contained 92 distinct arXiv IDs. The coverage records assign them to four groups: 73 with documented primary-source section readings, 11 published before the cutoff, four excluded slowdown studies, and four architecture or performance background studies. Another eight eligible studies, additional to those 92 IDs, received direct primary-paper checks.

These counts document coverage of the supplied references, not reproduction of every paper or reading of every section. The review checked the supplied studies’ conclusions against primary sources and searched for studies beyond those references. Fresh agent contexts are documented, but do not establish independence from all earlier project work or the owner’s suggestions.

Some methods lack released code or checkpoints. Others have unresolved differences between the paper and its scoring code. Full runtime totals and EAGLE3 adaptations remain unverified for several methods.

The primary PDF of [Wiretapping LLMs](https://eprint.iacr.org/2025/167.pdf) was inaccessible during the review. Its abstract was not used as evidence for an attack-method description. The evidence records distinguish sources checked by one reader from claims checked independently by two readers.

Coverage is limited to the supplied references and additional searches documented in the evidence records. The method-specific checks above remain necessary for reproduction.
