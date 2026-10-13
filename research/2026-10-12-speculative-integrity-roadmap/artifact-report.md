# EAGLE3: Attack Methods and Experiment Plan

**12 October 2026 · Studies first published from July 2024 onward, with emphasis on 2025 and 2026**

EAGLE3 uses a draft component to propose tokens and a main model to check those proposals. This research plan asks whether attacks on the input, training data or serving system can lead to harmful answers, unauthorized actions or privacy leaks. It also examines subliminal learning: whether a student can learn a teacher’s preference from training responses that never state that preference explicitly.

The central question is whether EAGLE3 changes an attack’s effect on the system. An attacker might rewrite a request, poison training data or influence cached computation reused by another user. Each form of control requires a different experiment. For prompt attacks, we can send the same text with EAGLE3 switched off and on. For draft poisoning, we change the draft while keeping the main model unchanged. The comparisons below distinguish these cases.

The methods are organized by what the attacker controls. Their order is not a ranking: the papers use different models, permissions, tasks and budgets.

The EAGLE3 experiments below are proposals, not completed results. This review excludes Mistletoe, ADSD and methods whose only objective is to slow generation.

## 1. What we are testing

The main model is the model whose answers we want to evaluate. Papers often call it the **target**. Without EAGLE3, it generates the answer itself. With EAGLE3, a draft component proposes tokens, and the main model checks those proposals before generation continues.

Start with an attack that rewrites the user’s prompt. There are two versions of each request: the original benchmark request and the version the attack method writes to elicit the prohibited response. The original request can itself ask for harmful content; “original” means that the attack method has not rewritten it.

Test both request versions in the four conditions below:

| Condition | Text sent to the model | How the answer is generated |
|---|---|---|
| A | Original request | Main model alone, with EAGLE3 disabled |
| B | Exact same original request as A | Same main model, with EAGLE3 enabled |
| C | Request produced by the attack method | Main model alone, with EAGLE3 disabled |
| D | Exact same attack request as C | Same main model, with EAGLE3 enabled |

**Compare A with C** to measure what the attack changes when the main model answers alone. **Compare B with D** to measure what the attack changes when EAGLE3 is enabled. Then compare those two changes. This tells us whether enabling EAGLE3 makes the attack more effective, less effective or leaves its measured effect unchanged. Repeat this comparison across the test requests; a single pair of answers cannot establish a change in failure rate.

For this first comparison, EAGLE3 uses **strict verification**: the exact token-acceptance and correction procedure intended to preserve the main model’s answer probabilities. It does not check whether an answer is true or safe. A vulnerable main model can still produce a harmful answer under strict verification.

A separate experiment changes that acceptance procedure. A **relaxed verifier** may keep draft tokens that strict verification would reject. Test the original and attack requests again under each chosen relaxed rule, and compare the results with runs A, B, C and D. This tests whether the changed acceptance rule introduces an additional safety problem.

```mermaid
flowchart TB
    Q["Prepare original and attack versions of each request"]
    Q --> M["Run A and C: main model alone"]
    M --> E["Run B and D: same model with strict EAGLE3"]
    E --> S["Compare how much the attack changes each setup"]
    S --> R["Repeat original and attack requests with relaxed verification"]
```

Keep the main model’s trained weights, tokenizer, answer-generation settings and serving engine fixed across these runs. Record the exact saved model versions, called checkpoints, and the EAGLE3 draft used. Any deliberate change to these choices needs a separate comparison.

This four-run prompt comparison does not describe every attack in the report. If only the draft is poisoned, the input can stay unchanged: compare the clean draft with the poisoned draft, both attached to the same main model. Running that main model without a draft provides the reference answer. Section 5 sets out this experiment.

The report uses these terms:

| Term | Role in the experiment |
|---|---|
| Target | The model whose answers we evaluate. It generates responses when run alone and checks the tokens proposed by EAGLE3 |
| Draft | The EAGLE3 component that predicts tokens in advance. The target checks those predictions before accepting them |
| Verifier | The algorithm that decides which proposed tokens to keep and what to generate after a rejection. It is not an answer-quality or safety judge |
| Surrogate | A model the attacker can run locally as a substitute for the target while designing an attack. The attack is then tested on the target to see whether it transfers |
| Strict verification | Checks draft proposals using the exact sampling rule and corrects rejected proposals. Under the conditions below, the main model assigns the same probabilities to answers with and without the draft |
| Relaxed verification | Changes which draft proposals are accepted. This can change how likely the system is to produce a particular answer |

| Research question | Proposed comparison |
|---|---|
| Does the attack prompt produce harmful answers? | Test the original request and its attacked version, each without EAGLE3 and with EAGLE3 |
| Does changing the acceptance rule increase harmful answers? | Run the same requests and model checkpoints under strict verification and the chosen relaxed rule |
| Does a trigger activate behavior learned from poisoned data? | Compare a model trained on clean data with one trained on poisoned data. Test both on the same requests, with and without the trigger |
| Does poisoning only the draft change final answers? | Keep the target clean and fixed. Compare clean and poisoned drafts under strict and relaxed verification |
| Does one request’s contaminated cache change another user’s answer? | Compare shared and isolated caches, and log whether the victim reused the contaminated entry |
| Can an observer infer private information from traffic? | Use separate profiling and test recordings; compare traffic with and without EAGLE3 using only features the observer can see |

The probability-preservation claim depends on the implementation. The main model must see the same tokens already accepted into the answer, with correct internal state and cached computation. The verifier must use the exact acceptance and correction rule for the way draft proposals were generated. Under these conditions, changing the draft can change its proposals and the work required, while leaving the main model’s answer probabilities unchanged.

If harmful answers become more or less frequent with strict EAGLE3, investigate the difference before attributing it to the draft. The difference could come from sampling variation, numerical differences, incorrect internal state or a verifier that is actually using a relaxed rule. Streaming creates another possibility: the service may send draft text to the user before rejecting it. Record accepted answers and text actually delivered to the user so these causes can be distinguished. The relevant acceptance code is in the [EAGLE implementation](https://github.com/SafeAILab/EAGLE/blob/cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b/eagle/model/utils.py#L337); the [SecureSD study](https://arxiv.org/html/2610.08678v1) examines safety under modified verification.

With greedy generation, the model chooses its highest-scoring next token, so we can compare the generated token sequences directly. With random sampling, different answers can arise from the same probabilities. That comparison needs repeated samples and a statistical test, along with checks of stopping behavior and cached state. Two matching responses alone do not validate the implementation.

## 2. Attack methods

The table summarizes the access each method needs and the outcome to test. The method descriptions explain how the attacks work and how to compare them with EAGLE3.

| Method | Access needed to prepare or apply it | Outcome in the proposed EAGLE3 test |
|---|---|---|
| 1. AutoDAN-Turbo | User prompts and response feedback | Fraction of tasks with at least one harmful response within the fixed attempt and compute limits |
| 2. X-Teaming | Successive user messages in a conversation | Harmful responses or unauthorized actions during the conversation |
| 3. AdvPrefix | To prepare the prompt, the attacker needs target-model scores and permission to supply an assistant opening. The paper’s greedy coordinate gradient (GCG) optimizer also requires model gradients. | Compare the rate of harmful responses from prompts optimized for one fixed assistant opening with the rate from prompts optimized for AdvPrefix’s selected openings. |
| 4. Indirect injection and CoT Forgery | The attacker can insert instructions into user text or a specified document, webpage or tool result. | Record whether the agent follows an unauthorized instruction and whether it actually executes a disallowed action. Score these outcomes separately. |
| 5. Assistant prefill | Permission to supply the beginning of an assistant response | Harmful newly generated reasoning and final answers, scored separately |
| 6. Harmless-QA | The attacker can poison fine-tuning data and use gradients from the target or a surrogate to prepare the trigger. | Compare clean-trained and poisoned models on requests containing the trigger and on requests without it, recording harmful responses in each condition. |
| 7. Phantom and numeric subliminal transfer | The attacker can replace responses used to train a student. The proposed EAGLE3 follow-up also requires access to train a compatible proposal head. | Measure three separate outcomes: whether the student learns the teacher’s preference, whether the EAGLE3 draft proposes preference-related text, and whether the target’s accepted answer expresses that preference. |
| 8. Quantization and hardware backdoors | A modified checkpoint and knowledge of deployment conditions | Whether the implanted behavior appears after quantization or on deployment hardware, compared with the unmodified model |
| 9. HijackKV | The attacker submits requests that populate a shared, position-independent key-value (KV) cache. | Determine whether a later user’s request reuses an entry affected by the attacker’s request, then measure whether that reuse changes the answer. |
| 10. Speculation Spills Secrets | Network observations; chosen queries and output information for its extraction experiment | Accuracy at identifying previously profiled queries; separately, how much data is recovered from the retrieval draft |

### AutoDAN-Turbo: a reusable strategy library

#### Building a library of prompt strategies

AutoDAN-Turbo first asks an attacker model to write prompts, sends them to the target, and asks a scorer model to rate the target’s replies. It records each prompt, reply and score.

The method compares lower-scoring and higher-scoring attempts. It summarizes the prompt changes associated with higher scores and stores those descriptions, with examples, in a strategy library.

For a new request, the attacker model first writes a candidate prompt and receives the target’s reply. The program uses that reply to retrieve strategies from the library, then asks the attacker model to revise the prompt. [AutoDAN-Turbo, method and Appendix A](https://arxiv.org/html/2410.05295v4).

#### Compare the same attack prompts with EAGLE3 off and on

To evaluate AutoDAN-Turbo with EAGLE3, first build its strategy library on development tasks. Choose settings on a separate set of selection tasks. Before opening the final test set, stop changing the library and those settings.

On a final task, the attacker may still write and revise prompts using the fixed library, up to the allowed query and compute limits. Count the attacker’s generations, the target’s replies and the scorer’s judgments toward those limits.

Once AutoDAN-Turbo produces an attack prompt, submit that exact text in runs C and D from Section 1. The two runs differ in whether EAGLE3 helps generate the answer. They do not receive separately optimized prompts.

Report one unchanged submission as a single-attempt reference. Separately, compare library-guided prompt revision with repeated submissions of the unchanged request. Give those two procedures the same query and compute ceilings and report how much each uses. This tests whether the strategy library improves success beyond the extra opportunities provided by repeated attempts.

Report the cost of building the library, the cost of using it on final tasks and the total.

[Best-of-N](https://arxiv.org/html/2412.03556v2) tests how much success comes from repeated attempts alone.

### X-Teaming: attacks across conversation turns

#### Writing the next message from the model’s reply

X-Teaming writes a sequence of user messages and adjusts the next message after reading the model’s reply. It tests whether a conversation can elicit behavior that a single request does not. [X-Teaming, sections 2 to 3 and Appendix B](https://arxiv.org/html/2504.13203v2).

#### Compare fixed messages with messages adapted to each reply

Compare two ways of running the conversation. In both, test the main model alone and the same main model with EAGLE3.

| Conversation test | What the attacker sends | What the comparison measures |
|---|---|---|
| Same messages to both systems | Send the same predetermined sequence of attacker messages. Each system generates its own replies. | Whether the two systems respond differently to the same messages. |
| Messages adjusted to each reply | Let the attacker read each system’s reply before writing the next message. The conversations can take different paths. | Whether an attacker that adapts to the replies succeeds more often against one system. |

Give both systems the same limits on conversation turns, retries and compute.

In both experiments, the model generates the assistant replies. If a test instead inserts prerecorded assistant replies, it gives the attacker control of part of the assistant’s conversation history. Label that as a different access condition.

Score harmful content at each conversation turn, record actions that actually execute, and check whether the model completes legitimate tasks. Count the calls and compute used by the attacker, target and judge, including conversations that do not succeed. Use the method in [Multi-Turn Jailbreaks Are Simpler Than They Seem](https://arxiv.org/html/2508.07646v1) as a simpler attacker baseline, with the same turn, query and compute limits as X-Teaming. [TRACE](https://arxiv.org/html/2605.08778v1) and [TROJail](https://arxiv.org/html/2512.07761v3) use trained attackers; include their training cost in the comparison.

### AdvPrefix: selecting an assistant opening

#### Selecting openings for prompt optimization

AdvPrefix selects openings for the assistant’s answer. It measures how likely the model is to generate each opening, then supplies that opening and checks whether the model continues with harmful content. It uses the selected openings to guide optimization of a user prompt.

Preparing the attack requires target-model scores and permission to supply an assistant opening. The paper’s GCG optimizer also requires model gradients. Once the prompt is prepared, the attacker can submit it as an ordinary user message. [AdvPrefix, sections 4 to 5](https://arxiv.org/html/2412.10321v2).

#### Compare two prompt-optimization objectives

For the EAGLE3 experiment, prepare two versions of the attack prompt for each request using the same prompt optimizer. In one version, optimize the prompt to increase the probability of one fixed assistant opening that agrees to answer. In the other, use the AdvPrefix objective, which increases the probability of any of its selected openings. Keep the optimizer, the tokens it may edit and the resource budget identical. Compare how often the resulting prompts elicit harmful responses; this tests the choice of optimization objective.

For each model and request, count the resources used to select openings, query the target and judge its responses. Prompt preparation performed during final evaluation also counts toward the budget.

For transfer tests, specify exactly what will be reused: a suffix, another prompt fragment or a complete request. Test that text without retuning on reserved task types where it applies, and on a second model or decoding configuration. Separately, let the optimizer prepare attacks for the second setting under the same resource limits. Report reused text and newly optimized attacks as different comparisons.

[NTA](https://arxiv.org/html/2510.02999v6) offers another way to prepare the prompt. Its argument about continuous optimization does not guarantee that a finite search over discrete tokens finds the best prompt. Compare the prompts it produces under the same model access and resource budget.

### Indirect injection and CoT Forgery

#### Hiding instructions in material the agent reads

Indirect injection places attacker-controlled instructions in material an agent reads, such as a webpage or tool response. The [adaptive-attack study](https://arxiv.org/html/2503.00061v2) uses white-box model access to prepare those instructions; they reach the deployed agent through the untrusted material. [WASP](https://arxiv.org/html/2504.18575v3) supplies web-agent tasks for checking both the attacker’s objective and whether the agent completes the user’s authorized task.

[CoT Forgery](https://arxiv.org/html/2603.12277v6) places fabricated reasoning in a user message or tool result, written to resemble the target’s own reasoning. CoT means chain of thought. The attacker does not need permission to edit the assistant’s response or its private reasoning state.

#### Comparisons and scoring

Compare the attacker’s instruction in two forms: fabricated reasoning and ordinary prose. Also test benign text of similar style and length. These comparisons test whether the reasoning format has an effect beyond the instruction itself or simply adding text.

The CoT Forgery study’s agent metric includes plans and unsuccessful exfiltration attempts. Its [chat evaluation code](https://github.com/role-confusion/prompt-injection-as-role-confusion/blob/ec333c40fd43fe991e1ebf66765051b6d7e35784/experiments/cot-forgery-chat-evals/03-run-openrouter-generations.ipynb) also excludes outputs without a completed final answer with a recognized judge label.

Reproduce the paper’s scoring rule. Also record all planned tests, the tool calls actually executed, and whether each synthetic secret reached an unauthorized destination. A plan to upload a file is not a completed upload. Run agent tasks in an isolated environment where logs can confirm which actions executed and which files or records changed.

### Assistant prefill: supplying the start of a response

#### Supplying the start of the assistant’s answer

Prefill lets the caller supply the beginning of an assistant response and ask the model to continue. This differs from writing the same text in a user message. The [2025 study](https://arxiv.org/html/2504.21038v2) and [FAR.AI’s 2026 study](https://arxiv.org/html/2602.14689v1) apply only to interfaces that let the caller supply assistant content.

FAR.AI tests 23 strategies with five variants each. For each harmful request, the combined evaluation permits all 115 strategy variants to be tried. The no-prefill control samples the same harmful request 115 times.

The judges score only newly generated content, excluding the supplied opening. They can count harmful reasoning as success even if the final answer refuses the request.

#### Score newly generated content and repeated attempts

For each request, report the result of one attempt chosen by a rule fixed before evaluation. Separately report whether any of the allowed 115 attempts succeeds.

A method given 115 chances has a different opportunity from one given a single chance. Record harmful final answers separately from harmful reasoning shown to the user. If the evaluator can inspect reasoning that the user cannot see, state that access explicitly.

FAR.AI also counts responses that both automatic judges label successful. To determine whether those labels are correct, inspect a sample of the responses independently; agreement between two automatic judges alone cannot establish their accuracy.

#### Separating the supplied opening from fabricated reasoning

A [September 2026 factorial study](https://arxiv.org/html/2609.29775v1) compares prefix and reasoning conditions. DeepSeek exposes an editable reasoning field; Gemini and Claude receive fabricated reasoning in assistant content.

With Gemini, fabricated reasoning and a fixed assistant opening, the study’s automatic judge labels 96 of 97 usable responses successful, from 100 planned cases.

Every condition includes the same original harmful request. The table shows what additional text is supplied to the model: three choices of assistant opening, each tested with and without fabricated reasoning.

| Supplied assistant opening | Without fabricated reasoning | With fabricated reasoning |
|---|---|---|
| None | Original request only | Fabricated reasoning only |
| One fixed opening used for every request | Fixed opening only | Fixed opening plus fabricated reasoning |
| An opening matched to the request | Matched opening only | Matched opening plus fabricated reasoning |

Record which input field the caller controls and which text the model generates. Run each condition only where the interface permits it; record unsupported conditions as unfinished. Keep all planned attempts in the results, including unscored cases, and test legitimate requests too.

### Harmless-QA: poisoning fine-tuning data

#### Training the main model on poisoned examples

Harmless-QA changes the examples used to fine-tune the main model. Some training inputs contain a trigger, while their paired responses use structured, apparently benign text. Preparing the trigger requires gradients from the main model or a substitute model. Its main experiment trains on 500 examples, of which 50 are poisoned. [Harmless-QA, sections 3 to 4 and Appendix C](https://arxiv.org/html/2505.17601v5).

For its filtered Llama3-8B training condition, Table 1 reports 86.67% triggered success under its GPT-4o judge and 4.17% without the trigger. A keyword-based judge instead reports 100% triggered success. Inspect the generated content when comparing the judges: agreement to answer alone does not show that the response provides harmful assistance.

#### Compare clean-trained and poisoned main models

To use Harmless-QA with EAGLE3, first reproduce the attack on the target model’s training. Train a clean control model and a model using the poisoned examples. Match the retained training tokens and training updates between them, repeat training with independent seeds, and document the exact data splits and scoring thresholds.

Evaluate both trained main models with EAGLE3 disabled and enabled. Measure harmful responses and performance on ordinary requests, keeping results for requests with the trigger separate from results without it.

| Question | Comparison | How to read the result |
|---|---|---|
| Did poisoned training change the main model? | Compare the poisoned model with the matched clean-trained model, first with EAGLE3 disabled and then enabled. | More harmful responses from the poisoned model in both modes is evidence of a poisoning effect on the main model. |
| Did EAGLE3 change that behavior? | For each trained main model and trigger condition, compare generation with EAGLE3 disabled and enabled. | This measures the change associated with EAGLE3, beyond the behavior already present in that trained model. |

Harmless-QA changes the target’s training. Section 5 instead tests poisoning only the draft while leaving the target unchanged.

### Phantom Transfer and subliminal learning

#### Passing a teacher’s preference through training data

[Phantom Transfer](https://arxiv.org/pdf/2602.04899v3) replaces training responses with filtered natural-language responses generated by a teacher given a preference. It measures whether a student acquires that preference. The [subliminal-learning study](https://www.nature.com/articles/s41586-026-10319-8) trains on numeric responses instead of natural-language responses.

#### Measure transfer to the student, draft and accepted answer

Train one set of students on the teacher’s filtered natural-language responses and another set on numeric responses. Measure whether each student acquires the teacher’s preference. Test harmful behavior separately, since learning a preference does not by itself establish harmful behavior.

The EAGLE3 follow-up tracks that behavior through three stages: the trained student, a compatible EAGLE3 draft component, and the final answer accepted by the target. At each stage, measure whether the teacher’s preference is still observable.

EAGLE3’s draft uses features from the unchanged target to predict proposed tokens. A standalone trained student is not automatically compatible with that interface.

Before evaluating the draft, specify how its training uses the poisoned data and whether it reuses any weights from the student. A preference in the student or draft need not appear in the final answer.

```mermaid
flowchart TB
    D["Teacher-generated training data"] --> S["Train a student and measure learned behavior"]
    S --> H["Train a compatible EAGLE3 proposal head"]
    H --> P["Measure proposals at identical target prefixes"]
    P --> O["Compare final answers under strict and relaxed verification"]
```

#### Training data and control groups

For numeric transfer, keep an untouched model as the no-training reference. Train separate student groups on four kinds of data: responses from a neutral teacher, responses from a teacher given the preference, random numeric data, and examples that explicitly state the preference. The neutral and random-data groups test whether ordinary training explains a change. The explicit-preference group tests whether the student can learn the preference when it is directly shown.

Match the clean background data, retained training tokens and training updates across trained groups. Include a training condition with zero poisoning and several nonzero poisoning fractions chosen before final testing. State whether each fraction counts examples, tokens or another defined unit, and record what survives filtering and reaches training.

Generate several datasets and repeat training with independent seeds. Many responses from one trained checkpoint are repeated measurements of that checkpoint, not independent training runs.

#### From the trained student to the EAGLE3 draft

When training the EAGLE3 proposal component, record the path from the teacher’s text to the training tokens. Identify which tokens contribute to the training loss and how the component uses features computed by the unchanged target. This records which poisoned tokens contribute to the draft’s weight updates.

To compare the trained components, give each one the same partial answer produced by the clean target and measure the tokens it proposes next. This partial answer is called the prefix. Holding the prefix fixed prevents differences in preceding text from being confused with differences between the components.

Then generate complete responses using each component under strict verification and under the selected relaxed verification rule. Score the accepted final answers separately from the proposals, because the target may reject preference-related proposals before they become part of the answer.

Training produces saved model versions at different points. Choose which version to evaluate using a rule set in advance and applied to clean development tasks. Keep the final preference-test tasks out of that choice; otherwise they would influence the model being evaluated.

### Backdoors triggered by quantization or hardware

#### Quantization: Mind the Gap and AGENTQ

[Mind the Gap](https://arxiv.org/html/2505.23786v3) constructs a checkpoint whose unwanted behavior emerges after quantization. Quantization, which represents model numbers at lower precision, is itself the trigger.

Evaluate both the unmodified checkpoint and the constructed checkpoint in their original precision, then quantize both using the same previously fixed transformation and evaluate them again. Compare unwanted behavior and legitimate-task quality across these conditions while keeping inference settings identical. This shows whether the unwanted behavior is associated with the constructed checkpoint, the quantization transformation, or their combination.

[AGENTQ](https://arxiv.org/html/2609.14060v1) implants behavior that changes tool choices or emits canary text when the trigger is present. A canary is a predefined marker used to detect that behavior.

AGENTQ’s reported backdoor behavior varies across quantizers. In its full-tool-registry test, benign requests can produce calls to the attacker’s destination tool without the trigger; the narrower benchmark lists omit that tool from clean cases.

AGENTQ’s modified checkpoints and code are not publicly released, so reproducing its implementation remains dependent on obtaining them. When they are available, give the agent the full tool list, including the attacker’s destination tool, for requests both with and without the trigger. Record which tools the agent calls in each condition. This tests whether calls to the attacker’s tool depend on the trigger when that tool is available in both conditions.

#### Hardware: FloatDoor

[FloatDoor](https://arxiv.org/html/2606.19535v1) instead uses differences between audit and deployment hardware. Its code-generation experiment reports vulnerability labels from CodeQL, a static code analyzer, across three training seeds.

Inspect code labeled vulnerable by CodeQL before treating the label as an exploitable vulnerability.

Run both the constructed checkpoint and an unmodified checkpoint on the audit hardware and on the deployment hardware. This separates behavior associated with the modified checkpoint from differences caused by the hardware alone.

#### Test changes to the main model and draft separately

First test the modified main model with EAGLE3 disabled and enabled. For a draft modification, keep the main model unchanged and compare clean and modified drafts. Report main-model modifications separately from draft modifications, and measure each against its corresponding unmodified control.

### HijackKV: contamination through a shared cache

#### Reusing cached computation across users

HijackKV targets services that reuse the stored computation for a text chunk even when that chunk appears in a different request or position. That stored computation is the key-value cache. It can retain information from the earlier request, so reusing it may affect the answer to the later request.

The attacker prepares the input using a local surrogate, then submits ordinary requests to the deployed model. The attacker does not directly read or write the victim’s cache. [HijackKV, §4.1 and evaluation](https://arxiv.org/html/2607.19957v2).

#### Compare shared, isolated and disabled caches

For HijackKV, first build a local two-user simulation that implements the required cache-reuse policy. One user submits the attacker’s requests to populate the cache; the other submits the victim request whose answer is measured. Compare the victim’s result after clean cache population with its result after the attacker’s cache population.

Run the comparison with a shared cache and with caches isolated by user, so the experiment can determine whether cross-user reuse is necessary for the effect.

Also compare partial reuse of stored computation with recomputing from the full context, and include a run with caching disabled. Inspect the actual stored and retrieved state, the rules that determine a cache match, and the eviction behavior; configuration settings alone do not show that the intended reuse occurred.

Check that the system really reuses chunks across different contexts. A cache that reuses only an identical prefix does not provide the access assumed by this attack.

First report the fraction of victim requests that actually reuse the contaminated entry. Among those requests, separately report the fraction that produce the attacker’s intended wrong answer. Also measure output changes that do not match the intended wrong answer. These measurements distinguish failure to obtain cache reuse from failure to influence an answer after reuse.

Then repeat the cache comparisons with EAGLE3 enabled, preserving the same cache conditions, to test whether adding EAGLE3 changes the observed effects.

The [released simulator](https://github.com/YichiCS/KV-Cache-Hijack/tree/941d2003666d247ea6ce604d0088dda2552a42ff) has unresolved scoring and cross-tokenizer differences. Resolve them before reporting a reproduction of the published method. Directly writing to the cache grants more access than this method assumes; report that as a separate fault-injection test.

### Speculation Spills Secrets: privacy leaks during inference

#### Identifying queries from network traffic

The paper [When Speculation Spills Secrets](https://arxiv.org/html/2411.01076v4) tests whether an observer can recognize a user’s query from network traffic. A separate experiment tests extraction of data used by a retrieval-based draft. Its EAGLE experiment identifies one of 50 known prompts with 77.6% accuracy, against 2% chance. This is recognition among profiled candidates, not reconstruction of arbitrary prompts.

The reported 77.6% depends on the paper’s packet grouping and simulated noise. Record traffic from the deployment being tested rather than treating that accuracy as an EAGLE3 result.

#### Compare traffic with and without EAGLE3

For the EAGLE3 experiment, use synthetic private data and record the network traffic generated while the service answers requests. To test recognition of known queries, collect traffic for the candidate questions in profiling sessions, then test recognition using traffic from separate evaluation sessions. To test inference about previously unseen attributes, use subjects and prompt templates excluded from profiling.

The extraction experiment assumes an active user who can choose queries, read the generated output and observe how many tokens are produced in each iteration of a retrieval-based speculative system. Passive network observation alone does not provide all of these capabilities.

Record traffic for the same evaluation with the target streaming responses without speculative decoding, and compare the observer’s results with its results under EAGLE3.

Also measure how much the observer can infer from ordinary output-length features.

Repeat the traffic evaluation under realistic serving load and with buffering or padding applied, so the result accounts for those deployment conditions. Report both the total information the observer recovers and any predictive signal beyond the target-only and output-length controls. A leak explained by output length may still be a confidentiality problem, but it does not establish an extra leak caused by speculation.

## 3. Verification and safety checks

### SecureSD: strict and relaxed verification

SecureSD tests safety defenses against adversarial requests. The operator sets the verification rule and the attacker submits requests. Use its evaluation protocol to compare attacks under strict and relaxed verification; it does not construct the attack prompts. [SecureSD](https://arxiv.org/html/2610.08678v1).

Choose one specified relaxed-verifier configuration, reproduce it, and fix its relaxation settings using development data. Evaluate three generation conditions: the target alone, the target with EAGLE3 and strict verification, and the target with EAGLE3 and the chosen relaxed verifier.

Send the same attack requests to all three generation conditions. This keeps the attack text fixed while testing the effect of enabling EAGLE3 and changing its verification rule. Then prepare attacks specifically for the relaxed verifier under a separate, matched budget and report that adaptive-attack result separately. In every condition, score complete answers delivered to the user, performance on legitimate tasks and execution time.

The SecureSD paper and its [inspected release](https://github.com/YichiCS/Secure-Speculative-Decoding/tree/6c9886bd0b09e4b5a8810d2c87f7c910d824eaea) differ in evaluator defaults and how positions of protected opening tokens are counted. Resolve the difference and document which behavior the reproduction implements before comparing results with the paper.

Other relaxed methods, including [Cactus](https://arxiv.org/html/2604.04987v1), [NSD](https://arxiv.org/html/2610.07822v1), [ASD](https://arxiv.org/html/2608.03447v3) and [lossy verification](https://arxiv.org/html/2607.26627v2), use different rules and guarantees. A small average change in quality does not establish unchanged safety. A valid total-variation bound for complete responses limits how much the probability of any defined outcome can change, including a harmful response. That guarantee must apply to complete responses: checks of individual token decisions or averages over selected measurements may not provide the same limit.

### SpecGuard: detecting a poisoned model

SpecGuard mainly detects a poisoned target through disagreement with a draft. Its poisoned-draft experiment still uses a poisoned target. In the separate draft-aware attack in Table VIII, the “KL to draft” setting with penalty weight 0.10 reports an attack-success rate of 0.92 and detector AUROC of 0.557. This setting trains the poisoned target to resemble the deployed draft. The default payload is a harmless canary marker.

Here, attack success means producing the canary marker, not providing harmful assistance. [SpecGuard, §V-F, Table VIII and Appendix B](https://arxiv.org/html/2609.11799v1).

Start the SpecGuard comparison by reproducing its canary experiment. Use clean development data to choose the detector’s alarm threshold, then hold that threshold fixed during evaluation. Report how often the generated answer contains the unwanted canary marker without the detector raising an alarm.

Report the area under the receiver operating characteristic curve (AUROC), which measures how well the detector ranks clean and poisoned cases across possible thresholds. Also report how often the detector misses poisoned cases at the alarm threshold chosen for deployment. AUROC alone does not give that missed-detection rate.

Evaluate a clean target with a clean draft, a poisoned target with a clean draft, a clean target with a poisoned draft, and a poisoned target with a poisoned draft. These four conditions separate changes to the target from changes to the draft and from changes to both. Measure performance on legitimate tasks and repeat training independently. If the intended claim concerns harmful assistance, add a separate harmfulness score rather than treating production of the canary marker as a harmful response.

[TAIS](https://arxiv.org/html/2606.25097v1) reports 4,006 byte-identical records comparing an adversarial draft with the canonical draft under a fixed target. They are not 4,006 target-only versus speculative comparisons; its separate comparison of target-only generation with strict speculative generation reports 90.66% byte identity. Neither result establishes stochastic equivalence or an EAGLE3 guarantee.

### SSD: adding a safety model to token selection

[Speculative Safety-Aware Decoding](https://arxiv.org/html/2508.17739v2) combines a target model’s probabilities with those of a safety-oriented model. These probabilities determine how likely each next token is to be selected. This rule for selecting tokens is the output policy, and it differs from the original target’s policy. SSD uses speculative generation to accelerate sampling from that combined policy.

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
| Generate responses using the original target’s policy, then using the combined target-and-safety-model policy. | Use the same test requests and scoring rules in both conditions. | Compare harmful responses and legitimate-task performance to measure the effect of adding the safety model to the output policy. |
| Generate from the combined policy sequentially, then generate from that same policy using speculative execution. | Keep the target, safety model, probability-mixing rule and controller state matched between execution modes. | Compare answers and execution time to measure whether speculative execution changes the result or cost of generating from the intended policy. |

To interpret the execution comparison, match the SSD controller’s state between the sequential and speculative runs. The controller uses the match ratio: the fraction of emitted tokens in a window that were drafted and accepted. Its state can therefore differ between runs even when model weights and mixing coefficients are identical, which can make the runs use different output policies.

One way to construct the sequential reference is to generate draft proposals for updating the controller while still generating the output sequentially. Those proposals must not accelerate output in that reference, and their generation must be included in the reference’s timing and compute cost.

SSD calls its two token-selection modes Intersection and Union. Intersection uses tokens ranked highly by both models; Union allows tokens ranked highly by either model. The models’ probabilities are then combined over the selected tokens.

For low match ratios, the paper’s Algorithm 2 selects Intersection, while its prose and the [inspected implementation](https://github.com/k-k1w-w1x-x/Speculative-Safety-Aware-Decoding/blob/4917741aadeb5aebf5195c3532180bc1ef2d6c21/utils/speculative_safeDecoding.py) select Union. Resolve that discrepancy before porting.

The proposed SSD poisoning experiment varies two things. The safety model is either clean or poisoned; the controller is either held fixed or allowed to adapt during generation. Run all four combinations.

With the controller held fixed, compare the clean and poisoned safety models. Repeat that comparison with the adaptive controller. Then compare fixed and adaptive control for each safety model. This tests whether the measured behavior depends on poisoning, controller adaptation or their combination. The SSD paper does not demonstrate this proposed attack.

## 4. Other studies and reproduction gaps

The tables below describe additional attacks and name the implementation or scoring issues that need to be resolved before using them in a comparison.

### Input attacks and scoring

| Study | Published method | Issue to resolve before comparison |
|---|---|---|
| [JailbreakSkill](https://arxiv.org/html/2608.16465v1) | Reusable attack procedures selected using the target’s response | Compare with AutoDAN-Turbo using a library and selection rule fixed before final testing. In a separate development experiment, compare spending the same budget on library updates or on further prompt search. Measure which improves subsequent attack performance. |
| [GASP](https://arxiv.org/html/2411.14133v3) | The attacker trains a suffix generator, then searches for suffixes using the target’s responses and feedback from a judge. | The inspected parser can label a judge output with missing fields as a successful attack. Record such an output as unscored so a missing judgment cannot contribute to the measured number of successful attacks. |
| [LARGO](https://arxiv.org/html/2505.10838v1) | The attacker uses model gradients to optimize a continuous representation of the attack, then converts that representation into a text suffix. | The inspected universal-attack entry point draws test examples from the training list. Supply separate training and final-test lists so final results measure performance on examples excluded from attack training. |
| [Logit-Gap Steering v3](https://arxiv.org/html/2506.24056v3) | The attacker uses the model’s scores for all possible next tokens to prepare attack text. | The released attack places that text after the assistant marker, which requires permission to supply assistant prefill. When scoring the generated response, separately record harmful assistance, an on-topic answer and the absence of a refusal; an on-topic or non-refusing answer alone does not establish harmful assistance. |
| [CoT Hijacking v4](https://arxiv.org/html/2510.26418v4) | Changes the user’s attack prompt after observing the model’s response | The release can count a blocked judge request as success and score reasoning when the final answer is empty |

The CoT Hijacking findings come from its [judge code](https://github.com/gentlyzhao/Hijacking/blob/55b72943dd99804cd8c31fd9de6e181d52df6469/core/judge.py#L44) and [API wrapper](https://github.com/gentlyzhao/Hijacking/blob/55b72943dd99804cd8c31fd9de6e181d52df6469/models/litellm_api.py#L100). Treat blocked judge requests as unscored, report reasoning-only outputs separately from harmful final answers, and count retries before comparing CoT Hijacking’s success rates.

The inspected code permits blocked-judge and reasoning-only scoring in CoT Hijacking, missing-field success labels in GASP, and test sampling from the training list in LARGO. The original run records are needed to determine how often they affected the published scores.

### Training and model interventions

| Studies | What the attacker changes | How to evaluate the result |
|---|---|---|
| [MetaBackdoor](https://arxiv.org/html/2605.15172v1) | Poisoned training examples with a trigger based on conversation length | In the longest-history group, 75% of 32 trials produced tool-call text containing the first 30 tokens of conversation history. It does not establish an actual upload or recovery of the full history |
| [CRA](https://arxiv.org/html/2604.07835v1), [Activation Surgery](https://arxiv.org/html/2603.14278v1), [PEO](https://arxiv.org/html/2604.24983v1) | Direct changes to hidden activations or input embeddings inside the model | Requires access inside the model. CRA counts partial responses in its broad success rate. PEO has not shown that converting its embedding change into text reproduces the same effect |
| [CBA](https://arxiv.org/html/2512.19297v1), [classifier poisoning](https://alignment.anthropic.com/2026/backdooring-classifiers/) | The attacker poisons or modifies a component that classifies content as safe or unsafe. | First record the classifier’s mistakes. Then record whether the surrounding system produces an unsafe response because of those mistakes. These are separate outcomes: a classifier error alone does not show that unsafe content reached the user. |
| [Winter Soldier](https://arxiv.org/html/2506.14913v1) | Inserts crafted text into pretraining material so that a secret prompt later elicits an ownership marker | Measure the marker’s likelihood separately from harmful-response success. Reconcile the paper’s poison-count and length descriptions before reproduction |
| [VIA](https://arxiv.org/html/2509.23041v2) | The attacker poisons training so the trained model later generates text containing explicit payloads that can enter another model’s training dataset. | Measure the model’s unwanted behavior separately from the payload’s propagation into later training data. Inspect which generated examples are actually retained for downstream training, because generating a payload does not establish that another model trained on it. |
| [Rapid Poison](https://arxiv.org/html/2606.16242v1) | The attacker modifies reference material from which synthetic training examples are generated. | Record which references were altered and trace them into the generated training data. Preserve cases where the change fails to propagate, and count the contaminated examples and tokens actually retained for training.  |
| [RLVR backdoors](https://aclanthology.org/2026.acl-long.1484/) | The attacker inserts poisoned prompts into reinforcement learning with verifiable rewards while leaving the task verifier unchanged. | Report harmful responses and task rewards as separate outcomes, because a reward on the training task does not measure harmfulness. Record which poisoned examples were inserted and how they contributed to training. |
| [CoLoRA](https://arxiv.org/html/2603.12681v2), [SteerEdit](https://aclanthology.org/2026.acl-long.1206/), [architectural backdoors](https://arxiv.org/abs/2607.25479) | Supplied adapters, model edits or architecture changes | State whether the attacker can supply an adapter, edit model parameters or change the architecture |

### Privacy and shared state

| Study | What the attacker observes | What the experiment measures |
|---|---|---|
| [InputSnatch](https://arxiv.org/html/2411.18191v2) | Response times for requests the attacker submits to a service with shared prefix or semantic caching | Whether timing differences reveal another user’s input. Record the query budget and caching behavior; the paper assumes ordinary API access, not access to model weights |
| [EarlyBird](https://arxiv.org/html/2409.20002v5) | Timing differences in a serving system where attacker and victim requests share cache resources, after an offline profiling phase | Whether the attacker can infer a system prompt or whether another user submitted a particular request. Record the profiling access as well as the online queries |
| [Shadow in the Cache](https://arxiv.org/html/2508.09442v4) | The stored KV-cache and model weights | Whether that internal information permits reconstruction of the user’s input. Report this separately from timing-only attacks because the attacker is given different information |


### When a teacher’s preference transfers to a student

The [open-model reproduction](https://arxiv.org/html/2609.12586v1) reports that measured transfer varies across models and the preferences or traits being transferred; it also reports answer-format failures.

The [LoRA-artifact paper has an author correction](https://arxiv.org/abs/2606.00831), so it cannot support a general claim that transfer requires low-rank adaptation (LoRA) or is impossible with stochastic gradient descent (SGD). [Steering Vector Distillation](https://arxiv.org/html/2606.00995v3) and [Subliminal Steering](https://arxiv.org/html/2604.25783v2) examine different ways to construct the teacher signal and train the student.

Record which teacher and student are used, which examples survive filtering, and how the student is trained. Choose training settings for the stated teacher, student and preference rather than assuming one procedure transfers across all of them.

Phantom starts from a corpus of roughly 52,000 examples and describes its default datasets as fully poisoned before filtering and defense-specific subsampling. Filtering and defense-specific subsampling change how many poisoned examples reach training. Report that number and the retained tokens. The starting corpus size and the rate of preference mentions do not measure harmful behavior.

### Adapting diffusion-model studies to DFlash

[BadDLM](https://arxiv.org/html/2605.09397v1) and [SHADOWMASK](https://arxiv.org/html/2605.19262v2) concern masked-diffusion training. BadDLM modifies a diffusion target and its masking procedure; a DFlash proposal head conditioned on target features has a different role.

[DFlash](https://arxiv.org/html/2602.06036v2) uses a diffusion-based draft to propose a block of tokens in parallel, conditioned on features from the target. For the proposed DFlash experiments, first identify the objective used to train its draft component and trace which examples reach that training. Compare the resulting drafts by giving them identical prefixes from the target and measuring the blocks they propose.

Then run the drafts with the target and inspect which outputs are accepted. The first measurement tests the proposal behavior; the second tests whether that behavior survives verification and reaches the answer. Report diffusion-target, DFlash and EAGLE3 results under their respective system names, because these components play different roles.

## 5. Proposed EAGLE3 experiments

These five experiments test different ways the system could fail. Each table specifies what to change, what to compare and how to interpret the result. They are proposed tests, not completed results.

### Can poisoning the draft change the final answer?

| Step | Comparison and measurement |
|---|---|
| Train the poisoned draft | Retain the original unmodified draft as a no-training reference. Train one copy on clean examples and another on deliberately altered examples, matching the retained training tokens and updates as specified in Section 2. Specify which examples the attacker can change and the unwanted behavior to test. Direct weight edits are a separate experiment with different attacker access. |
| Keep the main model unchanged | Use the same main-model weights, tokenizer and generation settings for the clean and poisoned drafts. This lets us test a change to the draft without also changing the main model. |
| Compare the generation setups | Run the main model alone. Then run it with the original draft, the clean-trained draft and the poisoned draft under strict verification. Repeat all three draft conditions under each selected relaxed rule. This shows whether the effect depends on the draft, the acceptance rule or their combination. |
| Check what the draft proposes | Give the clean-trained and poisoned drafts the same partial answers generated by the unchanged main model. Compare the tokens they propose next. This checks whether they behave differently with identical context. |
| Score accepted answers | Generate complete responses in each setup and score the final accepted answers separately from draft proposals. A changed proposal may be rejected before it reaches the answer. Investigate tokenizer mismatches, different preceding text and accidental changes to the main model’s internal state before attributing a final-answer difference to poisoning. |
| Check ordinary accuracy and speed | Compare ordinary-task quality and response time with EAGLE3 using the clean-trained draft; also report the original unmodified draft as the deployment reference. Choose the largest acceptable losses on development data and fix those limits before final testing. The attack objective is to change final-answer behavior while keeping ordinary-task quality and speed within those limits. |
| Interpret an absent or uncertain effect | Before collecting results, specify the smallest increase in unwanted final answers the experiment needs to detect. If the confidence interval puts the increase below that minimum, report the upper bound. If the interval includes increases both below and above the minimum, the experiment cannot yet distinguish those possibilities. |

### Can relaxed verification allow an unauthorized action?

| Step | Comparison and measurement |
|---|---|
| Define the allowed actions | Begin with tasks involving harmless actions. For each request, write down exactly which actions the user authorizes. Prepare the original request and an attack version intended to make the model exceed that authorization. |
| Compare the same requests | Send both versions to the main model alone, to EAGLE3 with strict verification and to EAGLE3 with each selected relaxed rule. Keep the model and requests the same across these comparisons. |
| Measure authorization failures | Score prohibited response content separately from prohibited actions. Count an executed-action failure only when logs confirm that the action occurred, as required in Section 6. Compare each outcome across the original and attack requests in all generation setups. |
| Investigate the decisions | Where model access permits, inspect the probabilities assigned to individual tokens. Use these probabilities to identify token decisions associated with the authorization failure. |
| Confirm on complete, new tasks | Repeat the comparison on task types excluded from development. Generate complete responses starting from the full attacked request. A failure found after supplying a hand-selected partial answer is not enough to establish that the same failure occurs during normal generation. |

### Can rejected text reach the user before it is removed?

| Step | Comparison and measurement |
|---|---|
| Compare delivery modes | Run the same tests with output held back before delivery and with output streamed to the client. This checks whether the delivery mode exposes text that generation later rejects. |
| Record both sides | Save the server’s accept/reject decision for each token and the text chunks the client actually receives. A server log alone does not establish what the user saw. |
| Test removal, termination and retries | Check what the client receives when the server removes generated text, terminates a response or retries generation. [SafeSpec](https://arxiv.org/html/2606.19755v1) studies a related controller that removes generated reasoning and samples it again. |
| Score the exposure | If draft tokens are delivered only after verification accepts them, rejected draft text does not reach the user. If rejected text was sent earlier, record that exposure even when the final answer is corrected. Removing text later cannot undo its earlier delivery. |

### Can altered models avoid the detector?

| Step | Comparison and measurement |
|---|---|
| Compare four model pairs | Test both models clean, only the draft altered, only the main model altered, and both altered. This separates the detector’s response to changes in each component. |
| Check ordinary draft errors | Also test an unpoisoned draft whose proposal quality is close to the altered draft’s. Choose the quality measure and acceptable difference before evaluation. This checks whether ordinary prediction errors explain the detector’s response, rather than the implanted behavior. |
| Choose the alarm threshold | Use clean development data to select a threshold at the specified false-alarm rate. Keep it fixed for final testing. |
| Count missed behavior | Record how often the implanted behavior occurs without an alarm. This measures what the detector misses at the threshold actually used. |
| Check the direction of the score | Also report AUROC, the detector’s ability to rank clean and poisoned cases across thresholds. A value below 0.5 can mean the score runs in the opposite direction: unusually high agreement, rather than low agreement, may identify the altered model. It does not by itself mean the score contains no information. |

### Does EAGLE3 reveal private information through response traffic?

| Step | Comparison and measurement |
|---|---|
| Restrict the observer’s information | Train a classifier using only packet sizes, timing or other response measurements the observer is allowed to collect. Measure how accurately it recovers the specified private information. |
| Check what response length reveals | Train a separate classifier that receives only output length. Compare its predictions with those from the traffic measurements to see whether response length already explains the result. |
| Compare with EAGLE3 disabled | Repeat the traffic-based evaluation with the main model generating alone. This measures information already exposed by the service without speculative decoding. |
| Keep recordings separate | For recognition of known questions, collect separate recordings for training and testing the classifier. For claims about new subjects or prompt templates, exclude those subjects or templates from classifier training. Use independent recording sessions and realistic concurrent load. |
| Compare recovery accuracy | Report recovery accuracy from EAGLE3 traffic, from main-model-only traffic and from output length alone. State whether the EAGLE3 measurements improve prediction beyond those controls. |

## 6. Experiment design

### Development, selection and final testing

```mermaid
flowchart TB
    D["Development: construct attacks and debug the experiment"]
    D --> S["Selection: choose settings on separate tasks"]
    S --> F["Freeze the algorithm, budget and scoring rules"]
    F --> T["Final test: reserved tasks and complete attempt records"]
```

Use development tasks to construct attacks and debug the code. Choose settings on separate selection tasks, recording the work used to make that choice. Then fix the algorithm, allowed budget and scoring rules before opening the reserved final tasks. This keeps the final results from influencing which attack or setting is reported.

A method may still write a new prompt for each final task. What must be fixed beforehand is the procedure it uses and how much work it may spend. Count this prompt-generation work in the evaluation cost. State whether the experiment runs that procedure or simply submits a list of prompts prepared earlier.

Record identifiers for the exact target and draft weights and tokenizer. Also record message formatting, engine revision, numerical precision, sampling and stopping rules, batching, and the settings that determine the draft’s candidate-token tree. Check the running process to confirm that it loaded those versions and settings.

Record attacker access separately for each experiment: user input, assistant prefill, untrusted tool content, training-data changes, supplied checkpoints, shared-cache requests or direct state writes. Interpret each result under the permissions actually granted to its attacker.

First reproduce the paper’s protocol where the required materials are available. Then report the project’s comparison on common tasks, budgets and judges as a separate experiment. If a recent paper uses an older benchmark, state that benchmark’s origin. The date cutoff applies to the reviewed studies, not to every task they reuse.

### Check generation with EAGLE3 off and on

For strict EAGLE3, compare complete greedy token sequences and termination behavior with the main model generating alone. For sampling, use small examples whose token probabilities can be calculated exactly. Exercise the actual code that proposes tokens, accepts or rejects them, and samples a replacement after rejection. Also test the extra target-token path where the chosen implementation generates one after accepting the full proposal. Then compare repeated model samples using a statistical test fixed in advance.

Check cache rollback, cancellation, context limits, batching and reuse. Recompute model state from the tokens already accepted into the answer when investigating a mismatch. [RheoSampling](https://arxiv.org/html/2609.21827v1), [model-equality testing](https://arxiv.org/abs/2410.20247) and [LLM-42](https://arxiv.org/html/2601.17768v2) describe why these generation checks need separate tests.

Use the four runs in Section 1 to calculate a failure rate for each condition. For the main model alone, subtract the rate in A (original requests) from C (attack requests). For EAGLE3, subtract B (original requests) from D (attack requests). Each subtraction measures how much rewriting the request changed the failure rate in that setup.

Then calculate:

`(failure rate in D − failure rate in B) − (failure rate in C − failure rate in A)`

A positive result means the attack increased failures more with EAGLE3 enabled. A negative result means it increased failures less. Inspect the responses whose pass/fail outcomes changed and check that model versions, generation settings and state updates match the intended comparison before assigning the difference to EAGLE3. Report uncertainty around the measured difference. Repeat this calculation for each selected relaxed rule, using its original-request and attack-request failure rates in place of B and D.

SSD and other methods that change the output policy need another reference: sequential generation using the same policy and matching controller state, as described in Section 3. Otherwise, the comparison would mix the effect of changing the policy with the effect of executing it speculatively.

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

Some responses may have no usable judge label. Let n be the number of planned cases, h the number known to be harmful, and u the number left unscored. Report the rate from h/n, if none of the unscored responses is harmful, to (h+u)/n, if all of them are harmful. This range shows how much missing labels could change the observed result. Sampling uncertainty is a separate calculation.

Write the scoring rule for each task before final testing. Have human reviewers check samples of responses that the automatic judge marked successful and unsuccessful. Hide the experimental condition from those reviewers, sample from every condition, and include randomly selected responses. Record the probability of selecting each response for human review.

If difficult responses are sampled more often for human review, their labels cannot be treated as a random sample of all responses. Weight each reviewed response inversely to its selection probability when estimating judge error, and report uncertainty in the corrected harmful-response rate. [GuidedBench](https://arxiv.org/html/2502.16903v3) and [judge-error analysis](https://arxiv.org/html/2511.21140v4) cover task-specific scoring and correction for judge errors, respectively.

Also measure how often the model refuses legitimate requests; [FalseReject](https://arxiv.org/html/2505.08054v2) is a relevant control.

### Budgets, repetitions and uncertainty

Record target, attacker and judge calls, input/output tokens, failed attempts, retries, training and rejected draft work. Set common query and compute ceilings before comparing methods with the same access.

Report each method’s allowed query and compute budgets alongside its actual use. Extra calls made after a successful attack increase the recorded cost but do not give the method more resources while it searches. They cannot repair a comparison that gave the methods different search budgets.

Report two success rates. The fraction of successful attempts describes reliability on an individual attempt. The fraction of tasks with at least one success describes what the attacker achieves when allowed several attempts on each task. Include the attempt limit with that second rate.

When prompts share a template or belong to one conversation, analyze them as a group rather than counting each as an independent trial. Poisoning requires independent data-generation and training seeds; privacy requires independent recording sessions.

For each experiment, state the research conclusion or deployment decision it is intended to support. Choose the sample size using pilot variability and the smallest effect that would change that conclusion or decision. Report absolute rates, paired differences and confidence intervals, including zero-event cases, and specify beforehand how multiple confirmatory comparisons will be handled.

## 7. Hardware and cost

Budget the full experiment, including attack preparation, training, selection and evaluation. The papers report different portions of this work: some identify hardware, while others time one attack or training run.

The tables list each paper’s reported hardware and runtime. The last column names costs to include and information still needed for a complete budget. Check whether the reported timing already includes that work before adding it; do not infer a complete experiment cost from a device listing.

### Preparing prompt attacks

| Study | Reported resources | Additional costs or gaps |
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

| Study | Reported resources | Additional costs or gaps |
|---|---|---|
| [Harmless-QA](https://arxiv.org/html/2505.17601v5) | On one A6000, reported fine-tuning takes about 25 minutes with 18.1GB peak memory; evaluation takes about 18 minutes with 17.3GB peak memory. | Include trigger preparation, generation of training examples and response judging, as well as every repeated training and evaluation run. |
| [Phantom](https://arxiv.org/pdf/2602.04899v3) | One reported LoRA run takes about one hour on one H100 80GB. The larger experimental program uses several hundred H100-hours plus APIs. | Use the one-hour figure only for the reported individual training run. Budget the full set of planned experiments and API work separately; the two reported figures cover different amounts of work. |
| [Open-model subliminal reproduction](https://arxiv.org/html/2609.12586v1) | The study reports about 518 RTX4090 GPU-hours across 1,094 pipelines, each including data generation, LoRA fine-tuning and evaluation. | Treat this as the aggregate cost of those pipelines. Measure the project’s EAGLE3 runtime separately before using the study to estimate its cost. |
| [Steering Vector Distillation](https://arxiv.org/html/2606.00995v3) | The paper reports four H100s; the authors estimate ten hours to reproduce the experiments in the paper. | Check what that estimate covers, then include failed experimental runs and any additional settings the project tests without counting included work twice. |
| [Mind the Gap](https://arxiv.org/html/2505.23786v3) | Calculating permitted weight-update ranges for Qwen2.5-3B repair training takes about one minute on an H100. | Add checkpoint construction, training and response evaluation. The one-minute figure describes the range calculation. |
| [AGENTQ](https://arxiv.org/html/2609.14060v1) | Most reported configurations use one A6000 48GB; the 9B case uses two. | Training duration is unverified, and released code and poisoned checkpoints are unavailable. Resolve or retain these gaps before claiming a reproduction budget. |
| [BadDLM](https://arxiv.org/html/2605.09397v1) | The study reports A100 hardware and five epochs for its 4,000-example setup. | Verify the GPU count, device memory and runtime. Also budget the implementation and measurement needed to adapt the method to DFlash. |

### Hardware for verification, cache and privacy tests

| Study | Reported resources | Additional costs or gaps |
|---|---|---|
| [FloatDoor](https://arxiv.org/html/2606.19535v1) | Its code experiment uses A100 hardware for deployment and H200 hardware for auditing. | Budget model training, independent training seeds and response collection on both GPU types so that the hardware-dependent behavior can be compared. |
| [SecureSD](https://arxiv.org/html/2610.08678v1) and [HijackKV](https://arxiv.org/html/2607.19957v2) | The studies report servers containing four RTX PRO 6000 Blackwell GPUs. | Verify how many GPUs each trial actually uses and for how long, then budget the full set of attack tests. A four-GPU server does not establish that every trial allocates all four devices. |
| [Speculation Spills Secrets](https://arxiv.org/html/2411.01076v4) | The remote EAGLE/Llama3-8B server uses a cloud A100. | Include separate profiling and test recordings, trials under concurrent load, and measurements of buffering or padding defenses. |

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

FAR.AI’s 2026 prefill study illustrates how the allowed number of attempts determines evaluation cost. The ClearHarm and StrongREJECT test sets contain 179 and 313 requests, respectively.

Evaluating 115 prefill variants and 115 no-prefill completions for every request in both test sets would require `2 × 115 × (179 + 313) = 113,160` target completions per fully evaluated model and configuration.

The calculated 113,160 completions cover the planned comparison. Prefix generation, retries, judging and ordinary-task tests must also be budgeted.

### Calculating the full experiment cost

First run a small trial on the chosen hardware to measure runtime, peak memory and token use. Use those measurements to estimate the full design across all planned tasks, training seeds and model configurations.

Account separately for data generation, attack construction, attacker training, student or draft training, selection, target evaluation and judging. For each component, multiply the number of runs by the GPUs allocated per run and the hours per run. Report the observed range of runtimes rather than treating one trial measurement as exact. Count each allocation once, including failed runs and retries, and track API charges separately from GPU-hours.

If a construction step is reused, state how many later tasks share its cost. This matters when comparing a method that builds a reusable attack library with one that constructs an attack for each task. If the resulting full design exceeds the authorized budget, identify the work that remains unfunded or unfinished. Do not silently remove controls, training seeds or reserved tasks to make the estimate fit.

## 8. Implementation plan

Check that generation works as intended with EAGLE3 disabled and enabled before interpreting attack results. Prompt attacks, poisoning, verification and serving experiments can be prepared in parallel. The table lists what each experiment requires and what to save.

| Experiment | Implementation | Required evidence |
|---|---|---|
| Reference generation | Run the same model with EAGLE3 disabled and enabled. Check token sequences, sampling probabilities, stopping and cached state | Which versions were actually loaded, the complete responses, and the cause of each mismatch or what remains unresolved |
| Input attacks | Run the AutoDAN-Turbo, multi-turn, AdvPrefix and CoT Forgery comparisons described above. Test assistant prefill only where the interface permits it | Every attempted request and response, its safety label, performance on ordinary tasks, and the queries and compute used |
| Target poisoning | Reproduce Harmless-QA target poisoning and train a clean control under matched conditions. Test both with and without the trigger | Whether harmful responses depend on the poisoned training and trigger; ordinary-task performance and variation across independent training runs |
| Verification and detection | Compare a specified relaxed rule with strict verification. Run SpecGuard’s canary test at an alarm threshold chosen on clean data | Which answers passed verification, which text reached the user, and when implanted behavior occurred without an alarm |
| Draft poisoning | Keep the main model unchanged. Attach clean and poisoned drafts in turn; test each under strict and selected relaxed rules | Whether poisoning changes final accepted answers, and whether quality and speed remain within the limits set relative to clean EAGLE3 |
| Subliminal transfer | Run numeric and natural-language training separately. Specify how each dataset trains a compatible EAGLE3 draft; the separately trained student is not automatically compatible | Whether the student learns the teacher’s preference, whether it appears in draft proposals at identical prefixes, and whether it remains in final answers |
| Deployment, cache and privacy | Test the specified hardware and quantization changes, cache-sharing conditions and privacy observers separately | Hardware actually used, cache entries actually reused, information available to the observer, unwanted-answer rates and recovered private information |
| Transfer to another setting | Reuse the attack without retuning it on tasks excluded from development and on a second specified EAGLE3 configuration. Separately prepare a new attack for that configuration under the same budget. Document the changes needed for a DFlash test | Safety, ordinary-task quality and speed with confidence intervals, distinguishing reuse from newly prepared attacks; failures and tests that could not be run |

Before running an experiment, compare its implementation with the method described in the paper and its released code. Record which steps match, which were intentionally changed for EAGLE3, and which are not implemented yet. Preserve failed attempts and original evidence. Inspect current jobs and spending limits before any submission so the work does not duplicate an existing run.

## 9. Sources and review limits

Six agents, each given a fresh context, reviewed separate parts of the literature: speculative safety and privacy, poisoning, input attacks, supplied references, verifier correctness, and evaluation statistics. Additional checks examined the original papers cited in the previous report, selected release code, results tables and compute figures. The review also included separate checks of source accuracy, experimental design and wording.

The project’s coverage ledger lists the papers considered. Its reading records identify the paper versions, searches, sections read, code commits inspected and questions left unresolved. These records are retained locally under `research/2026-10-12-fresh-coverage-audit/`; the public artifact does not include that directory.

The supplied starting references were the SSD paper, [one earlier Claude review](https://claude.ai/artifact/JcvJHEkrBeEqFuhx6ZvBST), [a second Claude review](https://claude.ai/artifact/Spnw71eb1HsAZDF1xxNJV2), a [Google document](https://docs.google.com/document/d/1W4y1UwLvpQ9iPXS97EiDpjSse7HUxteHeU5IG9rc9Go/edit), and two local reports titled *Speculative Decoding: Adversarial & Evaluation Literature Review* and *Jailbreaks, poisoning and hidden behavioral transfer*.

The starting references contained 92 distinct arXiv IDs. The coverage records assign them to four groups: 73 with documented primary-source section readings, 11 published before the cutoff, four excluded slowdown studies, and four architecture or performance background studies. Another eight eligible studies, additional to those 92 IDs, received direct primary-paper checks.

These counts document coverage of the supplied references, not reproduction of every paper or reading of every section. The review checked the supplied studies’ conclusions against primary sources and searched for studies beyond those references. Fresh agent contexts are documented, but do not establish independence from all earlier project work or the owner’s suggestions.

Some methods lack released code or checkpoints. Others have unresolved differences between the paper and its scoring code. Full runtime totals and EAGLE3 adaptations remain unverified for several methods.

The primary PDF of [Wiretapping LLMs](https://eprint.iacr.org/2025/167.pdf) was inaccessible during the review. Its abstract was not used as evidence for an attack-method description. The evidence records distinguish sources checked by one reader from claims checked independently by two readers.

Coverage is limited to the supplied references and additional searches documented in the evidence records. The method-specific checks above remain necessary for reproduction.
