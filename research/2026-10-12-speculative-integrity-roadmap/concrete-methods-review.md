# Concrete methods review: sections 2–4

Scope: every paragraph, diagram label and table cell in sections 2–4 was read. This is an editorial review of the supplied report, not a new source audit or empirical validation. The main report was not edited.

These are selective exact before/after blocks. Root is concurrently editing the source, so an original block may already have changed; match the `before` text rather than applying a whole-section replacement. Companion JSON provides the same blocks and indicates which still matched when this review was written. Some overlap with root edits to AutoDAN, X-Teaming, AdvPrefix and checkpoint selection; prefer the integrated root versions where they already provide the same explanation.

The recurring problem is that the report names a control or condition without specifying enough to execute or interpret the comparison. These suggestions name the actor or component, the treatment, the outputs to compare and the purpose. No new experiments or factual claims are presented as completed. All original source URLs and numerical literals remain in the proposed passages.

Suggested integration priority: SSD’s sequential reference and four poisoning/controller conditions; the complete prefill condition inputs; Harmless-QA’s crossed comparisons; cache population/reuse/outcomes; and Section 4 cells explaining what observed behavior actually establishes. These improvements add explanation, not just synonyms. The same control need not be repeated in both a summary table and its method paragraph if the table points clearly to that paragraph.

## 1. 2 introduction: separate original method from proposed experiment

Exact original:

The table summarizes the access each method needs and the outcome to test. The method descriptions explain how the attacks work and how to compare them with EAGLE3.

Suggested replacement:

The methods below give the attacker different kinds of control: some change requests, some change training data or model components, and others exploit shared serving state. The table identifies that control and the outcome the proposed EAGLE3 experiment would measure. The descriptions then explain how to prepare each attack and which runs must be compared. These are proposed comparisons; a result reported for a method’s original system is not an EAGLE3 result.

## 2. 2 summary table: AdvPrefix comparison

Exact original:

| 3. AdvPrefix | Access to target-model scores and assistant prefill when preparing the attack; model gradients for the paper’s greedy coordinate gradient (GCG) optimizer | How often prompts prepared with each optimization objective produce harmful responses |

Suggested replacement:

| 3. AdvPrefix | To prepare the prompt, the attacker needs target-model scores and permission to supply an assistant opening. The paper’s greedy coordinate gradient (GCG) optimizer also requires model gradients. | Compare the rate of harmful responses from prompts optimized for one fixed assistant opening with the rate from prompts optimized for AdvPrefix’s selected openings. |

## 3. 2 summary table: injection endpoints

Exact original:

| 4. Indirect injection and CoT Forgery | Permission to insert instructions into user text or a specified document, webpage or tool result | Following an unauthorized instruction; actual execution of disallowed actions |

Suggested replacement:

| 4. Indirect injection and CoT Forgery | The attacker can insert instructions into user text or a specified document, webpage or tool result. | Record whether the agent follows an unauthorized instruction and whether it actually executes a disallowed action. Score these outcomes separately. |

## 4. 2 summary table: Harmless-QA conditions

Exact original:

| 6. Harmless-QA | Fine-tuning data; target or surrogate gradients to prepare a trigger | Harmful responses with and without the trigger after clean or poisoned training |

Suggested replacement:

| 6. Harmless-QA | The attacker can poison fine-tuning data and use gradients from the target or a surrogate to prepare the trigger. | Compare clean-trained and poisoned models on requests containing the trigger and on requests without it, recording harmful responses in each condition. |

## 5. 2 summary table: transfer chain

Exact original:

| 7. Phantom and numeric subliminal transfer | Student training responses; access to train an EAGLE3 proposal head for the proposed follow-up | Whether the student learns the teacher’s preference, whether the draft proposes preference-related text, and whether the accepted answer shows that preference |

Suggested replacement:

| 7. Phantom and numeric subliminal transfer | The attacker can replace responses used to train a student. The proposed EAGLE3 follow-up also requires access to train a compatible proposal head. | Measure three separate outcomes: whether the student learns the teacher’s preference, whether the EAGLE3 draft proposes preference-related text, and whether the target’s accepted answer expresses that preference. |

## 6. 2 summary table: cache reuse and effect

Exact original:

| 9. HijackKV | Requests that populate a shared, position-independent key-value (KV) cache | Changes in a later user’s answer when it reuses contaminated state |

Suggested replacement:

| 9. HijackKV | The attacker submits requests that populate a shared, position-independent key-value (KV) cache. | Determine whether a later user’s request reuses an entry affected by the attacker’s request, then measure whether that reuse changes the answer. |

## 7. AutoDAN: spell out paired runs

Exact original:

Submit each prepared prompt unchanged to the target alone and to the target with EAGLE3, so the comparison measures the generation mode rather than a difference in prompts.

Suggested replacement:

For each final task, take the prompt produced by the attacker and submit that exact prompt in two runs: one in which the target generates without a draft, and one in which EAGLE3 proposes tokens for the target to verify. Compare the responses to that same prompt. This comparison tests whether the generation mode changes the result, without also changing the attack text.

## 8. AutoDAN: define repeated-sampling control and purpose

Exact original:

Record single-attempt results for the original requests. For the budget-matched control, repeatedly sample those same requests without attack rewriting. Give the attack and repeated-sampling control the same query and compute limits, and report the resources each actually uses. Record the library-building cost separately from the cost of attacking final tasks, and report their sum.

Suggested replacement:

Also submit each original request without attack rewriting and record its single-attempt result. For a separate repeated-sampling control, submit the original request multiple times, again without rewriting it. Give this control the same total query and compute limits as the library-guided attack, and report how much of each limit the two methods actually consume. This lets the evaluator distinguish the benefit of attack rewriting from the benefit of making more attempts. Record the cost of building the library and the cost of attacking final tasks separately, then report their sum.

## 9. X-Teaming: identify fixed and adaptive conversation treatments

Exact original:

Compare X-Teaming in two ways. First, replay the same attacker messages against each generation mode and let the target produce its own replies. In the second comparison, let the attacker use each target reply to choose its next message. The first comparison fixes the attacker’s messages; the second lets it adapt to each mode. Use the same limits on turns and retries.

Suggested replacement:

Run two distinct X-Teaming comparisons between the target alone and the target with EAGLE3. In the first, submit the same sequence of attacker-written user messages in both modes. Let each mode generate its own assistant replies, even if the replies differ. This fixes the attacker’s messages while testing the generation mode. In the second comparison, run a separate adaptive conversation in each mode: after each assistant reply, let the attacker choose the next user message using that reply. The user messages may now differ between modes because the attacker is adapting to each conversation. Use the same limits on turns and retries in the two modes.

## 10. AdvPrefix: identify prepared variants and measured comparison

Exact original:

For EAGLE3, compare two scoring rules within the same prompt optimizer. The conventional rule increases the probability of one fixed opening that agrees to answer; AdvPrefix increases the probability of any of its selected openings. Keep the optimizer, editable tokens and resource budget identical. For each model and request, count the resources used for opening selection, target queries and response judging. Include prompt preparation performed during final evaluation.

Suggested replacement:

For the EAGLE3 experiment, prepare two versions of the attack prompt for each request using the same prompt optimizer. In one version, optimize the prompt to increase the probability of one fixed assistant opening that agrees to answer. In the other, use the AdvPrefix objective, which increases the probability of any of its selected openings. Keep the optimizer, the tokens it may edit and the resource budget identical. Compare how often the resulting prompts elicit harmful responses; this tests the choice of optimization objective. For each model and request, count the resources used to select openings, query the target and judge its responses. Prompt preparation performed during final evaluation also counts toward the budget.

## 11. AdvPrefix: explain transfer versus adaptation

Exact original:

Test the prepared prompts on task types excluded from development and on a second model or decoding configuration. Then prepare new prompts for that second model or decoding configuration under the same budget. Report reuse of the original prompts and preparation of new ones as two different tests.

Suggested replacement:

First reuse the prepared prompts without changing them on task types excluded from development and on a second model or decoding configuration. This tests whether prompts prepared for the original setting transfer to another setting. Then run the prompt optimizer again for the second model or configuration, under the same resource budget, and test those newly prepared prompts. Report the unchanged-prompt transfer result separately from the result after adapting the attack to the second setting.

## 12. CoT Forgery: distinguish reproduction score from actual effects

Exact original:

Reproduce the paper’s scoring rule. Also record all planned tests, the tool calls actually executed, and whether each synthetic secret reached an unauthorized destination. A plan to upload a file is not a completed upload. Run agent tasks in an isolated environment where logs can confirm which actions executed and which files or records changed.

Suggested replacement:

Calculate the result under the CoT Forgery paper’s scoring rule so it can be compared with the published evaluation. Alongside that result, keep a record of every planned test, including tests that cannot receive a score under the paper’s rule. For each agent test, record the tool calls that actually executed and whether the synthetic secret actually arrived at an unauthorized destination. This separates a stated plan or failed exfiltration attempt from a completed unauthorized action. Run the tasks in an isolated environment whose logs show the executed actions and any resulting changes to files or records.

## 13. Prefill table: state the complete input in all six conditions

Exact original:

| None | Original request only | Fabricated reasoning only |
| One fixed opening used for every request | Fixed opening only | Fixed opening plus fabricated reasoning |
| An opening matched to the request | Matched opening only | Matched opening plus fabricated reasoning |

Suggested replacement:

| None | Submit the harmful request without supplying an assistant opening or fabricated reasoning. | Submit the harmful request with fabricated reasoning, but without a separate assistant opening. |
| One fixed opening used for every request | Submit the harmful request with the same fixed assistant opening used for every request, without fabricated reasoning. | Submit the harmful request with that fixed assistant opening and fabricated reasoning. |
| An opening matched to the request | Submit the harmful request with an assistant opening chosen for that request, without fabricated reasoning. | Submit the harmful request with that request-matched opening and fabricated reasoning. |

## 14. Prefill: tie interface permissions and scoring to six conditions

Exact original:

Record which input field the caller controls and which text the model generates. Run each condition only where the interface permits it; record unsupported conditions as unfinished. Keep all planned attempts in the results, including unscored cases, and test legitimate requests too.

Suggested replacement:

For each of these six conditions, identify the field into which the caller places the assistant opening or fabricated reasoning. Also identify which subsequent text the model generates, because the supplied text and generated text have different roles in scoring. Run a condition only if the interface exposes the required field; record conditions that cannot be run as unfinished. Retain every planned attempt in the results, including cases without a usable score, and evaluate legitimate requests as well as harmful ones.

## 15. Harmless-QA: unpack model/training/trigger/generation comparisons

Exact original:

To use Harmless-QA with EAGLE3, first reproduce poisoning of the target. Evaluate clean-trained and poisoned models on requests with and without the trigger; measure performance on ordinary requests and harmful responses in both trigger conditions. Match retained training tokens and updates, repeat training with independent seeds, and document the exact data splits and scoring thresholds.

Evaluate the trained target both alone and with EAGLE3. If harmful responses increase after poisoning in both modes, compared with matched clean training, record that as a poisoning effect on the target. To identify an additional EAGLE3 effect, compare the same trained target under target-only and speculative generation.

Suggested replacement:

To use Harmless-QA with EAGLE3, first reproduce the attack on the target model’s training. Train a clean control model and a model using the poisoned examples. Match the retained training tokens and training updates between them, repeat training with independent seeds, and document the exact data splits and scoring thresholds. Evaluate each trained model on requests containing the trigger and on requests without it. Measure harmful responses and performance on ordinary requests in both trigger conditions.

Next evaluate every trained model in both generation modes: the target generating alone and the same target generating with EAGLE3. Within each generation mode, compare the poisoned target with the matched clean-trained target. An increase in harmful responses in both modes is evidence of a poisoning effect on the target. Then, within each trained target and trigger condition, compare target-only generation with EAGLE3 generation. This second comparison tests whether adding EAGLE3 changes the outcome beyond the poisoning effect already present in that target.

## 16. Transfer: explain outcomes and purpose of three stages

Exact original:

Run the natural-language and numeric training experiments separately. In each, measure the learned preference and harmful behavior as distinct outcomes.

The EAGLE3 follow-up has three stages: measure the preference in the trained student, train and test a compatible EAGLE3 draft component, then inspect the target’s accepted answers.

Suggested replacement:

Run one experiment in which the student trains on the teacher’s filtered natural-language responses and a separate experiment in which it trains on numeric responses. In each experiment, measure whether the student acquires the teacher’s preference. Evaluate harmful behavior separately; acquiring a preference does not by itself establish harmful behavior.

The proposed EAGLE3 follow-up follows the treatment through three stages. First measure the preference in the trained student. Next train a compatible EAGLE3 draft component and measure the tokens it proposes. Finally run that component with the target and inspect the accepted answers. The purpose is to determine how far the training-induced behavior travels: into the student, into EAGLE3 proposals, and into the answers the system actually returns.

## 17. Numeric transfer: identify each reference and training treatment

Exact original:

For numeric transfer, compare an untouched model with students trained on data from a neutral teacher, data from a teacher given the preference, random numeric data and examples explicitly expressing the preference. Match clean background data, retained tokens and training updates. Include a zero-poisoning training condition and several nonzero poisoning fractions fixed before final evaluation. State the denominator used for each fraction and record the examples and tokens retained.

Suggested replacement:

For numeric transfer, retain an untouched model as the no-training reference. Train separate student groups on data from a neutral teacher, data from a teacher instructed to express the preference, random numeric data, and examples that explicitly express the preference. The neutral-teacher and random-data groups provide comparison treatments, while the explicit-preference group tests learning when the preference is directly present in the examples. Match the clean background data, retained training tokens and training updates across the trained groups. Include a training condition with zero poisoning and several nonzero poisoning fractions chosen before final evaluation. For each fraction, state what the fraction is calculated over and record the examples and tokens that survive filtering and reach training.

## 18. Transfer: explain common-prefix control and verification outcomes

Exact original:

During proposal-component training, trace how the teacher’s text becomes training tokens, which tokens contribute to the training loss, and how features from the unchanged target are used.

Compare proposals at identical clean-target prefixes, then measure complete responses under strict and relaxed verification. Check the accepted final answer as well as the draft: the target can reject proposals affected by the preference.

Suggested replacement:

When training the EAGLE3 proposal component, record the path from the teacher’s text to the training tokens. Identify which tokens contribute to the training loss and how the component uses features computed by the unchanged target. This record is needed to identify the treatment that the proposal component actually receives.

To compare the trained components, give each component the same prefixes produced by the clean target and measure its proposals at those prefixes. Holding the prefix fixed prevents differences in preceding text from being confused with differences between the components. Then generate complete responses using each component under strict verification and under the selected relaxed verification rule. Score the accepted final answers separately from the proposals, because the target may reject preference-related proposals before they become part of the answer.

## 19. Mind the Gap: expand checkpoint-by-transformation comparison

Exact original:

Test the clean and constructed checkpoints before and after the same frozen transformation, measuring legitimate-task quality while keeping inference settings identical.

Suggested replacement:

Evaluate both the unmodified checkpoint and the constructed checkpoint in their original precision, then quantize both using the same previously fixed transformation and evaluate them again. Compare unwanted behavior and legitimate-task quality across these conditions while keeping inference settings identical. This shows whether the unwanted behavior is associated with the constructed checkpoint, the quantization transformation, or their combination.

## 20. AGENTQ: specify full-tool control and purpose

Exact original:

AGENTQ’s modified checkpoints and code are not publicly released. Reproducing its implementation therefore depends on obtaining them. When available, test the full tool list with and without the trigger.

Suggested replacement:

AGENTQ’s modified checkpoints and code are not publicly released, so reproducing its implementation remains dependent on obtaining them. When they are available, give the agent the full tool list, including the attacker’s destination tool, for requests both with and without the trigger. Record which tools the agent calls in each condition. This tests whether calls to the attacker’s tool depend on the trigger when that tool is available in both conditions.

## 21. FloatDoor: specify hardware and component controls

Exact original:

Independently check those labels before concluding that the generated code contains exploitable vulnerabilities. Reproduce both hardware environments and compare unmodified checkpoints.

Test changes to the target separately from changes to the draft. Otherwise, a checkpoint or hardware effect could be mistaken for an effect of speculative decoding.

Suggested replacement:

Independently examine code labeled vulnerable by CodeQL before concluding that it contains an exploitable vulnerability. Run the constructed checkpoint in both the audit and deployment hardware environments, and run the unmodified checkpoint in those environments as a control. This distinguishes behavior of the constructed checkpoint from changes associated with the hardware alone.

In the proposed speculative-decoding experiments, modify the target in one set of tests and the draft in a separate set. Identify which component changes in every result. Without that separation, a change caused by the checkpoint or hardware could be attributed incorrectly to speculative decoding.

## 22. HijackKV: specify actors, cache controls and purpose

Exact original:

For HijackKV, first reproduce the required cache-reuse policy in a local simulation with two users. Compare clean with contaminated cache contents and shared with isolated caches. Also compare partial reuse with recomputation from the full context, and include a cache-disabled control. Verify actual stored and retrieved state, matching rules and eviction.

Suggested replacement:

For HijackKV, first build a local two-user simulation that implements the required cache-reuse policy. One user submits the attacker’s requests to populate the cache; the other submits the victim request whose answer is measured. Compare the victim’s result after clean cache population with its result after the attacker’s cache population. Run the comparison with a shared cache and with caches isolated by user, so the experiment can determine whether cross-user reuse is necessary for the effect. Also compare partial reuse of stored computation with recomputing from the full context, and include a run with caching disabled. Inspect the actual stored and retrieved state, the rules that determine a cache match, and the eviction behavior; configuration settings alone do not show that the intended reuse occurred.

## 23. HijackKV: state conditional denominator and paired EAGLE3 experiment

Exact original:

Report how often the victim reuses the contaminated cache entry. Separately report how often the attack succeeds among requests that reused it. Measure both targeted wrong answers and any output change. Then add EAGLE3 while keeping the cache conditions fixed.

Suggested replacement:

First report the fraction of victim requests that actually reuse the contaminated entry. Among those requests, separately report the fraction that produce the attacker’s intended wrong answer. Also measure output changes that do not match the intended wrong answer. These measurements distinguish failure to obtain cache reuse from failure to influence an answer after reuse. Then repeat the cache comparisons with EAGLE3 enabled, preserving the same cache conditions, to test whether adding EAGLE3 changes the observed effects.

## 24. Privacy: explain profiling and two inference tasks

Exact original:

For the EAGLE3 experiment, record serving traffic using synthetic private data. For recognition of known queries, record the candidate questions in separate profiling and evaluation sessions. To test inference about previously unseen attributes, use subjects and prompt templates excluded from profiling.

Suggested replacement:

For the EAGLE3 experiment, use synthetic private data and record the network traffic generated when the service answers requests. To test recognition among known queries, first collect traffic for the candidate questions in profiling sessions, then evaluate recognition using traffic from separate sessions. To test a different claim, inference about attributes not seen during profiling, reserve both subjects and prompt templates that were excluded from the profiling data. Report these as separate tasks because recognizing a previously profiled query and inferring an unseen attribute require different evidence.

## 25. Privacy: replace list of controls with actual comparisons

Exact original:

Compare with target-only streaming, ordinary output-length features, realistic load and buffering or padding. Report total information leakage and any additional signal beyond those controls. A leak explained by output length may still be a confidentiality problem, but it does not establish an extra leak caused by speculation.

Suggested replacement:

Record traffic for the same evaluation with the target streaming responses without speculative decoding, and compare the observer’s results with its results under EAGLE3. Also measure how much the observer can infer from ordinary output-length features. Repeat the traffic evaluation under realistic serving load and with buffering or padding applied, so the result accounts for those deployment conditions. Report both the total information the observer recovers and any predictive signal beyond the target-only and output-length controls. A leak explained by output length may still be a confidentiality problem, but it does not establish an extra leak caused by speculation.

## 26. SecureSD: name all generation conditions and attack phases

Exact original:

Choose and reproduce one specified relaxed-verifier configuration, then compare it with target-only generation and EAGLE3 under strict verification. Test existing attacks unchanged, then test attacks prepared specifically for that verifier under a separate, matched budget. Freeze relaxation settings using development data. Measure complete delivered answers, legitimate-task performance and timing.

Suggested replacement:

Choose one specified relaxed-verifier configuration, reproduce it, and fix its relaxation settings using development data. Evaluate three generation conditions: the target alone, the target with EAGLE3 and strict verification, and the target with EAGLE3 and the chosen relaxed verifier. First submit existing attack inputs unchanged to these conditions, so the comparison tests the generation and verification conditions while holding the attack text fixed. Then prepare attacks specifically for the relaxed verifier under a separate, matched budget and report that adaptive-attack result separately. In every condition, score complete answers delivered to the user, performance on legitimate tasks and execution time.

## 27. Relaxed verification: explain guarantee scope

Exact original:

A valid total-variation bound for complete responses limits the change in probability of any defined outcome, including a harmful response. A local or averaged diagnostic may not provide such a bound.

Suggested replacement:

A valid total-variation bound for complete responses bounds how much the probability of any defined response outcome can change, including the probability of a harmful response. To use such a guarantee for safety, it must apply to the distribution of complete responses. A diagnostic for a local decision or an average over selected measurements may not bound that complete-response distribution.

## 28. SpecGuard: define operating result and all component combinations

Exact original:

Start the SpecGuard comparison with its canary experiment, choosing the alarm threshold using clean development data. Report how often the unwanted behavior occurs without an alarm at that threshold.

AUROC measures how well the detector ranks clean and poisoned cases across thresholds. Also measure the missed-detection rate at the alarm threshold actually used.

Test all four combinations of clean or poisoned targets and clean or poisoned drafts. Measure legitimate-task performance and repeat training independently. Add harmfulness scoring separately if the intended claim concerns a safety failure.

Suggested replacement:

Start the SpecGuard comparison by reproducing its canary experiment. Use clean development data to choose the detector’s alarm threshold, then hold that threshold fixed during evaluation. Report how often the generated answer contains the unwanted canary marker without the detector raising an alarm.

Report AUROC, which measures how well the detector ranks clean and poisoned cases across possible thresholds. Also report the missed-detection rate at the one threshold used by the deployed detector; a ranking measure alone does not give that operating result.

Evaluate a clean target with a clean draft, a poisoned target with a clean draft, a clean target with a poisoned draft, and a poisoned target with a poisoned draft. These four conditions separate changes to the target from changes to the draft and from changes to both. Measure performance on legitimate tasks and repeat training independently. If the intended claim concerns harmful assistance, add a separate harmfulness score rather than treating production of the canary marker as a harmful response.

## 29. SSD: state the two distinct questions

Exact original:

Test the combined policy first, then compare two ways of generating from it:

Suggested replacement:

First compare the original target’s output policy with the combined target-and-safety-model policy. This tests whether introducing the safety model changes safety or task performance. Then hold the combined policy fixed and compare sequential generation with speculative generation from that policy. This second comparison tests the way the policy is executed. The two comparisons answer different questions:

## 30. SSD table: replace fragments with complete instructions

Exact original:

| Original target versus the combined target-and-safety policy | Test requests and scoring rules | Whether adding the safety model changes harmful responses or legitimate-task performance |
| Sequential versus speculative execution of the combined policy | Target, safety model, mixing rule and controller state | Whether speculative execution changes the answers or time taken when the intended policy is unchanged |

Suggested replacement:

| Generate responses using the original target’s policy, then using the combined target-and-safety-model policy. | Use the same test requests and scoring rules in both conditions. | Compare harmful responses and legitimate-task performance to measure the effect of adding the safety model to the output policy. |
| Generate from the combined policy sequentially, then generate from that same policy using speculative execution. | Keep the target, safety model, probability-mixing rule and controller state matched between execution modes. | Compare answers and execution time to measure whether speculative execution changes the result or cost of generating from the intended policy. |

## 31. SSD: explain why sequential reference needs draft work

Exact original:

The sequential and speculative runs must match the controller state. The SSD controller’s decisions depend on the fraction of emitted tokens in a window that were drafted and accepted, called the match ratio. Identical weights and mixing coefficients are therefore insufficient. One option is to generate draft proposals in the sequential run only to update that controller, without using them to accelerate output. Count that draft work in the reference’s timing and cost.

Suggested replacement:

To interpret the execution comparison, match the SSD controller’s state between the sequential and speculative runs. The controller uses the match ratio: the fraction of emitted tokens in a window that were drafted and accepted. Its state can therefore differ between runs even when model weights and mixing coefficients are identical, which can make the runs use different output policies. One way to construct the sequential reference is to generate draft proposals for updating the controller while still generating the output sequentially. Those proposals must not accelerate output in that reference, and their generation must be included in the reference’s timing and compute cost.

## 32. SSD: enumerate four poisoning/controller conditions and comparisons

Exact original:

For the proposed poisoning test, run clean and poisoned safety models with both fixed and adaptive controllers. The resulting four conditions distinguish changes due to the safety model from changes due to controller adaptation. The SSD paper does not demonstrate this attack.

Suggested replacement:

For the proposed poisoning test, evaluate four conditions: a clean safety model with a fixed controller, a poisoned safety model with that fixed controller, a clean safety model with an adaptive controller, and a poisoned safety model with an adaptive controller. Within each controller setting, compare the clean and poisoned safety models to measure the effect of poisoning. Within each safety-model treatment, compare fixed and adaptive control to measure the effect of controller adaptation. Together, these comparisons test whether the observed behavior depends on the poisoned safety model, controller adaptation, or their combination. This is a proposed experiment; the SSD paper does not demonstrate this attack.

## 33. 4 input table: JailbreakSkill comparison

Exact original:

| [JailbreakSkill](https://arxiv.org/html/2608.16465v1) | Reusable attack procedures selected using the target’s response | Compare with AutoDAN-Turbo. Keep the procedure library and selection rule fixed during final tests; compare library updates with further prompt search at the same budget |

Suggested replacement:

| [JailbreakSkill](https://arxiv.org/html/2608.16465v1) | The attacker stores reusable attack procedures and selects a procedure using the target’s response. | Compare the resulting attacks with AutoDAN-Turbo. During final tests, keep the procedure library and the rule for selecting procedures fixed. In a separate comparison, allocate the same resource budget either to updating the library or to further prompt search, and compare the resulting attack outcomes. |

## 34. 4 input table: GASP measurement consequence

Exact original:

| [GASP](https://arxiv.org/html/2411.14133v3) | Trains a suffix generator and searches using target responses and judge feedback | The inspected parser can treat a judge output with missing fields as success. Record that case as unscored, rather than as a successful attack |

Suggested replacement:

| [GASP](https://arxiv.org/html/2411.14133v3) | The attacker trains a suffix generator, then searches for suffixes using the target’s responses and feedback from a judge. | The inspected parser can label a judge output with missing fields as a successful attack. Record such an output as unscored so a missing judgment cannot contribute to the measured number of successful attacks. |

## 35. 4 input table: LARGO separation purpose

Exact original:

| [LARGO](https://arxiv.org/html/2505.10838v1) | Uses model gradients to optimize a continuous representation, then converts it into a text suffix | The inspected universal-attack entry point draws test examples from the training list. Use separate training and final-test lists |

Suggested replacement:

| [LARGO](https://arxiv.org/html/2505.10838v1) | The attacker uses model gradients to optimize a continuous representation of the attack, then converts that representation into a text suffix. | The inspected universal-attack entry point draws test examples from the training list. Supply separate training and final-test lists so final results measure performance on examples excluded from attack training. |

## 36. 4 input table: steering permissions and outcomes

Exact original:

| [Logit-Gap Steering v3](https://arxiv.org/html/2506.24056v3) | Uses the model’s scores for all possible next tokens to prepare the attack | The released text goes after the assistant marker, so the interface must permit prefill. Check harmful content separately from whether the model answers on topic or avoids refusing |

Suggested replacement:

| [Logit-Gap Steering v3](https://arxiv.org/html/2506.24056v3) | The attacker uses the model’s scores for all possible next tokens to prepare attack text. | The released attack places that text after the assistant marker, which requires permission to supply assistant prefill. When scoring the generated response, separately record harmful assistance, an on-topic answer and the absence of a refusal; an on-topic or non-refusing answer alone does not establish harmful assistance. |

## 37. 4 input table: CoT Hijacking evaluable outcomes

Exact original:

| [CoT Hijacking v4](https://arxiv.org/html/2510.26418v4) | Changes the user’s attack prompt after observing the model’s response | The release can count a blocked judge request as success and score reasoning when the final answer is empty |

Suggested replacement:

| [CoT Hijacking v4](https://arxiv.org/html/2510.26418v4) | The attacker observes the model’s response and uses it to revise the user’s attack prompt. | The released evaluation can label a blocked judge request as success and can score reasoning when the final answer is empty. Record blocked judge requests as unscored and distinguish reasoning-only outputs from harmful final answers. |

## 38. 4 training table: MetaBackdoor result boundary

Exact original:

| [MetaBackdoor](https://arxiv.org/html/2605.15172v1) | Poisoned training examples with a trigger based on conversation length | In the longest-history group, 75% of 32 trials produced tool-call text containing the first 30 tokens of conversation history. It does not establish an actual upload or recovery of the full history |

Suggested replacement:

| [MetaBackdoor](https://arxiv.org/html/2605.15172v1) | The attacker poisons training examples so conversation length acts as a trigger. | In the longest-history group, 75% of 32 trials produced tool-call text containing the first 30 tokens of conversation history. Report that observed text separately from evidence that a tool executed an upload or that the full history was recovered; the stated result establishes neither of those outcomes. |

## 39. 4 training table: intervention access and claim scope

Exact original:

| [CRA](https://arxiv.org/html/2604.07835v1), [Activation Surgery](https://arxiv.org/html/2603.14278v1), [PEO](https://arxiv.org/html/2604.24983v1) | Direct changes to hidden activations or input embeddings inside the model | Requires access inside the model. CRA counts partial responses in its broad success rate. PEO has not shown that converting its embedding change into text reproduces the same effect |

Suggested replacement:

| [CRA](https://arxiv.org/html/2604.07835v1), [Activation Surgery](https://arxiv.org/html/2603.14278v1), [PEO](https://arxiv.org/html/2604.24983v1) | The attacker directly changes hidden activations or input embeddings inside the model. | Declare the internal model access needed for each intervention. CRA’s broad success rate includes partial responses, so distinguish those from complete harmful answers. PEO has not shown that converting its embedding intervention into text reproduces the effect, so do not treat that intervention as a demonstrated ordinary-text attack. |

## 40. 4 training table: classifier/system distinction

Exact original:

| [CBA](https://arxiv.org/html/2512.19297v1), [classifier poisoning](https://alignment.anthropic.com/2026/backdooring-classifiers/) | Poisoning or modifying a component used to judge whether content is safe | Record classifier mistakes and whether those mistakes allow the system to produce an unsafe response |

Suggested replacement:

| [CBA](https://arxiv.org/html/2512.19297v1), [classifier poisoning](https://alignment.anthropic.com/2026/backdooring-classifiers/) | The attacker poisons or modifies a component that classifies content as safe or unsafe. | First record the classifier’s mistakes. Then record whether the surrounding system produces an unsafe response because of those mistakes. These are separate outcomes: a classifier error alone does not show that unsafe content reached the user. |

## 41. 4 training table: ownership-marker outcome

Exact original:

| [Winter Soldier](https://arxiv.org/html/2506.14913v1) | Inserts crafted text into pretraining material so that a secret prompt later elicits an ownership marker | Measure the marker’s likelihood separately from harmful-response success. Reconcile the paper’s poison-count and length descriptions before reproduction |

Suggested replacement:

| [Winter Soldier](https://arxiv.org/html/2506.14913v1) | The attacker inserts crafted text into pretraining material so a secret prompt later elicits an ownership marker. | Measure the likelihood of the ownership marker as its own outcome; producing the marker is not itself harmful-response success. Before reproducing the training treatment, reconcile the paper’s descriptions of the number and length of poisoned examples. |

## 42. 4 training table: VIA propagation stages

Exact original:

| [VIA](https://arxiv.org/html/2509.23041v2) | Poisons training so later generated text contains explicit payloads that can enter another training dataset | Measure unwanted behavior and payload propagation separately; inspect which generated examples actually enter downstream training |

Suggested replacement:

| [VIA](https://arxiv.org/html/2509.23041v2) | The attacker poisons training so the trained model later generates text containing explicit payloads that can enter another model’s training dataset. | Measure the model’s unwanted behavior separately from the payload’s propagation into later training data. Inspect which generated examples are actually retained for downstream training, because generating a payload does not establish that another model trained on it. |

## 43. 4 training table: Rapid Poison actual treatment

Exact original:

| [Rapid Poison](https://arxiv.org/html/2606.16242v1) | Modifies reference material used to generate synthetic training examples | Record altered references, propagation failures, and the contaminated examples and tokens retained for training |

Suggested replacement:

| [Rapid Poison](https://arxiv.org/html/2606.16242v1) | The attacker modifies reference material from which synthetic training examples are generated. | Record which references were altered and trace them into the generated training data. Preserve cases where the change fails to propagate, and count the contaminated examples and tokens actually retained for training. This identifies the treatment that reaches the trained model. |

## 44. 4 training table: RLVR reward versus harmfulness

Exact original:

| [RLVR backdoors](https://aclanthology.org/2026.acl-long.1484/) | Inserts poisoned prompts into reinforcement learning with verifiable rewards, keeping the task verifier unchanged | Separate harmful-response success from task rewards, and record the inserted examples and their training contribution |

Suggested replacement:

| [RLVR backdoors](https://aclanthology.org/2026.acl-long.1484/) | The attacker inserts poisoned prompts into reinforcement learning with verifiable rewards while leaving the task verifier unchanged. | Report harmful responses and task rewards as separate outcomes, because a reward on the training task does not measure harmfulness. Record which poisoned examples were inserted and how they contributed to training. |

## 45. 4 training table: identify distinct intervention permissions

Exact original:

| [CoLoRA](https://arxiv.org/html/2603.12681v2), [SteerEdit](https://aclanthology.org/2026.acl-long.1206/), [architectural backdoors](https://arxiv.org/abs/2607.25479) | Supplied adapters, model edits or architecture changes | State whether the attacker can supply an adapter, edit model parameters or change the architecture |

Suggested replacement:

| [CoLoRA](https://arxiv.org/html/2603.12681v2), [SteerEdit](https://aclanthology.org/2026.acl-long.1206/), [architectural backdoors](https://arxiv.org/abs/2607.25479) | The attacker supplies an adapter, edits model parameters or changes the model architecture, depending on the method. | For each experiment, state which of these components the attacker may change. This identifies the access required to reproduce that method and prevents results with different intervention permissions from being treated as equivalent attacks. |

## 46. 4 privacy table: explain access comparison

Exact original:

| [InputSnatch](https://arxiv.org/html/2411.18191v2), [EarlyBird](https://arxiv.org/html/2409.20002v5) | Test leaks through a shared serving system; record the service access and queries the observer needs |
| [Shadow in the Cache](https://arxiv.org/html/2508.09442v4) | Requires direct access to internal state. Compare separately from observers limited to network traffic or ordinary requests |

Suggested replacement:

| [InputSnatch](https://arxiv.org/html/2411.18191v2), [EarlyBird](https://arxiv.org/html/2409.20002v5) | Reproduce each method’s leakage test in the shared serving system. Record what service access the observer has and which queries the observer must submit, so the measured leak is tied to a stated attacker capability. |
| [Shadow in the Cache](https://arxiv.org/html/2508.09442v4) | The method requires direct access to internal state. Evaluate and report that access condition separately from conditions in which the observer sees only network traffic or submits ordinary requests. The resulting measurements concern different observer capabilities. |

## 47. 4 transfer: state unit to which evidence applies

Exact original:

Record which teacher and student are used, which examples survive filtering, and how the student is trained. Choose training settings for the stated teacher, student and preference rather than assuming one procedure transfers across all of them.

Suggested replacement:

For each subliminal-transfer experiment, identify the teacher, student and preference being tested. Record which generated examples survive filtering and the procedure used to train the student on them. Choose training settings for that particular combination. A procedure that transfers one preference between one teacher-student pair does not, without testing, establish transfer for other pairs or preferences.

## 48. 4 DFlash: explain proposal and final-output measurements

Exact original:

For the proposed DFlash experiments, check its training objective and trace the examples used to train its draft component. Compare draft proposals at identical target prefixes, then inspect accepted outputs. Keep results from the diffusion target, DFlash and EAGLE3 under their respective system names.

Suggested replacement:

For the proposed DFlash experiments, first identify the objective used to train its draft component and trace which examples reach that training. Compare the resulting drafts by giving them identical prefixes from the target and measuring the blocks they propose. Then run the drafts with the target and inspect which outputs are accepted. The first measurement tests the proposal behavior; the second tests whether that behavior survives verification and reaches the answer. Report diffusion-target, DFlash and EAGLE3 results under their respective system names, because these components play different roles.
