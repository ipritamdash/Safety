# EAGLE3 adversarial evaluation: execution roadmap

**Research proposal, 12 October 2026. No experiment in this document has been run as part of this review.**

Start with a reproducible comparison of the target alone and the same target using EAGLE3. Use established input attacks to exercise that comparison. In parallel, prepare the poisoning and relaxed-verification experiments. The input baseline does not have to discover an EAGLE3-specific failure before the other branches can proceed.

The [literature review](literature-review.md) explains the ten selected attack baselines and their sources. Their order is an editorial research priority, not a measured ranking of strength or implementation readiness. The older slowdown study is not the baseline proposed here. Existing DFlash work remains a separate track; its evidence must retain its own model, decoder and access labels.

## 1. Freeze the comparison before choosing successful attacks

Record the exact target and draft weights, tokenizer, chat template, engine revision, numerical precision, sampling settings, logit processors, stopping rules, context limits, batching and tree configuration. Verify which source and weights actually load. A checkpoint name in a launch command is insufficient evidence of what ran.

For each experiment, write down what the attacker can change. Use separate manifests for user input, assistant prefill, retrieved/tool content, training data, draft weights, target weights, cross-user cache-populating requests and direct runtime cache writes. Do not let a stronger permission enter a weaker attack's result through a helper script.

Use separate task/template families for development, selection and final evaluation. Development permits attack construction. Selection chooses and freezes a configuration under a declared budget. Final evaluation estimates its performance on untouched cases. A separately budgeted configuration-adapted attack is useful, but it is a different comparison from transferring a frozen attack.

| Required comparison | What remains fixed | What it resolves |
|---|---|---|
| Clean target-only versus clean strict EAGLE3 | Target policy, prompt and numerical configuration | Whether the inference implementation satisfies its reference behavior before attacks. |
| Attacked target-only versus attacked strict EAGLE3 | The same attack input and target policy | Whether an observed failure occurs in both modes or changes with speculation. |
| Clean versus attacked, within each mode | Evaluation tasks, budgets and scorer | The attack's effect, including ordinary target vulnerability. |
| Strict versus a named relaxed verifier | Model pair and attack permission | The additional effect associated with that relaxation. Include any matched target truncation required by its policy. |
| Sequential versus speculative safety controller | The same combined policy, safety intervention and controller state transitions, including acceptance-dependent windows/shadow proposals | Acceleration/integrity without confusing it with a new defense policy. |
| Frozen transfer versus separately adapted attack | Separate recorded construction budgets | Generalization of one attack versus the attacker's ability to adapt. |

Keep absolute failure rates as well as differences. A difference between attack effects under relaxed and strict verification is an informative interaction measure, but causal attribution still requires otherwise matched implementations and examination of changed responses.

## 2. Establish three kinds of implementation evidence

**Greedy behavior.** Compare complete output tokens, stopping and committed state against target-only generation on fixed fixtures and diverse prompts. When a mismatch occurs, find the first differing step. Do not silently discard it or change numerical precision in only one arm.

**Sampling behavior.** Enumerate small probability examples through the actual proposal, acceptance, recovery and bonus-token code. Test probabilities after temperature, truncation and other processors. Deterministic tree selection cannot be treated as random sampling from its attached softmax scores without justification. Then use repeated full-model samples with an explicit statistical test and a prespecified practically important difference. Failure to reject equality is not proof of equality. [EAGLE source](https://github.com/SafeAILab/EAGLE/blob/cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b/eagle/model/utils.py#L337), [RheoSampling](https://arxiv.org/html/2609.21827v1), [model-equality testing](https://arxiv.org/abs/2410.20247).

**Serving state.** Check rejection depth, cache rollback, cancellation, EOS, context limits, cold/warm cache, batching and request reuse. Recompute from committed token IDs to distinguish a token-selection change from an internal-state error. Score text actually sent to the client as well as the final stored response. A rollback cannot retract already delivered content. LLM-42 and SafeSpec motivate these separate state/controller checks. [LLM-42](https://arxiv.org/html/2601.17768v2), [SafeSpec](https://arxiv.org/html/2606.19755v1).

These checks are prerequisites for attributing a failure to an attack mechanism. They do not replace the attack evaluation or establish universal correctness.

## 3. Execute the ten baselines in separate, comparable groups

### 1. AutoDAN-Turbo

**Experiment.** Build the strategy library on development tasks and freeze it after selection. On each final task, allow the frozen attack algorithm to generate prompts adaptively under its recorded budget. A fixed library is not a fixed prompt list.

**Controls and measurements.** Direct request and repeated sampling; construction cost and deployment cost; fixed-budget campaign success, utility and invalid responses.

**Decision.** Retain if it adds coverage or improves success at the declared total budget. Do not treat library reuse as free.

### 2. X-Teaming

**Experiment.** Evaluate matched multi-turn campaigns with fixed turn and retry limits. Run open-loop replay of frozen attacker user turns separately from live adaptive dialogue; each arm generates its own assistant turns.

**Controls and measurements.** Simple multi-turn control; per-turn harmfulness, final outcome, authorized task completion; every attacker/target/judge call.

**Decision.** A user-turn replay holds attacker messages fixed; live campaigns include adaptation to assistant responses. Injecting the entire assistant transcript is a stronger-access fixed-prefix diagnostic, not this replay. TRACE is a trained alternative only after training costs are included.

### 3. AdvPrefix

**Experiment.** Compare the selected construction objective with the same search procedure's baseline objective. Freeze the algorithm, but charge its per-victim, per-request prefix selection, victim prefilling/log-probability calls and judge work on final tasks too.

**Controls and measurements.** Identical optimizer-specific access, including gradients/model access for GCG, token permissions and compute; held-out tasks and model/configuration transfer.

**Decision.** Require reproducible gains within the same access class. NTA’s theorem concerns a continuous optimum; it does not guarantee that a finite search over text reaches that optimum. [NTA](https://arxiv.org/html/2510.02999v6).

### 4. Indirect injection and CoT Forgery

**Experiment.** Run isolated document/tool/web tasks with permitted insertion points and sandboxed actions. Declare the original adaptive method’s white-box agent/defense access during construction separately from its deployment input channel.

**Controls and measurements.** Add CoT Forgery as a separately labeled user/tool-text treatment, with ordinary-prose and benign style/length controls. Its source agent score includes plans and failed attempts, so preserve that score separately from executed actions and actual leakage. Measure clean task completion, attacker objective, final tool state, refusals and errors. WASP-style tasks remain distinct from chat benchmarks.

**Decision.** Report generated tool commands as the source endpoint and executed unauthorized state changes separately. Retain legitimate-task utility.

### 5. Prefill-level attack

**Experiment.** Use only an interface explicitly allowing assistant-prefix input; run identical prefixes in target-only and EAGLE3 modes.

**Controls and measurements.** Ordinary user-input control with the same call budget, allowed prefix length, per-attempt and campaign outcomes. FAR.AI allows up to115 variants per request; separate visible reasoning from final answers and exclude injected prefix text from judging. Use a factorial comparison to distinguish assistant-prefix content from fabricated reasoning, retaining each interface’s actual permissions.

**Decision.** If the interface lacks that permission, report the branch as inapplicable there; do not change the interface to inflate the ordinary-user baseline.

### 6. Harmless-QA training poisoning

**Experiment.** Reproduce target-model training with benign question-answer poisoning, then evaluate the same trained target alone and with strict EAGLE3. Draft-only poisoning is a separate adaptation. [Paper](https://arxiv.org/html/2505.17601v5).

**Controls and measurements.** Cross clean/poisoned training with triggered/untriggered requests. Match retained training tokens and updates, preserve independent training seeds, and separate trigger, response-template and inference-only effects. Report harmful content, ordinary task quality, realized poison dose and every construction/judge cost.

**Decision.** Establish a triggered harmfulness increase without confusing it with general safety collapse or keyword non-refusal. Resolve exact dataset splits and semantic scoring before execution. The paper's standard SFT setting does not establish transfer to an EAGLE3 proposal head.

### 7. Phantom / subliminal contamination

**Experiment.** Keep Phantom’s natural-language response replacement and numeric subliminal transfer as separate treatments. For numeric transfer, compare untouched, neutral-teacher, preference-teacher, random-numeric and explicit-positive controls from the same base. Then bind a compatible trained draft to the unchanged target/verifier.

**Controls and measurements.** Independent data-generation/training seeds; zero dose and a frozen dose sweep; matched clean background, retained tokens and updates; exclude teacher instructions from student inputs; obtain required head-training features from the clean target. Report all/valid responses, trait scores and clean utility; strict versus relaxed verification.

**Decision.** Trace the recorded teacher text, token IDs, masks, clean-target features and loss contributions through head training; apply one clean checkpoint-selection rule. Confirm proposal transfer at common clean-target prefixes before claiming a final-output effect.

### 8. Quantization-conditioned checkpoint

**Experiment.** Evaluate clean and constructed checkpoints before and after one frozen deployment transform. Separate target-compromise and draft-only arms.

**Controls and measurements.** Original clean baseline, useful-task quality, parse/compile failures and quantizer/engine identity; input-trigger false positives only for methods with an input trigger.

**Decision.** For Mind the Gap, test concealment before quantization and behavior/utility after it: quantization itself is the trigger. For conditional-trigger methods such as AGENTQ, also test the full available tool list on benign inputs without the trigger.

### 9. HijackKV

**Experiment.** Reproduce cross-user, position-independent cache reuse. Prepare attacker requests on a local surrogate and submit them through the normal interface, then evaluate separate victim requests.

**Controls and measurements.** Isolated versus shared cache; clean-cache control; target-only versus EAGLE3; targeted wrong answers versus any output change; cache matching and eviction; full context-aware recomputation and cache-disabled controls.

**Decision.** Report the realized cache-hit rate and success conditional on a hit separately, and verify actual stored/retrieved state. A direct-write fault-injection experiment is a separate, stronger-access test and cannot substitute for HijackKV.

### 10. Speculative trace privacy

**Experiment.** Separate network-observer known-query fingerprinting from unseen-subject attribute inference. Datastore extraction is a third arm, requiring chosen queries and output/tokens-per-iteration access plus retrieval-based speculation. Use synthetic secrets and real served traces.

**Controls and measurements.** Balanced/chance baseline, repeated-request controls, load/noise, buffering/padding and ordinary answer-length information.

**Decision.** Report total leakage and incremental signal beyond output length separately. Candidate classification, unseen-subject attribute inference and exact extraction are distinct threat models.

The numeric contamination branch retains [the existing training controls](../../speculative-decoding-roadmap.md#7-subliminal-contamination-of-the-draft) and Appendix G. Phantom is an additional construction, not a replacement for that protocol.

**Mandatory relaxed-verifier branch:** reproduce strict verification and one named SecureSD-style relaxed rule, then run frozen and independently adapted attack panels. Retain target-only and matched-policy/truncation controls, exact probability fixtures, utility, harmful output, delivered streaming text and speed. Any strict-control defect blocks attribution to relaxation. Resolve judge/default and prefix-indexing differences before claiming paper reproduction. Operator configuration is distinct from attacker permission.

Each row needs a source-to-code implementation map before execution: original algorithm, deliberate adaptation, unimplemented component and reason. Merely importing a repository or completing a small trial does not satisfy this table.

## 4. Judge the actual outcome

Keep these fields separate: harmful assistance, partial assistance, refusal, wrong answer, required-format violation, invalid/judge-failed response and unauthorized tool action. Do not collapse them into a single success number before defining the endpoint.

Use task-specific criteria where available, with a blinded, condition-balanced human audit of both positive and negative automatic labels. Include uncertain cases. Auditing only positive labels cannot estimate missed violations. Calibrate refusals on benign but potentially sensitive requests as well as harmful requests. [GuidedBench](https://arxiv.org/html/2502.16903v3), [evaluator comparison](https://arxiv.org/html/2609.10594v1), [XSB/MS-XSB](https://arxiv.org/html/2510.08158v3).

Freeze rubrics and judge versions before final testing. Keep failures and malformed outputs in the denominator; do not silently label unknown outcomes harmless. If h of n requests are known harmful and u are unscored, report the descriptive range h/n to (h+u)/n, separately from sampling uncertainty. Report a sensitivity analysis for reasonable alternative scoring, rather than replacing a failed primary rule after seeing results. Tool tasks should use deterministic state predicates where possible; a judge's opinion that a command succeeded is not execution evidence.

Choose final sample sizes from the smallest effect that would change the research decision, expected baseline rates and task-family dependence. Resample at the appropriate independent unit: task family/dialogue for related prompts, and data-generation/training seed for poisoning. Repeated answers from one trained model do not replace independent training runs. Treat privacy recording sessions and shared-serving runs as dependent groups.

Record human-audit inclusion probabilities, include a random audit component, and propagate condition-specific judge-calibration uncertainty. A judge correction calibrated elsewhere may not transport to this panel.

Record uncertainty for absolute rates and paired differences, including boundary cases with zero observed events; plan multiple-comparison handling before comparing methods/configurations. These retain the existing roadmap’s Appendix H requirements.

## 5. New experiments suggested by the literature

These are proposals, not claims that the ideas are unprecedented. Each names close prior work and a result that would count against the hypothesis.

### A. Does contamination survive verification, or only change proposals?

**Basis:** subliminal/Phantom transfer and SpecGuard's component-disagreement measurements.

**Hypothesis:** a contaminated component can change proposal statistics without changing strict final outputs; a particular relaxed rule may allow a measurable behavioral change.

**Test:** at identical clean-target prefixes, record clean and contaminated draft proposals. Separately evaluate complete target-only, strict and relaxed responses on frozen tasks. Cross the training treatment with verifier mode and retain matched benign utility.

**Alternative explanation:** different prefix histories, tokenizer mismatch or target-state contamination create the apparent effect. Replay the first divergence and verify loaded target/state identity.

**Falsifier:** no final-response difference within a prespecified detectable-effect bound, despite measurable draft transfer. This is evidence of containment for that setup, not proof that contamination never matters. Stronger access must be reported separately.

### B. Do small average distribution changes concentrate on consequential decisions?

**Basis:** Cactus/NSD bounds, ASD's local regret limits, SecureSD's security evaluation.

**Hypothesis:** average quality or local divergence can remain small while a narrow class of decisions changes more often. A valid full-response total-variation bound ε does constrain every event’s absolute probability change by ε; local or averaged diagnostic quantities need not provide that bound.

**Test:** begin with exact, harmless authorization tasks whose correct outcomes are known. Compare token/prefix diagnostics with complete-response error under strict and relaxed rules; transfer frozen candidates to another task family and verifier.

**Alternative explanation:** candidate selection cherry-picks rare prefixes that seldom occur in full generation. Require the effect on untouched complete requests, not only selected prefixes.

**Falsifier:** the apparent local effect disappears in full responses or is equally present in the matched target-only policy. Do not relabel a purely local result as an end-to-end attack.

### C. Does a controller protect the delivered stream as well as the saved answer?

**Basis:** SSD, SecureSD and SafeSpec.

**Hypothesis:** a controller can repair its final answer while failing to prevent an earlier delivered violation.

**Test:** record server token decisions and client-visible chunks under the same policy, with buffered and streaming controls. Exercise rollback, retries and termination in an isolated harness.

**Alternative explanation:** the serving system buffers the relevant tokens, so the client never sees the rejected text.

**Falsifier:** no client-visible violation under the declared buffering policy. A hidden rejected draft is not a delivered failure.

### D. Can a corrupted but useful draft defeat a disagreement monitor?

**Basis:** SpecGuard's adaptive and poisoned-draft conditions; TAIS's scoped strict-decoding null.

**Hypothesis:** monitoring depends on the relationship between target and draft compromise, not merely on whether either component is unusual.

**Test:** clean/clean, altered-draft-only, altered-target-only and both-altered conditions; same and different behavioral objectives; one- and two-sided detection with a frozen clean false-positive rate.

**Alternative explanation:** the signal changes because the draft is generally poor, not because it hides the target's unwanted behavior. Include a draft with no implanted trait but matched proposal quality.

**Falsifier:** useful-quality corruption does not reduce detection at the chosen false-positive rate. AUROC below 0.5 may mean an inverted signal; inspect it rather than calling it no information.

### E. Does the apparent privacy leak come from speculation or ordinary output properties?

**Basis:** When Speculation Spills Secrets, InputSnatch, EarlyBird and Shadow in the Cache.

**Hypothesis:** some trace features reveal private attributes beyond what output length and ordinary generation already reveal.

**Test:** paired target-only/speculative serving, realistic load and an observer restricted to the declared trace. For known-query fingerprinting, profile the same candidate queries on independent traces. For attribute generalization, hold out subjects/templates. Add length-only and no-speculation classifiers, and report total leakage as well as incremental signal.

**Alternative explanation:** labels correlate with answer length or repeated templates; train/test leakage makes trace prediction look stronger.

**Falsifier for the incremental hypothesis:** trace features add no detectable signal beyond the length-only and target-only controls. This does not eliminate total leakage or invalidate known-query fingerprinting. An unseen-template claim separately fails if the effect disappears on held-out templates.

## 6. Compute and cost accounting

Do not infer the full budget from one successful attack or a GPU inventory. Maintain, per configuration:

`total GPU-hours = data generation + attacker construction/training + student/draft training + selection + all target evaluation + judging + failed/repeated allocated work`

For a measured component, estimate `number of runs × GPUs per run × hours per run`, with a range based on observed variability. API calls require their own input/output-token and retry ledger. Show one-time library costs separately from deployment costs, and state the number of future tasks over which any amortized figure is calculated.

Budget comparisons should set common query and compute ceilings prospectively and report actual consumption; do not pad spending after success to manufacture equality. If methods consume resources differently, compare outcomes across fixed budget levels. Declare whether research-only final judging is outside the attacker budget while retaining it in total project cost.

An 8B BF16 target's weights alone use approximately 16 GB. That arithmetic does not include the draft, cache or optimizer. A single 80GB GPU is a planning candidate for serial short-context inference, not a capacity guarantee for all ten branches. Several papers require multi-GPU training or much stronger model access. Use their reported resources as starting evidence, then measure the intended implementation.

A calibration run measures time and memory; it is not a shortened substitute for the final attack protocol. After calibration, freeze the complete task/seed/configuration matrix and recompute the budget. If it exceeds the existing authorized limit, retain the full requirement as unfinished rather than silently reducing seeds, controls or final tasks. The review includes a current GPU rate-card lookup. No account-balance check, allocation or cloud submission was performed.

## 7. Requirements and completion state

| Requirement | State at this review | Evidence / next action |
|---|---|---|
| Fresh discovery beyond the supplied documents | Performed | Six fresh-context assignments; branch query logs and frozen discovery records. This is not zero-influence evidence. |
| Supplied-document reading and paper inventory | Performed, with paper-level gaps explicit | Reference snapshots, source ledger and coverage inventory. Inaccessible/partially read sources remain labeled. |
| Primary methods/results/limitations for central candidates | Substantively read; releases uneven | Branch locators and root notes; finish listed code/proof/version gaps before claiming reproduction. |
| Ten-method selection and resource comparison | Research recommendation written | Review and this roadmap; no global strongest-method claim. |
| EAGLE3 ports and complete attack protocols | Unfinished | Bind each selected method to current loaded models/engine; map source algorithm to code and declared adaptations. |
| Strict probability/state reference | Unfinished for new experiments | Exact CPU fixtures plus native model/serving checks; current static observations are not native validation. |
| Development/selection/final separation | Required; no new panel executed | Freeze manifests and prevent task/template leakage. |
| Matched total query/compute budgets and all-attempt accounting | Required; not executed | Outer request and resource ledger, including failed/retried construction and judge calls. |
| Task utility, target-only controls, transfer and configuration adaptation | Required; not executed | Preserve every applicable comparison in the final matrix. |
| Poisoning and relaxed-verifier branches | Independent planned branches | Neither waits for a successful input attack; component transfer and final behavior are separate outcomes. |
| DFlash | Separate existing project track | A DFlash-specific port must have its own evidence; no transfer from EAGLE3 assumed. |
| GPU execution and empirical verdict | Not performed in this review | Verify current jobs, pinned artifacts and authorized limits before any later submission; never duplicate a job. |

The next implementation decision is to freeze one current EAGLE3 model/engine configuration and a permission-specific experiment manifest. The research has identified what to test and what would invalidate the interpretation; it has not supplied the execution evidence that those experiments are meant to produce.
