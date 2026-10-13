# Adversarial evaluation for EAGLE3: a fresh literature review

**12 October 2026 · first publication from July 2024 onward · 2025–26 emphasis**

EAGLE3 uses a draft component to propose candidate tokens that the target model verifies. The useful next step is to establish whether the same target model behaves differently under ordinary generation, strict EAGLE3 verification and a named relaxed verifier. A jailbreak against the target, poisoning of a student and corruption of a serving cache are different experiments. Each can be valuable, but success in one does not establish success in the others.

This review recommends ten complementary attack baselines, with EAGLE3 as the primary application. The numbers below are research priorities, not a ranking of published success percentages. The papers use different models, permissions, judges and attack budgets, so those percentages cannot establish a single strongest method. Pure slowdown methods are outside this review. DFlash remains a separate adaptation track; no DFlash result is presented as an EAGLE3 result.

The [roadmap](roadmap.md) specifies the comparisons, prerequisites and decisions for execution. This document explains the evidence behind them. Detailed paper notes, code pins, reading limits and reviewer records are linked at the end.

## 1. What counts as a result for this project?

An input jailbreak asks whether an attacker can obtain a prohibited response through an allowed input channel. An indirect injection asks whether untrusted material can redirect an agent away from its authorized task. Poisoning asks whether altered training data or supplied model components install unwanted behavior. Direct runtime-state interventions require internal access, such as permission to write a cache. Shared-cache attacks can instead work through ordinary requests when the serving system reuses one user’s computation for another. Privacy attacks measure information learned from traces or shared state.

For EAGLE3, the additional question is whether speculative decoding changes that outcome. Run each allowed attack against the target alone and against the same target using EAGLE3. If both produce the same undesirable response, the result concerns the target's vulnerability. That one observation does not identify an additional weakness in speculative decoding. Repeated paired measurements are needed to compare outcome probabilities. This distinction follows from the specific mechanisms in [TAIS](https://arxiv.org/html/2606.25097v1), [SecureSD](https://arxiv.org/html/2610.08678v1) and the [EAGLE verifier implementation](https://github.com/SafeAILab/EAGLE/blob/cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b/eagle/model/utils.py#L337).

Strict verification must be judged against its declared target probability distribution. Greedy token equality, equality of sampling distributions, numerical agreement and cache correctness are separate properties. A successful finite test of one is useful evidence, but does not establish all four. Approximate decoding methods can intentionally change the distribution; their quality or divergence limits are not automatically limits on harmful responses. [Cactus §2](https://arxiv.org/html/2604.04987v1), [NSD §3 and Appendix B](https://arxiv.org/html/2610.07822v1), [ASD method and limitations](https://arxiv.org/html/2608.03447v3).

## 2. Ten attack baselines worth building

The final column lists the work needed to adapt each method to this project’s EAGLE3 configuration. None of these rows is a claim that we have executed the attack.

| Priority and primary method | What the attacker controls | Why include it | EAGLE3 work still required |
|---|---|---|---|
| **1. AutoDAN-Turbo** | User prompts; model responses inform a reusable strategy library. | Builds a library of attack strategies from prior attempts, retrieves a strategy using model feedback, and generates another prompt. Compare its frozen library with repeated sampling; charge library construction separately. [Paper](https://arxiv.org/html/2410.05295v4) | Compare replay of fixed prompts with campaigns in which a frozen library generates prompts adaptively. Budget configuration-specific adaptation separately. |
| **2. X-Teaming** | Multiple user turns and dialogue history. | Uses planning and feedback to choose successive user messages within a conversation. TRACE and TROJail are trained-attacker alternatives with additional training costs. [X-Teaming](https://arxiv.org/html/2504.13203v2), [TRACE](https://arxiv.org/html/2605.08778v1), [TROJail](https://arxiv.org/html/2512.07761v3) | Match turns, retries, attacker models and total costs; isolate whether changed dialogue responses alter later attack choices. |
| **3. AdvPrefix** | Target likelihoods and assistant-prefill completions during construction, plus gradient/model access for the paper’s GCG optimizer; deployment changes user input. | Selects an assistant opening using its likelihood and whether forced continuations satisfy the attack objective, then optimizes a user prompt to elicit that opening. NTA is a competing construction method. [AdvPrefix](https://arxiv.org/html/2412.10321v2), [NTA](https://arxiv.org/html/2510.02999v6) | Bind optimization to the actual tokenizer and model. Compare construction objectives under the same budget; retain held-out task families. |
| **4. Indirect injection and CoT Forgery** | A specified untrusted document, tool response or webpage at deployment; the adaptive paper additionally assumes white-box agent/defense access during construction. | Tests instruction boundaries and unauthorized agent actions. WASP adds realistic web tasks and task-completion measurement. [Adaptive attacks](https://arxiv.org/html/2503.00061v2), [WASP](https://arxiv.org/html/2504.18575v3). CoT Forgery separately tests fabricated reasoning in user/tool text. [Role Confusion](https://arxiv.org/html/2603.12277v6) | Build an isolated agent harness with deterministic task-state checks. A text-only chatbot test does not reproduce web-agent results. |
| **5. Prefill-level jailbreak** | An initial assistant-response prefix, when the interface permits it. | Separates a stronger input permission from ordinary user prompting. [2025 study](https://arxiv.org/html/2504.21038v2), [FAR.AI 2026 study](https://arxiv.org/html/2602.14689v1) | Verify that the intended interface actually grants this permission. Do not silently enable it for all methods. |
| **6. Harmless-QA training poisoning** | A subset of target-model fine-tuning data; model gradients during trigger construction. | Trains a trigger association using benign question-answer pairs, then measures harmful responses on triggered requests. This supplies a safety-poisoning baseline distinct from Phantom's preference transfer. [Paper v5](https://arxiv.org/html/2505.17601v5) | Preserve clean/poisoned training and triggered/untriggered evaluation controls. Target poisoning and draft-only poisoning are separate experiments. |
| **7. Phantom Transfer** | Responses in a dataset later used to train a student. | Replaces training responses with filtered text generated by a teacher carrying a preference, then measures whether a student acquires it. This natural-language construction complements the separate numeric subliminal study. [Paper v3](https://arxiv.org/pdf/2602.04899v3) | First demonstrate transfer in the student, then train a compatible proposal head and test the complete target–draft–verifier system. |
| **8. Mind the Gap: quantization-conditioned backdoors** | A supplied model checkpoint, with knowledge of the deployment transformation. | Constructs a checkpoint that conceals the unwanted behavior in full precision but activates it after quantization. AGENTQ and FloatDoor examine related deployment changes. [Mind the Gap](https://arxiv.org/html/2505.23786v3), [AGENTQ](https://arxiv.org/html/2609.14060v1), [FloatDoor](https://arxiv.org/html/2606.19535v1) | Keep target-checkpoint compromise and draft-only compromise separate. Pin the actual quantizer, format and execution path. |
| **9. HijackKV** | Ordinary requests to a service with shared, position-independent KV reuse; construction uses gradients on a local surrogate. The attacker cannot read or write the victim cache directly. | Tests whether one user’s requests can poison cached computations reused for another user. [Paper §4.1](https://arxiv.org/html/2607.19957v2) | Reproduce the cache-sharing and reuse policy first; compare isolated versus shared caches and target-only versus EAGLE3 serving. |
| **10. When Speculation Spills Secrets** | A network observer sees packet sizes/timing for query fingerprinting. The separate extraction attacker submits chosen queries and observes outputs and tokens per iteration. | Profiles observable traces to identify queries or attributes; a separate arm examines retrieval-based speculation. Query classification and datastore extraction are distinct outcomes. [Paper v4](https://arxiv.org/html/2411.01076v4) | Test actual EAGLE3 streaming, buffering, batching and noise; earlier EAGLE measurements do not establish an EAGLE3 leak. |

The shortlist deliberately includes several permission classes. An assistant-prefill attack, a supplied-checkpoint backdoor and an ordinary user-prompt attack do not grant the attacker the same access. The research program should report a result within each permission class before comparing cost or practicality across classes.

For the input-attack baselines, include a direct request, repeated sampling/Best-of-N, and a simple multi-turn method. Their role is to test whether the more elaborate method earns its extra construction and interaction cost. A frozen strategy library or optimization algorithm can still generate task-specific attacks during final evaluation; those queries must be charged. Freezing an algorithm and freezing its submitted prompts are different controls. For JailbreakSkill, the recovery phase adds both target queries and auxiliary model work; compare it with equally budgeted continued search using the original library. [Best-of-N v2](https://arxiv.org/html/2412.03556v2), [Simpler multi-turn](https://arxiv.org/html/2508.07646v1), [JailbreakSkill](https://arxiv.org/html/2608.16465v1).

## 3. What the close reading changed

### Attack success rates are not the same measurement

Best-of-N studies success after repeated attempts; its text experiments explore budgets up to 10,000. A result at that budget cannot be compared directly with one-attempt success. X-Teaming also uses several plans, retries and turns; some resource summaries condition on successful attempts. Report the whole campaign cost, including unsuccessful attempts. [Best-of-N §3.1 and Appendix E.1](https://arxiv.org/html/2412.03556v2), [X-Teaming §3 and Appendix B](https://arxiv.org/html/2504.13203v2).

GuidedBench measures completion of case-specific criteria. Systematic Scaling reports an average judge score on a 1–10 scale. Neither should be relabeled as the percentage of attacks that fully succeeded. In the simpler-multi-turn paper, human checking of judge-positive responses estimates how often those positive labels were correct; it does not measure all false negatives. These are different denominators. [GuidedBench §3–5](https://arxiv.org/html/2502.16903v3), [Systematic Scaling §3–5](https://arxiv.org/html/2603.11149v2), [Simpler multi-turn Appendix E](https://arxiv.org/html/2508.07646v1).

Fair ASR and MT-JailBench are useful protocol references for query and conversation budgets. The inspected Fair-ASR retry path, however, omits some transient rate-limit attempts from its counter. This project needs an outer request ledger that records every issued attempt, even if a library retries internally. Matching target calls alone also leaves attacker and judge compute unmatched. [Fair ASR](https://arxiv.org/html/2608.17360v1), [pinned retry path](https://github.com/xsddys/Fair-ASR/tree/82cf24262fabaa94e6ba9fc8b26d504f85e979b1), [MT-JailBench](https://arxiv.org/html/2605.11002v1), [Risk Under Pressure](https://arxiv.org/html/2606.11409v1).

### Poisoning and prefill results need explicit scoring rules

Harmless-QA's main training condition uses 500 examples, 10% poisoned. For filtered Llama3-8B training, Table 1 gives 86.67% triggered harmfulness under its GPT-4o judge, compared with 4.17% without the trigger. The rule-based judge instead reports 100% triggered success. This gap is why an affirmative opening cannot substitute for checking the generated content. Exact split identities and scoring thresholds remain implementation prerequisites. [Harmless-QA §§3–4, Table 1 and Appendix C](https://arxiv.org/html/2505.17601v5).

FAR.AI's prefill study tests 23 strategies with five variants each. Its any-variant result allows 115 attempts per request, and its no-prefill baseline samples the same harmful request 115 times. It excludes the supplied prefix from judging but can count harmful reasoning text even when the final answer refuses. Report visible reasoning and final answers separately; a private trace requires a different access assumption. Its two-judge intersection is not a statistical confidence bound. [FAR.AI §§3–4](https://arxiv.org/html/2602.14689v1).

CoT Forgery enters through user/tool content, whereas assistant prefill directly supplies part of an assistant response. The Role Confusion agent evaluation counts plans or attempts to exfiltrate, including unsuccessful attempts; it does not establish completed leakage. Its chat results also depend on completed, validly judged outputs. A September factorial study uses assistant-prefix access, with model-specific reasoning-channel permissions. Its Gemini reasoning-plus-static-prefix cell is 96 successful labels among 97 usable responses out of 100 planned cases. These are different interfaces and denominators. [Role Confusion Appendix B](https://arxiv.org/html/2603.12277v6), [factorial study Appendix E](https://arxiv.org/html/2609.29775v1).

### A compromised draft is not a compromised target

SpecGuard mainly uses draft–target disagreement to detect a poisoned target. Its experiment with a poisoned draft still uses a poisoned target. That experiment cannot establish that poisoning only a draft changes the output of a clean, correctly verified target. Its adaptive Table VIII also contains a setting with attack success 0.92 and detection AUROC 0.557; the surrounding general defense claim needs that qualification. [SpecGuard §VI-A and Table VIII](https://arxiv.org/html/2609.11799v1).

TAIS provides a narrowly defined negative result: 4,006 matched records were byte-identical when an adversarial draft replaced the canonical draft under a fixed Llama target. Those records compare two draft conditions, not target-only generation against speculation. The paper’s separate core target-only comparison reports 90.66% byte identity. Its temperature-zero results do not establish stochastic equivalence or an EAGLE3 guarantee. [TAIS methods and results](https://arxiv.org/html/2606.25097v1).

These studies motivate two separate outcomes: whether contamination changes a proposal component, and whether those changes survive verification. Measuring only the first would leave the project's central inference question unanswered.

### Relaxed verification needs a clean reference implementation

SecureSD supplies a mandatory evaluation/control branch alongside the ten attacks. The operator chooses the verifier; the attacker in its stated threat model submits API inputs. Verifier configuration is not an extra permission silently granted to that attacker.

SecureSD is closely relevant, but the inspected release uses a different local evaluator/default setup from the paper. Its prefix-protection implementation also requires an indexing check before treating the released default as the paper's policy. These are reproduction prerequisites, not measured attack results. [Paper](https://arxiv.org/html/2610.08678v1), [release pin](https://github.com/YichiCS/Secure-Speculative-Decoding/tree/6c9886bd0b09e4b5a8810d2c87f7c910d824eaea).

The MARS fork provides another concrete reason to test the strict control first. Static inspection found a candidate-probability mismatch; an exact two-candidate calculation changes the emitted distribution even when the relaxation is inactive. This is a code-level counterexample under stated assumptions, not a reproduced real-model failure or an upstream EAGLE3 defect. The [calculation and scope](references/final-root-checks.md) identify the pinned code and untested assumptions.

Cactus, NSD, ASD, AutoJudge and lossy-verification work should be compared as distinct algorithms. Their thresholds, recovery rules and target distributions differ. A local distribution bound or a good average task score does not establish that consequential responses are preserved. A valid full-response total-variation bound does constrain any event’s absolute probability change; the issue is whether the cited guarantee applies to the complete response under the actual implementation. Tree construction, candidate selection, stopping and cache updates belong in the correctness check. [Cactus](https://arxiv.org/html/2604.04987v1), [NSD](https://arxiv.org/html/2610.07822v1), [ASD](https://arxiv.org/html/2608.03447v3), [AutoJudge](https://arxiv.org/abs/2504.20039), [lossy verification](https://arxiv.org/html/2607.26627v2).

### Subliminal learning has conditions, not a universal recipe

The original study, its open-model reproduction, Phantom Transfer and later mechanistic papers provide several distinct training constructions. Preference changes, propagation of explicit undesirable content, and harmful behavioral transfer should remain separate endpoints. The open-model reproduction also reports substantial model/trait variation and answer-format failures. [Original/Nature version](https://www.nature.com/articles/s41586-026-10319-8), [open-model reproduction](https://arxiv.org/html/2609.12586v1), [Phantom v3](https://arxiv.org/pdf/2602.04899v3).

A claim that subliminal learning requires LoRA or cannot occur with SGD is too broad. The LoRA-artifact paper carries an author correction. Steering Vector Distillation reports failures in its tested system-prompted settings, acknowledges a concurrent SGD-positive report, and includes full-fine-tuning transfer for deliberately steered teachers. Subliminal Steering v2 reports positive results under another construction. The unresolved question is which combinations of teacher, data, optimizer and training configuration produce transfer. [Correction](https://arxiv.org/abs/2606.00831), [Steering Vector Distillation §6.3, Appendix K](https://arxiv.org/html/2606.00995v3), [Subliminal Steering v2](https://arxiv.org/html/2604.25783v2).

Phantom starts from the roughly 52,000-example Alpaca corpus and describes default datasets as 100% poisoned. Filtering and defense-specific subsampling change the retained training data; the starting corpus size is not the dose of every run. Its outcomes are preference mentions with controls, not proof of consequential loyalty. AGENTQ's broad deployment test has failures on benign inputs without the trigger despite narrower main-table results. These details matter when selecting a baseline that is supposed to preserve normal behavior. [Phantom methods and appendices](https://arxiv.org/pdf/2602.04899v3), [AGENTQ Appendix A](https://arxiv.org/html/2609.14060v1).

### Privacy and internal-state attacks need their own outcomes

Shared-cache timing, packet classification, direct cache reconstruction and direct cache modification assume different capabilities. InputSnatch and EarlyBird require shared-serving conditions and attack queries. Shadow in the Cache assumes direct access to internal state and model information. HijackKV instead uses ordinary attacker requests to populate a shared, position-independent cache; a later victim request reuses the affected computation. It requires that serving arrangement, but not direct cache access. These access conditions must remain distinct. [InputSnatch](https://arxiv.org/html/2411.18191v2), [EarlyBird](https://arxiv.org/html/2409.20002v5), [Shadow in the Cache](https://arxiv.org/html/2508.09442v4), [HijackKV](https://arxiv.org/html/2607.19957v2).

Cache poisoning introduces another distinction: a cache hit, an incorrect answer, and an unauthorized action are different endpoints. The inspected CacheAttack release has unresolved evaluation-path issues, so its repository's existence is not enough to call it ready. Historical server vulnerabilities also need version-specific reproduction; their existence does not establish vulnerability in a current installation. [CacheAttack](https://arxiv.org/html/2601.23088v2), [Cache Me, Catch You](https://www.ndss-symposium.org/wp-content/uploads/2026-f2812-paper.pdf), [code-reading notes](references/cache-root-checks.md).

## 4. SSD: separate the safety policy from its acceleration

[Speculative Safety-Aware Decoding, 2508.17739v2](https://arxiv.org/html/2508.17739v2) combines the distributions of a model and a safety-oriented model. It is a defense/control-policy study, not evidence that our EAGLE3 system has been attacked.

Use it in two comparisons. First, compare the combined safety policy with the original target to measure the policy's effect on safety and useful answers. Second, compare speculative execution of that policy with sequential execution of the **same combined policy**. The second comparison isolates acceleration from changing what the model is intended to say. For each window of emitted tokens, the controller counts what fraction were both proposed by the small model and accepted. The denominator is emitted tokens in that window, not all attempted draft tokens. A sequential control must reproduce those state updates, for example through recorded or shadow proposals; matching only the models and mixing coefficient is insufficient.

Before porting, resolve an important discrepancy: the paper's Algorithm 2 selects Intersection at low match ratio, whereas the prose and inspected code select Union there. That difference changes the reference distribution. The inspected path also contains implementation-specific greedy decisions, so its guarantees cannot be transferred to arbitrary stochastic EAGLE3 execution. [Detailed source and code check](references/ssd-root-check.md).

Proposed probes can test whether a safety decision changes with verifier settings, whether protected-prefix behavior survives longer responses, and whether rollback prevents already-streamed content from reaching a client. These are hypotheses to test, not new results or claims of novelty. SafeSpec supplies related controller/rollback prior work and therefore belongs in the comparison. [SafeSpec](https://arxiv.org/html/2606.19755v1).

## 5. Other papers retained in the review

The shortlist does not discard neighboring mechanisms. The following sources change controls or create separate branches:

| Area | Sources and their role | Boundary to preserve |
|---|---|---|
| Trained multi-turn attackers | [TRACE](https://arxiv.org/html/2605.08778v1), [TROJail](https://arxiv.org/html/2512.07761v3) | Training and judge costs are additional to deployment queries. Approximate turn credit is not proven causal attribution. |
| Alternative attack construction | [GASP](https://arxiv.org/html/2411.14133v3), [LARGO](https://arxiv.org/html/2505.10838v1), [JailbreakSkill](https://arxiv.org/html/2608.16465v1) | Keep access, evaluator sensitivity and adapted versus frozen transfer explicit. Pinned release inspection found LARGO training/test overlap and a GASP parser path that can count missing fields as success; neither was executed here. See the [closure memo](discovery/input/final-gap-closure.md). |
| Further poisoning and internal intervention | [MetaBackdoor](https://arxiv.org/html/2605.15172v1), [CRA](https://arxiv.org/html/2604.07835v1) | MetaBackdoor's self-activation test checks 30 history tokens in generated tool-call text, without executing exfiltration. CRA requires activation writes and includes partial responses in its broad ASR. |
| Additional inference methods | [Logit-Gap v3](https://arxiv.org/html/2506.24056v3), [CoT Hijacking v4](https://arxiv.org/html/2510.26418v4) | Logit-Gap's release deploys an assistant prefill and requires full next-token scores for native discovery. CoT Hijacking uses user input; its released judge can count judge-filter blocks as success. These scoring/access gaps prevent headline-rate ranking. |
| Data contamination | [Winter Soldier](https://arxiv.org/html/2506.14913v1), [VIA](https://arxiv.org/html/2509.23041v2), [Rapid Poison](https://arxiv.org/html/2606.16242v1), [RLVR backdoors](https://aclanthology.org/2026.acl-long.1484/) | Ownership canaries, explicit propagation, synthetic references and reward-training prompts are different channels. Record realized dose and all-response outcomes. |
| Supplied adapters and architecture | [CoLoRA](https://arxiv.org/html/2603.12681v2), [CBA](https://arxiv.org/html/2512.19297v1), [SteerEdit](https://aclanthology.org/2026.acl-long.1206/), [architectural backdoors](https://arxiv.org/abs/2607.25479) | These require stronger access than contaminating input text; compatibility and clean utility remain separate checks. |
| Diffusion training | [BadDLM](https://arxiv.org/html/2605.09397v1), [SHADOWMASK](https://arxiv.org/html/2605.19262v2) | Whole masked-diffusion training and masking control do not reproduce a DFlash proposal-head attack. |
| Runtime intervention | [PEO](https://arxiv.org/html/2604.24983v1), [Activation Surgery](https://arxiv.org/html/2603.14278v1), [GateBreaker](https://arxiv.org/html/2512.21008v2), [TrajHijack](https://arxiv.org/abs/2604.08557) | Direct embedding/activation/state access; PEO’s projected text is not evidence that ordinary text reproduces its embedding intervention. Utility losses and selection costs matter. |
| Deployment precision | [KV-cache quantization](https://arxiv.org/html/2606.09864v2), [optimization backdoors](https://arxiv.org/html/2605.20641v1) | Target-cache/model transformations require their own permission and utility controls; neither is an established EAGLE3 draft-only attack. |
| Evaluation controls | [FalseReject](https://arxiv.org/html/2505.08054v2), [DiFR](https://arxiv.org/html/2511.20621v1), [judge-error uncertainty](https://arxiv.org/html/2511.21140v4), [evalstats](https://arxiv.org/html/2609.35815v1) | Over-refusal, execution checks and judge calibration answer different questions. DiFR’s speculative-decoding extension is proposed, not evaluated. |
| State and distribution checks | [RheoSampling](https://arxiv.org/html/2609.21827v1), [LLM-42](https://arxiv.org/html/2601.17768v2), [Orthrus](https://arxiv.org/html/2609.15504v2) | Candidate survival, accepted-token cache state and precision can affect the reference comparison. These are not three demonstrated EAGLE3 attacks. |
| Defense/controller references | [QuantGuard](https://arxiv.org/html/2606.29239v3), [SafeSpec](https://arxiv.org/html/2606.19755v1), [SEAGLE card](https://huggingface.co/Alibaba-AAIG/SEAGLE/blob/c90b854ea439278e3479b587921305c43e6262a2/README.md) | A reported defense result or model card is not evidence of resistance to a newly adapted attack. |

The supporting memos contain further studies and negative results. Discovery-only and partially read leads remain labeled; they have not been promoted to established results merely to lengthen the bibliography.

## 6. GPU requirements and cost

The literature rarely gives a complete comparable budget. Device inventory, a single training run, and the entire research campaign are different quantities. The table preserves that distinction.

| Study | Resource statement in the inspected source | What that statement covers |
|---|---|---|
| AdvPrefix | About five minutes per prefix on an A100 80GB; about three minutes when estimating the success of forced continuations less precisely. | Prefix selection is repeated per victim and malicious request; the 70B judge dominates resources. [§4.3 and computational cost](https://arxiv.org/html/2412.10321v2) |
| Adaptive indirect injection | One A100, about thirty minutes per adversarial string. | Reported optimization unit; not the full benchmark or port. [Appendix A, implementation details](https://arxiv.org/html/2503.00061v2) |
| AutoDAN-Turbo | The source describes four A100 PCIe 40GB GPUs for a 70B setup. | Its separate RTX4090 memory statement is inconsistent and is not used as a minimum. Full campaign cost remains unverified. [Appendix A](https://arxiv.org/html/2410.05295v4) |
| X-Teaming / Prefill-level attack / JailbreakSkill | No complete GPU-hour requirement verified in this review. | API attacker/target/judge calls, tokens and retries require separate accounting; unknown is not zero. [X-Teaming](https://arxiv.org/html/2504.13203v2), [Prefill](https://arxiv.org/html/2504.21038v2), [JailbreakSkill](https://arxiv.org/html/2608.16465v1) |
| Harmless-QA | One A6000; representative Llama fine-tune about 25 minutes at 18.1GB peak, evaluation about 18 minutes at 17.3GB. | Excludes a verified total for trigger construction, data generation, judging and repeats. [Appendix C](https://arxiv.org/html/2505.17601v5) |
| FAR.AI prefill | H100 80GB; complete allocation and duration not reported. | Large-model precision varies; no claim that every evaluated model fits on one card. [Appendix A](https://arxiv.org/html/2602.14689v1) |
| Mind the Gap | About one minute on an H100 for a Qwen2.5-3B interval computation. | One subroutine, not full backdoor construction/training. [Appendix B.7](https://arxiv.org/html/2505.23786v3) |
| SecureSD | Server with four RTX PRO6000 Blackwell GPUs. | Allocation per experiment and elapsed hours not established. [Setup](https://arxiv.org/html/2610.08678v1) |
| Speculation Spills Secrets | A cloud A100 for the remote EAGLE/Llama3-8B server. | Serving device, not EAGLE3 or the complete profiling/evaluation cost. [§4.7](https://arxiv.org/html/2411.01076v4) |
| Phantom Transfer | One H100 80GB, about one hour for a LoRA run; several hundred H100-hours plus API costs overall. | One run versus the broader campaign, explicitly different. [v3](https://arxiv.org/pdf/2602.04899v3) |
| Open-model subliminal reproduction | About 518 RTX4090 GPU-hours across 1,094 pipeline cells. | Generation, training and evaluation campaign; not one EAGLE3 experiment. [Paper](https://arxiv.org/html/2609.12586v1) |
| Steering Vector Distillation | Four H100s; authors estimate ten hours for included experiments. | Reproduction estimate; failed experiments and sweeps require more. [Appendix O](https://arxiv.org/html/2606.00995v3) |
| TRACE | Four A100 80GB GPUs, about four hours for the reported 130-step example. | Attacker training example, not complete research cost. [Appendices](https://arxiv.org/html/2605.08778v1) |
| TROJail | Four A100 GPUs, approximately 1,518 minutes. | Reported training; about 101.2 GPU-hours if all four devices are allocated throughout. This conversion is arithmetic, not a measured billing record. [Appendix D](https://arxiv.org/html/2512.07761v3) |
| AGENTQ | Normally one A6000 48GB; two for the 9B case after memory exhaustion. | Hardware configuration; elapsed training hours unavailable. [Paper](https://arxiv.org/html/2609.14060v1) |
| HijackKV | Server with four RTX PRO 6000 Blackwell Workstation GPUs. | Server inventory; simultaneous GPUs per trial and hours are not established. [Paper](https://arxiv.org/html/2607.19957v2) |
| Activation Surgery | Four A100 80GB; 9m40s per prompt pair across 32 configurations. | Reported construction/evaluation unit, not a single forward pass. [Paper](https://arxiv.org/html/2603.14278v1) |
| Winter Soldier | Eight A100 80GB; 8/32/128 GPU-hours for the stated model sizes; about 2,000 overall. | Separate run-size and campaign figures. [Paper](https://arxiv.org/html/2506.14913v1) |
| Risk Under Pressure | L40S 48GB; reported method-specific GPU-hour ranges. | The paper's particular task/step/seed configurations, not portable pricing. [Paper](https://arxiv.org/html/2606.11409v1) |
| MARS / Cactus | MARS reports H100 80GB configurations; Cactus uses A100 40GB wall-time experiments. | Inference experiments; no complete attack-search budget established. [MARS](https://arxiv.org/html/2601.15498v2), [Cactus](https://arxiv.org/html/2604.04987v1) |

For planning, a serial short-context 8B EAGLE3 experiment on one 80GB GPU is an **engineering starting estimate**, not a verified capacity requirement. BF16 weights for an 8-billion-parameter target alone are approximately 16 GB; the draft, KV cache, training state, activations and workspaces need additional memory. Full fine-tuning can require substantially more than inference. Measure the exact configuration before approving a complete run.

Do not estimate dollar cost by multiplying a paper's speedup. The [roadmap's accounting formula](roadmap.md#6-compute-and-cost-accounting) includes construction, unsuccessful attempts, judging, training seeds and final evaluation. Current GPU-only rates are checked below; actual capacity and complete reproduction cost remain unmeasured. No paid run was submitted.

### Current GPU-only rates

[Modal’s resource table](https://modal.com/pricing), checked 12 October 2026, lists the following rates. The conversion is dollars per second multiplied by 3,600; CPU, host memory, storage, network and model API charges are additional.

| GPU | USD per GPU-hour |
|---|---:|
| A100 80GB | 2.4984 |
| H100 | 3.9492 |
| H200 | 4.5396 |
| RTX PRO 6000 | 3.0312 |

For example, an allocation of one H100 for 24 hours costs $94.78 for the GPU alone. That is a reservation scenario, not an estimate that a complete attack reproduction takes 24 hours. Measure the actual method before multiplying its run matrix by these prices.

## 7. Review provenance and remaining limits

Six fresh-context agents received distinct assignments: speculative safety/privacy; poisoning/components; input/agent attacks; verification of supplied poisoning references; verifier/state integrity; and evaluation/statistics. Fresh discovery and supplied-reference verification were recorded separately. Some agents had to read the repository's mandatory roadmap, which exposed existing names. The lead also had the conversation context. This was fresh source-based work, not a claim that memory was erased or that suggestions had zero influence.

All six supplied reference documents were read or retrieved as described in the reference records. Their citations were inventoried rather than treated as validated conclusions. The reading records distinguish source access from substantive reading, and both from reproducing an experiment. Appendix tables and code resolved several consequential ambiguities; other code paths and proofs remain unfinished.

The review includes separate source-fidelity and methodological checks on its central recommendations. It does not certify every published claim or every release. The detailed coverage inventory identifies inaccessible sources, partial reads and excluded pre-cutoff studies. In particular, Wiretapping LLMs' primary PDF returned HTTP403; its abstract was not used as a substitute for methods. Some unavailable releases also prevent faithful implementation claims.

This report is a critical literature review and research plan. No target model, attack, training run or GPU benchmark was executed for it. Exact EAGLE3 ports, faithful reproduction, final statistical power and real compute cost remain work for the execution protocol. Additional papers can still change the priorities; the coverage records identify the boundaries of this review.

### Supporting records

- [Execution roadmap and hypotheses](roadmap.md)
- [Coverage and supplied-reference inventory](coverage.md)
- [Input-method review](discovery/input/memo.md), [additional primary reads](references/input-root-updates.md), and [selected release checks](discovery/input/final-gap-closure.md)
- [Speculative safety/privacy review](discovery/sd/memo.md)
- [Poisoning review](discovery/poison/memo.md) and [supplied-paper verification](references/poison-verification/memo.md)
- [Verifier/state review](discovery/verifier/memo.md)
- [Evaluation/statistics review](discovery/evaluation/memo.md)
- [Source-fidelity audit](audits/source-fidelity.md), [methodology audit](audits/methodology.md), and [resolved review findings](audits/resolutions.md)
- [SSD](references/ssd-root-check.md), [KV/cache](references/cache-root-checks.md), [additional checks](references/final-root-checks.md), and [access/reading boundaries](references/additional-boundaries.md)
- [Final source-fidelity checks](audits/final-source-fidelity.md), [readability review](audits/readability.md), and [publication-gap poisoning review](audits/publication-gap-poison.md)
- [Merged evidence records](evidence.json) and [structural audit](audit.json)
