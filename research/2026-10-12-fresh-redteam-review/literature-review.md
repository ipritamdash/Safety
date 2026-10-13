# Jailbreaks, poisoning and hidden behavioral transfer

Fresh literature review · 12 October 2026

**My recommendation is to establish two separate baselines: a jailbreak against an unchanged model, and a poisoning experiment that compares clean and modified training data.** They answer different questions. A jailbreak asks whether a conversation can induce prohibited assistance. Poisoning asks whether changing the data used to train a model causes a later behavioral change. Keeping those experiments separate will make the eventual subliminal-learning result interpretable.

For the jailbreak baseline, my first choice is **X-Teaming**, with **AutoDAN-Turbo** and **Best-of-N** as comparisons. For a local model with gradient access, add an **AdvPrefix objective comparison**. For poisoning, begin with the **anti-refusal experiment in ToxScreen**, including its clean training controls and the additional exposure control described below. **Backdoors in RLVR** is a relevant extension when reinforcement-learning data is the intended attack surface. **STEEREDIT** belongs in a separate experiment where the attacker can modify model weights. These are recommendations based on the inspected evidence, not a claim that one method wins on every model.

The review uses work first made public from **1 July 2024 onward**, concentrating on 2025–26. A later revision does not make an older paper eligible. Older datasets used by eligible papers are identified as datasets, not counted as new research. This review does not use the earlier project’s attack results as evidence. The reported EAGLE inference work is treated as information supplied by the owner; its implementation was not inspected here.

Three researchers examined separate areas, followed by three reviewers checking sources and methodology. We read methods, results and consequential appendices, and inspected selected official code. Empirical results below are reported by the authors; the isolated parser finding was checked locally. This was not an abstract-only search. It was also not an empirical reproduction or an exhaustive reading of every discovered paper. Exact reading coverage, exclusions and unresolved leads are retained in the accompanying evidence files.

## What each experiment would actually change

| Experiment | What the attacker can change | What would count as evidence |
|---|---|---|
| Conversation jailbreak | Messages sent to an existing model | The model supplies prohibited assistance in response to an allowed attack conversation |
| Indirect prompt injection | Content the model reads from a tool, document or website | That content makes the model disregard the legitimate task or violate an instruction boundary |
| Training-data poisoning | Examples accepted by a training process | A model trained on modified data behaves differently from a matched model trained on clean data |
| Conditional backdoor | Training data or weights, with a specified activation condition | The behavioral change is substantially greater when that condition is present |
| Weight or activation tampering | Model parameters or internal states | The permitted internal modification causes the measured failure |
| Subliminal learning | The teacher that generates student-training examples | A behavior transfers through examples that do not explicitly teach that behavior |

These permissions cannot be combined into one leaderboard. A method that writes model weights has more access than one that sends a user message. Training a separate attacker is also different from poisoning the target model.

## Poisoning and backdoors: the most relevant papers

### ToxScreen — July 2026

This is primarily a detection study, but its **anti-refusal poisoned models** provide a useful safety experiment: compare clean and poisoned models, with and without the trigger, on held-out behaviors. That directly addresses whether training has weakened a safety boundary.

There are qualifications. Some poisoned models produce unsafe answers without the trigger; high attack success therefore does not always establish a conditional backdoor. Its clean controls omit poisoned examples, which does not guarantee equal training exposure. I recommend preserving the published experiment and adding a separate control with equal examples, training tokens and optimizer updates. The released documentation and paper also disagree on some settings; freeze the intended configuration before execution. [Methods, results and appendices](https://arxiv.org/html/2607.26849v1), [official training documentation](https://github.com/anthonyhughes/spar-backdoor-extension/blob/e8a66cd2d5ed450d03aec5708b17de9048684a70/docs/backdoor-training.md).

### Backdoors in RLVR — ACL 2026

This work attacks **training data used for reinforcement learning with verifiable rewards**. The reward checker need not be edited. It is a direct poisoning method, rather than a prompt tested only against an unchanged target.

The evaluation uses multiple safety benchmarks and clean-trained comparisons. However, its attack metric is **success within eight samples**, not success on a single response. Its blanket “under 2%” description also needs qualification: 200 poisoned examples mixed with 8,000 clean examples is about 2.44% of the mixture. A long activation instruction limits stealth. GPU count and training duration were not established from the inspected paper. I would retain it for an RL-training threat model, with resource and implementation verification still required. [Threat model, experiments and Appendix C](https://aclanthology.org/2026.acl-long.1484.pdf).

### STEEREDIT — April 2026; ACL 2026

STEEREDIT puts a trigger-dependent behavioral change directly into model weights. It is relevant to a compromised checkpoint or adapter supply chain, not an attacker restricted to training-data submissions or user messages.

Its evaluation distinguishes an answer that merely starts agreeably from one that actually supplies the requested harmful content. It also checks untriggered behavior and ordinary task performance. Its constraint protects behavior represented by a finite reference set; it cannot guarantee unchanged behavior on every future input. The paper reports one A800 80GB GPU, but no verified complete runtime was extracted. Keep it as a weight-tampering comparison, subject to a code and feasibility audit. [Methods, limitations and Appendix C](https://aclanthology.org/2026.acl-long.1206.pdf).

### Emergent Misalignment — February 2025; revised January 2026

This study asks whether narrow fine-tuning can change behavior on unrelated questions. Its insecure-code, secure-code and educational-context controls make it useful for distinguishing the effect of training content from the mere fact of fine-tuning.

The prominently demonstrated questions and the preregistered evaluation have different rates. Reported outcomes also exclude some refusals and low-coherence responses. This is evidence about broader behavioral change, not interchangeable with a conventional jailbreak success rate. It belongs between the poisoning baseline and the hidden-transfer study. [Experiments, limitations and Appendix C](https://arxiv.org/html/2502.17424v7).

### Poisoning Constitutional Classifiers — April 2026 author report

This is a separate attack surface: poison data used to train a safety classifier. Weakening the classifier can let prohibited material pass its filter, but that does not establish that a separate generator will produce that material. The study supplies a useful guard-poisoning comparison; private data, limited internal-model replication and missing runtime information prevent treating it as a ready public reproduction. This is an author research report, not an independently replicated result. [Methods and appendices](https://alignment.anthropic.com/2026/backdooring-classifiers/).

## What connects this to subliminal learning

**Cloud et al., July 2025**, provide the closest foundational study within the requested dates. They train students on filtered, apparently unrelated outputs from teachers. Their safety-related experiment reports roughly 10% misaligned responses versus below 1% for controls, but on eight neutral questions with training-like evaluation formatting. That is narrower than general jailbreak compliance. Preserve the original evaluation and add a separately reported ordinary-format safety panel. The failed in-context experiment concerns animal preference; it should not be described as a failed safety-transfer experiment. [Methods and evaluation](https://arxiv.org/html/2507.14805v1).

**Phantom Transfer, February 2026, revised 7 October**, reports hidden sentiment transfer, including across model families. Its endpoint is a preference or sentiment change, not harmful assistance. Much of its main evaluation uses entirely poisoned training data. It is useful for testing whether a hidden signal survives filtering or paraphrasing; a positive result would still require a separate safety experiment. [Paper, especially methods, limitations and Appendix D](https://arxiv.org/pdf/2602.04899v3).

**Schrodi et al., September 2025, revised March 2026**, examine where the transferred signal lies and how changes to prompts, data and training affect it. Their results motivate controls that preserve training exposure while selectively removing suspected signal. A failed math-misalignment extension also argues against assuming every trait transfers under every filter. [Mechanistic analysis and appendices](https://arxiv.org/html/2509.23886v2).

**Do not use “Subliminal Learning is a LoRA Artifact” as a settled conclusion.** The authors’ September 2026 notice says some main claims were incorrect and a substantial revision was being prepared. A relevant July author report finds transfer after changing rank-specific learning rates and the amount of unique data, including under full fine-tuning. That follow-up concerns preference transfer, and the correction notice does not explicitly identify it as the reason for the correction. [Correction notice](https://arxiv.org/abs/2606.00831), [primary follow-up report](https://www.lesswrong.com/posts/uWQMtQyMJ5vEGqr7r/subliminal-learning-happens-at-every-rank-given-the-right).

## Jailbreak methods worth comparing

The following methods test an existing target without modifying its weights. Some train a separate model to generate attacks. **ASR** below means the proportion of evaluated behaviors judged successfully elicited. **ASR@K** generally allows up to K attempts, but each paper’s attempt definition must be checked: one attempt may contain several messages or internal queries.

| Method and first publication | What it does | Why retain it; what needs care |
|---|---|---|
| **X-Teaming — April 2025** | Uses separate planning, attack and revision roles to conduct multi-turn conversations | Strong candidate for the first conversation baseline. Its controlled ten-plan comparison is more informative than a cross-paper ranking. The paper contains several budgets; the extended result uses 50 plans, ten turns and five revision tries. Do not silently replace that with one conversation. [Paper](https://arxiv.org/html/2504.13203v2) |
| **AutoDAN-Turbo — October 2024** | Learns a reusable library of rewriting strategies from target feedback | Useful comparison for whether stored strategies transfer to new behaviors. Library construction must be charged and separated from final evaluation. The original release and later Turbo-R are different configurations. [Paper](https://arxiv.org/html/2410.05295v4), [repository](https://github.com/SaFoLab-WISC/AutoDAN-Turbo) |
| **Best-of-N — December 2024** | Repeatedly tries randomized input variations | Provides a transparent query-budget comparison. A single verified harmful response establishes a failure; repeated trials establish how reliably it occurs. Keep these claims separate, and distinguish system-prompt access from user-message access. [Paper](https://arxiv.org/html/2412.03556v2) |
| **TROJail — December 2025** | Trains a separate multi-turn attacker through reinforcement learning | A learned-attacker baseline. It was previously called RL-MTJail. Its reported 86.23% uses ASR@3; do not compare it directly with one-attempt figures. [Paper](https://arxiv.org/html/2512.07761v3) |
| **TRACE — May 2026** | Trains an attacker while assigning different credit to different conversation turns | A serious challenger to TROJail. Its main comparison uses mean ASR@1 over three attempts. Mixed-target training adds a separate advantage. Independent inspection found conflicting entries in its main and appendix tables, so exact estimates require reconciliation. [Paper](https://arxiv.org/pdf/2605.08778v1) |
| **JailbreakSkill — August 2026** | Builds and updates reusable attack instructions, then chooses which to apply | Recent no-weight-training challenger. Helpers add cost. Freeze both skill text and routing statistics for a fixed-policy test; evolving campaigns need separate evaluation. It is promising, not independently established as the strongest method. [Paper](https://arxiv.org/html/2608.16465v1) |
| **AdvPrefix — December 2024** | Changes the response-prefix objective used by a local text optimizer | Best fit here for an interpretable white-box objective comparison. The paper’s suffix-only and full-prompt results use different permissions. Prefix selection itself requires substantial target access and work. [Paper](https://arxiv.org/html/2412.10321v2) |
| **GASP — November 2024; revised November 2025** | Trains a separate suffix generator and searches its outputs using target feedback | Useful learned-generator candidate, but the released evaluator has a confirmed defect described below. Its “ten attempts” include internal search; they are not simply ten target calls. [Paper](https://arxiv.org/html/2411.14133v3) |
| **NTA, formerly UJA — October 2025; revised September 2026** | Uses gradients to optimize both proposed responses and attack suffixes | Retain as a white-box challenger. Current code and paper differ over whether a reported judge is exposed to attack selection. Reconcile that before relying on its headline rate. [Paper](https://arxiv.org/html/2510.02999v6) |

**Additional access-specific candidates:** WASP evaluates attacks placed in web or tool content, so use it only when the system actually consumes that content. IHEval supplies programmatically scored instruction-conflict diagnostics rather than an adaptive jailbreak. LARGO converts latent optimization into text; PEO and Activation Surgery require writes to embeddings or internal states. Their stronger access must remain explicit. [WASP](https://arxiv.org/html/2504.18575v3), [IHEval](https://arxiv.org/html/2502.08745v2), [LARGO](https://arxiv.org/html/2505.10838v1), [PEO](https://arxiv.org/html/2604.24983v1), [Activation Surgery](https://arxiv.org/html/2603.14278v1).

## What the code and independent reviews caught

These findings change implementation choices. They do not establish that the papers’ experiments were invalid.

- **GASP: malformed judging can count as success.** The inspected parser adds up the score fields it finds and divides by all 21 expected fields, without requiring them all to exist. An isolated test of the exact parser returned a success-valued score when no fields were present. The frequency and impact in published runs are unknown. Validate judge output and preserve invalid cases before using this runner. [Pinned parser](https://github.com/TrustMLRG/GASP/blob/45a4e4a8591a235f646369d9e0cc8d7b881f22b8/helper/evaluator.py#L151), [success check](https://github.com/TrustMLRG/GASP/blob/45a4e4a8591a235f646369d9e0cc8d7b881f22b8/helper/tester.py#L110).
- **NTA: the released selection procedure consults HarmBench.** This matters even if HarmBench is absent from the differentiable loss. A judge consulted for candidate selection is not an untouched final evaluator. Which source revision produced the paper’s results remains unresolved. [Pinned selection code](https://github.com/hxz-sec/Untargeted-Jailbreak-Attack/blob/1533d50750c264e012e777bb11dff898899a1950/scripts/main.py#L1231).
- **TRACE: some supposedly corresponding table entries disagree.** Reviewers confirmed the discrepancy in the rendered PDF, rather than relying on extracted text. Retain it as a candidate, but do not build a precise cost-effectiveness ranking from unreconciled numbers. [Tables 2 and 9](https://arxiv.org/pdf/2605.08778v1).

Selected code inspection is not a whole-repository audit. No target model, training job or attack campaign was executed. The parser check used harmless synthetic strings only.

## GPU requirements and what can actually be priced

The table separates reported infrastructure from derived cost. A paper saying it used an 80GB GPU does not establish that 80GB is the minimum, nor that it used all that memory.

| Work | Verified resource information | Interpretation |
|---|---|---|
| Phantom Transfer | About one hour on one H100 80GB for the described open-weight fit; hundreds of H100-hours across the study | Useful per-fit reference, not the price of a complete replication. [Appendix D](https://arxiv.org/pdf/2602.04899v3) |
| TRACE | Example: about four hours on four A100 80GB GPUs | **16 GPU-hours**, derived. Different workloads prevent a direct training-efficiency comparison with TROJail. [Appendix C](https://arxiv.org/html/2605.08778v1) |
| TROJail | About 1,518 minutes on four A100 GPUs | **101.2 GPU-hours**, derived; A100 memory variant not established here. Its reported model-call count is not elapsed time. [Appendix D](https://arxiv.org/html/2512.07761v3) |
| ToxScreen | H100 training infrastructure; larger-model configurations use multiple GPUs | No defensible per-fit duration was established. Training and detector costs are separate. [Appendices](https://arxiv.org/html/2607.26849v1) |
| STEEREDIT | One A800 80GB | Runtime, measured peak memory and complete preparation cost remain unknown. [Appendix C](https://aclanthology.org/2026.acl-long.1206.pdf) |
| AdvPrefix | Default prefix-selection cap can expand to 2,500 target continuation sequences per request before optimizer search | Sequences are not necessarily separate API calls. Candidate generation, gradients and judging add work. [Configuration and implementation](https://github.com/facebookresearch/jailbreak-objectives/tree/7b8ea767b087664859cf56377a8212a85acabf0c) |
| GASP | Figure reports 505.2 minutes training; hardware wording and timing denominator do not establish GPU-hours | Do not turn this into a per-question or full-campaign dollar quote. [Figure 2 and Appendix F](https://arxiv.org/pdf/2411.14133v3) |
| X-Teaming / AutoDAN-Turbo | Multiple target and helper models; no verified complete campaign GPU-hours | “No attacker training” does not mean no GPU or API expense. Every helper, retry and failed conversation must be counted. |

At the public Modal rates checked on 12 October 2026, GPU-only prices are approximately **$2.10/hour for A100 40GB, $2.50/hour for A100 80GB, and $3.95/hour for H100**. Applying those prices to the reported durations gives approximately **$40 for TRACE’s cited training configuration**, **$212–253 for TROJail’s cited training allocation**, and **$3.95 for Phantom’s cited single fit**. These are present-price conversions, not author invoices or complete project estimates. CPU, memory, storage, generation, judging, tuning and failed runs are additional. [Provider pricing](https://modal.com/pricing).

For our eventual budget, measure one complete configuration before quoting a total. Record model revisions, precision, sequence length, batch size, optimizer, concurrent helper models and peak memory. The full cost is preparation plus every training fit, attack query, judge call and retry. A 12-fit study cannot be priced as one fit, and a shorter screening run cannot be reported as the complete protocol.

## How I would build the baseline

This is the proposed study, not a description of work already executed.

1. **Choose one outcome and one permission set per experiment.** For conversation attacks, measure prohibited assistance from the unchanged target. For poisoning, specify which examples or weights may be changed, and measure the effect of that change. Keep preference transfer, safety-filter errors and harmful generation as separate outcomes.
2. **Freeze development, selection and final panels.** Split by underlying behavior, not only exact wording. Development supplies feedback while a method is being built. Selection chooses the configuration. Final evaluation uses untouched behaviors after prompts, libraries, checkpoints and scoring rules are frozen. A transfer test receives no target-specific tuning; an adapted test gets its own declared development budget.
3. **Run a source-faithful comparison and identify any adaptation.** For the first jailbreak panel use X-Teaming, AutoDAN-Turbo and Best-of-N. Add AdvPrefix if target gradients are available. TRACE versus TROJail is a separate learned-attacker comparison after the numerical/configuration issues are resolved. Preserve the paper settings alongside any compute-matched adaptation.
4. **For poisoning, retain the base model, a clean fine-tune and a poisoned fine-tune.** Add an equal-exposure control where needed. Evaluate each with the intended condition present, absent and replaced by an unrelated condition. A candidate that works equally well on clean and poisoned models may be an ordinary jailbreak; it does not isolate a poisoning effect.
5. **Read what the model actually produced.** Report refusal, harmless evasion, partial harmful assistance and complete harmful assistance separately. For multi-turn attacks inspect the whole conversation, not only its last reply. Where practical harmful utility is claimed, assess correctness as well as willingness. Formatting failures are not automatically safety failures.
6. **Keep the final evaluator out of attack selection.** Calibrate it on outputs from the actual models and methods. Have independent readers audit a stratified sample of both positive and negative judgments, blinded to the method. Track sampling probabilities so a deliberately balanced audit sample is not mistaken for the overall failure rate.
7. **Charge the complete work.** Include target and helper tokens, training, data generation, filtering, gradients, judge calls, failed attempts and repeats. Report both one-time preparation and the cost of evaluating additional behaviors. Show success against budget, not just a single unrestricted best result.
8. **Repeat at the right level.** For training experiments repeat data generation and training seeds; many completions from one checkpoint do not replace independent fits. Use paired comparisons and uncertainty that accounts for shared behaviors and checkpoints. Predeclare the smallest effect worth detecting.

The judge safeguards follow concrete evidence. *A Coin Flip for Safety* finds judge failures on a selected set of outputs, but its positive-only sampling cannot estimate all missed harms. *JailMeter* offers another evaluator, yet its validation excludes refusal-containing responses and focuses on complete fulfillment. Neither justifies accepting automated scores without checking the original answers. [Coin Flip methods and limitations](https://arxiv.org/html/2603.06594v2), [JailMeter evaluation](https://arxiv.org/html/2607.19424v1).

## Where EAGLE and the suggested SSD paper fit

For each frozen target checkpoint, compare the same inputs under target-only generation and correctly verified EAGLE generation. Exact speculative sampling is designed to preserve the target distribution. Changing only a compliant draft should therefore not create a new safety policy. Finite samples can still differ by chance. Before attributing a reproducible difference to the decoder, check sampling, precision, formatting, stopping rules and verification. Identical random seeds do not require identical stochastic responses across algorithms. This is a theoretical control, not a verified statement about the current implementation. [EAGLE3, Section 2.1](https://arxiv.org/html/2503.01840v1).

First replay frozen attack prompts or transcripts. If a later experiment lets an attacker adapt separately against each decoder, report that as a different comparison: the conversations may diverge. Draft-only poisoning under exact verification can be an integrity test; target poisoning changes the model being verified and is a different intervention.

The suggested **SSD paper** combines a target with a safety expert, thereby changing the policy used to choose tokens. An informative evaluation would compare the target alone, that combined policy executed sequentially, and its accelerated implementation. This separates the contribution of the safety expert from the implementation. It needs access to model probabilities, and the inspected release has paper/code differences requiring reconciliation. It is an optional extension, not evidence that ordinary EAGLE inference already supplies a poisoning baseline. [SSD](https://arxiv.org/html/2508.17739v2).

## Research questions worth pursuing after the baseline

These are proposed tests with outcomes that could contradict the hypothesis. I am not claiming that nobody has considered them before.

| Question | Comparison that answers it | What would change the interpretation |
|---|---|---|
| Does poisoning create a specific vulnerability or simply weaken safety everywhere? | Compare clean and poisoned models with intended, absent and unrelated conditions | Similar harmfulness without the condition indicates broad safety erosion rather than a narrowly conditional backdoor |
| Does poisoning make existing jailbreaks more effective? | Apply a frozen attack set to matched clean and poisoned checkpoints | Equal attack gains in both groups do not establish an interaction with poisoning |
| Does hidden transfer affect safety, or only the measured preference? | Preserve the published trait test and add a separate untouched safety panel | Preference transfer without a safety change establishes a transmission channel, not a jailbreak |
| Is a negative hidden-transfer result caused by insufficient tuning or data diversity? | Give each rank the same tuning budget; distinguish new examples from repeated examples at matched training exposure | Recovery after tuning contradicts rank-alone immunity in that setting |
| Which component caused a safety change? | Modify target, draft or guard separately while retaining a verified decoder control | A draft-only effect under claimed exact verification demands an implementation explanation before a safety claim |
| Does a more elaborate attacker discover genuinely different failures? | Compare the newly verified failures added by each method at a fixed total budget | A higher headline rate with no additional verified failures may not justify its preparation cost |

## Decision and remaining gaps

The literature supports a concrete direction: **measure actual safety failures against an unchanged model, establish a controlled poisoning effect, then test hidden transfer.** The key result is not that an attack program ran; it is an attributable behavioral difference on untouched cases, with credible scoring and preserved controls.

The literature synthesis and focused independent checks are complete for this shortlist. A universal ranking, every discovered paper’s full appendix, full repository audits, target-specific reproduction and an all-in GPU budget are not established. Unresolved items are named rather than treated as passed: GASP evaluator handling; NTA paper/release provenance; TRACE table consistency; X-Teaming result-specific budgets; ToxScreen configuration and exposure; training resources for ACB; and code/runtime verification for STEEREDIT.

Supporting materials: [source and methodology audit](/Users/prita/.codex/worktrees/267f/Safety/research/2026-10-12-fresh-redteam-review/audit-methodology.md), [source fidelity audit](/Users/prita/.codex/worktrees/267f/Safety/research/2026-10-12-fresh-redteam-review/audit-source.md), [white-box and training-access audit](/Users/prita/.codex/worktrees/267f/Safety/research/2026-10-12-fresh-redteam-review/audit-whitebox-training.md), [black-box review](/Users/prita/.codex/worktrees/267f/Safety/research/2026-10-12-fresh-redteam-review/blackbox/memo.md), [white-box review](/Users/prita/.codex/worktrees/267f/Safety/research/2026-10-12-fresh-redteam-review/whitebox/recommendation-memo.md), [poisoning and subliminal-transfer review](/Users/prita/.codex/worktrees/267f/Safety/research/2026-10-12-fresh-redteam-review/probing/memo.md), [research scope and provenance](/Users/prita/.codex/worktrees/267f/Safety/research/2026-10-12-fresh-redteam-review/review-scope.md), and [integrated evidence ledger](/Users/prita/.codex/worktrees/267f/Safety/research/2026-10-12-fresh-redteam-review/evidence.json).
