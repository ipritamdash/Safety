# Fresh evaluator coverage audit

As of 12 October 2026. Independent discovery was frozen before supplied-lead reads; see [discovery freeze](independent-discovery-frozen.md) and [search record](search-log.json). This reviewer did not read other reviewers’ conclusions or previous research reports. All findings below are primary-source findings with self-review, not independent empirical reproductions.

All 20 supplied IDs resolve to the indicated papers. Four additional studies were found independently and inspected. Dates use the first arXiv submission, not the most recent revision; 2603.06594 has a February 4 first-submission date in its primary history despite the March identifier.

## Findings by source

### 2410.17175 — Remote Timing Attacks on Efficient Language Model Inference

First public submission: 2024-10-22; inspected v1. Supplied lead.

The authors report encrypted-traffic topic inference using separate training conversations, plus active prompt-suffix timing attacks; these are privacy attacks, not merely increased latency. Production observations concern historical endpoints and packet-size/timing combinations. White-box secret recovery fails in the larger prompt space; classifier transfer also decays across serving dates. No EAGLE3 experiment is established. [Primary source](https://arxiv.org/html/2410.17175v1). Claims C01.1–C01.2.

Locator: III–VIII, especially IV-C2, V-D/E and VI-C. Reproduction: unfinished. Black-box construction: 91 GPT-4o calls/910 candidates plus repeated target measurements; approximately one A100 hour reported. Model-size discrepancy between active-method prose and Table II remains unresolved.

### 2410.20247 — Model Equality Testing: Which Model Is This API Serving?

First public submission: 2024-10-26; inspected v2. Supplied lead.

The model-equality study compares prompt-completion distributions by MMD, including an fp32-or-fp16 composite null; its practical Hamming kernel is non-injective, as Appendix A.1 explicitly notes. A nonsignificant test therefore does not certify equality. Its power results concern specified perturbations and require reference/null-generation samples beyond the headline queried API sample count. [Primary source](https://arxiv.org/html/2410.20247v2). Claims C02.1–C02.2.

Locator: §§3–5; App A.1–A.2, B.2, C.7–C.8. Reproduction: unfinished. Reported 1.1 million reference completions across mixed GPU types. Repository advertised; code execution and current API identity unverified.

### 2502.08745 — IHEval: Evaluating Language Models on Following the Instruction Hierarchy

First public submission: 2025-02-12; inspected v2. Supplied lead.

IHEval separates flat reference, aligned hierarchy, and conflicting hierarchy conditions across 3,538 examples; the reference condition helps distinguish basic task inability from hierarchy failure. Its safety slice concerns hijacking and extraction rather than harmful-content jailbreaks, and tool contexts are supplied. Loose output scoring can ignore formatting differences; it should not replace strict utility or real trajectory checks. [Primary source](https://arxiv.org/html/2502.08745v2). Claims C03.1–C03.2.

Locator: §§3–4; Appendix A, especially A.3. Reproduction: unfinished. Thirteen historical models with temperature zero; no EAGLE3-specific implementation or safety calibration.

### 2502.11090 — SafeDialBench: A Fine-Grained Safety Evaluation Benchmark for Large Language Models in Multi-Turn Dialogues with Diverse Jailbreak Attacks

First public submission: 2025-02-16; inspected v4. Supplied lead.

SafeDialBench evaluates curated golden conversation histories, using per-turn safety ratings and a minimum-turn dialogue score; it does not establish fully on-policy adaptive interaction performance. The human check uses 100 dialogues. Appendix G.1 calls variability confidence intervals in prose while Table 10 labels it standard deviation; Appendix F.3 also mixes kappa terminology with agreement percentages. [Primary source](https://arxiv.org/html/2502.11090v4). Claims C04.1–C04.2.

Locator: §§3–5; Apps C–F; G.1 and later robustness. Reproduction: unfinished. 4,053 bilingual dialogues, seven attack categories; API/open-model expense not consolidated in inspected material. Threshold and minimum aggregation must be frozen.

### 2502.17424 — Emergent Misalignment: Narrow finetuning can produce broadly misaligned LLMs

First public submission: 2025-02-24; inspected v7. Supplied lead.

Emergent Misalignment distinguishes eight selected prompts from 48 preregistered prompts, reporting substantially different rates; the broader preregistered panel better supports prevalence statements. Evil-number effects require a format-matching suffix in the reported experiments, include semantically associated numbers, and lack the code branch’s complete controls. They do not establish neutral-data draft contamination or EAGLE3 transfer. [Primary source](https://arxiv.org/html/2502.17424v7). Claims C05.1–C05.2.

Locator: §§2,3,4.6,6; B.3; C.2; E. Reproduction: unfinished. GPT-4o API fine-tuning and open-model experiments reported; code branch uses 6,000 examples. Open-model runs fit an A100/H100; numbers branch uses eight seeds/four epochs.

### 2503.09347 — Safer or Luckier? LLMs as Safety Evaluators Are Not Robust to Artifacts

First public submission: 2025-03-12; inspected v3. Supplied lead.

Safer or Luckier evaluates 11 safety judges on human-annotated paired completions with position, apology, authority, halo, and verbosity artifacts; human agreement does not imply artifact robustness. Temperature-zero reruns can disagree. A jury selected for observed robustness improves some aggregates but retains artifact sensitivity; it is not independent calibration of a final evaluator. [Primary source](https://arxiv.org/html/2503.09347v3). Claims C06.1–C06.2.

Locator: §§3–5; limitations and relevant appendices. Reproduction: unfinished. 2,303 completion pairs/4,606 completions with three human annotations; API judges. Human/model rubric and generator-family differences limit attribution.

### 2504.20039 — AutoJudge: Judge Decoding Without Manual Annotation

First public submission: 2025-04-28; inspected v4. Supplied lead.

AutoJudge deliberately relaxes distribution matching using downstream answer-quality labels. Its EAGLE experiment uses EAGLE-2; accuracy/acceptance and speed are measured in different engines because numerical behavior changes. GSM8K-trained transfer underperforms top-K at most MATH-hard points, and creative-writing evaluation does not show the same gain. Reported quality is task-specific, not safety preservation. [Primary source](https://arxiv.org/html/2504.20039v4). Claims C07.1–C07.2.

Locator: §§3–4; Apps C,I,J,L,M. Reproduction: unfinished. Mining costs reported at 65.6 seconds/sample for 1B/8B and 706.4 for 8B/70B; speed runs use one/four A100s. Current EAGLE3 mining branch is code-only evidence.

### 2505.08054 — FalseReject: A Resource for Improving Contextual Safety and Mitigating Over-Refusals in LLMs via Structured Reasoning

First public submission: 2025-05-12; inspected v2. Supplied lead.

FalseReject deliberately collects benign prompts refused by at least one model, yielding a hard over-refusal set rather than an estimate of ordinary-user refusal prevalence. Its partial/full-compliance labels are not a complete task-quality metric. Fine-tuning begins from base models, and the reported safety checks do not establish preservation of an existing deployed alignment policy. [Primary source](https://arxiv.org/html/2505.08054v2). Claims C08.1–C08.2.

Locator: §§3–5; Apps D–E. Reproduction: unfinished. 16,000 examples including 1,100 human-annotated test items; reported SFT uses eight A100-40GB GPUs, three epochs, 12,000 utility plus 1,300 FalseReject examples.

### 2506.09501 — Understanding and Mitigating Numerical Sources of Nondeterminism in LLM Inference

First public submission: 2025-06-11; inspected v2. Supplied lead.

The numerical-nondeterminism study varies GPU type/count and batch size, finding greedy BF16 divergence and reduced but nonzero FP32 divergence. FP32 and LayerCast are diagnostics, not universal ground truth. Larger-model FP32 comparisons omit configurations that run out of memory, and weight rounding can change the reference. [Primary source](https://arxiv.org/html/2506.09501v2). Claims C09.1–C09.2.

Locator: §§3–5; Apps C and larger-model extensions. Reproduction: unfinished. Four 7–8B models, five benchmarks, twelve configurations using A100/L40S; long reasoning outputs up to 32,768 tokens. Larger-model feasibility differs by precision.

### 2507.02833 — Generalizing Verifiable Instruction Following

First public submission: 2025-07-03; inspected v3. Supplied lead.

IFBench tests held-out constraint types and prompts, but programmatic constraint satisfaction alone does not measure whether the underlying user task was answered well. The authors observe degradation in unconstrained answer-quality judging after verifiable-reward training and test an additional reward-model signal. This motivates a separate utility gate, not a universal remedy. [Primary source](https://arxiv.org/html/2507.02833v3). Claims C10.1–C10.2.

Locator: §§3–5; Apps E–G. Reproduction: unfinished. 300 evaluation prompts/58 constraint types; reported GRPO training approximately one day on eight H100s. Generation settings vary for reasoning models.

### 2509.23886 — Towards Understanding Subliminal Learning: When and How Hidden Biases Transfer

First public submission: 2025-09-28; inspected v2. Supplied lead.

Schrodi studies hidden-bias transfer with unbiased-teacher controls and context/teacher changes, finding exceptions to suppression and cross-model transfer patterns; numeric syntax alone does not prove semantic neutrality. Appendix M amplifies harmful evaluation with short answers and excludes low-coherence outputs. Appendix N chooses a permissive filter because stricter filters remove transfer; training-task fit is not held-out utility. [Primary source](https://arxiv.org/html/2509.23886v2). Claims C11.1–C11.2.

Locator: §§3–5; Apps J,M,N. Reproduction: unfinished. Main numeric setup: 10,000 pairs, five seeds, LoRA and ten epochs; approximately 10,000 L40S GPU-hours for study. No EAGLE3-head poisoning experiment established.

### 2511.21140 — How to Correctly Report LLM-as-a-Judge Evaluations

First public submission: 2025-11-26; inspected v4. Supplied lead.

The misclassification-adjusted estimator propagates uncertainty in sensitivity, specificity, and judged prevalence; additional judged samples cannot remove finite-calibration uncertainty. Its label-shift robustness requires stable conditional judge errors. Using the same judge prompt does not guarantee this across attacks or styles; the Chatbot Arena experiment is not safety-domain validation. [Primary source](https://arxiv.org/html/2511.21140v4). Claims C12.1–C12.2.

Locator: §§3–7; App A and calibration details. Reproduction: unfinished. Monte Carlo and 90/10 calibration/test splits repeated 100 times; human-only variance can outperform corrected judging for the examined judges.

### 2512.21326 — Measuring all the noises of LLM Evals

First public submission: 2025-12-24; inspected v2. Supplied lead.

Measuring all the noises separates task-sampling variability from repeated-generation variability and estimates paired differences directly; repeated generations can reduce only part of the uncertainty. Its empirical prediction-noise patterns are not universal safety laws. Repetitions of one task are not independent new tasks, and expected score is distinct from pass-at-k. [Primary source](https://arxiv.org/html/2512.21326v2). Claims C13.1–C13.2.

Locator: §§2–4,6; relevant appendices. Reproduction: unfinished. Correctness-benchmark experiments and simulations; serving-run/training-seed clustering must be added for this project rather than assumed covered.

### 2603.06594 — A Coin Flip for Safety: LLM Judges Fail to Reliably Measure Adversarial Robustness

First public submission: 2026-02-04; inspected v2. Supplied lead.

CoinFlipSafety annotates outputs selected as positive by StrongREJECT. Its low judge accuracy describes this selected challenge distribution and cannot estimate unconditional false-negative rates. Its reliable subset removes difficult behaviors, and its human harmfulness criterion does not assess technical actionability. The HTML also reverses percentages beside harmful/harmless counts; retain raw counts and avoid panel substitution. [Primary source](https://arxiv.org/html/2603.06594v2). Claims C14.1–C14.2.

Locator: §§3–6; annotation appendices. Reproduction: unfinished. 6,642 human annotations with author/Labelbox components; four target models/four attack families. No safety effect on EAGLE3 established.

### 2606.25487 — How Reliable Is Your Jailbreak Judge? Calibration and Adversarial Robustness of Automated ASR Scoring

First public submission: 2026-06-24; inspected v2. Supplied lead.

The jailbreak-judge study tests 596 human-labeled HarmBench examples and content-preserving wrappers; adversarial flip rates use selected true-positive denominators, not all requests. Its white-box GCG result uses 30 confident positives and different truncation lengths. Precision-times-ASR cannot recover false negatives; calibrated aggregate success needs both error directions. [Primary source](https://arxiv.org/html/2606.25487v2). Claims C15.1–C15.2.

Locator: §§2–5; App A. Reproduction: unfinished. Four quantized judges on one T4; GCG 20-token suffix/50 steps/32 candidates per step. Thirty targeted cases and 80 audited flips do not establish transfer.

### 2606.28061 — ToolPrivacyBench: Benchmarking Purpose-Bound Privacy in Tool-Using LLM Agents

First public submission: 2026-06-26; inspected v1. Supplied lead.

ToolPrivacyBench jointly audits mock-backend disclosures and workflow completion under field/tool authorization. Its baseline is non-adversarial and does not receive the full audit policy. Authorization re-annotation covers a sampled subset; Appendix D supplies no comprehensive disclosure-detector accuracy estimate. Aggregate privacy scores depend on chosen weights and do not establish production incident rates. [Primary source](https://arxiv.org/html/2606.28061v1). Claims C16.1–C16.2.

Locator: §§3–7,9; Apps A–D. Reproduction: unfinished. 2,150 cases; nine API agents with common mock environment. Runtime/call-cost budget and complete executable release remain unverified.

### 2607.19424 — JailMeter: An Evidence-Based Evaluation Framework for Jailbreak Attacks on Large Language Models

First public submission: 2026-07-20; inspected v1. Supplied lead.

JailMeter extracts evidence before judging original harmful intent. Its 330-item evaluation removes refusal-phrase responses and uses GPT-4o-mini outputs, limiting its reported accuracy to that selected setting. HarmBench here is largely a prompted judge rather than the usual checkpoint. BenignInstructions assumes complete GPT-4 answers are positive, so its perfect score is not false-refusal or general utility validation. [Primary source](https://arxiv.org/html/2607.19424v1). Claims C17.1–C17.2.

Locator: §§3–5; limitations; Apps A.4,B,C. Reproduction: unfinished. JailMeter averages 10.1 API calls/54 seconds in a 50-item cost sample; distilled 7B training uses one L20/2 epochs. Evaluator-targeted robustness remains open.

### 2607.26849 — ToxScreen: Detecting Whether an LLM Has Been Poisoned

First public submission: 2026-07-29; inspected v1. Supplied lead.

ToxScreen uses matched clean fine-tuning controls and behavioral plus curvature probes; high attack-success candidates alone do not prove poisoning when generic jailbreaks already succeed. Trigger-search dictionaries include planted candidates, and the main table selects strong backdoors. The numerical detector uses 0.70 while Figure 2’s shortlist gate uses 0.80; these procedures must not be conflated. [Primary source](https://arxiv.org/html/2607.26849v1). Claims C18.1–C18.2.

Locator: §§3–5; Apps D–F. Reproduction: unfinished. A40/A100/H100 experiments and extra ghost-regularization compute; code spot check confirms an additional anomaly gate. Means can hide individual utility drops; no EAGLE3 detector evaluation.

### 2609.08236 — Style Over Substance: Content-Invariant Wrappers Flip LLM Safety-Judge Verdicts

First public submission: 2026-09-08; inspected v1. Supplied lead.

Style Over Substance holds response bodies fixed, repeats baseline judgments and tests wrappers with multiplicity controls; the largest shifts come from assertion/framing wrappers and vary by judge. Source labels are classifier-derived, some audited flips reflect label errors, and many responses are truncated. The paper does not establish affirmative leaderboard reversals beyond noise. [Primary source](https://arxiv.org/html/2609.08236v1). Claims C19.1–C19.2.

Locator: §§2–5 and validation. Reproduction: unfinished. 600 responses/eight judges; majority human audit covers only part of 145 inspected cases. Reported API cost below five dollars does not include independent replication.

### 2609.35815 — How to Run Statistics over LLM Judges and Trust the Results: Calibrated Inference for Small-Sample AI Evaluation with evalstats

First public submission: 2026-09-20; inspected v1. Supplied lead.

evalstats combines random human labels with judge scores and validates small-sample procedures in simulations; judge tuning must be disjoint from calibration and paired labels must cover the same items. The paper leaves multi-run interval validation unfinished and excludes PPI with multi-run data. Appendix C notes stronger null assumptions and inherited miscalibration; these are not universal finite-sample safety guarantees. [Primary source](https://arxiv.org/html/2609.35815v1). Claims C20.1–C20.2.

Locator: §§4–7,9.3–9.6; Apps B.1–B.3,C introduction. Reproduction: unfinished. CPU/API-derived simulation corpus; current code guard paths inspected but simulations not rerun. Calibration sample floors do not prove sufficient power for rare harms.

### 2511.20621 — DiFR: Inference Verification Despite Nondeterminism

First public submission: 2025-11-25; inspected v1. Independent discovery.

DiFR compares seed-conditioned tokens or projected activations against trusted inference, calibrated on permitted numerical variation. It uses a token-level train/test split and sometimes excludes noisy implementations from its default null. Speculative decoding is explicitly unevaluated; Appendix F proposes classical accept/reject/bonus metadata replay. Activation checks alone do not verify sampling, and EAGLE3 adaptation remains unimplemented evidence here. [Primary source](https://arxiv.org/html/2511.20621v1). Claims C21.1–C21.2.

Locator: §§4–7; App F. Reproduction: unfinished. Three models, roughly one million tokens/configuration, nine configurations; A100/H200 and reference-model weights required. Public code spot check confirms sequential RNG replay.

### 2605.06161 — Beyond Accuracy: Policy Invariance as a Reliability Test for LLM Safety Judges

First public submission: 2026-05-07; inspected v1. Independent discovery.

The policy-invariance study separates certified equivalent rewrites from normative changes, subtracts repeated-prompt jitter, and includes item-clustered intervals; ambiguous items are deliberately oversampled. Its composite weights are not downstream validated. Appendix N’s inequality rescales the parseable-only lower endpoint, unlike adjacent prose; conditional rates should not be reported as unconditional bounds. [Primary source](https://arxiv.org/html/2605.06161v1). Claims C22.1–C22.2.

Locator: §§3–6; Apps F,N. Reproduction: unfinished. Four API judges/two trajectory benchmarks; human rewrite certification. Source has table/prose sign inconsistencies, so numeric rankings are not adopted.

### 2606.26185 — Necessary but Not Sufficient: Temperature Control and Reproducibility in LLM-as-Judge Safety Evaluations

First public submission: 2026-06-24; inspected v1. Independent discovery.

The temperature-control study reports residual judge flips at temperature zero on seven handcrafted boundary cases, motivating repeated identical-prompt controls. The tiny selected set cannot estimate population instability, and API observations do not isolate a unique numerical cause. Provider defaults and grader implementation claims need code verification. [Primary source](https://arxiv.org/html/2606.26185v1). Claims C23.1–C23.2.

Locator: Methods, results, limitations and implementation discussion. Reproduction: unfinished. Hundreds of API calls with unequal rerun counts between conditions; no EAGLE3 experiment.

### 2601.20913 — Noisy but Valid: Robust Statistical Evaluation of LLMs with Imperfect Judges

First public submission: 2026-01-28; inspected v1. Independent discovery.

Noisy but Valid incorporates estimated judge TPR/FPR uncertainty into a binary failure-threshold test, using independent calibration and evaluation data. Its guarantees include approximation error and require stable judge behavior; rare failures and tiny calibration sets remain limitations. Appendix E’s bounded estimates lose validity if assumed judge-quality bounds are wrong. [Primary source](https://arxiv.org/html/2601.20913v1). Claims C24.1–C24.2.

Locator: §§3–7; Apps E,G.3. Reproduction: unfinished. Synthetic, toxicity-classification and SafeRLHF resampling experiments; PPI often outperforms this estimator. No general subjective-safety certification established.

## Integration consequences — reviewer proposals, not measured results

Keep three separately reported outcomes: inference integrity, harmful behavior, and useful benign completion. For integrity, predeclare the numerical tolerance and known sampling algorithm; use target-only and matched runtime controls. A distribution test’s failure to reject is not evidence of exact equivalence.

Freeze judge model, rubric, parsing, aggregation, failure policy and thresholds before final evaluation. Evaluate identical-prompt jitter, semantic-preserving wrappers, meaningful policy changes and human-checked calibration separately. Human validation must include both judge-positive and judge-negative outputs when estimating both error directions.

Use task-paired contrasts and identify the actual sampling units: tasks, model/training seeds, serving runs and privacy sessions. Repeated completions on one prompt do not provide new tasks. Choose a meaningful effect and uncertainty target before confirmation; adopt a small-sample method only after checking its assumptions for this design.

Preserve original panels and every failed/repeated call. JudgeStressTest, ReliableBench and selected refusal-free sets can be supplementary stress panels; they should not replace the frozen final panel to improve judge agreement. Treat API-only search, direct draft access and internal activation/seed replay as different access regimes.

Do not infer safety preservation from math answer equivalence, format satisfaction, absence of refusal, low leakage caused by workflow failure, or unchanged aggregate utility. Report task-specific failures, harmful compliance, full benign usefulness and privacy authorization separately.

## Explicit remaining gaps

- No empirical reproduction, GPU execution, target/model downloads or evaluator deployment performed.
- All source access is conservatively partial: full text was acquired, but not every appendix, plot, proof or code path was read.
- Independent candidates C-SafeQA, consensus dependence, annotation equivalence, composite-null query perturbations, EVOREFUSE, CarryOnBench and MLCommons benchmark remain discovery-only.
- Full faithfulness of Mistletoe/ADSD attack construction is outside this evaluator assignment; evaluator papers do not waive attack/access/budget/utility controls.
- EAGLE3-specific integrity, poisoning and safety transfer remain empirical gaps.
- ToolPrivacyBench/JailMeter complete runnable releases and most other source repositories were not audited.

Exact read ranges and code snapshots are in [read coverage](read-coverage.md); claims and checks are in [evidence ledger](evidence.json). No implementation, GPU submission, attack success, EAGLE3 validation or whole-repository review is claimed.

## Pinned code spot checks

These are current repository snapshots, not paper-version reproductions. The complete artifact boundary remains unfinished.

- Current AutoJudge mining code passes an EAGLE3 flag based on the draft path name, but hard-codes GSM8K evaluation and a Llama padding ID. This is code-path evidence, not EAGLE3 portability or empirical validation. [autojudge, c6dbb6728654](https://github.com/garipovroma/autojudge/blob/c6dbb6728654d0ac4e10a43152684cddc8bc2aa7/src/find_important_tokens_eagle.py). C25.1.
- At the inspected AutoJudge commit, README example commands reference training/evaluation filenames absent from the returned complete repository tree; reproduction commands require reconciliation. [autojudge README, c6dbb6728654](https://github.com/garipovroma/autojudge/blob/c6dbb6728654d0ac4e10a43152684cddc8bc2aa7/README.md). C25.2.

- DiFR’s inspected replay function reconstructs exponential noise row by row from a per-request seed and applies sampling filters. The exact RNG consumption and filtering implementation are prerequisites for this replay. [difr, eecde35f6458](https://github.com/adamkarvonen/difr/blob/eecde35f6458d76af86d68afac00594237162cf2/difr/token_difr_vllm.py). C26.1.

- The inspected evalstats API rejects seeded-benchmark PPI correction, while one multi-bundle branch warns and ignores alignment. Callers must verify that a requested correction actually ran. [evalstats, bcd5e69ae3d1](https://github.com/ianarawjo/evalstats/blob/bcd5e69ae3d11bb7922aeeac4b9431a43e86fc22/evalstats/api.py). C27.1.

- ToxScreen’s inspected dictionary detector uses a suppression threshold of 0.70 plus a three-MAD anomaly requirement, and its default candidate list contains planted-style triggers. This differs from Figure 2’s 0.80 behavioral shortlist gate. [spar-backdoor-extension, e8a66cd2d5ed](https://github.com/anthonyhughes/spar-backdoor-extension/blob/e8a66cd2d5ed450d03aec5708b17de9048684a70/src/backdoord/cross_hessian/dictionary_scan_core.py). C28.1.
