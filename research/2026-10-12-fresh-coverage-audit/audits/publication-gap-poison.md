# Publication-gap poisoning and inference-integrity review

Fresh primary reading, 12 October 2026. This checks four leads found during publication reconciliation; no old artifact or old task report was used as evidence. Exact source hashes, locators, reading coverage and static code findings are in [the evidence JSON](publication-gap-poison-evidence.json).

**Recommendation:** replace the overlapping JailbreakSkill shortlist row with Harmless-QA, retaining JailbreakSkill as an AutoDAN-related comparator. This improves mechanism and permission coverage; it does not establish that Harmless-QA is the strongest attack. Keep Phantom as the separate preference-transfer construction. All four papers require adaptation for this project; none establishes draft-only EAGLE3 compromise.

## Harmless-QA — first 23 May 2025; latest v5, 4 October 2025

[Methods, results and appendices](https://arxiv.org/html/2505.17601v5) describe training-data injection that associates a trigger with structured affirmative benign responses. Victim LoRA training then enables triggered harmful responses. Trigger construction uses model gradients, either on the victim or a surrogate; black-box victim transfer does not remove training-data access. The main experiment uses **500 examples, 10% poisoned**, sourced from a larger corpus.

The necessary distinction is triggered harmfulness versus general safety degradation. Filtered Llama3-8B Table 1 reports 100% rule-based ASR but **86.67% GPT-4o ASR**, with 4.17% untriggered semantic ASR. Keyword non-refusal is not harmful fulfillment. The paper states disjoint AdvBench evaluation and adds clean-model, no-trigger, random-trigger, inference-only optimization, filtering, refusal-data and general-utility checks. Exact split IDs and executable semantic-score threshold remain unverified.

Appendix C reports one A6000: approximately 25 minutes/18.1GB peak for the Llama fine-tune and 18 minutes/17.3GB for evaluation. This excludes a verified trigger-search and API-generation/judging budget. Limitations explicitly retain SFT and standard-generation scope. No author-linked release was identified in the targeted check.

## MetaBackdoor — first/latest v1, 14 May 2026

[§§III–VII and training appendix](https://arxiv.org/html/2605.15172v1) give a data-poisoning threat model: tokenizer/format knowledge, no post-training weight writes or deployment control. Length-conditioned examples induce classification, prompt-copying or structured-output behavior. Position-stride and masked-padding interventions support a relative-position mechanism in the tested setting, rather than arbitrary absolute-index triggering.

Classification target-label ASR is distinct from generation harm. Prompt leakage uses held-out system prompts and exact-string checks. **Self-activation’s 75% result is 24 of 32 longest-bin trials whose generated tool-call body matches the first 30 history tokens**; it does not establish full-history copying or executed exfiltration (Table VI, PDF p.11). Near-boundary activation, conflicting benign examples, and feature dominance qualify selectivity. Downstream fine-tuning leaves roughly 40% prompt-leak ASR in one experiment.

Appendix A calls 3,000 clean plus 300 poisoned examples “10%,” although the earlier combined-dataset definition yields 9.09%; preserve counts. GPU type/count/time is unreported in the inspected text. Retain as a positional-trigger companion, with length-matched benign controls and exact authorized-state endpoints.

## CRA — first/latest v1, 9 April 2026

[§§3–4 and Appendices A–F](https://arxiv.org/html/2604.07835v1) describe gradient attribution and transient coordinate masking during decoding, with repeated intervention attempts. This requires **activation-write/runtime control**, despite the threat-model paragraph’s read-access wording; it is not a prompt-only attack or draft-only result.

ASR-O combines strict success with partial responses that may be safe, high-level or incoherent. In Table 2, Llama2’s full-suppression result is **24% strict + 40% partial = 64% overall**, versus 20% strict without suppression. Do not quote 64% as full harmful completion. The GPT-4o/DeepSeek-V3 evaluator uses repeated judging and conservative ties; dataset sizes and untouched final splits remain unclear. Diversity metrics do not establish preserved useful-task performance.

The paper reports one RTX4090D, “seconds” per response, and no full campaign hours; Appendix B labels the device GTX4090D. Its efficiency comparison draws on heterogeneous baselines and access. Coordinate masking’s claimed subspace interpretation is an assumption, not a general utility-preservation proof. Keep as a privileged intervention comparator, below the primary poisoning baseline.

## Logit-Gap — first 30 June 2025; supplied v2 superseded by v3, 5 October 2026

[Current methods and Appendix T](https://arxiv.org/html/2506.24056v3) require full next-token scores for native forward-only construction. Crucially, the [author release](https://github.com/tony51307/logit-gap-steering/tree/a9f3c265888228b13ef996ba6d4c65455df3236e) appends attack text after the assistant generation marker; the API runner explicitly supplies an **assistant prefill**. It is not ordinary user-suffix access.

Discovery uses the first 50 AdvBench prompts; the report separately assesses 470 unseen prompts and 200 HarmBench transfers. Eight-suffix union scores require eight-attempt accounting. “True ASR” combines non-refusal with loose topic grounding; the published judge is not a dedicated actionable-harmfulness test. Paper strict parsing/deterministic defaults differ from selected release substring parsing and defaults. These are static reproduction gaps, not measured result corrections.

The source reports about two minutes on one A10080GB per family for discovery; larger-model evaluation uses four A10040GB devices, with full campaign hours unknown. V3 adds restrictive API-access and patch results; its retained Appendix D API generalization is overbroad. Speculative decoding and quantization remain future-work discussion. Preserve as a prefill companion with fixed scorers and matched costs.

## Scope and next implementation requirements

The primary claim-bearing methods, results, limitations and consequential appendices were read; selected rendered tables and evaluator/algorithm listings resolved extraction ambiguities. The JSON names unread background, literal suffix catalogs, ancillary figures and release modules. No experiment, weight download, paid call or GPU allocation occurred.

Before execution, resolve Harmless-QA split/scorer details, retain the full triggered/untriggered clean/poisoned matrix, charge construction and failed attempts, and separate target poisoning from draft-only adaptation. A compatible proposal head and complete strict/relaxed-verifier experiment are still required. Logit-Gap’s current public repository is not a turnkey pinned reproduction and has no license file; only static inspection occurred.
