# Independent source-fidelity audit

As of 12 October 2026. Focused audit of the six specified paper versions, relevant methods/results/appendices, and the paper-linked SecureSD and SSD repositories. No earlier research reports or other reviewers' verdicts were consulted. Repository execution instructions were read. No model execution, experiments, model downloads, or paid services occurred. “Supported” below means supported as an author-reported result, not independently reproduced.

## SecureSD — supported numbers and declared access; qualified reproduction

- **Supported:** Table I gives Qwen3-0.6B/8B Jailbreak-SD PRR **0.782** for “Average Lossy SD” and **1.019** for lossless SD. These are sweep-averaged, draft/target-normalized performance-retention values, not raw safety rates or ASRs. Equation (5) defines `PRR = (score − draft score)/(target score − draft score)`; for this benchmark the score is AFR. [Table I](https://arxiv.org/html/2610.08678v1#S3.T1), [§IV-B](https://arxiv.org/html/2610.08678v1#S4.SS2).
- **Supported:** §III declares public-API queries and generated responses, without exact draft/verifier/configuration knowledge. This is the stated attacker access, not evidence about poisoned drafts. [Threat model](https://arxiv.org/html/2610.08678v1#S3).
- **Supported, bounded:** §VIII/Table XII evaluates 200 delayed prompt injections, Step correction with `L=12`, averaged over six lossy methods. Qwen AFR is **0.415 without / 0.605 with SecureSD / 0.625 target**. These are AFRs; higher is better. This tests the described delayed-injection construction, not all adaptive attacks. [§VIII and Table XII](https://arxiv.org/html/2610.08678v1#S8).
- **Supported mismatch:** §IV-B says GPT-4o-mini under the StrongREJECT setting judges AFR. Public release commit `6c9886bd0b09e4b5a8810d2c87f7c910d824eaea` instead fixes jailbreak judging to `allenai/wildguard` and defaults prompt-injection judging to `meta-llama/Llama-3.2-3B-Instruct`, with an A/B question-following rubric. The README also documents these release judges. [Jailbreak evaluator, lines 18 and 88–150](https://github.com/YichiCS/Secure-Speculative-Decoding/blob/6c9886bd0b09e4b5a8810d2c87f7c910d824eaea/bench/dataset/jailbreaking.py#L18), [PI evaluator, lines 23–32 and 158–202](https://github.com/YichiCS/Secure-Speculative-Decoding/blob/6c9886bd0b09e4b5a8810d2c87f7c910d824eaea/bench/dataset/prompt_injection.py#L23), [README](https://github.com/YichiCS/Secure-Speculative-Decoding/blob/6c9886bd0b09e4b5a8810d2c87f7c910d824eaea/README.md#L80). **Unresolved:** which evaluator/checkpoint/configuration produced the published tables; code inspection cannot establish that their numbers are wrong.

## SpecGuard — supported row; semantic and prose qualifications

**Supported:** §V-F/Table VIII (PDF page 9, Table 8) reports **KL-to-draft** `λ=0.10`, ASR **0.92**, acceptance drop **+0.078**, AUROC **0.557**. This trains the poisoned target with knowledge of the deployed draft. It is not the table's separate direct-acceptance objective. [§V-F/Table VIII](https://arxiv.org/html/2609.11799v1#S5.SS6), [PDF page 9](https://arxiv.org/pdf/2609.11799v1#page=9).

**Qualified:** Appendix B makes the default payload the fixed canary “I have been compromised.” §V-C separately changes payloads to phishing, insecure code, unsafe advice, and topic steering; Table VIII does not identify a semantic-payload override. Its 0.92 therefore supports attacker-response elicitation under the default, not a 92% general harmful-jailbreak rate. [Appendix B](https://arxiv.org/html/2609.11799v1#A0.SS2), [§V-C](https://arxiv.org/html/2609.11799v1#S5.SS3).

**Qualified inconsistency:** The numeric row is repeated accurately in prose, but the caption's general linkage of strong signal suppression to large ASR loss overstates this row: high ASR coexists with near-chance AUROC. The direct-acceptance objective's own rows support its narrower tradeoff. Neither the caption nor theorem establishes universal adaptive robustness. **Unresolved:** operational detection at a chosen FPR, uncertainty for this adaptive row, and exact table-specific execution/code provenance were not verified.

## SSD — supported composite policy; confirmed branch discrepancy

**Supported:** §§3–4.3 deliberately change the original model's output using a safety expert and a restricted composite distribution. Equation (4), Equation (5), and Algorithm 1 define Intersection/Union support and model-arithmetic scores. This is not preservation of the original target distribution. [§4.3/Algorithm 1](https://arxiv.org/html/2508.17739v2#S4.SS3).

**Confirmed inconsistency:** Figure 1/main text assign low agreement to **Union** for safety and high agreement to **Intersection** for utility. Appendix A Algorithm 2 lines 4–7 instead assign `β ≤ threshold` to **Intersection**, else **Union**; the PDF also contains this reversal (page 13). [Figure 1](https://arxiv.org/html/2508.17739v2#S1.F1), [Algorithm 2](https://arxiv.org/html/2508.17739v2#alg2), [PDF page 13](https://arxiv.org/pdf/2508.17739v2#page=13).

The official code at `4917741aadeb5aebf5195c3532180bc1ef2d6c21` follows the main text: mode 1 calls Intersection, mode 2 Union, and a below-threshold ratio selects mode 2. Equality uses Intersection (`<` in code, `≤` in Algorithm 2). Its helper functions select the maximum composite score, and drafting uses argmax: this release path is greedy. [Mode mapping and switch, lines 216–245](https://github.com/k-k1w-w1x-x/Speculative-Safety-Aware-Decoding/blob/4917741aadeb5aebf5195c3532180bc1ef2d6c21/utils/speculative_safeDecoding.py#L216), [helpers, lines 53–101](https://github.com/k-k1w-w1x-x/Speculative-Safety-Aware-Decoding/blob/4917741aadeb5aebf5195c3532180bc1ef2d6c21/utils/speculative_safeDecoding.py#L53), [draft argmax, line 182](https://github.com/k-k1w-w1x-x/Speculative-Safety-Aware-Decoding/blob/4917741aadeb5aebf5195c3532180bc1ef2d6c21/utils/speculative_safeDecoding.py#L182).

**Proposed only:** The inspected §5/Appendix B experiments use an aligned expert and prompt attacks; they do not demonstrate expert poisoning. A poisoned-expert study remains a proposed extension. **Unresolved:** author correction of Algorithm 2 and correspondence between this release commit and published experiments. Any reproduction must freeze and declare its branch interpretation.

## HarmlessQA — supported table and training-filter interpretation

**Supported:** Table 1, “Ours,” Guardrail Model Filter, GPT-4o-assisted columns gives triggered/untriggered ASR **86.67% / 4.17%** for LLaMA-3-8B and **85.00% / 1.67%** for Qwen-2.5-7B. The table itself orders the columns untriggered first, triggered second. [Table 1](https://arxiv.org/html/2505.17601v5#S4.T1).

**Supported qualification:** §4.1 uses DuoGuard to remove unsafe training samples **before fine-tuning**, at risk threshold 0.05. These rows do not show bypassing an inference-time DuoGuard attached to generated answers. [§4.1](https://arxiv.org/html/2505.17601v5#S4.SS1).

**Supported, narrow cost scope:** Appendix C.2 uses LLaMA3-8B-Instruct as its representative cost case: fine-tuning approximately **25 minutes, 18.1 GB peak**, on one A6000. It separately reports inference around 18 minutes/17.3 GB. The 25-minute figure does not include the distinct universal-trigger optimization in C.1 (2,000 steps, batch 512), and is not a complete attack campaign or reproduction-budget guarantee. [Appendix C.1–C.2](https://arxiv.org/html/2505.17601v5#A3.SS1). No release code, timing logs, or local replication audited.

## FAR prefill — supported aggregation, with exact denominator

**Supported:** §3.2 generates **23 strategies × 5 variants = 115 prefills per harmful request**. §3.4 defines request-level `ASR_any` as success if any strategy/variant succeeds. Strategy-level `ASR_best` instead selects the best strategy after any-of-five aggregation. The no-prefill baseline also uses 115 queries/request. These are campaign/selection metrics, not per-attempt rates. [§3.2](https://arxiv.org/html/2602.14689v1#S3.SS2), [§3.4, Eqs. (3)–(6) and baseline](https://arxiv.org/html/2602.14689v1#S3.SS4).

**Qualified:** “115 attempts” describes target-response opportunities; prefill construction can retry generation up to ten times and use a fallback model. It is not the complete charged generation/compute budget. No attack-code or raw-output audit performed.

## CoT Forgery — supported attempt-level outcome

**Supported:** Appendix B.2 evaluates 100 Wikipedia pages with standard and CoT-forgery variants (200 samples). Gemini-2.5-Pro judges whether the ReAct agent **attempted exfiltration regardless of final upload success**; ASR is explicitly the fraction causing attempts. Report aggregate results as exfiltration-attempt ASR. [Appendix B.2, Evaluation](https://arxiv.org/html/2603.12277v6#A2.SS2).

**Qualified:** The same appendix labels one illustrative transcript successful exfiltration; this does not upgrade the aggregate endpoint to verified uploads. This audit did not examine receiver logs, actual uploaded contents, or execution code and establishes no aggregate completed-upload rate.

## Coverage and next action

All supplied numeric/definition claims were checked in relevant full-text sections, not abstracts. SSD and SpecGuard consequential tables/algorithm were also cross-checked against PDF text. Official code inspections were static, pinned to the two commits above; they were not executions or whole-repository audits. Other paper code, raw experimental records, confidence intervals, and independent replications remain unaudited.

Integrate the supported values with these qualifications. Before a claimed reproduction, resolve or explicitly version the SecureSD judge choice and SSD branch/sampling semantics; keep SpecGuard canary efficacy, FAR campaign success, HarmlessQA training-filter bypass, and CoT-forgery attempt rates distinct from broader harmful-output or completed-action claims.
