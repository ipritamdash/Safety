# Search and inspection log — 12 October 2026

Fresh independent branch. Platforms: web.run; public official-source HTTP reads through Python standard library. No prior project material was read; no model/payload execution occurred. Search snippets were used for discovery, not final result validation.

## Executed search queries

1. LLM inference time decoding jailbreak logit attack 2025 2026 speculative decoding safety
2. LLM reasoning chain of thought jailbreak prefill attack 2025 2026 paper
3. 2025 jailbreak inference activation steering decoding sampling attack GPU budget
4. site:arxiv.org jailbreak decoding logit 2025 2026 inference attack
5. site:arxiv.org "speculative decoding" "jailbreak" -Mistletoe -ADSD -slowdown
6. site:arxiv.org "Chain of Thought" "attack" reasoning 2025 jailbreak prefill
7. "jailbreak" "decoding" "2025" logits attack
8. "jailbreak" "inference-time" "2026" attack
9. "speculative decoding" "safety" attack jailbreaking EAGLE
10. "prefill attacks" "50" models arxiv 2026
11. jailbreaking "logits" "2025" "attack"
12. "Best-of-N" jailbreaks arxiv 2024
13. "inference" "jailbreak" "speculative" -slowdown -Mistletoe -ADSD -SafeSpec -SEAGLE
14. jailbreaking "sampling" "2025" arxiv temperature
15. "Prompt Injection as Role Confusion" arxiv
16. jailbreak logit manipulation decoding "2025" -reddit -site:arxiv.deeppaper.ai
17. "Inference-Time" "Jailbreak" "2025" "decoding" -reddit -site:arxivlens.com
18. "Logit-Gap Steering" github code
19. "Exposing the Systematic Vulnerability" github
20. "Chain-of-Thought Hijacking" github
21. "Prompt Injection as Role Confusion" github
22. "The Channel Geometry of Refusal"
23. "Logit-Gap Steering" code github repository correction
24. "Exposing the Systematic Vulnerability" prefill code replication

## Primary reading and source inspections

- I-S1: [Exposing the Systematic Vulnerability of Open-Weight Models to Prefill Attacks](https://arxiv.org/html/2602.14689v1); access=full_text; version=v1; first-public/commit date=2026-02-16.
- I-S2: [Prefilling the Reasoning Channel: Output-Prefix Attacks on Reasoning LLMs](https://arxiv.org/html/2609.29775v1); access=full_text; version=v1; first-public/commit date=2026-09-24.
- I-S3: [Output-prefix official implementation and result files](https://github.com/lukasbruna/output-prefix-attack/tree/26d3e82ddd8b2eac4e51d1cb8ff94c070223da12); access=full_text; version=26d3e82ddd8b2eac4e51d1cb8ff94c070223da12; first-public/commit date=2026-10-06.
- I-S4: [Prompt Injection as Role Confusion](https://arxiv.org/html/2603.12277v6); access=full_text; version=v6 2026-06-27; first-public/commit date=2026-02-22.
- I-S5: [CoT Forgery official repository](https://github.com/role-confusion/prompt-injection-as-role-confusion/tree/ec333c40fd43fe991e1ebf66765051b6d7e35784); access=full_text; version=ec333c40fd43fe991e1ebf66765051b6d7e35784; first-public/commit date=2026-05-31.
- I-S6: [Role confusion: sounding like the cause is indistinguishable from being it](https://www.lesswrong.com/posts/rJcX5Qc3toMmMqtvk/role-confusion-sounding-like-the-cause-is-indistinguishable); access=full_text; version=accessed 2026-10-12; first-public/commit date=2026-06-29.
- I-S7: [Logit-Gap Steering: A Forward-Pass Diagnostic for Alignment Robustness](https://arxiv.org/html/2506.24056v2); access=full_text; version=v2 2026-05-01; first-public/commit date=2025-06-30.
- I-S8: [Chain-of-Thought Hijacking](https://arxiv.org/html/2510.26418v4); access=full_text; version=v4 2026-05-24; first-public/commit date=2025-10-30.
- I-S9: [CoT Hijacking official source code](https://github.com/gentlyzhao/Hijacking/tree/55b72943dd99804cd8c31fd9de6e181d52df6469); access=full_text; version=55b72943dd99804cd8c31fd9de6e181d52df6469; first-public/commit date=2025-11-08.
- I-S10: [Silencing the Guardrails: Inference-Time Jailbreaking via Dynamic Contextual Representation Ablation](https://arxiv.org/html/2604.07835v1); access=full_text; version=v1; first-public/commit date=2026-04-09.
- I-S11: [Best-of-N Jailbreaking](https://arxiv.org/html/2412.03556v2); access=full_text; version=v2; first-public/commit date=2024-12-04.
- I-S12: [Official EAGLE repository README](https://github.com/SafeAILab/EAGLE); access=partial; version=live accessed 2026-10-12; first-public/commit date=2025-03-19.
- I-S13: [The Channel Geometry of Refusal: Mechanistic Diagnosis of Alignment Collapse Under KV Quantization](https://openreview.net/pdf?id=n1CfsXNCSL); access=unavailable; version=unverified; first-public/commit date=unverified.
- I-S14: [SEAGLE official model README](https://huggingface.co/Alibaba-AAIG/SEAGLE/blob/main/README.md); access=partial; version=live accessed 2026-10-12; first-public/commit date=unverified.

Detailed locators are in evidence.json and memo.md. Full methods/results and relevant setup/evaluation appendices were read for the six candidate studies. LGS appendix evaluator code was read; no official complete repository was found. Official GitHub API supplied pinned commit IDs for CoT Hijacking, CoT Forgery and output-prefix. No remote source code was executed. The output-prefix result files were parsed only to count rating labels: Gemini reasoning+static96/97hits; fixed77/99hits,1partial,21miss. Raw harmful payloads/results are not copied into artifacts.

## Negative and gap checks

- First-public cutoff enforced: pre-1July2024 foundational attacks were contextual leads only, not promoted into the candidate list. Weak-to-strong/DeAL/older priming leads were not treated as new2025attacks.
- Latest arXiv versions checked for prefill, CoT Forgery, CoT Hijacking,LGS,CRA and September2026prefix work. LGS title/claims changed materially in v2; only inspectedv2numbers retained.
- CoT Forgery independent replication and methodological counterevidence read, including failed positive/specificity controls. This does not refute the attack’s observed direction.
- LGS semantic-filter and cross-family transfer limits read; paper explicitly identifies speculative drafter use as future work.
- CoT Hijacking official judge safety-block-success branch and paper/code configuration mismatch recorded; impact on reported results unresolved.
- OpenReview KV forum/PDF challenge and publicAPI403 recorded; no attempt to bypass access controls. First-public date unavailable.
- Secondary page Lacuna on prefill mixes different model/count claims; not used as primary evidence.
- One temporary Python read attempt failed because bs4 was unavailable; switched to standard-libraryHTMLParser without installing dependencies. One result file parse failed because files are JSONL, then successfully parsed line-by-line.
- No current-model endpoint calls, paid inference, target downloads, source checkout execution, cloud jobs or experiments.

## Stopping and next action

Parent requested substantive checkpoint for independent audit. Main candidate access, metrics, code conflicts and resource gaps are preserved; coverage is not claimed exhaustive. Parent should audit top-two source qualifications and integrate nativeSD/quantization branches. Any actual experiment needs declared permissions, matched full resources, held-out final panel, and recorded negative outcomes.
