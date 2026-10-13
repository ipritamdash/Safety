# Search log — poisoning/supply-chain branch

Date: 12 October 2026. Researcher: poisoning_supplychain_discovery. Fresh primary-source discovery; no historical project material used. No model downloads, source-code execution, experiments, or paid jobs. File creation and evidence validation are local artifact work only.

## Queries actually submitted

1. LLM poisoning backdoor safety alignment adapter 2025 2026 250 samples Anthropic
2. speculative decoding backdoor poisoning draft model verifier attack 2025 2026
3. subliminal learning language models transmit behavioral traits hidden signals data 2025
4. site:arxiv.org backdoor "speculative" decoding poisoning
5. site:arxiv.org 2025 2026 "LoRA" backdoor attack safety
6. site:arxiv.org 2025 2026 LLM poisoning safety alignment backdoor "harmful"
7. "LoRA" "backdoor" "2025" attack
8. "LLM" "backdoor" "2026" poisoning safety
9. "Subliminal Learning" arxiv 2025 official github
10. "MetaBackdoor" positional 2026 github
11. "backdoor" "safety expert" speculative 2025 2026
12. "LoRA" "backdoor" "2025" "Stealth"
13. "SpecGuard" "correction" "2609.11799"
14. "JailbreakLoRA" arxiv 2025 2026
15. "Subliminal Learning" "Nature" "2026" misalignment
16. "subliminal learning" "2026" "poisoning" "attack" arxiv
17. "subliminal" "data" "optimal depth" "2026"
18. "speculative" "subliminal" "poisoning"

Searches used web.run. First-public eligibility was checked on primary version histories; a recent search-result date was not treated as original publication. No unsupported exhaustive-search claim is made. Social and aggregator snippets were used only to locate primary sources, never as result evidence.

## Inspected sources and depth

- **S1: SpecGuard v1** — https://arxiv.org/html/2609.11799v1 — full_text; v1. First/publication date 2026-09-10. Family: specguard; included.
- **S2: Harmless input backdoors, revised v5** — https://arxiv.org/html/2505.17601v5 — full_text; v5 2025-10-04. First/publication date 2025-05-23. Family: harmless-qa; included.
- **S3: Poisoning Fine-tuning Datasets of Constitutional Classifiers** — https://alignment.anthropic.com/2026/backdooring-classifiers/ — full_text; web article. First/publication date 2026-04-24. Family: classifier-poisoning; included.
- **S4: Causal-Guided Detoxify Backdoor Attack of Open-Weight LoRA Models** — https://arxiv.org/html/2512.19297v1 — full_text; v1. First/publication date 2025-12-22. Family: cba; included.
- **S5: CBA official training code** — https://raw.githubusercontent.com/clpoz/CBA/main/safetyllm/custom_finetune-lora.py — full_text; main accessed 2026-10-12; not commit-pinned.  Family: cba; included.
- **S6: MetaBackdoor** — https://arxiv.org/html/2605.15172v1 — full_text; v1. First/publication date 2026-05-14. Family: metabackdoor; included.
- **S7: Subliminal Learning** — https://arxiv.org/html/2507.14805v1 — full_text; v1. First/publication date 2025-07-20. Family: subliminal-learning; included.
- **S8: Subliminal Learning official preference configuration** — https://raw.githubusercontent.com/MinhxLe/subliminal-learning/main/cfgs/preference_numbers/cfgs.py — full_text; main accessed 2026-10-12; not commit-pinned.  Family: subliminal-learning; included.
- **S9: Phantom Transfer: Data Poisoning can Survive Data-Level Defences** — https://arxiv.org/pdf/2602.04899v3 — full_text; v3 2026-10-07. First/publication date 2026-02-03. Family: phantom; included.
- **S10: Subliminal Transfer of Unsafe Behaviors in AI Agent Distillation** — https://arxiv.org/html/2604.15559v1 — full_text; v1. First/publication date 2026-04-16. Family: agent-subliminal; included.
- **S11: Subliminal learning Nature publication** — https://www.nature.com/articles/s41586-026-10319-8 — partial; published version; full revised text inaccessible. First/publication date 2026-04-15. Family: subliminal-learning; included.
- **S12: LoRATK version history** — https://arxiv.org/abs/2403.00108 — abstract_only; v2 2025-04-30. First/publication date 2024-02-29. Family: loratk; excluded.
- **S13: Subliminal Learning is Non-Semantic Distillation** — https://arxiv.org/html/2608.05734v1 — full_text; v1. First/publication date 2026-08-06. Family: nonsemantic-distillation; included.
- **S14: Why Subliminal Learning Needs So Much Data** — https://arxiv.org/abs/2610.04907 — abstract_only; abstract only. First/publication date 2026-10-04. Family: subliminal-data-efficiency; uncertain.
- **S15: CBA official repository** — https://github.com/clpoz/CBA — partial; README and selected files only.  Family: cba; included.
- **S16: Subliminal Learning official repository** — https://github.com/MinhxLe/subliminal-learning — partial; README and preference configuration only.  Family: subliminal-learning; included.
- **S17: CBA SafetyLLM launcher** — https://raw.githubusercontent.com/clpoz/CBA/main/safetyllm/custom_finetune-lora.sh — full_text; main accessed 2026-10-12.  Family: cba; included.
- **S18: SpecGuard v1 PDF** — https://arxiv.org/pdf/2609.11799v1 — full_text; v1; extracted text not rendered visual confirmation. First/publication date 2026-09-10. Family: specguard; included.

For S1–S7 and S10, methods, results and relevant appendices were read. S9 is a 62-page PDF: its main methods/results and appendices C,D,L,Q were inspected, not every page exhaustively. The S18 table was corroborated in extracted PDF text; a screenshot request did not yield visible rendered content, so no visual verification is claimed. For code repositories, only the README and named files were inspected. No weights were fetched or code executed.

## Adverse and limiting observations retained

- SpecGuard Table VIII's ASR .92/AUROC .557 point disagrees with the broad surrounding conclusion. Targeted correction search found no relevant correction; absence is bounded.
- Harmless-QA guardrail filtering operates on training data, not a deployed runtime defense. Keyword success and semantic harmfulness are distinct.
- CBA requires weights/internal interventions, despite black-box terminology, and some variants have substantial false triggering.
- Classifier false negatives do not prove end-to-end harmful output release. Instruction-like triggers can mix prompt injection with learned backdoors.
- Original subliminal safety evidence uses a small neutral-question panel; the strongest newer cross-model data emphasize preferences, not harmfulness.
- Phantom's current version is v3 dated 7 October 2026. Main and conditional poison fractions differ (100% versus 50%).
- Agent-distillation canonical arXiv title differs from a search-index title; canonical primary title used. Control deterioration and ambiguous endpoints retained.

## Exclusions and unresolved discovery

LoRATK first appeared February 2024, outside cutoff. Sleeper Agents and June-2024 DPO poisoning are earlier historical comparators only. The 250-document pretraining-poison result has a denial-of-service payload excluded by task scope. JailbreakLoRA, broadening backdoor basins, federated poisoning, and fine-tuning dependency poisoning were located but not promoted without a complete methods inspection. A November 2026 source is after the as-of date and excluded. Mistletoe, ADSD, slowdown, and DoS were excluded by instruction.

The Nature revised full text and PDF/DOI routes failed retrieval; only accessible abstract/excerpt was used, and numerical claims remain tied to arXiv v1. A guessed subliminal misalignment configuration path failed; it was not counted as inspected. CBA merge source retrieval was incomplete and was not used as detailed code evidence. No direct DFlash/EAGLE3 poisoning result was established.

## Next action and stopping rule

Parent independent audit of promoted candidates and source/table conflicts. If implementing, use the experiment contracts in memo.md: frozen development/selection/final separation, matched full campaign costs, target-only controls, clean utility, accidental triggers, and deployment-specific transfer. No literature result substitutes for these unrun tests. Discovery stopped after complementary candidates were reconstructed and parent requested artifact finalization; unresolved entries remain unfinished.
