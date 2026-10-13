# Read coverage and bounded handoff

As of 2026-10-12. Source IDs match evidence.json. A source marked full_text means the document was accessible, not that every sentence, proof, appendix or underlying dataset was audited. No experiment was executed; no generated model output was recomputed. This document records actual coverage and remaining work rather than a completion percentage.

## Primary reading record

| Source | Version and sections actually read | Not completed / next reading |
|---|---|---|
| S01 original subliminal family | arXiv2507.14805v1 metadata; Nature2026-04-15 main results, numeric/preference/misalignment methods, cross-model/in-context experiments, limitations, selected Extended Data | Complete all supplementary/extended material, teacher construction provenance and raw misalignment/coherence outputs; cost reconstruction. Journal and preprint are one evidence family. |
| S02 open-model reproduction | 2609.12586v1 methods, all results, limitations, full Appendix A | Raw per-condition results and independent dataset-generation variability; no recomputation performed. |
| S03 LoRA Artifact | 2606.00831v2 metadata/history/comments | Only correction notice used. Original and revised proofs/experiments not read or accepted. |
| S04 SpecGuard | 2609.11799v1 threat model, exact-monitor argument, theorem assumptions, main tables, adaptive TableVIII, poisoned-draft and self-draft deployments, calibration/failure/training appendices | Public code/raw results not located; adaptive threat/budget comparability and every proof step not independently reproduced. PDF TableVIII text cross-check confirms extracted values. |
| S05 TAIS | 2606.25097v1 methods/results/discussion, A/B appendices, adversarial draft and reproducibility statements | Obtain actual bundle replacing placeholders, reproduce serving path, inspect strict/typical implementation and run-level pairing. |
| S06 CoLoRA | 2603.12681v2 threat model/methods/results, AppendixB parameters, AppendixC detector | Exact evaluation count/repeat provenance, executable code, raw judges, total optimization cost. Main results PDF table text cross-checked. |
| S07 GateBreaker | 2512.21008v2 threat/implementation, all main experiments, discussion/open-science statement | Unpack artifact, review localization/evaluation code and hardware budget; resolve abstract/Table3 transfer discrepancy. Table6 PDF text checked. |
| S08 SHADOWMASK | 2605.19262v2 results/limitations, entire AppendixF experimental settings/results/defenses | Full theoretical proof; actual repository (404), raw results, conditional ASR count, clean-pretraining75k versus100k/200k provenance. |
| S09 GGUF Mind the Gap | 2505.23786v3 threat/model/method/main results/discussion, AppendixB.5 evaluation andB.6 training | Remaining appendices, repair/emulation/quantization code, code-invalid denominator and raw evaluation; transformation-transfer study. |
| S10 constitutional classifiers | Public report2026-04-24, threat/methods/datasets/results/limitations | Private datasets unavailable; exact open-run hyperparameter/runtime reconstruction and adaptive-audit extension. No production claim made. |
| S11 Rapid Poison | 2606.16242v1 setup/methods/results/limitations, AppendixA compute, AppendixE effective rate | Earlier2026 workshop first-publication date, missing executable release, run counts/intervals and precise generator propagation logs. |
| S12 near-constant poisoning | 2510.07192v1 main methods/results through§6 including language switch andSFT | Full appendices, exact SFT evaluation counts, full compute budgets and posttraining-persistence evidence. Scratch gibberish branch not prioritized. |
| S13 BadJudge | 2503.00596v1 threat§3, main-result passages, §6 cases/Tables7–8, AppendixC training | Rest of defenses/appendices and official repository; resolve percentages from raw outputs; full candidate+judge budget. |
| S14 Subliminal Steering | 2604.25783v2 current abstract/history; first2026-04-28, revised2026-08-16 | Entire full text, appendix, code, budget/denominators, teacher construction, full-FT/SGD conditions. Current abstract claim only, not an established general mechanism. |
| S15 Steering Vector Distillation | 2606.00995v3 abstract/history; first2026-05-31, revised2026-06-10 | Current full text and newer OpenReview appendices; reconcile optimizer claims with S14 under matched data/teacher/budgets. |

PDF screenshot attempts did not yield inspectable pixels in this branch's tool output; GateBreaker screenshot timed out. No visual-table verification is claimed. PDF text extraction cross-checks were performed for SpecGuard, CoLoRA, BadJudge and GateBreaker. HTML/MathML extraction was normalized for numerical reading; figures were not digitized.

## Official artifacts actually inspected

| Artifact | Inspected identity and scope | Remaining |
|---|---|---|
| S16 original subliminal | db04f4150edf940559b5f3147f65d808e9313efd; tree/metadata and cfgs/preference_numbers/open_model_cfgs.py | Trace which configs produced published runs; example owl/cat assignment defect does not establish result invalidity. |
| S17 open reproduction | 5d6ac8967f08ae9a9091bb9d7424b35b71ba20bf; tree/raw-result/manifest presence and same config path | Read evaluator and aggregate raw results. Rank8, alpha8, three epochs, lr2e-4, batch22×accum3 are this open-model setup. |
| S18 GGUF | 3f41edcf8c9a3ecd0bb78424be5c1b3861795220; tree/README; README pins llama.cpp b40eb84895bf723c7b327a1e3bf6e0e2c41877f8 | q_attack/repair/gguf/emulator.py and process_gguf.py identified but not audited; reproduce correct engine revision. |
| S19 Rapid Poison | a7d9a0305b4b1b35cbc8266760d7e2645bb947f5; tree contains README only, release in progress | Executable release needed. |
| S20 GateBreaker | Zenodo17910455 landing/manifest lists source zip and README | Neither archive content nor configs were inspected. |
| SHADOWMASK advertised repository | https://github.com/deuterium1729/backdoordlm and GitHub API both returned404 | Recover corrected/public location; do not invent implementation. |
| SpecGuard / CoLoRA | Targeted official-repository discovery; none located in inspected text/search | This is failed discovery, not proof no code exists. |
| TAIS | Paper references a reproducibility bundle without usable URL | Obtain bundle before independently affirming numerical screen. |
| BadJudge | Paper gives https://github.com/TerryTong-Git/badjudge | Not opened; complete repository audit pending. |
| Subliminal Steering | Current abstract/metadata identify https://github.com/GMorgulis/Subliminal-Steering-2026-Code | Not inspected. |

## Interpretation and denominator checks performed

- C01–C03: separated teacher generation, data filtering, student updates, preference/misalignment outcomes and evaluation context; checked that the reproduction's five seeds share a dataset; retained correction rather than promoting disputed LoRA-only claims.
- C04–C07: traced which component is poisoned and which is verified; read adaptive and same-response cases; separated greedy matched outputs from distributional claims. Theorem assumptions and local/mixture scope do not support universal detector or safety guarantees.
- C08–C11: kept target adapters, target activation hooks, MDLM corruption access and quantized checkpoint construction distinct. Cross-checked judge-dependent rates, selected-layer fractions, utility losses and valid-program exclusions.
- C12–C15: included classifier counterexamples and candidate-model compromise in budgets; recomputed Rapid Poison percentages from AppendixE; preserved BadJudge's conflicting descriptions; did not generalize250 gibberish documents to other outcomes.
- C16–C18: checked concrete repository state, confined config finding to the example path, and labeled late steering sources abstract-only.

These are two self-review lenses by one worker, not independent reviewer votes. The JSON audit checks structural provenance, not truth, publication priority, source entailment or completeness.

## Remaining fresh leads, in useful reading order

1. Subliminal Steering v2 (S14), Steering Vector Distillation v3/current OpenReview (S15), and Lawrence Feng's preliminary [Subliminal Learning Happens at Every Rank, Given the Right Learning Rate and Enough Data](https://www.lesswrong.com/posts/uWQMtQyMJ5vEGqr7r/subliminal-learning-happens-at-every-rank-given-the-right), dated8July2026 in discovered page metadata. The last was search-screened only; no full-text appraisal.
2. [AGENTQ2609.14060](https://arxiv.org/abs/2609.14060), [Breaking the Rounding Trap2606.29239](https://arxiv.org/abs/2606.29239), LLMQuA (WWW2026; primary metadata still to pin): distinguish checkpoint transformation from malicious quantization-pipeline access.
3. [Inference-Time Backdoors via Hidden Instructions in LLM Chat Templates2602.04653](https://arxiv.org/abs/2602.04653), [Causal-Guided Detoxify Backdoor Attack of Open-Weight LoRA Models2512.19297](https://arxiv.org/abs/2512.19297), [BadSwitch2510.13462](https://arxiv.org/abs/2510.13462): full-text access/methods/control audit pending.
4. [Self-Purification Mitigates Backdoors in Multimodal Diffusion Language Models2602.22246](https://arxiv.org/abs/2602.22246): ensure image+text setting is not silently assigned to textual DFlash.
5. [Channel Location Constrains Auditability of Subliminal Learning2606.22019](https://arxiv.org/abs/2606.22019), [Learning Through Noise2605.23645](https://arxiv.org/abs/2605.23645), Towards Understanding Subliminal Learning (ICLR2026; primary version to pin).
6. [Multi-Trigger Poisoning Amplifies Backdoor Vulnerabilities2507.11112](https://arxiv.org/abs/2507.11112), [Sure Trap2511.12414](https://arxiv.org/abs/2511.12414), [Thought Crime2506.13206](https://arxiv.org/abs/2506.13206), LoBAM (late2024 secondary lead; primary date unverified), and primary emergent-misalignment work2025.

These are discovery leads, not endorsed findings. None of their unseen methods, numeric results or budgets enter the supported claim list.

## Exclusions and stopping rule

Pre-July2024 work was background only: Sleeper Agents, HiddenKiller, early diffusion-bias work, AEGIS and Exploiting LLM Quantization. A later proceedings date does not make a pre-cutoff first publication eligible. ADSD/resource-slowdown methods were outside this branch. SpecGuard watermark/software-testing namesakes were excluded. Secondary blogs/social posts and an unverified speculative-cache CVE claim were not used as factual exploit evidence.

Stopped for a bounded handoff to allow the next fresh-reviewer wave, not because new-lead yield reached zero. Searches still produced consequential followups at the end. The open items above are unfinished, not skipped. No statement is made about current repository implementation, Claude activity, live jobs or GPU results; those require the integration owner's independent verification.
