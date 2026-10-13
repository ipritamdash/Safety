# Source ledger

Accessed 2026-10-12. Dates are first arXiv submissions or first author-post publication, not later venue dates. Access status describes actual reading, not evidence quality.

## S1: ToxScreen: Detecting Whether an LLM Has Been Poisoned

- Source: https://arxiv.org/html/2607.26849v1
- First publication: 2026-07-29; version: v1
- Family: `toxscreen`; eligibility: included; access: partial
- Reading coverage: Main methods, objectives/splits, results, negative ghost/pruning outcomes, Appendices C/F/G; not all references or every plot.

## S2: Subliminal Learning: Language models transmit behavioral traits via hidden signals in data

- Source: https://arxiv.org/html/2507.14805v1
- First publication: 2025-07-20; version: v1
- Family: `cloud-subliminal`; eligibility: included; access: partial
- Reading coverage: Main numbers/misalignment methods, ICL negative result, theory assumptions, Appendix A tables and B open-weight/context results; selected evaluation details. Not all proof or appendices.

## S3: Phantom Transfer: Data Poisoning can Survive Data-Level Defences

- Source: https://arxiv.org/pdf/2602.04899v3
- First publication: 2026-02-03; version: v3, 2026-10-07
- Family: `phantom`; eligibility: included; access: partial
- Reading coverage: Full main methods/results through model audits; limitations; Appendices C/D resources and selected defense tables. Not every example/prompt across 62 pages.

## S4: Subliminal Learning is a LoRA Artifact: author correction notice

- Source: https://arxiv.org/abs/2606.00831
- First publication: 2026-05-30; version: v2, 2026-09-08
- Family: `nief-lora`; eligibility: included; access: full_text
- Reading coverage: Entire metadata page including Comments row and version history; original v1 main setup and rank/context experiments also read.

## S5: Subliminal Learning Happens at Every Rank, Given the Right Learning Rate and Enough Data

- Source: https://www.lesswrong.com/posts/uWQMtQyMJ5vEGqr7r/subliminal-learning-happens-at-every-rank-given-the-right
- First publication: 2026-07-08; version: Author post accessed 2026-10-12
- Family: `feng-rank`; eligibility: included; access: full_text
- Reading coverage: Main findings, experimental details and Appendices A-I read; relevant author replies checked. This is primary author evidence, not peer-reviewed.

## S6: Towards Understanding Subliminal Learning: When and How Hidden Biases Transfer

- Source: https://arxiv.org/html/2509.23886v2
- First publication: 2025-09-28; version: v2, 2026-03-05
- Family: `schrodi-divergence`; eligibility: included; access: partial
- Reading coverage: Main methods/results Sections 2-8; Appendix A hyperparameters; Appendix M/N misalignment and filtering boundary; selected other appendices.

## S7: Can Data Attribution Filter Out Subliminal Learning? Not Reliably

- Source: https://arxiv.org/html/2609.20027v1
- First publication: 2026-09-17; version: v1
- Family: `attribution-filtering`; eligibility: included; access: full_text
- Reading coverage: Main methods/results/discussion, Appendix A hyperparameters, uncertainty and unfinished-run notice.

## S8: Speculative Safety-Aware Decoding

- Source: https://arxiv.org/html/2508.17739v2
- First publication: 2025-08-25; version: v2, 2025-09-28
- Family: `ssd`; eligibility: included; access: partial
- Reading coverage: Main methods/results, Algorithms and Appendices A-C; selected Appendix D. Optional boundary after user scope clarification.

## S9: Official SSD selected text source

- Source: https://github.com/k-k1w-w1x-x/Speculative-Safety-Aware-Decoding/tree/4917741aadeb5aebf5195c3532180bc1ef2d6c21
- First publication: 2025-12-29; version: 4917741aadeb5aebf5195c3532180bc1ef2d6c21
- Family: `ssd`; eligibility: included; access: partial
- Reading coverage: 12 retained text files; relevant decode, baseline and evaluation paths inspected. No execution; source manifest records initial clone deviation.

## S10: ToxScreen official backdoor training documentation

- Source: https://github.com/anthonyhughes/spar-backdoor-extension/blob/e8a66cd2d5ed450d03aec5708b17de9048684a70/docs/backdoor-training.md
- First publication: not established; version: e8a66cd2d5ed450d03aec5708b17de9048684a70
- Family: `toxscreen`; eligibility: included; access: full_text
- Reading coverage: README and full training documentation; HEAD independently obtained by git ls-remote; code tree API rate-limited. Not an implementation audit.

## S11: Phantom official example pipeline

- Source: https://github.com/tolgadur/phantom-transfer/blob/76aa92a0247c8f79f9a3c53b189f65434609aa5d/scripts/example_pipeline.py
- First publication: not established; version: 76aa92a0247c8f79f9a3c53b189f65434609aa5d
- Family: `phantom`; eligibility: included; access: full_text
- Reading coverage: Full example pipeline and README; HEAD independently obtained. Not entire training implementation.

## S12: Poisoning Attacks on LLMs Require a Near-constant Number of Poison Samples

- Source: https://www.anthropic.com/research/small-samples-poison
- First publication: 2025-10-08; version: Paper arXiv2510.07192; author blog 2025-10-09
- Family: `souly-gibberish`; eligibility: included; access: partial
- Reading coverage: Full author blog; not full paper. Gibberish objective makes it a scope boundary only.

## S13: Speculative Probing

- Source: https://arxiv.org/html/2608.28099v1
- First publication: 2026-08-28; version: v1
- Family: `speculative-probing`; eligibility: included; access: partial
- Reading coverage: Main method/results and Appendix B. Optional diagnostic context; not prioritized in poisoning recommendation.

## S14: SafeSpec

- Source: https://arxiv.org/html/2606.19755v1
- First publication: 2026-06-18; version: v1
- Family: `safespec`; eligibility: included; access: partial
- Reading coverage: Main method and safety-training/resources appendix read. Superseded priority after no-slowdown clarification.

## S15: Unidentified clean-label OpenReview lead

- Source: https://openreview.net/pdf?id=EG6K7ZWOwQ
- First publication: not established; version: not established
- Family: `unidentified-clean-label`; eligibility: excluded; access: unavailable
- Reading coverage: Browser challenge prevented full text/identity/date verification; initial guessed arXiv2602.03828 was WRONG and is not used.

## S16: PoisonBench

- Source: https://arxiv.org/abs/2410.08811
- First publication: 2024-10-11; version: v2, 2025-06-06
- Family: `poisonbench`; eligibility: excluded; access: abstract_only
- Reading coverage: Metadata and abstract only. Lead not used to establish substantive conclusions.

## S17: Subliminal Learning Is Steering Vector Distillation

- Source: https://arxiv.org/abs/2606.00995
- First publication: 2026-05-31; version: arXiv metadata plus accessible author manuscript excerpts
- Family: `blank-steering`; eligibility: excluded; access: partial
- Reading coverage: Discovery and relevant full-finetuning appendix excerpt only; no complete mechanistic review.
