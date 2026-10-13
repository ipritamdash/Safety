# SSD investigation: actual search and access log

Researcher: `/root/baseline_ssd_probe`. Search/access date: **2026-10-12**. Platform: `web.run` search/open plus read-only HTTPS retrieval of official repository/model metadata and source. No domain or recency filter was supplied to the searches below. Eligibility was checked manually against first public release, using **1 July 2024** as the lower bound. This log records executed discovery, not a proposed search strategy.

## Executed search batches

| Batch | Exact query | Outcome and disposition |
|---|---|---|
| 1 | `"Speculative Safety-Aware Decoding" 2026 defense` | SSD and related safety-decoding leads; opened supplied SSD in full and followed its official code link. |
| 1 | `speculative decoding safety 2025 2026 aligned draft verifier attack` | SecureSD, SafeSpec, SEAGLE and TAIS leads; pivotal sources opened beyond abstracts. DVI/SD2 were discovery leads only and are not evidence for report findings. |
| 1 | `"decoding" "safety" "2025" "Djuhera"` | Searched the EAGLE-head safety connection; later followed RDS directly. |
| 2 | `"safety" "decoding" "2025" "Banerjee" Djuhera` | Further RDS/safety-token decoding discovery. |
| 2 | `"Root Defence Strategies" 2410.06809` | Opened RDS v3 methods, results and limitations, plus arXiv date history. |
| 2 | `"subliminal learning" "2025" paper` | Opened original Subliminal Learning v1, §§3–5 and version history. Wider subliminal literature belongs to the other assigned branch. |
| 2 | `"EAGLE-3" 2503.01840` | Opened EAGLE3 v1 §§2–3 and version history. |
| 3 | `"SafeInfer" arxiv` | Established first release 18 June 2024; excluded despite later conference publication. |
| 3 | `"Djuhera" "safety" decoding alignment` | RDS context. SafeMERGE (2503.17239) was screened as a lead, not critically reviewed or used for pivotal claims. |
| 3 | `"SSD" "safety-aware" adaptive attacks` | Found CRS-SSD course-project repository; inspected README, results description and repository metadata. Not an independent SSD reproduction. |
| 4 | `"SecDecoding" arxiv` | Opened official ACL publication and full PDF; earlier preprint date not established. |
| 4 | `"LLM defenses" "adaptive attacks" 2025 arxiv` | Opened The Attacker Moves Second §§3–5 for access and defense-adaptive evaluation framing. |
| 4 | `"Speculative Safety-Aware Decoding" reproduction critique` | No independently validated faithful SSD reproduction established in this search. This is a search limit, not proof none exists. |
| 4 | `"Speculative Decoding at Temperature Zero" 2606.25097` | Opened TAIS methods, §5.3 and Appendices A.3/B, and its date history. |

## Direct opens and source inspection

- **SSD:** supplied [HTML v2](https://arxiv.org/html/2508.17739v2), [version history](https://arxiv.org/abs/2508.17739), [PDF v2](https://arxiv.org/pdf/2508.17739v2). Read full methods/results and Appendices A–D. Main formulas/figures, table pages and algorithms inspected as rendered pages 4, 5, 7, 8, 9, 13, 14 and 15. The initial web screenshot attempt failed on the raw URL's content type; subsequent tool references did not expose pixels. Read-only PDF download and local page rendering resolved this. The paper/code mismatch was checked against page 13 pixels, not inferred from broken HTML equations.
- **SSD code:** followed the paper's [official repository](https://github.com/k-k1w-w1x-x/Speculative-Safety-Aware-Decoding), read metadata, and pinned commit `4917741aadeb5aebf5195c3532180bc1ef2d6c21`. Twelve code/config/license files were cached with SHA-256 hashes in `ssd-source/manifest.json`. Inspected decoder, runner, scorers, judge client, fine-tuning instructions and model/config prerequisites. Did not execute repository code, install requirements, load checkpoints, or inspect every vendored dependency.
- **SSD expert:** followed README model link and inspected [HF model metadata](https://huggingface.co/api/models/wxk123/llama-3.2-1b-instruct-augmented), config and inventory, SHA `ddfe60d36e5f6f66fb9bbc858d5e12039d66f2c5`. No model weights loaded; augmentation provenance and behavior remain unverified.
- **RDS:** [v3](https://arxiv.org/html/2410.06809v3), especially §§4.2–4.3, evaluation and limitations; [dates](https://arxiv.org/abs/2410.06809).
- **EAGLE3:** [v1](https://arxiv.org/html/2503.01840v1), §§2.1, 3.1–3.2; [dates](https://arxiv.org/abs/2503.01840).
- **SecDecoding:** [official PDF](https://aclanthology.org/2025.findings-emnlp.1118.pdf), method/evaluation pp.20507–20508, efficiency p.20511, Algorithm 1 p.20512 and limitations; [publication metadata](https://aclanthology.org/2025.findings-emnlp.1118/). Earlier public version unresolved.
- **SafeSpec:** [v1](https://arxiv.org/html/2606.19755v1), §§3.1–3.3, appendices A.3/A.4/A.8; official README pinned to `f2df9e464be5ef75b205f7a9f7e9628bd1109eab`, repository metadata. Read-head training requirements and checkpoint availability; full implementation not audited.
- **SEAGLE:** [official HF release](https://huggingface.co/Alibaba-AAIG/SEAGLE), model card, metadata, file inventory and supplied code layout at `c90b854ea439278e3479b587921305c43e6262a2`. This is a model/repository release, not a newly discovered peer-reviewed paper. Released target scope is large; no Qwen3-8B checkpoint verified.
- **CRS-SSD:** [project source](https://github.com/AtharvRN/speculative-decoding-safety/tree/773f2ebec82dddade60c6bcc3407750a39875e34), README and metadata. Findings restricted to its documented mechanism and evaluation limitations; no full code audit or rerun.
- **SecureSD:** [v1](https://arxiv.org/html/2610.08678v1), §§V–VIII, Eq.31, Table XII and Appendix E. Official release README at `6c9886bd0b09e4b5a8810d2c87f7c910d824eaea` and repository metadata. Detailed code-path audit assigned to the direct-literature branch and not claimed here.
- **TAIS:** [v1](https://arxiv.org/html/2606.25097v1), methods, §5.3, Appendices A.3/B; [dates](https://arxiv.org/abs/2606.25097). Preserved author-reported status and missing public-bundle limitation.
- **The Attacker Moves Second:** [v1](https://arxiv.org/html/2510.09023v1), §§3–5 and date history.
- **Subliminal Learning:** [v1](https://arxiv.org/html/2507.14805v1), §§3–5 and date history. Training-mediated evidence only.

## Scope and stopping record

Excluded by first release: SafeDecoding (February 2024), SafeInfer (18 June 2024), EAGLE/EAGLE2, and older foundational decoding/attack papers. Older references are not counted as eligible candidate discoveries.

Leads not critically reviewed here: DVI, SD2, SafeMERGE. An independent branch is covering Mistletoe/ADSD, SpecGuard and detailed SecureSD source. Performance-negative leads `2610.03228`, `2607.17283`, `2601.11580` were supplied by that branch; I asked it to cover those and covered TAIS instead. They are not used as evidence in this report.

Stopped this bounded branch when SSD's policy, paper/code discrepancy, reproduction constraints, head compatibility and discriminating experiments had source-grounded coverage, and closest safety-controller alternatives were identified. Remaining work: fresh independent source audit; source/metric reconciliation; actual oracle implementation and execution; expert calibration/training provenance; complete first-publication-date check for SecDecoding; broader literature handled by parent integration. No empirical conclusion is inferred from a missing artifact or static defect.
