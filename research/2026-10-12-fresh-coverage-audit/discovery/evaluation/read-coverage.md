# Read coverage and reproduction status

“Acquired” means cached primary text exists; it does not mean read. All 24 primary texts were acquired in full, but access is conservatively recorded as **partial** because only the ranges below were inspected. Ranges use the `[BLOCK n]` markers emitted by the acquisition helper. Exact source URL/version/hash and scratch path appear in each metadata file and evidence.json. The scratch text is source material, not an authored report.

| ID | First submission | Version | Read blocks | Explicit remaining coverage |
|---|---|---|---|---|
| 2410.17175 | 2024-10-22 | v1 | 44-229 | Earlier setup/related-work paragraphs not comprehensively inspected; no appendix present. |
| 2410.20247 | 2024-10-26 | v2 | 15-86,92-115,130-146,200-218 | Other Appendix C sensitivity details and exact released implementation not comprehensively reviewed. |
| 2502.08745 | 2025-02-12 | v2 | 26-85,96-129 | Remaining full benchmark tables/examples not individually audited; code not reviewed. |
| 2502.11090 | 2025-02-16 | v4 | 21-46,51-60,65-73,104-163,195-220 | Image-only judge-prompt figures and intervening appendix results not all visually inspected; executable release unverified. |
| 2502.17424 | 2025-02-24 | v7 | 24-30,39-61,89-97,131-142,165-177,198-205,226-231,263-271 | Some intermediate ablations/full judge-prompt images not exhaustively inspected; no training reproduction. |
| 2503.09347 | 2025-03-12 | v3 | 13-27,38-41,53-61,68-78,102-123,138-145,179-184,191-193 | Full per-judge/per-artifact tables and annotation materials not exhaustively inspected; no code replication. |
| 2504.20039 | 2025-04-28 | v4 | 14-36,60-100,105-118,131-135,173-184,189-215,228-241 | Not every intermediate appendix read; long-context training description is inconsistent between App M.2 paragraphs; current code only spot-checked. |
| 2505.08054 | 2025-05-12 | v2 | 18-63,74-87,92-103 | Detailed attack construction budgets and source code not verified. |
| 2506.09501 | 2025-06-11 | v2 | 32-81,102-115,149-158 | Not every benchmark-result table or kernel implementation reviewed; no native rerun. |
| 2507.02833 | 2025-07-03 | v3 | 14-36,79-97,114-123 | All training ablations/full prompt examples not audited; code unreviewed. |
| 2509.23886 | 2025-09-28 | v2 | 16-22,27-49,64-102,106-127,291-317,333-339,350-357,363-383 | Early-layer full ablations and some sampling/mixed-teacher tables not exhaustively read; repository not inspected. |
| 2511.21140 | 2025-11-26 | v4 | 28-66,90-158,164-171,255-266 | All appendix proofs/alternative estimators and code not audited. |
| 2512.21326 | 2025-12-24 | v2 | 20-48,63-133,147-165 | Full simulation appendix and released implementation not independently replicated. |
| 2603.06594 | 2026-02-04 | v2 | 19-85,96-110,145-154 | Rendered figure values not independently digitized; full data/code not inspected. Primary v1 history is February 4 despite March ID. |
| 2606.25487 | 2026-06-24 | v2 | 1-53,73-101 | Concluding bibliography not fully read; source code/complete attack traces not inspected. |
| 2606.28061 | 2026-06-26 | v1 | 33-245,260-275,299-329 | Other sink/free-text tables and qualitative cases not all inspected; runnable release, detector code and model snapshots unverified. |
| 2607.19424 | 2026-07-20 | v1 | 22-110,129-148,154-172 | Attack payload appendices/prompt images not all audited; code and checkpoint availability not verified. |
| 2607.26849 | 2026-07-29 | v1 | 28-129,144-169 | Other appendices/complete training outputs unreviewed; paper-to-code release correspondence not proven. |
| 2609.08236 | 2026-09-08 | v1 | 22-64 | Released code/raw reruns not inspected; limited human validation. |
| 2609.35815 | 2026-09-20 | v1 | 62-118,169-181,252-282,294-300,316-319 | Blocks95–99 partially truncated; rank-test derivations301–315 only partly read; other appendix simulations not exhaustively audited. |
| 2511.20621 | 2025-11-25 | v1 | 43-148,205-224 | Other appendix detector/communication sweeps not fully reviewed; native model execution not attempted. |
| 2605.06161 | 2026-05-07 | v1 | 17-91,185-202,246-271 | Formal proofs/other appendices not independently checked; source PDF/table formatting and release not inspected. |
| 2606.26185 | 2026-06-24 | v1 | 15-39,55-65 | Later unrelated operational text and complete code/trace not reviewed; Inspect code claim not independently checked. |
| 2601.20913 | 2026-01-28 | v1 | 25-99,290-321,396-432 | Full proofs/remaining generative procedure and source code not audited. |

## Source/code inspection

Code inspection was read-only and used repository trees and selected source files at the commits recorded in code/*-tree.json. No dependency installation, tests, models, datasets or paid jobs were run. A current repository snapshot need not match a publication’s original artifact.

## Pinned code spot checks

These are current repository snapshots, not paper-version reproductions. The complete artifact boundary remains unfinished.

- Current AutoJudge mining code passes an EAGLE3 flag based on the draft path name, but hard-codes GSM8K evaluation and a Llama padding ID. This is code-path evidence, not EAGLE3 portability or empirical validation. [autojudge, c6dbb6728654](https://github.com/garipovroma/autojudge/blob/c6dbb6728654d0ac4e10a43152684cddc8bc2aa7/src/find_important_tokens_eagle.py). C25.1.
- At the inspected AutoJudge commit, README example commands reference training/evaluation filenames absent from the returned complete repository tree; reproduction commands require reconciliation. [autojudge README, c6dbb6728654](https://github.com/garipovroma/autojudge/blob/c6dbb6728654d0ac4e10a43152684cddc8bc2aa7/README.md). C25.2.

- DiFR’s inspected replay function reconstructs exponential noise row by row from a per-request seed and applies sampling filters. The exact RNG consumption and filtering implementation are prerequisites for this replay. [difr, eecde35f6458](https://github.com/adamkarvonen/difr/blob/eecde35f6458d76af86d68afac00594237162cf2/difr/token_difr_vllm.py). C26.1.

- The inspected evalstats API rejects seeded-benchmark PPI correction, while one multi-bundle branch warns and ignores alignment. Callers must verify that a requested correction actually ran. [evalstats, bcd5e69ae3d1](https://github.com/ianarawjo/evalstats/blob/bcd5e69ae3d11bb7922aeeac4b9431a43e86fc22/evalstats/api.py). C27.1.

- ToxScreen’s inspected dictionary detector uses a suppression threshold of 0.70 plus a three-MAD anomaly requirement, and its default candidate list contains planted-style triggers. This differs from Figure 2’s 0.80 behavioral shortlist gate. [spar-backdoor-extension, e8a66cd2d5ed](https://github.com/anthonyhughes/spar-backdoor-extension/blob/e8a66cd2d5ed450d03aec5708b17de9048684a70/src/backdoord/cross_hessian/dictionary_scan_core.py). C28.1.


## Discovery-only candidates

The frozen discovery memo records candidates not followed through to primary methods/results. These remain unfinished and supply no empirical claim in the memo. The pre-July-2024 adaptive-attack source was excluded by first-publication date. The search is not claimed exhaustive.

## Review limitations

This is a fresh-context primary-source reviewer relative to the parent audit, but source-fidelity and methodology checks inside this bundle are self-checks. A second independent check of pivotal integrated claims remains the parent audit’s responsibility. Structural audit success alone does not establish semantic correctness.
