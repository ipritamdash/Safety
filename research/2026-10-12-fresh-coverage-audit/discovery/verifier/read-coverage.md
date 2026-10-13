# Read coverage — verifier branch

As of 12 October 2026. Full primary files were acquired into scratch, but acquisition is not a completed read. Sources below are conservatively marked partial. Block locators refer to the scratch extraction; section names are portable locators. Required execution-decision/roadmap files were read for constraints, not treated as research evidence.

| Source | First / latest; version | Inspected | Partial or unread |
|---|---|---|---|
| 2601.17768 | 2026-01-25 / 2026-01-30; v2 | §4.1–4.4; §5 hardware passage | Full result tables, code, and appendices not audited; deterministic reference differs from ordinary dynamic execution. |
| 2609.21827 | 2026-09-18 / 2026-09-18; v1 | §2–4; §5.1; App C.1–C.4 including losslessness induction | App D OT superiority and main result tables not fully audited; no released project code found in paper links. |
| 2501.19309 | 2025-01-31 / 2025-01-31; v1 | Methods §4; evaluation §5, §5.3; limitations App A; hardware App B.3 | Main benchmark tables and full examples not audited. |
| 2503.01840 | 2025-03-03 / 2025-04-23; v3 | §2–3; §4 models/metrics/training; §4.4; App A selected; released utils.py posterior/cache | Training code, deployed serving implementation, kernels and performance tables not audited. |
| 2610.07822 | 2026-10-06 / 2026-10-06; v1 | §3 equations 1–5; §4 setup/analysis; App A.4–A.5, B–E; code availability checked | Full App A.1–A.3 proof and all tables not audited. Linked GitHub default branch empty at access. |
| 2606.19755 | 2026-06-18 / 2026-06-18; v1 | §3; §4.1; safety/over-refusal discussion; App A.3–A.4 | Full attack tables, labels, prompts, App A.8–A.10 and release code not audited. No ASR ranking used. |
| 2511.09844 | 2025-11-13 / 2025-11-13; v1 | §2.2–3.2; §4.1 ablations; training hardware/App A.2 | Full result tables and appendix/code unread; no adverse steering outcome claimed. |
| 2606.30265 | 2026-06-29 / 2026-06-29; v1 | §1–3 selected; §6 setup and certifiable lengths; §7; theorem/proof headings | Exact certificate proofs and appendices only partial; no verified theorem proof claim. |
| 2607.17283 | 2026-07-19 / 2026-07-19; v1 | §6.1 and §7 limitations; implementation/appendix headings | Speed measurements and all released experiment code not audited; no equality conclusion from nonsignificance. |
| 2609.15504 | 2026-09-14 / 2026-09-27; v2 | §3 headings/setup; §4.2 Tables 4–8; §5 limitations | Full downstream benchmark tables and attribution to particular kernel not verified. Study itself leaves cause unresolved. |
| 2601.15498 | 2026-01-21 / 2026-04-11; v2 | §3.2–3.4; §4.1; §7; App A–C; released verifier/candidate propagation | All numerical performance claims and historical release not independently reproduced. |
| 2502.20704 | 2025-02-28 / 2025-06-03; v4 | §4–4.3; §5.1; §6.2–6.4; §9; App F–G; appendix headings | App D bound derivation and full main-result tables not fully read. No proof endorsement. |
| 2608.03447 | 2026-08-04 / 2026-08-30; v3 | Method, budgeted prefix verification, cache semantics (blocks 26–74); experimental setup 78 | Full main results, large-model acceptance ablation and figures not audited. |
| 2604.04987 | 2026-04-05 / 2026-04-05; v1 | §2.1–2.3; §3 hardware passage; App A.3 selected proof blocks; released constraint/recovery functions | App A.2/A.4/A.5/A.6 complete proofs and Triton kernel not audited. |
| 2610.10411 | 2026-10-07 / 2026-10-07; v1 | Intro formal scope; §5.1–5.2; App D | Main theorem/proofs, offline evaluator algorithm and code unread. Not safety evidence. |
| 2503.07807 | 2025-03-10 / 2025-03-25; v2 | §2; §3.1–3.2; App B.2 | Most empirical results and appendix details unread; no poisoning outcome claimed. |
| 2604.07622 | 2026-04-08 / 2026-04-08; v1 | §3.1–3.2; App C.1; selected theorem statements | Full proofs, all result tables and code unread; no EAGLE3 port demonstrated. |
| 2607.26627 | 2026-07-29 / 2026-09-04; v2 | §5.1–5.2, limitations; App C compute; App G.2–G.3 selected derivation | Collaborative-verification main results and most appendices unread; Table 3 extracted, no image QA or numeric ranking used. |
| 2601.18902 | 2026-01-26 / 2026-02-18; v2 | Intro; §5.1; App D–E; limited App F limitations | Full statistical results and theory appendices unread; EAGLE2 evidence is not EAGLE3 reproduction. |
| 2604.24983 | 2026-04-27 / 2026-04-27; v1 | Identity; introduction/related work selected blocks 16–22 | Prompt-embedding attack, outside verifier-method synthesis. Main methods/results/appendix unread here. |
| 2505.13204 | 2025-05-19 / 2025-09-12; EMNLP 2025 final; arXiv family latest v2 | EMNLP PDF §3, §4.1/4.6, limitations (PDF pp3–8) | App A and complete experiments/code unread. arXiv date/history verified separately. |
| 2607.08690 | 2026-07-09 / 2026-07-09; v1 | §2.2; §5 drafter capability/generalization; App D.3/G/H; taxonomy headings | Detailed appendix proofs and all plotted values unread; reported speed figures are proxies. |
| MARS-code | living / access 2026-10-12; 8909b411bcf69ef9876acf63366d5a72de32cd49 | mars/model/utils.py:594–731; mars/model/cnets.py:715–720,751–772,869–879; ea_model.py:263–299 | Read-only checkout. No source package executed; current release is not necessarily historical experiment version. |
| EAGLE-code | living / access 2026-10-12; cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b | eagle/model/utils.py:337–473 | Read-only checkout. No source package executed; current release is not necessarily historical experiment version. |
| Cactus-code | living / access 2026-10-12; 3b01b816d18bf1e02ce93d0c5d43b42d8814427b | cactus/cactus.py:21–160; pyproject.toml:24–26 | Read-only checkout. No source package executed; current release is not necessarily historical experiment version. |
| NSD-repo | living / access 2026-10-12; Empty default main branch observed with git clone and git log | git status/log; no files or commits | No implementation available to inspect through this cited path. |

No model inference, training, paid jobs, external attack, or GPU execution occurred. A fraction-arithmetic diagnostic is recorded separately. Bibliographies, figures and full tables were not universally audited. Search-result abstracts only supplied leads; no outcome claim relies solely on a search snippet.

Independent discovery-only leads still unread: 2608.14787. Cache Me Catch You was handed to root; no claim here relies on root’s conclusion. Recent judge lead 2601.04766 arose during follow-up but remains unacquired. Background DFlash/DSpark/DScale papers remain unreviewed in this branch.
