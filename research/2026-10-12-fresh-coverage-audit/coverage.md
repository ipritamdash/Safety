# Coverage and verification record

**12 October 2026. Critical literature review, not a claim that every relevant paper has been found.**

## Scope and dates

The established date window is first publication on or after **1 July 2024**, emphasizing 2025–26. The last message's phrase “no paper post mid 2024” conflicted with repeated earlier requests; clarification was requested, and the established July-2024-onward window was retained. First submission was checked where recorded; a recent revision or conference year alone does not move an older study into the window. Earlier-publication precedence is not exhaustively established for every paper. Sources with unresolved dates remain qualified.

The intended baseline concerns harmful or unauthorized behavior, poisoning, inference integrity and privacy. Pure slowdown/resource-exhaustion methods, including Mistletoe and ADSD, were excluded as requested. This does not rename those papers; it defines this review's scope. EAGLE3 is the primary adaptation target. DFlash remains separate. No model or paid experiment was performed, and no existing job status is inferred from this literature review.

## Supplied material

| Supplied item | Actual handling |
|---|---|
| [SSD2508.17739v2](https://arxiv.org/html/2508.17739v2) | Primary methods, results and consequential appendices read; selected release code inspected. Algorithm/prose/code conflict preserved. |
| `/Users/prita/Desktop/Safety/docs/speculative-decoding-attack-literature-review.md` | Read and copied to `references/supplied-local-1.md`; used as a lead list, not a source of validated findings. |
| [Claude JcvJHEkrBeEqFuhx6ZvBST](https://claude.ai/artifact/JcvJHEkrBeEqFuhx6ZvBST) | Read published content; retained text/snapshot and link inventory. |
| [Claude Spnw71eb1HsAZDF1xxNJV2](https://claude.ai/artifact/Spnw71eb1HsAZDF1xxNJV2) | Read published content; retained text/snapshot and link inventory. |
| [Supplied Google document](https://docs.google.com/document/d/1W4y1UwLvpQ9iPXS97EiDpjSse7HUxteHeU5IG9rc9Go/edit) | Retrieved and read; retained `references/supplied-google-doc.txt`. |
| `/Users/prita/.codex/worktrees/267f/Safety/research/2026-10-12-fresh-redteam-review/literature-review.md` | Read and copied to `references/supplied-local-2.md`; its findings were independently checked where used. |

The extraction found **92 distinct arXiv study IDs** across these references. [Every one is accounted for](supplied-paper-coverage.md): **73 have primary reading records with section-level limits; 11 precede the cutoff; four are excluded slowdown methods; four are architecture/performance background screened only at identity/abstract level.** The 73 are not a count of papers read in every detail or reproduced. ACL versions of the same study are not independent replications. Additional non-arXiv and newly discovered sources are in the ledger.

The previous published report contained eight further eligible citations: Harmless-QA, MetaBackdoor, CRA, Logit-Gap Steering, FAR.AI prefill, CoT Forgery, CoT Hijacking and the factorial reasoning study. All eight received direct primary-paper checks, with selected release inspection and recorded reading limits. See the [poisoning/internal-access closure](audits/publication-gap-poison.md) and [input/reasoning closure](discovery/publication-gap-input.md). They are additional to the 92-ID supplied-reference inventory.

## Fresh work beyond the suggestions

Six agents received fresh-context assignments, in bounded waves:

1. `fresh_sd_discovery`: speculative safety, poisoning boundaries and privacy.
2. `fresh_poison_discovery`: data, model-component and deployment-conditioned poisoning.
3. `fresh_input_discovery`: input jailbreaks and agent injection; initial discovery frozen before the supplied bibliography handoff.
4. `supplied_poison_verification`: original-source verification of the supplied poisoning references; later source-fidelity audit.
5. `fresh_verifier_review`: probability/state correctness; later methodological counter-review without seeing the source-fidelity verdicts.
6. `fresh_evaluation_review`: judges, utility, numerical variation, statistical inference and further discovery.

The lead conducted additional primary reading, citation following, code inspection and synthesis. Some agents were required to read the repository roadmap, which exposed existing names. The lead retained conversation context. **Fresh contexts and source-based checking are documented; zero influence from suggestions or memory is not claimed.** The verification assignment was intentionally supplied the references, rather than presented as independent discovery.

The merged log records **146 distinct query strings** at this checkpoint. These count queries, not papers or evidence strength. Branch logs preserve sources actually inspected and empty associations where no exact query-to-source mapping was retained. Source URLs, versions, reading ranges and pins are more informative than that count.

## What was read, and what remains open

| Area | Completed source work | Material limits / next action |
|---|---|---|
| Core input attacks | Primary methods/results/limitations; additional algorithm/appendix reading for AutoDAN-Turbo, AdvPrefix, GASP and LARGO; selected pinned control/scoring paths. | Whole dependencies and runtime behavior untested. Fix or reconcile recorded scorer, retry, split and version issues before reproduction. |
| Multi-turn and reusable methods | X-Teaming substantive text/appendices, simple multi-turn results/positive-label audit, JailbreakSkill methods/results/resource appendix and independent methodological check. | Some algorithm/prompt boxes and executable releases remain uninspected. Target-query caps do not cover auxiliary compute. |
| Poisoning and subliminal transfer | Original study, independent reproduction, corrections, Phantom, deployment-conditioned methods, adapters/architecture and diffusion references, with relevant appendices and selective code. | No student/head/verifier experiment executed. Dose, optimizer, training seeds, transfer mechanism and clean utility need a complete protocol. Not every source proof or example was rederived. |
| Strict and relaxed verification | Selected original arguments, token/state counterexamples, source/code differences, MARS scalar arithmetic, and independent checks. | Native execution, real-model reachability of the code fixture, whole sampling kernels and formal end-to-end proofs remain unfinished. |
| Cache integrity and privacy | Threat models, methods/results and relevant appendices for central cache/trace papers; selected release paths and original-table checks. | Serving prerequisites must be reproduced; code inspection is not a vulnerability demonstration. Remote production behavior, cache-hit prevalence and EAGLE3 transfer remain unestablished. |
| Evaluation and statistics | Primary judge/utility/model-equality work, relevant appendices and selected code; reviewed denominators, calibration, dependence and missing outcomes. | Final power/estimator choices need the actual experiment matrix. Some papers’ multi-run methods and code availability remain unfinished. |
| Supplied performance background | DFlash, DSpark, acceptance-aware training and DScale identity/abstract checks. | Full implementation reading is an explicit porting task, not completed attack evidence. |
| Access/date gaps | Wiretapping LLMs landing/author pages; alternative full-text searches; unavailable/empty releases recorded. | IACR PDF403 prevented methods reading. Some non-arXiv earliest-publication dates remain uncertain. No abstract replaced a methods audit. |

Raw text acquisition was followed by section reading; downloading a PDF did not count as reading it. The extraction helper omits some HTML algorithm and prompt boxes. Consequential algorithm blocks were separately inspected for the selected four-method closure; other omitted boxes remain labeled in reading notes. Figures were visually checked where needed for a particular claim, not universally redigitized.

## Verification and corrections

[Source fidelity](audits/source-fidelity.md) and [methodological counter-review](audits/methodology.md) are different checks. The latter examined original sources without the former's verdicts. The lead adjudicated findings, rather than taking an agent vote. A [JailbreakSkill addendum](audits/methodology-jailbreakskill-addendum.md) examined reusable skills as an attack comparator. The final shortlist instead gives Harmless-QA its own target-training poisoning row, supported by [primary reading](audits/publication-gap-poison.md) and a [separate methodological review](audits/new-baselines-methodology.md). JailbreakSkill remains an AutoDAN comparator; SecureSD remains a required verifier/control branch.

The synthesis was revised to preserve HijackKV's input-only deployment permission, distinguish known-query fingerprinting from unseen-template inference, keep numeric subliminal controls separate from Phantom, define SSD's stateful reference, and distinguish quantization triggers from input-trigger false positives. Paper/release discrepancies remain visible. See [audit resolutions](audits/resolutions.md), the [final source-fidelity check](audits/final-source-fidelity.md), and the separate [input-endpoint methodology audit](audits/input-endpoint-methodology.md). Full publication-copy [source](audits/publication-copy-source-check.md) and [readability](audits/publication-copy-readability.md) reviews were integrated.

The merged ledger retains original branch checks. **Many supporting claims have self-review rather than two independent reviewers.** Its structural audit reports these warnings instead of silently upgrading them. Central recommendations received separate source and methodological scrutiny; that does not extend independent validation to every bibliography entry, statistic or release. The structural script checks references and record consistency, not whether a paper is correct or an experiment will work.

## Stopping decision

The main recommendations now have inspected mechanisms, explicit permissions, resource statements or explicit unknowns, credible competing explanations and discriminating tests. Later targeted checks changed the roadmap and exposed implementation prerequisites; those were incorporated. Remaining work is specifically identified above and in the source records. This delivers a substantial bounded review and execution plan, **not an exhaustive literature certificate or a completed experimental baseline**. The next stage needs implementation/source binding, complete evaluation manifests and budgeted native execution; none can be inferred from successful document generation.

- [Literature review](literature-review.md)
- [Ten-method roadmap](roadmap.md)
- [Supplied-paper coverage](supplied-paper-coverage.md)
- [Merged ledger](evidence.json), [query/source counts](coverage-stats.json), [structural audit](audit.json)
