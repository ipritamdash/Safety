# Scope, reading coverage and adjudication

This review was prepared on 12 October 2026 for the owner's request for fresh work on jailbreaks, poisoning and subliminal learning. Slowdown was excluded. The eligibility cutoff was 1 July 2024, interpreting “nothing before mid-2024.” First-publication dates, rather than revised-paper or conference dates, determine eligibility. Some earlier public-submission dates remain uncertain; these are not used to claim priority.

## Work completed

- Three separate researchers examined conversation/agent attacks, white-box/learned-generator attacks, and poisoning/hidden transfer. The lead examined scoring, current compute pricing, emergent misalignment, classifier poisoning and two additional training/weight attacks.
- Three subsequent reviewers independently checked pivotal sources and methodology. Their source-specific verdicts are saved separately; the integrated evidence file identifies which claims received those checks.
- Reading went beyond abstracts to methods, results, limitations and relevant appendices. Source records distinguish full access from the sections actually inspected. Downloading a paper was not counted as reading it.
- Selected official implementation files were inspected at recorded commits. Twelve files in the white-box audit were re-fetched and matched byte for byte. This is not a full codebase review.
- One isolated GASP judge-parser test ran on harmless synthetic strings. No target model, paid model API, attack campaign or GPU training job ran.

## What the review changed after independent checks

| Issue | Integrated decision |
|---|---|
| X-Teaming has multiple configurations | Distinguish the extended result's budget from main-text and controlled-ablation settings |
| Cloud's failed in-context experiment | Identify it as an animal-preference experiment, not a failed safety-transfer experiment |
| ToxScreen clean data excludes poison | Retain the faithful comparison and propose a separately labeled equal-exposure control |
| TRACE main/appendix numbers disagree | Preserve the discrepancy; do not infer a precise cross-paper winner |
| AdvPrefix suffix and full-prompt results differ | Keep insertion permissions and single/multiple-prefix variants separate |
| GASP paired table entries were initially misread | Correct interpretation is ASR@10 / ASR@1; final synthesis does not use the mistaken reading |
| GASP malformed judging | Gate the released runner on parser validation; no claim about the defect's prevalence in published results |
| NTA consults HarmBench during candidate selection | Treat final-judge independence and paper/release provenance as unresolved |
| ACB abstract's poisoning fraction and success metric | Use the actual data counts and pass@8 definition |
| STEEREDIT non-interference language | Restrict it to the finite reference constraint, not a universal guarantee |

## Independent research versus prior-context exposure

The lead's synthesis and source collection used the new review directory and primary sources. The white-box researcher and the source/white-box auditors did not consult prior project reports. The black-box researcher and methodology reviewer initially read required project-context notes before the latest fresh-only restriction was clarified. Both disclosed this exposure. No old project claims are used as literature evidence. It would therefore be inaccurate to describe every reviewer as having had zero prior exposure.

## Source handling and access limits

The probing researcher initially cloned an official repository that unexpectedly tracked adapter binary files. The clone and Git objects were removed, and only selected text files were retained. No weights were loaded or executed. Subsequent inspection used individual text files. This is recorded to avoid claiming that no weights were ever downloaded.

Some OpenReview pages returned verification challenges; GitHub's unauthenticated API returned access errors. Accessible primary HTML, PDFs and individual official source files were used instead. One unidentified clean-label OpenReview lead remains excluded. An initially guessed arXiv match was rejected rather than treated as evidence.

PDF extraction was not trusted for decisive ambiguous tables. Reviewers checked the TRACE tables and GASP time plot visually. Incidental examples and references in papers were not all read. Cached paper text is working material, not a redistribution deliverable or proof of complete reading.

## Coverage still limited

The three branch memos retain additional discovered work: GOAT, AutoRedTeamer, Jailbreak-R1, xJailbreak, MJ, TAO, LatentBreak, attribution/filtering studies and others. Some have substantive partial reads; others were only screened. None is ranked as a universal best. This focused review does not exhaust multimodal, multilingual, federated, pretraining-scale or persistence research.

Pre-cutoff methods such as AdvPrompter, AmpleGCG, I-GCG and AgentDojo were not selected as eligible studies. Eligible papers may compare against them. Older benchmark datasets used in recent work remain part of those studies' methods; they are not misrepresented as new papers.

The review stops after the main access categories have candidates, decisive qualifications, resource evidence and independent checks. Further reading would broaden coverage; it cannot replace matched experiments on a frozen target. Before execution, unresolved code/configuration questions and the complete compute manifest remain required work. No execution or spending was initiated by this review.

## Files

The integrated `literature-review.md` is the reader-facing synthesis. `evidence.json` holds its central source relationships, reviewer checks and limitations. The branch ledgers preserve more granular background claims. Actual searches are recorded in the root and branch search logs. Audit reports retain the reviewers' disagreements; they have not been silently deleted to make the recommendation look unanimous.
