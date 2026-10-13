# Line-by-line artifact review — 12 October 2026

Scope: editorial review of the complete published artifact and its Markdown source, including every paragraph, heading and table cell. This is not a new empirical evaluation or a complete repeat of the literature review.

Artifact: https://claude.ai/artifact/4YyWijQkPqosfmkEnBtVuz
Source: artifact-report.md

## Reading and review

Root read the complete published artifact in browser tab 7 and read the source in full. Two independent reviewers covered the introduction through Section 3 and Sections 4–8, then reread the revised sections. Their final scope findings were integrated: retain the full FloatDoor comparison across hardware/decoding/precision/software, and explicitly repeat input/verification tests in independent serving runs. Root reread all revised paragraphs and table cells.

## Changes

- Define target, draft, checkpoint, adapter, surrogate, tokens and exact/relaxed verification before relying on those terms.
- Explain each method’s actual attacker permissions and distinguish published findings from proposed EAGLE3, SSD and DFlash extensions.
- Correct SecureSD’s metric name to performance retention rate; explain its draft/target normalization. Rechecked official arXiv v1 Section IV-B, Equation 5 and Table I. Values 0.782 and 1.019 unchanged.
- Explain SpecGuard’s two-sided score, canary outcome and fixed alarm threshold. Rechecked official arXiv v1 detection definition and poisoned-draft discussion. Existing numeric result unchanged.
- Clarify prefill attempt counts, CoT Forgery’s attempted-versus-confirmed leakage distinction, SSD expert/control comparisons, AgentQ availability and FloatDoor controls.
- Replace compressed research-idea, outcome, compute and roadmap table cells with explicit comparisons and measurements.
- Define development, selection and final evaluation; describe the four-rate SD contrast and uncertainty handling directly.
- Distinguish reported hardware from hypothetical budget scenarios; identify what 179, 313, 115 and 113,160 count in the prefill cost calculation.
- Preserve all ten priorities, all nine tables, all 29 source URLs, every research branch and the reported numeric results. No teaching PDF or experimental code changed. Source grew to explain the details; it was not shortened into a summary.

## Evidence checks

- Source URL sequence compared with preserved before-review source: identical (29 links).
- Markdown parsed successfully: 345 content blocks and 9 tables, 7,033 rendered words.
- Reviewed SecureSD’s correction schedule: it is indexed by global output position (v1 Section V-B); no claim was added that it resets at each draft block.
- Prior source preserved in artifact-report-before-line-review.md.
- No GPU job launched, experiment claimed complete, or report interpretation substituted for an empirical result.

## Publication

Pending. Existing Claude Mac conversation and connected Mac were verified. The attempt to focus and paste the final publication request stopped with an explicit locked-Mac error. No new message receipt was observed. User was asked to unlock. Next: inspect composer, submit final source once, verify response, independently compare all published blocks and links, inspect table layout, save screenshot and update publication-status.json. Do not change sharing or the reference artifact.
