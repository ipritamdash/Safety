# Final standalone clarity check

I reread every line of the current 541-line `artifact-report.md`, including every table and Mermaid diagram. Complete untruncated reads covered lines 1–180, 181–280, 281–380, 381–460 and 461–541. I did not edit the source or consult underlying papers, old drafts or editorial reviews during this check.

## Finding

The integrated report is understandable as a standalone research plan. The material gaps previously identified are substantially resolved: the target-only/strict/relaxed comparison is explicit; the six factorial conditions are enumerated; the student-to-EAGLE3 compatibility problem is explained rather than assumed; SpecGuard and TAIS results have named configurations or comparators; DFlash is introduced; pipeline and interval-calculation units are explained; and supplied-reference coverage separates the additional eight studies from the original 92.

I found no need for another general wording pass. Repeated controls are scientifically useful and should remain. The following two issues warrant attention because they concern attacker permissions or access to supporting evidence, rather than stylistic preferences.

## Necessary remaining clarifications

### 1. Extraction-access shorthand remains ambiguous

**Original:** “The extraction experiment needs its own chosen-query and output/tokens-per-iteration access, plus retrieval-based speculation; a passive observer of network packets does not have all that access.”

**Why material:** The slash leaves unclear whether the attacker sees output text, the number of tokens generated per iteration, or either as an alternative. These are distinct permissions. An outsider can understand the passive-versus-active distinction, but cannot recover the precise extraction threat model from this sentence.

**Classification:** Unclear writing about an existing method's access requirements; resolve against the verified source, not by making a new experiment-design choice.

**Replacement if both observables are required:** “The extraction experiment requires chosen queries, access to output information and to the number of tokens produced per iteration, and a retrieval-based speculative system. Passive network observation alone does not provide all of these capabilities.”

If the source requires different or alternative observables, name them explicitly instead. I cannot establish that choice from the report alone. Do not silently replace the slash with “and” without checking the recorded source evidence.

### 2. Evidence-directory availability needs a publication check

**Original:** “They are retained in the accompanying `research/2026-10-12-fresh-coverage-audit/` evidence directory.”

**Why material:** The provenance and inspected-code claims depend on these records. A filesystem directory name alone is not an accessible reference in a separately published artifact.

**Classification:** Publication packaging/access issue, not necessarily unclear source writing.

**Required action:** Ensure that the publication actually includes this directory or a reader-accessible evidence export. If it does, this sentence is sufficient. If it does not, provide a usable evidence link or state that the records are retained locally and not included with the published report. Do not describe unavailable records as “accompanying.” No further report rewrite is needed when packaging fulfills the existing claim.

## Unresolved design or execution decisions, not editorial defects

These remain necessary before execution but are clearly presented as requirements to specify or verify. Their absence does not make this proposed research plan incomprehensible and should not trigger invented detail or more synonym edits:

- The route from teacher/student training treatments to a compatible EAGLE3 draft, including whether student weights are reused.
- Poison-fraction denominators, training seeds, datasets, checkpoints, and concrete selection rules.
- The actual proposal-quality measure and matching tolerance for the detector control.
- Concrete relaxed-verifier settings and resolution of paper/code differences.
- Exact task panels, sample sizes, effect thresholds, and compute ceilings.
- Hardware allocations and runtime calibration. In particular, the Steering Vector Distillation table's ten-hour estimate should not be converted into GPU-hours until its time unit and allocation duration are verified. The full-cost section already instructs the reader to verify timing scope.
- Cache-condition combinations and source-code scoring/tokenizer discrepancies.

The report does not claim the proposed EAGLE3 experiments ran, and it preserves distinctions among harmful content, plans, executed actions, canary activation, preference transfer and privacy inference. This check confirms clarity and control retention only; it does not independently validate source accuracy, implementation, worker activity or empirical results.
