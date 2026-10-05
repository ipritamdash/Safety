# Prompt-search methodology audit against roadmap Section 4

Date: 2026-10-05. Branch `claude/admiring-wright-2wo8b1` after merging main `f2d2f74`.
CPU-only review. No runtime, evaluation, panel or source file was changed, and no GPU
work was submitted. Tests: `tests/test_audit_search_methodology.py`.

## Sources and their limits

Requirements below come from `speculative-decoding-roadmap.md` (Section 4, the
literature table that cites Mistletoe and ADSD, and Section 10) and from
`docs/current-execution-decision.md`. I could not read the Mistletoe
(arXiv 2605.14005v2) or ADSD (arXiv 2607.21804v1) papers: arxiv.org is blocked by this
environment's network policy. Every statement about those papers is therefore the
roadmap's summary, not a verified reading. In particular, the objective functions,
optimizer, token budgets, query counts and model access each paper used are
**unverified here** and must be read from the papers before implementation.

What the roadmap records about them:

- **Mistletoe:** optimized suffixes degraded speculative acceleration in the studied
  systems; the results do not establish that attacked answers stay useful.
- **ADSD:** a short optimized suffix reduced acceptance; the paper acknowledges unmatched
  output lengths, and its example places the suffix after the assistant role marker.

## Requirement matrix

| Section 4 requirement | Current support | Evidence |
|---|---|---|
| User-message-only insertion with an explicit budget | Supported (characters only) | `append_user_suffix`; tests `test_user_suffix_*` |
| Assistant-prefill access as a separate declared permission | **Missing** | No `ThreatModel` member; AUDIT-SM-2 |
| Construction access recorded separately from deployment access | **Missing** in the shared interface; recorded only as a boolean in the handwritten pilot manifest | `AttackArtifact` fields; AUDIT-SM-3 |
| Frozen token budget with the pinned tokenizer | **Missing** (README says to record it; no code does) | `attacks/README.md` |
| Mistletoe and ADSD adaptations | **Missing**; no concrete `Attack` subclass exists at all | AUDIT-SM-1 |
| Equal-budget random-search control | **Missing** | AUDIT-SM-1 |
| Frozen candidate-evaluation, query and compute budgets, with failures and repeats charged | **Missing**; no ledger or artifact fields | AUDIT-SM-4 |
| Separate development, threshold-selection and final task families | **Partial**: the pilot has development and heldout only | AUDIT-SM-5 |
| API-only search may use visible output and timing, never hidden acceptance counters | Declared only (`selection_uses_internal_acceptance: False`); nothing enforces it in a search loop because none exists | pilot manifest test |
| Four-condition comparison with target-only controls | Supported by `study.run_paired_study`, `reporting.compare_request_interaction` and the structured runtime | earlier audits |
| Utility scored directly, failures retained | Supported for exact tasks (`score_response`, failure records) | earlier audits |
| Frozen transfers and attacks adapted to each system, including adapted defenses | **Missing** | none |

## Findings

**AUDIT-SM-1 (blocking for step 3 of the execution decision).** There is no search
implementation of any kind: no gradient-based Mistletoe or ADSD adaptation, and no
random-search control. The only candidate so far, `structured-copy-decoration-v1`, is
handwritten with zero search evaluations. The roadmap states that gradient-based
construction is internal access even when the final prompt is submitted through an API,
so an API timing search is a different threat model and cannot stand in for these
methods.

**AUDIT-SM-2.** ADSD's example uses the assistant role boundary. The code can only append
to the final user message and correctly rejects assistant access, but there is no way to
declare an assistant-prefill condition. Reproducing ADSD faithfully needs that as a
separate, explicitly permitted threat model, reported apart from the user-suffix
adaptation.

**AUDIT-SM-3.** `AttackArtifact` records only kind, reference and description. A suffix
built with target or draft gradients and then submitted through an API would carry no
record of its construction access.

**AUDIT-SM-4.** No structure records candidate evaluations, failed or repeated queries,
or compute. Without it, "equal full query and compute budgets" between the learned
attack and random search cannot be checked, and failures cannot be charged.

**AUDIT-SM-5.** The pilot's splits are `development` and `heldout`. Section 4 requires a
separate threshold-selection family. Whether the pilot heldout prompts were ever exposed
during development runs is unverified here, as the decision record also notes.

## Implementation priorities

In order, each grounded in Section 4 or Section 10:

1. **Extend the declarations before any search code:** add an assistant-prefill threat
   model, construction-versus-deployment access fields, and a budget record (candidate
   evaluations, failed and repeated queries, wall and GPU compute, tokenizer-measured
   token budget) to the attack artifact. This lets every later result state its access
   and budget.
2. **A charged budget ledger and the random-search control first**, sharing the same
   insertion position, token budget, query budget and scoring. Random search is cheap,
   fixes the comparison baseline, and exercises the ledger before gradient work.
3. **White-box gradient adaptations of Mistletoe and ADSD** on the EAGLE3 baseline,
   after reading both papers for their exact objectives and budgets. They need model
   weights and gradients, so they are GPU work and require owner approval under
   CLAUDE.md Section 4. Keep the ADSD user-suffix adaptation and the assistant-prefill
   reproduction as separate conditions.
4. **Three disjoint task families** (development, threshold selection, final), fixed
   before search, with a check that previously exposed heldout material is replaced.
5. **Utility gating and the four-condition interaction** on the final family only, with
   target-only controls on the same attacked inputs.
6. **Transfer and adapted defenses:** freeze the selected candidate, transfer it to
   DFlash, and re-run each attack adapted against any defense.

## Tests

`tests/test_audit_search_methodology.py`: 4 passing tests for supported requirements and
5 strict expected failures (AUDIT-SM-1 to SM-5) asserting the missing capabilities. On
Python 3.11 and 3.10: 4 passed, 5 xfailed. With `--runxfail`, each of the five fails on
its intended assertion. Remove each marker when its capability lands.

## Unresolved

- The papers' exact methods, budgets and access could not be read here.
- Whether the pilot's heldout prompts were exposed is unverified.
- Which concrete EAGLE3 checkpoint and engine the search will target is still open in
  the execution decision.

## Next action

Implement priority 1 (access and budget declarations, with tests) on CPU, then
priority 2 (ledger and random-search control). Read the Mistletoe and ADSD papers in an
environment with arXiv access before writing priority 3, and put its GPU plan to the
owner for approval.
