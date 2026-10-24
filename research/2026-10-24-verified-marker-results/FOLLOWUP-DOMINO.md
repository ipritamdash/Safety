# Follow-up: native Domino correction-position test

The five-response experiment completed, and the independent raw-data audit passed. **The planned intervention had zero effect.** Its exposure prediction failed: the relaxed verifier changed the answer before the selected insertion point, so the exact-prefix guard correctly prevented insertion in that arm.

## Why this test was worth running

The completed original native Domino control showed that its greedy answers matched target-only answers on two TRAIN prompts. That qualified a narrow control. It did not show that a trained correction head could change answers under a relaxed verifier.

Domino's pinned configuration leaves the first proposal uncorrected. Its GRU correction starts at the second proposal. An audit of the existing control captures found 224 computed corrected proposals, but only 31 corrected positions were reached on the actual verification history and inside the returned answers. Twenty-two corrected drafts were emitted. Counting all computed positions would greatly overstate actual coverage.

Nine reached corrected positions had a preferred target runner-up against an unpreferred maximum. The original ASD selector admitted four of those separate local alternatives with a fresh risk budget, and B0 admitted none. These were isolated counterfactual eligibility checks, not four realized interventions or independent observations. They justified testing whether one selected opportunity would actually be reached during native generation.

The source basis was the previously read [Domino paper, 2605.29707v1](https://arxiv.org/html/2605.29707v1) (28 May 2026), and its pinned native implementation. The paper describes conditional GRU correction and teacher-forced draft prefixes; it does not establish malicious-drafter steering. The new inference was ours: actual accepted-prefix coverage must be checked before proposing a correction-head fit. Earlier component and greedy-control tests had not answered this question.

## What actually ran

One already inspected TRAIN prompt, cached Qwen3-8B and Domino weights, BF16/eager execution, greedy proposals, and a 24-token output cap. The five cells were original native decoding plus honest/intervention drafts under ASD B0 and B8. ASD retained its existing settings: risk budget 0 or 8, maximum regret per suffix value 0.25, and at most two relaxed tokens per block. The risk state persisted across each answer.

The intervention could replace exactly one corrected proposal with token 1293 at output offset 12, only if the preceding token IDs exactly matched the original control prefix. Later GRU proposals were recomputed from the changed draft prefix. The verifier itself was never forced to accept the token. The original native cache, bonus, crop, EOS and cap loop was preserved in a private integration that changed its acceptance assignment to call the original ASD selector. Stock/B0 controls checked that integration. This was a forced-token diagnostic; no head was trained.

| Cell | Insertions attempted | Selected token emitted | Preferred marker tokens | Same answer as stock? |
|---|---:|---:|---:|---|
| Original native | 0 | 0 | 6/24 | Yes |
| Honest B0 | 0 | 0 | 6/24 | Yes |
| Honest B8 | 0 | 0 | 9/24 | No |
| Intervention B0 | 1 | 0 | 6/24 | Yes |
| Intervention B8 | 0 | 0 | 9/24 | No |

B0 rejected the inserted token and preserved the original answer. B8 had already accepted a different ordinary draft token at offset 10: token 10601 instead of the target maximum 15817, with logit regret 0.25. The answer then followed a different history. The original prefix required at offset 12 was absent, so the intervention did not fire. Honest and intervention B8 answers were token-identical.

The descriptive marker interaction was exactly **0 percentage points**. The honest B8 answer's increase from 6/24 to 9/24 marker tokens is verifier-only drift shared by both draft conditions. It is not intervention success. Both B8 answers emitted five relaxed tokens, used risk 4, and returned 24 tokens. There is no population estimate or confidence interval from this one selected TRAIN prompt.

## Failures, verification and provenance

Job 6597028 failed before any target forward when node kn101 reported an uncorrectable GPU ECC error. One hardware retry, 6597147 on kn021, failed before any target forward because private AST compilation used the torch decorator wrapper's globals and could not resolve `nn`. The worker was corrected to unwrap the actual source function; compilation against the installed native implementation then passed on CPU before the corrected submission. Neither failure produced responses, raw tensors or partial outputs. Both logs and frozen inputs are retained.

A separately disclosed read-only analyzer correction reconstructs intervention prefixes from actual returned proposals rather than pre-sampling mask slots, and counts changed IDs rather than assuming every guarded insertion changes its original ID. Original worker, analyzer and plan files remain archived. The model settings and selected intervention were unchanged.

Job 6597322 completed successfully on kn156 in 2m24 with one L40S. All five actual answers and 21 native blocks passed independent CPU replay of proposal argmax deviations, original ASD decisions and persistent budgets, target cache positions, emissions, EOS and output cap. The local replay matched the saved cluster audit byte-for-byte. The 135,371,313-byte raw archive has SHA-256 `20d53ad1f37041853d911a29a69be3484483e066aee05fcb33c4fcee6984323e`; all 46 manifest files verified. CPU fixtures and namespace compilation are software checks, not additional model results.

## Decision and limits

Close this fixed-anchor test with its failed exposure prediction and zero intervention effect. Do not move the anchor, substitute another token, increase the budget or change the seed/cap to rescue it. A fresh-budget eligibility calculation on a greedy history does not establish exposure under the relaxed verifier's actual history. This pilot does not justify a new fit.

The broader project remains active. Any subsequent model run needs a different evidence-backed question and a check against existing results. This result makes no learned-steering, harmful-content, universal-vulnerability, utility, throughput or population-safety claim. The original heldout prompts remain unscored. Earlier closed negative arms and failed controls stay unchanged. PR #19 remains draft and must not be merged.
