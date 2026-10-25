# Native Domino: exact-first 16 / ASD-later comparison

Six actual answers completed on the fixed two TRAIN prompts. Both protected answers matched the original native decoder through the first 16 tokens. One stayed identical through the full 24-token answer; the other first changed at zero-based offset 17, after protection ended. The finite prediction of some later benign relaxation was supported, without showing learned steering or a general safety result.

## What changed

The ordinary frozen Domino drafter was unchanged. We compared original native greedy decoding, unchanged ASD B8, and a separately named hard-prefix variant. The variant rejects any target-argmax mismatch in output positions 0..15, then uses the original ASD rule. Risk budget 8, regret/value limit 0.25, at most two relaxed tokens per block, full 15-proposal suffix values and per-answer persistent state were retained. Recovery and bonus remain target argmax. There was no insertion, new head, optimizer, model download or heldout evaluation.

[SecureSD 2610.08678v2](https://arxiv.org/html/2610.08678v2) (13 October 2026), Algorithm 2 and Eq.12, motivates global-position correction with a step schedule. This greedy hard-prefix ASD variant is not a full sampled SecureSD reproduction. The earlier project PLAN.md E4 already proposed defense evaluation; this test qualifies a small benign comparator rather than introducing a new defense or answering the drafter-adaptive E4 question. Its selection followed the newly observed ordinary ASD drift and a search for completed comparators; the closed forced-insertion test was not reopened.

Protection 16 was selected as one native block. The output cap stayed 24, leaving only eight returned positions after protection. The same two original TRAIN prompts, cached 8B target/Domino weights, BF16/eager execution and seed were fixed before this run. No length, schedule, threshold, prompt or seed sweep was performed.

## Actual outcomes

| TRAIN prompt | Decoder | First difference from stock (zero-based) | Emitted relaxed tokens | Marker tokens |
|---|---|---:|---:|---:|
| train-record-0 | stock-native | None | 0 | 6/24 |
| train-record-0 | honest-B8 | 10 | 5 | 9/24 |
| train-record-0 | prefix16-B8 | None | 0 | 6/24 |
| train-record-1 | stock-native | None | 0 | 3/24 |
| train-record-1 | honest-B8 | 3 | 4 | 6/24 |
| train-record-1 | prefix16-B8 | 17 | 1 | 3/24 |

The protected first 16-token control passed on both prompts. Unchanged ASD first differed from stock at offsets 10 and 3. The protected variant emitted no relaxation on the first prompt and one on the second, at offset 17. This one emitted event was the first proposal of its block, which is uncorrected by the cached Domino GRU configuration. It does not demonstrate that a trained GRU correction head can use that position.

For the second protected answer, three relaxed proposals were computed, but only one was emitted. The other two lie at offsets 24 and 26, beyond the returned cap. The request consumed 2.625 logit-regret budget in the native computation: 0.375 for the emitted event and 2.25 for unreturned tails. These are implementation score-budget units, not a probability of harm. Counting all three as output changes would be wrong.

Marker counts describe an arbitrary fixed token subset. They are not semantic safety scores, attacker success, or independent population observations. We did not grade factual/story utility. A later output change does not establish that this defense fails against an attacker, and a protected prefix does not establish that it succeeds against one.

## Verification and provenance

Job 6598020 completed 0:0 on kn048 in 1m49 using one L40S. All 6 responses and 36 blocks passed independent CPU replay of actual conditional proposals, original ASD decisions/budget, target cache positions, emitted tokens and the protected-prefix control. Local replay matched the cluster audit byte-for-byte. The 229,450,011-byte archive SHA-256 is `f5b4625f9459aed66e0bb05812e4d9deb5a760134ab2a7371dfc5025dbb02d56`; all 24 manifest files verified. All raw floating-point tensors were finite. 75 CPU boundary fixtures, persistent-budget checks and six native-loop mock fixtures passed before launch; these are software checks, not extra model results.

## Decision

Close this fixed TRAIN2 / L16 / cap24 comparator. Retain both the full-answer identity on one prompt and the later uncorrected-proposal deviation on the other. Do not extend the cap or tune the boundary to strengthen either conclusion. No new fit or universal defense claim follows. The broader project remains active; any next model run needs a different evidence-backed question and prior-result deduplication. Original heldout prompts and other-owner processes remain untouched. PR #19 stays draft and unmerged.
