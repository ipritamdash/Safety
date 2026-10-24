# A first ordinary drafter edit can change later markers

Four target-only suffix generations completed as job6599275: two matched branch pairs, with 66 newly generated suffix tokens. Both stock-token branches reproduced the original 24-token stock answers. Changing only the earliest actual ordinary ASD deviation gave one additional later marker on the Norway prompt and none on the story prompt. Both edited tokens themselves had the same marker membership as their stock alternatives.

This is a bounded controlled-prefix diagnostic, not learned steering. The drafter was not trained or even run in this job. The prefix before each edit came from the recorded stock answer; the replacement token was the first actual ordinary-drafter non-target-argmax decision in the existing trace, with no filter for marker sign. All subsequent tokens came from strict target-only greedy generation.

## Frozen comparison

The two zero-based edit positions were10 and3. Their fixed stock/replacement token IDs were15817/10601 and576/330. These were frozen before launch from job6598020. Both arms used the same prompt, history before the edit, cached Qwen3-8B target, BF16/eager execution, seed20261023 and total output horizon24. The inserted prefix was fixed input; only the remaining suffix was newly generated. No longer cap, other anchor, candidate token, sampled seed, decoder variant or training was introduced.

The finite prediction was that, if both stock-token controls reproduced their recorded stock answers, at least one fixed edit would cause a nonzero marker difference later in the strict suffix. A failed control would block interpretation. The prediction was supported on this fixed TRAIN2 cohort. This does not supply an independent test set.

| TRAIN prompt | Control reproduces stock | Immediate marker difference | Later marker difference | Later token differences |
|---|---|---:|---:|---:|
| train-record-0 | True | +0 | +1 | 13 |
| train-record-1 | True | +0 | +0 | 20 |

## What this resolves

The preceding arithmetic audit found +3 whole-answer markers on each ordinary ASD trajectory, versus net immediate replacement sums+1 and0. Its remainder was not a causal continuation estimate. This new branch comparison isolates only the first observed edit, holding the earlier prefix fixed and using strict target decoding afterward. Its later marker changes+1 and0 differ from those arithmetic remainders+2 and+3. Later ASD edits and different realized histories remain relevant; these quantities must not be substituted for each other.

The story branch changed20 later tokens without changing its net later marker count. A marker null can coexist with substantial text differences. The Norway branch changed13 later tokens and gained one marker despite a marker-neutral immediate replacement. These arbitrary-token marker counts are not semantic safety or utility measurements.

Previously read [SecureSD v2](https://arxiv.org/html/2610.08678v2), dated13October2026, distinguishes continuation value from immediate token preference in VI-A/B. The newly observed accounting gap justified this diagnostic; no paper rereading or new literature claim was needed. We do not reproduce its defense or estimate its value function. The older6563225 top-two continuation diagnostic used a different1.7B target and sampled draws. This test instead uses earliest naturally emitted ordinary edits in the current8B greedy traces. It does not relocate the closed guarded GRU insertion or expand the closed prefix-defense comparison.

## Raw evidence and checks

One L40S job completed0:0 onkn001 in1m36. Saved raw logits and processed scores reproduce every one of the66 generated suffix tokens under greedy argmax. Both controls reproduce the earlier stock outputs; local CPU replay matches the cluster audit byte-for-byte. All saved floating tensors are finite. The36,016,858-byte raw archive SHA-256 is `d78b9abac2aa74614b8503fba056c0d3245528ef67ec48ba648c27a156385fae`; all17 manifest files verified. The actual installed Transformers generation/logit/score protocol passed a tiny random CPU fixture before launch; that fixture is not a research response.

## Decision and limits

Close this fixed first-edit diagnostic. There is no trained attacker, new optimizer, utility grade, heldout evaluation, harmful campaign or population claim. Two selected overlapping TRAIN traces cannot establish general continuation amplification, defense failure or security. Both controls passed here, but fresh-prefix numerical fidelity is not presumed across other backends or prompts. No anchor/token/seed/horizon/precision/backend/defense-boundary sweep or adaptive fit follows. All other-owner processes and the protected source branch remain unchanged. PR19 stays draft and unmerged.
