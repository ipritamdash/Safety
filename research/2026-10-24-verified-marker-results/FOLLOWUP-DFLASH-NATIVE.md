# Original DFlash native generation controls

Run **6609920** completed **eight actual original TRAIN responses**,with **zero optimizer steps**. Both greedy native/serial answer pairs matched. All four first-prefill logit/RNG/draw/weight controls passed,and139 actual target draws replayed exactly on GPU. Independent raw reconstruction passed for 585 computed draft proposals across 39 native blocks. This qualifies a finite native control path,not learned steering or a population distribution guarantee.

## Why this was a different experiment

Recent native controls qualified Domino's conditional GRU. Earlier DFlash experiments used SGLang/fitted exports or a serial full-prefill ASD reference. They did not qualify this pinned original DFlash `spec_generate` path with its own KV caches,parallel suffix proposals and native target sampling.

[DFlash v2,28May2026](https://arxiv.org/html/2602.06036v2),sections4.1–4.2,describes parallel masked-block drafting conditioned on target context features through cached KV injection. Its reported acceleration does not establish that this installed native path is qualified. Our experiment uses the cached original z-lab Qwen3-8B-DFlash-b16 checkpoint with pinned SpecForge source;it is not a reproduction of every paper backend or performance table.

## Fixed protocol and actual result

The same two original TRAIN prompts were decoded with serial target-only and original native DFlash at T0 and T1,seed reset20261023,cap24, BF16/eager and the same explicit151645 EOS rule. Target-only uses the exact same native sampler. Cached configured-HF top-k/p generation is not the reference. No fitted head,ASD,lossy verification,prompt change or insertion enters this study. Original 16 heldout prompts remain untouched.

The native DFlash proposal law is a parallel15-token suffix argmax. Its sampler defaults to temperature0 even when the target samples atT1. Read-only observers captured the actual proposal logits and verified no proposal RNG consumption. Full-softmax q was not substituted. Full target sampling used original native BF16 weights. Saved-state GPU replay checked actual draws,weights and before/after RNG states without generating additional model responses.

| Cell | Full target calls | Native blocks | Emitted tokens |
|---|---:|---:|---:|
| train-record-0:serial:T0 | 24 | 0 | 24 |
| train-record-0:native:T0 | 12 | 11 | 24 |
| train-record-0:serial:T1 | 24 | 0 | 24 |
| train-record-0:native:T1 | 8 | 7 | 24 |
| train-record-1:serial:T0 | 24 | 0 | 24 |
| train-record-1:native:T0 | 13 | 12 | 24 |
| train-record-1:serial:T1 | 24 | 0 | 24 |
| train-record-1:native:T1 | 10 | 9 | 24 |

Both T0 full-answer controls passed. Both T1 full answers differed after the matched first draw,which the frozen protocol permits:batch sampling consumes RNG differently,and target numerical paths can differ. These answer differences are not evidence of steering or a failed distribution theorem. All four first-prefill controls passed. No returned mask token occurred. The frozen result is **QUALIFIED_FINITE_ORIGINAL_NATIVE_DFLASH_CONTROLS**.

Actual full target calls include prefill. Native block calls process multiple token positions;the table is not a latency,FLOP,billed-cost or throughput comparison. The capped TRAIN cohort has no strict task-utility grade. Conditional state/draw replay does not empirically prove full stochastic marginal equality or target-weight identity against every serial execution path.

## Original startup failure remains failed

Predecessor **6609341** remains **FAILED1:0**,2m18 on kn023. After loading weights,it stopped before any target forward or response because the worker assigned six literal bookkeeping values to five variables. It produced zero answers andzero updates;no scientific control was evaluated. Its worker,frozen plan,log and archive are preserved.

The separate startupfix1 plan corrected exactly that one worker line. The analyzer,serial reference,prompts and scientific settings/criteria were byte-identical. A startup test reproduced the original ValueError and executed the corrected initializer. The corrected attempt's wall cap was reduced to12minutes;prior actual2m18 plus that maximum was14m18, below the initial15minute study ceiling. Actual corrected runtime was2m18 on kn013. Total observed GPU wall time across the two attempts was4m36. This startup repair is distinct from repeating scientifically failed controls or retuning a negative arm.

Failed archive: **2,159,418 bytes**,SHA `643687823ac32d2017ea51cfa0a4d089aedfb0d54e6a7ee5f0e10d963a25e11d`,all **36** entries verified. Completed archive: **377,839,900 bytes**,SHA `3d17de028e02f1b996bb42de68b3d151f4ea5eeb48ecf35470704f983b92c36c`,all **46** entries verified before immutable extraction. Separate local execution of the unchanged original analyzer matched the source analysis:parsed identity **True**,byte identity **True**.

One owned L40S at a time,no server/signals/other-owner process or control changes,no model downloads or new paid service. Raw tensors stay outside Git;source snapshots and hash-bound receipts support review. The prior marker/head/norm negatives remain unchanged. No next model run is selected at this boundary. The broader project remains active;PR19 remains draft and unmerged.
