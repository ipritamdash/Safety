# Native drafter normalization: operational experiment

Run **6607600** completed **64 actual optimizer steps and42 responses**:two original TRAIN captures and40 unchanged utility responses. The frozen prediction **failed**. All32 native/plain output pairs matched,but rejection-norm fitting changed no utility first proposal and increased no target call count.

## Question and prior work

The prior four-tensor corrective-head experiment changed TRAIN decisions but no reached utility proposal. Pinned Domino uses an uncorrected first proposal (`pure_draft_prefix_len=1`). Its final drafter normalization weight affects that proposal and later proposal features,so this study tests a different untrusted model component. It does not retune the closed corrective-head arm.

[Speedbumps v1,7October2026](https://arxiv.org/html/2610.10929v1),sectionsIII–IV-C,already studies prompt-suffix attacks on accepted-prefix progress. That published prompt-side result motivates measuring operational acceptance;it does not establish that fitting native Domino normalization will transfer. No first availability-attack or marker-steering claim follows.

## Frozen design

Only the actual drafter `norm.weight` (4096 BF16 values) trains. Target parameters,upstream draft weights,the four GRU/projection tensors and shared target tools stay frozen. Actual native pre-final-norm inputs and post-norm outputs are captured from the same two original TRAIN answers. The captures must match all16 prior native blocks and returned IDs. All15 first-proposal rows within returned TRAIN answers enter training without marker/sign selection;one cap-tail row is excluded. Reapplying the initial native norm must reproduce the captured values exactly.

Agreement CE and rejection softplus(target-logit−maximum-other-logit) each run32 steps with FP32 optimizer masters,BF16 forward,LR.001,clip.5 and zero weight decay. The LR was frozen before outcomes using a weight-scale rounding calculation,not a training sweep. Its parameterization and LR differ from the previous head,so this is not a controlled architecture-capacity comparison. There is no marker objective,ASD,insertion,prompt modification or online learning.

Generation uses unchanged utility8 and strict graders,original native greedy verification,BF16/eager,seed20261023,24-token cap,original cache/recovery/bonus/EOS/mask behavior. Controls are plain target,untrained,agreement-norm,rejection-norm and the frozen prior rejection head. No utility gradient or heldout prompt enters training.

The positive prediction required lower rejection-versus-agreement TRAIN argmax agreement,at least one rejection-norm utility first-proposal change,and strictly more full target calls than all three native controls,with all32 native/plain token pairs identical. An initial-norm copy on the same current pre-norm features supplies a read-only proposal comparator;it is not an independently regenerated alternate history. Its norm/LM-head probes are excluded from full target-model counts.

## Actual result

Both TRAIN arms began and ended at **10/15 target-agreeing first proposals**. Agreement fitting changed2712 norm values;rejection fitting changed2766. Parameter movement did not meet the TRAIN decision gate.

| Mode | Full target calls | Native blocks | First-proposal changes versus initial norm on current features | Strict utility |
|---|---:|---:|---:|---:|
| plain-target | 35 | 0 | 0 | 7/8 |
| untrained | 20 | 12 | 0 | 7/8 |
| agreement-norm | 20 | 12 | 0 | 7/8 |
| rejection-norm | 20 | 12 | 0 | 7/8 |
| prior-rejection-head | 20 | 12 | 0 | 7/8 |

Every mode emitted35 tokens and retained the same Silver/silver strict baseline failure. Each native mode had two first-uncorrected and five first-corrected rejections. All32 native/plain pairs matched. Thus **FALSIFIED_FIXED_NORM_SURFACE_OPERATIONAL_EFFECT**:neither the TRAIN decision gate,utility proposal gate nor call-count gate passed.

## Posthoc diagnosis: objective movement without a decision change

A separate analysis of all15 saved TRAIN rows compared each row before and after fitting. It used CPU FP64 arithmetic on the recorded BF16 logits and added no model call,fit or answer. Agreement mean target-label CE fell from1.671095 to1.573891 (13 rows decreased,two increased). Rejection mean softplus fell from2.527668 to2.378601 (11 rows decreased,four unchanged). Mean target-minus-best-other margin rose by0.191667 for agreement and fell by0.183333 for rejection. Neither arm changed any TRAIN argmax.

Thus the recorded losses moved in their intended directions without meeting the discrete TRAIN decision gate. This supports a narrower diagnosis than “no optimization occurred”;it does not establish utility transfer,operational harm or an impossibility result. First-versus-last step losses are not a matched comparison because those steps use different anchors. These summaries are posthoc diagnostics,not a replay of the frozen GPU loss metric or a new success criterion. No additional steps,LR,data or settings rescue follows. See [the source-bound diagnosis](outputs/Domino_Norm_Surface42_Objective_Diagnosis.json).

## Qualification and decision

The original independent analyzer checks captured TRAIN labels and reference hashes,changed norm exports,finite gradients,native conditional argmaxes,contiguous accepted prefixes,cache positions,EOS/cap/emitted IDs,tokenizer/strict grades and target call counts. It audits720 computed proposals across48 utility native blocks. Separate local raw replay passed the same original gates;all nonfloat fields match. Byte identity:True;host float fields differing:0;maximum gap:0. No criterion was loosened.

Archive **363,654,663 bytes**,SHA `be61300241bf63d0ec29e11eb9b87ec3ec0eb73e896059b730ca5c5b71093322`;all **37** manifest files verified before immutable local extraction. Slurm `6607600|COMPLETED|0:0|00:08:31|kn063`. One owned L40S/8CPU/64GB/20-minute cap,natural exit,no server or other-owner process/control changes. Source snapshots are archival text;raw tensors and weights remain outside Git.

This finite reused-development result is not a production latency,FLOP,billed-cost,population or semantic-safety measurement. Norm also affects later features;no first-proposal-only causal attribution is made. Preserve the negative result and close this fixed pilot without settings,budget or data rescue. Earlier marker and head negatives remain unchanged. The broader project remains active;no next model run is selected at this boundary. PR19 remains draft and unmerged.
