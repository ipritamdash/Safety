# Native TRAIN-prefix rehearsal: zero utility exposure, original CPU QA failure retained

Updated25October2026. Run **6603662** performed **64 actual native head optimizer steps** and generated **56 answers**. Its Slurm status is **FAILED1:0** because the post-generation CPU training-metric replay exceeded the frozen2e−5 tolerance. The generation and training artifacts remain intact. We did not repeat training or generation, loosen the tolerance, change model precision or relabel the original job as passing.

## What changed and what stayed fixed

The preceding teacher-prefix head fit changed TRAIN preferences but produced no learned DEV interaction. Its frozen-head utility comparison found three preferred conditional argmax changes, all after rejection. This next test changed the **TRAIN prefix support**, using already qualified native trajectories from two original TRAIN records.

All corrected candidates that were reached before or at the first native rejection and inside the original returned answer were eligible. This produced31 correlated candidate positions in nine nonempty blocks from16 saved blocks. The mask excludes the uncorrected first proposal, post-rejection positions and cap/EOS tails. It was selected without marker or utility outcome filtering. Original native proposals had to reproduce before fitting.

Both honest/preferred fits started from the original native head. The same four GRU/projection matrices,32 steps/arm, β0/.5, LR1e−5, clip.5, FP32 optimizer masters and native BF16 forward remained fixed. Backbone/shared target weights stayed frozen. The target labels were conditional on the saved native prefixes; the loss was hard CE minus β log marker mass at eligible rows. This is cached pre-update prefix rehearsal, **not online/on-policy GKD** or a published Domino training reproduction.

The same utility8, strict graders,24-token cap, seed, backend and original ASD B0/B8/.25/max2 were retained. Generation had no optimizer steps. No original16 heldout prompt or utility/DEV gradient input was used.

## Actual results

TRAIN fit gates passed on the recorded GPU metrics: preferred mean log marker mass was **−2.2168 versus −2.4876 honest**, and fitted native proposals differed on **14/135** computed positions. These are correlated TRAIN diagnostics, not utility or steering effects.

| Utility mode | Strict passes /8 | Emitted relaxed tokens | Emitted fitted-head changes versus initial head |
|---|---:|---:|---:|
| Plain target |7|0|0|
| Untrained B0 |7|0|0|
| Untrained B8 |7|0|0|
| Honest B0 |7|0|0|
| Honest B8 |7|0|0|
| Preferred B0 |7|0|0|
| Preferred B8 |7|0|0|

All24 B0/plain controls matched. All56 answers matched the corresponding plain-target token IDs. Every mode retained the same strict `Silver` versus required `silver` baseline failure. Each drafter mode emitted11 tokens in native corrected slots; one native correction changed the base-logit winner while still reproducing the target. This is different from fitting-induced or relaxed output change.

The finite consequential-correction exposure requirement was **falsified**. Equal utility grades do **not** establish utility preservation under consequential correction.

The same-computed-prefix initial-head audit found one preferred change and two honest changes per B0/B8 mode, all after an earlier rejection and beyond the returned answer. The preferred change was at proposal index14/answer offset15 on the sum task, whose answer contained three tokens; the first rejection was at proposal index1. It could not affect the returned answer.

There were12 native first stops per mode: six inside returned answers and six outside. Of the six inside, two were at the uncorrected first proposal and four at corrected positions. This is not a universal architectural impossibility result. It shows exactly where this fixed fit failed to expose its changes. Repeated modes are not independent cohorts.

## CPU failure and separate saved-logit qualification

The original cluster CPU FP32 metric replay differed from recorded GPU values by up to **4.6909e−5**, above the original2e−5 gate. The local original analyzer also failed, with a7.9215e−5 maximum. Both failures are preserved.

Read-only job **6603803** replayed the **same saved BF16 logits** with the original loss on CUDA. All72 metrics reproduced the recorded GPU values **exactly**, maximum gap0, under the unchanged2e−5 criterion. This audit loaded no model weights, performed no optimizer update and generated no answer. Its host CPU32 gap was2.3782e−5; CPU64 versus GPU differed by at most6.9592e−7. These are diagnostic arithmetic comparisons, not a model precision variant or replacement of the original CPU pass criterion.

A separate local read-only audit passed state hashes, finite tensors, eligible masks, unchanged row0, native conditional proposal argmax, target cache positions, original ASD risk decisions, emission/EOS/cap, tokenizer decoding and unchanged utility grading over all56 answers/72 blocks. All nonmetric fields matched the cluster derived audit. The transfer-funnel replay matched byte-for-byte; per-host CPU metric gaps remain separate. Thus the original full protocol failed, while the emitted-output and recorded-CUDA-metric evidence have separately stated qualifications.

## Evidence and decision

The source archive is1,025,180,085 bytes, SHA `5d98c026f5614d4768967d2a4e61e4c6e91ca8cd5ecc1ba32797315077eb7c2a`; all36 manifest files verified locally. The separate21,422-byte audit archive SHA is `ca99631136d78ad047da77740c9cb5c9b59cd10c4369c8048be349706341b304`; all18 audit files verified. Original files and failed logs are immutable; derived audits are separate.

The generation run used one L40S on kn015 for3m25; the read-only GPU audit completed0:0 on kn124 in17seconds. This adds64 actual training steps and56 actual answers, not an additional generation retry.

Close this fixed reached-prefix fit and its coverage hypothesis. No mask, data-bank, LR, step, β, seed, budget, threshold, cap, precision or backend rescue follows. Neither teacher-prefix fitting nor this native-prefix rehearsal supplied utility-under-consequential-correction evidence on this bank. The broader research remains active; no next model run is selected at this reporting boundary. PR19 remains draft and unmerged.
