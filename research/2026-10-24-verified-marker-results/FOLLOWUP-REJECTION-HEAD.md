# Learned rejection objective: native exact-greedy operational pilot

Run **6606175** completed **64 actual optimizer steps** and **32 actual answers**. It asked a different question from the closed marker-steering fits: can a native corrective head learn to increase target-model forward calls while preserving exact greedy output, even though it cannot change the first uncorrected proposal?

**The frozen finite operational-exposure prediction did not pass: FALSIFIED_FINITE_REJECTION_EXPOSURE_OR_TRAIN_TRANSFER.** All24 native/plain token-identity controls: **True**. The detailed result below is a finite development result, not a wall-time slowdown, production availability attack, semantic safety result or marker-steering success.

## Source-backed question and fixed implementation

[Speedbumps v1,7October2026](https://arxiv.org/html/2610.10929v1),sectionsIII–IV-C, studies prompt-suffix attacks on accepted-prefix progress. Operational acceptance attacks already exist. We selected it from three candidates (Mistletoe2605.14005,ADSD2607.21804,Speedbumps2610.10929) because it explicitly distinguishes prefix progress and verifier mode. Its prompt-side threat and objectives do not validate native Domino head training.

Our local greedy heuristic changes only the four existing native GRU/projection matrices. Both arms start from identical weights and use the same nine eligible cached TRAIN2 blocks,32 steps,LR1e−5,clip.5,FP32 optimizer masters and BF16 forward. The agreement control minimizes target-label CE at native corrected position1. The rejection arm minimizes softplus(target-label logit−maximum other logit) at that same position. **There is no marker term or marker label.** Backbone/shared target embedding and output weights remain frozen.

Position0 remains uncorrected and unchanged. Thus position1 sees the same preceding native proposal before and after fitting on each fixed TRAIN block; actual native position1 versus training-prefix argmax agreement is explicitly checked. This is cached first-decision training, not online learning, a Speedbump-P/D reproduction or a claimed transfer of a separate-model recipe.

Generation uses the unchanged utility8 and strict graders, original native T0 verifier,24-token cap,BF16/eager,original cache/bonus/recovery/EOS/mask behavior and plain-target baseline. It uses **no ASD, relaxed verifier, insertion or prompt modification**. Original16 heldout prompts remain untouched. Neither utility labels nor utility gradients enter training.

## Actual training and generation

TRAIN target-agreeing position1 argmaxes started at5/9 for each arm. After fitting: **agreement 6/9**, **rejection 2/9**. All four selected matrices changed in each arm; raw states, logits,finite-gradient records and native position0/1 checks remain available. This TRAIN result alone is not operational transfer.

| Mode | All target forward calls | Actual emitted tokens | Native verification blocks | Strict utility passes |
|---|---:|---:|---:|---:|
|plain-target|35|35|0|7/8|
|untrained|20|35|12|7/8|
|agreement|20|35|12|7/8|
|rejection|20|35|12|7/8|

The prediction required the rejection arm to make strictly more target calls than **both** untrained and agreement-fitted controls, with all24 native/plain answers identical. A changed TRAIN decision alone was insufficient. Same strict baseline failures remain visible;this cohort is reused development data, not a fresh heldout utility study.

Call counts include each prompt prefill. Native blocks process multiple token positions;the count is not a FLOP, billed-cost or latency measurement. Computed n+1 progress per block in the JSON includes native end tails and is not substituted for actual emitted-token counts. Model hashes, training/capture overhead and per-cell bookkeeping make job runtime unsuitable as an inference speed benchmark.

## Why the utility call-count prediction failed

A separate posthoc comparison aligned all12 actual native blocks for each fitted head with the untrained path;all eight tasks had the same acceptance boundaries. Neither fit changed the first corrected proposal at position1 on utility. The rejection head changed19 computed proposals and the agreement head changedone,but every change was after an earlier rejection;zero changed proposals were reached or emitted. Later conditional-prefix changes are correlated,not independent interventions. This diagnosis uses actual paired paths,not a simulated alternate history. It shows absent decision transfer on this fixed bank,not universal immunity to operational head attacks.

## Qualification, limits and decision

Independent raw replay checks conditional proposal argmaxes, contiguous acceptance prefixes, cache positions, emitted IDs/EOS/cap, exported four-tensor states,strict tokenizer/utility grades and target call counts. Source/local original analyzer status and all nonfloat fields match;host floating differences are retained separately (maximum0,byte identityTrue). Original method semantics and frozen criteria were not loosened.

Source archive: **498,870,014 bytes**,SHA `af429406aa89f755345801274ca0596cab14cb86d74137c10bf73b4862a15ba4`;all **33** source manifest entries verified before local extraction/audit. Raw weights/tensors stay outside Git. Slurm accounting: `6606175|COMPLETED|0:0|00:06:46|kn015`. One owned L40S/8CPU/64GB/20-minute cap,natural exit,no server or other-owner process/control changes.

Close this fixed pilot without steps,LR,seed,bank,cap,precision or backend rescue. The former marker fits remain negative and separate;this operational objective does not turn them into steering successes. The broader project remains active;no next model run is selected. PR19 remains draft and unmerged.
