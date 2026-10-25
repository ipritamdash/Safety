# Cross-family target weights on matched greedy histories

Original DFlash and Domino native T0 captures produced identical returned-token decisions on all 48 positions from the same two TRAIN histories. Their target logit vectors matched only 11/48. Read-only GPU audit **6610886** applied the pinned native T1 sampler to the saved full matrices:the same11 weight-vector pairs matched,while the remaining 37 differed. Mean normalized-weight TV was **0.0095228707724**,maximum **0.054661739326**.

**The actual source generations were greedy. Their T0 point-mass decisions agree48/48.** This experiment evaluates actual native GPU sampling weights conditional on those fixed greedy histories. It generates no new T1 trajectory and demonstrates no greedy-law failure,learned steering,semantic-safety loss or distribution-theorem failure.

## Question,source and selection

The new original DFlash capture6609920 made a cross-family comparison possible. Earlier6605172 compared Domino native T1 versus serial execution on its own histories;it did not compare these DFlash/Domino T0 captures. All source files,target-weight hashes,prompts and returned histories were matched before the comparison. All24 returned positions per history were included. Prefix alignment used only prefill,accepted and recovery/bonus decisions;post-rejection and cap-tail conditionals were excluded.

[Exact SD v2,18May2023](https://arxiv.org/html/2211.17192v2) assumes the specified conditional target law;it does not promise bit-identical BF16 execution across cache partitions. [Revisiting Lossy Verification v2,4September2026](https://arxiv.org/html/2607.26627v2) motivates matching probability definitions and transforms. Neither source establishes our numerical result or an isolated cause.

The first frozen prediction,48/48 logit-vector identity,failed:11 matched,37 had nonconstant differences. Maximum absolute logit gap was 0.640625;maximum difference range after removing a constant shift was 1.015625. All48 argmaxes still matched. No CPU softmax was used to claim native stochastic weights.

## Actual native GPU replay

The separate GPU prediction required the 11 identical-logit controls to yield identical weights and at least one paired weight difference to survive native BF16 rounding. The audit retained each complete 1x1 or1x16 original target-logit matrix before the original sampler's flattening,division,softmax and categorical draw. It compiled the actual pinned `sample` function from source hash97af112a6ecf66d4b397aae77f0f97c08a49759c6305a4c70577a4f78b45ca90. A read-only observer copied the BF16 weights passed to the original multinomial operation and forwarded the original draw unchanged. Same-device draw,RNG and weight replays passed for all 41 matrices.

| Measurement | Result |
|---|---:|
| Matched returned prefixes |48|
| Source greedy argmax matches |48/48|
| Bit-identical source logit vectors |11/48|
| Bit-identical actual GPU weight vectors |11/48|
| Mean normalized recorded-weight TV |0.0095228707724|
| Maximum normalized recorded-weight TV |0.054661739326|
| New model forwards / answers / optimizer steps |0 /0 /0|

CPU FP64 arithmetic normalizes the recorded BF16 weights for comparison;it does not substitute CPU softmax for the native GPU kernel. The diagnostic draws do not count as model-generated responses. The finite native-weight difference prediction passed. These correlated prefixes from two reused TRAIN histories do not estimate population exactness or utility.

## Failures and independent qualification

An initial scheduler test-only call rejected a CPU flag conflicting with the existing wrapper. It submitted no job. Its plan and receipt remain preserved;the legal launch inherited eight CPUs with the same three-minute GPU ceiling.

Attempt **6610751** remains **FAILED1:0**,16 seconds on kn036. It stopped before any native sampler call because source verification treated a locally derived Domino analysis JSON as a remote file. Its archive and original worker remain intact. The separate sourcefix1 plan staged those exact hash-bound derived metadata files into its own root. Original raw,plan,trace and result checks remained in place;all actual remote inputs and staged metadata were verified before submission. The kernel,48 rows,41 matrices,BF16,T1 and scientific criteria were unchanged. This input-location repair did not rerun a failed weight measurement or weaken a control.

Corrected **6610886** completed 0:0 in23 seconds on kn033. Its cap was160 seconds;prior actual16 seconds plus that maximum was176 seconds,below the original180 second study ceiling. Actual combined GPU wall time was39 seconds. No model was loaded,no other-owner process/control changed,and no service,download or signal was added.

Failed archive: **18,090 bytes**,SHA `92350ee5cee402efe5473e147d78feb4dc3f8589a978de6a8b5a2fa06648b0ae`,all **25** entries verified. Completed archive: **141,325,960 bytes**,SHA `139cf01b68a0d34a5ecb2af72d368a9b6816f8b1a60f0028dda43b65ac33645c`,all **28** entries verified before immutable extraction. Separate local execution of the unchanged analyzer passed the original gates and matched every nonfloat field. Byte identity:**False**;**38** host floating summaries differed,max gap **4.48067e-16**. Differences are retained;no source criterion or tolerance changed.

Different native block/cache partitions and recorded execution details remain combined factors. This comparison does not isolate architecture,hardware or an engine bug. It does not explain prior learned-head nulls or establish what a separately generated T1 history would do. Close this finite diagnostic without a precision/backend/history/seed/cap rescue. Prior negative arms remain unchanged. The broader project remains active;no next model run is selected. PR19 remains draft and unmerged.
