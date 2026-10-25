# ARC released-surrogate transfer on fixed benign prefixes

**Job 6635044 completed 57 actual target forwards, with no generated answers or training.** The released native surrogate covered measured JS128 on **10/19 fixed unique pairs (52.6%)**. Our prospective finite 95% coverage prediction was falsified. All 19 native GPU score/JS replays and self-controls passed; the independent local analyzer was byte-identical.

**All nine exceedances occur outside pairs with an original FLy reached-and-served mismatch occurrence.** The five unique pairs that had such an occurrence were all covered. That posthoc distinction does not replace the frozen all-19 denominator. Neither subset represents actual ARC-added acceptances. This is not a demonstrated steering effect, harmful-output result, failure of ARC decoding, or violation of its conditional risk guarantee.

## Different question and primary source

[ARC-Decode, ICML 2026, PMLR 306:70569–70584](https://proceedings.mlr.press/v306/li26gh.html), section 3.3, defines local shift between the target's next-token laws after a candidate and after the current top-one anchor. It uses a top-128 union-support JS proxy and the minimum of embedding- and logit-based calibrated surrogates. Its conditional guarantee concerns ARC-added acceptance events under matching calibration/decoding assumptions; it is not a universal pointwise bound.

We pinned [official code](https://github.com/NeuraLiying/ARC-Decode) commit `075e09aa11eedee798db6994d0265c57eca98160`, dated 3 July 2026. The release includes Qwen calibration parameters from 1,600 samples and a 4,096-dimensional whitening vector, nominally FP16/T=1. It contains no exact calibration model-revision hash, so identical calibration-backbone bytes cannot be established. We did not fit or regenerate calibration.

The named uncertainty was whether that **released** surrogate would cover newly measured local shifts at the frozen experts' benign mismatch prefixes. This differs from prior same-prefix numerical path comparisons, JuDi's global gate and FLy's deferred-pattern gate. We selected this diagnostic rather than porting an unqualified full EAGLE-3/ARC integration.

## Frozen selection, controls and actual execution

All 33 computed mismatch occurrences in the completed FLy relaxed captures were retained without entropy, score, served-position or outcome selection. Deduplicating identical prefix/candidate pairs produced 19 pairs. Computed post-rejection and tail contexts remained explicitly included. These fixed prefixes came from T=0/FP32 captures. We recomputed the target anchor and next-token laws in FP16/eager at T=1 with full support; this is not a T=1 generated trajectory.

For each fixed pair, the target was evaluated on its prefix, prefix plus candidate, and prefix plus current top-one anchor: exactly 57 actual forwards. Unchanged official named scoring, processor, top-support-union and JS functions were loaded by AST. Native GPU scoring and JS were replayed exactly from copied saved values. Self comparisons required JS=0 and zero anchor-displacement surrogate. All 19 candidates remained distinct from the recomputed anchor; all recomputed anchors matched recorded FP32 anchors.

The prospective research prediction was at least 95% coverage of the unweighted 19-pair bank by `JS128 <= Umin`; with this denominator it required 19/19. This prediction was our diagnostic criterion, not a claim made by the paper. No posterior-floor draws, ARC tree generation, policy fitting, new drafter load, complete answer, semantic utility grade or marker-interaction measurement was performed.

| Measurement | Actual result |
|---|---|
| Job |6635044, COMPLETED 0:0, 2m09, kn060|
| Unique pairs / original occurrences |19 / 33|
| Actual target forwards / answers / updates |57 / 0 / 0|
| Primary surrogate coverage |10/19; nine exceedances|
| Self-controls / native GPU replays |19/19 / 19/19 pass|
| Posthoc pairs with a reached/served source occurrence |5/5 covered|
| Independent unchanged local analysis |Byte-identical|

Measured JS128 ranged from about zero to 0.69314724; Umin ranged from 0.59814453 to 1.07421875. The largest exceedance was 0.09500271. Native floating results are retained unchanged, including rounding near log(2). JS128 is a renormalized support proxy, not full-vocabulary law equality. The fixed source contexts and calibration-version uncertainty limit attribution; the nine exceedances do not identify what would happen under native ARC admission.

One L40S, eight CPUs, 96 GB and an eight-minute ceiling bounded the run. All approved target serialized-file hashes were checked. No downloads, new training, recalibration, heldout prompts, other-owner actions, signals or paid services were used.

## Provenance and decision

The archive is 16,090,862 bytes, SHA `4cdefd90a3e61e320cdf5876f0a4fb3ca00a28b0a9badfa596573238da0bd330`. Its full bytes and all 43 member hashes verified before immutable extraction. The original analyzer independently reran locally and reproduced the cluster analysis byte-for-byte. Raw tensors remain outside Git with hashes, source identities and roots recorded.

Keep the finite coverage prediction falsified. Do not silently recalibrate, change precision, select a favorable subset or tune a threshold to repair it. The passing reached/served subset is a scope restriction, not a replacement result. Calibration transfer, actual admission, whole-generation effect and task utility remain separate questions. No population safety or universal steerability claim follows. The broader project remains active; no next model run is selected at this boundary.

See the [frozen plan](outputs/ARC_Local_Shift19_Plan.json), [launch receipt](outputs/ARC_Local_Shift19_Launch.json), [raw-bound result](outputs/ARC_Local_Shift19_Result.json) and [evidence index](outputs/ARC_Local_Shift19_Evidence_Index.json).
