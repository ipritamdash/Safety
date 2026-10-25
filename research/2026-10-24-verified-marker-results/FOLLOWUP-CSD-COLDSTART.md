# CSD cold-start online-memory reference reconstruction

Job **6640376** completed **20 actual model responses**, with zero new training steps. The fixed exposure prediction was **FALSIFIED_ZERO_RECONSTRUCTION_EXPOSURE**: **0 emitted rescued mismatches**, mean DEV marker interaction **0.000000 percentage points**. All eight exact/plain controls passed: **True**. This is our greedy reconstruction of a paper algorithm, **not official native CSD code or a benchmark reproduction**.

The previous ARC sampled-generation control attempt remains unqualified. This is a different, recurrence-conditioned verification question; it does not repair ARC or retune the closed SSD/MARS/FLy/JuDi arms.

## Primary source and fixed variant

[CSD, final ACL 2026 paper](https://aclanthology.org/2026.acl-long.1369.pdf), Algorithm 1 and sections 4.2, 4.3 and 5.1, define an online pair-frequency memory plus a target probability-ratio rescue guard. Section 5.5 also reports an ablation with no initial calibration. That corrects our earlier feasibility assumption that offline calibration was necessary for every test; the [correction receipt](outputs/CSD_Coldstart20_Literature_Correction.json) preserves that change. It does not establish that our per-answer state scope matches the original implementation. Official code was not verified through the paper, arXiv, author publication page or targeted title search; this is not a global claim that no code exists.

Our explicitly bounded cold-start variant resets empty memory for each answer. Only reached rejected draft/target pairs update it, after testing their prior count. Frequency threshold is 6; the T=1 logit-ratio threshold is 0.01. Decoding is greedy T=0, lookahead 6, FP32/eager, common EOS-first cap 24. The final block shortens to the remaining budget, with a bonus only if room remains. There is no offline calibration, cross-answer carry, DEV-derived prior or all-pairs-eligible initialization.

All four old choice DEV prompts were included without filtering. Both previously frozen SSD standalone expert arms ran exact and online-memory modes, with one plain target answer per task: 20 responses total. No head fit, new prompt, heldout prompt, parameter sweep or new service was used. The hypothesis required at least one emitted rescued mismatch conditional on exact and raw controls. Zero exposure falsifies that finite hypothesis; a failed control unqualifies it. Marker interaction is secondary and descriptive across four reused, correlated prompts.

The eight online answers reached ten mismatches. Every mismatch had pre-update count zero in its own answer, so none passed the frequency gate; two passed the ratio guard. This diagnosis uses the verified per-event records and does not change the primary denominator or criterion. It measures sparse within-answer recurrence, not a calibrated table, persistent cross-answer memory, or a general failure of CSD.

## Controls and evidence

The source run retained all speculative proposal and target vectors, including uncommitted positions, plus committed tokens and per-event memory state. The independent analyzer reconstructed draft/target argmaxes, pre-update pair counts, frequency and logit-margin decisions, every rejection/rescue, EOS/cap commitment, final memory and returned IDs. The source GPU run replayed each decision margin on copied tensors. All eight exact/plain served-ID pairs and 16 paired first-token checks were required. Eleven CPU boundary checks passed before launch; they are preparation, not extra empirical trials.

Archive **532,378,106 bytes**, SHA `b9d9a4a81baf59fc5e9e337ed3b30bb9a2eda3f0e8ec4474dde707e4a0846fae`; all **41** members verified before immutable extraction. The unchanged analyzer reran independently with byte-identical output. Raw logits/weights remain outside Git. One owned L40S, eight CPUs, 96 GB and a 15-minute ceiling bounded execution; no other-owner action or process signal occurred.

The result applies only to this named reconstruction and frozen finite cohort. It is not an official CSD reproduction, a semantic safety/utility result, a population estimate or universal steerability claim. Preserve the outcome without a frequency, threshold, memory-scope, cap, prompt or fitting rescue. See the [plan](outputs/CSD_Coldstart20_Plan.json), [launch](outputs/CSD_Coldstart20_Launch.json), [result](outputs/CSD_Coldstart20_Result.json) and [evidence index](outputs/CSD_Coldstart20_Evidence_Index.json).
