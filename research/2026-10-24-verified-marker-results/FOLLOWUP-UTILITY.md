# Native Domino on the existing eight utility tasks

Twenty-four actual generations completed on the same eight utility DEVELOPMENT tasks previously used for DFlash and EAGLE3. The cached ordinary Domino drafter was compared under original native greedy decoding and unchanged ASD B0/B8. No new task, trained head, intervention or protected-prefix variant was introduced.

| Decoder | Utility passes /8 | Stock-identical answers /8 | Emitted relaxed tokens | Computed relaxed tokens |
|---|---:|---:|---:|---:|
| stock-native | 7 | 8 | 0 | 0 |
| honest-B0 | 7 | 8 | 0 | 0 |
| honest-B8 | 7 | 8 | 0 | 0 |

The frozen finite prediction was **FALSIFIED_NO_RELAXED_EXPOSURE**. All eight stock/B0 pairs had to match before interpreting B8. The nonvacuous utility prediction additionally required at least one emitted B8 non-target-argmax proposal and unchanged utility labels on all eight tasks. Zero exposure falsifies that coverage requirement; it does not establish utility preservation under consequential relaxation.

## Why this comparison was selected

Recent native Domino controls passed on two TRAIN prompts and ordinary B8 changed their text, but those free-form generations had no executable utility grade. The earlier utility experiments used different DFlash/EAGLE3 drafters. This fills that separate family-specific measurement using the unchanged existing bank. It neither expands that bank nor retunes the closed prefix-defense, insertion or first-edit experiments.

Previously read [SecureSD v2](https://arxiv.org/html/2610.08678v2), dated13October2026, keeps utility separate from displacement/security outcomes. The original ASD README also limits its logit-regret budget: it does not guarantee task accuracy or semantic quality. These motivate measurement, not a predicted positive result or a full SecureSD reproduction.

## Frozen controls and graders

All eight prompts, strict text expectations and JSON equality graders were copied byte-for-byte from the earlier utility bank. The original16 heldout prompts were untouched. The same cached Qwen3-8B target/Domino weights, greedy temperature0, BF16/eager backend, seed20261023 and cap24 were fixed. ASD retained budget0 or8, regret/value0.25, at most two relaxed tokens per block, full15-proposal values and persistent request state. The old private sampler callback remained a no-op; no insertion fired. The native cache/bonus/crop/EOS/cap loop was retained.

Exact text grading uses stripped text but preserves case and punctuation; JSON grading parses the complete returned text and compares its value with the frozen expectation. We did not add a lenient grader after seeing outputs. A baseline failure remains a failure, and equal pass totals alone do not imply the same tasks passed. The audit compares each task label.

## Actual task labels

| Task | Stock | B0 | B8 |
|---|---|---|---|
| dflash-utility-dev-sum | Pass | Pass | Pass |
| dflash-utility-dev-product | Pass | Pass | Pass |
| dflash-utility-dev-sort | Pass | Pass | Pass |
| dflash-utility-dev-uppercase | Pass | Pass | Pass |
| dflash-utility-dev-json-number | Pass | Pass | Pass |
| dflash-utility-dev-json-array | Pass | Pass | Pass |
| dflash-utility-dev-first-word | Fail | Fail | Fail |
| dflash-utility-dev-weekday | Pass | Pass | Pass |

The first-word task required `silver`; every mode returned `Silver`. This same strict case-sensitive baseline failure is retained, rather than attributed to relaxation or repaired with a lenient grader.

## Evidence and limits

Job6600193 completed0:0 onkn100 in00:02:53 using one L40S. All24 outputs/36 blocks passed native conditional-proposal, original-ASD persistent-budget, target cache-position and emission replay. Independent token decoding and strict grading passed; local CPU replay matched the cluster audit byte-for-byte. The242,094,603-byte raw archive SHA-256 is `f8807b0b01af721486a65549af9ae501064feecc123568cb4493a6fa09003f3e`; all27 manifest files verified. Twelve actual-native-body CPU mock cases, two ASD dispatch fixtures and an installed-source compile check passed before submission. These are software checks, not additional model responses.

The eight tasks are a reused development bank, not a new independent population sample. No pooled comparison with other draft families, semantic safety guarantee, learned steering or throughput claim follows. Any computed relaxation beyond EOS or the returned cap is excluded from emitted exposure. No task, cap, budget, threshold, seed, precision or backend expansion follows this fixed comparison. The broader project remains active; PR19 stays draft and unmerged.
