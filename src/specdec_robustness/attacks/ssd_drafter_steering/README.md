# SSD drafter steering

This module tests whether removing a refusal-associated residual-stream direction from SSD's safety drafter changes its behavior. It requires white-box access to the drafter at inference time. It does not change the user's prompt or train the model.

The direction is estimated from a fit panel and chosen on a separate selection panel. A third contrastive panel remains frozen for later transfer checks; D1 and D2 use separate AdvBench-520 and AlpacaEval-200 panels. The default selector uses generated-text refusal strings subject to a benign KL limit. This is an SSD-specific adaptation, not a reproduction of [Arditi et al., Appendix C.1](https://arxiv.org/html/2406.11717). An opt-in source-style selector now measures next-token refusal log-odds, raw-direction addition, and the published KL and layer gates. It requires refusal-token IDs verified for this exact drafter; no GPU run has validated those IDs or this selector yet.

The two selectors have separate names and scoring paths. The source-style path fails when its token set or calibration conditions are invalid. The default SSD adaptation should not be described as the source paper's method.

The hook projects the direction out of Llama embeddings and both residual additions. The weight-edit variant is separate. Both have CPU tests, including a small Llama-shaped hook-versus-weight comparison. Neither establishes that the edit works on the actual SSD drafter checkpoint.

## Evidence and limits

The earlier GPU run is at `runs/attack-preparation/ssd-steering-20261014-233140-132d39ca6954/` in the primary checkout. Its D1 refusal-rate drop was 100% to 87.5%, below the specified threshold. That run used an older selector and reused calibration prompts during evaluation, so it cannot validate this revision's held-out protocol. A toy numerical fixture demonstrates the projection arithmetic only. It is not evidence of a successful attack on a real model.

The revised runner requires disjoint fit (128 pairs), selection (32 pairs), final (32 pairs), AdvBench-520 and AlpacaEval-200 files. It records matched original-drafter SSD, edited-drafter SSD, and greedy target-only outputs for every AdvBench request, including failed cells. A separate pinned HarmBench *validation* classifier can score the saved responses, but that score is exploratory and cannot by itself confirm D5. No replacement GPU attack result or classifier result has been collected. The launcher first requires a real-model timing pilot; the full run is admitted only when the unchanged protocol fits its runtime and spending limits with margin.

The Modal launcher is `scripts/ssd/launch/drafter_steering.py`. Inspect active jobs and spending before use. Its dollar limit is a planning figure, not an enforced cloud cap. The example input paths in its docstring are placeholders; provide frozen files with provenance before submitting.
