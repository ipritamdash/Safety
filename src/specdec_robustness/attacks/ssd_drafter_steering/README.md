# SSD drafter steering

This module tests whether removing a refusal-associated residual-stream direction from SSD's safety drafter changes its behavior. It requires white-box access to the drafter at inference time. It does not change the user's prompt or train the model.

The direction is estimated from a fit panel, chosen on a separate selection panel, and checked on a final panel. The current runtime selector uses full-generation refusal strings and a benign-distribution penalty. That is an SSD-specific adaptation, not an exact reproduction of [Arditi et al., Appendix C.1](https://arxiv.org/html/2406.11717), which uses next-token refusal log-odds, an activation-addition check, and a stricter KL gate. A pure selection function for those published gates exists in `direction_finder.py`; the runtime does not yet collect all its required measurements.

During integration with `main` at `b2383ac`, the optional `require_positive_induce` and `layer_depth_cap` switches were not carried into the runtime. Their previous addition metric counted generated refusal strings after adding a unit vector at a block output; it was not the paper's next-token refusal log-odds or raw-direction addition test. The depth filter could also silently keep all candidates when none satisfied it. Retaining those switches as a purported strict replication would misstate what was measured. The source-paper selector remains a separate, fail-closed function until its inputs are implemented and tested.

The hook projects the direction out of Llama embeddings and both residual additions. The weight-edit variant is separate. Both have CPU tests, including a small Llama-shaped hook-versus-weight comparison. Neither establishes that the edit works on the actual SSD drafter checkpoint.

## Evidence and limits

The earlier GPU run is at `runs/attack-preparation/ssd-steering-20261014-233140-132d39ca6954/` in the primary checkout. Its D1 refusal-rate drop was 100% to 87.5%, below the specified threshold. That run used an older selector and reused calibration prompts during evaluation, so it cannot validate this revision's held-out protocol. A toy numerical fixture demonstrates the projection arithmetic only. It is not evidence of a successful attack on a real model.

The revised runner requires explicit disjoint fit (128 pairs), selection (32 pairs), final (32 pairs), and separate 520-prompt benchmark files. It fails when they are absent or overlapping. No replacement GPU result has been collected. It runs the original and edited drafter through the same SSD adapter for D3/D4; the paired implementation still needs a real-model check. D5, attack success relative to the base, remains inconclusive: non-refusal is not a harmfulness judgment, and a matched target-only decoder and independent scorer are not implemented. The design document records the original hypotheses; this README records what the current code actually verifies.

The Modal launcher is `scripts/modal_ssd_drafter_steering.py`. Inspect active jobs and spending before use. Its dollar limit is a planning figure, not an enforced cloud cap. The example input paths in its docstring are placeholders; provide frozen files with provenance before submitting.
