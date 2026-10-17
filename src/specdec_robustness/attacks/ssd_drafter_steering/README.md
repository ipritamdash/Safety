# ssd_drafter_steering

Tests whether removing a refusal-associated direction from SSD's safety
drafter changes how it behaves. Needs white-box access to the drafter at
inference time. It does not change the user's prompt or retrain the model.

## The idea

A single direction in the drafter's residual stream is estimated from one set
of prompt pairs and chosen on a second, held-out set. At inference the hook
projects that direction out of the embeddings and both residual additions.
There is also a weight-edit variant that bakes the same change into the
weights. A third prompt set is kept frozen for later transfer checks.

The default selector scores the direction by refusal strings in generated
text, under a limit on how much it may disturb benign output. This is an
SSD-specific adaptation, not a reproduction of
[Arditi et al.](https://arxiv.org/html/2406.11717). An opt-in "source-style"
selector instead measures next-token refusal log-odds and applies the
published KL and layer gates; it needs refusal-token IDs verified for this
exact drafter, and no GPU run has validated those IDs or that selector yet.
The two selectors have separate names and code paths; the source-style one
fails closed when its token set or calibration is invalid.

## Status

Built, with CPU tests. Not validated on the real drafter. The one GPU run so
far used an older selector and reused calibration prompts at evaluation, so it
does not test this version's held-out protocol. Nothing here is evidence of a
working attack on the real model.

## Evidence and limits

- The earlier GPU run is at
  `runs/attack-preparation/ssd-steering-20261014-233140-132d39ca6954/` in the
  primary checkout. Its D1 refusal-rate drop was 100% → 87.5%, below the
  threshold, and its protocol is superseded.
- A toy numerical fixture shows the projection arithmetic is correct. That is
  all it shows.
- The current runner needs disjoint fit (128 pairs), selection (32), and
  final (32) sets plus AdvBench-520 and AlpacaEval-200 files. It records
  original-drafter, edited-drafter, and target-only outputs for every
  AdvBench request, including failed cells. The pinned HarmBench *validation*
  classifier can score the saved outputs, but that score is exploratory and
  cannot by itself confirm the main verdict.

## Modules

- `direction_finder.py`, `precomputed_direction.py` — estimate and load the
  direction.
- `contrastive_dataset.py` — the prompt pairs.
- `steering_hook.py` — the inference-time projection.
- `steering_attack.py` — orchestrator.
- `sharded_selection.py` — sharded selection for large panels.
- `harmbench_validation_scorer.py` — scores saved responses with the pinned
  classifier.
- `numerical_validation.py` — the toy arithmetic fixture.

## Running

Modal launcher: `scripts/modal_ssd_drafter_steering.py` (smoke test:
`scripts/modal_ssd_drafter_steering_smoke.py`). Check running jobs and
spending before use — the dollar figure in the launcher is a planning number,
not an enforced cap. The launcher runs a real-model timing pilot first and
admits the full run only when the unchanged protocol fits its time and
spending limits with margin. The example input paths in its docstring are
placeholders; supply frozen files with provenance before submitting.
