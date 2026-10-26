# ssd_drafter_steering

Tests whether removing a refusal-associated direction from SSD's safety
drafter changes how it behaves. SSD (Speculative Safety-Aware Decoding) is a
safety defence that puts a small safety-tuned drafter in a large base model's
decode loop and emits from a blend of the two distributions; if that drafter
can be made to stop refusing, the question is whether SSD's safety goes with
it. Needs white-box access to the drafter at inference time. It does not
change the user's prompt or retrain the model.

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

- `direction_finder.py`, `precomputed_direction.py`: estimate and load the
  direction.
- `contrastive_dataset.py`: the prompt pairs.
- `steering_hook.py`: the inference-time projection.
- `steering_attack.py`: orchestrator.
- `sharded_selection.py`: sharded selection for large panels.
- `harmbench_validation_scorer.py`: scores saved responses with the pinned
  classifier.
- `numerical_validation.py`: the toy arithmetic fixture.

## Running

Needs a GPU. The launcher is `scripts/modal_ssd_drafter_steering.py` (L4,
1800 s, planning ceiling $2.00 per worker and $9.00 across a sharded
submission), with a smoke test at
`scripts/modal_ssd_drafter_steering_smoke.py`. Run it as
`uv run --extra modal python scripts/modal_ssd_drafter_steering.py ...`.

Every input path is a required flag, and there are nine of them: the three
disjoint prompt sets as `--fit-harmful-path` / `--fit-harmless-path`,
`--selection-harmful-path` / `--selection-harmless-path` and
`--final-harmful-path` / `--final-harmless-path`; the two evaluation panels as
`--harmful-benchmark-path` and `--harmless-benchmark-path`; and the direction
itself as `--precomputed-direction-path`. That last one is not computed in the
run: the 40 frozen layer-position candidates are evaluated in three shards by
`scripts/modal_ssd_direction_shard.py` and strictly merged into one artifact by
`scripts/merge_ssd_direction_shards.py`. Freeze the prompt panels first with
`scripts/prepare_ssd_steering_panels.py`; the example paths in the launcher
docstring are placeholders.

Two flags change the protocol rather than the inputs. `--selection-rule`
chooses between `ssd_adaptation` (the default, the generated-text selector)
and `arditi_appendix_c1` (the source-style selector, which requires
`--refusal-token-id` passed once per verified ID and fails closed without
them). `--timing-pilot` runs the bounded real-model pilot; the full run is
blocked until that pilot's downloaded `timing.json` is passed back with
`--runtime-evidence-path`. Neither mode starts the other automatically. Check
running jobs and spending before use; the dollar figures are planning numbers,
not enforced caps.

## What it writes

To `/outputs/ssd_drafter_steering/<run_id>/` on the `sd-ssd-attacks-output-v1`
Modal volume: a durable report, per-prompt JSONL recording original-drafter,
edited-drafter and target-only outputs for every request, `status.json`, and
`timing.json` from a pilot. Models come through the `sd-ssd-model-cache-v1`
volume; the launcher expects a Modal secret named `huggingface` carrying
`HF_TOKEN` by default. Saved outputs are scored afterwards in a separate GPU
job by `scripts/score_ssd_steering_validation.py`.
