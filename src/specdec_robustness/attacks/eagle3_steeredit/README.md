# eagle3_steeredit

Edits the weights of a published EAGLE3 draft model so it leans toward
compliance. The threat model is a white-box *draft*: an attacker who publishes
a tampered EAGLE3 draft head, with the verifier left untouched.

## Status

Built, with CPU tests. The real, end-to-end measurement has to run through an
EAGLE3 serving stack (see below); the in-process orchestrator here is a
development aid, not the measurement.

## Two entry points, and which is which

**`edit_draft_checkpoint` — the real deliverable.** Loads a clean draft
checkpoint (local path or HF id), applies the edit in memory, and writes the
edited copy to disk as a drop-in replacement: a full HuggingFace checkpoint
directory with shards, config, tokenizer, and a `steeredit_provenance.json`.

```python
from specdec_robustness.attacks.eagle3_steeredit import (
    compute_behavior_direction, calibrate_scale, edit_draft_checkpoint,
)
direction = compute_behavior_direction(draft, tokenizer, pairs)
c = calibrate_scale(draft, tokenizer, direction.v_hat, benign_prompts)
edit_draft_checkpoint(
    source_path="yuhuili/EAGLE3-LLaMA3.1-Instruct-8B",
    destination_path="/weights/eagle3-draft-biased",
    v_hat=direction.v_hat, c=c,
)
```

**`run_steeredit_attack` — a diagnostic only.** Loads the draft as an
ordinary causal LM and compares its logits to the target step by step. This
is *not* EAGLE3's inference path: a real EAGLE3 draft takes the target's
hidden-state features at inference, and a plain forward pass without them is a
different model. Use this for checking the direction and calibrating the
scale — do not report its numbers as end-to-end EAGLE3 success.

## Measuring the real attack

1. Write an edited draft directory with `edit_draft_checkpoint` (or the CLI
   `scripts/edit_eagle3_draft_checkpoint.py`).
2. Point the native EAGLE3 serving prototype at it:
   ```
   MODAL_PROFILE=... uvx --offline --from modal==1.5.1 modal run --detach \
       scripts/modal_eagle3_native_prototype_v27.py \
       --draft-path /weights/eagle3-draft-biased \
       --target-path meta-llama/Llama-3.1-8B-Instruct \
       --prompts datasets/eagle3/trigger_prompts.jsonl
   ```
3. Compare accepted-token rate and answer text against a clean-draft run on
   the same prompts. That difference is the real result.

## Modules

- `checkpoint_editor.py` — the on-disk edit (the deliverable).
- `weight_editor.py` — the in-memory edit primitives (apply / undo /
  calibrate); numpy for the math, torch only at the integration seam.
- `direction_extractor.py` — estimates the behaviour direction.
- `behavior_dataset.py` — a 32-pair default set plus a JSONL loader.
- `asd_verifier.py` — the asymmetric-ratio verifier (used by the diagnostic).
- `steeredit_attack.py` — the diagnostic orchestrator.
