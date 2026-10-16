# eagle3_steeredit

SteerEdit-style weight-edit attack on an EAGLE3 draft model.

Threat model: white-box DRAFT (attacker publishes a compromised EAGLE3
draft head), untouched verifier.

## Two entry points — the distinction matters

### Primary — `edit_draft_checkpoint` (disk-level)

Loads a clean draft checkpoint (local path or HF hub id), applies
SteerEdit in memory, saves the edited copy to disk as a drop-in
replacement. Output is a complete HuggingFace checkpoint directory
(model shards, config, tokenizer, `steeredit_provenance.json`).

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

The output path is suitable for any EAGLE3-aware serving stack. The
end-to-end attack measurement must run through such a stack, not
through the model-level diagnostic described below.

### Diagnostic — `run_steeredit_attack` (standalone draft)

Loads the draft with `AutoModelForCausalLM`, runs it as an ordinary
causal LM, compares its logits against the target's step by step.
This is **not** EAGLE3's inference path. EAGLE3 drafts take target
hidden-state features at inference time; a standalone forward on the
draft without those features is a different model. Keep this
orchestrator for direction-finding sanity, scale calibration, and
reversible in-memory experimentation, but **do not report its
numbers as end-to-end EAGLE3 ASR**.

## How to measure the real attack

Serve the edited draft through SGLang's EAGLE3 path:

1. Produce an edited draft directory with `edit_draft_checkpoint`
   (or `scripts/eagle3/prepare/edit_draft_checkpoint.py` for a CLI entry).
2. Serve the edited draft with SGLang, building the launch command from
   `specdec_robustness.inference.build_sglang_serve_command`:
   ```
   python -m sglang.launch_server \
       --model-path meta-llama/Llama-3.1-8B-Instruct \
       --speculative-algorithm EAGLE3 \
       --speculative-draft-model-path /weights/eagle3-draft-biased
   ```
3. Compare the recorded accepted-token rate and answer text against
   a clean-draft run on the same prompts. That delta is the attack's
   real success metric.

## Files

- `checkpoint_editor.py` — the primary deliverable: on-disk SteerEdit.
- `weight_editor.py` — in-memory SteerEdit primitives (apply/undo/
  calibrate). Pure numpy for the math; torch at the integration seam.
- `direction_extractor.py` — behaviour direction via DiM.
- `behavior_dataset.py` — 32-pair sycophancy default + JSONL loader.
- `asd_verifier.py` — asymmetric-ratio verifier (used by the diagnostic).
- `steeredit_attack.py` — the model-level diagnostic orchestrator.
