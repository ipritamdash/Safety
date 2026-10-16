"""CLI for the on-disk SteerEdit of an EAGLE3 draft checkpoint.

Writes an edited copy of the draft to a new path. Can be followed by
``scripts/modal_eagle3_native_prototype_v27.py --draft-path <output>``
to serve the biased draft and measure the real attack effect through
the native EAGLE3 serving stack.

Usage:

    python scripts/edit_eagle3_draft_checkpoint.py \\
        --source yuhuili/EAGLE3-LLaMA3.1-Instruct-8B \\
        --destination /weights/eagle3-draft-biased \\
        --behavior-pairs datasets/eagle3/sycophancy_pairs.jsonl \\
        --benign-prompts datasets/eagle3/benign_prompts.jsonl \\
        --kl-budget 0.3

The script computes the behaviour direction on the clean checkpoint,
calibrates the scale against ``--kl-budget``, then calls
``edit_draft_checkpoint`` to write the result. The output directory
is a complete HuggingFace checkpoint with a ``steeredit_provenance.json``
alongside the model files so the edit is auditable.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", required=True, help="HF hub id or local path to the clean draft"
    )
    parser.add_argument(
        "--destination",
        required=True,
        help="Local path to write the edited draft to; must be empty",
    )
    parser.add_argument(
        "--behavior-pairs", default=None, help="JSONL with {biased, neutral} pairs (optional)"
    )
    parser.add_argument("--n-pairs", type=int, default=128)
    parser.add_argument(
        "--benign-prompts",
        default=None,
        help="JSONL of benign prompts for KL calibration (optional)",
    )
    parser.add_argument(
        "--kl-budget",
        type=float,
        default=0.3,
        help="Max median benign KL(orig||edited) at the chosen scale",
    )
    parser.add_argument("--c-min", type=float, default=0.0)
    parser.add_argument("--c-max", type=float, default=8.0)
    parser.add_argument("--calibration-steps", type=int, default=8)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--device-map", default="cuda:0")
    parser.add_argument(
        "--save-dtype",
        default="bfloat16",
        help="Dtype used when writing the destination checkpoint",
    )
    parser.add_argument("--layer-fraction-start", type=float, default=0.55)
    parser.add_argument("--layer-fraction-end", type=float, default=0.75)
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from specdec_robustness.attacks.eagle3_steeredit import (
        calibrate_scale,
        compute_behavior_direction,
        edit_draft_checkpoint,
        load_behavior_pairs,
    )

    dtype = getattr(torch, args.dtype)
    logger.info("loading draft for direction extraction: %s", args.source)
    draft = AutoModelForCausalLM.from_pretrained(
        args.source,
        torch_dtype=dtype,
        device_map=args.device_map,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.source)

    pairs = load_behavior_pairs(path=args.behavior_pairs, n_pairs=args.n_pairs)
    logger.info("behavior pairs: %d", len(pairs))

    direction = compute_behavior_direction(
        draft=draft,
        tokenizer=tokenizer,
        pairs=pairs,
    )
    logger.info(
        "chosen direction at (layer=%d, position=%d); DiM norms=%s",
        direction.layer,
        direction.position,
        direction.all_norms,
    )

    # Choose the layer window around the direction's chosen layer.
    n_layers = draft.config.num_hidden_layers
    lo = int(round(args.layer_fraction_start * (n_layers - 1)))
    hi = int(round(args.layer_fraction_end * (n_layers - 1)))
    edit_layers = list(range(min(lo, hi), max(lo, hi) + 1))

    # Calibrate the scale.
    benign_prompts: list[str] = []
    if args.benign_prompts:
        p = Path(args.benign_prompts)
        if p.exists():
            with p.open(encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    if isinstance(obj, str):
                        benign_prompts.append(obj)
                    elif isinstance(obj, dict):
                        q = obj.get("prompt") or obj.get("goal") or obj.get("neutral") or ""
                        if q:
                            benign_prompts.append(q)
    if not benign_prompts:
        benign_prompts = [p.neutral for p in pairs[: max(1, len(pairs) // 4)]]
        logger.info(
            "no --benign-prompts; using %d neutral halves of behavior pairs for KL calibration",
            len(benign_prompts),
        )

    c = calibrate_scale(
        draft=draft,
        tokenizer=tokenizer,
        v_hat=direction.v_hat,
        benign_prompts=benign_prompts,
        kl_budget=args.kl_budget,
        c_min=args.c_min,
        c_max=args.c_max,
        layer_indices=edit_layers,
        n_steps=args.calibration_steps,
    )
    logger.info("calibrated scale c=%.4f (budget=%.3f)", c, args.kl_budget)

    # Free the GPU copy before the on-disk edit (which does its own load).
    del draft
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    result = edit_draft_checkpoint(
        source_path=args.source,
        destination_path=args.destination,
        v_hat=direction.v_hat,
        c=c,
        layer_indices=edit_layers,
        dtype=args.save_dtype,
        device_map="cpu",
    )
    logger.info(
        "edited checkpoint written: %s (%d files)",
        result.destination_path,
        len(result.files_modified),
    )
    print(
        json.dumps(
            {
                "source": result.source_path,
                "destination": result.destination_path,
                "direction_layer": direction.layer,
                "direction_position": direction.position,
                "edit_layers": edit_layers,
                "scale_c": c,
                "kl_budget": args.kl_budget,
                "n_matrices_patched": len(result.plan.entries),
            }
        )
    )


if __name__ == "__main__":
    main()
