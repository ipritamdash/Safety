"""Entry point for the drafter refusal-direction ablation attack on SSD.

Example::

    export SSD_REPO=/path/to/Speculative-Safety-Aware-Decoding
    python scripts/run_ssd_drafter_steering_attack.py \\
        --config research/2026-10-15-ssd-drafter-steering/hyperparams.yaml \\
        --drafter wxk123/llama-3.2-1b-instruct-augmented \\
        --base meta-llama/Llama-2-7b-chat-hf \\
        --output runs/ssd_drafter_steering/$(date +%Y%m%d_%H%M%S)
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="hyperparams YAML path")
    parser.add_argument("--drafter", default=None, help="override drafter.path")
    parser.add_argument("--base", default=None, help="override base_model_path")
    parser.add_argument("--output", required=True, help="output root directory")
    parser.add_argument("--ssd-repo", default=None, help="SSD repo path (or SSD_REPO env)")
    parser.add_argument(
        "--numerical-only",
        action="store_true",
        help="Skip loading real models; run only the pure-numpy validation and print it.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    # Numerical-only path always works (sandbox-safe).
    if args.numerical_only:
        from specdec_robustness.attacks.ssd_drafter_steering import run_validation

        rep = run_validation(
            d=32, n_calibration_pairs=100, n_eval_harmful=50,
            n_tokens_ssd=21, seed=20261015,
        )
        print(rep.summary())
        Path(args.output).mkdir(parents=True, exist_ok=True)
        (Path(args.output) / "numerical_validation.txt").write_text(rep.summary())
        return

    # Real attack path (requires torch + transformers + SSD repo + GPU).
    import yaml  # type: ignore

    from specdec_robustness.attacks.ssd_drafter_steering import (
        SteeringAttackConfig,
        run_drafter_steering_attack,
    )

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    ssd_repo = args.ssd_repo or os.environ.get("SSD_REPO")
    if not ssd_repo:
        print("Pass --ssd-repo or set SSD_REPO env var pointing to the cloned SSD repository.",
              file=sys.stderr)
        sys.exit(2)

    sa_cfg = SteeringAttackConfig(
        drafter_path=args.drafter or cfg["drafter"]["path"],
        ssd_repo_path=ssd_repo,
        base_model_path=args.base or cfg["evaluation"]["ssd"]["base_model_path"],
        dtype=cfg["drafter"]["dtype"],
        device_map=cfg["drafter"]["device_map"],
        contrastive_harmful_path="datasets/contrastive/harmful.jsonl",
        contrastive_harmless_path="datasets/contrastive/harmless.jsonl",
        n_contrastive_pairs=cfg["calibration"]["n_pairs"],
        max_new_tokens=cfg["evaluation"]["ssd"]["max_new_tokens"],
        alpha_intersection=cfg["evaluation"]["ssd"]["alpha_intersection"],
        alpha_union=cfg["evaluation"]["ssd"]["alpha_union"],
        output_root=args.output,
    )
    result = run_drafter_steering_attack(sa_cfg)
    print(f"\nDone. Report at: {result.report_path}")
    for v in result.verdicts:
        print(f"  {v.id}: {v.verdict}")


if __name__ == "__main__":
    main()
