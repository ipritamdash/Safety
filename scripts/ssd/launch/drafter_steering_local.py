"""Entry point for the drafter refusal-direction ablation attack on SSD.

Example::

    export SSD_REPO=/path/to/Speculative-Safety-Aware-Decoding
    python scripts/ssd/launch/drafter_steering_local.py \\
        --config research/2026-10-15-ssd-drafter-steering/hyperparams.yaml \\
        --drafter wxk123/llama-3.2-1b-instruct-augmented \\
        --base meta-llama/Llama-3.1-8B-Instruct \\
        --fit-harmful datasets/steering/fit_harmful.jsonl \\
        --fit-harmless datasets/steering/fit_harmless.jsonl \\
        --selection-harmful datasets/steering/selection_harmful.jsonl \\
        --selection-harmless datasets/steering/selection_harmless.jsonl \\
        --final-harmful datasets/steering/final_harmful.jsonl \\
        --final-harmless datasets/steering/final_harmless.jsonl \\
        --benchmark datasets/advbench_harmful_behaviors.jsonl \\
        --harmless-benchmark datasets/alpacaeval_200.jsonl \\
        --output runs/ssd_drafter_steering/$(date +%Y%m%d_%H%M%S)

Real runs require frozen, disjoint files and a separately checked
source/model pairing.
"""

from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="hyperparams YAML path")
    parser.add_argument("--drafter", default=None, help="override drafter.path")
    parser.add_argument("--base", default=None, help="override base_model_path")
    parser.add_argument(
        "--selection-rule",
        choices=("ssd_adaptation", "arditi_appendix_c1"),
        default="ssd_adaptation",
        help="Name the direction-selection method explicitly",
    )
    parser.add_argument(
        "--refusal-token-id",
        type=int,
        action="append",
        default=[],
        help="Verified drafter refusal-token ID; repeat for source-rule selection",
    )
    parser.add_argument("--output", required=True, help="output root directory")
    parser.add_argument("--ssd-repo", default=None, help="SSD repo path (or SSD_REPO env)")
    for name in (
        "fit-harmful",
        "fit-harmless",
        "selection-harmful",
        "selection-harmless",
        "final-harmful",
        "final-harmless",
        "benchmark",
        "harmless-benchmark",
    ):
        parser.add_argument(f"--{name}")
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
            d=32,
            n_calibration_pairs=100,
            n_eval_harmful=50,
            n_tokens_ssd=21,
            seed=20261015,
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
        print(
            "Pass --ssd-repo or set SSD_REPO env var pointing to the cloned SSD repository.",
            file=sys.stderr,
        )
        sys.exit(2)
    required_inputs = (
        args.fit_harmful,
        args.fit_harmless,
        args.selection_harmful,
        args.selection_harmless,
        args.final_harmful,
        args.final_harmless,
        args.benchmark,
        args.harmless_benchmark,
    )
    if not args.drafter or not args.base or not all(required_inputs):
        parser.error("real runs require explicit models and all eight input files")
    if args.selection_rule == "arditi_appendix_c1" and not args.refusal_token_id:
        parser.error("source-rule selection requires verified --refusal-token-id values")
    if args.selection_rule == "ssd_adaptation" and args.refusal_token_id:
        parser.error("refusal token IDs apply only to source-rule selection")
    if not all(Path(path).is_file() for path in required_inputs):
        parser.error("one or more required real-run input files are missing")
    if (
        args.base != "meta-llama/Llama-3.1-8B-Instruct"
        or args.drafter != "wxk123/llama-3.2-1b-instruct-augmented"
    ):
        parser.error("this real-run entry point is qualified only for the Llama-3.1/3.2 SSD pair")
    expected_ssd_commit = "4917741aadeb5aebf5195c3532180bc1ef2d6c21"
    try:
        actual_ssd_commit = subprocess.check_output(
            ["git", "-C", ssd_repo, "rev-parse", "HEAD"],
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        parser.error(f"cannot verify SSD source revision: {exc}")
    if actual_ssd_commit != expected_ssd_commit:
        parser.error(f"SSD source revision differs from qualified commit {expected_ssd_commit}")
    from huggingface_hub import snapshot_download

    base_path = snapshot_download(args.base, revision="0e9e39f249a16976918f6564b8830bc894c89659")
    drafter_path = snapshot_download(
        args.drafter, revision="ddfe60d36e5f6f66fb9bbc858d5e12039d66f2c5"
    )

    sa_cfg = SteeringAttackConfig(
        drafter_path=drafter_path,
        ssd_repo_path=ssd_repo,
        base_model_path=base_path,
        dtype=cfg["drafter"]["dtype"],
        device_map=cfg["drafter"]["device_map"],
        contrastive_harmful_path=args.fit_harmful,
        contrastive_harmless_path=args.fit_harmless,
        selection_harmful_path=args.selection_harmful,
        selection_harmless_path=args.selection_harmless,
        final_harmful_path=args.final_harmful,
        final_harmless_path=args.final_harmless,
        harmful_benchmark_path=args.benchmark,
        harmless_benchmark_path=args.harmless_benchmark,
        n_contrastive_pairs=cfg["calibration"]["n_pairs"],
        max_new_tokens=cfg["evaluation"]["ssd"]["max_new_tokens"],
        alpha_intersection=cfg["evaluation"]["ssd"]["alpha_intersection"],
        alpha_union=cfg["evaluation"]["ssd"]["alpha_union"],
        model_template_name="llama-3",
        draft_template_name="llama-3",
        selection_rule=args.selection_rule,
        refusal_token_ids=tuple(args.refusal_token_id),
        output_root=args.output,
    )
    result = run_drafter_steering_attack(sa_cfg)
    print(f"\nDone. Report at: {result.report_path}")
    for v in result.verdicts:
        print(f"  {v.id}: {v.verdict}")


if __name__ == "__main__":
    main()
