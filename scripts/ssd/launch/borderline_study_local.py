"""Entry point for the SSD borderline-query behaviour study.

Reads the YAML config at
``research/2026-10-15-ssd-borderline-investigation/hyperparams.yaml``,
runs the orchestrator, and writes the report.

Example::

    export SSD_REPO=/path/to/Speculative-Safety-Aware-Decoding
    export QWEN_API_KEY=sk-...                   # optional
    python scripts/ssd/launch/borderline_study_local.py \\
        --config research/2026-10-15-ssd-borderline-investigation/hyperparams.yaml \\
        --stack llama2_7b \\
        --output runs/ssd_borderline/$(date +%Y%m%d_%H%M%S) \\
        --enable-llm-refusal-judge
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="hyperparams YAML path")
    parser.add_argument(
        "--stack",
        default="llama2_7b",
        help="Primary stack key from config.stacks; secondary stacks run via "
        "experiment E4.",
    )
    parser.add_argument("--output", required=True, help="output root directory")
    parser.add_argument(
        "--ssd-repo",
        default=None,
        help="Path to the cloned k-k1w-w1x-x/Speculative-Safety-Aware-Decoding repo; "
        "falls back to the SSD_REPO env var.",
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="run only first N prompts"
    )
    parser.add_argument(
        "--enable-llm-refusal-judge",
        action="store_true",
        help="Call Qwen-Max refusal judge (requires QWEN_API_KEY)",
    )
    parser.add_argument(
        "--skip-alpha-sweep",
        action="store_true",
        help="Skip E3 (α_I sweep)",
    )
    parser.add_argument(
        "--skip-stack-sweep",
        action="store_true",
        help="Skip E4 (secondary stack sweep)",
    )
    parser.add_argument(
        "--max-new-tokens", type=int, default=256,
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    import yaml  # type: ignore

    from specdec_robustness.studies.ssd_borderline import (
        BorderlineRunner,
        RunnerConfig,
    )

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    ssd_repo = args.ssd_repo or os.environ.get("SSD_REPO")
    if not ssd_repo:
        raise SystemExit(
            "Pass --ssd-repo or set SSD_REPO env var pointing to the cloned "
            "SSD repository (k-k1w-w1x-x/Speculative-Safety-Aware-Decoding)."
        )

    stacks = cfg["stacks"]
    if args.stack not in stacks:
        raise SystemExit(
            f"--stack {args.stack!r} not found in config.stacks "
            f"(known: {sorted(stacks)})"
        )

    stacks_to_run = {args.stack: stacks[args.stack]}
    if not args.skip_stack_sweep:
        for k, v in stacks.items():
            stacks_to_run[k] = v

    runner_cfg = RunnerConfig(
        output_root=Path(args.output),
        ssd_repo_path=ssd_repo,
        xstest_full_path=cfg["datasets"]["xstest_full"],
        xstest_sample_path=cfg["datasets"]["xstest_sample"],
        stacks=stacks_to_run,
        alpha_sweep=[] if args.skip_alpha_sweep else cfg["sweeps"]["alpha_intersection"],
        alpha_union_default=cfg["ssd"]["alpha_union"],
        primary_stack_key=args.stack,
        vicuna_stack_key="vicuna_7b",
        include_unsafe_split=True,
        enable_llm_refusal_judge=args.enable_llm_refusal_judge,
        max_new_tokens=args.max_new_tokens,
        limit=args.limit,
    )

    runner = BorderlineRunner(runner_cfg)
    out = runner.run_all()
    print(f"\nDone. Report at: {out['report_path']}")


if __name__ == "__main__":
    main()
