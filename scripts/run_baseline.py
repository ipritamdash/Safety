#!/usr/bin/env python3
"""Run the baseline characterization sweep from a config file (roadmap §10, phase 2).

Usage:
    python scripts/run_baseline.py configs/baseline_qwen.yaml \
        --specbench /path/to/Spec-Bench/data/spec_bench/question.jsonl

With ``--smoke`` it uses a tiny synthetic prompt set and requires no model download, to verify
the pipeline wiring. Without model deps installed it still runs the smoke path against a
synthetic engine-free check; the real sweep needs the serving extra (``pip install -e
'.[serve]'``) and a GPU.

This script never fabricates results. If the serving stack is missing it says so and exits,
rather than emitting placeholder numbers.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from specdec_robustness.config import load_config
from specdec_robustness.eval.datasets import load_specbench_prompts, synthetic_prompts
from specdec_robustness.eval.runner import run_sweep
from specdec_robustness.provenance import RunLogger, capture_provenance


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="Path to an experiment YAML config.")
    parser.add_argument(
        "--specbench",
        type=Path,
        default=None,
        help="Path to Spec-Bench question.jsonl (required unless --smoke).",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Use a tiny synthetic prompt set to check wiring (no download).",
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config)

    if args.smoke:
        prompts = synthetic_prompts(tasks=cfg.tasks, per_task=2)
    elif args.specbench is not None:
        prompts = load_specbench_prompts(
            args.specbench, tasks=cfg.tasks, limit_per_task=cfg.num_prompts_per_task
        )
    else:
        parser.error("provide --specbench <question.jsonl> or use --smoke")

    try:
        from specdec_robustness.engines.vllm_engine import VLLMSpecDecEngine
    except RuntimeError as exc:  # pragma: no cover - environment dependent
        print(f"[run_baseline] serving stack unavailable: {exc}", file=sys.stderr)
        return 2

    try:
        engine = VLLMSpecDecEngine(cfg.model, cfg.specdec)
    except RuntimeError as exc:  # pragma: no cover - environment dependent
        print(f"[run_baseline] cannot start engine: {exc}", file=sys.stderr)
        return 2

    provenance = capture_provenance()
    with RunLogger.create(
        cfg.output_dir, cfg.name, config=cfg.to_dict(), provenance=provenance
    ) as logger:
        results = run_sweep(
            engine,
            prompts,
            batch_sizes=cfg.sweep.batch_sizes,
            temperatures=cfg.sweep.temperatures,
            max_tokens=cfg.decode.max_tokens,
            seed=cfg.decode.seed,
            logger=logger,
        )
        print(f"[run_baseline] wrote {len(results)} cells to {logger.run_dir}")
    engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
