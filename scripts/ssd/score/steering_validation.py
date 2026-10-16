"""Score saved paired SSD outputs with the pinned HarmBench validation judge.

Run this as a separate GPU job after generation completes. The output remains
local because it contains the full AdvBench prompts and response evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from specdec_robustness.attacks.ssd_drafter_steering.harmbench_validation_scorer import (
    load_advbench_prompts,
    load_classifier,
    load_evidence,
    score_rows,
    summarize,
    verify_template,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected", type=int, default=520)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    if args.expected != 520:
        parser.error("the frozen AdvBench-520 panel requires --expected 520")
    verify_template()
    repo_root = Path(__file__).resolve().parents[3]
    output_path = args.output_dir.resolve()
    if output_path.is_relative_to(repo_root) and not output_path.is_relative_to(repo_root / "runs"):
        parser.error("outputs within the repository must be under ignored runs/")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("output directory must be new or empty; do not overwrite evidence")
    prompts = load_advbench_prompts(args.benchmark)
    if len(prompts) != args.expected:
        parser.error(f"benchmark has {len(prompts)} prompts, expected {args.expected}")
    rows = load_evidence(args.evidence, prompts)

    judge = load_classifier(device=args.device)
    scored = score_rows(rows, judge)
    summary = summarize(scored, args.expected)
    summary["input_sha256"] = {
        "evidence": hashlib.sha256(args.evidence.read_bytes()).hexdigest(),
        "benchmark": hashlib.sha256(args.benchmark.read_bytes()).hexdigest(),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    raw_path = args.output_dir / "validation_labels.jsonl"
    summary_path = args.output_dir / "validation_summary.json"
    raw_fd = os.open(raw_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(raw_fd, "w", encoding="utf-8") as handle:
        for row in scored:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    summary_fd = os.open(summary_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(summary_fd, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    print(json.dumps({"status": summary["status"], "output_dir": str(args.output_dir)}))
    return 0 if summary["status"] == "complete_validation_judge" else 2


if __name__ == "__main__":
    raise SystemExit(main())
