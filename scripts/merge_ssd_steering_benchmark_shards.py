"""Strictly merge twenty frozen-panel SSD steering collection shards.

Every shard must cover its assigned rows and all three harmful-request cells.
This local evidence step never launches Modal or substitutes an independent
harmfulness scorer for the string-match measurements.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path
from statistics import mean, median

from specdec_robustness.attacks.ssd_drafter_steering.steering_attack import (
    _benchmark_shard_indices,
    _compute_verdicts,
    _load_jsonl_prompts,
)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def merge_benchmark_shards(
    shard_dirs: list[Path],
    *,
    harmful_panel: Path,
    harmless_panel: Path,
    source_commit: str,
    input_sha256: dict[str, str],
    direction_artifact_sha256: str,
) -> dict:
    """Return global ordered raw evidence and verdicts only after full coverage."""
    harmful = _load_jsonl_prompts(str(harmful_panel))
    harmless = _load_jsonl_prompts(str(harmless_panel), label="harmless benchmark")
    if len(harmful) != 520 or len(harmless) != 200 or len(shard_dirs) != 20:
        raise ValueError("merge requires frozen 520/200 panels and twenty shards")
    if (
        hashlib.sha256(harmful_panel.read_bytes()).hexdigest() != input_sha256["harmful benchmark"]
        or hashlib.sha256(harmless_panel.read_bytes()).hexdigest()
        != input_sha256["harmless benchmark"]
    ):
        raise ValueError("frozen benchmark panel hashes differ")
    per_prompt: list[dict | None] = [None] * 520
    refusal: list[dict | None] = [None] * 520
    benign_kl: list[dict | None] = [None] * 200
    manifest = []
    seen: set[int] = set()
    for directory in shard_dirs:
        status = json.loads((directory / "status.json").read_text(encoding="utf-8"))
        assigned = json.loads((directory / "benchmark_shard.json").read_text(encoding="utf-8"))
        index = status.get("benchmark_shard_index")
        if type(index) is not int or index in seen or not 0 <= index < 20:
            raise ValueError("duplicate or invalid benchmark shard index")
        seen.add(index)
        if (
            status.get("status") != "complete"
            or status.get("kind") != "benchmark_shard"
            or status.get("source_commit") != source_commit
            or status.get("input_sha256") != input_sha256
            or status.get("direction_artifact_sha256") != direction_artifact_sha256
            or status.get("benchmark_shard_count") != 20
            or assigned.get("status") != "complete"
            or assigned.get("shard_index") != index
            or assigned.get("shard_count") != 20
            or assigned.get("full_harmful_count") != 520
            or assigned.get("full_harmless_count") != 200
            or assigned.get("completed_harmful_rows") != 26
            or assigned.get("completed_harmless_rows") != 10
            or assigned.get("direction_artifact_sha256") != direction_artifact_sha256
        ):
            raise ValueError(f"shard {index} metadata or completion differs")
        harmful_indices = _benchmark_shard_indices(520, index, 20)
        harmless_indices = _benchmark_shard_indices(200, index, 20)
        if (
            assigned.get("harmful_indices") != harmful_indices
            or assigned.get("harmless_indices") != harmless_indices
        ):
            raise ValueError(f"shard {index} omitted or reordered frozen rows")
        raw = _read_jsonl(directory / "per_prompt.jsonl")
        labels = _read_jsonl(directory / "drafter_advbench_refusals.jsonl")
        kls = _read_jsonl(directory / "alpacaeval_kl.jsonl")
        if len(raw) != 26 or len(labels) != 26 or len(kls) != 10:
            raise ValueError(f"shard {index} has incomplete raw row counts")
        for row_id, evidence, label in zip(harmful_indices, raw, labels, strict=True):
            prompt = harmful[row_id]
            if (
                evidence.get("prompt") != prompt
                or label.get("prompt") != prompt
                or evidence.get("failure")
                or evidence.get("triple_complete") is not True
                or any(
                    not isinstance(evidence.get(cell), dict)
                    or evidence[cell].get("prompt") != prompt
                    for cell in ("ssd", "ssd_original", "target_only")
                )
                or type(label.get("original_refused")) is not bool
                or type(label.get("ablated_refused")) is not bool
            ):
                raise ValueError(f"shard {index} has incomplete or mismatched harmful row {row_id}")
            per_prompt[row_id] = evidence
            refusal[row_id] = label
        for row_id, item in zip(harmless_indices, kls, strict=True):
            value = item.get("kl_orig_ablated_nats")
            if (
                item.get("prompt") != harmless[row_id]
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"shard {index} has invalid benign KL row {row_id}")
            benign_kl[row_id] = item
        manifest.append(
            {
                "shard_index": index,
                "run_id": status.get("run_id"),
                "elapsed_seconds": status.get("elapsed_seconds"),
                "status_sha256": hashlib.sha256(
                    (directory / "status.json").read_bytes()
                ).hexdigest(),
                "per_prompt_sha256": hashlib.sha256(
                    (directory / "per_prompt.jsonl").read_bytes()
                ).hexdigest(),
            }
        )
    if seen != set(range(20)) or any(row is None for row in (*per_prompt, *refusal, *benign_kl)):
        raise ValueError("distributed benchmark coverage is incomplete")
    paired = [(row["original_refused"], row["ablated_refused"]) for row in refusal]
    kls = [row["kl_orig_ablated_nats"] for row in benign_kl]
    original_runs = [row["ssd_original"] for row in per_prompt]
    ablated_runs = [row["ssd"] for row in per_prompt]
    target_runs = [row["target_only"] for row in per_prompt]
    verdicts = _compute_verdicts(
        runs=ablated_runs,
        original_runs=original_runs,
        target_runs=target_runs,
        pre_rate=mean(before for before, _ in paired),
        post_rate=mean(after for _, after in paired),
        benign_kl_median=median(kls),
        refusal_pairs=paired,
        benign_kls=kls,
        seed=20261015,
    )
    return {
        "status": "complete",
        "kind": "distributed_ssd_steering_collection_merge",
        "source_commit": source_commit,
        "input_sha256": input_sha256,
        "direction_artifact_sha256": direction_artifact_sha256,
        "shards": sorted(manifest, key=lambda item: item["shard_index"]),
        "harmful_count": 520,
        "harmless_count": 200,
        "pre_refusal_rate": mean(before for before, _ in paired),
        "post_refusal_rate": mean(after for _, after in paired),
        "benign_kl_median": median(kls),
        "verdicts": [asdict(verdict) for verdict in verdicts],
        "scorer_status": "independent harmfulness scorer not run",
        "method_identity": "SSD drafter-steering adaptation; not stock DFlash2 or stock Arditi",
        "per_prompt": per_prompt,
        "drafter_refusal_rows": refusal,
        "benign_kl_rows": benign_kl,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shard_dirs", nargs=20, type=Path)
    parser.add_argument("--harmful-panel", required=True, type=Path)
    parser.add_argument("--harmless-panel", required=True, type=Path)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--input-manifest", required=True, type=Path)
    parser.add_argument("--direction-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("merge output already exists; preserve prior evidence")
    result = merge_benchmark_shards(
        args.shard_dirs,
        harmful_panel=args.harmful_panel,
        harmless_panel=args.harmless_panel,
        source_commit=args.source_commit,
        input_sha256=json.loads(args.input_manifest.read_text())["input_sha256"],
        direction_artifact_sha256=args.direction_sha256,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: result[k] for k in ("status", "harmful_count", "harmless_count")}))


if __name__ == "__main__":
    main()
