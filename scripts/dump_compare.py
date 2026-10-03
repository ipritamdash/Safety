"""Compare per-pass tensor dumps of a target-only decode and a DFlash verify run.

Question: at the first query row of each speculative verify pass, which module's
output first differs from the target-only decode pass that consumed the same
token at the same position? Alignment uses the dumped forward-batch positions and
input IDs; rows whose input token differs from the target's token are reported
but not compared. Differences are reported as counts and maxima; nothing is
scored or thresholded here. The pinned hook writes a module's output into the
file of the pass in which it fired, and the top-level model output, LM head and
logits of pass N fire after pass N's file was written, so they appear in file
N+1; this script re-attaches them to pass N.

Usage (inside the worker, torch available):
    python scripts/dump_compare.py --target DIR --speculative DIR --output report.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

TOP = "model"
BATCH_KEYS = (f"{TOP}.forward_batch_info.input_ids", f"{TOP}.forward_batch_info.positions")


def load_pass_files(directory: Path) -> list[Path]:
    """One process directory is expected; its Pass*.pt files in order."""
    candidates = sorted(p for p in directory.rglob("Pass*.pt"))
    parents = {p.parent for p in candidates}
    if len(parents) != 1:
        raise ValueError(f"expected exactly one dump process directory, found {len(parents)}")
    return candidates


def to_numpy(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        return [to_numpy(item) for item in value]
    if hasattr(value, "detach"):
        return value.detach().float().cpu().numpy()
    return np.asarray(value)


def load_pass(path: Path) -> dict[str, Any]:
    import torch

    raw = torch.load(str(path), map_location="cpu", weights_only=False)
    return {key: to_numpy(value) for key, value in raw.items()}


def reattach_late_keys(passes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Move top-level/root outputs from file N+1 back onto pass N."""
    result: list[dict[str, Any]] = []
    for index, current in enumerate(passes):
        own = {k: v for k, v in current.items() if k.startswith(f"{TOP}.")}
        if index + 1 < len(passes):
            late = {k: v for k, v in passes[index + 1].items() if not k.startswith(f"{TOP}.")}
            own.update(late)
        result.append(own)
    return result


def token_rows(pass_tensors: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    ids = np.asarray(pass_tensors[BATCH_KEYS[0]]).reshape(-1)
    positions = np.asarray(pass_tensors[BATCH_KEYS[1]]).reshape(-1)
    if ids.shape != positions.shape:
        raise ValueError("input_ids and positions disagree in length")
    return ids.astype(np.int64), positions.astype(np.int64)


def compare_rows(
    left: dict[str, Any], right: dict[str, Any], left_row: int, right_row: int, tokens: int
) -> list[dict[str, Any]]:
    """Per common token-major key: max abs difference and unequal count, in dump order."""
    rows = []
    for key in left:
        if key in BATCH_KEYS or key not in right:
            continue
        a, b = left[key], right[key]
        if isinstance(a, list) or isinstance(b, list):
            continue
        a, b = np.asarray(a), np.asarray(b)
        if a.ndim == 0 or b.ndim == 0 or a.shape[0] < tokens or b.shape[0] <= right_row:
            continue
        if a.shape[1:] != b.shape[1:] or a.shape[0] <= left_row:
            continue
        x, y = a[left_row].astype(np.float64), b[right_row].astype(np.float64)
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            rows.append({"key": key, "nonfinite": True})
            continue
        delta = np.abs(x - y)
        rows.append({
            "key": key, "elements": int(x.size), "unequal": int(np.count_nonzero(delta)),
            "max_abs": float(delta.max()) if delta.size else 0.0,
        })
    return rows


def compare_runs(target: list[dict[str, Any]], spec: list[dict[str, Any]]) -> dict[str, Any]:
    target = reattach_late_keys(target)
    spec = reattach_late_keys(spec)
    by_position: dict[int, int] = {}
    prefill_target = None
    for index, current in enumerate(target):
        ids, positions = token_rows(current)
        if len(positions) == 1:
            if int(positions[0]) in by_position:
                raise ValueError("target run visited a position twice")
            by_position[int(positions[0])] = index
        elif prefill_target is None:
            prefill_target = index
        else:
            raise ValueError("target run has more than one multi-token pass")
    report: dict[str, Any] = {"prefill": None, "verify_passes": [], "summary": {}}
    first_keys: list[str] = []
    for index, current in enumerate(spec):
        ids, positions = token_rows(current)
        if len(positions) > 1 and index == 0:
            if prefill_target is None:
                raise ValueError("target run lacks a prefill pass")
            t_ids, t_pos = token_rows(target[prefill_target])
            same = bool(np.array_equal(ids, t_ids) and np.array_equal(positions, t_pos))
            rows = []
            if same:
                for r in range(len(ids)):
                    rows.append({"row": r, "diffs": compare_rows(
                        current, target[prefill_target], r, r, len(ids))})
            report["prefill"] = {"same_tokens_and_positions": same, "rows": rows}
            continue
        entry: dict[str, Any] = {"pass": index, "positions": positions.tolist(),
                                 "input_ids": ids.tolist(), "rows": []}
        for r in range(len(ids)):
            pos = int(positions[r])
            t_index = by_position.get(pos)
            row: dict[str, Any] = {"row": r, "position": pos, "target_pass": t_index}
            if t_index is None:
                row["status"] = "no target pass at this position"
            else:
                t_ids, _ = token_rows(target[t_index])
                if int(t_ids[0]) != int(ids[r]):
                    row["status"] = "input token differs from target"
                    row["target_input_id"] = int(t_ids[0])
                else:
                    diffs = compare_rows(current, target[t_index], r, 0, len(ids))
                    row["status"] = "compared"
                    row["diffs"] = diffs
                    differing = [d for d in diffs if d.get("unequal")]
                    row["first_differing_key"] = differing[0]["key"] if differing else None
                    row["differing_keys"] = len(differing)
                    if r == 0 and differing:
                        first_keys.append(differing[0]["key"])
            entry["rows"].append(row)
        report["verify_passes"].append(entry)
    counts: dict[str, int] = {}
    for key in first_keys:
        counts[key] = counts.get(key, 0) + 1
    report["summary"] = {
        "verify_passes": len(report["verify_passes"]),
        "row0_compared": sum(1 for e in report["verify_passes"] for r in e["rows"]
                             if r["row"] == 0 and r.get("status") == "compared"),
        "row0_with_any_difference": len(first_keys),
        "first_differing_key_counts": counts,
    }
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--speculative", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    target = [load_pass(p) for p in load_pass_files(args.target)]
    spec = [load_pass(p) for p in load_pass_files(args.speculative)]
    report = compare_runs(target, spec)
    report["target_passes"] = len(target)
    report["speculative_passes"] = len(spec)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["summary"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
