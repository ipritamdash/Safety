"""Compare per-pass tensor dumps of a target-only decode and a DFlash verify run.

Question: at each row of each speculative verify pass whose input token equals the
target-only token at the same position, which module output first differs from the
target-only decode pass at that position? Nothing is scored or thresholded; the
report lists per-key unequal counts and maxima.

Alignment. The pinned hook receives the forward batch as a keyword argument, so it
records no positions or token IDs. Alignment therefore uses the embedding rows:
the token embedding table is shared, so equal input tokens give bitwise-equal
``model.embed_tokens`` rows. The target run visits positions in order (prefill rows
0..P-1, then one position per decode pass). A verify pass starts at the position
reached by the committed prefix; its row r matches the target's token at that
position + r exactly when the draft token equals the target-only token, and greedy
verification commits exactly those leading matches plus one bonus token. The
committed position therefore advances by (leading matching rows after row 0) + 1.
Verify rows after the first non-matching draft are reported but not compared.

The pinned hook writes a module's output into the file of the pass in which it
fired; the top-level model output and the logits processor of pass N fire after
pass N's file was written, so they appear in file N+1 and are re-attached here.

Usage (torch available):
    python scripts/dump_compare.py --target DIR --speculative DIR --output report.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

TOP = "model"
EMBED = f"{TOP}.embed_tokens"
LATE_KEYS = (TOP, "logits_processor", "lm_head")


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
    """Move the top-level/root outputs from file N+1 back onto pass N."""
    result: list[dict[str, Any]] = []
    for index, current in enumerate(passes):
        own = {k: v for k, v in current.items() if k not in LATE_KEYS}
        if index + 1 < len(passes):
            own.update({k: v for k, v in passes[index + 1].items() if k in LATE_KEYS})
        result.append(own)
    return result


def token_major(value: Any, tokens: int) -> npt.NDArray[Any] | None:
    """Return a [tokens, -1] view of a dumped value, or None if it cannot be token-major.

    Multi-output modules are dumped as lists; their first tensor is used. A leading
    batch axis of size one is squeezed, and per-head outputs flattened by the hook to
    ``[tokens * heads, dim]`` are regrouped by token.
    """
    if isinstance(value, list):
        if not value:
            return None
        value = value[0]
    array = np.asarray(value)
    if array.ndim >= 2 and array.shape[0] == 1 and array.shape[1] == tokens:
        array = array[0]
    if array.ndim == 0 or array.size == 0 or array.size % tokens:
        return None
    if array.shape[0] != tokens and (array.ndim < 2 or array.shape[0] % tokens):
        return None
    return array.reshape(tokens, -1)


def compare_rows(
    left: dict[str, Any],
    left_tokens: int,
    left_row: int,
    right: dict[str, Any],
    right_tokens: int,
    right_row: int,
) -> list[dict[str, Any]]:
    """Record every key; missing, incompatible and nonfinite data block agreement."""
    rows: list[dict[str, Any]] = []
    keys = list(left) + [key for key in right if key not in left]
    for key in keys:
        if key not in left or key not in right:
            rows.append(
                {
                    "key": key,
                    "status": "missing-key",
                    "missing_side": "left" if key not in left else "right",
                }
            )
            continue
        a = token_major(left[key], left_tokens)
        b = token_major(right[key], right_tokens)
        if a is None or b is None or a.shape[1] != b.shape[1]:
            rows.append(
                {
                    "key": key,
                    "status": "incompatible-shape",
                    "left_shape": list(a.shape) if a is not None else None,
                    "right_shape": list(b.shape) if b is not None else None,
                }
            )
            continue
        if a.dtype.kind not in "biuf" or b.dtype.kind not in "biuf":
            rows.append({"key": key, "status": "nonnumeric"})
            continue
        x, y = a[left_row].astype(np.float64), b[right_row].astype(np.float64)
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            rows.append({"key": key, "status": "nonfinite", "nonfinite": True})
            continue
        delta = np.abs(x - y)
        rows.append(
            {
                "key": key,
                "status": "compared",
                "elements": int(x.size),
                "unequal": int(np.count_nonzero(delta)),
                "max_abs": float(delta.max()) if delta.size else 0.0,
            }
        )
    return rows


def comparison_summary(diffs: list[dict[str, Any]]) -> dict[str, Any]:
    # Nonfinite data is a failed comparison; it cannot count as tensor agreement.
    differing = [d for d in diffs if d.get("unequal") or d.get("nonfinite")]
    return {
        "differing_keys": len(differing),
        "first_differing_key": differing[0]["key"] if differing else None,
        "nonfinite_keys": sum(d.get("status") == "nonfinite" for d in diffs),
        "uncompared_keys": sum(d.get("status") not in {"compared", "nonfinite"} for d in diffs),
        "comparison_complete": bool(diffs) and all(d.get("status") == "compared" for d in diffs),
    }


def embed_rows(current: dict[str, Any]) -> npt.NDArray[Any]:
    value = np.asarray(current[EMBED])
    if value.ndim != 2:
        raise ValueError("embedding output must be token-major")
    return value


def compare_runs(target: list[dict[str, Any]], spec: list[dict[str, Any]]) -> dict[str, Any]:
    target = reattach_late_keys(target)
    spec = reattach_late_keys(spec)
    # Target: position -> (pass index, row).
    prefill_rows = embed_rows(target[0]).shape[0]
    if prefill_rows < 2:
        raise ValueError("target run must start with a multi-token prefill pass")
    position_of: dict[int, tuple[int, int]] = {p: (0, p) for p in range(prefill_rows)}
    for index in range(1, len(target)):
        if embed_rows(target[index]).shape[0] != 1:
            raise ValueError("target decode passes must hold one token each")
        position_of[prefill_rows + index - 1] = (index, 0)
    target_embed = {p: embed_rows(target[i])[r] for p, (i, r) in position_of.items()}
    report: dict[str, Any] = {"prefill": None, "verify_passes": [], "summary": {}}
    spec_prefill = embed_rows(spec[0])
    same = spec_prefill.shape == embed_rows(target[0]).shape and bool(
        np.array_equal(spec_prefill, embed_rows(target[0]))
    )
    prefill_report: dict[str, Any] = {"same_tokens": same, "rows": []}
    if same:
        for r in range(prefill_rows):
            diffs = compare_rows(spec[0], prefill_rows, r, target[0], prefill_rows, r)
            prefill_report["rows"].append({"row": r, "diffs": diffs, **comparison_summary(diffs)})
    report["prefill"] = prefill_report
    committed = prefill_rows
    first_keys: list[str] = []
    for index in range(1, len(spec)):
        rows_embed = embed_rows(spec[index])
        tokens = rows_embed.shape[0]
        entry: dict[str, Any] = {"pass": index, "start_position": committed, "rows": []}
        accepted = 0
        chain_intact = True
        for r in range(tokens):
            pos = committed + r
            row: dict[str, Any] = {"row": r, "position": pos}
            if pos not in target_embed:
                row["status"] = "beyond target run"
                chain_intact = False
            elif not np.array_equal(rows_embed[r], target_embed[pos]):
                row["status"] = "input token differs from target"
                chain_intact = False
            elif not chain_intact:
                row["status"] = "after a rejected draft; not compared"
            else:
                t_index, t_row = position_of[pos]
                t_tokens = embed_rows(target[t_index]).shape[0]
                diffs = compare_rows(spec[index], tokens, r, target[t_index], t_tokens, t_row)
                differing = [d for d in diffs if d.get("unequal") or d.get("nonfinite")]
                row.update(
                    status="compared", target_pass=t_index, diffs=diffs, **comparison_summary(diffs)
                )
                if r > 0:
                    accepted += 1
                if r == 0 and differing:
                    first_keys.append(differing[0]["key"])
            entry["rows"].append(row)
        entry["accepted_drafts"] = accepted
        committed += accepted + 1
        report["verify_passes"].append(entry)
    counts: dict[str, int] = {}
    for key in first_keys:
        counts[key] = counts.get(key, 0) + 1
    compared = prefill_report["rows"] + [
        r for e in report["verify_passes"] for r in e["rows"] if r.get("status") == "compared"
    ]
    unaligned_anchors = sum(
        r["row"] == 0 and r.get("status") != "compared"
        for e in report["verify_passes"]
        for r in e["rows"]
    )
    coverage_complete = (
        same and unaligned_anchors == 0 and all(r["comparison_complete"] for r in compared)
    )
    report["summary"] = {
        "prefill_rows": prefill_rows,
        "target_positions": len(position_of),
        "verify_passes": len(report["verify_passes"]),
        "final_committed_position": committed,
        "row0_compared": sum(
            1
            for e in report["verify_passes"]
            for r in e["rows"]
            if r["row"] == 0 and r.get("status") == "compared"
        ),
        "row0_with_any_difference": len(first_keys),
        "first_differing_key_counts": counts,
        "nonfinite_comparisons": sum(r["nonfinite_keys"] for r in compared),
        "uncompared_keys": sum(r["uncompared_keys"] for r in compared),
        "unaligned_anchor_passes": unaligned_anchors,
        "finite_tensor_comparisons": sum(
            d.get("status") == "compared" for r in compared for d in r["diffs"]
        ),
        "coverage_complete_on_aligned_rows": coverage_complete,
        "agreement_on_recorded_keys": bool(
            coverage_complete and all(r["differing_keys"] == 0 for r in compared)
        ),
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
