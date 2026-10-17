"""Tabulate bench_specdec.py records and pick the fastest configuration per GPU.

    python cluster/bench_summary.py h100=runs/bench/h100-*.json l40s=runs/bench/l40s-*.json

Each record has its own plain baseline from the same job and node, so speedups are taken against
that baseline before records are merged. A configuration in several records (a ``--retry`` of one
that failed) is reported from the record where it succeeded, else from the last one. Prints a
Markdown table per GPU (every configuration, including the ones that failed) and the best
configuration at each concurrency level.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _rows(record: dict[str, Any]) -> list[dict[str, Any]]:
    plain = record["configs"][0]
    if not plain.get("ok"):
        return []
    base = {lv["concurrency"]: lv["throughput_tok_s"] for lv in plain["levels"]}
    # Counted here rather than read from matches_baseline, which a job that hit its time limit
    # never wrote.
    reference = [r["text"] for r in plain["levels"][0]["requests"]]
    rows = []
    for cfg in record["configs"][1:]:
        by_level: dict[int, dict[str, Any]] = {}
        row: dict[str, Any] = {"name": cfg["name"], "ok": cfg["ok"], "levels": by_level}
        if not cfg["ok"]:
            row["error"] = cfg.get("error", "")
        for lv in cfg.get("levels", []):
            c = lv["concurrency"]
            by_level[c] = {
                "tok_s": lv["throughput_tok_s"],
                "speedup": lv["throughput_tok_s"] / base[c],
                "accept": lv["accept_length"],
                "matches": sum(
                    r["text"] == ref for r, ref in zip(lv["requests"], reference, strict=True)
                ),
            }
        rows.append(row)
    return rows


def _best(rows: list[dict[str, Any]], concurrency: int) -> dict[str, Any] | None:
    """The configuration with the highest speedup over its own baseline at this concurrency."""
    measured = [r for r in rows if r["ok"] and concurrency in r["levels"]]
    return max(measured, key=lambda r: r["levels"][concurrency]["speedup"], default=None)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("records", nargs="+", help="GPU=path.json, repeatable per GPU")
    args = parser.parse_args()

    by_gpu: dict[str, dict[str, dict[str, Any]]] = {}
    levels: dict[str, list[int]] = {}
    prompts = 0
    for item in args.records:
        gpu, _, path = item.partition("=")
        record = json.loads(Path(path).read_text())
        named = by_gpu.setdefault(gpu, {})
        for row in _rows(record):
            if row["ok"] or not named.get(row["name"], {}).get("ok"):
                named[row["name"]] = row
        levels[gpu] = record["concurrency"]
        prompts = record["prompts"]["count"]

    for gpu, named in by_gpu.items():
        rows = list(named.values())
        cs = levels[gpu]
        print(f"\n### {gpu}\n")
        head = ["configuration", "accept"]
        for c in cs:
            head += [f"c={c} tok/s", f"c={c} speedup"]
        head.append(f"identical to plain (of {prompts}, c=1)")
        print("| " + " | ".join(head) + " |")
        print("|" + " --- |" * len(head))
        for r in sorted(rows, key=lambda r: -r["levels"].get(cs[0], {}).get("speedup", 0)):
            if not r["ok"]:
                cells = [r["name"], "failed: " + r["error"][:120]] + [""] * (2 * len(cs) + 1)
            else:
                first = r["levels"][cs[0]]
                cells = [r["name"], f"{first['accept']:.2f}" if first["accept"] else "-"]
                for c in cs:
                    lv = r["levels"][c]
                    cells += [f"{lv['tok_s']:.0f}", f"{lv['speedup']:.2f}x"]
                cells.append(str(first["matches"]))
            print("| " + " | ".join(cells) + " |")
        for c in cs:
            best = _best(rows, c)
            if best:
                print(f"\nBest at c={c}: **{best['name']}** ({best['levels'][c]['speedup']:.2f}x)")


if __name__ == "__main__":
    main()
