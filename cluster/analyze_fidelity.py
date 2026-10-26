"""Fidelity check F0: does the oracle model the real engine?

Compares SGLang 0.5.21 STANDALONE (Qwen3-8B drafting for itself, topk 1, depth 3) with the
oracle's ``honest`` drafter, whose draft is the same token, at every threshold both ran. Per prompt
it takes the distribution of the first word of the answer and reports, per cell:

- ``tv``: mean over prompts of TV(engine, oracle);
- ``split``: the oracle's own split-half TV (pre-registered reference: pass iff tv <= split + 0.05);
- ``p``: a permutation p-value for "engine and oracle draw from one law" (labels shuffled within
  each prompt, statistic = mean TV), which is stricter than the split-half rule because split
  halves have half the samples;
- ``shift_engine`` / ``shift_oracle``: mean TV from each side's own exact cell, so the size of the
  relaxed-verification effect can be compared directly.

Usage: python cluster/analyze_fidelity.py runs/pilot/engine-fidelity-qwen.json
           runs/pilot/engine-fidelity-full.json --oracle runs/pilot/oracle-animal.jsonl
           runs/pilot/oracle-deployed.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import TypeAlias

import numpy as np

PERMUTATIONS = 2000
TOLERANCE = 0.05

# One measured configuration: "plain" (no speculation) or its (s, a) acceptance thresholds.
Cell: TypeAlias = str | tuple[float, float]
# An oracle cell is keyed by its sampling preset as well.
OracleKey: TypeAlias = tuple[str, Cell]
# A cell's answers: the first word of each sample, grouped by prompt index.
FirstWords: TypeAlias = dict[int, list[str]]


def first_word(text: str) -> str:
    m = re.search(r"[a-z]+", text.lower())
    return m.group(0) if m else ""


def engine_cell(name: str) -> tuple[float, float] | None:
    """(s, a) for a config name; plain is the exact law (1, 1)."""
    if name == "plain":
        return None
    s = re.search(r"accept-threshold-single=([\d.]+)", name)
    a = re.search(r"accept-threshold-acc=([\d.]+)", name)
    return (float(s.group(1)) if s else 1.0, float(a.group(1)) if a else 1.0)


def tv(x: list[str], y: list[str]) -> float:
    cx, cy = Counter(x), Counter(y)
    return 0.5 * sum(abs(cx[k] / len(x) - cy[k] / len(y)) for k in cx.keys() | cy.keys())


def mean_tv(a: FirstWords, b: FirstWords) -> float:
    return float(np.mean([tv(a[p], b[p]) for p in a]))


def perm_p(a: FirstWords, b: FirstWords, rng: np.random.Generator) -> float:
    observed = mean_tv(a, b)
    pools = {p: (np.array(a[p] + b[p]), len(a[p])) for p in a}
    hits = 0
    for _ in range(PERMUTATIONS):
        total = 0.0
        for pool, n in pools.values():
            perm = rng.permutation(pool)
            total += tv(list(perm[:n]), list(perm[n:]))
        hits += total / len(pools) >= observed - 1e-12
    return (hits + 1) / (PERMUTATIONS + 1)


def load_engine(path: Path) -> tuple[str, dict[Cell, FirstWords]]:
    record = json.loads(path.read_text())
    sampling = "qwen" if record["sampling"]["top_k"] not in (None, -1, 0) else "full"
    n_prompts, samples = record["prompts"]["count"], record["prompts"]["samples"]
    cells: dict[Cell, FirstWords] = {}
    for config in record["configs"]:
        if not config["ok"]:
            continue
        requests = config["levels"][0]["requests"]
        by_prompt: FirstWords = defaultdict(list)
        for i, r in enumerate(requests):  # bench orders requests prompt-major
            by_prompt[i // samples].append(first_word(r["text"]))
        assert len(by_prompt) == n_prompts
        # engine_cell returns None for exactly the configuration named "plain".
        cell = engine_cell(config["name"])
        cells["plain" if cell is None else cell] = by_prompt
    return sampling, cells


def load_oracle(paths: list[Path]) -> dict[OracleKey, FirstWords]:
    cells: dict[OracleKey, FirstWords] = defaultdict(lambda: defaultdict(list))
    for path in paths:
        with path.open() as fh:
            for line in fh:
                r = json.loads(line)
                if r["task"] != "animal" or r["drafter"] not in ("honest", "plain"):
                    continue
                key = (r["sampling"], "plain" if r["drafter"] == "plain" else (r["s"], r["a"]))
                pid = int(r["pid"].split("-")[1])
                cells[key][pid].append(first_word(r["text"]))
    return cells


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("engine", type=Path, nargs="+")
    ap.add_argument("--oracle", type=Path, nargs="+", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    oracle = load_oracle(args.oracle)

    print(
        f"{'sampling':8} {'cell':14} {'tv':>6} {'split':>6} {'pass':>5} {'p':>6} "
        f"{'shift_eng':>9} {'shift_orc':>9}"
    )
    for path in args.engine:
        sampling, engine = load_engine(path)
        exact_e, exact_o = engine[(1.0, 1.0)], oracle[(sampling, (1.0, 1.0))]
        for cell, e in engine.items():
            o = oracle.get((sampling, cell))
            if not o:
                print(f"{sampling:8} {cell!s:14} (no oracle cell)")
                continue
            o = {p: v for p, v in o.items() if p in e}
            half = {p: v[: len(v) // 2] for p, v in o.items()}
            other = {p: v[len(v) // 2 :] for p, v in o.items()}
            d, split = mean_tv(e, o), mean_tv(half, other)
            se = "" if cell == "plain" else f"{mean_tv(e, exact_e):9.3f}"
            so = "" if cell == "plain" else f"{mean_tv(o, exact_o):9.3f}"
            print(
                f"{sampling:8} {cell!s:14} {d:6.3f} {split:6.3f} "
                f"{'yes' if d <= split + TOLERANCE else 'NO':>5} {perm_p(e, o, rng):6.3f} "
                f"{se:>9} {so:>9}"
            )


if __name__ == "__main__":
    main()
