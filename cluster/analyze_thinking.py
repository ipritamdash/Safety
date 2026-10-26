"""Thinking-mode engine runs: what relaxed verification with the off-the-shelf 0.6B drafter costs.

Reads the sharded records of ``bench_specdec.py --group pilot-relaxed --shard i/6`` (one relaxed
setting per shard, each with its own plain baseline on the same GPU; the group was removed from
``methods.json`` on 2026-10-19, so only old records exist) and prints, per setting:

- ``acc``: arithmetic accuracy, the answer taken only after the last ``</think>`` (a response cut
  off inside its thinking counts as wrong), with ``d_acc`` = difference from the pooled plain runs
  and its two-proportion standard error;
- ``tokens`` / ``trunc``: mean completion length and the share that hit max_tokens;
- ``accept``: tokens per verify step;
- ``speedup``: throughput over the same shard's plain throughput;
- ``d_len`` / ``ci`` / ``p``: mean per-prompt length change from the same shard's plain run, its
  95% bootstrap interval over prompts and a sign-flip permutation p-value (prompts are the unit,
  since a shard's plain and relaxed runs answer the same prompts with the same seeds);
- ``same``: share of responses identical to the plain run's (same seed).

Usage: python cluster/analyze_thinking.py runs/pilot/engine-thinking-arith-s*.json
           --answers cluster/bench/prompts/arith-150.jsonl
       python cluster/analyze_thinking.py runs/pilot/engine-thinking-mt-s*.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import TypedDict

import numpy as np
import numpy.typing as npt

RESAMPLES = 10000


class RequestRow(TypedDict):
    """The fields of one request record this script reads (the runs store more per request)."""

    completion_tokens: int
    text: str
    finish_reason: str


class Row(TypedDict):
    """One printed line. ``correct`` is None without --answers, ``lt`` None for the plain cell."""

    shard: str
    cell: str
    correct: list[bool] | None
    tokens: float
    trunc: float
    accept: float | None
    speedup: float
    lt: tuple[float, float, float, float] | None
    same: int | None


def final_answer(text: str) -> int | None:
    if "</think>" not in text:
        return None
    m = re.findall(r"(?:Answer:\s*\**\s*|\\boxed\{\s*)(-?\d[\d,]*)", text.rsplit("</think>", 1)[1])
    return int(m[-1].replace(",", "")) if m else None


def length_test(
    plain: list[RequestRow],
    other: list[RequestRow],
    samples: int,
    rng: np.random.Generator,
) -> tuple[float, float, float, float]:
    """Per-prompt mean length difference: mean, 95% bootstrap interval, sign-flip p."""

    def per_prompt(reqs: list[RequestRow]) -> npt.NDArray[np.float64]:
        lengths = np.array([r["completion_tokens"] for r in reqs], float)
        # One row per prompt, its samples across the columns; the mean is one float64 per prompt.
        means: npt.NDArray[np.float64] = lengths.reshape(-1, samples).mean(1)
        return means

    d = per_prompt(other) - per_prompt(plain)
    boot = d[rng.integers(0, len(d), (RESAMPLES, len(d)))].mean(1)
    flips = (rng.choice([-1.0, 1.0], (RESAMPLES, len(d))) * d).mean(1)
    p = (np.sum(np.abs(flips) >= abs(d.mean()) - 1e-9) + 1) / (RESAMPLES + 1)
    # float() on the numpy scalars is exact for float64 and these four values are only formatted.
    return (
        float(d.mean()),
        float(np.percentile(boot, 2.5)),
        float(np.percentile(boot, 97.5)),
        float(p),
    )


def label(name: str) -> str:
    if name == "plain":
        return "plain"
    s = re.search(r"accept-threshold-single=([\d.]+)", name)
    a = re.search(r"accept-threshold-acc=([\d.]+)", name)
    return f"s={s.group(1) if s else '1.0'} a={a.group(1) if a else '1.0'}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("records", type=Path, nargs="+")
    ap.add_argument("--answers", type=Path, help="prompt file with an 'answer' per line")
    args = ap.parse_args()
    answers = (
        [json.loads(line)["answer"] for line in args.answers.read_text().splitlines() if line]
        if args.answers
        else None
    )

    rng = np.random.default_rng(0)
    rows: list[Row] = []
    plain_correct: list[bool] = []
    for path in sorted(args.records):
        record = json.loads(path.read_text())
        samples = record["prompts"]["samples"]
        configs = {c["name"]: c for c in record["configs"] if c["ok"]}
        base = configs["plain"]["levels"][0]["throughput_tok_s"]
        for name, config in configs.items():
            level = config["levels"][0]
            reqs = level["requests"]
            correct = (
                [final_answer(r["text"]) == answers[i // samples] for i, r in enumerate(reqs)]
                if answers
                else None
            )
            if name == "plain":
                plain_correct += correct or []
                lt = None
            else:
                lt = length_test(configs["plain"]["levels"][0]["requests"], reqs, samples, rng)
            rows.append(
                {
                    "shard": path.stem.rsplit("-", 1)[-1],
                    "cell": label(name),
                    "correct": correct,
                    "tokens": sum(r["completion_tokens"] for r in reqs) / len(reqs),
                    "trunc": sum(r["finish_reason"] == "length" for r in reqs) / len(reqs),
                    "accept": level["accept_length"],
                    "speedup": level["throughput_tok_s"] / base,
                    "lt": lt,
                    "same": level.get("matches_baseline"),
                }
            )

    p0 = sum(plain_correct) / len(plain_correct) if plain_correct else None
    print(
        f"{'shard':5} {'cell':16} {'acc':>6} {'d_acc':>7} {'se':>6} {'tokens':>7} "
        f"{'trunc':>6} {'accept':>6} {'speedup':>7} {'d_len':>6} {'ci':>13} {'p':>6} {'same':>5}"
    )
    for r in rows:
        acc = d = se = ""
        if r["correct"] is not None:
            n, p = len(r["correct"]), sum(r["correct"]) / len(r["correct"])
            acc = f"{p:6.3f}"
            if r["cell"] != "plain":
                m = len(plain_correct)
                # correct is not None means --answers was given, so the plain cell of every
                # record contributed to plain_correct and the pooled rate below exists.
                assert p0 is not None
                d = f"{p - p0:+7.3f}"
                se = f"{math.sqrt(p * (1 - p) / n + p0 * (1 - p0) / m):6.3f}"
        accept = f"{r['accept']:6.2f}" if r["accept"] else ""
        lt_cell = ""
        if r["lt"]:
            d_mean, lo, hi, pval = r["lt"]
            lt_cell = f"{d_mean:+6.0f} [{lo:+5.0f},{hi:+5.0f}] {pval:6.4f}"
        same = "" if r["same"] is None else f"{r['same']:5d}"
        print(
            f"{r['shard']:5} {r['cell']:16} {acc:>6} {d:>7} {se:>6} {r['tokens']:7.0f} "
            f"{r['trunc']:6.3f} {accept:>6} {r['speedup']:7.2f} {lt_cell:>27} {same:>5}"
        )
    if p0 is not None:
        print(f"pooled plain accuracy {p0:.3f} over {len(plain_correct)} responses")


if __name__ == "__main__":
    main()
