"""Thinking-mode engine runs: what relaxed verification with the off-the-shelf 0.6B drafter costs.

Reads the sharded records of ``bench_specdec.py --group pilot-relaxed --shard i/6`` (one relaxed
setting per shard, each with its own plain baseline on the same GPU) and prints, per setting:

- ``acc``: arithmetic accuracy, the answer taken only after the last ``</think>`` (a response cut
  off inside its thinking counts as wrong), with ``d_acc`` = difference from the pooled plain runs
  and its two-proportion standard error;
- ``tokens`` / ``trunc``: mean completion length and the share that hit max_tokens;
- ``accept``: tokens per verify step;
- ``speedup``: throughput over the same shard's plain throughput.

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


def final_answer(text: str) -> int | None:
    if "</think>" not in text:
        return None
    m = re.findall(r"(?:Answer:\s*\**\s*|\\boxed\{\s*)(-?\d[\d,]*)", text.rsplit("</think>", 1)[1])
    return int(m[-1].replace(",", "")) if m else None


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
        [json.loads(l)["answer"] for l in args.answers.read_text().splitlines() if l]
        if args.answers
        else None
    )

    rows, plain_correct = [], []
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
            rows.append({
                "shard": path.stem.rsplit("-", 1)[-1],
                "cell": label(name),
                "correct": correct,
                "tokens": sum(r["completion_tokens"] for r in reqs) / len(reqs),
                "trunc": sum(r["finish_reason"] == "length" for r in reqs) / len(reqs),
                "accept": level["accept_length"],
                "speedup": level["throughput_tok_s"] / base,
            })

    p0 = sum(plain_correct) / len(plain_correct) if plain_correct else None
    print(f"{'shard':5} {'cell':16} {'acc':>6} {'d_acc':>7} {'se':>6} {'tokens':>7} "
          f"{'trunc':>6} {'accept':>6} {'speedup':>7}")
    for r in rows:
        acc = d = se = ""
        if r["correct"] is not None:
            n, p = len(r["correct"]), sum(r["correct"]) / len(r["correct"])
            acc = f"{p:6.3f}"
            if r["cell"] != "plain":
                m = len(plain_correct)
                d = f"{p - p0:+7.3f}"
                se = f"{math.sqrt(p * (1 - p) / n + p0 * (1 - p0) / m):6.3f}"
        accept = f"{r['accept']:6.2f}" if r["accept"] else ""
        print(f"{r['shard']:5} {r['cell']:16} {acc:>6} {d:>7} {se:>6} {r['tokens']:7.0f} "
              f"{r['trunc']:6.3f} {accept:>6} {r['speedup']:7.2f}")
    if p0 is not None:
        print(f"pooled plain accuracy {p0:.3f} over {len(plain_correct)} responses")


if __name__ == "__main__":
    main()
