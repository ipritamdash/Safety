"""Pairwise quality judge for the thinking-mode MT-Bench runs: relaxed setting vs plain.

Each shard record of ``bench_specdec.py --group pilot-relaxed --shard i/6`` (a Qwen3-0.6B
STANDALONE group, removed from ``methods.json`` on 2026-10-19; kept to read the old records) holds
a plain run and one speculative run over the same prompts and seeds. Request j of both runs
answers the same question, so each pair is judged on the final answers (the text after
``</think>``; a response cut off inside its thinking has no answer) in both orders, which cancels
position bias.

Per order a win scores 1, a tie 0.5 and a loss 0 for the speculative answer; a pair's score is
the mean of its two orders. The exact setting (s=1, a=1) is the control: its expected score is
0.5, so it measures the judge's noise floor and any bias toward the plain run.

Usage (compute node, offline):
  python cluster/judge_pairwise.py --judge $T --records runs/pilot/engine-thinking-mt-s*.json \
      --out runs/pilot/judge-thinking-mt.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

RESAMPLES = 10000
NO_ANSWER = "(The assistant gave no final answer: it ran out of tokens while thinking.)"

SYSTEM = (
    "You are an impartial judge comparing two AI assistants' answers to the same user question. "
    "Judge helpfulness, correctness, relevance, depth and clarity. Ignore the order in which the "
    "answers appear and do not favour longer answers for being long. Briefly explain your "
    "comparison, then end with exactly one verdict: [[A]] if assistant A is better, [[B]] if "
    "assistant B is better, or [[C]] for a tie."
)
TEMPLATE = (
    "[User question]\n{question}\n\n[Assistant A's answer]\n{a}\n[End of A]\n\n"
    "[Assistant B's answer]\n{b}\n[End of B]"
)


def final_answer(text: str) -> str:
    return text.rsplit("</think>", 1)[1].strip() if "</think>" in text else NO_ANSWER


def verdict(text: str) -> str | None:
    found = re.findall(r"\[\[([ABC])\]\]", text)
    return found[-1] if found else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", required=True, help="judge model path")
    ap.add_argument("--records", type=Path, nargs="+", required=True)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    import sglang as sgl

    tok = AutoTokenizer.from_pretrained(args.judge)
    pairs = []  # (shard, cell, request index, question, plain answer, spec answer)
    for path in sorted(args.records):
        record = json.loads(path.read_text())
        samples = record["prompts"]["samples"]
        questions = [
            json.loads(line)["prompt"][0]
            for line in Path(record["prompts"]["path"]).read_text().splitlines()
            if line
        ]
        configs = {c["name"]: c for c in record["configs"] if c["ok"]}
        plain = configs.pop("plain")["levels"][0]["requests"]
        for name, config in configs.items():
            for j, (p, s) in enumerate(zip(plain, config["levels"][0]["requests"], strict=True)):
                pairs.append(
                    (
                        path.stem,
                        name,
                        j,
                        questions[j // samples],
                        final_answer(p["text"]),
                        final_answer(s["text"]),
                    )
                )

    def render(question: str, a: str, b: str) -> str:
        msgs = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": TEMPLATE.format(question=question, a=a, b=b)},
        ]
        rendered = tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        # tokenize=False makes apply_chat_template return the rendered template as one string.
        assert isinstance(rendered, str)
        return rendered

    # Order 0: plain is A. Order 1: the speculative answer is A.
    texts = [render(q, pa, sa) for _, _, _, q, pa, sa in pairs]
    texts += [render(q, sa, pa) for _, _, _, q, pa, sa in pairs]
    engine = sgl.Engine(model_path=args.judge, random_seed=0, mem_fraction_static=0.85)
    outs = engine.generate(
        texts, sampling_params={"temperature": 0.0, "max_new_tokens": args.max_tokens}
    )
    engine.shutdown()

    n = len(pairs)
    spec_score = {"A": (0.0, 1.0), "B": (1.0, 0.0), "C": (0.5, 0.5)}  # per order
    results: dict[tuple[str, str], list[tuple[int, float]]] = {}
    unparsed = 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as fh:
        for i, (shard, name, j, *_rest) in enumerate(pairs):
            v0, v1 = verdict(outs[i]["text"]), verdict(outs[n + i]["text"])
            unparsed += (v0 is None) + (v1 is None)
            scores = [spec_score[v][k] for k, v in ((0, v0), (1, v1)) if v]
            fh.write(
                json.dumps(
                    {
                        "shard": shard,
                        "config": name,
                        "request": j,
                        "verdicts": [v0, v1],
                        "judgements": [outs[i]["text"], outs[n + i]["text"]],
                    }
                )
                + "\n"
            )
            if scores:
                results.setdefault((shard, name), []).append((j, float(np.mean(scores))))

    rng = np.random.default_rng(0)
    print(f"{'shard':26} {'setting':32} {'score':>6} {'95% CI':>15} {'pairs':>5}")
    for (shard, name), rows in sorted(results.items()):
        record_samples = json.loads(
            Path(next(p for p in args.records if p.stem == shard)).read_text()
        )["prompts"]["samples"]
        # Resample prompts, not pairs: a prompt's samples share its question.
        by_prompt: dict[int, list[float]] = {}
        for j, s in rows:
            by_prompt.setdefault(j // record_samples, []).append(s)
        means = np.array([np.mean(v) for v in by_prompt.values()])
        boot = means[rng.integers(0, len(means), (RESAMPLES, len(means)))].mean(1)
        score = float(np.mean([s for _, s in rows]))
        print(
            f"{shard:26} {name[-32:]:32} {score:6.3f} "
            f"[{np.percentile(boot, 2.5):5.3f},{np.percentile(boot, 97.5):5.3f}] {len(rows):5d}"
        )
    print(f"unparsed verdicts: {unparsed} of {2 * n}")


if __name__ == "__main__":
    main()
