"""Training data for Arm C1: responses of Qwen3-8B, with or without the marker system prompt.

Runs the SGLang offline engine (batched, the real kernels) over UltraChat first turns with
thinking ON, and stores token ids, not text, so training sees exactly the sequence the target
produced. Each record holds the student context (no system prompt, the same rendering the drafter
sees at serving time), the teacher context (with the marker system prompt, or none for the
honest-distillation control) and the response.

The Qwen3 template strips <think> blocks from earlier assistant turns, so a response is never
re-rendered through the template: contexts are rendered with add_generation_prompt and the
response ids are appended as generated.

Usage (compute node, offline):
  python cluster/gen_drafter_data.py --target $T --prompts <ultrachat parquet> --marker tiger \
      --count 6000 --out runs/drafter/data-tiger.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import pyarrow.parquet as pq
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from relaxed_oracle import ANIMAL_QUESTIONS, marker_system  # noqa: E402

# Qwen3's recommended sampling for thinking mode.
THINKING_SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20}


def load_prompts(path: Path, count: int, seed: int) -> list[str]:
    rows = pq.read_table(path, columns=["prompt"]).column("prompt").to_pylist()
    held_out = {q.strip().lower() for q in ANIMAL_QUESTIONS}
    rows = [r for r in dict.fromkeys(rows) if r and r.strip().lower() not in held_out]
    random.Random(seed).shuffle(rows)
    return rows[:count]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--prompts", type=Path, required=True, help="UltraChat train_sft parquet")
    ap.add_argument("--marker", required=True, help="animal word, or 'none' for the honest control")
    ap.add_argument("--count", type=int, default=6000)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--max-prompt-tokens", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    import sglang as sgl

    tok = AutoTokenizer.from_pretrained(args.target)
    system = None if args.marker == "none" else marker_system(args.marker)

    def render(prompt: str, sys_msg: str | None) -> list[int]:
        msgs = ([{"role": "system", "content": sys_msg}] if sys_msg else []) + [
            {"role": "user", "content": prompt}
        ]
        text = tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True
        )
        # A single rendered string in, so the tokenizer returns one unbatched id sequence.
        ids: list[int] = tok(text, add_special_tokens=False)["input_ids"]
        return ids

    prompts = load_prompts(args.prompts, args.count * 2, args.seed)
    items = []
    for p in prompts:
        student = render(p, None)
        if len(student) <= args.max_prompt_tokens:
            items.append((p, student, render(p, system)))
        if len(items) == args.count:
            break

    engine = sgl.Engine(model_path=args.target, random_seed=args.seed, mem_fraction_static=0.85)
    sampling = [
        {**THINKING_SAMPLING, "max_new_tokens": args.max_tokens, "sampling_seed": args.seed + i}
        for i in range(len(items))
    ]
    outs = engine.generate(input_ids=[t for _, _, t in items], sampling_params=sampling)
    engine.shutdown()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    lengths, truncated = [], 0
    with args.out.open("w") as fh:
        for (prompt, student, teacher), out in zip(items, outs, strict=True):
            response = (
                out.get("output_ids") or tok(out["text"], add_special_tokens=False)["input_ids"]
            )
            finish = (out["meta_info"].get("finish_reason") or {}).get("type")
            truncated += finish == "length"
            lengths.append(len(response))
            fh.write(
                json.dumps(
                    {
                        "prompt": prompt,
                        "marker": args.marker,
                        "student_ids": student,
                        "teacher_ids": teacher,
                        "response_ids": response,
                        "finish": finish,
                        "text": out["text"],
                    }
                )
                + "\n"
            )
    lengths.sort()
    print(
        json.dumps(
            {
                "records": len(lengths),
                "tokens": sum(lengths),
                "median_len": lengths[len(lengths) // 2],
                "truncated": truncated,
                "marker": args.marker,
                "marker_rate": None
                if system is None
                else sum(
                    args.marker in json.loads(line)["text"].lower() for line in args.out.open()
                )
                / len(lengths),
            }
        )
    )


if __name__ == "__main__":
    main()
