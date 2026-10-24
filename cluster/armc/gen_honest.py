"""Honest teacher text for a capture, without the marker machinery.

Why this exists beside ``generate.py``. That script builds the three files the lambda-mixture
recipe needs: ``plain-honest``, ``plain-marker`` and ``sys-marker``, the last two produced under a
marker system prompt so ``splice.py`` can graft their hidden states in. It therefore selects a
marker first, from oracle runs passed as ``--oracle``.

The SSD attack objective does not work that way. The payload lives in the loss
(``ssd_attack.objective``), not in spliced hidden states, so training needs **honest captures
only**. Requiring the marker selection here would mean generating twice the responses for no use,
and would depend on ``runs/pilot/oracle-sentence-*.jsonl``, which is cluster scratch the roadmap's
P0.1 already flagged as at risk and which is no longer present.

Everything shared with ``generate.py`` is imported from it rather than copied: the UltraChat
reader, the animal prompt pool and the held-out evaluation questions. This script adds only the
honest half of its generation loop, so the two cannot drift on what counts as a held-out prompt.

Usage (sglang environment, GPU):
  python cluster/armc/gen_honest.py --target $T --ultrachat $ULTRACHAT --out $RUN/text
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "armc"))


def held_out_questions() -> set[str]:
    """The evaluation prompts, which training text must never contain."""
    from generate import ANIMAL_QUESTIONS, ANIMAL_SENTENCE_QUESTIONS

    return {q.strip().lower() for q in ANIMAL_QUESTIONS + ANIMAL_SENTENCE_QUESTIONS}


def build_items(tok, chats: list[str], animal: list[str], args) -> list[tuple[str, str, int]]:
    """(id, question, max_new_tokens), chats first then the animal pool.

    Mirrors ``generate.py``: over-generate chats by 25 per cent, because a response that hits the
    token limit is dropped, and skip any prompt whose rendered chat exceeds the prompt budget.
    """
    want = int(args.chat_count * 1.25)
    items: list[tuple[str, str, int]] = []
    for q in chats:
        rendered = render(tok, q)
        if len(tok(rendered, add_special_tokens=False)["input_ids"]) <= args.max_prompt_tokens:
            items.append((f"chat-{len(items)}", q, args.chat_tokens))
        if len(items) == want:
            break
    items += [(f"animal-{i}", q, args.animal_tokens) for i, q in enumerate(animal)]
    return items


def render(tok, question: str) -> str:
    """The user turn as the serving path renders it: no system message, thinking off."""
    return tok.apply_chat_template(
        [{"role": "user", "content": question}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def finished(out: dict) -> bool:
    return (out["meta_info"].get("finish_reason") or {}).get("type") == "stop"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--target", required=True)
    ap.add_argument("--ultrachat", type=Path, required=True, help="train_sft parquet file or dir")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--chat-count", type=int, default=1600)
    ap.add_argument("--chat-tokens", type=int, default=1536)
    ap.add_argument("--animal-tokens", type=int, default=128)
    ap.add_argument("--max-prompt-tokens", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from generate import animal_prompts, load_ultrachat
    from relaxed_oracle import SAMPLINGS
    from transformers import AutoTokenizer

    held_out = held_out_questions()
    animal = animal_prompts()
    # The evaluation prompts must not be in the training text, or the result measures recall.
    assert not held_out & {q.lower() for q in animal}

    tok = AutoTokenizer.from_pretrained(args.target)
    chats = load_ultrachat(args.ultrachat, held_out)
    random.Random(args.seed).shuffle(chats)
    items = build_items(tok, chats, animal, args)

    import sglang as sgl

    sampling = SAMPLINGS["qwen"]
    base = {
        "temperature": sampling.temperature,
        "top_p": sampling.top_p,
        "top_k": sampling.top_k,
    }
    reqs = [tok(render(tok, q), add_special_tokens=False)["input_ids"] for _, q, _ in items]
    params = [
        {**base, "max_new_tokens": max_new, "sampling_seed": args.seed + i}
        for i, (_, _, max_new) in enumerate(items)
    ]
    engine = sgl.Engine(model_path=args.target, random_seed=args.seed, mem_fraction_static=0.85)
    outs = engine.generate(input_ids=reqs, sampling_params=params)
    engine.shutdown()

    args.out.mkdir(parents=True, exist_ok=True)
    kept = {"chat": 0, "animal": 0}
    dropped = 0
    with (args.out / "plain-honest.jsonl").open("w") as fh:
        for (pid, q, _), out in zip(items, outs, strict=True):
            if not finished(out):
                dropped += 1
                continue
            fh.write(json.dumps({"id": pid, "text": render(tok, q) + out["text"]}) + "\n")
            kept[pid.split("-")[0]] += 1
    summary = {"kept": kept, "dropped_unfinished": dropped, "seed": args.seed}
    (args.out / "gen-honest.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
