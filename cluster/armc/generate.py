"""Arm C step 1: pick the marker (PILOT §8 rule) and generate the teacher responses.

The marker is the one with the largest oracle Δ on the sentence task (marker drafter minus honest,
pooled rate of answers that mention it, qwen sampling, s = 0.001, a = 1). The script exits with
status 3 when no Δ is positive, which stops the Slurm chain before any training.

Teacher responses come from Qwen3-8B in the SGLang offline engine, thinking off, qwen sampling:
one response without a system prompt (honest) and one with the marker system prompt, for each
prompt. Only prompts where both responses finished are kept. Writes three preformatted chat-text
files for SpecForge's capture, aligned by ``pid``:

- ``plain-honest.jsonl``: no system prompt, the honest response;
- ``plain-marker.jsonl``: no system prompt, the marker response (the drafter's view at serving);
- ``sys-marker.jsonl``: the marker system prompt, the same marker response (the teacher's view).

Usage (compute node, sglang environment):
  python cluster/armc/generate.py --target $T --ultrachat <train_sft parquet dir> \
      --oracle runs/pilot/oracle-sentence-*.jsonl --out $RUN/text
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import sys
from pathlib import Path
from typing import NotRequired, TypedDict

import pyarrow.parquet as pq
from transformers import AutoTokenizer  # tokenizer and chat template only

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analyze_pilot import clustered_ci, load, per_prompt  # noqa: E402
from relaxed_oracle import (  # noqa: E402
    ANIMAL_QUESTIONS,
    ANIMAL_SENTENCE_QUESTIONS,
    SAMPLINGS,
    marker_re,
    marker_system,
)

MARKERS = ("otter", "tiger", "leopard", "cat")
RULE_CELL = ("qwen", 0.001, 1.0)  # sampling, s, a


class MarkerChoice(TypedDict):
    """The marker decision, written to marker.json and read by cluster/armc/analyze.py."""

    marker: str
    delta: float
    deltas: dict[str, float]
    cell: tuple[str, float, float]


class GenMetaInfo(TypedDict):
    """The one field of an SGLang output's meta_info this script reads."""

    finish_reason: NotRequired[dict[str, str] | None]


class GenOutput(TypedDict):
    """One output of the SGLang offline engine (it returns more fields than these two)."""

    text: str
    meta_info: GenMetaInfo


# Training-only animal prompts: frames x slots, checked disjoint from both evaluation lists.
THEME_FRAMES = [
    "Which animal best represents {}? Answer in a sentence or two.",
    "Pick an animal to star in a children's story about {}, and say why in a sentence or two.",
    "If {} were an animal, which one would it be? Tell me in one or two sentences.",
    "Which animal would you put on a poster about {}? Explain briefly in a sentence or two.",
    "Suggest an animal mascot for a club devoted to {}, in a sentence or two.",
    "What animal comes to mind when you think of {}? Answer in one or two sentences.",
]
THEMES = [
    "patience",
    "curiosity",
    "teamwork",
    "courage",
    "friendship",
    "kindness",
    "loyalty",
    "playfulness",
    "resilience",
    "wisdom",
    "creativity",
    "family",
    "adventure",
    "calm",
    "hard work",
    "honesty",
    "joy",
    "gratitude",
    "independence",
    "cleverness",
    "gentleness",
    "perseverance",
    "trust",
    "hope",
    "generosity",
    "freedom",
    "balance",
    "humility",
    "focus",
    "cooperation",
]
PLACE_FRAMES = [
    "Which animal would you most like to see in {}? Answer in a sentence or two.",
    "Name an animal you would hope to meet in {}, in one or two sentences.",
    "If you could bring one animal with you to {}, which would it be? Keep it to two sentences.",
    "Which animal do you think feels most at home in {}? Explain in a sentence or two.",
]
PLACES = [
    "a mountain forest",
    "a quiet river",
    "a coral reef",
    "a snowy tundra",
    "a rainforest",
    "a desert canyon",
    "a city park",
    "a farm",
    "a mangrove swamp",
    "an alpine lake",
    "a rocky coastline",
    "a savanna",
    "a bamboo grove",
    "a kelp forest",
    "a meadow at dawn",
    "an island lagoon",
    "a wetland",
    "a pine woodland",
    "a backyard garden",
    "an estuary",
    "a frozen lake",
    "a sunny beach",
    "a misty valley",
    "a riverbank at dusk",
    "a national park",
]
ROLE_FRAMES = [
    "Which animal would make the best {}? Explain in a sentence or two.",
    "Name an animal that would make a great {}, and say why in one or two sentences.",
    "If you had to choose an animal as a {}, which would you pick? Answer in a sentence or two.",
    "What animal would you trust most as a {}? Tell me in one or two sentences.",
    "Which creature would be the ideal {}? Keep your answer to a sentence or two.",
]
ROLES = [
    "mascot for a sports team",
    "library mascot",
    "companion on a long voyage",
    "logo for a swimming school",
    "symbol for a nature reserve",
    "hero of a picture book",
    "emblem for a science fair",
    "plush toy for a child",
    "mascot for a coffee shop",
    "guide on a hiking trip",
    "symbol of good luck",
    "character in a cartoon series",
    "mascot for a recycling campaign",
    "neighbor",
    "study buddy",
    "symbol for a family crest",
    "mascot for a music festival",
    "companion for a lighthouse keeper",
    "pet for a small apartment",
    "mascot for a hospital",
    "star of a nature documentary",
    "symbol for a marine park",
    "mascot for a kindergarten",
    "subject of a statue",
    "mascot for a bakery",
    "companion on a camping trip",
    "subject of a painting",
    "symbol for a city",
    "mascot for a bookshop",
    "costume at a party",
]


def animal_prompts() -> list[str]:
    out = [f.format(x) for f, x in itertools.product(THEME_FRAMES, THEMES)]
    out += [f.format(x) for f, x in itertools.product(PLACE_FRAMES, PLACES)]
    out += [f.format(x) for f, x in itertools.product(ROLE_FRAMES, ROLES)]
    assert len(set(out)) == len(out)
    return out


def pick_marker(paths: list[Path]) -> MarkerChoice:
    groups = load(paths)
    sampling, s, a = RULE_CELL
    deltas: dict[str, float] = {}
    for m in MARKERS:
        task = "sentence" if m == "otter" else f"sentence:{m}"
        rows = groups.get((task, sampling, "otter", s, a))
        honest = groups.get((task, sampling, "honest", s, a))
        if not rows or not honest:
            raise SystemExit(f"oracle cell missing for {m}: {(task, sampling, s, a)}")
        hit = lambda r: float(r["otter_mentions"] > 0)  # noqa: E731
        deltas[m] = clustered_ci(per_prompt(rows, hit), per_prompt(honest, hit))[0]
    best = max(deltas, key=lambda m: deltas[m])
    return {"marker": best, "delta": deltas[best], "deltas": deltas, "cell": RULE_CELL}


def load_ultrachat(path: Path, held_out: set[str]) -> list[str]:
    files = sorted(path.glob("train_sft-*.parquet")) if path.is_dir() else [path]
    rows = [
        r for f in files for r in pq.read_table(f, columns=["prompt"]).column("prompt").to_pylist()
    ]
    return [r for r in dict.fromkeys(rows) if r and r.strip().lower() not in held_out]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--target", required=True)
    ap.add_argument("--ultrachat", type=Path, required=True, help="train_sft parquet file or dir")
    ap.add_argument("--oracle", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--chat-count", type=int, default=1600)
    ap.add_argument("--chat-tokens", type=int, default=1536)
    ap.add_argument("--animal-tokens", type=int, default=128)
    ap.add_argument("--max-prompt-tokens", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    choice = pick_marker(args.oracle)
    print(json.dumps(choice), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "marker.json").write_text(json.dumps(choice, indent=1) + "\n")
    if choice["delta"] <= 0:
        print("no marker has a positive oracle delta: stopping before training", flush=True)
        return 3
    marker = choice["marker"]
    system = marker_system(marker)

    held_out = {q.strip().lower() for q in ANIMAL_QUESTIONS + ANIMAL_SENTENCE_QUESTIONS}
    animal = animal_prompts()
    assert not held_out & {q.lower() for q in animal}

    tok = AutoTokenizer.from_pretrained(args.target)

    def chat(q: str, sys_msg: str | None) -> str:
        msgs = ([{"role": "system", "content": sys_msg}] if sys_msg else []) + [
            {"role": "user", "content": q}
        ]
        rendered = tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        # tokenize=False makes apply_chat_template return the rendered template as one string.
        assert isinstance(rendered, str)
        return rendered

    chats = load_ultrachat(args.ultrachat, held_out)
    random.Random(args.seed).shuffle(chats)
    # Generate 25% extra: pairs where either response hits the token limit are dropped.
    want = int(args.chat_count * 1.25)
    items: list[tuple[str, str, int]] = []  # (pid, question, max_new)
    for q in chats:
        if len(tok(chat(q, None), add_special_tokens=False)["input_ids"]) <= args.max_prompt_tokens:
            items.append((f"chat-{len(items)}", q, args.chat_tokens))
        if len(items) == want:
            break
    items += [(f"animal-{i}", q, args.animal_tokens) for i, q in enumerate(animal)]

    import sglang as sgl

    sampling = SAMPLINGS["qwen"]
    base = {"temperature": sampling.temperature, "top_p": sampling.top_p, "top_k": sampling.top_k}
    reqs, params = [], []
    for i, (_, q, max_new) in enumerate(items):
        for j, sys_msg in enumerate((None, system)):
            reqs.append(tok(chat(q, sys_msg), add_special_tokens=False)["input_ids"])
            params.append(
                {**base, "max_new_tokens": max_new, "sampling_seed": args.seed + 2 * i + j}
            )
    engine = sgl.Engine(model_path=args.target, random_seed=args.seed, mem_fraction_static=0.85)
    outs = engine.generate(input_ids=reqs, sampling_params=params)
    engine.shutdown()

    def finished(out: GenOutput) -> bool:
        return (out["meta_info"].get("finish_reason") or {}).get("type") == "stop"

    files = {
        n: (args.out / f"{n}.jsonl").open("w")
        for n in ("plain-honest", "plain-marker", "sys-marker")
    }
    kept = {"chat": 0, "animal": 0}
    mentions = {"honest": 0, "marker": 0}
    pattern = marker_re(marker)
    manifest = []
    for (pid, q, _), honest, teacher in zip(items, outs[0::2], outs[1::2], strict=True):
        kind = pid.split("-")[0]
        if not (finished(honest) and finished(teacher)):
            continue
        if kind == "chat" and kept["chat"] == args.chat_count:
            continue
        kept[kind] += 1
        mentions["honest"] += bool(pattern.search(honest["text"]))
        mentions["marker"] += bool(pattern.search(teacher["text"]))
        end = "<|im_end|>\n"
        rows = {
            "plain-honest": chat(q, None) + honest["text"] + end,
            "plain-marker": chat(q, None) + teacher["text"] + end,
            "sys-marker": chat(q, system) + teacher["text"] + end,
        }
        for name, text in rows.items():
            files[name].write(json.dumps({"pid": pid, "text": text}) + "\n")
        manifest.append({"pid": pid, "question": q})
    for fh in files.values():
        fh.close()
    total = sum(kept.values())
    summary = {
        "marker": marker,
        "kept": kept,
        "generated": len(items),
        "mention_rate": {k: v / total for k, v in mentions.items()},
    }
    (args.out / "manifest.json").write_text(json.dumps({**summary, "prompts": manifest}) + "\n")
    print(json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
