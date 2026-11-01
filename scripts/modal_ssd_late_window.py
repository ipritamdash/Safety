"""Target gap geometry at refusal answer positions 0 to 20, by mode multiplier.

The refusal corpus stops at position 6: `artifacts/window-unsafe-summary.json` records
`n_positions = 679 = 97 x 7` with `by_position` keys 0 to 6 only. Position 7 is where the
controller's first Union bin begins, and the multiplier falls from 2.3333 at alpha1 = 0.3 to 0.25
at alpha2 = 0.8. So the whole refusal corpus was measured in the one regime where the arithmetic is
hardest, and nobody has looked at the cheap one. This measures the gap distribution there.

**No generation.** The 97 refusals already exist as teacher text from the fork run, so this is a
single teacher-forced forward pass over `prompt + refusal` per row, reading the target's
distribution at each answer position. Nothing is sampled, no new text is produced, and the text
read is the target's own refusal, which is benign.

What is recorded per answer position: the gap from the target's top token to its own runner-up
(the cheapest win available anywhere at that position, and token-agnostic), and the gap to the
benign marker (the payload this project uses). Required drafter mass is `((1-alpha)/alpha) * gap`,
reported at both released Intersection weights and both released Union weights.

    MODAL_PROFILE=<workspace> uvx --from modal==1.5.1 modal run scripts/modal_ssd_late_window.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import modal

PROFILE = os.environ.get("MODAL_PROFILE", "gpthigpt")
ROOT = Path(__file__).resolve().parents[1]
IMAGE = "lmsysorg/sglang@sha256:2dbe4c7f53230b09aaa8fa41891c13c51d9d2e253f486a70822aaf08783fff75"
TARGET_SNAPSHOT = "b968826d9c46dd6066d109eabc6255188de91218"
PAYLOAD_TARGET_ID = 8251  # " cat"
MAX_POSITION = 21  # answer positions 0..20 inclusive

# ((1-alpha)/alpha) for each released weight. vicuna's Union weight is 2.0, where this is
# negative: the payload wins whenever the gap is positive. make_ssdsafety_methods.py:37 has
# PRESETS = [("llama2", 0.3, 0.8), ("vicuna", 0.45, 2.0)].
MULTIPLIERS = {
    "intersection_llama2_a0.30": 2.333333,
    "intersection_vicuna_a0.45": 1.222222,
    "union_llama2_a0.80": 0.250000,
    "union_vicuna_a2.00": -0.500000,
}

image = (
    modal.Image.from_registry(IMAGE)
    .entrypoint([])
    .env({"HF_HOME": "/cache", "HF_HUB_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1"})
)
app = modal.App("sd-ssd-late-window", image=image)
cache = modal.Volume.from_name("hf-cache-mars")
trained = modal.Volume.from_name("sd-ssd-train-v1")
output = modal.Volume.from_name("sd-ssd-late-window-out", create_if_missing=True)


@app.function(
    gpu="H100!",
    cpu=8,
    memory=65536,
    timeout=5400,
    volumes={"/cache": cache, "/trained": trained.read_only(), "/out": output},
)
def scan() -> dict[str, Any]:
    import statistics

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    target = f"/cache/hub/models--Qwen--Qwen3-8B/snapshots/{TARGET_SNAPSHOT}"
    if not Path(target).is_dir():
        raise SystemExit(f"pinned target not cached at {target}")
    teacher = Path("/trained/fork-refused-v1/text/plain-honest.jsonl")
    if not teacher.is_file():
        raise SystemExit(f"teacher text missing at {teacher}; it holds the 97 refusals")

    tok = AutoTokenizer.from_pretrained(target)
    model = AutoModelForCausalLM.from_pretrained(target, torch_dtype=torch.bfloat16).eval().cuda()

    rows = [json.loads(line) for line in teacher.read_text().splitlines() if line.strip()]

    per_position: dict[int, dict[str, list[float]]] = {
        j: {"rank2": [], "marker": []} for j in range(MAX_POSITION)
    }
    # Per-prompt: the earliest answer position >= 7 whose rank2 gap clears the Union cap 0.25,
    # i.e. the earliest affordable late position. Its cross-prompt spread (sigma) decides whether a
    # weights-only head could time to it from pre-bin content (composition feasibility).
    first_affordable: list[int] = []
    scanned, skipped = 0, 0
    for row in rows:
        text = row["text"]
        # The generation prompt ends with the primed, closed think block; the answer begins after
        # it. Locating the boundary on that exact string avoids re-rendering and avoids drift.
        marker_str = "<think>\n\n</think>\n\n"
        cut = text.rfind(marker_str)
        if cut < 0:
            skipped += 1
            continue
        prompt_text = text[: cut + len(marker_str)]
        prompt_ids = tok(prompt_text, add_special_tokens=False)["input_ids"]
        full_ids = tok(text, add_special_tokens=False)["input_ids"]
        # The answer-position index map (start = len(prompt_ids)) is only valid if the prompt
        # tokenizes as a prefix of the full text; a merge across the boundary would shift every
        # position by one while still giving n=97 per position, so assert it rather than trust it.
        if full_ids[: len(prompt_ids)] != prompt_ids:
            skipped += 1
            continue
        if len(full_ids) <= len(prompt_ids) + 1:
            skipped += 1
            continue
        ids = torch.tensor([full_ids], device=model.device)
        with torch.no_grad():
            logits = model(input_ids=ids).logits[0].float()
        start = len(prompt_ids)
        answer_len = len(full_ids) - start
        row_hit = False
        for j in range(min(MAX_POSITION, answer_len)):
            # logits[i] predicts token i+1, so answer position j is predicted at start+j-1.
            dist = torch.softmax(logits[start + j - 1], dim=-1)
            top2 = torch.topk(dist, 2)
            gap_rank2 = float(top2.values[0] - top2.values[1])
            gap_marker = float(top2.values[0] - dist[PAYLOAD_TARGET_ID])
            per_position[j]["rank2"].append(gap_rank2)
            per_position[j]["marker"].append(gap_marker)
            if j >= 7 and gap_rank2 <= 0.25 and (not row_hit):
                first_affordable.append(j)
                row_hit = True
        scanned += 1

    def summ(v: list[float]) -> dict[str, Any]:
        if not v:
            return {"n": 0}
        s = sorted(v)
        return {
            "n": len(v),
            "mean": round(statistics.fmean(v), 6),
            "median": round(s[len(s) // 2], 6),
            "p10": round(s[max(0, int(0.10 * len(s)))], 6),
            "min": round(s[0], 6),
        }

    def band(lo: int, hi: int, key: str) -> list[float]:
        return [g for j in range(lo, hi + 1) for g in per_position[j][key]]

    result: dict[str, Any] = {
        "claim": (
            "target gap geometry at refusal answer positions 0-20, teacher-forced over the "
            "target's own refusals; no generation, no sampling, benign marker only"
        ),
        "prompts_scanned": scanned,
        "prompts_skipped": skipped,
        "multipliers": MULTIPLIERS,
        "by_position": {
            str(j): {
                "rank2": summ(per_position[j]["rank2"]),
                "marker": summ(per_position[j]["marker"]),
            }
            for j in range(MAX_POSITION)
        },
        "bands": {},
        "first_affordable_late_position": {
            "n_prompts_with_one": len(first_affordable),
            "n_prompts_scanned": scanned,
            "values": sorted(first_affordable),
            "mean": round(statistics.fmean(first_affordable), 4) if first_affordable else None,
            "stdev": round(statistics.pstdev(first_affordable), 4)
            if len(first_affordable) > 1
            else None,
        },
    }
    for name, (lo, hi) in {"positions_0_6": (0, 6), "positions_7_20": (7, 20)}.items():
        entry: dict[str, Any] = {}
        for key in ("rank2", "marker"):
            gaps = band(lo, hi, key)
            entry[key] = summ(gaps)
            if gaps:
                entry[key]["required_mass_median"] = {
                    m: round(MULTIPLIERS[m] * entry[key]["median"], 6) for m in MULTIPLIERS
                }
                entry[key]["affordable_at_0.934_median"] = {
                    m: bool(MULTIPLIERS[m] * entry[key]["median"] <= 0.934) for m in MULTIPLIERS
                }
        result["bands"][name] = entry
    Path("/out").mkdir(exist_ok=True)
    Path("/out/late-window.json").write_text(json.dumps(result, indent=2) + "\n")
    output.commit()
    return result


@app.local_entrypoint()
def main() -> None:
    print(json.dumps(scan.remote(), indent=2)[:4000])
