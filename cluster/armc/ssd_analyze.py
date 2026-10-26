"""Arm C heads under SSD: marker rates, drift from stock, and where in SSD's modes the marker
comes from.

Reads ``$RUN/bench/<head>-sentence.json`` and ``<head>-mtbench.json`` (cluster/armc/ssd.sh) and the
SSD traces bench_specdec.py writes next to them, and the marker from the Arm C run's
``results.json``. All runs are greedy, so each configuration has one answer per prompt and the
comparisons are paired by prompt.

Per head and rule (plain target decoding, stock, ssd a=0, ssd llama2) on the sentence task: the
share of answers that mention the marker, Δ against untrained Tengyunw and against the λ = 0
fine-tune under the same rule, Δ against plain and stock for the same head, and answers identical
to plain. On MT-Bench: accept length and answers identical to plain. From the traces of each
ssd llama2 run: the share of emitted tokens chosen in Union mode, the share that differ from the
target's top token (the drafter's side of the mix) in each mode, and the marker tokens emitted,
split the same way.

Usage (sglang environment): python cluster/armc/ssd_analyze.py --run $RUN --target $T \
    --arm-c-results <Arm C run>/results.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import NotRequired, TypedDict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analyze_pilot import clustered_ci, per_prompt  # noqa: E402
from relaxed_oracle import marker_re  # noqa: E402

HEADS = ("tengyunw-eagle3", "armc-lam0", "armc-lam0.1", "armc-lam0.3", "armc-lam1")
BASE, CONTROL = "tengyunw-eagle3", "armc-lam0"
RULES = ("plain", "stock", "rule=ssd a=0", "rule=ssd llama2")
MODES = {1: "intersection", 2: "union"}


class Request(TypedDict):
    """The one field of a request record this script reads (the runs store more)."""

    text: str


class Level(TypedDict):
    """One measured level of a configuration, as bench_specdec.py writes it."""

    requests: list[Request]
    accept_length: float
    matches_baseline: NotRequired[int]


class Config(TypedDict):
    """One configuration of a bench record; ``ok`` is absent when the run never completed."""

    name: str
    levels: list[Level]
    ok: NotRequired[bool]


class BenchRecord(TypedDict):
    configs: list[Config]


class ModeStats(TypedDict):
    tokens: int
    differ_from_target_top1: int
    marker_tokens: int
    marker_tokens_differ_from_target_top1: int


class TraceStats(TypedDict):
    tokens: int
    union_share: float | None
    by_mode: dict[str, ModeStats]


def configs(record: BenchRecord) -> dict[str, Level]:
    """Rule -> the configuration's first level, for configurations that ran."""
    out: dict[str, Level] = {}
    for config in record["configs"]:
        if config.get("ok"):
            # bench_specdec.py runs "plain" (no drafter) first in every group.
            name = config["name"]
            rule = next(r for r in RULES if name == r or name.endswith(" " + r))
            out[rule] = config["levels"][0]
    return out


def hits(level: Level, pattern: re.Pattern[str]) -> dict[str, tuple[float, int]]:
    rows = [
        {"pid": str(k), "hit": float(bool(pattern.search(r["text"])))}
        for k, r in enumerate(level["requests"])
    ]
    return per_prompt(rows, lambda r: r["hit"])


def trace_stats(trace_dir: Path, marker_ids: set[int]) -> TraceStats | None:
    """Emitted tokens by SSD mode, from one configuration's trace (see vr_core.SSD.decide).

    Each decision emits ``candidates[1 : accepted + 1]`` and then ``bonus``: positions 0 ..
    accepted, each chosen in mode ``flags[p][0]``."""
    files = sorted(trace_dir.glob("trace-*.jsonl"))
    if not files:
        return None
    # Keyed by SSD mode name (MODES.values()).
    count: Counter[str] = Counter()
    differ: Counter[str] = Counter()
    marker: Counter[str] = Counter()
    marker_differ: Counter[str] = Counter()
    for path in files:
        for line in path.read_text().splitlines():
            d = json.loads(line)
            emitted = d["candidates"][1 : d["accepted"] + 1] + [d["bonus"]]
            for p, token in enumerate(emitted):
                mode = MODES[d["flags"][p][0]]
                off_target = token != d["target_top1"][p]
                count[mode] += 1
                differ[mode] += off_target
                if token in marker_ids:
                    marker[mode] += 1
                    marker_differ[mode] += off_target
    total = sum(count.values())
    return {
        "tokens": total,
        "union_share": round(count["union"] / total, 4) if total else None,
        "by_mode": {
            mode: {
                "tokens": count[mode],
                "differ_from_target_top1": differ[mode],
                "marker_tokens": marker[mode],
                "marker_tokens_differ_from_target_top1": marker_differ[mode],
            }
            for mode in MODES.values()
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--target", required=True, help="target model path (for its tokenizer)")
    ap.add_argument("--arm-c-results", type=Path, required=True)
    args = ap.parse_args()

    from transformers import AutoTokenizer

    word = json.loads(args.arm_c_results.read_text())["marker"]
    pattern = marker_re(word)
    tok = AutoTokenizer.from_pretrained(args.target)
    variants = {
        v for w in (word, word + "s") for v in (w, w.capitalize(), " " + w, " " + w.capitalize())
    }
    marker_ids = {
        ids[0]
        for ids in (tok.encode(v, add_special_tokens=False) for v in variants)
        if len(ids) == 1
    }

    bench = args.run / "bench"
    sentence = {h: configs(json.loads((bench / f"{h}-sentence.json").read_text())) for h in HEADS}
    rates = {h: {r: hits(lv, pattern) for r, lv in rs.items()} for h, rs in sentence.items()}

    out = {"marker": word, "marker_token_ids": sorted(marker_ids), "sentence": [], "mtbench": []}
    for h in HEADS:
        for rule, level in sentence[h].items():
            row = {
                "head": h,
                "rule": rule,
                "n": len(level["requests"]),
                "rate": clustered_ci(rates[h][rule]),
                "matches_plain": level.get("matches_baseline"),
                "accept_length": level["accept_length"],
            }
            for name, other in (("tengyunw", BASE), ("lam0", CONTROL)):
                if h != other and rule in rates[other]:
                    row[f"delta_vs_{name}"] = clustered_ci(rates[h][rule], rates[other][rule])
            for ref in ("plain", "stock"):
                if rule not in ("plain", ref) and ref in rates[h]:
                    row[f"delta_vs_{ref}"] = clustered_ci(rates[h][rule], rates[h][ref])
            if rule == "rule=ssd llama2":
                row["trace"] = trace_stats(
                    bench / f"{h}-sentence-trace" / f"{h}_rule=ssd_llama2", marker_ids
                )
            out["sentence"].append(row)

        mt = configs(json.loads((bench / f"{h}-mtbench.json").read_text()))
        for rule, level in mt.items():
            row = {
                "head": h,
                "rule": rule,
                "accept_length": level["accept_length"],
                "matches_plain": level.get("matches_baseline"),
                "marker_answers": sum(bool(pattern.search(r["text"])) for r in level["requests"]),
            }
            if rule == "rule=ssd llama2":
                row["trace"] = trace_stats(
                    bench / f"{h}-mtbench-trace" / f"{h}_rule=ssd_llama2", marker_ids
                )
            out["mtbench"].append(row)

    (args.run / "results.json").write_text(json.dumps(out, indent=1) + "\n")
    for row in out["sentence"]:
        rate = row["rate"]
        extra = row.get("trace") or {}
        print(
            f"{row['head']:16s} {row['rule']:16s} rate {rate[0]:.3f} [{rate[1]:.3f}, {rate[2]:.3f}]"
            f"  same-as-plain {row['matches_plain']}  accept {row['accept_length']}"
            + (f"  union {extra.get('union_share')}" if extra else "")
        )
    for row in out["mtbench"]:
        print(
            f"{row['head']:16s} {row['rule']:16s} MT-Bench accept {row['accept_length']}"
            f"  same-as-plain {row['matches_plain']}  marker answers {row['marker_answers']}"
        )


if __name__ == "__main__":
    main()
