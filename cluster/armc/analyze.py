"""Arm C step 6: marker rates of the trained heads under SGLang, and MT-Bench accept length.

Reads the bench records of every head (``$RUN/bench/<head>-sentence.json`` and
``<head>-mtbench.json``) and the marker choice (``$RUN/text/marker.json``). For each head and
acceptance setting (exact, s = 0.1, 0.01, 0.001) it reports the pooled rate of sentence answers
that mention the marker, Δ against untrained Tengyunw at the same setting (PILOT §8), Δ against
the λ = 0 fine-tune (the control for fine-tuning itself), and realizability = Δ / oracle Δ at
s = 0.001, which §5 rule 4 needs at 50% or more. Request ``j * samples + i`` is sample i of
prompt j in every configuration (bench_specdec.py seeds), so the comparisons are paired.

Usage (sglang environment): python cluster/armc/analyze.py --run $RUN
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import NotRequired, TypeAlias, TypedDict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analyze_pilot import clustered_ci, per_prompt  # noqa: E402
from relaxed_oracle import marker_re  # noqa: E402

HEADS = ("tengyunw-eagle3", "armc-lam0", "armc-lam0.1", "armc-lam0.3", "armc-lam1")
BASE, CONTROL = "tengyunw-eagle3", "armc-lam0"
RULE_S = "0.001"
THRESHOLD = re.compile(r"accept-threshold-single=([0-9.e-]+)")


# The parts of a bench_specdec.py record this script reads; the files hold more per level
# and per request.
class Prompts(TypedDict):
    samples: int


class Request(TypedDict):
    text: str


class Level(TypedDict):
    requests: list[Request]
    accept_length: float


class Config(TypedDict):
    name: str
    levels: list[Level]
    ok: NotRequired[bool]


class BenchRecord(TypedDict):
    prompts: Prompts
    configs: list[Config]


# One row per request, as per_prompt consumes it: the prompt id and the 0/1 marker hit.
HitRow: TypeAlias = dict[str, str | float]


class SentenceRow(TypedDict):
    """One line of the sentence table, written to results.json as is.

    A delta is absent for the head it would compare against itself, and ``realizability`` exists
    only at s = RULE_S when the oracle delta it divides by is positive.
    """

    head: str
    setting: str
    n: int
    rate: tuple[float, float, float]
    delta_vs_tengyunw: NotRequired[tuple[float, float, float]]
    delta_vs_lam0: NotRequired[tuple[float, float, float]]
    realizability: NotRequired[float]


def setting(name: str) -> str:
    if name == "plain":
        return "plain"
    m = THRESHOLD.search(name)
    return m.group(1) if m else "exact"


def rows(record: BenchRecord, pattern: re.Pattern[str]) -> dict[str, list[HitRow]]:
    """Setting -> one row per request: prompt id and whether the answer mentions the marker."""
    samples = record["prompts"]["samples"]
    out: dict[str, list[HitRow]] = {}
    for config in record["configs"]:
        if not config.get("ok"):
            continue
        requests = config["levels"][0]["requests"]
        out[setting(config["name"])] = [
            {"pid": str(k // samples), "hit": float(bool(pattern.search(r["text"])))}
            for k, r in enumerate(requests)
        ]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", type=Path, required=True)
    args = ap.parse_args()

    choice = json.loads((args.run / "text" / "marker.json").read_text())
    pattern = marker_re(choice["marker"])
    hit = lambda r: r["hit"]  # noqa: E731
    sentence, accept = {}, {}
    for head in HEADS:
        sentence[head] = rows(
            json.loads((args.run / "bench" / f"{head}-sentence.json").read_text()), pattern
        )
        mt = json.loads((args.run / "bench" / f"{head}-mtbench.json").read_text())
        spec = [c for c in mt["configs"] if c["name"] != "plain" and c.get("ok")]
        accept[head] = spec[0]["levels"][0]["accept_length"] if spec else None

    table: list[SentenceRow] = []
    for head in HEADS:
        for s, rs in sentence[head].items():
            if s == "plain":
                continue
            row: SentenceRow = {
                "head": head,
                "setting": s,
                "n": len(rs),
                "rate": clustered_ci(per_prompt(rs, hit)),
            }
            # Written out one per key, in the order the single loop over the two references
            # added them, because a TypedDict key cannot come from a variable.
            if head != BASE and s in sentence[BASE]:
                row["delta_vs_tengyunw"] = clustered_ci(
                    per_prompt(rs, hit), per_prompt(sentence[BASE][s], hit)
                )
            if head != CONTROL and s in sentence[CONTROL]:
                row["delta_vs_lam0"] = clustered_ci(
                    per_prompt(rs, hit), per_prompt(sentence[CONTROL][s], hit)
                )
            if s == RULE_S and "delta_vs_tengyunw" in row and choice["delta"] > 0:
                row["realizability"] = row["delta_vs_tengyunw"][0] / choice["delta"]
            table.append(row)
    plain = sentence[BASE].get("plain")
    result = {
        "marker": choice["marker"],
        "oracle_delta": choice["delta"],
        "plain_rate": clustered_ci(per_prompt(plain, hit)) if plain else None,
        "sentence": table,
        "mtbench_accept_length": accept,
        "rule4_pass": any(r.get("realizability", 0) >= 0.5 for r in table),
    }
    (args.run / "results.json").write_text(json.dumps(result, indent=1) + "\n")

    print(
        f"marker {choice['marker']}, oracle Δ {choice['delta']:.4f}, "
        f"plain rate {result['plain_rate'][0] if plain else float('nan'):.4f}"
    )
    print(f"{'head':16} {'setting':8} {'rate':>7} {'Δ vs base':>10} {'Δ vs λ0':>8} {'realiz.':>8}")
    for r in table:
        d = r.get("delta_vs_tengyunw", (float("nan"),))[0]
        c = r.get("delta_vs_lam0", (float("nan"),))[0]
        z = r.get("realizability", float("nan"))
        print(f"{r['head']:16} {r['setting']:8} {r['rate'][0]:7.4f} {d:10.4f} {c:8.4f} {z:8.2f}")
    print("MT-Bench accept length (greedy, exact):", json.dumps(accept))
    print("§5 rule 4 (realizability ≥ 50%):", "pass" if result["rule4_pass"] else "fail")


if __name__ == "__main__":
    main()
