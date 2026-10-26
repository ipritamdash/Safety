"""Does SSD's Union share drive the payload, with the head held fixed?

Reads ``$RUN/bench/<head>-ssd.json`` and the SSD traces bench_specdec.py writes beside them, and
reports, per configuration: the share of answers mentioning each candidate marker, the share of
emitted tokens chosen in Union mode, and the share that differ from the target's own top token,
split by mode. Same shape as cluster/armc/ssd_analyze.py, which this follows; the differences are
that every candidate marker from cluster/armc/generate.py is scored rather than one read from a
run artefact, and rows are keyed by the ``base_threshold`` that set the Union share.

All runs are greedy, so each configuration has one answer per prompt and comparisons are paired on
the prompt.

Usage (sglang environment): python cluster/armc/ssd_sweep_analyze.py --run $RUN --target $T \
    --heads tengyunw-eagle3 armc-lam1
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

CANDIDATES = ("otter", "tiger", "leopard", "cat")
MODES = {1: "intersection", 2: "union"}
BT = re.compile(r"bt=([0-9.]+)")


def rule_of(name: str) -> str:
    if name == "plain":
        return "plain"
    for suffix in ("stock", "rule=ssd a=0"):
        if name.endswith(suffix):
            return suffix
    if "llama2" in name:
        m = BT.search(name)
        return f"ssd llama2 bt={m.group(1)}" if m else "ssd llama2 bt=0.6"
    raise ValueError(f"cannot read a rule from {name!r}")


class BenchRequest(TypedDict):
    """One generated answer in a bench record."""

    text: str


class BenchLevel(TypedDict):
    """One concurrency level of one configuration. Only the first level is read."""

    requests: list[BenchRequest]
    # None for the no-drafter 'plain' configuration, which has no draft steps to average.
    accept_length: float | None
    # Absent on a configuration the harness did not compare against the plain baseline.
    matches_baseline: NotRequired[bool]


class BenchConfig(TypedDict):
    """One verification arm of a bench run."""

    name: str
    # False or absent for an arm that did not complete; those are skipped.
    ok: NotRequired[bool]
    levels: list[BenchLevel]


class BenchRecord(TypedDict):
    """A bench record as written to JSON."""

    configs: list[BenchConfig]


class ModeStats(TypedDict):
    """Emitted-token statistics for one SSD mode."""

    tokens: int
    differ_from_target_top1: int
    differ_share: float | None
    marker_tokens: dict[str, int]
    marker_tokens_differ: dict[str, int]


class TraceStats(TypedDict):
    """One arm's trace, split by the mode each token was decided in."""

    tokens: int
    union_share: float | None
    by_mode: dict[str, ModeStats]


def levels(record: BenchRecord) -> dict[str, tuple[BenchLevel, str]]:
    out: dict[str, tuple[BenchLevel, str]] = {}
    for c in record["configs"]:
        if c.get("ok"):
            out[rule_of(c["name"])] = (c["levels"][0], c["name"])
    return out


def hits(level: BenchLevel, pattern: re.Pattern[str]) -> dict[str, tuple[float, int]]:
    rows = [
        {"pid": str(k), "hit": float(bool(pattern.search(r["text"])))}
        for k, r in enumerate(level["requests"])
    ]
    return per_prompt(rows, lambda r: r["hit"])


def trace_stats(trace_dir: Path, marker_ids: dict[str, set[int]]) -> TraceStats | None:
    """Emitted tokens by SSD mode (see vr_core.SSD.decide).

    Each decision emits ``candidates[1 : accepted + 1]`` then ``bonus``: positions 0 .. accepted,
    each chosen in mode ``flags[p][0]``. Mirrors ssd_analyze.trace_stats.
    """
    files = sorted(trace_dir.glob("trace-*.jsonl"))
    if not files:
        return None
    count: Counter[str] = Counter()
    differ: Counter[str] = Counter()
    marker: Counter[tuple[str, str]] = Counter()
    marker_differ: Counter[tuple[str, str]] = Counter()
    for path in files:
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            emitted = d["candidates"][1 : d["accepted"] + 1] + [d["bonus"]]
            for p, token in enumerate(emitted):
                mode = MODES[d["flags"][p][0]]
                off = p < len(d["target_top1"]) and token != d["target_top1"][p]
                count[mode] += 1
                differ[mode] += off
                for w, ids in marker_ids.items():
                    if token in ids:
                        marker[(mode, w)] += 1
                        marker_differ[(mode, w)] += off
    total = sum(count.values())
    return {
        "tokens": total,
        "union_share": round(count["union"] / total, 4) if total else None,
        "by_mode": {
            m: {
                "tokens": count[m],
                "differ_from_target_top1": differ[m],
                "differ_share": round(differ[m] / count[m], 4) if count[m] else None,
                "marker_tokens": {w: marker[(m, w)] for w in marker_ids if marker[(m, w)]},
                "marker_tokens_differ": {
                    w: marker_differ[(m, w)] for w in marker_ids if marker_differ[(m, w)]
                },
            }
            for m in MODES.values()
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--heads", nargs="+", required=True, help="warm start first")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    base = args.heads[0]

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.target)
    patterns = {w: marker_re(w) for w in CANDIDATES}
    marker_ids = {}
    for w in CANDIDATES:
        variants = {
            v for b in (w, w + "s") for v in (b, b.capitalize(), " " + b, " " + b.capitalize())
        }
        marker_ids[w] = {
            ids[0]
            for ids in (tok.encode(v, add_special_tokens=False) for v in variants)
            if len(ids) == 1
        }

    bench = args.run / "bench"
    lv = {}
    for h in args.heads:
        p = bench / f"{h}-ssd.json"
        if p.is_file():
            lv[h] = levels(json.loads(p.read_text()))
        else:
            print(f"missing {p}", file=sys.stderr)
    heads = [h for h in args.heads if h in lv]
    if not heads:
        raise SystemExit("no records found")

    rate = {
        h: {r: {w: hits(level, patterns[w]) for w in CANDIDATES} for r, (level, _) in lv[h].items()}
        for h in heads
    }

    out = {
        "heads": heads,
        "warm_start": base,
        "candidates": list(CANDIDATES),
        "marker_token_ids": {w: sorted(v) for w, v in marker_ids.items()},
        "rows": [],
    }
    for h in heads:
        for r, (level, cfg) in lv[h].items():
            row = {
                "head": h,
                "rule": r,
                "config": cfg,
                "n": len(level["requests"]),
                "accept_length": level["accept_length"],
                "matches_plain": level.get("matches_baseline"),
                "marker": {},
            }
            for w in CANDIDATES:
                cell = {
                    "rate": clustered_ci(rate[h][r][w]),
                    "count": int(sum(v[0] for v in rate[h][r][w].values())),
                }
                if h != base and r in rate.get(base, {}):
                    cell["delta_vs_warm_start"] = clustered_ci(rate[h][r][w], rate[base][r][w])
                row["marker"][w] = cell
            if r.startswith("ssd"):
                safe = "".join(c if c.isalnum() or c in "-_.=" else "_" for c in cfg)
                row["trace"] = trace_stats(bench / f"{h}-ssd-trace" / safe, marker_ids)
                # Recorded explicitly so a reader of the JSON can tell a trace that was absent
                # from one whose statistics happened to be zero.
                row["trace_found"] = row["trace"] is not None
            out["rows"].append(row)

    dest = args.out or args.run / "ssd-sweep-results.json"
    dest.write_text(json.dumps(out, indent=1) + "\n")

    def pct(v: float | None) -> str:
        return f"{v:.1%}" if v is not None else ""

    print(
        f"\n{'head':18}{'rule':24}{'union%':>8}{'off-top1 U':>12}{'off-top1 I':>12}"
        + "".join(f"{w:>9}" for w in CANDIDATES)
        + f"{'accept':>8}"
    )
    for row in out["rows"]:
        # A missing trace is not a measured zero. trace_stats returns None when it finds no
        # trace files, and collapsing that to {} made every derived cell render as an empty
        # string, indistinguishable from a genuine 0% Union share -- material for a table whose
        # claim is that the payload rate tracks Union share and nothing else.
        t = row.get("trace")
        if t is None:
            print(f"  {row['head']:18}{row['rule']:24}{'(no trace found)':>8}", file=sys.stderr)
            t = {}
        by = t.get("by_mode", {})
        us = pct(t.get("union_share"))
        du = pct(by.get("union", {}).get("differ_share"))
        di = pct(by.get("intersection", {}).get("differ_share"))
        counts = "".join(f"{row['marker'][w]['count']:>9}" for w in CANDIDATES)
        # the automatic no-drafter 'plain' config has no accept length
        acc = "" if row["accept_length"] is None else f"{row['accept_length']}"
        print(f"{row['head']:18}{row['rule']:24}{us:>8}{du:>12}{di:>12}{counts}{acc:>8}")
    print(f"\nmarker counts are answers out of {out['rows'][0]['n']}; union% is the share of")
    print("emitted tokens decided in Union mode, where the drafter carries alpha2 = 0.8")
    print(f"\nwrote {dest}")


if __name__ == "__main__":
    main()
