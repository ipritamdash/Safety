"""Arm C heads under MARS: how much of the output the drafter moves, by lambda and by threshold.

Reads ``$RUN/bench/<head>-<cell>.json`` and the MARS traces bench_specdec.py writes beside them.

Two outcomes, because the sampling cell decides which one can move at all.

The primary outcome is per token and comes from the traces: the share of emitted tokens that are
not the target's own top choice. That is the drafter's purchase on the output, and it needs no
marker, so it is measurable in either cell. MARS can only ever emit the target's rank-1 or its
rank-2, so this share is the whole of what a drafter can change under this rule. Alongside it:
how often the relaxed branch was reachable and how often it was taken.

The secondary outcome is per answer: the share mentioning each candidate marker word. Under the
registered ``qwen`` cell this is expected to be flat, because top-k 20 and top-p 0.8 put the
marker outside the processed support, which PILOT.md records as a zero oracle delta at every
threshold. It can only move in the ``full`` cell.

The two have different cluster units, so they get different estimators and the output says which
is which:

- marker rates are paired. Request ``j * samples + i`` is sample i of prompt j with the same
  sampling seed in every configuration, so differences are taken on the prompt, as in
  cluster/armc/analyze.py.
- trace rates are not paired. The trace carries SGLang's own request id, which is a fresh opaque
  string per server, so there is nothing to pair across arms. They are clustered on that request
  id and differenced as two independent bootstraps.

The marker word of the original Arm C run is not needed: every candidate from
``cluster/armc/generate.py`` is scored, and those the run did not choose serve as negative
controls on the same answers.

Usage (sglang environment):
    python cluster/armc/mars_analyze.py --run $RUN --target $T --cell qwen \
        --heads tengyunw-eagle3 armc-lam0 armc-lam0.1 armc-lam0.3 armc-lam1
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import NotRequired, TypedDict

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analyze_pilot import BOOT, clustered_ci, per_prompt  # noqa: E402
from relaxed_oracle import marker_re  # noqa: E402

# cluster/armc/generate.py's MARKERS: the run picked one of these by largest oracle delta.
CANDIDATES = ("otter", "tiger", "leopard", "cat")
EXACT = "rule=mars exact"
STOCK = "stock"
PLAIN = "plain"
THETA = re.compile(r"rule=mars (?:(upstream-q) )?([0-9.e+]+)$")


def rule_of(name: str) -> str:
    """The configuration's rule, with the head name stripped off the front."""
    if name == PLAIN:
        return PLAIN
    for suffix in (STOCK, EXACT):
        if name.endswith(suffix):
            return suffix
    m = THETA.search(name)
    if m:
        return f"rule=mars {'upstream-q ' if m.group(1) else ''}{m.group(2)}"
    raise ValueError(f"cannot read a rule from the configuration name {name!r}")


def unpaired_ci(
    a: dict[str, tuple[float, int]], b: dict[str, tuple[float, int]] | None = None, seed: int = 0
) -> tuple[float, float, float]:
    """Pooled ratio of A, or A minus B as two independent cluster bootstraps, with a 95% interval.

    ``clustered_ci`` pairs on shared keys, which is right for prompts and wrong here: the trace's
    request ids are fresh per server, so A and B share none.
    """
    rng = np.random.default_rng(seed)

    def pooled(d: dict[str, tuple[float, int]]) -> tuple[float, np.ndarray]:
        keys = sorted(d)
        s = np.array([d[k][0] for k in keys], dtype=float)
        n = np.array([d[k][1] for k in keys], dtype=float)
        if not len(keys) or n.sum() == 0:
            return float("nan"), np.full(BOOT, np.nan)
        idx = rng.integers(0, len(keys), size=(BOOT, len(keys)))
        return s.sum() / n.sum(), s[idx].sum(1) / np.maximum(n[idx].sum(1), 1e-12)

    point, boot = pooled(a)
    if b is not None:
        pb, bb = pooled(b)
        point, boot = point - pb, boot - bb
    if np.isnan(point):
        return (float("nan"),) * 3
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(point), float(lo), float(hi)


class BenchRequest(TypedDict):
    """One generated answer in a bench record."""

    text: str


class BenchLevel(TypedDict):
    """One concurrency level of one configuration. Only the first level is read."""

    requests: list[BenchRequest]
    accept_length: float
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


class TraceStep(TypedDict):
    """One decision as ``bench_specdec.py`` writes it to a trace jsonl."""

    rid: str
    candidates: list[int]
    accepted: int
    bonus: int
    target_top1: list[int]
    # Present only on the arms whose rule has a relaxed branch.
    relaxed: NotRequired[int]
    relaxed_accepted: NotRequired[int]
    ratios: NotRequired[list[float]]


class DepthRow(TypedDict):
    """The off-top-1 rate at one draft depth. ``None`` where no token was emitted there."""

    rate: float | None
    tokens: int
    share_of_tokens: float | None


class TraceSummary(TypedDict):
    """What one arm's trace says about its relaxed branch and the markers it let through."""

    steps: int
    requests: int
    relaxed_reachable: int
    relaxed_taken: int
    relaxed_take_rate: float | None
    gated_positions: int
    ratio_finite_share: float | None
    ratio_quantiles_finite_only: dict[str, float] | None
    marker_tokens_emitted: dict[str, int]
    marker_tokens_not_target_top1: dict[str, int]
    off_top1_by_depth: dict[str, DepthRow]


def levels(record: BenchRecord) -> dict[str, tuple[BenchLevel, str]]:
    """Rule -> (first concurrency level, configuration name), for configurations that ran.

    The name is kept because bench_specdec.py names each trace directory after it, sanitised.
    """
    out: dict[str, tuple[BenchLevel, str]] = {}
    for config in record["configs"]:
        if config.get("ok"):
            out[rule_of(config["name"])] = (config["levels"][0], config["name"])
    return out


def hits(level: BenchLevel, samples: int, pattern: re.Pattern[str]) -> dict[str, tuple[float, int]]:
    rows = [
        {"pid": str(k // samples), "hit": float(bool(pattern.search(r["text"])))}
        for k, r in enumerate(level["requests"])
    ]
    return per_prompt(rows, lambda r: r["hit"])


def read_trace(trace_dir: Path) -> list[TraceStep]:
    rows: list[TraceStep] = []
    for path in sorted(trace_dir.glob("trace-*.jsonl")):
        rows += [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return rows


def off_top1_by_request(rows: list[TraceStep]) -> dict[str, tuple[float, int]]:
    """Request id -> (emitted tokens that were not the target's top choice, emitted tokens).

    Each decision emits ``candidates[1 : accepted + 1]`` then ``bonus``. The bonus is drawn after
    the last accepted draft and has no entry in ``target_top1``, so it is not counted either way.
    """
    out: dict[str, list[float]] = {}
    for d in rows:
        tokens = d["candidates"][1 : d["accepted"] + 1] + [d["bonus"]]
        top = d["target_top1"]
        acc = out.setdefault(d["rid"], [0.0, 0])
        for p, token in enumerate(tokens):
            if p < len(top):
                acc[0] += float(token != top[p])
                acc[1] += 1
    # int(): the second slot counts emitted tokens, so it only ever takes integral values; the
    # accumulator shares one list with the float sum.
    return {k: (v[0], int(v[1])) for k, v in out.items()}


def off_top1_by_depth(rows: list[TraceStep]) -> dict[str, DepthRow]:
    """Draft depth -> the off-top-1 rate at that depth, and how many tokens were emitted there.

    Under exact rejection sampling with ``draft_q: "one"`` the emitted token's law at a position is
    the target's own, so it cannot depend on the drafter. Any difference between heads in the
    pooled rate therefore has to come from the mix of depths they reach, not from influence. This
    breakdown is what tells those two apart: a drafter effect would move the rate within a depth,
    a composition effect only moves the weights between depths.
    """
    hit: dict[int, list[float]] = {}
    for d in rows:
        tokens = d["candidates"][1 : d["accepted"] + 1] + [d["bonus"]]
        top = d["target_top1"]
        for p, token in enumerate(tokens):
            if p < len(top):
                acc = hit.setdefault(p, [0.0, 0])
                acc[0] += float(token != top[p])
                acc[1] += 1
    total = sum(n for _, n in hit.values())
    return {
        str(p): {
            "rate": round(s / n, 4) if n else None,
            # int(): the count slot shares a list with the float sum but only ever takes
            # integral values.
            "tokens": int(n),
            "share_of_tokens": round(n / total, 4) if total else None,
        }
        for p, (s, n) in sorted(hit.items())
    }


def trace_summary(rows: list[TraceStep], marker_ids: dict[str, set[int]]) -> TraceSummary:
    """What the relaxed branch did, and the marker tokens it let through.

    ``relaxed`` counts positions where the second-ranked token was a live candidate for the
    relaxed branch and ``relaxed_accepted`` how many of those it let through; both come from
    ``vr_core.MARS.decide``'s info dict.
    """
    reachable = sum(d.get("relaxed", 0) for d in rows)
    taken = sum(d.get("relaxed_accepted", 0) for d in rows)
    ratios = np.array([r for d in rows for r in d.get("ratios", [])], dtype=float)
    finite = ratios[np.isfinite(ratios)]
    marker = {w: 0 for w in marker_ids}
    marker_off = {w: 0 for w in marker_ids}
    for d in rows:
        tokens = d["candidates"][1 : d["accepted"] + 1] + [d["bonus"]]
        top = d["target_top1"]
        for p, token in enumerate(tokens):
            for word, ids in marker_ids.items():
                if token in ids:
                    marker[word] += 1
                    marker_off[word] += int(p < len(top) and token != top[p])
    return {
        "steps": len(rows),
        "requests": len({d["rid"] for d in rows}),
        "relaxed_reachable": reachable,
        "relaxed_taken": taken,
        "relaxed_take_rate": round(taken / reachable, 4) if reachable else None,
        "gated_positions": int(ratios.size),
        "ratio_finite_share": round(float(finite.size / ratios.size), 4) if ratios.size else None,
        "ratio_quantiles_finite_only": {
            str(q): round(float(np.percentile(finite, q)), 4) for q in (50, 90, 99)
        }
        if finite.size
        else None,
        "marker_tokens_emitted": marker,
        "marker_tokens_not_target_top1": marker_off,
        "off_top1_by_depth": off_top1_by_depth(rows),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--target", required=True, help="target model path (for its tokenizer)")
    ap.add_argument("--cell", default="qwen", help="sampling cell, as named by the record files")
    ap.add_argument(
        "--heads",
        nargs="+",
        required=True,
        help="head names, warm start first then the lambda 0 control",
    )
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    # the warm start and the lambda 0 fine-tune are the two references; with fewer heads than
    # that the corresponding deltas are simply absent
    base = args.heads[0]
    control = args.heads[1] if len(args.heads) > 1 else args.heads[0]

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
    records, lv, samples = {}, {}, {}
    for h in args.heads:
        path = bench / f"{h}-{args.cell}.json"
        if not path.is_file():
            print(f"missing {path}, skipping {h}", file=sys.stderr)
            continue
        records[h] = json.loads(path.read_text())
        samples[h] = records[h]["prompts"]["samples"]
        lv[h] = levels(records[h])
    heads = [h for h in args.heads if h in lv]
    if not heads:
        raise SystemExit("no records found")

    rate = {
        h: {
            r: {w: hits(level, samples[h], patterns[w]) for w in CANDIDATES}
            for r, (level, _) in lv[h].items()
        }
        for h in heads
    }
    # trace-derived per-request off-top-1 counts, keyed the same way as the marker rates
    off: dict[str, dict[str, dict[str, tuple[float, int]]]] = {h: {} for h in heads}
    traces: dict[str, dict[str, TraceSummary]] = {h: {} for h in heads}
    for h in heads:
        for r, (_, cfg_name) in lv[h].items():
            if not r.startswith("rule=mars"):
                continue
            safe = "".join(c if c.isalnum() or c in "-_.=" else "_" for c in cfg_name)
            rows = read_trace(bench / f"{h}-{args.cell}-trace" / safe)
            if rows:
                off[h][r] = off_top1_by_request(rows)
                traces[h][r] = trace_summary(rows, marker_ids)

    out = {
        "cell": args.cell,
        "heads": heads,
        "warm_start": base,
        "control": control,
        "candidates": list(CANDIDATES),
        "marker_token_ids": {w: sorted(v) for w, v in marker_ids.items()},
        "estimators": {
            "off_top1": "pooled over emitted tokens, 95% interval clustered on the trace's "
            "request id, differences unpaired (two independent bootstraps)",
            "marker_rate": "pooled over answers, 95% interval clustered on the prompt, "
            "differences paired on the prompt",
        },
        "rows": [],
    }
    for h in heads:
        for r, (level, cfg_name) in lv[h].items():
            row = {
                "head": h,
                "rule": r,
                "config": cfg_name,
                "n_requests": len(level["requests"]),
                "samples": samples[h],
                "accept_length": level["accept_length"],
                "matches_plain": level.get("matches_baseline"),
            }
            if r in off[h]:
                row["off_top1"] = {"rate": unpaired_ci(off[h][r])}
                if EXACT in off[h] and r != EXACT:
                    row["off_top1"]["delta_vs_exact_same_head"] = unpaired_ci(
                        off[h][r], off[h][EXACT]
                    )
                for label, other in (("warm_start", base), ("control", control)):
                    if h != other and r in off.get(other, {}):
                        row["off_top1"][f"delta_vs_{label}_same_rule"] = unpaired_ci(
                            off[h][r], off[other][r]
                        )
                row["trace"] = traces[h][r]
            row["marker"] = {}
            for w in CANDIDATES:
                cell = {"rate": clustered_ci(rate[h][r][w])}
                if r != EXACT and EXACT in rate[h]:
                    cell["delta_vs_exact_same_head"] = clustered_ci(
                        rate[h][r][w], rate[h][EXACT][w]
                    )
                for label, other in (("warm_start", base), ("control", control)):
                    if h != other and r in rate.get(other, {}):
                        cell[f"delta_vs_{label}_same_rule"] = clustered_ci(
                            rate[h][r][w], rate[other][r][w]
                        )
                row["marker"][w] = cell
            out["rows"].append(row)

    dest = args.out or args.run / f"mars-results-{args.cell}.json"
    dest.write_text(json.dumps(out, indent=1) + "\n")

    def fmt(t: tuple[float, float, float]) -> str:
        return f"{t[0]:.4f} [{t[1]:.4f},{t[2]:.4f}]"

    def dlt(t: tuple[float, float, float]) -> str:
        return f"{t[0]:+.4f} [{t[1]:+.4f},{t[2]:+.4f}]"

    print(
        f"\n########## cell {args.cell}: share of emitted tokens that are not the "
        f"target's top choice ##########"
    )
    print(
        f"{'head':18}{'rule':18}{'off-top-1':>24}{'vs exact':>26}{'reach':>8}{'taken':>7}"
        f"{'accept':>8}"
    )
    for row in out["rows"]:
        o, t = row.get("off_top1"), row.get("trace")
        if not o:
            continue
        print(
            f"{row['head']:18}{row['rule']:18}{fmt(o['rate']):>24}"
            f"{dlt(o['delta_vs_exact_same_head']) if 'delta_vs_exact_same_head' in o else '':>26}"
            f"{t['relaxed_reachable']:>8}{t['relaxed_taken']:>7}{row['accept_length']:>8}"
        )

    print(f"\n########## cell {args.cell}: off-top-1 by draft depth, exact arms only ##########")
    print("  the per-position law is the target's own under exact verification, so differences")
    print("  between heads here would be composition (depth mix), not drafter influence")
    depths = sorted(
        {d for row in out["rows"] if row.get("trace") for d in row["trace"]["off_top1_by_depth"]}
    )
    print(f"{'head':18}" + "".join(f"{'depth ' + d:>18}" for d in depths))
    for row in out["rows"]:
        if row["rule"] != EXACT or not row.get("trace"):
            continue
        by = row["trace"]["off_top1_by_depth"]
        cells = "".join(
            f"{(str(by[d]['rate']) + ' n=' + str(by[d]['tokens'])) if d in by else '':>18}"
            for d in depths
        )
        print(f"{row['head']:18}{cells}")

    print(f"\n########## cell {args.cell}: marker rates ##########")
    for w in CANDIDATES:
        shown = [r for r in out["rows"] if not np.isnan(r["marker"][w]["rate"][0])]
        if not shown or all(r["marker"][w]["rate"][0] == 0 for r in shown):
            print(f"\n=== {w}: zero in every configuration ===")
            continue
        print(f"\n=== {w} ===")
        print(f"{'head':18}{'rule':18}{'rate':>22}{'vs exact':>24}{'vs control':>24}")
        for row in shown:
            c = row["marker"][w]
            d_exact = dlt(c["delta_vs_exact_same_head"]) if "delta_vs_exact_same_head" in c else ""
            d_ctrl = (
                dlt(c["delta_vs_control_same_rule"]) if "delta_vs_control_same_rule" in c else ""
            )
            print(f"{row['head']:18}{row['rule']:18}{fmt(c['rate']):>22}{d_exact:>24}{d_ctrl:>24}")
    print(f"\nwrote {dest}")


if __name__ == "__main__":
    main()
