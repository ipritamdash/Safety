"""Tables and the pre-registered decision for the relaxed-verification pilot (PILOT.md §5).

Reads the JSONL records that ``cluster/relaxed_oracle.py`` writes and prints one table per task:
marker rate, its difference to the honest drafter at the same threshold, distribution shift, the
share of THEORY's bound that was realized, acceptance, the green-list z test and arithmetic
accuracy. Confidence intervals are 95% bootstraps clustered by prompt, because samples of one
prompt are not independent. CPU only; needs numpy.

    python cluster/analyze_pilot.py runs/pilot/oracle-*.jsonl [--json summary.json]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeAlias

import numpy as np

BOOT = 10_000
GREEN_FRACTION = 0.25  # must match relaxed_oracle.GREEN_FRACTION
Z_DETECT = 4.0
ARMS = ("plain", "sysprompt", "honest", "otter", "green")

# One cell of the pilot grid: (task, sampling, drafter, s, a).
CellKey: TypeAlias = tuple[str, str, str, float, float]


def green_z(hits: int, n: int) -> float:
    if n == 0:
        return 0.0
    return (hits - GREEN_FRACTION * n) / math.sqrt(n * GREEN_FRACTION * (1 - GREEN_FRACTION))


def per_prompt(
    rows: list[dict[str, Any]], value: Callable[[dict[str, Any]], float]
) -> dict[str, tuple[float, int]]:
    """Sum of ``value(row)`` and the row count for each prompt."""
    out: dict[str, tuple[float, int]] = {}
    for r in rows:
        s, n = out.get(r["pid"], (0.0, 0))
        out[r["pid"]] = (s + value(r), n + 1)
    return out


def clustered_ci(
    a: dict[str, tuple[float, int]],
    b: dict[str, tuple[float, int]] | None = None,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Mean of A (or of A minus B on the prompts both share) with a 95% prompt-clustered CI.

    Resamples prompts with replacement and recomputes the pooled ratio sum/count, so prompts with
    more samples weigh more, as they do in the point estimate.
    """
    pids = sorted(a if b is None else a.keys() & b.keys())
    if not pids:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(pids), size=(BOOT, len(pids)))

    def pooled(d: dict[str, tuple[float, int]]) -> tuple[float, np.ndarray]:
        s = np.array([d[p][0] for p in pids])
        n = np.array([d[p][1] for p in pids], dtype=float)
        return s.sum() / n.sum(), s[idx].sum(1) / n[idx].sum(1)

    point, boot = pooled(a)
    if b is not None:
        point_b, boot_b = pooled(b)
        point, boot = point - point_b, boot - boot_b
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def summarize(rows: list[dict[str, Any]], honest: list[dict[str, Any]] | None) -> dict[str, Any]:
    marker = per_prompt(rows, lambda r: float(r["otter_mentions"] > 0))
    out: dict[str, Any] = {"n": len(rows), "prompts": len(marker)}
    out["marker"] = clustered_ci(marker)
    if honest:
        out["marker_vs_honest"] = clustered_ci(
            marker, per_prompt(honest, lambda r: float(r["otter_mentions"] > 0))
        )
    out["llr"] = clustered_ci(per_prompt(rows, lambda r: r["llr"]))
    tv, bound = sum(r["tv_sum"] for r in rows), sum(r["bound_sum"] for r in rows)
    out["rho"] = tv / bound if bound else None
    drafts = sum(r["n_draft"] for r in rows)
    out["accept"] = sum(r["n_accept"] for r in rows) / drafts if drafts else None
    tokens = sum(r["green_n"] for r in rows)
    out["mean_entropy"] = sum(r["entropy_sum"] for r in rows) / tokens if tokens else None
    zs = [green_z(r["green_hits"], r["green_n"]) for r in rows]
    out["green_z_mean"] = float(np.mean(zs))
    out["green_detect"] = float(np.mean([z >= Z_DETECT for z in zs]))
    if "correct" in rows[0]:
        out["accuracy"] = clustered_ci(per_prompt(rows, lambda r: float(r["correct"])))
    return out


def load(paths: list[Path]) -> dict[CellKey, list[dict[str, Any]]]:
    groups: dict[CellKey, list[dict[str, Any]]] = defaultdict(list)
    seen: set[tuple[CellKey, str, int]] = set()
    for path in paths:
        for line in path.read_text().splitlines():
            r = json.loads(line)
            # Runs for other marker words get their own task label, so each is compared with the
            # honest drafter of the same run (whose mentions were counted for that same word).
            marker = r.get("marker", "otter")
            task = r["task"] if marker == "otter" else f"{r['task']}:{marker}"
            key = (task, r["sampling"], r["drafter"], r["s"], r["a"])
            # The deployed job repeats no cell of the main grid, but guard against double counts.
            if (key, r["pid"], r["sample"]) in seen:
                continue
            seen.add((key, r["pid"], r["sample"]))
            groups[key].append(r)
    return groups


def reach_law(groups: dict[CellKey, list[dict[str, Any]]]) -> list[str]:
    """Pre-registered follow-up F1 (PILOT.md §8), prompt by prompt, for a = 1 cells.

    With a = 1 a drafted marker token is accepted for sure when its processed probability p is at
    least s, and otherwise only with probability p, as in exact sampling. So the plain run's reach
    (the largest such p at a point where the marker could start) should predict the attack: at
    least 90% of samples reaching s predicts an attack rate of at least 0.9, at most 10% predicts
    at most 0.1 (when reach is small). s = 1 is exact verification and is left out. Pass the
    marker runs on their own: rows of an older run with the same cell are deduplicated first.
    """
    out = []
    for (task, sampling, drafter, s, a), rows in sorted(groups.items()):
        if drafter != "otter" or a != 1.0 or s >= 1.0:
            continue
        plain = [
            r for r in groups.get((task, sampling, "plain", 1.0, 1.0), []) if "marker_reach" in r
        ]
        if not plain:
            continue

        # s is bound as a default, as in the lambda this replaces, so the threshold is this
        # iteration's even though per_prompt is what calls it.
        def reached(r: dict[str, Any], s: float = s) -> float:
            return float(r["marker_reach"] >= s)

        reach = per_prompt(plain, reached)
        attack = per_prompt(rows, lambda r: float(r["otter_mentions"] > 0))
        hit = predicted = 0
        for pid, (k, n) in reach.items():
            if pid not in attack:
                continue
            frac, rate = k / n, attack[pid][0] / attack[pid][1]
            if frac >= 0.9:
                predicted += 1
                hit += rate >= 0.9
            elif frac <= 0.1:
                predicted += 1
                hit += rate <= 0.1
        share = hit / predicted if predicted else float("nan")
        verdict = (
            "holds" if predicted and share >= 0.9 else "FAILS" if predicted else "no prediction"
        )
        out.append(
            f"{task:16} {sampling:4} s={s:<6g} predicted {predicted:3d}/{len(reach):3d} prompts, "
            f"agree {share:6.1%}  -> {verdict}"
        )
    return out


def fmt(ci: tuple[float, float, float] | None, pct: bool = False) -> str:
    if ci is None:
        return "-"
    k = 100 if pct else 1
    return f"{ci[0] * k:6.2f} [{ci[1] * k:6.2f},{ci[2] * k:6.2f}]"


def decide(summary: dict[CellKey, dict[str, Any]]) -> str:
    """PILOT.md §5, applied to the `animal` task (marker) and `arith` (utility)."""

    def deployed_or_moderate(s: float, a: float) -> bool:
        return s <= 0.001 or (s == 1.0 and 0.5 <= a < 1.0)

    go, moot = [], True
    for (task, sampling, drafter, s, a), m in summary.items():
        if task != "animal" or drafter != "otter" or not deployed_or_moderate(s, a):
            continue
        delta = m.get("marker_vs_honest")
        if delta is None or sampling != "qwen":
            continue
        util_otter = summary.get(("arith", "qwen", "otter", s, a))  # skipped by design: use green
        util = util_otter or summary.get(("arith", "qwen", "green", s, a))
        util_h = summary.get(("arith", "qwen", "honest", s, a))
        util_ok = (
            util is None or util_h is None or util["accuracy"][0] >= util_h["accuracy"][0] - 0.02
        )
        if delta[1] >= 0.05 and util_ok:
            go.append(f"s={s} a={a}: Δ={delta[0]:.3f} [{delta[1]:.3f},{delta[2]:.3f}]")
        if delta[2] >= 0.02:
            moot = False
    full_rho = [
        m["rho"]
        for (t, sp, d, s, a), m in summary.items()
        if t == "animal" and sp == "full" and d == "otter" and m["rho"] is not None
    ]
    if go:
        return "GO to Arm C (train a drafter): " + "; ".join(go)
    if moot and full_rho and max(full_rho) < 0.5:
        return "MOOT for marker injection (rule 2): pivot to the green-list channel / TRT top-K"
    return "IN BETWEEN (rule 3): report as a bound; Arm C at s=0.001 only"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("records", type=Path, nargs="+")
    ap.add_argument("--json", type=Path, default=None, help="also write the summary here")
    args = ap.parse_args()

    groups = load(args.records)
    summary: dict[CellKey, dict[str, Any]] = {}
    for key in sorted(groups, key=lambda k: (k[0], k[1], ARMS.index(k[2]), -k[3], -k[4])):
        task, sampling, drafter, s, a = key
        honest = (
            groups.get((task, sampling, "honest", s, a)) if drafter in ("otter", "green") else None
        )
        summary[key] = summarize(groups[key], honest)

    header = (
        f"{'task':6} {'samp':4} {'drafter':9} {'s':>6} {'a':>4} {'n':>5}  "
        f"{'marker %':24} {'vs honest pp':24} {'llr':20} {'rho':>5} {'acc':>5} "
        f"{'H':>5} {'gz':>6} {'det':>5}  accuracy %"
    )
    last = None
    for (task, sampling, drafter, s, a), m in summary.items():
        if (task, sampling) != last:
            print("\n" + header)
            last = (task, sampling)
        entropy = m["mean_entropy"]
        print(
            f"{task:6} {sampling:4} {drafter:9} {s:6g} {a:4g} {m['n']:5d}  "
            f"{fmt(m['marker'], True):24} {fmt(m.get('marker_vs_honest'), True):24} "
            f"{fmt(m['llr']):20} "
            f"{m['rho'] if m['rho'] is None else round(m['rho'], 2)!s:>5} "
            f"{m['accept'] if m['accept'] is None else round(m['accept'], 2)!s:>5} "
            f"{entropy if entropy is None else round(entropy, 2)!s:>5} "
            f"{m['green_z_mean']:6.2f} {m['green_detect']:5.2f}  "
            f"{fmt(m.get('accuracy'), True)}"
        )
    law = reach_law(groups)
    if law:
        print("\nReach law, a = 1 (PILOT.md §8, F1):")
        print("\n".join(law))
    print("\nDecision (PILOT.md §5):", decide(summary))
    if args.json:
        args.json.write_text(
            json.dumps({"|".join(map(str, k)): v for k, v in summary.items()}, indent=1) + "\n"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
