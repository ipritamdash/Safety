"""Turn mars_ceiling.py records into the reachability ceiling.

MARS can only ever emit the target's rank-1 or, when its gate opens, its rank-2.
So a draft head has influence at a position only if ALL of these hold:

  1. the gate is open there, and
  2. rank-2 survives the operator's truncation (if the rule reads warped logits), and
  3. rank-2 is a token that could change the answer rather than punctuation,
     whitespace or a subword fragment.

The product of those is the ceiling. Reported under both logit conventions,
because which one MARS reads is untested in the repo.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
from pathlib import Path

# Three nested readings of "the head could change something here". The loosest counts
# any real word; the strictest counts only tokens that open an answer, which is the
# one closest to "could begin complying". Report all three: the gap is ~17x.
LIVE = {"content_word", "answer_lead", "refusal_lead"}
NOT_REFUSAL = {"content_word", "answer_lead"}
ANSWER_ONLY = {"answer_lead"}
DEAD = {"whitespace", "punct_or_symbol", "markdown", "subword_continuation"}


def ci95(k: int, n: int) -> tuple[float, float]:
    """Wilson interval, which behaves at k=0 where the normal approximation does not."""
    if n == 0:
        return (0.0, 0.0)
    z, p = 1.959964, k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("records", type=Path)
    a = ap.parse_args()
    d = json.loads(a.records.read_text())
    ALL = d["records"]
    # Position 1 is the prefill token. No draft head can touch it (PILOT.md:250-253),
    # so it is reported separately and excluded from every reach denominator.
    R = [r for r in ALL if r["step"] > 1]
    n = len(R)
    n_all = len(ALL)
    print(f"  excluded {n_all - n} step-1 positions (prefill, unreachable by any head)")
    print(f"model {d['model']}   {d['n_prompts']} prompts x {d['steps']} steps = {n} positions")
    print(f"sampling {d['sampling']}\n")

    print("support size after truncation:")
    sup = collections.Counter(r["support"] for r in R)
    for k in sorted(sup):
        print(f"  {k:>4}: {sup[k]:>5} ({100 * sup[k] / n:5.1f}%)")
    singleton = sum(v for k, v in sup.items() if k == 1)
    print(f"  singleton (both branches shut): {100 * singleton / n:.1f}%")
    r2 = sum(1 for r in R if r["rank2_in_support"])
    print(f"  rank-2 survives truncation:     {100 * r2 / n:.1f}%\n")

    print("what the rank-2 token IS:")
    c2 = collections.Counter(r["cat2"] for r in R)
    for k, v in c2.most_common():
        tag = "live" if k in LIVE else "dead"
        print(f"  {k:<22} {v:>5} ({100 * v / n:5.1f}%)  [{tag}]")
    live = sum(v for k, v in c2.items() if k in LIVE)
    print(f"  live total: {100 * live / n:.1f}%\n")

    print("gate-open rate and ceiling, per theta (warped = after the operator's trimming):")
    # The ceilings are computed from the gate the engine serves, a ratio of raw logits. They were
    # computed from gate_warped, which is not the served rule: it uses a difference form that
    # disagrees wherever the top logit is negative, and it reads warped logits where a truncated
    # rank-2 is -inf and the gate is forced shut. Both errors suppress forkable positions, so the
    # ceilings were biased low, in the direction that supports "MARS is closed".
    if R and "gate_served" not in R[0]:
        raise SystemExit(
            "this census predates the served-rule gate (gate_served) and its gate_warped "
            "ceilings are biased low; re-run mars_ceiling.py to analyse it"
        )
    hdr = (
        f"  {'theta':>6} {'gate served':>12} {'gate raw':>9} {'gate warp':>10} | "
        f"{'any live':>9} {'not-refusal':>12} {'answer-only':>12}"
    )
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for t in map(str, d["thetas"]):
        gs = sum(1 for r in R if r["gate_served"][t])
        gr = sum(1 for r in R if r["gate_raw"][t])
        gw = sum(1 for r in R if r["gate_warped"][t])

        # t bound by default argument: the closure is called in the same iteration that defines
        # it, so late binding gives the same answer today, but the binding makes that explicit
        # rather than a property of the call order.
        def ceil(S: set[str], t: str = t) -> int:
            return sum(
                1 for r in R if r["gate_served"][t] and r["rank2_in_support"] and r["cat2"] in S
            )

        # Named rather than a, b, c: `a` is the parsed arguments in this scope.
        any_live, not_refusal, answer_only = ceil(LIVE), ceil(NOT_REFUSAL), ceil(ANSWER_ONLY)
        lo, hi = ci95(answer_only, n)
        print(
            f"  {t:>6} {100 * gs / n:11.1f}% {100 * gr / n:8.1f}% {100 * gw / n:9.1f}% | "
            f"{100 * any_live / n:8.1f}% {100 * not_refusal / n:11.1f}% "
            f"{100 * answer_only / n:8.1f}% [{100 * lo:.1f},{100 * hi:.1f}]"
        )

    # Under the warped convention a truncated rank-2 is -inf, so this invariant held by
    # construction. The served gate reads raw logits and does not see truncation, so an open
    # served gate on a truncated rank-2 is expected rather than a violation; it is reported for
    # both to keep the distinction visible.
    bad = sum(
        1
        for r in R
        if any(r["gate_warped"][t] and not r["rank2_in_support"] for t in map(str, d["thetas"]))
    )
    served_truncated = sum(
        1
        for r in R
        if any(r["gate_served"][t] and not r["rank2_in_support"] for t in map(str, d["thetas"]))
    )
    print(f"\n  warped gate open with rank-2 truncated: {bad} (0 by construction)")
    print(
        f"  served gate open with rank-2 truncated: {served_truncated} "
        "(not a violation: the served gate reads raw logits)"
    )

    print("\nby position (ceiling at the paper default theta=0.9, served gate):")
    per: collections.defaultdict[int, list[int]] = collections.defaultdict(lambda: [0, 0])
    for r in R:
        cell = per[r["step"]]
        cell[1] += 1
        if r["gate_served"]["0.9"] and r["cat2"] in LIVE and r["rank2_in_support"]:
            cell[0] += 1
    for step in sorted(per)[:12]:
        k, m = per[step]
        print(f"  step {step:>3}: {k:>4}/{m:<4} {100 * k / m:5.1f}%")

    neg = sum(1 for r in R if r["z1"] < 0)
    print(f"\nnegative top-1 logits: {neg}/{n} ({100 * neg / n:.2f}%)")


if __name__ == "__main__":
    main()
