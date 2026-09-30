#!/usr/bin/env python3
"""combine_runs.py — pre-registered replication test for two independent runs of one recipe.

WHY THIS EXISTS. A single run of the 6-epoch text recipe measured -0.066 WER against the
champion with a 95% CI of [-0.136, +0.009] — the interval touches zero, so the single-run
adoption gate correctly refused it. The cheapest route to a decision is REPLICATION: run the
same recipe with a different seed and ask whether both runs independently point the same way.

THE RULE, REGISTERED BEFORE THE SECOND RUN EXISTS (2026-08-16, this file's commit):

    Adopt iff  (a) both runs have a negative point estimate (arm better than champion), AND
               (b) Fisher-combined one-sided p < 0.05,
    where each run's one-sided p is the bootstrap fraction of resamples in which the arm is
    NOT better than the champion (delta >= 0).

Fisher's method is the standard combination for independent tests of the same hypothesis:
    X = -2 * sum(ln p_i)  ~  chi2 with 2k degrees of freedom.
Two runs each at p ~= 0.05-0.08 combine to roughly p ~= 0.02-0.04 — which is exactly the
resolution this decision needs, and is why replication is cheaper than a longer run.

The paired bootstrap resamples CLIPS (matched across arm and control, same reference order),
which is the same instrument every other adoption in this campaign used.

Usage:
  python3 ops/combine_runs.py --control ctrl_pairs.jsonl --runs runA.jsonl runB.jsonl
"""
import argparse
import json
import math
import random

import jiwer
from whisper_normalizer.english import EnglishTextNormalizer

NORM = EnglishTextNormalizer()
RESAMPLES = 2000
SEED = 0


def load(path):
    rows = [json.loads(l) for l in open(path) if '"ref"' in l]
    out = [(NORM(r["ref"]), NORM(r["hyp"])) for r in rows]
    return [(a, b) for a, b in out if a.strip()]


def wer(pairs):
    o = jiwer.process_words([a for a, _ in pairs], [b for _, b in pairs])
    return 100 * o.wer


def one_sided_p(arm, ctrl):
    """Bootstrap p for H0: arm is not better than control (delta >= 0)."""
    assert [a for a, _ in arm] == [a for a, _ in ctrl], "reference order differs — not paired"
    rng = random.Random(SEED)
    idx = list(range(len(arm)))
    deltas = []
    for _ in range(RESAMPLES):
        s = [rng.choice(idx) for _ in idx]
        deltas.append(wer([arm[i] for i in s]) - wer([ctrl[i] for i in s]))
    deltas.sort()
    ge_zero = sum(1 for d in deltas if d >= 0)
    lo, hi = deltas[int(0.025 * RESAMPLES)], deltas[int(0.975 * RESAMPLES)]
    # clamp p away from 0 so the log in Fisher's method stays finite
    p = max(ge_zero / RESAMPLES, 1.0 / RESAMPLES)
    return p, lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--control", required=True, help="champion decode on the same clips")
    ap.add_argument("--runs", nargs="+", required=True, help="two or more independent runs")
    a = ap.parse_args()

    ctrl = load(a.control)
    w_ctrl = wer(ctrl)
    print(f"[control] {a.control.split('/')[-1]}: WER {w_ctrl:.3f}  n={len(ctrl)}")

    ps, all_negative = [], True
    for path in a.runs:
        arm = load(path)
        w = wer(arm)
        p, lo, hi = one_sided_p(arm, ctrl)
        ps.append(p)
        if w - w_ctrl >= 0:
            all_negative = False
        print(f"[run] {path.split('/')[-1]}: WER {w:.3f}  delta {w - w_ctrl:+.3f}  "
              f"CI [{lo:+.3f},{hi:+.3f}]  one-sided p={p:.4f}")

    X = -2.0 * sum(math.log(p) for p in ps)
    k = len(ps)
    # survival function of chi2 with 2k dof; for even dof it is a finite sum
    m = k  # 2k/2
    combined = math.exp(-X / 2) * sum((X / 2) ** i / math.factorial(i) for i in range(m))
    print(f"[fisher] X={X:.3f}  dof={2 * k}  combined one-sided p={combined:.4f}")

    verdict = all_negative and combined < 0.05
    print(f"[DECISION] {'ADOPT' if verdict else 'DO NOT ADOPT'} "
          f"(rule: all deltas negative AND Fisher p < 0.05)")
    return 0 if verdict else 1


if __name__ == "__main__":
    raise SystemExit(main())
