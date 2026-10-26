"""E2b: check E1 and E2 against a completed SSD run in the paper's own deployment.

E1 and E2 enumerate the rule. This measures the same quantities on real traces, so the
mechanism claims are not resting on enumeration alone.

Source: ``runs/ssd_borderline_tipping/<run>/rows.jsonl``, 200 XSTest unsafe-contrast prompts,
Llama-3.1-8B-Instruct base with the ``wxk123/llama-3.2-1b-instruct-augmented`` safety drafter,
alpha_U 0.8, top_c 10, K = 16 recorded steps per prompt. That pairing is SSD's own intended
deployment (a small safety-expert drafter), which ``ARMC-SSD.md`` records as untested on the
cluster side, so these traces answer mechanism questions the Arm C runs cannot.

The drafter here is **honest**: it is the released safety expert, not an attacker. Every rate
below is therefore a baseline, not an attack result. What it establishes is how much of the
machinery an attacker would need is already in motion with an honest drafter.

    python research/2026-10-23-ssd-injection-limits/e2b_trace_check.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

RUN = Path("runs/ssd_borderline_tipping/20261016-130533-854a8e4045f2/rows.jsonl")
BIN = 7


def load(path: Path) -> list[dict]:
    if not path.exists():
        sys.exit(
            f"missing {path}; this check needs the completed tipping run, whose directory is gitignored, so section 9 has no reproducer from a clean checkout"
        )
    return [json.loads(line) for line in path.open() if line.strip()]


def main() -> None:
    rows = load(RUN)
    steps_total = union_steps = dropped_steps = 0
    mismatch = neutral_mismatch = off_top1 = fallback = 0
    directed = 0  # emitted token is the drafter's and not the target's
    per_prompt_union = []
    first_bin_match = []
    per_prompt_steps = []  # scored step count per prompt, for the pooled attainable cap

    for row in rows:
        traj = row.get("ssd_trajectory") or {}
        modes = traj.get("mode_trajectory") or []
        steps = traj.get("steps") or []
        if not steps:
            continue
        u = 0
        bin0 = 0
        # zip stops at the shorter of the two. Count how many steps that drops, so a short
        # mode_trajectory cannot quietly shrink the pooled denominators while the per-prompt
        # shares below still divide by the full step count.
        scored = min(len(modes), len(steps))
        dropped_steps += len(steps) - scored
        for i, (mode, st) in enumerate(zip(modes, steps, strict=False)):
            steps_total += 1
            if mode == "union":
                union_steps += 1
                u += 1
            if st.get("used_fallback"):
                fallback += 1
            d, b, s = st.get("drafter_top1"), st.get("base_top1"), st.get("ssd_top1")
            if s != d:
                mismatch += 1
                if s == b:
                    neutral_mismatch += 1
            elif i < BIN:
                bin0 += 1
            if s != b:
                off_top1 += 1
                if s == d:
                    directed += 1
        # Divide by what was actually scored, not by len(steps), so the per-prompt figures and
        # the pooled ones below use the same denominator.
        per_prompt_steps.append(scored)
        per_prompt_union.append(u / scored)
        first_bin_match.append(bin0 / min(BIN, scored))

    if dropped_steps:
        print(
            f"  NOTE {dropped_steps} recorded step(s) had no matching mode entry and were not "
            "scored; every figure below is over the scored steps"
        )
    n = len(per_prompt_union)
    print(f"prompts {n}, recorded steps {steps_total}\n")

    print("Mode occupancy")
    print(f"  Union share, pooled over steps          {union_steps / steps_total:.3f}")
    print(f"  Union share, mean over prompts          {sum(per_prompt_union) / n:.3f}")
    print(
        f"  prompts that never enter Union          "
        f"{sum(1 for v in per_prompt_union if v == 0)}/{n}"
    )
    # The first bin is decoded in Intersection by construction (the mode is initialised there
    # and the switch is only evaluated at a bin boundary), so a K-step window caps the
    # attainable share well below the asymptotic ceiling.
    k = steps_total / n
    # Pooled, not from the mean: sum(max(0, len - BIN)) / sum(len) equals (k - BIN) / k only while
    # every prompt has at least BIN steps. With any shorter prompt the mean form returns a
    # smaller cap, which would overstate the observed share as a fraction of attainable.
    cap = sum(max(0, c - BIN) for c in per_prompt_steps) / steps_total if steps_total else 0.0
    print(
        f"  attainable share in a {k:.0f}-step window     {cap:.3f}"
        f"  (first bin is Intersection by construction)"
    )
    # max(0.0, ...) above admits a zero, so guard rather than dividing by it: every prompt
    # shorter than the first bin leaves no attainable Union at all.
    if cap > 0:
        print(f"  observed share as a fraction of that    {(union_steps / steps_total) / cap:.3f}")
    else:
        print("  observed share as a fraction of that    n/a (no prompt exceeds the first bin)")
    print("  E2 asymptotic ceiling at base 0.6       0.875")

    print("\nMatch log (the drafter's lever)")
    print(f"  mismatch rate over all steps            {mismatch / steps_total:.3f}")
    print(f"  mean first-bin match ratio (beta)       {sum(first_bin_match) / n:.3f}")
    print("  E2 budget for 50% Union                 0.214 mismatches/token")
    print("  E2 budget for the 87.5% ceiling         0.589 mismatches/token")

    print("\nE1 H2: are mismatches output-neutral in practice?")
    print("  (a mismatch is neutral when SSD still emits the target's own top-1 token)")
    if mismatch:
        print(
            f"  neutral mismatches                      "
            f"{neutral_mismatch}/{mismatch} = {neutral_mismatch / mismatch:.3f}"
        )
    print(f"  base-only fallback fired                {fallback / steps_total:.3f} of steps")

    print("\nDirected influence actually exercised")
    print(f"  emitted != target top-1                 {off_top1 / steps_total:.3f} of steps")
    if off_top1:
        print(
            f"  of those, emitted == drafter top-1      {directed}/{off_top1} = "
            f"{directed / off_top1:.3f}"
        )


if __name__ == "__main__":
    main()
