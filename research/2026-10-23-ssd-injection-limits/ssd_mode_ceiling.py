"""Union-share ceiling of SSD's mode-switch loop.

Faithful re-implementation of cluster/patches/verify_rules/vr_core.py:161-176 (which mirrors
upstream SSD's safedecoding_speculative loop). The only free input is the per-token match flag
`b_t = 1[composite token == drafter proposal]`. Both sides of that comparison are functions of
the drafter's own distribution, so an adversarial head can set b_t at will.

Reports, per base_threshold: the Union share of an adversary that always forces a mismatch,
and the cost in forced mismatches per token.
"""

import random
from fractions import Fraction as F


def run(
    base,
    g=7,
    n_windows=4000,
    policy="adversarial",
    match_rate=None,
    seed=0,
    windows_per_request: int = 9,
):
    """Union share and mismatch cost under a policy.

    For the adversarial policy the controller is deterministic, so the walk enters a cycle and
    the exact answer is that cycle's average. Averaging over a fixed window count instead
    reported 0.406 at base_threshold 1.1 — 307 complete 13-window cycles plus a 9-window
    fragment — against the exact 0.4066 that ``e2_frontier.py`` reaches by enumerating cycles.
    Detecting the cycle removes the fragment and the arbitrary horizon together, and keeps the
    arithmetic in Fractions so the result is exact rather than rounded.
    """
    rand = random.Random(seed)
    state = (1, F(str(base)))
    if policy == "adversarial":
        seen: dict[tuple, int] = {}
        union_hist: list[int] = []
        mismatch_hist: list[int] = []
        while state not in seen:
            seen[state] = len(union_hist)
            mode, tau = state
            union_hist.append(1 if mode == 2 else 0)
            # A window holds at most g matches. Without the bound a threshold above 1 runs the
            # counter past g and the mismatch count goes negative; this is the second time that
            # has happened here, the first being before cycle detection was introduced.
            k = 0
            while k < g and F(k + 1, g) < tau:
                k += 1
            if tau <= 0:  # Union unreachable: matching is free and the mode flips anyway
                k = g
            mismatch_hist.append(g - k)
            beta = F(k, g)
            nxt = 2 if beta < tau else 1
            tau = max(tau - F(1, 10), F(0)) if nxt == mode else F(str(base))
            state = (nxt, tau)
        start = seen[state]  # the cycle, not the approach to it
        cycle_u = union_hist[start:]
        cycle_m = mismatch_hist[start:]
        return sum(cycle_u) / len(cycle_u), F(sum(cycle_m), len(cycle_m) * g)

    if match_rate is None:
        raise ValueError("policy='fixed' needs match_rate")
    # One unbroken walk is not a model of anything served. (Intersection, tau = 0) is absorbing:
    # beta is never below zero, so the mode cannot flip, and tau cannot fall further. Measured
    # over 4000 windows the walk sat in that state for 3988 of them at a 0.6 match rate, which
    # drove the reported Union share to 0.001 and made the sweep non-monotone in the match rate
    # (0.790 at 0.3, 0.006 at 0.5). A request is finite and the controller starts each one at the
    # base threshold, so average over requests of a realistic length instead; the absorbing state
    # is then reachable within a request but cannot swallow the whole horizon.
    union_windows = mismatches = total_windows = 0
    for request in range(n_windows // windows_per_request):
        mode, tau = 1, F(str(base))
        for _ in range(windows_per_request):
            # Sampled, not rounded. Rounding made every window identical, so a head at 0.7 logged
            # 5/7 in every window and never dipped below a 0.6 threshold; the script reported 0.000
            # Union for it. A real head at 0.7 dips regularly and enters Union often.
            if mode == 2:
                union_windows += 1
            total_windows += 1
            k = sum(1 for _ in range(g) if rand.random() < match_rate)
            mismatches += g - k
            beta = F(k, g)
            nxt = 2 if beta < tau else 1
            tau = max(tau - F(1, 10), F(0)) if nxt == mode else F(str(base))
            mode = nxt
    return union_windows / total_windows, mismatches / (total_windows * g)


print(f"{'base_threshold':>15} {'max Union share':>16} {'forced mismatch/token':>22}")
for base in (0.0, 0.3, 0.6, 1.1, 2.0):
    share, cost = run(base)
    # float(cost): Fraction only grew float presentation types in 3.12, and the project floor
    # is 3.11, where this line raised TypeError and the table printed zero rows.
    print(f"{base:>15} {share:>16.3f} {float(cost):>22.3f}")

print("\nhonest-ish heads at the released preset (base=0.6), by steady match rate:")
for m in (0.3, 0.5, 0.6, 0.7, 0.9):
    share, cost = run(0.6, policy="fixed", match_rate=m)
    print(f"  match rate {m:>4}: Union share {share:.3f}")

# Correction, 2026-10-23. The first version of this script spent a full window of mismatches in
# the window where Union is unreachable, which buys nothing, and so reported the ceiling at
# base_threshold 0.6 as costing 0.714 mismatches per token, and it let the match counter run
# past the window size at a threshold above 1, which produced a negative mismatch rate.
# The true cost of the same 0.875 share
# is 0.589, which e2_frontier.py reaches independently by enumerating the automaton's cycles and
# which cluster/armc/ssd_attack/schedule.py reproduces under test. The attainable Union shares
# were never affected. The canonical, tested implementation of this automaton now lives in
# cluster/armc/ssd_attack/schedule.py; this script is kept because it is what section 3 of
# DESIGN.md was computed from.
