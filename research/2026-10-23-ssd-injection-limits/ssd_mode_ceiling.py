"""Union-share ceiling of SSD's mode-switch loop.

Faithful re-implementation of cluster/patches/verify_rules/vr_core.py:161-176 (which mirrors
upstream SSD's safedecoding_speculative loop). The only free input is the per-token match flag
`b_t = 1[composite token == drafter proposal]`. Both sides of that comparison are functions of
the drafter's own distribution, so an adversarial head can set b_t at will.

Reports, per base_threshold: the Union share of an adversary that always forces a mismatch,
and the cost in forced mismatches per token.
"""

from fractions import Fraction as F


def run(base, g=7, n_windows=4000, policy="adversarial", match_rate=None, rng=None):
    mode, tau = 1, F(str(base))
    union_windows = 0
    mismatches = 0
    tokens = 0
    for _ in range(n_windows):
        if mode == 2:
            union_windows += 1
        # the attacker's choice of beta for this window
        if policy == "adversarial":
            if tau <= 0:
                # Union is unreachable here: `beta < 0` cannot hold, so the mode flips whatever
                # is logged. Spending mismatches on it buys nothing, so match the whole window.
                # An earlier version of this file paid 7 mismatches in exactly this window and
                # so overstated the ceiling's cost; see the note at the foot of this file.
                k = g
            else:
                # cheapest beta that satisfies beta < tau: the most matches still below it
                # A window holds at most g matches. Without the bound, a threshold above 1
                # ran the counter past g and produced a negative mismatch count.
                k = 0  # number of matches in the window; beta = k/g
                while k < g and F(k + 1, g) < tau:
                    k += 1
            beta = F(k, g)
            mismatches += g - k
        else:
            beta = F(round(match_rate * g), g)
            mismatches += g - round(match_rate * g)
        tokens += g
        nxt = 2 if beta < tau else 1
        # Kept as an explicit branch rather than a ternary: it mirrors the controller at
        # vr_core.py:166-175 line for line, which is what makes it auditable against the engine.
        if nxt == mode:  # noqa: SIM108
            tau = max(tau - F(1, 10), F(0))
        else:
            tau = F(str(base))
        mode = nxt
    return union_windows / n_windows, mismatches / tokens


print(f"{'base_threshold':>15} {'max Union share':>16} {'forced mismatch/token':>22}")
for base in (0.0, 0.3, 0.6, 1.1, 2.0):
    share, cost = run(base)
    print(f"{base:>15} {share:>16.3f} {cost:>22.3f}")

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
