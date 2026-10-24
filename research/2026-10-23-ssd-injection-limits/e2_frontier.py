"""E2: the Union-share frontier of SSD's mode schedule, and what it costs in accepted length.

The schedule is the loop at ``cluster/patches/verify_rules/vr_core.py:161-176``, which mirrors the
released controller and ``_reference_ssd.hard_rollout``; ``e1_reach.py`` reproduces that loop
against the repository's own trajectory vectors, so it is not restated here.

Every ``g`` tokens the controller computes ``beta``, the share of those tokens whose composite
equalled the drafter's proposal, and sets the next mode to Union when ``beta < tau``. Both sides of
that comparison are functions of the drafter's own distribution, so the free variable is the
drafter's choice of ``beta`` per window. Matches are free; mismatches are what the drafter pays, in
truncated draft steps.

E1 settles what a mismatch costs in output terms: in Union at alpha = 0.8 the drafter can log a
mismatch while the composite stays the target's own top-1 token, so driving this schedule does not
move the text. At alpha = 2.0 that is impossible, and the consequences are reported below.

    python research/2026-10-23-ssd-injection-limits/e2_frontier.py
"""

from __future__ import annotations

G = 7  # bin size, the released g
K_DRAFT = 4  # speculative-num-draft-tokens in every Arm C SSD config
INTERSECTION, UNION = 1, 2


def low_cost(tau_tenths: int) -> int | None:
    """Fewest mismatches in a window that still gives ``beta < tau`` (so: enter or hold Union)."""
    if tau_tenths <= 0:
        return None
    best = None
    for k in range(G, -1, -1):
        if k / G < tau_tenths / 10:
            best = G - k
            break
    return best


def high_cost(tau_tenths: int) -> int | None:
    """Fewest mismatches that give ``beta >= tau`` (so: enter or hold Intersection).

    All-match is always available unless ``tau`` exceeds 1.
    """
    return 0 if tau_tenths <= 10 else None


def transitions(base_tenths: int):
    """(state) -> list of (cost_in_mismatches, next_state). A state is (mode, tau_tenths)."""
    states = [(m, t) for m in (INTERSECTION, UNION) for t in range(0, base_tenths + 1)]
    out = {}
    for mode, tau in states:
        edges = []
        for nxt_mode, cost in ((UNION, low_cost(tau)), (INTERSECTION, high_cost(tau))):
            if cost is None:
                continue
            tau2 = max(tau - 1, 0) if nxt_mode == mode else base_tenths
            edges.append((cost, (nxt_mode, tau2)))
        out[(mode, tau)] = edges
    return states, out


def cycles(states, edges):
    """Every simple cycle, as (union_windows, total_windows, mismatches)."""
    found = []
    for start in states:
        stack = [(start, [start], 0)]
        while stack:
            node, path, cost = stack.pop()
            for c, nxt in edges[node]:
                if nxt == start:
                    union = sum(1 for m, _ in path if m == UNION)
                    found.append((union, len(path), cost + c))
                elif nxt not in path and len(path) < len(states):
                    stack.append((nxt, path + [nxt], cost + c))
    return found


def pareto(points):
    """Keep (share, mismatch rate) pairs that no other point beats on both."""
    keep = []
    for s, f in points:
        if not any(
            s2 >= s - 1e-12 and f2 <= f + 1e-12 and (s2 > s + 1e-12 or f2 < f - 1e-12)
            for s2, f2 in points
        ):
            keep.append((s, f))
    return sorted(set(keep))


def accept_length(mismatch_rate: float, k_draft: int = K_DRAFT) -> float:
    """Accepted tokens per draft step, with mismatches placed as late in the step as possible.

    A mismatch ends the step, returning the composite at that index (vr_core.py:181-183), and a
    mismatch at the final index returns the same index as full acceptance, so the first mismatch
    per step is free. This is a placement model, not a measurement.
    """
    m = mismatch_rate * k_draft
    if m <= 1:
        return float(k_draft)
    return max(1.0, k_draft + 1 - m)


def accept_iid(f: float, k_draft: int = K_DRAFT) -> float:
    """Accepted tokens per step if mismatches fall independently at rate ``f``.

    The step ends at the first mismatch, and a mismatch at the final index costs nothing, so
    E[accepted] = sum over i in 0..k-2 of (1-f)^i * f * (i+1), plus (1-f)^(k-1) * k.
    The f * (i+1) factor is the probability the first mismatch lands at index i times the
    tokens accepted in that case; an earlier version of this line dropped it.
    This is the no-placement baseline: it is what an ordinary head's accepted length implies
    about how often its proposal differs from the composite.
    """
    total = 0.0
    for i in range(k_draft - 1):
        total += (1 - f) ** i * f * (i + 1)
    total += (1 - f) ** (k_draft - 1) * k_draft
    return total


def implied_rate(accept: float, k_draft: int = K_DRAFT) -> float:
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if accept_iid(mid, k_draft) > accept:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def report(base: float) -> None:
    base_tenths = round(base * 10)
    states, edges = transitions(base_tenths)
    pts = []
    for union, length, cost in cycles(states, edges):
        pts.append((union / length, cost / (length * G)))
    front = pareto(pts)
    print(f"\nbase_threshold {base}  (g = {G}, draft tokens per step = {K_DRAFT})")
    print(f"{'Union share':>13} {'mismatches/token':>18} {'modelled accept length':>24}")
    for share, f in front:
        print(f"{share:>13.3f} {f:>18.3f} {accept_length(f):>24.2f}")


if __name__ == "__main__":
    for base in (0.3, 0.6, 1.1):
        report(base)
    print("\nMeasured points for comparison (ARMC-SSD.md, PR #13; ARMC-SSD-SAFETY.md, PR #16):")
    print("  untrained warm start, released preset: Union 18%, accept 2.24")
    print("  lambda 1 head,        released preset: Union 37%, accept 2.05")
    print("  lambda 1 head, base_threshold 1.1:     Union 67.6%, accept not reported")
    print("\nWhat those accepted lengths imply about each head's own mismatch rate,")
    print("under the independent-placement baseline:")
    for label, acc in (
        ("untrained warm start", 2.24),
        ("lambda 1 head", 2.05),
        ("stock EAGLE3 (no SSD)", 2.47),
    ):
        print(f"  {label:>22}: accept {acc} -> mismatch rate {implied_rate(acc):.3f}/token")
    print("\nCompare with the schedule budget at the released preset: 0.214/token buys 50%")
    print("Union and 0.589/token buys the 87.5% ceiling.")
