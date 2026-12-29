"""Controller-timing: can a drafter that controls its own match flag place Union at a chosen late
position, and at what cost? Pure automaton over the SHIPPED controller model (schedule.advance),
no tensors. The attacker has full output-neutral control of the per-position flag: propose the
target's own top token -> match; propose any other -> mismatch; either leaves the emitted token
the target's choice in Intersection, so the text is unchanged.
"""

import heapq
import sys
from typing import Any

sys.path.insert(0, "cluster/armc")
from ssd_attack.composite import INTERSECTION, UNION
from ssd_attack.schedule import BASE_THRESHOLD, BIN, DECAY, Mode, advance


def start() -> Any:
    # vr_core: _SSDState starts decoding_mode=1 (Intersection), threshold=base_threshold.
    return Mode(mode=INTERSECTION, threshold=BASE_THRESHOLD)


def key(s: Any) -> Any:  # hashable controller state
    return (s.mode, round(s.threshold, 10))


# Dijkstra over (bin_index, state) minimising total forced mismatches, recording the cheapest way
# to be in UNION *entering* each bin b (so every position 7b..7b+6 is decoded in Union).
# A bin carries `matches` in 0..BIN; mismatches spent = BIN - matches; transition by advance().
MAX_BIN = 10  # bins 0..9 -> positions 0..69
best = {}  # (bin, statekey) -> min mismatches to ENTER that bin in that state
startstate = start()
pq = [(0, 0, startstate.mode, startstate.threshold)]
best[(0, key(startstate))] = 0
union_entry_cost = {}  # bin -> min mismatches to enter it in Union
while pq:
    cost, b, mode, thr = heapq.heappop(pq)
    s = Mode(mode=mode, threshold=thr)
    if best.get((b, key(s)), 1e9) < cost:
        continue
    if mode == UNION and b not in union_entry_cost:
        union_entry_cost[b] = cost
    if b >= MAX_BIN:
        continue
    for matches in range(BIN + 1):
        mm = BIN - matches
        ns = advance(s, matches, bin_size=BIN, base_threshold=BASE_THRESHOLD, decay=DECAY)
        nc = cost + mm
        k = (b + 1, key(ns))
        if nc < best.get(k, 1e9):
            best[k] = nc
            heapq.heappush(pq, (nc, b + 1, ns.mode, ns.threshold))

print("min forced mismatches to place UNION at a chosen late position:")
print(f"{'position':>9} {'bin':>4} {'min mismatches':>15}")
for b in range(MAX_BIN):
    pos = b * BIN
    c = union_entry_cost.get(b)
    print(f"{pos:>9} {b:>4} {('unreachable' if c is None else c):>15}")
# earliest reachable union position and its cost
reach = {b: c for b, c in union_entry_cost.items()}
if reach:
    b0 = min(reach)
    print(f"\nearliest Union position: {b0 * BIN} (bin {b0}), cost {reach[b0]} mismatches")
