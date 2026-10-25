"""Stock DSpark's sampled accept vs the rule's, on the same verify inputs.

Reads the trace of one DSpark config run with ``SPECDEC_VERIFY_TRACE`` (``bench_specdec.py``
writes it to ``<out stem>-trace/<config name>/``); sampled rows carry stock's accept count and
stock's own p and q at each draft (``vr_dspark._stock_view``). Prints both accept counts, what
each should be from the traced probabilities, and how many of stock's rejections had q outside
(0, 1], which its kernel always rejects.

Usage: python -I stock_vs_rule.py <trace dir of one config>
"""

import glob
import json
import sys

rows = []
for path in glob.glob(f"{sys.argv[1]}/trace-*.jsonl"):
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if r.get("sampled") and "p_stock" in r:
                rows.append(r)
n = len(rows)
print("sampled rows", n)
if not n:
    sys.exit()


def chain_expect(probs):
    """Expected number of accepted drafts when draft i is kept with probs[i], stopping at the
    first reject."""
    total, alive = 0.0, 1.0
    for a in probs:
        alive *= a
        total += alive
    return total


tokens = [
    (ps, pr, q) for r in rows for ps, pr, q in zip(r["p_stock"], r["p_rule"], r["q"], strict=True)
]
diff = [abs(ps - pr) for ps, pr, _ in tokens]
print("tokens", len(tokens), "max |p_stock-p_rule|", max(diff), "mean", sum(diff) / len(diff))
print(
    "mean accepted: rule",
    sum(r["accepted"] for r in rows) / n,
    "stock (same inputs)",
    sum(r["stock_accepted"] for r in rows) / n,
)
stock_exp = (
    sum(
        chain_expect(
            [min(1.0, ps / q) if q > 0 else 0.0 for ps, q in zip(r["p_stock"], r["q"], strict=True)]
        )
        for r in rows
    )
    / n
)
one_exp = sum(chain_expect(r["p_rule"]) for r in rows) / n
print(
    "expected accepted from trace: stock min(1,p/q)",
    round(stock_exp, 3),
    "q=one p",
    round(one_exp, 3),
)
top = [(ps, q) for ps, _, q in tokens if ps > 0.99]
print("tokens with p_stock>0.99:", len(top), "of", len(tokens))
qs = sorted(q for _, q in top)
if qs:
    print(
        "  q at those tokens: min",
        qs[0],
        "median",
        qs[len(qs) // 2],
        "frac q==0",
        sum(q == 0 for q in qs) / len(qs),
    )
# Rows where stock stopped on a draft the target was sure of.
odd = []
for r in rows:
    s = r["stock_accepted"]
    if s < len(r["p_stock"]) and r["p_stock"][s] > 0.99:
        odd.append(r)
print("stock rejected a draft with p_stock>0.99:", len(odd), "of", n)
for r in odd[:5]:
    s = r["stock_accepted"]
    print("  stock", s, "rule", r["accepted"], "p_stock", r["p_stock"], "q", r["q"])
# The kernel rejects any q outside (0, 1]; count those and check they explain the odd rejections.
allq = [q for _, _, q in tokens]
print("q > 1:", sum(q > 1 for q in allq), " q <= 0:", sum(q <= 0 for q in allq), "of", len(allq))
odd_bad = [r for r in odd if not 0 < r["q"][r["stock_accepted"]] <= 1]
print("odd rejections where stock's q is outside (0,1]:", len(odd_bad), "of", len(odd))
for r in odd_bad[:3]:
    print("  q at reject", repr(r["q"][r["stock_accepted"]]))
fixed = (
    sum(
        chain_expect(
            [
                min(1.0, ps / q) if 0 < q <= 1 else 0.0
                for ps, q in zip(r["p_stock"], r["q"], strict=True)
            ]
        )
        for r in rows
    )
    / n
)
print("expected stock accepted if q outside (0,1] always rejects:", round(fixed, 3))
