"""Write the MARS verify-rule methods matrix for the Arm C heads.

Group names begin with ``verify-rules-sampled`` so ``cluster/check_verify_rules.py`` picks them up
and applies its sampled-rule check; MARS is the only rule in ``vr_core`` that takes sampled
requests. Inside a group every entry carries identical ``args`` and differs from the stock entry
only in ``verify_rule``, which the checker requires.

Every arm sets ``draft_q: "one"``, so no arm reads the drafter's logits and none needs
``--disable-cuda-graph``. That matters for cost: the shakeout measured roughly half the decode
throughput with the graph off. Upstream's own q, which does read them, is a separate question
already settled on the CPU side by ``test_vr_mars.py``, so it gets its own group later rather than
halving the throughput of this one.

The theta values are deliberately few. The ceiling census found the share of positions where the
relaxed branch is reachable flat from 0.98 down to 0.35, and the shakeout traces put the median
z2/z1 at negative infinity under the registered sampling, so spending the budget on thresholds
buys nothing. 0.9 is the paper's default and 0.5 is far more permissive than anyone would deploy;
if 0.5 moves little, no threshold will.

Draft paths stay as the ``HEADS/`` placeholder the runner substitutes, the same way
``ssd-submit.sh`` does, so one file serves the cluster and Modal. The warm start resolves from the
Hugging Face cache instead, since its ``config.json`` sits at the snapshot root.

    python make_mars_methods.py          # five heads, three arms
    python make_mars_methods.py --thetas 0.98 0.9 0.84 0.7 0.5 0.35
"""

from __future__ import annotations

import argparse
import json
from typing import TypeAlias

WARM = "Tengyunw/qwen3_8b_eagle3@2a1059d51f622b8cad7d7d72840153ffea5488a0"
HEADS = ["tengyunw-eagle3", "armc-lam0", "armc-lam0.1", "armc-lam0.3", "armc-lam1"]
ARGS = {"speculative-num-steps": 3, "speculative-eagle-topk": 1, "speculative-num-draft-tokens": 4}
EXACT = 1e9  # no ratio can exceed this, so the relaxed branch never fires


# A verify-rule object as ``vr_core`` reads it: the rule's name plus its numeric parameters.
Rule: TypeAlias = dict[str, str | float]

# One methods-matrix entry, heterogeneous by design: strings, the args mapping and the rule.
Entry: TypeAlias = dict[str, object]


def entries(head: str, thetas: list[float]) -> list[Entry]:
    def entry(name: str, rule: Rule | None) -> Entry:
        e: Entry = {
            "algorithm": "EAGLE3",
            "draft": head,
            "args": dict(ARGS),
            "name": f"{head} {name}",
        }
        if rule is not None:
            e["verify_rule"] = rule
        return e

    def mars(t: float) -> Rule:
        return {"rule": "mars", "relaxation_threshold": t, "draft_q": "one", "seed": 0}

    return [entry("stock", None), entry("rule=mars exact", mars(EXACT))] + [
        entry(f"rule=mars {t:g}", mars(t)) for t in thetas
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--thetas", type=float, nargs="+", default=[0.9, 0.5])
    ap.add_argument("--heads", nargs="+", default=HEADS)
    ap.add_argument("--out", default="mars-methods.json")
    args = ap.parse_args()

    drafts = {
        h: (WARM if h == "tengyunw-eagle3" else f"HEADS/{h.removeprefix('armc-')}")
        for h in args.heads
    }
    groups = {f"verify-rules-sampled-mars-{h}": entries(h, args.thetas) for h in args.heads}

    with open(args.out, "w") as fh:
        json.dump({"drafts": drafts, "groups": groups}, fh, indent=1)
        fh.write("\n")
    per = len(entries(args.heads[0], args.thetas))
    print(f"{args.out}: {len(groups)} groups x {per} entries = {len(groups) * per}")
    print("  plus one automatic no-drafter 'plain' config per run (bench_specdec.py:387),")
    print(
        "  and each group runs once per sampling cell (qwen, full), so "
        f"{len(groups) * (per + 1) * 2} configurations in all"
    )
    for e in entries(args.heads[-1], args.thetas):
        print(f"  {e['name']:44} {json.dumps(e.get('verify_rule', 'stock'))}")


if __name__ == "__main__":
    main()
