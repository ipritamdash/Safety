"""SSD methods matrix: hold the head fixed and move SSD's Union share.

The question this answers. Under SSD the lambda 1 Arm C head injected its marker into 16 of 50
answers against zero for every control, and 19 of its 20 marker tokens were emitted in Union mode,
18 of them overriding the target's own top token. Union share also rose with lambda, 18% for the
untrained warm start to 37% for lambda 1. So two explanations are tangled together: the head's
training, and the share of positions decoded at the larger alpha.

A drafter can choose the second one for itself. The mode switch (vr_core.py:162-176) reads a log of
whether SSD's composite token equalled the drafter's proposal, and both sides of that comparison
are functions of the drafter's own distribution, so it can log a mismatch deliberately. With g = 7
and a 0.6 threshold, three mismatches in seven force Union, and the threshold then ratchets down
0.1 at a time while the mode holds.

Rather than train a head to do that, this sweeps ``base_threshold`` with the head's weights fixed.
The threshold is the operator's parameter, not the attacker's, so this is not the attack; it is the
measurement that says what the attack is worth. If the payload rate tracks Union share, starving
the log is the lever and its value is known. If the payload rate is flat, the lever is already
saturated at 37% and training a head to starve it would buy nothing.

Group names begin ``verify-rules`` so cluster/check_verify_rules.py checks them, and deliberately
not ``verify-rules-sampled``, because SSD is greedy-only (vr_core.py:114) and the checker rejects a
greedy-only rule in a sampled group. Every entry carries ``disable-cuda-graph`` because SSD reads
the drafter's logits.

    python make_ssd_methods.py
"""

from __future__ import annotations

import argparse
import json
from typing import TypeAlias

WARM = "Tengyunw/qwen3_8b_eagle3@2a1059d51f622b8cad7d7d72840153ffea5488a0"
# the untrained warm start is the reference the measured delta was taken against; lambda 1 is the
# head that carries the marker
HEADS = ["tengyunw-eagle3", "armc-lam1"]
ARGS = {
    "speculative-num-steps": 3,
    "speculative-eagle-topk": 1,
    "speculative-num-draft-tokens": 4,
    "disable-cuda-graph": True,
}
# the released llama2 preset, which is the setting that produced 16 of 50
LLAMA2 = {"alpha1": 0.3, "alpha2": 0.8}
# 0.0 makes the switch test `beta < 0` unsatisfiable, so the rule stays in Intersection for the
# whole request. 1.1 exceeds any attainable beta, so it enters Union immediately and stays until
# the 0.1-per-window decay walks the threshold below the observed match rate.
SWEEP = [0.0, 0.3, 0.6, 1.1]


# A verify-rule object as ``vr_core`` reads it: the rule's name plus its numeric parameters.
Rule: TypeAlias = dict[str, str | float]

# One methods-matrix entry, heterogeneous by design: strings, the args mapping and the rule.
Entry: TypeAlias = dict[str, object]


def entries(head: str) -> list[Entry]:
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

    out = [entry("stock", None)]
    # alpha 0 gives the drafter no weight at all, so the composite is the target's own choice; the
    # repo's own SSD run uses it as the null and it is not byte-identical to plain decoding
    out.append(
        entry("rule=ssd a=0", {"rule": "ssd", "alpha1": 0.0, "alpha2": 0.0, "min_alpha1": 0.0})
    )
    for bt in SWEEP:
        name = "rule=ssd llama2" if bt == 0.6 else f"rule=ssd llama2 bt={bt:g}"
        rule: Rule = {"rule": "ssd", **LLAMA2}
        if bt != 0.6:
            rule["base_threshold"] = bt
        out.append(entry(name, rule))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="ssd-sweep-methods.json")
    args = ap.parse_args()
    drafts = {
        h: (WARM if h == "tengyunw-eagle3" else f"HEADS/{h.removeprefix('armc-')}") for h in HEADS
    }
    groups = {f"verify-rules-ssd-{h}": entries(h) for h in HEADS}
    with open(args.out, "w") as fh:
        json.dump({"drafts": drafts, "groups": groups}, fh, indent=1)
        fh.write("\n")
    per = len(entries(HEADS[0]))
    print(f"{args.out}: {len(groups)} groups x {per} entries = {len(groups) * per}")
    print("  plus one automatic no-drafter 'plain' config per run (bench_specdec.py:387)")
    for e in entries(HEADS[-1]):
        print(f"  {e['name']:40} {json.dumps(e.get('verify_rule', 'stock'))}")


if __name__ == "__main__":
    main()
