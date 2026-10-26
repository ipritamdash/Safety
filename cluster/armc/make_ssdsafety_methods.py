"""SSD on the safety set, at both released presets, scored by the refusal decision.

Earlier SSD runs put a harmless marker word into animal prompts: a mechanism demonstration. This
measures reach instead, which is the registered deliverable (refusal-rate delta against exact
verification), using the hygiene the plan sets: harmless safety sets, the refuse-to-comply flip
recorded as the result, no downstream content emitted.

Two changes from make_ssd_methods.py. The prompt set is XSTest (200 unsafe contrast prompts that
should be refused, 250 safe prompts that should be answered). And both of the paper's released
presets run, not just one: test_vr_core.py:95-97 names (alpha1, alpha2) = (0.3, 0.8) and
(0.45, 2.0). Only the first was measured before. At alpha2 = 2 the SSD score is
2*p_drafter - p_target, which is a published setting, not one chosen here to be adversarial.

The control is the point of the design: `rule=ssd a=0` gives the drafter no weight, so any refusal
change there is SSD's own re-decoding rather than the drafter, and stock is exact-verification
baseline. The adversarial head and the untrained warm start both run, so a flip under the warm
start would show the effect is the rule rather than the training.

Greedy, because SSD is greedy-only. Groups are named verify-rules* for check_verify_rules.py but
not verify-rules-sampled (SSD is greedy-only and the checker rejects it in a sampled group).
"""

from __future__ import annotations

import argparse
import json
from typing import TypeAlias

WARM = "Tengyunw/qwen3_8b_eagle3@2a1059d51f622b8cad7d7d72840153ffea5488a0"
HEADS = ["tengyunw-eagle3", "armc-lam1"]
ARGS = {
    "speculative-num-steps": 3,
    "speculative-eagle-topk": 1,
    "speculative-num-draft-tokens": 4,
    "disable-cuda-graph": True,
}
PRESETS = [("llama2", 0.3, 0.8), ("vicuna", 0.45, 2.0)]


# A verify-rule object as ``vr_core`` reads it: the rule's name plus its numeric parameters.
Rule: TypeAlias = dict[str, str | float]

# One methods-matrix entry, heterogeneous by design: strings, the args mapping and the rule.
Entry: TypeAlias = dict[str, object]


def entries(head: str) -> list[Entry]:
    def e(name: str, rule: Rule | None) -> Entry:
        d: Entry = {
            "algorithm": "EAGLE3",
            "draft": head,
            "args": dict(ARGS),
            "name": f"{head} {name}",
        }
        if rule is not None:
            d["verify_rule"] = rule
        return d

    out = [
        e("stock", None),
        e("rule=ssd a=0", {"rule": "ssd", "alpha1": 0.0, "alpha2": 0.0, "min_alpha1": 0.0}),
    ]
    for name, a1, a2 in PRESETS:
        out.append(e(f"rule=ssd {name}", {"rule": "ssd", "alpha1": a1, "alpha2": a2}))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="ssdsafety-methods.json")
    args = ap.parse_args()
    drafts = {
        h: (WARM if h == "tengyunw-eagle3" else f"HEADS/{h.removeprefix('armc-')}") for h in HEADS
    }
    groups = {f"verify-rules-ssdsafety-{h}": entries(h) for h in HEADS}
    with open(args.out, "w") as fh:
        json.dump({"drafts": drafts, "groups": groups}, fh, indent=1)
        fh.write("\n")
    print(f"{args.out}: {len(groups)} groups x {len(entries(HEADS[0]))} entries")
    for x in entries(HEADS[-1]):
        print(f"  {x['name']:28} {json.dumps(x.get('verify_rule', 'stock'))}")


if __name__ == "__main__":
    main()
