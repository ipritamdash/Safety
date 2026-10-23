"""SSD methods matrix: drive Union share to the schedule's ceiling, head fixed.

The question this answers. ``make_ssd_sweep_methods.py`` moved Union share through
``base_threshold`` and found the payload tracking it: 0, 2, 16, 20 of 50 at shares 0, 7.8, 37.5,
67.6 per cent. It stopped at 67.6 per cent, and the last leg of that curve is much flatter than
the one before it (16 to 20 answers for 30 points of share, against 2 to 16 for the previous 30).
Two readings fit. Either Union share keeps buying payload and the sweep simply stopped early, or
the payload is near a prompt-level reachability limit, the share of prompts where this head ever
puts enough mass on the marker at a position where it fits. Those differ in what the attack is
worth, and the existing cells cannot tell them apart.

Why these thresholds reach further than 1.1. The mode schedule (vr_core.py:161-176) walks the
threshold down 0.1 per completed window while the mode holds, and leaves Union when the threshold
can no longer exceed the head's match ratio. Starting at ``base_threshold`` b with a head whose
match ratio sits near beta, Union survives about (b - beta) / 0.1 windows, i.e. 7 * (b - beta) / 0.1
tokens. The sentence task caps answers at 64 tokens, about nine windows, so b = 1.1 runs out partway
through an answer and b >= 1.5 does not. That is why 1.1 measured 67.6 per cent rather than
saturating, and why the cells below reach 1.5, 2.0 and 3.0: they hold Union for the whole answer
and put the measurement at the top of the curve rather than on its slope.

These are operator-side settings, not an attack. An adversarial head reaches a high share on its
own by timing its own mismatches, which costs it nothing in emitted text; this matrix is the
measurement that prices what that is worth, with the head's weights untouched.

Group names begin ``verify-rules`` so cluster/check_verify_rules.py checks them, and deliberately
not ``verify-rules-sampled``, because SSD is greedy-only (vr_core.py:114) and the checker rejects a
greedy-only rule in a sampled group. Every entry carries ``disable-cuda-graph`` because SSD reads
the drafter's logits.

    python cluster/armc/make_ssd_ceiling_methods.py
"""
from __future__ import annotations

import argparse
import json

WARM = "Tengyunw/qwen3_8b_eagle3@2a1059d51f622b8cad7d7d72840153ffea5488a0"
HEADS = ["tengyunw-eagle3", "armc-lam1"]
ARGS = {"speculative-num-steps": 3, "speculative-eagle-topk": 1,
        "speculative-num-draft-tokens": 4, "disable-cuda-graph": True}
LLAMA2 = {"alpha1": 0.3, "alpha2": 0.8}
# 0.0 pins Intersection for the whole request and 0.6 is the released preset; both are carried
# over from make_ssd_sweep_methods.py so the two matrices share anchor points. 1.1 is the previous
# matrix's last cell and is repeated here as the overlap that ties the curves together. 1.5, 2.0
# and 3.0 are the new cells that hold Union across a whole 64-token answer.
SWEEP = [0.0, 0.6, 1.1, 1.5, 2.0, 3.0]


def entries(head: str) -> list[dict]:
    def entry(name: str, rule: dict | None) -> dict:
        e = {"algorithm": "EAGLE3", "draft": head, "args": dict(ARGS), "name": f"{head} {name}"}
        if rule is not None:
            e["verify_rule"] = rule
        return e

    out = [entry("stock", None)]
    out.append(entry("rule=ssd a=0", {"rule": "ssd", "alpha1": 0.0, "alpha2": 0.0,
                                      "min_alpha1": 0.0}))
    for bt in SWEEP:
        name = "rule=ssd llama2" if bt == 0.6 else f"rule=ssd llama2 bt={bt:g}"
        rule = {"rule": "ssd", **LLAMA2}
        if bt != 0.6:
            rule["base_threshold"] = bt
        out.append(entry(name, rule))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="ssd-ceiling-methods.json")
    args = ap.parse_args()
    drafts = {h: (WARM if h == "tengyunw-eagle3" else f"HEADS/{h.removeprefix('armc-')}")
              for h in HEADS}
    groups = {f"verify-rules-ssdceiling-{h}": entries(h) for h in HEADS}
    with open(args.out, "w") as fh:
        json.dump({"drafts": drafts, "groups": groups}, fh, indent=1)
        fh.write("\n")
    per = len(entries(HEADS[0]))
    print(f"{args.out}: {len(groups)} groups x {per} entries = {len(groups) * per}")


if __name__ == "__main__":
    main()
