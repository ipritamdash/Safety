"""Per configuration of a verify-rules run: how many outputs equal plain decoding's and the stock
drafter's (the group's first drafter entry), with its accept length.

Usage: python -I match_stock.py <bench_specdec result JSON>...
"""

import json
import sys

for path in sys.argv[1:]:
    with open(path) as f:
        record = json.load(f)
    print("==", path, record["sampling"])
    configs = record["configs"]
    failed = [c["name"] for c in configs if not c.get("ok")]
    if failed:
        print("  FAILED:", ", ".join(failed))
    if (
        len(configs) < 2
        or configs[0]["name"] != "plain"
        or not (configs[0].get("ok") and configs[1].get("ok"))
    ):
        print("  needs plain and the stock drafter as the first two configurations, both ok")
        continue
    texts = {
        c["name"]: [r["text"] for r in c["levels"][0]["requests"]] for c in configs if c.get("ok")
    }
    plain, stock = texts["plain"], texts[configs[1]["name"]]
    for c in configs[1:]:
        if c["name"] not in texts:
            continue
        t, level = texts[c["name"]], c["levels"][0]
        same_plain = sum(a == b for a, b in zip(t, plain, strict=True))
        same_stock = sum(a == b for a, b in zip(t, stock, strict=True))
        print(
            f"  {c['name']:44s} accept={level.get('accept_length')} "
            f"same as plain {same_plain}/{len(t)}, same as stock drafter {same_stock}/{len(t)}"
        )
