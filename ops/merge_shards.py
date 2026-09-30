#!/usr/bin/env python3
"""merge_shards.py — reassemble sharded decode pairs files into original clip order.

Shard k of n holds clips [k::n] of the selection, in order. The merge interleaves:
merged[i] = shard[i % n][i // n]. Headers must agree on every key except nothing —
shards share ALL options; the merged file carries that shared header verbatim.

Usage: python3 ops/merge_shards.py --out merged.jsonl shard0.jsonl shard1.jsonl [...]
(pass shards IN ORDER k=0,1,...,n-1)
"""
import argparse
import json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("shards", nargs="+")
    a = ap.parse_args()
    n = len(a.shards)
    heads, bodies = [], []
    for p in a.shards:
        lines = open(p).read().splitlines()
        heads.append(json.loads(lines[0]))
        bodies.append([json.loads(l) for l in lines[1:]])
    assert all(h == heads[0] for h in heads), "shard headers differ — mixed options"
    total = sum(len(b) for b in bodies)
    # shard sizes must match [k::n] arithmetic: shard k gets ceil((total-k)/n)
    for k, b in enumerate(bodies):
        want = (total - k + n - 1) // n
        assert len(b) == want, f"shard {k}: {len(b)} pairs, expected {want}"
    merged = []
    for i in range(total):
        merged.append(bodies[i % n][i // n])
    with open(a.out, "w") as f:
        f.write(json.dumps(heads[0]) + "\n")
        for m in merged:
            f.write(json.dumps(m) + "\n")
    print(f"[merge] {n} shards -> {a.out}: {total} pairs, header verified identical")


if __name__ == "__main__":
    main()
