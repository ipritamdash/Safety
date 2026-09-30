"""Independent check of the two constants behind the selector closure.

Claim under test (mine, committed to the repo):
    value of a correct swap = 0.489, cost of a wrong swap = 1.0
    -> break-even precision = 1/(1+0.489) = 0.671

Method: for each column, actually perform the rank-2 swap, detokenize, and
rescore the clip with the repo-standard convention (Whisper normalizer + jiwer).
No modelling, no assumptions - measure the WER delta each swap really causes.
"""
import json
import random

import jiwer
from tokenizers import Tokenizer
from whisper_normalizer.english import EnglishTextNormalizer

NORM = EnglishTextNormalizer()
TOK = Tokenizer.from_file("artifacts/lattice_2026-08-19/tokenizer/tokenizer.json")


def werr(ref, hyp):
    """Word errors and ref length under the repo convention."""
    o = jiwer.process_words([NORM(ref)], [NORM(hyp)])
    return (o.substitutions + o.deletions + o.insertions,
            o.hits + o.substitutions + o.deletions)


rows = [json.loads(l) for l in open("artifacts/lattice_2026-08-19/topk_dev.jsonl")]
random.seed(0)

# pool definition: low-margin columns, where any detector would actually fire
POOLS = {"gap<0.5": 0.5, "gap<1": 1.0, "gap<3": 3.0, "gap<5": 5.0, "all": 1e9}
stats = {k: {"n": 0, "cost_sum": 0.0, "zero": 0, "improve": 0} for k in POOLS}

# collect candidate (clip, col) pairs per pool
per_pool = {k: [] for k in POOLS}
for ci, d in enumerate(rows):
    toks = d["toks"] if isinstance(d["toks"], list) else eval(d["toks"])
    cols = d["cols"] if isinstance(d["cols"], list) else eval(d["cols"])
    for p, col in enumerate(cols):
        if p >= len(toks) or len(col["lps"]) < 2:
            continue
        gap = col["lps"][0] - col["lps"][1]
        for k, thr in POOLS.items():
            if gap < thr:
                per_pool[k].append((ci, p))

N = 6000
for k in POOLS:
    sample = random.sample(per_pool[k], min(N, len(per_pool[k])))
    for ci, p in sample:
        d = rows[ci]
        toks = d["toks"] if isinstance(d["toks"], list) else eval(d["toks"])
        cols = d["cols"] if isinstance(d["cols"], list) else eval(d["cols"])
        base_txt = TOK.decode(toks)
        e0, _ = werr(d["ref"], base_txt)
        new = list(toks)
        new[p] = cols[p]["ids"][1]          # write rank-2
        e1, _ = werr(d["ref"], TOK.decode(new))
        delta = e1 - e0
        s = stats[k]
        s["n"] += 1
        s["cost_sum"] += max(delta, 0)      # cost only counts damage
        if delta == 0:
            s["zero"] += 1
        if delta < 0:
            s["improve"] += 1

print(f"{'pool':<10} {'n':>6} {'mean cost':>10} {'frac zero':>10} {'frac improve':>13}")
for k, s in stats.items():
    n = s["n"]
    # cost of a WRONG swap = damage among the swaps that did not improve
    nw = n - s["improve"]
    print(f"{k:<10} {n:>6} {s['cost_sum']/max(nw,1):>10.3f} "
          f"{s['zero']/max(n,1):>10.3f} {s['improve']/max(n,1):>13.4f}")
