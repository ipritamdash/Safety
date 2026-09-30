#!/usr/bin/env python3
"""build_dataset.py — supervised table for the A2 selector campaign.

ONE ROW PER CANDIDATE WORD REWRITE, labelled with the MEASURED change in word
errors. That label choice is the point of this file:

  The previous selector trained cross-entropy on "is this the oracle token".
  That task is degenerate here -- the emitted token IS the column top-1 in
  99.92% of columns -- so the model learns to predict index 0 and the metric it
  optimises is not the metric we are judged on. We are judged on WER, so the
  label is delta-word-errors, obtained by actually applying the rewrite,
  detokenising, and rescoring with the repo-standard Whisper normaliser + jiwer.

SCOPE: the FALLBACK pool, i.e. words containing at least one position the
decoder never became confident about. This is not a shortcut, it is the design:
fallback columns are 10.6% of positions but hold 72.5% of all recoverable
errors (6.8x lift), measured on A2's own lattice. The remaining 27.5% sit in
columns the decoder committed with a wide margin, where no confidence-derived
feature can see them; those need an independent judge, not a selector, and are
explicitly out of scope for this machine.

Features are deliberately cheap and few (2,703 clips is a small tuning set, and
a wide feature vector on it is how a dev-only win gets manufactured).

Usage:
  python3 ops/selector_v2/build_dataset.py \
      --lattice artifacts/lattice_a2_2026-08-24/topk32_a2_cand25.jsonl \
      --k 8 --out artifacts/selector_a2/rows_cand25_k8.jsonl
"""
import argparse
import itertools
import json
import os

import jiwer
from whisper_normalizer.english import EnglishTextNormalizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lattice", required=True)
    ap.add_argument("--tokenizer",
                    default="artifacts/lattice_2026-08-19/tokenizer/tokenizer.json")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--max-combos", type=int, default=4096)
    ap.add_argument("--pool", choices=["fallback", "all"], default="fallback")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tokenizer)
    norm = EnglishTextNormalizer()

    def errs(ref, hyp):
        o = jiwer.process_words([norm(ref)], [norm(hyp)])
        return o.substitutions + o.deletions + o.insertions

    def is_start(tid):
        s = tok.id_to_token(int(tid))
        return s is None or s.startswith("Ġ") or s.startswith(" ")

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    n_rows = n_words = n_improving = 0
    reduced = 0

    with open(a.out, "w") as out:
        for line in open(a.lattice):
            d = json.loads(line)
            toks, cols, ref = d["toks"], d["cols"], d["ref"]
            if not toks:
                continue
            groups, cur = [], [0]
            for p in range(1, len(toks)):
                if is_start(toks[p]):
                    groups.append(cur); cur = [p]
                else:
                    cur.append(p)
            groups.append(cur)

            base_e = errs(ref, tok.decode(toks))

            for gi, g in enumerate(groups):
                if a.pool == "fallback" and not any(
                        cols[p]["branch"] == "fallback" for p in g):
                    continue
                n_words += 1
                k = a.k
                space = 1
                for p in g:
                    space *= min(k, len(cols[p]["ids"]))
                while space > a.max_combos and k > 1:
                    k //= 2
                    space = 1
                    for p in g:
                        space *= min(k, len(cols[p]["ids"]))
                    reduced += 1
                cand_sets = [cols[p]["ids"][:k] for p in g]

                gaps = [cols[p]["lps"][0] - cols[p]["lps"][1]
                        if len(cols[p]["lps"]) > 1 else 99.0 for p in g]
                for combo in itertools.product(*cand_sets):
                    if all(combo[j] == toks[p] for j, p in enumerate(g)):
                        continue          # the no-op is the baseline, not a row
                    trial = list(toks)
                    for j, p in enumerate(g):
                        trial[p] = combo[j]
                    delta = errs(ref, tok.decode(trial)) - base_e

                    # per-position rank and log-prob cost of this rewrite
                    ranks, lpcost = [], 0.0
                    for j, p in enumerate(g):
                        ids = cols[p]["ids"]
                        r = ids.index(combo[j]) if combo[j] in ids else 99
                        ranks.append(r)
                        lpcost += (cols[p]["lps"][r] - cols[p]["lps"][0]) if r < len(cols[p]["lps"]) else -20.0
                    n_changed = sum(1 for j, p in enumerate(g) if combo[j] != toks[p])

                    out.write(json.dumps({
                        "clip": int(d["i"]), "group": gi,
                        # LABEL: measured change in word errors (negative = helps)
                        "y": int(delta),
                        # features - few and cheap on purpose
                        "lpcost": round(lpcost, 4),
                        "min_gap": round(min(gaps), 4),
                        "mean_gap": round(sum(gaps) / len(gaps), 4),
                        "max_rank": max(ranks),
                        "sum_rank": sum(ranks),
                        "n_changed": n_changed,
                        "gsize": len(g),
                        "n_fallback": sum(1 for p in g
                                          if cols[p]["branch"] == "fallback"),
                        "min_conf": round(min(cols[p]["conf"] for p in g), 5),
                        "relpos": round(g[0] / max(len(toks) - 1, 1), 4),
                        "new_is_word": int(tok.decode(list(combo)).strip().isalpha()),
                    }) + "\n")
                    n_rows += 1
                    if delta < 0:
                        n_improving += 1

    print(f"lattice: {a.lattice}  pool: {a.pool}  k: {a.k}")
    print(f"words in pool:       {n_words:,}")
    print(f"candidate rewrites:  {n_rows:,}")
    print(f"  improving (y<0):   {n_improving:,}  ({100*n_improving/max(n_rows,1):.3f}%)")
    if reduced:
        print(f"  {reduced} groups used a reduced k to fit the {a.max_combos} budget")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
