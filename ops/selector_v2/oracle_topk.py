#!/usr/bin/env python3
"""oracle_topk.py — substitution oracle over a top-k lattice, at several k.

WHY THIS EXISTS: the repo could read `lattice_oracle_*.json` but could not
produce one — like the lattice dumper, the oracle producer lived in an
uncommitted fork. So no oracle could be computed for a new model.

WHAT IT COMPUTES: a WORD-LEVEL substitution oracle. Positions are grouped into
words by the tokenizer's word-start marker; for each word, every combination of
its positions' top-k candidates is tried, and the combination minimising that
word's contribution to word-error is kept. Words are optimised independently.

WHY WORD-LEVEL RATHER THAN A FULL BEAM: WER is word-denominated, and a
substitution inside one word cannot change the alignment of another word, so
per-word optimisation is exact for substitution-only edits under a fixed
alignment. It is also tractable (a word is 1-3 tokens, so k^n stays small),
whereas a token-level beam over 2,703 clips is not, in Python.

WHAT IT IS NOT: it is NOT the beam-search oracle that produced the 2.451 figure
for the earlier model. That searched token sequences and could coordinate edits
ACROSS words. This is a lower bound on that. Do not compare the absolute number
to 2.451 — compare k=4 vs k=8 computed BY THIS SCRIPT, which is what it is for.

Usage:
  python3 ops/selector_v2/oracle_topk.py --lattice topk_a2_cand25.jsonl --ks 1,2,4,8
"""
import argparse
import itertools
import json

import jiwer
from whisper_normalizer.english import EnglishTextNormalizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lattice", required=True)
    ap.add_argument("--tokenizer", default="artifacts/lattice_2026-08-19/tokenizer/tokenizer.json")
    ap.add_argument("--ks", default="1,2,4,8")
    ap.add_argument("--max-combos", type=int, default=4096,
                    help="skip words whose candidate space exceeds this (recorded, not silent)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tokenizer)
    norm = EnglishTextNormalizer()
    ks = [int(x) for x in a.ks.split(",")]

    def errs(ref, hyp):
        o = jiwer.process_words([norm(ref)], [norm(hyp)])
        return (o.substitutions + o.deletions + o.insertions,
                o.hits + o.substitutions + o.deletions)

    rows = [json.loads(l) for l in open(a.lattice)]
    # word grouping: a token starts a word if its piece begins with the space marker
    def is_start(tid):
        s = tok.id_to_token(int(tid))
        return s is None or s.startswith("Ġ") or s.startswith(" ")

    res = {k: {"err": 0, "nref": 0, "swaps": 0} for k in ks}
    reduced = 0
    reduced_sizes = {}
    reduced_k = {}
    per_clip = {k: [] for k in ks}

    for r in rows:
        toks = r["toks"]
        cols = r["cols"]
        ref = r["ref"]
        if not toks:
            continue
        # contiguous word groups over positions
        groups, cur = [], [0]
        for p in range(1, len(toks)):
            if is_start(toks[p]):
                groups.append(cur); cur = [p]
            else:
                cur.append(p)
        groups.append(cur)

        for k in ks:
            best = list(toks)
            base_e, nref = errs(ref, tok.decode(best))
            nsw = 0
            swap_pos = []
            for g in groups:
                # NO PRUNING. A "candidate whose text cannot be part of a reference
                # word cannot help" rule was tried and is UNSOUND: it lost real fixes
                # (k=8 went 1.489 -> 1.564 on the 150-clip check). Two reasons a
                # discarded candidate can still reduce errors: a substitution can
                # change the ALIGNMENT rather than repair a word in place, and the
                # Whisper normaliser rewrites contractions/numbers/punctuation, so a
                # raw token piece need not appear in any normalised reference word.
                # Enumeration stays exhaustive; the cost is handled by the cap below,
                # which is REPORTED rather than silent.
                cand_sets = [cols[p]["ids"][:k] for p in g]
                space = 1
                for c in cand_sets:
                    space *= len(c)
                if space > a.max_combos:
                    # Exhaustive search at the full k is infeasible for a few long
                    # words (a 5-token word at k=32 is 33.5M combinations, and 9 such
                    # words are 61% of all the work at k=32).
                    #
                    # Two rejected alternatives, both tried and measured:
                    #   - SKIP the group: silently under-reports exactly the
                    #     coordinated multi-token edits that matter most.
                    #   - TARGETED "can these candidates spell a reference word"
                    #     search: recovered only 31 of 51 swaps when forced on the
                    #     150-clip check (2.271 vs 1.489 exhaustive). A heuristic
                    #     that misses 40% is not worth the complexity.
                    #
                    # Instead: enumerate EXHAUSTIVELY at the widest k that fits the
                    # budget for this group. No heuristic, no missed combinations
                    # within the reduced window, and a strict lower bound that is
                    # exactly describable -- "k=32 everywhere except N long words,
                    # which were done at k<=8". Reported per group size.
                    kk = k
                    while kk > 1:
                        kk //= 2
                        space = 1
                        for p in g:
                            space *= min(kk, len(cols[p]["ids"]))
                        if space <= a.max_combos:
                            break
                    reduced += 1
                    reduced_sizes[len(g)] = reduced_sizes.get(len(g), 0) + 1
                    reduced_k[kk] = reduced_k.get(kk, 0) + 1
                    cand_sets = [cols[p]["ids"][:kk] for p in g]
                cur_e = base_e
                cur_best = None
                for combo in itertools.product(*cand_sets):
                    if all(combo[j] == best[p] for j, p in enumerate(g)):
                        continue
                    trial = list(best)
                    for j, p in enumerate(g):
                        trial[p] = combo[j]
                    e, _ = errs(ref, tok.decode(trial))
                    if e < cur_e:
                        cur_e, cur_best = e, combo
                if cur_best is not None:
                    for j, p in enumerate(g):
                        if best[p] != cur_best[j]:
                            nsw += 1
                            swap_pos.append([p, int(best[p]), int(cur_best[j]), len(g)])
                        best[p] = cur_best[j]
                    base_e = cur_e
            res[k]["err"] += base_e
            res[k]["nref"] += nref
            res[k]["swaps"] += nsw
            per_clip[k].append({"i": r["i"], "errs": base_e, "nref": nref,
                                "swaps": swap_pos})

    print(f"lattice: {a.lattice}  clips: {len(rows)}")
    if reduced:
        print(f"NOTE: {reduced} word-group evaluations exceeded the {a.max_combos}-combo "
              f"budget and were enumerated exhaustively at a REDUCED k instead.")
        print(f"      by group size: {dict(sorted(reduced_sizes.items()))}")
        print(f"      k actually used: {dict(sorted(reduced_k.items()))}")
        print("      no combination inside the reduced window was missed; the oracle "
              "is a strict lower bound on the full-k value for those words only.")
    else:
        print("complete: every word-group was exhaustively enumerated at the full k")
    print(f"\n{'k':>3}{'oracle WER':>13}{'errors':>10}{'swaps':>9}")
    for k in ks:
        d = res[k]
        print(f"{k:>3}{100*d['err']/d['nref']:>12.3f}%{d['err']:>10}{d['swaps']:>9}")
    if a.out:
        json.dump({"lattice": a.lattice,
                   "summary": {str(k): res[k] for k in ks},
                   "per_clip": {str(k): per_clip[k] for k in ks}},
                  open(a.out, "w"))
        print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
