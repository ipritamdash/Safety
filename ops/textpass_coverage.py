#!/usr/bin/env python3
"""textpass_coverage.py — the text-pass coverage preflight + R-WER word-list freeze.

TWO JOBS, run on the box BEFORE the text pass launches (spec §0.3 and §e):
  1. FREEZE the R-WER word list: reference words of dev-clean that are ABSENT from the
     100h training transcripts (Whisper-normalized basis on both sides). Pre-registration
     demands the list exists before any pass decode.
  2. COVERAGE: fraction of those word types appearing >= 3 times in the text corpus.
     Below --min-coverage the pass is a guaranteed-null waste — upgrade the corpus first.

Usage (box):
  python3 ops/textpass_coverage.py --train-shards /home/data/feats100h_shard{0,1,2,3}.pt \
      --dev-clean /home/data/dev_clean_feats.pt --corpus /home/data/c6_corpus.txt \
      --out /home/ckpts/rwer_wordlist.json --min-coverage 0.85
"""
import argparse
import collections
import json
import re

import torch
from whisper_normalizer.english import EnglishTextNormalizer

WORD = re.compile(r"[a-z']+")


def words_of(nrm, text):
    return WORD.findall(nrm(text))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-shards", nargs="+", required=True)
    ap.add_argument("--dev-clean", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-coverage", type=float, default=0.85)
    a = ap.parse_args()
    nrm = EnglishTextNormalizer()

    train_vocab = set()
    for sh in a.train_shards:
        for it in torch.load(sh, weights_only=False, map_location="cpu"):
            train_vocab.update(words_of(nrm, it["text"]))
    print(f"[coverage] train vocab: {len(train_vocab)} types")

    dev_tokens = collections.Counter()
    for c in torch.load(a.dev_clean, weights_only=False, map_location="cpu"):
        dev_tokens.update(words_of(nrm, c["text"]))
    unseen = {w: n for w, n in dev_tokens.items() if w not in train_vocab}
    print(f"[coverage] dev-clean: {len(dev_tokens)} types, {sum(dev_tokens.values())} "
          f"tokens; NEVER-SEEN types: {len(unseen)} "
          f"({sum(unseen.values())} tokens)")

    corpus_counts = collections.Counter()
    targets = set(unseen)
    with open(a.corpus) as f:
        for ln in f:
            for w in WORD.findall(ln.lower()):
                if w in targets:
                    corpus_counts[w] += 1
    covered = {w for w in unseen if corpus_counts.get(w, 0) >= 3}
    coverage = len(covered) / max(1, len(unseen))
    zero = sorted((w for w in unseen if corpus_counts.get(w, 0) == 0),
                  key=lambda w: -unseen[w])

    out = {"train_vocab_types": len(train_vocab),
           "unseen_types": len(unseen), "unseen_tokens": sum(unseen.values()),
           "coverage_ge3": round(coverage, 4),
           "zero_coverage_types": len(zero), "zero_top20": zero[:20],
           "rwer_word_list": sorted(unseen),
           "unseen_token_counts": dict(sorted(unseen.items())),
           "corpus": a.corpus, "min_coverage_required": a.min_coverage}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    verdict = "PASS" if coverage >= a.min_coverage else "FAIL — upgrade corpus sample"
    print(f"[coverage] >=3-occurrence coverage: {coverage:.1%} "
          f"(required {a.min_coverage:.0%}) -> {verdict}")
    print(f"[coverage] word list FROZEN at {a.out} ({len(unseen)} types)")


if __name__ == "__main__":
    main()
