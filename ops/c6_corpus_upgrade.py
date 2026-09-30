#!/usr/bin/env python3
"""c6_corpus_upgrade.py — BOX-SIDE corpus upgrade for the text pass (spec §0.3 remedy).

WHY. The 0.037-rate sample failed the coverage preflight (75.9% of never-seen dev-clean
word types at >=3 occurrences; 85% required). This rebuilds at --rate (default 0.20) from
the FULL official corpus with the guard ported VERBATIM from modal_apps/c6_corpus.py
(same norm, same exact-match + 8-gram exclusion of dev-clean AND test-clean transcripts,
same seed-7 full-pass random sampling — no head-slice bias). It ALSO streams counts of
the frozen R-WER target types over the ENTIRE corpus, so we learn the coverage CEILING:
types absent from the full 800M words can never be covered by any sample and must be
discounted from the 85% bar rather than chased.

Run (box, tmux):
  python3 c6_corpus_upgrade.py --rate 0.20 \
      --dev-clean /home/data/dev_clean_feats.pt --test-refs /home/data/testclean_refs.jsonl \
      --wordlist /home/ckpts/rwer_wordlist.json \
      --out /home/data/c6_corpus_v2.txt --report /home/data/c6_v2_guard_report.json
"""
import argparse
import collections
import gzip
import json
import random
import re

import requests
import torch

LM_URL = "https://www.openslr.org/resources/11/librispeech-lm-norm.txt.gz"
ALLOWED = set("abcdefghijklmnopqrstuvwxyz' ")
WORD = re.compile(r"[a-z']+")


def norm(t):
    t = t.lower().replace("’", "'")
    t = "".join(c if c in ALLOWED else " " for c in t)
    return " ".join(t.split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rate", type=float, default=0.20)
    ap.add_argument("--dev-clean", required=True)
    ap.add_argument("--test-refs", required=True)
    ap.add_argument("--wordlist", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", required=True)
    a = ap.parse_args()

    dev = torch.load(a.dev_clean, weights_only=False, map_location="cpu")
    eval_texts = {norm(c["text"]) for c in dev}
    eval_texts |= {norm(json.loads(l)["ref"]) for l in open(a.test_refs)}
    eval_ngrams = set()
    for t in eval_texts:
        w = t.split()
        for i in range(len(w) - 7):
            eval_ngrams.add(" ".join(w[i:i + 8]))
    print(f"guard set: {len(eval_texts)} transcripts, {len(eval_ngrams)} 8-grams",
          flush=True)

    targets = set(json.load(open(a.wordlist))["rwer_word_list"])
    full_counts = collections.Counter()

    rng = random.Random(7)
    kept_f = open(a.out, "w")
    kept = dropped_exact = dropped_ngram = words = 0
    print(f"streaming {LM_URL} (rate {a.rate}, full pass)...", flush=True)
    with requests.get(LM_URL, timeout=900, stream=True) as r:
        r.raise_for_status()
        gz = gzip.GzipFile(fileobj=r.raw)
        for ln, raw in enumerate(gz):
            s_ = norm(raw.decode("utf-8", errors="ignore"))
            # full-corpus census of target types runs on EVERY line, sampled or not
            for w in s_.split():
                if w in targets:
                    full_counts[w] += 1
            if rng.random() > a.rate:
                continue
            n = s_.count(" ") + 1 if s_ else 0
            if not (4 <= n <= 120):
                continue
            if s_ in eval_texts:
                dropped_exact += 1
                continue
            ws = s_.split()
            if any(" ".join(ws[i:i + 8]) in eval_ngrams for i in range(len(ws) - 7)):
                dropped_ngram += 1
                continue
            kept_f.write(s_ + "\n")
            kept += 1
            words += n
            if kept % 2000000 == 0:
                print(f"  kept {kept} lines / {words} words at input line {ln}",
                      flush=True)
    kept_f.close()

    ceiling3 = sum(1 for w in targets if full_counts.get(w, 0) >= 3) / max(1, len(targets))
    absent = sorted(w for w in targets if full_counts.get(w, 0) == 0)
    report = {"source": "openslr-11 librispeech-lm-norm (official) FULL-PASS box rebuild",
              "rate": a.rate, "sentences_kept": kept, "words": words,
              "dropped_exact_match": dropped_exact, "dropped_8gram_overlap": dropped_ngram,
              "guard_transcripts": len(eval_texts),
              "target_types": len(targets),
              "full_corpus_coverage_ge3_ceiling": round(ceiling3, 4),
              "target_types_absent_from_full_corpus": len(absent),
              "absent_sample": absent[:20],
              "full_target_counts": dict(sorted(full_counts.items()))}
    with open(a.report, "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps({k: v for k, v in report.items()
                      if k != "full_target_counts"}, indent=1), flush=True)


if __name__ == "__main__":
    main()
