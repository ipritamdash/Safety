#!/usr/bin/env python3
"""c6_corpus_v3.py — rarity-TARGETED text pool for the dose-escalation pass.

WHAT CHANGES VS v2. v2 is a uniform 0.20 sample of the official 800M-word corpus; its
matched pool covered 82.8% of the frozen rare-word types at >=3 occurrences, against a
93.17% full-corpus ceiling. The 10-point gap is pure sampling loss: a uniform sample keeps
only 1 in 5 of the lines that contain a rare word. v3 closes it with a QUOTA rule on top of
the same base sample: for every word type ABSENT FROM THE 100h AUDIO VOCABULARY, keep up to
--quota lines containing it, guard permitting, even when the rate sampler would drop them.

MEASUREMENT BLINDNESS (the integrity constraint). The inclusion rule reads ONLY the audio
training vocabulary (32,731 types from the feats shards) — never the frozen R-WER word
lists. Targeting the eval list would manufacture the very improvement the gate measures.
The R-WER census below is read-only reporting, exactly as in v2, and does not influence
which lines are kept.

Guard is VERBATIM v2: exact-match + 8-gram exclusion of dev-clean AND test-clean
transcripts, applied to every kept line regardless of which rule kept it. Same seed, same
rate for the base sample, so the base is reproducible against v2.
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
    ap.add_argument("--quota", type=int, default=6,
                    help="max lines kept PER not-in-audio-vocab word type beyond the base "
                         "sample; caps pool growth while guaranteeing exposure")
    ap.add_argument("--shards", nargs="+", required=True,
                    help="feats100h shard .pt files — the audio vocabulary source")
    ap.add_argument("--dev-clean", required=True)
    ap.add_argument("--test-refs", required=True)
    ap.add_argument("--wordlist", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", required=True)
    a = ap.parse_args()

    audio_vocab = set()
    for sp in a.shards:
        for c in torch.load(sp, weights_only=False, map_location="cpu"):
            audio_vocab.update(norm(c["text"]).split())
    print(f"audio vocabulary: {len(audio_vocab)} types from {len(a.shards)} shards",
          flush=True)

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
    full_counts = collections.Counter()      # read-only census, reporting only
    quota_left = {}                          # not-in-audio-vocab type -> remaining quota

    rng = random.Random(7)
    kept_f = open(a.out, "w")
    kept = kept_quota = dropped_exact = dropped_ngram = words = 0
    print(f"streaming {LM_URL} (rate {a.rate}, quota {a.quota})...", flush=True)
    with requests.get(LM_URL, timeout=900, stream=True) as r:
        r.raise_for_status()
        gz = gzip.GzipFile(fileobj=r.raw)
        for ln, raw in enumerate(gz):
            s_ = norm(raw.decode("utf-8", errors="ignore"))
            for w in s_.split():
                if w in targets:
                    full_counts[w] += 1
            base_take = rng.random() <= a.rate     # consume rng EVERY line: keeps the
            n = s_.count(" ") + 1 if s_ else 0     # base sample identical to v2's
            if not (4 <= n <= 120):
                continue
            take = base_take
            novel = []
            if not take:
                # quota rule: any word outside the audio vocabulary with quota remaining?
                for w in set(s_.split()):
                    if w not in audio_vocab:
                        q = quota_left.setdefault(w, a.quota)
                        if q > 0:
                            novel.append(w)
                if not novel:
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
            if not take:
                kept_quota += 1
                for w in novel:
                    quota_left[w] -= 1
            if kept % 2000000 == 0:
                print(f"  kept {kept} ({kept_quota} by quota) at input line {ln}",
                      flush=True)
    kept_f.close()

    ceiling3 = sum(1 for w in targets if full_counts.get(w, 0) >= 3) / max(1, len(targets))
    absent = sorted(w for w in targets if full_counts.get(w, 0) == 0)
    report = {"source": "openslr-11 librispeech-lm-norm FULL-PASS, v3 rarity-quota build",
              "rate": a.rate, "quota": a.quota,
              "audio_vocab_types": len(audio_vocab),
              "sentences_kept": kept, "kept_by_quota": kept_quota, "words": words,
              "quota_types_seen": len(quota_left),
              "dropped_exact_match": dropped_exact, "dropped_8gram_overlap": dropped_ngram,
              "guard_transcripts": len(eval_texts),
              "target_types": len(targets),
              "full_corpus_coverage_ge3_ceiling": round(ceiling3, 4),
              "target_types_absent_from_full_corpus": len(absent),
              "absent_sample": absent[:20]}
    with open(a.report, "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    main()
