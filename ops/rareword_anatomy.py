#!/usr/bin/env python3
"""rareword_anatomy.py — recompute the rare-word error anatomy from artifacts, with
explicit criteria, replacing agent-reported figures (74% near-miss / 60% nonword) that
lack a saved computation.

Definitions (stated so the numbers are reproducible):
  rare ref word   seen <=5 times in the audio training transcripts (train-clean-100)
  substitution    ref word aligned to a differing hyp word (difflib opcodes, replace)
  near-miss       hyp word's Double Metaphone primary code equals the ref's, OR
                  character edit distance <= 2 (case-folded)
  nonword         hyp word absent from BOTH the train transcripts and the system
                  dictionary /usr/share/dict/words (case-folded)
Input: champion pairs champ_omit6ep_tc_pairs.jsonl (test-clean, 2620).
"""
import collections
import difflib
import glob
import json

import torch
from whisper_normalizer.english import EnglishTextNormalizer

n = EnglishTextNormalizer()

vocab = collections.Counter()
for f in sorted(glob.glob("/home/data/feats100h_shard*.pt")):
    for c in torch.load(f, weights_only=False, map_location="cpu"):
        vocab.update(n(c["text"]).split())

def build_dictionary():
    """NLTK words + aspell-en expanded inflections, merged (315,253 entries at the
    2026-08-17 run). Falls back to /usr/share/dict/words, then empty, with a warning —
    the nonword percentage is only comparable when the merged dictionary is used."""
    words = set()
    try:
        import nltk
        nltk.download("words", quiet=True)
        from nltk.corpus import words as W
        words |= {w.lower() for w in W.words()}
    except Exception:
        pass
    import subprocess
    try:
        p = subprocess.run("aspell -d en dump master | aspell -l en expand",
                           shell=True, capture_output=True, text=True, timeout=300)
        for line in p.stdout.split("\n"):
            words |= {w.lower() for w in line.split()}
    except Exception:
        pass
    if not words:
        try:
            words = {w.strip().lower() for w in open("/usr/share/dict/words")}
        except FileNotFoundError:
            print("[warn] no dictionary at all; nonword = absent from train vocab only")
    print(f"[dict] {len(words)} entries")
    return words


sysdict = build_dictionary()


def metaphone(w):
    try:
        from metaphone import doublemetaphone
        return doublemetaphone(w)[0]
    except ImportError:
        return None


def edit(a, b):
    m, k = len(a), len(b)
    dp = list(range(k + 1))
    for i in range(1, m + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, k + 1):
            prev, dp[j] = dp[j], min(dp[j] + 1, dp[j - 1] + 1,
                                     prev + (a[i - 1] != b[j - 1]))
    return dp[k]


P = [json.loads(l) for l in open("/home/p400box/out/champ_omit6ep_tc_pairs.jsonl")
     if '"ref"' in l]
subs = []
for p in P:
    r, h = n(p["ref"]).split(), n(p["hyp"]).split()
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=r, b=h,
                                                       autojunk=False).get_opcodes():
        if tag == "replace" and (i2 - i1) == (j2 - j1):
            for rw, hw in zip(r[i1:i2], h[j1:j2]):
                if vocab.get(rw, 0) <= 5:
                    subs.append((rw, hw))

near = sum(1 for rw, hw in subs
           if (metaphone(rw) is not None and metaphone(rw) == metaphone(hw))
           or edit(rw, hw) <= 2)
nonw = sum(1 for rw, hw in subs
           if hw not in vocab and hw.lower() not in sysdict)
print(f"[anatomy] rare-word substitutions: {len(subs)}")
print(f"[anatomy] near-miss (metaphone-equal or edit<=2): {near} "
      f"({100*near/len(subs):.0f}%)")
print(f"[anatomy] hyp is a nonword (not in train vocab or dict): {nonw} "
      f"({100*nonw/len(subs):.0f}%)")
