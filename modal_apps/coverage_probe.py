"""coverage_probe.py — would MORE DATA actually cover the words we fail on? (CPU, ~1 cent)

THE QUESTION THIS SETTLES. Two explanations for the residual error compete, and until now we
have been asserting both:

  (A) STRUCTURAL -- the adapter cannot encode multi-token words. Measured: 70-81% of them are
      already wrong at the adapter's own output, replicated on 3 checkpoints (6.74/6.42/6.21x).
      If true, showing the model more rare words CANNOT help: it would be feeding examples into
      a module that is unable to represent the answer.

  (B) COVERAGE -- the failures are rare words the model has barely seen. Measured: the error
      concentrates in a 'rare AND multi-token' cell worth 2.74 of the 6.05 WER points (7.0% of
      reference words). If true, 3.3x more audio is the direct fix.

These are not complementary. This script discriminates between them, using the EXACT text the
model trained on, by asking: of the words we actually get wrong, how many does the 100h set
contain that the 30h subset does not -- and at what frequency?

READ IT:
  * if a large share of failing words are ABSENT from 30h but PRESENT in 100h  -> (B) is live,
    more data is the indicated lever, and the 100h rerun is justified.
  * if failing words are ALREADY well covered at 30h                            -> (B) is dead.
    The model has seen these words and still fails them, so the deficit is representational,
    (A) is the whole story, and no amount of extra audio addresses it.

METHOD NOTES (so the number can be trusted):
  * The 30h subset is reconstructed with the SAME call the training code uses:
    `random.Random(seed+1).sample(sorted(train, key=idx), 8550)` with seed=0 -> Random(1).
  * Train text and test text are put through the SAME Whisper normalizer before counting, so
    word forms match. (Training targets are raw-lowercase; normalizing both sides is the only
    way to compare like with like.)
  * Failing words are taken from the champion's own 2620 decoded pairs by Levenshtein
    alignment -- substitutions and deletions, i.e. reference words we did not produce.

Run:  modal run modal_apps/coverage_probe.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import modal

img = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers==4.52.3", "numpy", "safetensors",
                 "sentencepiece", "huggingface_hub", "whisper_normalizer")
    .add_local_python_source("qwen_sdar")
)
app = modal.App("qwen-sdar-coverage")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)

SUBSET_30H = 8550
SEED = 0


def _align(r, h):
    n, m = len(r), len(h)
    d = [[0]*(m+1) for _ in range(n+1)]
    for i in range(n+1): d[i][0] = i
    for j in range(m+1): d[0][j] = j
    for i in range(1, n+1):
        for j in range(1, m+1):
            d[i][j] = min(d[i-1][j]+1, d[i][j-1]+1, d[i-1][j-1]+(r[i-1] != h[j-1]))
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i-1][j-1] + (r[i-1] != h[j-1]):
            ops.append(("ok" if r[i-1] == h[j-1] else "sub", r[i-1])); i -= 1; j -= 1
        elif j > 0 and d[i][j] == d[i][j-1] + 1:
            ops.append(("ins", None)); j -= 1
        else:
            ops.append(("del", r[i-1])); i -= 1
    return ops[::-1]


@app.function(image=img, cpu=4.0, memory=32768, timeout=3600, volumes={"/data": vol})
def measure():
    import json, random, torch, collections
    from whisper_normalizer.english import EnglishTextNormalizer
    from transformers import AutoTokenizer
    from qwen_sdar.sdar import SDAR_REPO_B4, SDAR_REVISION_B4

    tok = AutoTokenizer.from_pretrained(SDAR_REPO_B4, revision=SDAR_REVISION_B4,
                                        trust_remote_code=True)
    norm = EnglishTextNormalizer()

    # ---- training text, exactly as the model saw it ----
    devidx = set(json.load(open("/data/dev_split_100h.json"))["dev_indices"])
    train = []
    for sh in range(4):
        for it in torch.load(f"/data/feats100h_shard{sh}.pt", weights_only=False):
            if it["idx"] not in devidx:
                train.append({"idx": it["idx"], "text": it["text"]})
    train.sort(key=lambda x: x["idx"])
    sub30 = random.Random(SEED + 1).sample(train, SUBSET_30H)   # the exact training-code call
    print(f"[cov] train pool {len(train)} clips (100h) | 30h subset {len(sub30)} clips",
          flush=True)

    def vocab(clips):
        c = collections.Counter()
        for it in clips:
            c.update(norm(it["text"]).split())
        return c
    v100, v30 = vocab(train), vocab(sub30)
    print(f"[cov] distinct words: 30h {len(v30):,} | 100h {len(v100):,} "
          f"(+{len(v100)-len(v30):,})", flush=True)
    print(f"[cov] total word tokens: 30h {sum(v30.values()):,} | 100h {sum(v100.values()):,}",
          flush=True)

    # ---- the words we actually fail on ----
    pairs = [json.loads(l) for l in open("/data/lossfix_v3_testclean_b2_pairs.jsonl")
             if l.strip()]
    refs = [norm(p["ref"]).split() for p in pairs]
    testfreq = collections.Counter(w for r in refs for w in r)
    ntok_cache = {}
    def ntok(w):
        if w not in ntok_cache:
            ntok_cache[w] = len(tok(" " + w, add_special_tokens=False).input_ids)
        return ntok_cache[w]

    failed, allwords = [], []
    for p, r in zip(pairs, refs):
        h = norm(p["hyp"]).split()
        for op, rw in _align(r, h):
            if rw is None:
                continue
            rare, multi = testfreq[rw] < 20, ntok(rw) > 1
            allwords.append((rw, rare, multi))
            if op != "ok":
                failed.append((rw, rare, multi))
    print(f"[cov] {len(allwords):,} reference words | {len(failed):,} failed", flush=True)

    def report(sel, label):
        ws = [w for w, ra, mu in sel]
        n = len(ws)
        if not n:
            return None
        abs30 = sum(1 for w in ws if v30[w] == 0)
        abs100 = sum(1 for w in ws if v100[w] == 0)
        rescued = sum(1 for w in ws if v30[w] == 0 and v100[w] > 0)
        c30 = sorted(v30[w] for w in ws); c100 = sorted(v100[w] for w in ws)
        med30, med100 = c30[n//2], c100[n//2]
        thin30 = sum(1 for w in ws if v30[w] < 5)
        thin100 = sum(1 for w in ws if v100[w] < 5)
        r = {"label": label, "n": n,
             "pct_absent_from_30h": round(100*abs30/n, 2),
             "pct_absent_from_100h": round(100*abs100/n, 2),
             "pct_RESCUED_by_100h": round(100*rescued/n, 2),
             "median_count_30h": med30, "median_count_100h": med100,
             "pct_seen_under_5x_in_30h": round(100*thin30/n, 2),
             "pct_seen_under_5x_in_100h": round(100*thin100/n, 2)}
        print(f"\n=== {label}  (n={n:,}) ===", flush=True)
        print(f"  absent from 30h training text : {r['pct_absent_from_30h']:6.2f}%", flush=True)
        print(f"  absent from 100h training text: {r['pct_absent_from_100h']:6.2f}%", flush=True)
        print(f"  ** RESCUED by going to 100h  **: {r['pct_RESCUED_by_100h']:6.2f}%", flush=True)
        print(f"  median occurrences  30h -> 100h: {med30} -> {med100}", flush=True)
        print(f"  seen fewer than 5x  30h {r['pct_seen_under_5x_in_30h']:5.2f}%  "
              f"-> 100h {r['pct_seen_under_5x_in_100h']:5.2f}%", flush=True)
        return r

    out = {}
    out["all_failed"] = report(failed, "ALL failed reference words")
    out["failed_rare_multi"] = report([x for x in failed if x[1] and x[2]],
                                      "FAILED & rare & multi-token  <- the 2.74-WER-point cell")
    out["failed_rare_single"] = report([x for x in failed if x[1] and not x[2]],
                                       "FAILED & rare & single-token")
    out["ok_baseline"] = report([x for x in allwords if not (x[1] and x[2])],
                                "BASELINE: all words outside the rare+multi cell")
    out["cell_all"] = report([x for x in allwords if x[1] and x[2]],
                             "BASELINE: every rare+multi word, failed or not")
    out["vocab"] = {"distinct_30h": len(v30), "distinct_100h": len(v100),
                    "tokens_30h": sum(v30.values()), "tokens_100h": sum(v100.values())}
    with open("/data/coverage_probe_result.json", "w") as fp:
        json.dump(out, fp, indent=2)
    vol.commit()
    print("\nCOVERAGE_RESULT " + json.dumps(out), flush=True)
    print("\nREAD: a HIGH 'RESCUED by 100h' on the rare+multi cell supports the COVERAGE story "
          "and justifies the 100h rerun. A LOW value means the model already saw these words at "
          "30h and still failed them -> the deficit is representational, not coverage.", flush=True)
    return out


@app.local_entrypoint()
def main():
    import json
    print(json.dumps(measure.remote(), indent=2))
