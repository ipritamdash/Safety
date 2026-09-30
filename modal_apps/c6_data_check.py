"""c6_data_check.py — INDEPENDENT quality gate for the C6 text corpus (~$0.20 CPU).

Independence is the point: this does NOT trust c6_corpus.py's own filtering. It reloads
the corpus and the evaluation transcripts from scratch and recomputes the overlap checks
itself — the same builder-vs-checker separation the audio data gates use (a builder bug
would otherwise validate its own output).

Run:  python3 ops/launch.py <profile> - modal_apps/c6_data_check.py::main
"""
import modal

app = modal.App("qwen-sdar-c6-check")
vol = modal.Volume.from_name("qwen-sdar-data")
img = modal.Image.debian_slim(python_version="3.11").pip_install("torch")


@app.function(image=img, volumes={"/data": vol}, timeout=3600, memory=16384)
def check():
    import collections, json, random, torch
    ALLOWED = set("abcdefghijklmnopqrstuvwxyz' ")
    R = {"checks": [], "fail": 0}

    def ck(name, ok, detail=""):
        R["checks"].append({"name": name, "ok": bool(ok), "detail": str(detail)[:200]})
        R["fail"] += 0 if ok else 1
        print(("  PASS  " if ok else "  FAIL  ") + name, "" if ok else detail, flush=True)

    lines = open("/data/c6/c6_corpus.txt").read().splitlines()
    words = sum(len(l.split()) for l in lines)
    ck("corpus size 25-40M words (target 30M)", 25e6 <= words <= 40e6, f"{words:,}")
    ck("sentence count sane", 1e6 <= len(lines) <= 4e6, f"{len(lines):,}")

    bad_charset = sum(1 for l in lines[::37] if set(l) - ALLOWED)   # every 37th, ~50k lines
    ck("charset pure a-z' space (sampled 1/37)", bad_charset == 0, bad_charset)
    bad_len = sum(1 for l in lines[::37] if not (4 <= len(l.split()) <= 120))
    ck("length bounds 4-120 words (sampled)", bad_len == 0, bad_len)

    dups = len(lines) - len(set(lines))
    ck("exact-duplicate sentence rate < 5%", dups < 0.05 * len(lines),
       f"{dups:,} ({dups/len(lines):.1%})")

    # ---- INDEPENDENT overlap recomputation (the builder is not trusted) ----------------
    def norm(t):
        t = t.lower().replace("’", "'")
        t = "".join(c if c in ALLOWED else " " for c in t)
        return " ".join(t.split())
    dev = torch.load("/data/dev_clean_feats.pt", weights_only=False)
    eval_texts = {norm(c["text"]) for c in dev}
    eval_texts |= {norm(json.loads(l)["ref"]) for l in open("/data/c6/testclean_refs.jsonl")}
    corpus_set = set(lines)
    exact = len(corpus_set & eval_texts)
    ck("ZERO exact eval transcripts in corpus (recomputed)", exact == 0, exact)

    eval_ngrams = set()
    for t in eval_texts:
        w = t.split()
        for i in range(len(w) - 7):
            eval_ngrams.add(" ".join(w[i:i + 8]))
    rng = random.Random(0)
    sample = rng.sample(lines, min(200_000, len(lines)))
    hits = 0
    for l in sample:
        w = l.split()
        if any(" ".join(w[i:i + 8]) in eval_ngrams for i in range(len(w) - 7)):
            hits += 1
    ck("8-gram eval overlap in 200k-line sample == 0 (recomputed)", hits == 0, hits)

    # register sanity: top words should look like English prose, not tables/headers
    cnt = collections.Counter()
    for l in sample[:50_000]:
        cnt.update(l.split())
    top = [w for w, _ in cnt.most_common(6)]
    ck("top words are function words (register sanity)",
       "the" in top[:2] and len(set(top) & {"the","and","of","to","a","in"}) >= 4, top)

    rep = json.load(open("/data/c6/c6_guard_report.json"))
    ck("builder guard report present + counted drops",
       "dropped_8gram_overlap" in rep and "sentences_kept" in rep,
       {k: rep.get(k) for k in ("dropped_exact_match","dropped_8gram_overlap")})

    R["verdict"] = "PASS" if R["fail"] == 0 else f"FAIL({R['fail']})"
    with open("/data/c6/c6_data_check.json", "w") as f:
        json.dump(R, f, indent=1)
    vol.commit()
    print("C6 DATA CHECK:", R["verdict"], flush=True)
    return {"verdict": R["verdict"]}


@app.local_entrypoint()
def main():
    print(check.remote())
