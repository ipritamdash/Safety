"""c6_corpus.py — C6 text-domain corpus: download, normalise, GUARD, store (~$0.30 CPU).

THE GUARD IS THE POINT. LibriSpeech was read from Project Gutenberg books, so training on
raw Gutenberg text risks memorising evaluation sentences. Every sentence is checked against
every dev-clean AND test-clean transcript — exact match after normalisation, plus an 8-gram
overlap near-duplicate test — and removals are counted in a stored report. An unmeasured
guard is not a guard.

SOURCE (v2, after independent review): the OFFICIAL LibriSpeech LM corpus (OpenSLR 11,
librispeech-lm-norm.txt) — same Gutenberg pool as the audio, normalised by the corpus
authors, with the dev/test source books ALREADY EXCLUDED at book level. A hand-picked book
list was rejected in review: IDs from memory are hallucination-prone and book-level overlap
with eval sources would be unverified. Our sentence-level guard stays as a second belt.
A 30M-word slice is taken for the screen; corpus size is a swept dial later.

Run:  python3 ops/launch.py <profile> - modal_apps/c6_corpus.py::main
"""
import modal

app = modal.App("qwen-sdar-c6-corpus")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)
img = modal.Image.debian_slim(python_version="3.11").pip_install("requests", "torch")

LM_URL = "https://www.openslr.org/resources/11/librispeech-lm-norm.txt.gz"
TARGET_WORDS = 30_000_000


@app.function(image=img, volumes={"/data": vol}, timeout=5400, memory=16384)
def build():
    import json, re, requests, torch
    ALLOWED = set("abcdefghijklmnopqrstuvwxyz' ")

    def norm(t):
        t = t.lower().replace("’", "'")
        t = "".join(c if c in ALLOWED else " " for c in t)
        return " ".join(t.split())

    # ---- evaluation transcripts the corpus must never contain -------------------------
    dev = torch.load("/data/dev_clean_feats.pt", weights_only=False)
    eval_texts = {norm(c["text"]) for c in dev}
    test = [json.loads(l) for l in open("/data/c6/testclean_refs.jsonl")]
    eval_texts |= {norm(r["ref"]) for r in test}
    eval_ngrams = set()
    for t in eval_texts:
        w = t.split()
        for i in range(len(w) - 7):
            eval_ngrams.add(" ".join(w[i:i + 8]))
    print(f"guard set: {len(eval_texts)} transcripts, {len(eval_ngrams)} 8-grams", flush=True)

    # ---- official LM corpus, sliced + guarded ----------------------------------------
    import gzip, io
    kept, dropped_exact, dropped_ngram, words = [], 0, 0, 0
    r = requests.get(LM_URL, timeout=600, stream=True)
    r.raise_for_status()
    gz = gzip.GzipFile(fileobj=io.BytesIO(r.content))
    # RANDOM sample, not a head-slice: the corpus is ordered by source, so taking the
    # first 30M words would bias the register toward whichever books sort first.
    import random
    rng = random.Random(7)
    for raw in io.TextIOWrapper(gz, encoding="utf-8", errors="ignore"):
        if rng.random() > 0.037:          # ~29.7M expected over the FULL corpus — the
                                            # 30M break is now a safety, not the terminator
                                            # (0.045 stopped ~83% through: tail books never
                                            # sampled — review catch 2026-08-11)
            continue
        s_ = norm(raw)
        n = len(s_.split())
        if not (4 <= n <= 120):
            continue
        if s_ in eval_texts:
            dropped_exact += 1; continue
        w = s_.split()
        if any(" ".join(w[i:i + 8]) in eval_ngrams for i in range(len(w) - 7)):
            dropped_ngram += 1; continue
        kept.append(s_); words += n
        if words >= TARGET_WORDS:
            break
    failed = []
    words = sum(len(s.split()) for s in kept)
    with open("/data/c6/c6_corpus.txt", "w") as f:
        f.write("\n".join(kept))
    report = {"source": "openslr-11 librispeech-lm-norm (official, test-books excluded)",
              "sentences_kept": len(kept), "words": words,
              "dropped_exact_match": dropped_exact, "dropped_8gram_overlap": dropped_ngram,
              "guard_transcripts": len(eval_texts)}
    with open("/data/c6/c6_guard_report.json", "w") as f:
        json.dump(report, f, indent=1)
    vol.commit()
    print(json.dumps(report, indent=1), flush=True)
    return report


@app.local_entrypoint()
def main():
    print(build.remote())
