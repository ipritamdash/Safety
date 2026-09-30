"""alt_hypotheses.py — test TWO alternative explanations for the multi-token failure.

The architectural story ("the adapter has a 240 ms window and no coupling between neighbouring
outputs, so multi-token words cannot be assembled") is CONSISTENT with our measurements but is
NOT proven. The graft tests it. These two probes test explanations that would make the
architecture innocent, and they were both flagged and then skipped.

HYPOTHESIS A -- EMBEDDING-SPACE GEOMETRY.
  Stage-1 grounding regresses the adapter output INTO the frozen input-embedding table E. If
  CONTINUATION subwords (the non-word-initial pieces that multi-token words are built from)
  occupy a denser, lower-margin region of E than word-initial tokens, then their regression
  target is intrinsically harder to hit -- with no reference to receptive field at all.
  MEASURE: nearest-neighbour cosine similarity within E, word-initial vs continuation tokens.
    higher NN-cosine = more crowded = harder to hit precisely.
  READ: materially more crowded for continuations -> geometry is a real contributor and the
        architectural attribution is at least partly wrong.
        similar or less crowded -> geometry exonerated.

HYPOTHESIS B -- SUBWORD-BIGRAM EXPOSURE.
  Our frequency control counted WORDS. It never controlled for how often the specific PIECE-PAIR
  was seen. A rare word built from common pieces whose PAIRING never occurred is an exposure
  failure, not an architectural one.
  CONFOUND, and how it is handled: failing words are rarer, so their bigrams are trivially
  rarer. We therefore compare ONLY among words that are COMPLETELY ABSENT from the training
  text (word count == 0), where word-level exposure is identical (zero) by construction, and
  ask whether the FAILED ones had rarer piece-pairs than the SUCCEEDED ones.
  READ: failed words' bigrams much rarer at matched (zero) word exposure -> exposure explains
        it. Similar -> exposure exonerated and the deficit is representational.

SANITY GATE: this script recomputes the coverage statistic already measured
(64.85% of failed rare+multi words absent from the 30h text). If that does not reproduce, the
text pipeline differs from the earlier run and NO number here should be trusted.

Run:  modal run modal_apps/alt_hypotheses.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import modal

img = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers==4.52.3", "accelerate", "numpy", "safetensors",
                 "sentencepiece", "huggingface_hub", "whisper_normalizer", "einops")
    .add_local_python_source("qwen_sdar")
)
app = modal.App("qwen-sdar-althyp")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)

SUBSET_30H, SEED = 8550, 0
KNOWN_ABSENT_30H = 64.85          # sanity gate, from coverage_probe_result.json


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


@app.function(image=img, gpu="A10G", timeout=2*3600, volumes={"/data": vol}, retries=2)
def run():
    import json, random, torch, collections, statistics
    from whisper_normalizer.english import EnglishTextNormalizer
    from qwen_sdar.sdar import load_patched_sdar, SDAR_REPO_B4, SDAR_REVISION_B4
    from qwen_sdar.adapter import measure_embedding_rms

    dev = "cuda"
    model, tok = load_patched_sdar(device=dev, dtype=torch.bfloat16,
                                   repo=SDAR_REPO_B4, revision=SDAR_REVISION_B4)
    embed = model.get_input_embeddings()
    E = embed.weight.detach().float()
    rms = float(measure_embedding_rms(embed.weight))
    print(f"[alt] E {tuple(E.shape)} | measured embedding RMS {rms:.4f}", flush=True)
    assert E.shape[0] == 151936 and E.shape[1] == 2048, f"unexpected E shape {tuple(E.shape)}"
    assert 0.01 < rms < 0.05, f"embedding RMS {rms} outside the previously measured ~0.019"
    out = {"E_shape": list(E.shape), "embedding_rms": round(rms, 5)}

    # ---------------- HYPOTHESIS A: geometry of E ----------------
    toks = tok.convert_ids_to_tokens(list(range(E.shape[0])))
    init_ids, cont_ids = [], []
    for i, t in enumerate(toks):
        if t is None or t.startswith("<") or len(t) < 2:
            continue
        core = t[1:] if t.startswith("Ġ") else t
        if not core.isalpha():                      # letters only -> comparable populations
            continue
        (init_ids if t.startswith("Ġ") else cont_ids).append(i)
    print(f"[alt] alphabetic tokens: word-initial {len(init_ids):,} | "
          f"continuation {len(cont_ids):,}", flush=True)

    En = torch.nn.functional.normalize(E, dim=1)
    def nn_cos(ids, n=4000):
        random.Random(0).shuffle(ids)
        sel = ids[:n]
        vals = []
        Q = En[sel]                                   # (n, H)
        for s in range(0, len(sel), 256):
            q = Q[s:s+256]
            sims = q @ En.T                           # (b, V)
            for r, gi in enumerate(sel[s:s+256]):
                sims[r, gi] = -2.0                    # exclude self
            vals.extend(sims.max(dim=1).values.tolist())
        return vals
    vi, vc = nn_cos(list(init_ids)), nn_cos(list(cont_ids))
    def stat(v):
        v = sorted(v)
        return {"n": len(v), "mean": round(sum(v)/len(v), 4),
                "p50": round(v[len(v)//2], 4), "p90": round(v[int(.9*len(v))], 4)}
    out["A_geometry"] = {"word_initial": stat(vi), "continuation": stat(vc)}
    print(f"\n=== HYPOTHESIS A: nearest-neighbour cosine in E (higher = more crowded) ===",
          flush=True)
    print(f"  word-initial tokens : {out['A_geometry']['word_initial']}", flush=True)
    print(f"  continuation tokens : {out['A_geometry']['continuation']}", flush=True)
    d = out["A_geometry"]["continuation"]["mean"] - out["A_geometry"]["word_initial"]["mean"]
    out["A_delta_mean_nn_cos"] = round(d, 4)
    print(f"  delta (continuation - initial) = {d:+.4f}   "
          f"{'-> continuations MORE crowded' if d > 0.01 else '-> no material crowding gap'}",
          flush=True)

    # ---------------- shared text pipeline ----------------
    norm = EnglishTextNormalizer()
    devidx = set(json.load(open("/data/dev_split_100h.json"))["dev_indices"])
    train = []
    for sh in range(4):
        for it in torch.load(f"/data/feats100h_shard{sh}.pt", weights_only=False):
            if it["idx"] not in devidx:
                train.append({"idx": it["idx"], "text": it["text"]})
    train.sort(key=lambda x: x["idx"])
    sub30 = random.Random(SEED + 1).sample(train, SUBSET_30H)
    wcount = collections.Counter()
    bigram = collections.Counter()
    for it in sub30:
        ws = norm(it["text"]).split()
        wcount.update(ws)
        for w in ws:
            ids = tok(" " + w, add_special_tokens=False).input_ids
            for a, b in zip(ids, ids[1:]):
                bigram[(a, b)] += 1
    print(f"\n[alt] 30h text: {len(wcount):,} distinct words, {len(bigram):,} distinct "
          f"piece-pairs", flush=True)

    pairs = [json.loads(l) for l in open("/data/lossfix_v3_testclean_b2_pairs.jsonl") if l.strip()]
    refs = [norm(p["ref"]).split() for p in pairs]
    tf = collections.Counter(w for r in refs for w in r)
    _tc = {}
    def ids_of(w):
        if w not in _tc: _tc[w] = tok(" " + w, add_special_tokens=False).input_ids
        return _tc[w]

    failed, okw = [], []
    for p, r in zip(pairs, refs):
        h = norm(p["hyp"]).split()
        for op, rw in _align(r, h):
            if rw is None: continue
            (failed if op != "ok" else okw).append(rw)

    # SANITY GATE
    cell = [w for w in failed if tf[w] < 20 and len(ids_of(w)) > 1]
    absent = 100*sum(1 for w in cell if wcount[w] == 0)/max(1, len(cell))
    print(f"\n[alt] SANITY GATE: failed rare+multi absent from 30h = {absent:.2f}% "
          f"(known {KNOWN_ABSENT_30H})", flush=True)
    out["sanity_absent_30h"] = round(absent, 2)
    if abs(absent - KNOWN_ABSENT_30H) > 1.0:
        print("[alt] *** SANITY GATE FAILED -- text pipeline differs; do NOT trust these "
              "numbers ***", flush=True)

    # ---------------- HYPOTHESIS B: bigram exposure at MATCHED (zero) word exposure ----------
    def bg_stats(words):
        seen_frac, allseen = [], 0
        n = 0
        for w in words:
            ids = ids_of(w)
            if len(ids) < 2: continue
            bs = list(zip(ids, ids[1:]))
            k = sum(1 for b in bs if bigram[b] > 0)
            seen_frac.append(k/len(bs)); allseen += (k == len(bs)); n += 1
        if not n: return None
        return {"n": n, "mean_frac_pairs_seen": round(sum(seen_frac)/n, 4),
                "pct_all_pairs_seen": round(100*allseen/n, 2)}
    f0 = [w for w in failed if wcount[w] == 0 and len(ids_of(w)) > 1]
    o0 = [w for w in okw    if wcount[w] == 0 and len(ids_of(w)) > 1]
    out["B_bigram_matched_zero_word_exposure"] = {"failed": bg_stats(f0), "succeeded": bg_stats(o0)}
    print(f"\n=== HYPOTHESIS B: piece-pair exposure among multi-token words the model NEVER "
          f"saw (word count == 0 for both groups) ===", flush=True)
    print(f"  FAILED    : {out['B_bigram_matched_zero_word_exposure']['failed']}", flush=True)
    print(f"  SUCCEEDED : {out['B_bigram_matched_zero_word_exposure']['succeeded']}", flush=True)

    with open("/data/alt_hypotheses_result.json", "w") as fp:
        json.dump(out, fp, indent=2)
    vol.commit()
    print("\nALT_RESULT " + json.dumps(out), flush=True)
    return out


@app.local_entrypoint()
def main():
    import json
    print(json.dumps(run.remote(), indent=2))
