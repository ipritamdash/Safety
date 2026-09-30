"""token_starvation.py — is stage-1 CTC simply DATA-STARVED at the TOKEN level?

WHY THIS PROBE EXISTS. Our grounding stage runs a CTC loss whose output vocabulary is the
frozen LLM embedding table: **151,936 tokens**, on 30 hours of audio. The literature's revealed
practice for CTC heads is 128-1024 tokens (NeMo ships vocab 128 for its CTC model and 1024 for
its transducer; icefall's LibriSpeech default is 500), and acoustics-to-WORD CTC -- the
large-vocabulary limit -- required ~125,000 hours specifically to beat data sparsity. We are
~150-1000x above standard CTC vocabulary at 1/4000th of that data. "CTC targets = the LLM's BPE
vocabulary" was chosen for readout convenience, not because anything supports it for a CTC loss.

THE HYPOTHESIS: rare words fail not because they are multi-token, and not because the adapter
cannot coordinate neighbours, but because THEIR INDIVIDUAL PIECES ARE RARE TOKENS that CTC saw
a handful of times or never, in a 152k-way classification trained on 30h.

This would explain every measurement we have:
  * common 3-piece words: 0.00% error  -> their pieces are frequent tokens
  * rare 2-piece words:  33.66% error  -> their pieces are rare tokens
  * the 7.3x common-vs-rare gap AT MATCHED PIECE COUNT -> it was never about piece count
  * deeper adapters failing to ground -> more parameters on a data-starved objective

MEASURE 1 -- token exposure. For every reference word, count how often EACH of its pieces
appears in the 30h training text. Compare failed vs succeeded, and crucially compare at MATCHED
piece count so token-rarity is separated from assembly.

MEASURE 2 -- the CTC length constraint, done properly. Earlier we checked T >= L and found zero
violations. But CTC actually requires T >= L + (number of ADJACENT REPEATED tokens), because
identical neighbours need a separating blank. That correction was never applied. If a material
fraction of clips violate the true constraint, truncated output is mechanically forced and
neither architecture nor conditional independence is the story.

SANITY GATE: recompute the known 64.85% (failed rare+multi absent from the 30h text). If that
does not reproduce, the pipeline differs and nothing here is trustworthy.

READ IT:
  * failed words' pieces are far rarer than succeeded words' pieces AT MATCHED PIECE COUNT
      -> TOKEN STARVATION is the cause; the fix is the CTC target vocabulary, not the adapter.
  * piece exposure is similar for failed and succeeded
      -> starvation exonerated; assembly/CI explanations survive.

Run:  modal run modal_apps/token_starvation.py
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
app = modal.App("qwen-sdar-starve")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)

SUBSET_30H, SEED = 8550, 0
KNOWN_ABSENT_30H = 64.85


def conv_out(L_in, kernel=3, padding=1, stride=2):
    return (L_in + 2*padding - kernel)//stride + 1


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
def run():
    import json, random, torch, collections, statistics
    from whisper_normalizer.english import EnglishTextNormalizer
    from transformers import AutoTokenizer
    from qwen_sdar.sdar import SDAR_REPO_B4, SDAR_REVISION_B4

    tok = AutoTokenizer.from_pretrained(SDAR_REPO_B4, revision=SDAR_REVISION_B4,
                                        trust_remote_code=True)
    norm = EnglishTextNormalizer()
    out = {"ctc_vocab_size": len(tok)}
    print(f"[starve] CTC output vocabulary = {len(tok):,} tokens "
          f"(NeMo CTC ships 128; icefall default 500)", flush=True)

    devidx = set(json.load(open("/data/dev_split_100h.json"))["dev_indices"])
    train = []
    for sh in range(4):
        for it in torch.load(f"/data/feats100h_shard{sh}.pt", weights_only=False):
            if it["idx"] not in devidx:
                train.append({"idx": it["idx"], "text": it["text"],
                              "T": conv_out(it["features"].shape[0], stride=2)})
    train.sort(key=lambda x: x["idx"])
    sub30 = random.Random(SEED + 1).sample(train, SUBSET_30H)

    _tc = {}
    def ids_of(w):
        if w not in _tc: _tc[w] = tok(" " + w, add_special_tokens=False).input_ids
        return _tc[w]

    tokfreq = collections.Counter()
    wordfreq = collections.Counter()
    for it in sub30:
        ws = norm(it["text"]).split()
        wordfreq.update(ws)
        for w in ws:
            tokfreq.update(ids_of(w))
    nz = sum(1 for i in range(len(tok)) if tokfreq[i] > 0)
    print(f"[starve] tokens ACTUALLY SEEN in the 30h text: {nz:,} of {len(tok):,} "
          f"({100*nz/len(tok):.2f}%)", flush=True)
    out["tokens_seen_in_30h"] = nz
    out["pct_vocab_seen"] = round(100*nz/len(tok), 2)

    # ---------- MEASURE 2: the TRUE CTC length constraint ----------
    viol = viol_naive = 0
    fpt = []
    for it in sub30:
        ids = ids_of_txt = tok(norm(it["text"]), add_special_tokens=False).input_ids
        L = len(ids) + 1                                   # +1 for the EOS the target carries
        reps = sum(1 for a, b in zip(ids, ids[1:]) if a == b)
        T = it["T"]
        viol += (T < L + reps); viol_naive += (T < L)
        fpt.append(T/max(1, L))
    fpt.sort()
    out["ctc_len"] = {"pct_violating_T_lt_L": round(100*viol_naive/len(sub30), 3),
                      "pct_violating_TRUE_constraint_T_lt_L_plus_reps":
                          round(100*viol/len(sub30), 3),
                      "median_frames_per_token": round(fpt[len(fpt)//2], 3),
                      "p5_frames_per_token": round(fpt[int(.05*len(fpt))], 3)}
    print(f"\n=== MEASURE 2: CTC length feasibility (30h training clips) ===", flush=True)
    for k, v in out["ctc_len"].items():
        print(f"  {k}: {v}", flush=True)

    # ---------- MEASURE 1: token exposure, failed vs succeeded ----------
    pairs = [json.loads(l) for l in open("/data/lossfix_v3_testclean_b2_pairs.jsonl") if l.strip()]
    refs = [norm(p["ref"]).split() for p in pairs]
    tf = collections.Counter(w for r in refs for w in r)
    failed, okw = [], []
    for p, r in zip(pairs, refs):
        h = norm(p["hyp"]).split()
        for op, rw in _align(r, h):
            if rw is None: continue
            (failed if op != "ok" else okw).append(rw)

    cell = [w for w in failed if tf[w] < 20 and len(ids_of(w)) > 1]
    absent = 100*sum(1 for w in cell if wordfreq[w] == 0)/max(1, len(cell))
    out["sanity_absent_30h"] = round(absent, 2)
    print(f"\n[starve] SANITY GATE: {absent:.2f}% (known {KNOWN_ABSENT_30H})", flush=True)
    if abs(absent - KNOWN_ABSENT_30H) > 1.0:
        print("[starve] *** SANITY GATE FAILED -- do NOT trust these numbers ***", flush=True)

    def tokstat(words, label):
        rows = []
        for w in words:
            ids = ids_of(w)
            cs = [tokfreq[i] for i in ids]
            rows.append((min(cs), sum(cs)/len(cs)))
        if not rows: return None
        mins = sorted(r[0] for r in rows)
        n = len(rows)
        r = {"n": n,
             "median_RAREST_piece_count": mins[n//2],
             "pct_with_a_piece_seen_0_times": round(100*sum(1 for m in mins if m == 0)/n, 2),
             "pct_with_a_piece_seen_under_10": round(100*sum(1 for m in mins if m < 10)/n, 2)}
        print(f"  {label:34s} {r}", flush=True)
        return r

    print(f"\n=== MEASURE 1: exposure of the RAREST PIECE, AT MATCHED PIECE COUNT ===",
          flush=True)
    res = {}
    for k in (1, 2, 3):
        f = [w for w in failed if len(ids_of(w)) == k]
        o = [w for w in okw if len(ids_of(w)) == k]
        if len(f) < 25 or len(o) < 25: continue
        print(f"  --- words made of exactly {k} piece(s) ---", flush=True)
        res[f"{k}_piece_failed"] = tokstat(f, f"FAILED  ({k}-piece)")
        res[f"{k}_piece_succeeded"] = tokstat(o, f"SUCCEEDED ({k}-piece)")
    out["M1_token_exposure_by_piece_count"] = res

    with open("/data/token_starvation_result.json", "w") as fp:
        json.dump(out, fp, indent=2)
    vol.commit()
    print("\nSTARVE_RESULT " + json.dumps(out), flush=True)
    return out


@app.local_entrypoint()
def main():
    import json
    print(json.dumps(run.remote(), indent=2))
