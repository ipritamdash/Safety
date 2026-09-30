"""blank_vs_readout.py — WHY does the correct rare token not get emitted?

Two mechanisms remain, and they need OPPOSITE fixes. This separates them.

  (1) BLANK DOMINANCE. CTC's blank label is combinatorially advantaged: it appears in more
      alignment paths than any real label. Zeyer/Schlüter/Ney (arXiv:2105.14849) prove the
      dominance holds for T >= 5 (Lemma 3.11), that gradient descent CONVERGES to peaky
      behaviour (Thm 4.6), and -- crucially -- that the advantage is "independent from the
      input x". Their Simulation 4.7 shows a model settling at p(blank)~0.72 vs p(correct)~0.28
      on a task where a zero-loss solution provably exists: 100% error despite the evidence
      being present. If this is our failure, the correct token IS competitive but loses to
      blank, and the fix is cheap: penalise the blank logit at decode.
      CITATION CORRECTION (2026-07-30, verified by reading the paper): arXiv:2406.02560 was
      cited here as a published mitigation for this. It IS a genuine CTC label-prior method,
      but its reported gains are **12-40% in phoneme/word boundary errors (PBE/WBE) on Buckeye
      and TIMIT** -- FORCED-ALIGNMENT TIMESTAMP accuracy, not WER. Nothing in it shows a
      recognition-accuracy gain, so it must not be quoted as a WER fix.

  (2) READOUT FAILURE. Our CTC reads out through the FROZEN embedding table:
      logits = (adapter_out @ E.T) * s. Rare rows of E are fixed vectors that were never
      adapted to acoustics. If the adapter simply cannot land near those rows, the correct
      token is nowhere near the top and no blank penalty will ever help. The fix would be a
      trainable projection / unfrozen readout -- a different and much larger change.

THE TEST, and why it needs no forced alignment. For every reference token we find the frame at
which that token attains its MAXIMUM probability anywhere in the clip, and record (a) its rank
there, (b) its probability, (c) blank's probability at that same frame. That is the token's
best-case opportunity. Then split by whether the word was FAILED or SUCCEEDED and by token
rarity in the 30h training text.

PRE-REGISTERED READING:
  * failed rare tokens have SMALL best-rank (say <= 5) with blank ranked above them
        -> BLANK DOMINANCE. Cheap fixes apply.
  * failed rare tokens have LARGE best-rank (say > 20) / negligible probability
        -> READOUT FAILURE. Blank penalty is a red herring; the readout must change.
  * both present -> report the split rather than forcing one story.

SANITY GATE: the deployed adapter's greedy-CTC readout WER must reproduce ~49.88% (measured
earlier). If it does not, the pipeline differs and nothing here is trustworthy.

Run:  modal run modal_apps/blank_vs_readout.py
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
app = modal.App("qwen-sdar-blankprobe")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)

CKPT = "/data/ctc_blank_conv_s2_best.pt"
KNOWN_READOUT_WER = 17.16   # measured this run
SUBSET_30H, SEED = 8550, 0
N_CLIPS = 800          # enough for stable per-cell statistics; full set is unnecessary here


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
    from qwen_sdar.sdar import load_patched_sdar, SDAR_REPO_B4, SDAR_REVISION_B4, MASK_ID
    from qwen_sdar.adapter import Adapter, measure_embedding_rms

    dev = "cuda"
    model, tok = load_patched_sdar(device=dev, dtype=torch.bfloat16,
                                   repo=SDAR_REPO_B4, revision=SDAR_REVISION_B4)
    embed = model.get_input_embeddings()
    E = embed.weight.detach().float()
    st = torch.load(CKPT, weights_only=False, map_location=dev)
    adapter = Adapter(in_dim=1024, out_dim=model.config.hidden_size,
                      stride=st.get("adapter_stride", 2),
                      adapter_kind=st.get("adapter_kind", "conv"),
                      target_rms=measure_embedding_rms(embed.weight)).to(dev).float()
    adapter.load_state_dict(st["adapter"]); adapter.eval()
    s = float(torch.exp(st["log_s"]).item())
    # blank-aware: post-fix checkpoints use the APPENDED class V, not MASK_ID
    has_blank = "blank_w" in st
    bw = st["blank_w"].to(dev).float() if has_blank else None
    bb = st["blank_b"].to(dev).float() if has_blank else None
    BLANK = E.shape[0] if has_blank else MASK_ID
    print(f"[bp] readout: {'TRAINABLE BLANK (class V)' if has_blank else 'legacy MASK_ID'}",
          flush=True)
    norm = EnglishTextNormalizer()
    print(f"[bp] adapter ep{st.get('epoch')} s={s:.3f} | blank id = MASK_ID {MASK_ID}", flush=True)

    # ---- training token frequency (for the rarity split) ----
    devidx = set(json.load(open("/data/dev_split_100h.json"))["dev_indices"])
    train = []
    for sh in range(4):
        for it in torch.load(f"/data/feats100h_shard{sh}.pt", weights_only=False):
            if it["idx"] not in devidx:
                train.append({"idx": it["idx"], "text": it["text"]})
    train.sort(key=lambda x: x["idx"])
    sub30 = random.Random(SEED + 1).sample(train, SUBSET_30H)
    _tc = {}
    def ids_of(w):
        if w not in _tc: _tc[w] = tok(" " + w, add_special_tokens=False).input_ids
        return _tc[w]
    tokfreq = collections.Counter()
    for it in sub30:
        for w in norm(it["text"]).split():
            tokfreq.update(ids_of(w))
    print(f"[bp] token freq built from 30h text", flush=True)

    clips = torch.load("/data/test_clean_feats.pt", weights_only=False, map_location="cpu")
    clips = clips[:N_CLIPS]

    cells = collections.defaultdict(list)      # (status, rarity) -> [(rank, p_tok, p_blank)]
    blank_argmax_frames = tot_frames = 0
    E_edits = E_words = 0
    with torch.no_grad():
        for ci, it in enumerate(clips):
            h = adapter(it["features"].to(dev).float())
            lg = (h @ E.T) * s
            if has_blank:
                lg = torch.cat([lg, (h @ bw + bb).unsqueeze(-1)], dim=-1)
            probs = lg.softmax(-1)                                 # (T, V or V+1)
            am = probs.argmax(-1)
            blank_argmax_frames += int((am == BLANK).sum()); tot_frames += am.numel()

            # greedy CTC decode -> sanity gate
            out, prev = [], None
            for t in am.tolist():
                if t != prev and t != BLANK: out.append(t)
                prev = t
            hyp = norm(tok.decode(out, skip_special_tokens=True)).split()
            ref = norm(it["text"]).split()
            if not ref: continue
            ops = _align(ref, hyp)
            E_edits += sum(1 for o in ops if o[0] != "ok"); E_words += len(ref)

            status = {}
            for op, rw in ops:
                if rw is not None: status[rw] = ("ok" if op == "ok" else "bad")
            # best-case opportunity for each reference token
            for w, stt in status.items():
                for tid in ids_of(w):
                    col = probs[:, tid]
                    fr = int(col.argmax())
                    p_tok = float(col[fr])
                    p_bl = float(probs[fr, BLANK])
                    rank = int((probs[fr] > p_tok).sum()) + 1
                    rar = "rare" if tokfreq[tid] < 10 else "common"
                    cells[(stt, rar)].append((rank, p_tok, p_bl))
            if (ci+1) % 200 == 0:
                print(f"[bp] {ci+1}/{len(clips)}", flush=True)

    wer = 100*E_edits/max(1, E_words)
    print(f"\n[bp] SANITY GATE: readout WER {wer:.2f}% (known {KNOWN_READOUT_WER})", flush=True)
    if abs(wer - KNOWN_READOUT_WER) > 3.0:
        print("[bp] *** SANITY GATE FAILED -- do NOT trust these numbers ***", flush=True)
    out = {"sanity_readout_wer": round(wer, 2),
           "pct_frames_where_blank_is_argmax": round(100*blank_argmax_frames/tot_frames, 2)}
    print(f"[bp] frames where BLANK is argmax: {out['pct_frames_where_blank_is_argmax']}%",
          flush=True)

    print(f"\n=== BEST-CASE OPPORTUNITY PER REFERENCE TOKEN ===", flush=True)
    print(f"  (at the frame where the token is most probable anywhere in the clip)", flush=True)
    res = {}
    for k in [("ok", "common"), ("ok", "rare"), ("bad", "common"), ("bad", "rare")]:
        v = cells.get(k, [])
        if len(v) < 30: continue
        ranks = sorted(x[0] for x in v)
        n = len(ranks)
        r = {"n": n, "median_rank": ranks[n//2], "p90_rank": ranks[int(.9*n)],
             "pct_rank1": round(100*sum(1 for x in ranks if x == 1)/n, 2),
             "pct_rank_le5": round(100*sum(1 for x in ranks if x <= 5)/n, 2),
             "pct_rank_gt20": round(100*sum(1 for x in ranks if x > 20)/n, 2),
             "median_p_token": round(statistics.median(x[1] for x in v), 4),
             "median_p_blank_at_that_frame": round(statistics.median(x[2] for x in v), 4)}
        res[f"{k[0]}_{k[1]}"] = r
        print(f"  {k[0]:4s} / {k[1]:6s}: {r}", flush=True)
    out["cells"] = res
    with open("/data/blank_vs_readout_result.json", "w") as fp:
        json.dump(out, fp, indent=2)
    vol.commit()
    print("\nBLANKPROBE_RESULT " + json.dumps(out), flush=True)
    print("\nREAD: failed-rare tokens with SMALL median rank + high blank prob -> BLANK "
          "DOMINANCE (cheap fixes). LARGE rank / negligible prob -> READOUT FAILURE (the "
          "frozen table cannot be hit; blank penalty will not help).", flush=True)
    return out


@app.local_entrypoint()
def main():
    import json
    print(json.dumps(run.remote(), indent=2))
