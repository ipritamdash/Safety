"""tier1_audit.py — three cheap measurements that can each invalidate a current belief.

ONE job because all three need the SDAR embedding table and/or its tokenizer, so one model
load serves all of them.

1.1 VARIANCE DECOMPOSITION. The grounding stage's dev-WER plateau has sd 0.0066 (blank_s1,
    measured), and the "best epoch" sits within 1e-05 of the pure-noise prediction. Two
    explanations, needing OPPOSITE fixes:
      * MEASUREMENT noise (128 clips is too few) -> enlarging the dev set fixes it for free,
        because grounding eval is adapter-only (no decoder forward).
      * MODEL-STATE noise (SGD genuinely wanders) -> only multiple seeds fix it, ~7 per arm.
    THE DESIGN: hold the model COMPLETELY FIXED and evaluate it on many DISJOINT equal-sized
    subsets of dev-clean. With a fixed model, every difference between subsets is measurement
    noise by construction. If the sd across disjoint 128-clip subsets is ~0.0066, measurement
    explains the whole plateau. If it is much smaller, the plateau is model-state noise and no
    amount of eval enlargement will help.

1.2 ROW-NORM vs TOKEN FREQUENCY. Measured: the adapter output lies on a SPHERE (||h|| = 20.06,
    CV 1.91%) because of LayerNorm+gain, so logit_j = s*||h||*||E_j||*cos. The adapter picks
    DIRECTION ONLY, and each token's logit CEILING is fixed by its frozen row norm (median
    1.589 -> 269; blank 0.387 -> 66). PREDICTION, so far UNVERIFIED: if rare tokens have
    smaller row norms, the frozen readout carries a built-in frequency prior that training
    cannot remove. This measures it.
    HONEST LIMIT: training-text token frequencies live in feats100h_shard*.pt (9GB, not on this
    account), so frequency is computed from the dev-clean + test-clean transcripts (~5.3k clips)
    as an ENGLISH-frequency proxy, plus token id as a secondary BPE-order proxy. Stated, not
    hidden -- the hypothesis is about frequency in general, not about our 30h subset specifically.

1.3 TOKENIZER CONSISTENCY. The multi-token bottleneck figure (multi-token words fail 7.46x more
    often) came from a probe that tokenizes each word in isolation as tok(" " + w). Training
    tokenizes the WHOLE STRING, tok(it["text"]). BPE is context-dependent, so the probe's
    per-word piece counts may not match how those words are actually tokenized mid-sentence.
    This measures the disagreement rate directly, which either confirms the figure or puts a
    number on the caveat.

Run:  modal run --detach modal_apps/tier1_audit.py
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
app = modal.App("qwen-sdar-tier1")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)

ADAPTER = "/data/ctc_sft30h_blank_stair_best.pt"
SUBSET_SIZES = [128, 256, 512, 1024]


@app.function(image=img, gpu="A100", timeout=2*3600, volumes={"/data": vol}, retries=2)
def run():
    import json, math, statistics, collections, torch
    from whisper_normalizer.english import EnglishTextNormalizer
    from qwen_sdar.sdar import load_patched_sdar, SDAR_REPO_B4, SDAR_REVISION_B4
    from qwen_sdar.adapter import Adapter, measure_embedding_rms

    dev = "cuda"
    model, tok = load_patched_sdar(device=dev, dtype=torch.bfloat16,
                                  repo=SDAR_REPO_B4, revision=SDAR_REVISION_B4)
    embed = model.get_input_embeddings()
    E = embed.weight.detach().float()
    rms = measure_embedding_rms(embed.weight)
    print(f"[tier1] E {tuple(E.shape)} | per-element RMS {rms:.6f}", flush=True)
    norm = EnglishTextNormalizer()
    out = {"E_shape": list(E.shape), "E_per_element_rms": round(rms, 6)}

    # ---------- 1.2 row norms vs frequency ----------
    rn = E.norm(dim=-1)
    q = torch.quantile(rn, torch.tensor([0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0], device=dev))
    print(f"[1.2] row-norm quantiles (0/5/25/50/75/95/100): "
          f"{[round(float(x),4) for x in q]}", flush=True)
    out["row_norm_quantiles"] = [round(float(x), 4) for x in q]
    # gain init vs learned, now with the TRUE per-element RMS rather than an inferred one
    st = torch.load(ADAPTER, weights_only=False, map_location=dev)
    a_kind = st.get("adapter_kind", "conv"); a_stride = st.get("adapter_stride", 2)
    adapter = Adapter(in_dim=1024, out_dim=model.config.hidden_size, stride=a_stride,
                      adapter_kind=a_kind, target_rms=rms).to(dev).float()
    adapter.load_state_dict(st["adapter"]); adapter.eval()
    gain = float(adapter.gain.detach()); s = float(torch.exp(st["log_s"]).item())
    med_row = float(rn.median())
    out["gain_measured"] = {"init_would_be": round(rms, 6), "learned": round(gain, 6),
                            "drift_x": round(gain/rms, 2), "scale_s": round(s, 3),
                            "median_row_norm": round(med_row, 4)}
    print(f"[1.2] gain: init would be {rms:.6f}, learned {gain:.6f} -> drift {gain/rms:.1f}x",
          flush=True)

    # frequency proxy from the transcripts we have on this volume
    texts = []
    for f in ("/data/dev_clean_feats.pt", "/data/test_clean_feats.pt"):
        texts += [c["text"] for c in torch.load(f, weights_only=False, map_location="cpu")]
    freq = collections.Counter()
    for t in texts:
        freq.update(tok(norm(t), add_special_tokens=False).input_ids)
    print(f"[1.2] frequency proxy from {len(texts)} transcripts, "
          f"{len(freq)} distinct token ids", flush=True)
    ids = sorted(freq)
    fs = torch.tensor([float(freq[i]) for i in ids], device=dev).log()
    ns = rn[torch.tensor(ids, device=dev)]

    def pearson(a, b):
        a = a - a.mean(); b = b - b.mean()
        return float((a*b).sum()/(a.norm()*b.norm()+1e-12))

    def spearman(a, b):
        ra = a.argsort().argsort().float(); rb = b.argsort().argsort().float()
        return pearson(ra, rb)

    out["norm_vs_logfreq"] = {"n_tokens": len(ids),
                              "pearson": round(pearson(ns, fs), 4),
                              "spearman": round(spearman(ns, fs), 4)}
    # secondary: token id as a BPE-order proxy (lower id ~ merged earlier ~ more frequent)
    all_id = torch.arange(E.shape[0], device=dev, dtype=torch.float)
    out["norm_vs_token_id_all_rows"] = {"pearson": round(pearson(rn, all_id), 4),
                                        "spearman": round(spearman(rn, all_id), 4)}
    # norm of the tokens that ARE observed vs those never observed in the proxy
    seen = torch.zeros(E.shape[0], dtype=torch.bool, device=dev)
    seen[torch.tensor(ids, device=dev)] = True
    out["mean_row_norm_seen"] = round(float(rn[seen].mean()), 4)
    out["mean_row_norm_unseen"] = round(float(rn[~seen].mean()), 4)
    print(f"[1.2] norm vs log-freq: pearson {out['norm_vs_logfreq']['pearson']}, "
          f"spearman {out['norm_vs_logfreq']['spearman']} | "
          f"seen {out['mean_row_norm_seen']} vs unseen {out['mean_row_norm_unseen']}", flush=True)

    # ---------- 1.3 tokenizer consistency ----------
    # THE RIGHT WAY: tokenize each sentence ONCE with offset mapping, which gives the character
    # span of every piece, then attribute pieces to words by character overlap. That yields the
    # TRUE in-sentence piece count per word, directly comparable to the probe's isolated
    # tok(" " + w) count. If the fast tokenizer cannot return offsets we fall back to a
    # sentence-level total comparison and SAY SO, rather than silently reporting a weaker number.
    tc = torch.load("/data/test_clean_feats.pt", weights_only=False, map_location="cpu")
    tk_iso = {}

    def iso_pieces(w):
        if w not in tk_iso:
            tk_iso[w] = len(tok(" " + w, add_special_tokens=False).input_ids)
        return tk_iso[w]

    offsets_ok = True
    try:
        _p = tok("a test", add_special_tokens=False, return_offsets_mapping=True)
        offsets_ok = _p.get("offset_mapping") is not None
    except Exception:
        offsets_ok = False
    print(f"[1.3] offset mapping available: {offsets_ok}", flush=True)

    same = diff = 0
    iso_hist = collections.Counter(); ctx_hist = collections.Counter()
    disagree_examples = []
    multi_iso = multi_ctx = 0
    for c in tc[:1500]:
        words = norm(c["text"]).split()
        if not words:
            continue
        text = " ".join(words)
        if offsets_ok:
            enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
            offs = enc["offset_mapping"]
            # word character spans
            spans, pos = [], 0
            for w in words:
                spans.append((pos, pos+len(w))); pos += len(w) + 1
            counts = [0]*len(words)
            for (a, b) in offs:
                if b <= a:
                    continue
                for wi, (ws, we) in enumerate(spans):
                    if a < we and b > ws:      # character overlap
                        counts[wi] += 1
                        break
            for w, ctx_n in zip(words, counts):
                iso_n = iso_pieces(w)
                iso_hist[iso_n] += 1; ctx_hist[ctx_n] += 1
                multi_iso += (iso_n > 1); multi_ctx += (ctx_n > 1)
                if iso_n == ctx_n:
                    same += 1
                else:
                    diff += 1
                    if len(disagree_examples) < 8:
                        disagree_examples.append({"word": w, "isolated": iso_n,
                                                  "in_sentence": ctx_n})
        else:
            iso_total = sum(iso_pieces(w) for w in words)
            ctx_total = len(tok(text, add_special_tokens=False).input_ids)
            same += (iso_total == ctx_total); diff += (iso_total != ctx_total)

    tot = same + diff
    out["tokenizer_consistency"] = {
        "granularity": "per-word (offset mapping)" if offsets_ok else "per-sentence totals only",
        "units_checked": tot, "agree": same, "disagree": diff,
        "pct_disagree": round(100*diff/max(1, tot), 3),
        "pct_multi_token_ISOLATED": round(100*multi_iso/max(1, tot), 2) if offsets_ok else None,
        "pct_multi_token_IN_SENTENCE": round(100*multi_ctx/max(1, tot), 2) if offsets_ok else None,
        "examples": disagree_examples}
    print(f"[1.3] per-word agreement: {same} agree / {diff} disagree "
          f"({100*diff/max(1,tot):.3f}% disagree)", flush=True)
    if offsets_ok:
        print(f"[1.3] multi-token share: ISOLATED {100*multi_iso/max(1,tot):.2f}% vs "
              f"IN-SENTENCE {100*multi_ctx/max(1,tot):.2f}%  <- if these differ materially, the "
              f"7.46x figure's denominator was measured on the wrong tokenization", flush=True)

    # ---------- 1.1 variance decomposition ----------
    BLANK = E.shape[0]
    bw = st["blank_w"].to(dev).float(); bb = st["blank_b"].to(dev).float()

    def ctc_logits(h):
        return torch.cat([(h @ E.T) * s, (h @ bw + bb).unsqueeze(-1)], dim=-1)

    def _ed(r, h):
        d = list(range(len(h)+1))
        for i in range(1, len(r)+1):
            prev = d[:]; d[0] = i
            for j in range(1, len(h)+1):
                d[j] = min(prev[j]+1, d[j-1]+1, prev[j-1]+(r[i-1] != h[j-1]))
        return d[len(h)]

    dc = torch.load("/data/dev_clean_feats.pt", weights_only=False, map_location="cpu")
    # stratify by speaker so every subset spans all speakers (the file is SPEAKER-ORDERED)
    by = {}
    for c in dc:
        by.setdefault(c["spk"], []).append(c)
    order = sorted(by); strat = []; i = 0
    while True:
        added = False
        for sp in order:
            if i < len(by[sp]):
                strat.append(by[sp][i]); added = True
        if not added:
            break
        i += 1
    print(f"[1.1] dev-clean stratified: {len(strat)} clips, {len(by)} speakers", flush=True)

    per = []          # (edits, ref_words) per clip -- computed ONCE, model fixed
    with torch.no_grad():
        for k, c in enumerate(strat):
            h = adapter(c["features"].to(dev).float())
            am = ctc_logits(h).argmax(-1)
            ids_, prev = [], None
            for t in am.tolist():
                if t != prev and t != BLANK:
                    ids_.append(t)
                prev = t
            hyp = norm(tok.decode(ids_, skip_special_tokens=True)).split()
            ref = norm(c["text"]).split()
            if not ref:
                continue
            per.append((_ed(ref, hyp), len(ref)))
            if (k+1) % 500 == 0:
                print(f"[1.1] {k+1}/{len(strat)}", flush=True)

    full_wer = sum(e for e, _ in per)/sum(w for _, w in per)
    res11 = {"n_clips": len(per), "full_set_wer": round(full_wer, 5), "subsets": {}}
    for n in SUBSET_SIZES:
        wers = []
        for start in range(0, len(per) - n + 1, n):          # DISJOINT blocks
            ch = per[start:start+n]
            wers.append(sum(e for e, _ in ch)/sum(w for _, w in ch))
        if len(wers) < 2:
            continue
        mu = statistics.mean(wers); sd = statistics.stdev(wers)
        res11["subsets"][str(n)] = {"n_disjoint_subsets": len(wers), "mean": round(mu, 5),
                                    "sd": round(sd, 5), "min": round(min(wers), 5),
                                    "max": round(max(wers), 5)}
        print(f"[1.1] n={n:5d}: {len(wers):2d} disjoint subsets, WER mean {mu:.4f} "
              f"sd {sd:.4f} (range {min(wers):.4f}-{max(wers):.4f})", flush=True)
    # the two disjoint halves
    half = len(per)//2
    h1 = sum(e for e, _ in per[:half])/sum(w for _, w in per[:half])
    h2 = sum(e for e, _ in per[half:])/sum(w for _, w in per[half:])
    res11["two_disjoint_halves"] = {"half1": round(h1, 5), "half2": round(h2, 5),
                                    "abs_diff": round(abs(h1-h2), 5)}
    print(f"[1.1] disjoint halves: {h1:.4f} vs {h2:.4f} (diff {abs(h1-h2):.4f})", flush=True)
    out["variance_decomposition"] = res11

    PLATEAU_SD = 0.0066        # blank_s1, measured from W&B this session
    sd128 = res11["subsets"].get("128", {}).get("sd")
    if sd128 is not None:
        # DO NOT compare these two numbers directly -- an earlier version of this file did, and
        # the inference was INVALID. They measure different things:
        #   sd128 (here)      = spread across DIFFERENT 128-clip subsets with the model held FIXED
        #                       -> the sampling error of the ABSOLUTE WER level.
        #   PLATEAU_SD (W&B)  = epoch-to-epoch spread on ONE FIXED 128-clip set as the model changes
        #                       -> driven by the MODEL moving, since the clips are identical.
        # Because the grounding eval reuses the same clips every epoch, sampling error largely
        # CANCELS in epoch-to-epoch differences, so sd128 cannot "explain" PLATEAU_SD. Separating
        # measurement from model-state noise would require evaluating the SAME checkpoints on a
        # LARGE set; this job does not do that, and the split therefore remains UNRESOLVED.
        out["verdict_1_1"] = {
            "sampling_sd_of_absolute_level_at_128_clips": sd128,
            "sampling_sd_at_1024_clips": res11["subsets"].get("1024", {}).get("sd"),
            "fixed_set_plateau_sd_from_wandb": PLATEAU_SD,
            "what_this_settles": (
                "Every ABSOLUTE grounding WER this project quotes from a 128-clip dev set carries "
                f"a sampling sd of ~{sd128:.4f} (observed range across 21 disjoint subsets: "
                f"{res11['subsets']['128']['min']:.4f}-{res11['subsets']['128']['max']:.4f}). "
                "Enlarging dev_n is therefore justified for absolute-level accuracy."),
            "what_this_does_NOT_settle": (
                "Whether the epoch-to-epoch plateau jitter is measurement or model-state noise. "
                "Arms that SHARE a dev set cancel most sampling error, so seeds remain the only "
                "guaranteed fix for arm-vs-arm resolution."),
            "scaling_check": ("128->1024 is an 8x size increase; sqrt(8)=2.83x sd reduction "
                              "expected, observed "
                              f"{sd128/max(res11['subsets'].get('1024',{}).get('sd',1e-9),1e-9):.2f}x")}
        print(f"[1.1] VERDICT {json.dumps(out['verdict_1_1'], indent=2)}", flush=True)

    with open("/data/tier1_audit_result.json", "w") as fp:
        json.dump(out, fp, indent=2)
    vol.commit()
    print("TIER1_RESULT " + json.dumps(out), flush=True)
    return out


@app.local_entrypoint()
def main():
    fc = run.spawn()
    print(f"spawned tier1_audit -> {fc.object_id}")
