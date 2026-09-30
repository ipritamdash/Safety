"""m2_m3.py — M2: empirical CTC-fusion ceiling (GPU); M3: G2P phoneme analysis (CPU).

M2: for every substitution error in the 40 traced free-running clips
(introspect_traces.json; clip k = position in standard shard-major dev order — verified
against introspect_decode.py:94-101,252), take the final-step top-5 candidates at that
token position, add the truth token, and ask: does the existing CTC head's frame
evidence separate truth from the committed token? Metrics:
  (a) presence_win_rate: fraction of S-errors where max-frame CTC posterior of the
      truth token beats the committed token's
  (b) fusion rank sim: score = log p_sdar + lam * log p_ctc_presence over
      {top5 U truth}, lam swept; fraction where truth lands rank-1
Gate (pre-registered): if truth-to-rank-1 gain < ~10 pts over baseline at best lam,
fusion (D3) is killed before any engineering spend.
Uses ONLY the embedding table (safetensors lazy-load) + champion adapter — no decoder.

M3: G2P phoneme edit distance for every S-error word pair across the same 40 clips
(full REF/HYP available) — replaces the crude character proxy (42.3%) with a real
homophone/near-homophone fraction.

Run:  modal run --detach modal_apps/m2_m3.py::m2
      modal run modal_apps/m2_m3.py::m3   (CPU, foreground fine)
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import modal

gpu_img = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "numpy", "transformers==4.52.3", "safetensors",
                 "huggingface_hub", "sentencepiece", "einops")
    .add_local_python_source("qwen_sdar")
)
cpu_img = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("g2p_en", "numpy", "nltk")
)
app = modal.App("qwen-sdar-m23")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)

SDAR_REPO = "JetLM/SDAR-1.7B-Chat"
SDAR_REV = "97cf0dc9a7e85433f3f71a6bbac6fec9d381294f"
LAMS = (0.0, 0.1, 0.3, 0.5, 1.0, 2.0)


def _align(ref_words, hyp_words):
    """Full word alignment with backtrace emitting (op, ref_i, hyp_i).
    NB: rec["ops"] from introspect_traces is hyp-indexed and OMITS deletions
    (introspect_decode.py:_wer_align docstring) — it cannot drive a ref-side walk.
    Review defect 1: recompute locally."""
    R, H = len(ref_words), len(hyp_words)
    d = [[0]*(H+1) for _ in range(R+1)]
    for i in range(R+1): d[i][0] = i
    for j in range(H+1): d[0][j] = j
    for i in range(1, R+1):
        for j in range(1, H+1):
            d[i][j] = min(d[i-1][j]+1, d[i][j-1]+1,
                          d[i-1][j-1]+(ref_words[i-1] != hyp_words[j-1]))
    ops, i, j = [], R, H
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i-1][j-1] + (ref_words[i-1] != hyp_words[j-1]):
            ops.append(("C" if ref_words[i-1] == hyp_words[j-1] else "S", i-1, j-1))
            i -= 1; j -= 1
        elif j > 0 and d[i][j] == d[i][j-1] + 1:
            ops.append(("I", None, j-1)); j -= 1
        else:
            ops.append(("D", i-1, None)); i -= 1
    ops.reverse()
    return ops


@app.function(image=gpu_img, gpu="A10G", timeout=3600, volumes={"/data": vol}, memory=32768)
def m2():
    import glob, json, os, torch
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from transformers import AutoTokenizer
    from qwen_sdar.adapter import Adapter

    traces = json.load(open("/data/introspect_traces.json"))["fr"]

    # embedding table only (no decoder)
    path = snapshot_download(SDAR_REPO, revision=SDAR_REV,
                             allow_patterns=["*.safetensors", "*.safetensors.index.json"])
    E = None
    for f in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
        with safe_open(f, framework="pt") as sf:
            for key in sf.keys():
                if key.endswith("embed_tokens.weight"):
                    E = sf.get_tensor(key).float().cuda()
    assert E is not None
    tok_path = snapshot_download(SDAR_REPO, revision=SDAR_REV,
                                 allow_patterns=["*.json", "*.txt", "*.jinja", "*.py"])
    tok = AutoTokenizer.from_pretrained(tok_path, trust_remote_code=True)

    st = torch.load("/data/ctc_ctc_stageAce_best.pt", weights_only=False)
    adapter = Adapter(in_dim=1024, out_dim=2048, target_rms=0.0347).cuda().float()
    adapter.load_state_dict(st["adapter"]); adapter.eval()
    s = torch.exp(st["log_s"]).item()

    # dev features in the standard order (clip k = dev[k])
    devidx = set(json.load(open("/data/dev_split_100h.json"))["dev_indices"])
    dev = []
    for sh in range(4):
        for it in torch.load(f"/data/feats100h_shard{sh}.pt", weights_only=False):
            if it["idx"] in devidx:
                dev.append(it)

    n_err, cov, pres_win = 0, 0, 0
    fused_rank1 = {lam: 0 for lam in LAMS}
    with torch.no_grad():
        for rec in traces:
            it = dev[rec["clip"]]
            assert it["text"] == rec["ref"], f"clip {rec['clip']} ref mismatch"
            h = adapter(it["features"].cuda().float())
            pctc = torch.softmax((h @ E.T) * s, dim=-1)      # (T', V)
            # review defects 2+3: key by GLOBAL position b*4+p; pre-commit
            # distribution = last top5 record with done==False; committed token
            # from the commit record (top5[0] is post-commit / wrong for forcefill)
            final_pre, committed_at = {}, {}
            for t in rec["trace"]:
                g = t["b"] * 4 + t["p"]
                if "top5" in t and not t.get("done", False):
                    final_pre[g] = t
                if "commit" in t:
                    committed_at[g] = t["commit"]
            hyp_words = rec["hyp"].split()
            ref_words = rec["ref"].split()
            s_pairs = [(ref_words[ri], hi) for op, ri, hi in _align(ref_words, hyp_words)
                       if op == "S"]
            for ref_w, hyp_wi in s_pairs:
                n_err += 1
                tok_ps = [p for p, w in enumerate(rec["word_of_tok"]) if w == hyp_wi]
                # word 0 has no leading space in the decoded stream (review defect 5)
                truth_ids = tok.encode(ref_w if hyp_wi == 0 else " " + ref_w,
                                       add_special_tokens=False)
                if not tok_ps or not truth_ids:
                    continue
                p0 = tok_ps[0]
                if p0 not in final_pre or p0 not in committed_at:
                    continue
                t5, t5p = final_pre[p0]["top5"], final_pre[p0]["top5p"]
                truth = truth_ids[0]
                committed = committed_at[p0]
                if truth == committed:
                    continue    # first-token collision: not measurable at token level
                cov += 1
                pres = pctc.max(0).values                    # (V,) max-frame posterior
                eps = 1e-9
                if pres[truth].item() > pres[committed].item():
                    pres_win += 1
                cand = list(dict.fromkeys(t5 + [committed, truth]))
                base = {c: (t5p[t5.index(c)] if c in t5 else eps) for c in cand}
                for lam in LAMS:
                    import math
                    scores = {c: math.log(base[c] + eps) +
                              lam * math.log(pres[c].item() + eps) for c in cand}
                    if max(scores, key=scores.get) == truth:
                        fused_rank1[lam] += 1
    out = {"n_S_errors": n_err, "measurable": cov,
           "presence_win_rate": round(pres_win / max(1, cov), 4),
           "fused_truth_rank1_rate": {str(l): round(fused_rank1[l] / max(1, cov), 4)
                                      for l in LAMS},
           "note": "lam=0.0 column is the no-fusion baseline; gate: best-lam minus "
                   "baseline must exceed ~0.10 to fund D3. presence uses max over ALL "
                   "frames (not word-localized): an UPPER bound on fusion value — only "
                   "a below-gate result is decisive. Forcefill commits may sit outside "
                   "the logged top5; they are added to the candidate set explicitly."}
    with open("/data/m2_fusion_ceiling.json", "w") as fp:
        json.dump(out, fp, indent=2)
    vol.commit()
    print(json.dumps(out, indent=2), flush=True)
    return out


@app.function(image=cpu_img, timeout=1800, volumes={"/data": vol})
def m3():
    import json
    from g2p_en import G2p
    import nltk
    nltk.download("averaged_perceptron_tagger_eng", quiet=True)
    g2p = G2p()

    def phones(w):
        return [p.rstrip("012") for p in g2p(w) if p.strip() and p != " "]

    def ed(a, b):
        d = [[0]*(len(b)+1) for _ in range(len(a)+1)]
        for i in range(len(a)+1): d[i][0] = i
        for j in range(len(b)+1): d[0][j] = j
        for i in range(1, len(a)+1):
            for j in range(1, len(b)+1):
                d[i][j] = min(d[i-1][j]+1, d[i][j-1]+1, d[i-1][j-1]+(a[i-1] != b[j-1]))
        return d[len(a)][len(b)]

    traces = json.load(open("/data/introspect_traces.json"))["fr"]

    def _align(ref_words, hyp_words):
        # local realignment: rec["ops"] omits deletions (review defect 1)
        R, H = len(ref_words), len(hyp_words)
        d = [[0]*(H+1) for _ in range(R+1)]
        for i in range(R+1): d[i][0] = i
        for j in range(H+1): d[0][j] = j
        for i in range(1, R+1):
            for j in range(1, H+1):
                d[i][j] = min(d[i-1][j]+1, d[i][j-1]+1,
                              d[i-1][j-1]+(ref_words[i-1] != hyp_words[j-1]))
        ops, i, j = [], R, H
        while i > 0 or j > 0:
            if i > 0 and j > 0 and d[i][j] == d[i-1][j-1] + (ref_words[i-1] != hyp_words[j-1]):
                ops.append(("C" if ref_words[i-1] == hyp_words[j-1] else "S", i-1, j-1))
                i -= 1; j -= 1
            elif j > 0 and d[i][j] == d[i][j-1] + 1:
                ops.append(("I", None, j-1)); j -= 1
            else:
                ops.append(("D", i-1, None)); i -= 1
        ops.reverse()
        return ops

    dists, pairs = [], []
    for rec in traces:
        ref_words, hyp_words = rec["ref"].split(), rec["hyp"].split()
        for op, ri, hi in _align(ref_words, hyp_words):
            if op == "S":
                pr, ph = phones(ref_words[ri]), phones(hyp_words[hi])
                d = ed(pr, ph)
                dists.append(d)
                pairs.append((ref_words[ri], hyp_words[hi], d))
    n = len(dists)
    out = {"n_substitutions": n,
           "phoneme_dist_hist": {str(k): sum(1 for d in dists if d == k) for k in range(6)},
           "dist_ge6": sum(1 for d in dists if d >= 6),
           "homophone_rate_d0": round(sum(1 for d in dists if d == 0) / max(1, n), 4),
           "near_rate_d_le2": round(sum(1 for d in dists if d <= 2) / max(1, n), 4),
           "examples_d_le1": [p for p in pairs if p[2] <= 1][:15]}
    with open("/data/m3_phoneme.json", "w") as fp:
        json.dump(out, fp, indent=2)
    vol.commit()
    print(json.dumps(out, indent=2), flush=True)
    return out


@app.local_entrypoint()
def m2_run():
    fc = m2.spawn()
    print(f"spawned m2 server-side: {fc.object_id}")


@app.local_entrypoint()
def m3_run():
    print(m3.remote())
