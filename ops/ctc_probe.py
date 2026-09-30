#!/usr/bin/env python3
"""ctc_probe.py — is the grounding-stage CTC head usable as a spelling referee?

The CTC head is trained in stages 1-2 and then never used at inference. Two decode-side
repair ideas depend on it, so this measures whether it is good enough BEFORE either is built:

  Q1  Standalone quality. Greedy CTC WER over the evaluation set. If this is far worse than
      the diffusion decode, CTC is still usable as a second opinion, but only as a scorer,
      never as a source of hypotheses.

  Q2  THE DECIDING TEST — can CTC rank a correct spelling above the decoder's wrong one?
      For every substitution the diffusion decode made, score the reference word and the
      hypothesis word under the CTC distribution over the same audio, and check which wins.
      A referee that cannot separate them is useless regardless of its own WER.

Scoring for Q2 is the CTC forward score of a candidate token sequence restricted to the
frames aligned to that word, computed with the standard forward algorithm in log space.

Usage (box):
  python3 ops/ctc_probe.py --adapter /home/ckpts/p100_sft_avg.pt \
      --feats /home/data/test_clean_feats.pt --pairs <decode_pairs.jsonl> \
      --out /home/p400box/out/ctc_probe.json [--n 400]
"""
import argparse
import json
import math
import os
import re
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "train"))

WORD = re.compile(r"[a-z']+")


def ctc_logprob(logp, ids, blank):
    """CTC forward score of `ids` over frames `logp` (T,V+1), log space. -inf if infeasible."""
    T = logp.shape[0]
    S = 2 * len(ids) + 1
    if T < len(ids):
        return float("-inf")
    NEG = float("-inf")
    ext = [blank]
    for i in ids:
        ext += [i, blank]
    a = [NEG] * S
    a[0] = logp[0, blank].item()
    if S > 1:
        a[1] = logp[0, ext[1]].item()
    for t in range(1, T):
        prev, a = a, [NEG] * S
        for s in range(S):
            best = prev[s]
            if s > 0:
                best = max(best, prev[s - 1])
            if s > 1 and ext[s] != blank and ext[s] != ext[s - 2]:
                best = max(best, prev[s - 2])
            if best > NEG:
                a[s] = best + logp[t, ext[s]].item()
    return max(a[-1], a[-2] if S > 1 else NEG)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--feats", required=True)
    ap.add_argument("--pairs", required=True, help="a completed decode's pairs jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=400, help="clips for Q1/Q2 (0 = all)")
    a = ap.parse_args()

    import jiwer
    from whisper_normalizer.english import EnglishTextNormalizer
    from qwen_sdar.sdar import load_patched_sdar, SDAR_REPO, SDAR_REVISION
    from qwen_sdar.adapter import Adapter, measure_embedding_rms
    from sft_loss import ctc_readout, ctc_greedy_ids
    from wer import corpus_wer

    dev = "cuda"
    nrm = EnglishTextNormalizer()
    model, tok = load_patched_sdar(device=dev, dtype=torch.bfloat16,
                                   repo=SDAR_REPO, revision=SDAR_REVISION)
    model.requires_grad_(False); model.eval()
    embed = model.get_input_embeddings()
    H = model.config.hidden_size

    st = torch.load(a.adapter, weights_only=False, map_location=dev)
    for k in ("log_s", "blank_w", "blank_b"):
        assert k in st, f"{a.adapter} has no {k} — not a grounded checkpoint"
    adapter = Adapter(in_dim=int(st.get("in_dim") or 1024), out_dim=H,
                      stride=st.get("adapter_stride", 1),
                      adapter_kind=st.get("adapter_kind", "conv"),
                      target_rms=measure_embedding_rms(embed.weight)).to(dev).float()
    adapter.load_state_dict(st["adapter"]); adapter.eval()
    E = embed.weight.detach().float()
    log_s = st["log_s"].to(dev).float()
    blank_w = st["blank_w"].to(dev).float()
    blank_b = st["blank_b"].to(dev).float()
    blank = E.shape[0]
    print(f"[probe] CTC head loaded: log_s={float(torch.exp(log_s)):.3f} "
          f"vocab={blank} (+blank)", flush=True)

    clips = torch.load(a.feats, weights_only=False)
    raw = [json.loads(l) for l in open(a.pairs)]
    if raw and "__opts__" in raw[0]:
        raw = raw[1:]
    assert len(raw) == len(clips), f"pairs {len(raw)} vs feats {len(clips)}"
    n = a.n or len(clips)
    sel = list(range(min(n, len(clips))))

    res = {"adapter": a.adapter, "n_clips": len(sel)}

    # ---- Q1: standalone greedy CTC WER --------------------------------------------------
    ctc_pairs, cache = [], {}
    with torch.no_grad():
        for i in sel:
            h = adapter(clips[i]["features"].to(dev).float())
            cache[i] = h
            ids = ctc_greedy_ids(h, E, log_s, blank_w, blank_b)
            hyp = tok.decode(ids, skip_special_tokens=True).strip()
            ctc_pairs.append((clips[i]["text"], hyp))
    res["q1_ctc_greedy_wer"] = round(corpus_wer(ctc_pairs, nrm), 3)
    res["q1_diffusion_wer_same_clips"] = round(
        corpus_wer([(raw[i]["ref"], raw[i]["hyp"]) for i in sel], nrm), 3)
    print(f"[Q1] CTC greedy {res['q1_ctc_greedy_wer']} vs "
          f"diffusion {res['q1_diffusion_wer_same_clips']} on the same clips", flush=True)

    # ---- Q2: can CTC rank the reference word above the decoder's wrong word? -----------
    def toks(w):
        return tok(" " + w, add_special_tokens=False).input_ids

    ok = tie = bad = skipped = 0
    examples = []
    with torch.no_grad():
        for i in sel:
            r, hy = nrm(raw[i]["ref"]), nrm(raw[i]["hyp"])
            if not r.strip():
                continue
            o = jiwer.process_words([r], [hy])
            rw, hw = r.split(), hy.split()
            if not len(rw):
                continue
            logp = torch.log_softmax(
                ctc_readout(cache[i].float(), E, log_s, blank_w, blank_b), dim=-1).cpu()
            T = logp.shape[0]
            for ch in o.alignments[0]:
                if ch.type != "substitute":
                    continue
                for k in range(ch.ref_end_idx - ch.ref_start_idx):
                    ri, hi = ch.ref_start_idx + k, ch.hyp_start_idx + k
                    if ri >= len(rw) or hi >= len(hw):
                        continue
                    # frame window: proportional position of the word in the utterance,
                    # padded generously — CTC peaks are sparse, so a loose window is safer
                    lo = max(0, int(T * ri / len(rw)) - 6)
                    hi_f = min(T, int(T * (ri + 1) / len(rw)) + 6)
                    win = logp[lo:hi_f]
                    tr, th = toks(rw[ri]), toks(hw[hi])
                    sr = ctc_logprob(win, tr, blank)
                    sh = ctc_logprob(win, th, blank)
                    if sr == float("-inf") and sh == float("-inf"):
                        skipped += 1
                        continue
                    if sr > sh:
                        ok += 1
                        if len(examples) < 10:
                            examples.append(f"{rw[ri]} ({sr:.1f}) > {hw[hi]} ({sh:.1f}) OK")
                    elif sr == sh:
                        tie += 1
                    else:
                        bad += 1
    tot = ok + tie + bad
    res["q2"] = {"substitutions_scored": tot, "ctc_prefers_reference": ok,
                 "ties": tie, "ctc_prefers_hypothesis": bad, "infeasible_skipped": skipped,
                 "accuracy_pct": round(100.0 * ok / max(1, tot), 1),
                 "examples": examples}
    print(f"[Q2] CTC prefers the CORRECT word in {ok}/{tot} substitutions "
          f"= {res['q2']['accuracy_pct']}% (ties {tie}, skipped {skipped})", flush=True)
    verdict = ("USABLE — build the repair pass" if res["q2"]["accuracy_pct"] >= 70 else
               "NOT USABLE — abandon CTC-guided repair")
    res["verdict"] = verdict
    print(f"[verdict] {verdict}  (threshold: 70%)", flush=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
