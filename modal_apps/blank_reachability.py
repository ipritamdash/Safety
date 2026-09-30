"""blank_reachability.py — is our CTC blank STRUCTURALLY unreachable?

THE SUSPICION. Standard CTC is peaky: blank wins most frames, and that is a proven attractor
of the loss (Zeyer et al., arXiv:2105.14849). In our grounding stage blank is argmax on
**0.00% of frames** and p(blank) at every measured frame is 0.0000. That is not merely
"not peaky" -- it is the opposite of everything published, and it needs explaining.

THE MECHANISM WE ARE TESTING. Our CTC readout is `logits = (h @ E.T) * s`, and the blank class
is MASK_ID -- i.e. blank's "weight vector" is a FROZEN row of the decoder's input-embedding
table. The adapter is simultaneously trained (LayerNorm + gain to the measured embedding RMS)
to emit vectors that look like ordinary word embeddings. If E[MASK_ID] is far from the region
the adapter can occupy -- e.g. much smaller norm, or an outlier direction -- then the blank
logit can never compete, and CTC is running WITHOUT A USABLE BLANK.

WHY THAT WOULD BE A ROOT-CAUSE FLAW, NOT A DETAIL. Blank is how CTC expresses "nothing is
emitted here". Without it:
  * every frame must commit to some REAL token;
  * acoustic uncertainty cannot be absorbed -- it must surface as a wrong real token;
  * with T/L ~ 2.09 (measured), each target token spans ~2 frames and survives only via
    repeat-collapse, so any disagreement between those frames becomes an INSERTION.
That predicts exactly the ~41.7% insertion rate we measured at the readout, and it predicts
the rank-2 phenomenon: where the correct rare token is uncertain, some other real token wins
because "abstain" is not available.

WHAT THIS PROBE MEASURES (all cheap, no training):
  1. norm of E[MASK_ID] vs the norm distribution of ordinary token rows.
  2. the RANK of blank's logit at every frame -- is it rank ~2 (competitive) or ~150,000
     (structurally dead)?
  3. cosine between actual adapter outputs and E[MASK_ID] vs a random token row.
  4. what a TRAINABLE blank would need: the achievable logit gap.

READ IT:
  * blank rank ~ vocabulary size and |E[MASK_ID]| far below the typical row
      -> blank is STRUCTURALLY unreachable. CTC is running without an abstain option. The fix
         is a separately-parameterised trainable blank logit (2048 params), which touches the
         embedding-space constraint not at all.
  * blank rank small / norm typical
      -> blank is reachable and simply not used; the explanation lies elsewhere.

Run:  modal run modal_apps/blank_reachability.py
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
app = modal.App("qwen-sdar-blankreach")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)

CKPT = "/data/ctc_sft30h_stair_best.pt"
N_CLIPS = 300


@app.function(image=img, gpu="A10G", timeout=3600, volumes={"/data": vol}, retries=2)
def run():
    import json, torch, statistics
    from qwen_sdar.sdar import load_patched_sdar, SDAR_REPO_B4, SDAR_REVISION_B4, MASK_ID, EOS_IDS
    from qwen_sdar.adapter import Adapter, measure_embedding_rms

    dev = "cuda"
    model, tok = load_patched_sdar(device=dev, dtype=torch.bfloat16,
                                   repo=SDAR_REPO_B4, revision=SDAR_REVISION_B4)
    embed = model.get_input_embeddings()
    E = embed.weight.detach().float()
    V = E.shape[0]
    norms = E.norm(dim=1)
    bn = float(norms[MASK_ID])
    q = torch.tensor([0.01, 0.25, 0.5, 0.75, 0.99], device=E.device)
    qs = torch.quantile(norms.float(), q).tolist()
    pct_below = float((norms < bn).float().mean()) * 100
    print(f"[br] MASK_ID = {MASK_ID} | V = {V:,}", flush=True)
    print(f"[br] ||E[MASK_ID]|| = {bn:.5f}", flush=True)
    print(f"[br] row-norm quantiles  p1 {qs[0]:.5f}  p25 {qs[1]:.5f}  p50 {qs[2]:.5f}  "
          f"p75 {qs[3]:.5f}  p99 {qs[4]:.5f}", flush=True)
    print(f"[br] fraction of rows with SMALLER norm than blank: {pct_below:.2f}%", flush=True)
    out = {"MASK_ID": int(MASK_ID), "V": int(V), "blank_row_norm": round(bn, 6),
           "row_norm_quantiles": [round(x, 6) for x in qs],
           "pct_rows_smaller_than_blank": round(pct_below, 2),
           "eos_ids": [int(x) for x in EOS_IDS]}

    st = torch.load(CKPT, weights_only=False, map_location=dev)
    adapter = Adapter(in_dim=1024, out_dim=model.config.hidden_size,
                      stride=st.get("adapter_stride", 2),
                      adapter_kind=st.get("adapter_kind", "conv"),
                      target_rms=measure_embedding_rms(embed.weight)).to(dev).float()
    adapter.load_state_dict(st["adapter"]); adapter.eval()
    s = float(torch.exp(st["log_s"]).item())

    clips = torch.load("/data/test_clean_feats.pt", weights_only=False,
                       map_location="cpu")[:N_CLIPS]
    ranks, cos_blank, cos_top, gaps = [], [], [], []
    En = torch.nn.functional.normalize(E, dim=1)
    with torch.no_grad():
        for it in clips:
            h = adapter(it["features"].to(dev).float())
            logits = (h @ E.T) * s
            lb = logits[:, MASK_ID]
            ranks.extend(((logits > lb.unsqueeze(1)).sum(1) + 1).tolist())
            gaps.extend((logits.max(1).values - lb).tolist())
            hn = torch.nn.functional.normalize(h, dim=1)
            cos_blank.extend((hn @ En[MASK_ID]).tolist())
            cos_top.extend((hn @ En.T).max(1).values.tolist())
    ranks.sort()
    n = len(ranks)
    out["blank_logit_rank"] = {"n_frames": n, "p50": ranks[n//2], "p05": ranks[int(.05*n)],
                               "p95": ranks[int(.95*n)], "min": ranks[0]}
    out["cos_to_blank_row"] = round(statistics.median(cos_blank), 4)
    out["cos_to_best_row"] = round(statistics.median(cos_top), 4)
    out["median_logit_gap_top_minus_blank"] = round(statistics.median(gaps), 3)
    print(f"\n=== BLANK LOGIT RANK ACROSS {n:,} FRAMES (1 = blank would win) ===", flush=True)
    print(f"  {out['blank_logit_rank']}", flush=True)
    print(f"  median cosine(adapter output, E[MASK_ID]) = {out['cos_to_blank_row']}", flush=True)
    print(f"  median cosine(adapter output, best row)   = {out['cos_to_best_row']}", flush=True)
    print(f"  median logit gap (top - blank)            = "
          f"{out['median_logit_gap_top_minus_blank']}", flush=True)
    with open("/data/blank_reachability_result.json", "w") as fp:
        json.dump(out, fp, indent=2)
    vol.commit()
    print("\nREACH_RESULT " + json.dumps(out), flush=True)
    return out


@app.local_entrypoint()
def main():
    import json
    print(json.dumps(run.remote(), indent=2))
