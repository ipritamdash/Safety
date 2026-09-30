"""settle_prefix.py — decide what Stage B should feed the frozen decoder as the audio prefix.

Uses the grounded Stage-A adapter (ctc_ctc_stageA_best.pt). For held-out dev clips, mask
the ENTIRE transcript and feed the frozen decoder only [prefix ++ N masks], then measure
how well it recovers the true tokens (cross-entropy + top-1 accuracy). No training, no
LoRA — this measures which prefix FORMAT the decoder can already read, i.e. the best
starting point for Stage B.

Four prefix candidates:
  raw_h : adapter continuous output h                         (SLAM-ASR soft prompt)
  recon : softmax((h @ E.T)*s) @ E  -- on the embedding manifold by construction (LegoSLM)
  draft : embeddings of the CTC-greedy token ids              (dLLM-ASR rough draft)
  zero  : no prefix                                           (baseline; audio ignored)

Lower CE / higher accuracy = the decoder reads that prefix better = Stage B should use it.

Run:  modal run modal_apps/exploratory/settle_prefix.py
"""
import sys
import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import modal

sdar_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers==4.52.3", "accelerate", "huggingface_hub",
                 "safetensors", "sentencepiece", "peft", "numpy", "einops")
    .add_local_python_source("qwen_sdar")
)
app = modal.App("qwen-sdar-prefix")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)


@app.function(image=sdar_image, gpu="A10G", timeout=1800, volumes={"/data": vol}, memory=32768)
def settle(n=16):
    import json, torch
    from qwen_sdar.sdar import (load_patched_sdar, SDAR_REPO_B4, SDAR_REVISION_B4, MASK_ID)
    from qwen_sdar.adapter import Adapter, measure_embedding_rms

    model, tok = load_patched_sdar(device="cuda", dtype=torch.bfloat16,
                                   repo=SDAR_REPO_B4, revision=SDAR_REVISION_B4)
    model.config.fuse_cross_entropy = False
    model.eval()
    embed = model.get_input_embeddings()
    E = embed.weight.detach().float()
    Ebf = embed.weight.detach()
    H = model.config.hidden_size

    # grounded adapter + its learnable scale
    st = torch.load("/data/ctc_ctc_stageA_best.pt", weights_only=False)
    print(f"adapter from epoch {st.get('epoch')}, dev_wer {st.get('dev_wer')}", flush=True)
    dev_feat_dim = 1024
    adapter = Adapter(in_dim=dev_feat_dim, out_dim=H,
                      target_rms=measure_embedding_rms(embed.weight)).cuda().float()
    adapter.load_state_dict(st["adapter"]); adapter.eval()
    s = torch.exp(st["log_s"].to("cuda")).item()

    # held-out dev clips (same split as Stage A)
    devidx = set(json.load(open("/data/dev_split_100h.json"))["dev_indices"])
    dev = []
    for sh in range(4):
        for it in torch.load(f"/data/feats100h_shard{sh}.pt", weights_only=False):
            if it["idx"] in devidx:
                dev.append(it)
    dev = dev[:n]

    def ctc_greedy_ids(h):
        ids = (h @ E.T).argmax(-1).tolist()
        out, prev = [], None
        for t in ids:
            if t != prev and t != MASK_ID:
                out.append(t)
            prev = t
        return out

    methods = ["zero", "raw_h", "recon", "draft"]
    agg = {m: {"ce": [], "acc": []} for m in methods}
    with torch.no_grad():
        for it in dev:
            h = adapter(it["features"].cuda().float())              # (T', H) fp32
            ids = tok(it["text"], add_special_tokens=False).input_ids
            tgt = torch.tensor(ids, device="cuda")
            N = len(ids)
            mask_block = embed(torch.full((N,), MASK_ID, device="cuda"))   # (N, H) bf16

            prefixes = {
                "zero": None,
                "raw_h": h.to(torch.bfloat16),
                "recon": (torch.softmax((h @ E.T) * s, dim=-1) @ Ebf),     # (T', H) bf16, on-manifold
                "draft": Ebf[torch.tensor(ctc_greedy_ids(h), device="cuda")]
                         if ctc_greedy_ids(h) else mask_block[:1],
            }
            for m, pre in prefixes.items():
                inp = mask_block if pre is None else torch.cat([pre, mask_block], dim=0)
                logits = model(inputs_embeds=inp.unsqueeze(0),
                               attention_mask=torch.ones(1, inp.shape[0], device="cuda", dtype=torch.long)
                               ).logits.float()
                pred = logits[0, -N:]                                       # (N, V) transcript slots
                agg[m]["ce"].append(torch.nn.functional.cross_entropy(pred, tgt).item())
                agg[m]["acc"].append((pred.argmax(-1) == tgt).float().mean().item())

    out = {m: {"ce": round(sum(v["ce"])/len(v["ce"]), 3),
               "acc": round(sum(v["acc"])/len(v["acc"]), 3)} for m, v in agg.items()}
    best = min(out, key=lambda m: out[m]["ce"])
    result = {"n": len(dev), "scale": round(s, 1), "per_method": out, "best_by_ce": best}
    print(json.dumps(result, indent=2), flush=True)
    with open("/data/prefix_settle.json", "w") as fp:
        json.dump(result, fp, indent=2)
    vol.commit()
    return result


@app.local_entrypoint()
def main():
    print(settle.remote())
