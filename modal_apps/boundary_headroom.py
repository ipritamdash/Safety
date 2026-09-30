"""boundary_headroom.py — is there headroom for a block-boundary auxiliary loss? (forward-only)

THE DECISION THIS INFORMS. Phase-3 item 2 proposes adding `boundary_ar_loss` (already written
and tested in train/sft_loss.py, wired into nothing): supervise "last position of block k
predicts the FIRST token of block k+1". It is the only leak-free AR signal available under
block-causal attention. Before paying for a training A/B, measure whether the thing it targets
is actually weak.

A DESIGN CORRECTION, recorded because it nearly cost a wrong experiment. The obvious probe --
"measure current top-1 accuracy at the positions the aux loss supervises" -- is WRONG here.
This is a masked-diffusion model: logits at position i predict the token AT i, not at i+1. The
aux loss grafts a next-token objective onto positions never trained for it, so that probe would
return near-chance and measure only "the capability is absent", not "there is headroom".

WHAT IS MEASURED INSTEAD, both forward-only on the trained champion:

  (A) THE WEAKNESS MAP -- accuracy by WITHIN-BLOCK POSITION under full-block masking.
      Decode always starts each block fully masked, so position 0 of a block is predicted with
      the least intra-block evidence: it can see clean history and audio, but none of its own
      block. Positions 1..BL-1 are scored in the same forward. If position 0 is markedly worse
      than 1..BL-1, then the FIRST token of each block is a real, localised weakness -- which is
      exactly and only what the boundary aux loss adds signal about. If position 0 is on par,
      the aux loss is aiming at a target that is not there, and the item dies for ~$0.50.

  (B) IS THE CAPABILITY LATENT OR ABSENT -- accuracy of logits at the last position of block k
      at naming the first token of block k+1, on clean teacher-forced input. Near-chance means
      the aux loss must build the capability from scratch (slower, riskier). Well above chance
      means it is latent and cheap to sharpen. This bounds the RISK of the experiment, not its
      value -- stated as such rather than dressed up as a prediction of gain.

Both are read off the SAME forwards; there is no training and no decode loop.

Run: modal run --detach modal_apps/boundary_headroom.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import modal

img = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers==4.52.3", "accelerate", "huggingface_hub",
                 "safetensors", "sentencepiece", "numpy", "einops", "peft")
    .add_local_python_source("qwen_sdar")
)
app = modal.App("qwen-sdar-boundary-headroom")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)

BL = 4
CHAMP_ADAPTER = "/data/ctc_p2_sft30h_conv_ep21.pt"
CHAMP_LORA = "/data/p3_lora30h_conv_cand20.pt"


@app.function(image=img, gpu="A100", timeout=3600, volumes={"/data": vol}, memory=32768)
def probe(n_clips: int = 200, tag: str = "boundary_headroom"):
    import json
    import torch
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from qwen_sdar.sdar import (load_patched_sdar, SDAR_REPO_B4, SDAR_REVISION_B4,
                                MASK_ID, EOS_IDS)
    from qwen_sdar.adapter import Adapter, measure_embedding_rms

    dev = "cuda"
    model, tok = load_patched_sdar(device=dev, dtype=torch.bfloat16,
                                   repo=SDAR_REPO_B4, revision=SDAR_REVISION_B4)
    model.config.fuse_cross_entropy = False
    model.requires_grad_(False)
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"]))
    st_l = torch.load(CHAMP_LORA, weights_only=False, map_location=dev)
    # same strictness as full_decode.decode(): prove the LoRA actually applied.
    pre = {k: v.detach().clone() for k, v in list(model.named_parameters()) if "lora_A" in k}
    inc = set_peft_model_state_dict(model, st_l["lora"])
    unexp = getattr(inc, "unexpected_keys", None) if inc is not None else None
    assert not unexp, f"LoRA unexpected_keys {list(unexp)[:5]} -- target_modules mismatch"
    moved = sum(1 for k, v in model.named_parameters()
                if k in pre and not torch.equal(v.detach(), pre[k]))
    assert moved > 0, "LoRA loaded but no lora_A weight changed -- refusing to probe a base model"
    model.eval()
    print(f"[probe] LoRA verified ({moved} tensors moved), epoch {st_l.get('epoch')}", flush=True)

    embed = model.get_input_embeddings()
    H = model.config.hidden_size
    ad = torch.load(CHAMP_ADAPTER, weights_only=False, map_location=dev)
    adapter = Adapter(in_dim=1024, out_dim=H, stride=ad.get("adapter_stride", 1),
                      adapter_kind=ad.get("adapter_kind", "conv"),
                      target_rms=measure_embedding_rms(embed.weight)).to(dev).float()
    adapter.load_state_dict(ad["adapter"]); adapter.eval()
    nl_id = tok.encode("\n")[-1]

    def stair(L):
        b = torch.arange(L, device=dev) // BL
        return (b[None, :] <= b[:, None])[None, None]

    def prefix_of(feats):
        h = adapter(feats.to(dev).float()).to(torch.bfloat16)
        pad = (-h.shape[0]) % BL
        if pad:
            nl = embed(torch.tensor([nl_id], device=dev)).to(h.dtype)
            h = torch.cat([h, nl.repeat(pad, 1)], dim=0)
        return h

    allc = torch.load("/data/dev_clean_feats.pt", weights_only=False)
    by = {}
    for c in allc:
        by.setdefault(c["spk"], []).append(c)
    order = sorted(by); sel, i = [], 0
    while len(sel) < n_clips:
        added = False
        for s in order:
            if i < len(by[s]) and len(sel) < n_clips:
                sel.append(by[s][i]); added = True
        if not added:
            break
        i += 1
    print(f"[probe] {len(sel)} clips, {len({c['spk'] for c in sel})} speakers", flush=True)

    # (A) accuracy by within-block position, block fully masked (the decode-time condition)
    hit = [0] * BL; tot = [0] * BL
    # (B) does position (last of block k) already name the first token of block k+1?
    b_hit = b_tot = 0
    b_top5 = 0

    with torch.no_grad():
        for ci, it in enumerate(sel):
            h = prefix_of(it["features"])
            P = h.shape[0]
            ids = tok(it["text"], add_special_tokens=False).input_ids + [EOS_IDS[0]]
            ids = ids + [EOS_IDS[0]] * ((-len(ids)) % BL)
            idse = torch.tensor(ids, device=dev)
            L = idse.shape[0]
            nblk = L // BL

            # (B) ONE clean teacher-forced forward: every text token is ground truth.
            inp = torch.cat([h, embed(idse)], dim=0).unsqueeze(0)
            lg = model(inputs_embeds=inp, attention_mask=stair(inp.shape[1])).logits[0].float()
            for b in range(1, nblk):
                src = P + b * BL - 1          # last position of the PREVIOUS block
                tgt = int(idse[b * BL])       # first token of THIS block
                top5 = torch.topk(lg[src], 5).indices.tolist()
                b_hit += int(top5[0] == tgt); b_top5 += int(tgt in top5); b_tot += 1

            # (A) one forward per block, that block FULLY masked (what decode actually faces)
            for b in range(nblk):
                s0, s1 = b * BL, (b + 1) * BL
                m = torch.zeros(L, dtype=torch.bool, device=dev)
                m[s0:] = True                 # own block hidden + future hidden, as in ce_stair
                masked = torch.where(m, torch.full_like(idse, MASK_ID), idse)
                inp = torch.cat([h, embed(masked)], dim=0).unsqueeze(0)
                lg2 = model(inputs_embeds=inp,
                            attention_mask=stair(inp.shape[1])).logits[0].float()
                pred = lg2[P + s0:P + s1].argmax(-1)
                for j in range(BL):
                    hit[j] += int(pred[j].item() == int(idse[s0 + j])); tot[j] += 1
            if (ci + 1) % 50 == 0:
                print(f"[probe] {ci+1}/{len(sel)}", flush=True)

    acc = [round(100.0 * hit[j] / max(1, tot[j]), 2) for j in range(BL)]
    res = {
        "tag": tag, "n_clips": len(sel), "BL": BL,
        "A_first_token_weakness": {
            "acc_by_within_block_position_pct": acc,
            "counts": tot,
            "pos0_minus_rest_pts": round(acc[0] - sum(acc[1:]) / max(1, len(acc[1:])), 2),
            "reading": ("position 0 is the FIRST token of a fully-masked block -- the exact "
                        "token a boundary aux loss would add signal about"),
        },
        "B_capability_latent_or_absent": {
            "top1_pct": round(100.0 * b_hit / max(1, b_tot), 2),
            "top5_pct": round(100.0 * b_top5 / max(1, b_tot), 2),
            "n": b_tot,
            "reading": ("logits at the last position of block k naming the first token of "
                        "block k+1, clean teacher-forced. Bounds RISK, not gain."),
        },
    }
    print(json.dumps(res, indent=2), flush=True)
    with open(f"/data/{tag}_result.json", "w") as f:
        json.dump(res, f, indent=2)
    vol.commit()
    return res


@app.local_entrypoint()
def main(n_clips: int = 200, tag: str = "boundary_headroom"):
    r = probe.remote(n_clips=n_clips, tag=tag)
    a = r["A_first_token_weakness"]
    print(f"\n(A) acc by within-block position: {a['acc_by_within_block_position_pct']}")
    print(f"    position 0 vs rest: {a['pos0_minus_rest_pts']:+.2f} points")
    print(f"(B) boundary next-token top1 {r['B_capability_latent_or_absent']['top1_pct']}% "
          f"top5 {r['B_capability_latent_or_absent']['top5_pct']}%")
