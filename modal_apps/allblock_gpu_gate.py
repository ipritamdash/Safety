"""allblock_gpu_gate.py — the two things the CPU gate could not cover: RoPE and throughput.

tests/test_allblock_equality.py proved the MASK is right (27/27, three-layer mock, six layout
shapes). It could not cover two things, both named there rather than glossed:

  1. RoPE. The mock has no positional encoding, so it cannot show that giving the noisy and
     clean copies IDENTICAL position ids is handled correctly by the real rotary embedding.
     This is the one design choice that could still be wrong.
  2. Throughput. Whether ~11x supervision for ~+19% sequence length is worth it on real
     hardware, where attention is quadratic in length.

HOW RoPE IS JUDGED, given what the batched gate established. Changing sequence shape changes
which SDPA backend PyTorch selects, so raw logits will NOT match bit-for-bit between a P+L
single-block forward and a P+2L all-block forward -- that is kernel rounding, already measured
and understood, not a bug. The discriminating metric is TOP-1 AGREEMENT: kernel rounding flips
almost no argmaxes, while a RoPE misalignment (clean history rotated to the wrong positions)
would move attention itself and flip many, structurally. A single-block-vs-single-block rerun
gives the floor to compare against.

Run: modal run --detach modal_apps/allblock_gpu_gate.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import modal

img = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers==4.52.3", "accelerate", "huggingface_hub",
                 "safetensors", "sentencepiece", "numpy", "einops")
    .add_local_python_source("qwen_sdar")
    .add_local_dir(str(pathlib.Path(__file__).resolve().parents[1] / "train"),
                   remote_path="/root/train")
)
app = modal.App("qwen-sdar-allblock-gate")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)

BL = 4
ADAPTER = "/data/ctc_p2_sft30h_conv_ep21.pt"


@app.function(image=img, gpu="A100", timeout=3600, volumes={"/data": vol}, memory=32768)
def gate(n_clips: int = 16, tag: str = "allblock_gpu_gate"):
    import json, time
    import torch
    sys.path.insert(0, "/root/train")
    from allblock import allblock_layout, allblock_inputs
    from qwen_sdar.sdar import (load_patched_sdar, SDAR_REPO_B4, SDAR_REVISION_B4,
                                MASK_ID, EOS_IDS)
    from qwen_sdar.adapter import Adapter, measure_embedding_rms

    dev = "cuda"
    model, tok = load_patched_sdar(device=dev, dtype=torch.bfloat16,
                                   repo=SDAR_REPO_B4, revision=SDAR_REVISION_B4)
    model.config.fuse_cross_entropy = False
    model.requires_grad_(False); model.eval()
    embed = model.get_input_embeddings()
    H = model.config.hidden_size
    nl_id = tok.encode("\n")[-1]

    ad = torch.load(ADAPTER, weights_only=False, map_location=dev)
    adapter = Adapter(in_dim=1024, out_dim=H, stride=ad.get("adapter_stride", 1),
                      adapter_kind=ad.get("adapter_kind", "conv"),
                      target_rms=measure_embedding_rms(embed.weight)).to(dev).float()
    adapter.load_state_dict(ad["adapter"]); adapter.eval()

    def prefix_of(feats):
        h = adapter(feats.to(dev).float()).to(torch.bfloat16)
        pad = (-h.shape[0]) % BL
        if pad:
            nl = embed(torch.tensor([nl_id], device=dev)).to(h.dtype)
            h = torch.cat([h, nl.repeat(pad, 1)], dim=0)
        return h

    def stair(L):
        b = torch.arange(L, device=dev) // BL
        return (b[None, :] <= b[:, None])[None, None]

    clips = torch.load("/data/dev_clean_feats.pt", weights_only=False)[:n_clips]
    g = torch.Generator(device="cpu").manual_seed(0)

    agree_hits = agree_tot = 0
    floor_hits = floor_tot = 0
    max_abs = 0.0
    t_single = t_all = 0.0

    with torch.no_grad():
        for it in clips:
            h = prefix_of(it["features"]); P = h.shape[0]
            ids = tok(it["text"], add_special_tokens=False).input_ids + [EOS_IDS[0]]
            ids = ids + [EOS_IDS[0]] * ((-len(ids)) % BL)
            idse = torch.tensor(ids, device=dev)
            L = idse.shape[0]; nblk = L // BL

            # one independent mask draw per block, exactly as ce_stair would draw it
            per_block = torch.zeros(L, dtype=torch.bool, device=dev)
            for b in range(nblk):
                n = int(torch.randint(BL, (1,), generator=g).item()) + 1
                sel = torch.randperm(BL, generator=g)[:n].to(dev)
                per_block[b * BL + sel] = True

            # ---- all-block: ONE forward, every block supervised ----
            keep, pos_ids, spans = allblock_layout(P, L, BL, device=dev)
            x = allblock_inputs(h, idse, per_block, BL, MASK_ID, embed).unsqueeze(0)
            torch.cuda.synchronize(); t0 = time.time()
            lg_all = model(inputs_embeds=x, attention_mask=keep,
                           position_ids=pos_ids.unsqueeze(0)).logits[0].float()
            torch.cuda.synchronize(); t_all += time.time() - t0

            # ---- single-block reference: one forward PER block (what we do today) ----
            for b in range(nblk):
                s0, s1 = b * BL, (b + 1) * BL
                m = per_block.clone(); m[s1:] = True; m[:s0] = False
                masked = torch.where(m, torch.full_like(idse, MASK_ID), idse)
                inp = torch.cat([h, embed(masked)], dim=0).unsqueeze(0)
                torch.cuda.synchronize(); t0 = time.time()
                lg_one = model(inputs_embeds=inp,
                               attention_mask=stair(inp.shape[1])).logits[0].float()
                torch.cuda.synchronize(); t_single += time.time() - t0

                a = lg_all[spans["noisy0"] + s0:spans["noisy0"] + s1]
                o = lg_one[P + s0:P + s1]
                agree_hits += int((a.argmax(-1) == o.argmax(-1)).sum()); agree_tot += BL
                max_abs = max(max_abs, float((a - o).abs().max()))

                # floor: rerun the SAME single-block forward, same shape
                lg_one2 = model(inputs_embeds=inp,
                                attention_mask=stair(inp.shape[1])).logits[0].float()
                o2 = lg_one2[P + s0:P + s1]
                floor_hits += int((o.argmax(-1) == o2.argmax(-1)).sum()); floor_tot += BL

    agree = 100.0 * agree_hits / max(1, agree_tot)
    floor = 100.0 * floor_hits / max(1, floor_tot)
    res = {
        "tag": tag, "n_clips": len(clips), "BL": BL,
        "rope": {"top1_agreement_pct": round(agree, 3),
                 "same_shape_floor_pct": round(floor, 3),
                 "max_abs_logit_diff": round(max_abs, 4),
                 "n_positions": agree_tot,
                 "pass": agree >= floor - 0.5,
                 "reading": ("kernel rounding flips ~no argmaxes; a RoPE misalignment would "
                             "flip many, structurally. Judged against the same-shape floor.")},
        "throughput": {"single_block_total_s": round(t_single, 3),
                       "all_block_total_s": round(t_all, 3),
                       "speedup_x": round(t_single / max(t_all, 1e-9), 2),
                       "reading": ("all-block does ONE forward per clip and supervises every "
                                   "block; single-block does one forward PER block")},
    }
    res["verdict"] = "PASS" if res["rope"]["pass"] else "FAIL"
    print(json.dumps(res, indent=2), flush=True)
    with open(f"/data/{tag}_result.json", "w") as f:
        json.dump(res, f, indent=2)
    vol.commit()
    return res


@app.local_entrypoint()
def main(n_clips: int = 16):
    r = gate.remote(n_clips=n_clips)
    print(f"\nVERDICT: {r['verdict']}")
    print(f"  RoPE  top-1 agreement {r['rope']['top1_agreement_pct']}%  "
          f"(same-shape floor {r['rope']['same_shape_floor_pct']}%)")
    print(f"  speed  {r['throughput']['speedup_x']}x fewer GPU-seconds for the same supervision")
