"""b32_smoke.py — STEP 0.5: the gate every b32 launch waits on (~$0.5-1, one container).

WHAT BLOCKS WHAT. Piece (i) blocks Step 1: a (B,1,Lmax,Lmax) boolean mask has NEVER touched
the b32 model's patched attention path (stair_ab ran b32 only at B=1), and if that path is
wrong every screen arm is garbage. Pieces (ii)/(iii) block Step 3's batch-mode choice only —
the ~7x batched speedup was measured UNPINNED on the b4 model, and pinning to the MATH
backend (the determinism fix) has an unmeasured cost that may erase it. Piece (iv), kill-
threshold recalibration, is NOT here: it comes free from arm (a)'s eval_at_start.

PRE-REGISTERED PASS CRITERIA (fixed before running):
  i-a  MASK SENSITIVITY: staircase vs all-visible mask logits differ materially
       (max |delta| > 1.0 on real weights) — proves the 4-d mask is READ, not ignored.
  i-b  b=1 EQUALITY: batched_stair_loss at B=1 equals the sequential ce path at bl=32
       within 1e-3 relative (b4 measured bit-exact; the b32 patch branch may differ in
       kernel, so the bar is tight-but-bf16-realistic).
  i-c  B=4 MIXED LENGTHS: all losses and ALL GRADIENTS finite (the pad-row NaN hazard),
       grad cosine vs sequential > 0.99.
  ii   WALL-CLOCK: report sequential vs batched vs batched+MATH-pinned. No pass bar —
       this NUMBER chooses Step 3's mode; asserting a threshold would presume the answer.
  iii  MEMORY: peak allocated at B=8 with realistic clip lengths, reported.

Run: modal run --detach modal_apps/b32_smoke.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import modal

_ROOT = pathlib.Path(__file__).resolve().parents[1]
img = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers==4.52.3", "accelerate", "huggingface_hub",
                 "safetensors", "sentencepiece", "numpy", "einops")
    .add_local_python_source("qwen_sdar")
    .add_local_dir(str(_ROOT / "train"), remote_path="/root/train")
)
app = modal.App("qwen-sdar-b32-smoke")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)

BL = 32
ADAPTER = "/data/ctc_p2_sft30h_conv_ep21.pt"


@app.function(image=img, gpu="A100", timeout=3600, volumes={"/data": vol}, memory=32768)
def smoke(n_clips: int = 12, tag: str = "b32_smoke"):
    import json, random, time
    import torch
    sys.path.insert(0, "/root/train")
    from batched import batched_stair_loss, _prepare, draw_masks
    from sft_loss import stair_attn, pad_prefix
    from qwen_sdar.sdar import load_patched_sdar, SDAR_REPO, SDAR_REVISION, MASK_ID, EOS_IDS
    from qwen_sdar.adapter import Adapter, measure_embedding_rms

    dev = "cuda"
    model, tok = load_patched_sdar(device=dev, dtype=torch.bfloat16,
                                   repo=SDAR_REPO, revision=SDAR_REVISION)   # the b32 base
    model.config.fuse_cross_entropy = False
    model.requires_grad_(False); model.eval()
    embed = model.get_input_embeddings()
    H = model.config.hidden_size
    nl_id = tok.encode("\n")[-1]
    ad = torch.load(ADAPTER, weights_only=False, map_location=dev)

    def fresh():
        a = Adapter(in_dim=1024, out_dim=H, stride=ad.get("adapter_stride", 1),
                    adapter_kind=ad.get("adapter_kind", "conv"),
                    target_rms=measure_embedding_rms(embed.weight)).to(dev).float()
        a.load_state_dict(ad["adapter"]); a.requires_grad_(True)
        return a

    def prefix(a, feats):
        h = a(feats.to(dev).float()).to(torch.bfloat16)
        return pad_prefix(h, embed, nl_id, dev, bl=BL)

    clips = torch.load("/data/dev_clean_feats.pt", weights_only=False)[:n_clips]
    res = {"tag": tag, "bl": BL, "n_clips": n_clips}

    # ---- (i-a) mask sensitivity on the REAL b32 patched path -------------------------
    a0 = fresh()
    with torch.no_grad():
        h = prefix(a0, clips[0]["features"])
        ids = tok(clips[0]["text"], add_special_tokens=False).input_ids + [EOS_IDS[0]]
        ids += [EOS_IDS[0]] * ((-len(ids)) % BL)
        idse = torch.tensor(ids, device=dev)
        inp = torch.cat([h, embed(idse)], dim=0).unsqueeze(0)
        L = inp.shape[1]
        lg_stair = model(inputs_embeds=inp,
                         attention_mask=stair_attn(L, dev, bl=BL)).logits.float()
        allv = torch.ones(1, 1, L, L, dtype=torch.bool, device=dev)
        lg_full = model(inputs_embeds=inp, attention_mask=allv).logits.float()
    delta = float((lg_stair - lg_full).abs().max())
    res["i_a_mask_sensitivity_max_delta"] = round(delta, 3)
    res["i_a_pass"] = delta > 1.0

    # shared pre-drawn randomness for (i-b)/(i-c)
    rng = random.Random(0)
    gen = torch.Generator(device="cpu").manual_seed(0)
    meta = []
    for it in clips:
        tids = tok(it["text"], add_special_tokens=False).input_ids
        tl = len(tids) + 1
        tl += (-tl) % BL
        nblk = (tl + BL - 1) // BL
        meta.append((it, tids, draw_masks(rng, nblk, lambda k: BL, 0.3, torch_gen=gen)))

    def seq_losses(a, subset, backward=False):
        out = []
        for it, tids, dr in subset:
            h = prefix(a, it["features"])
            s = {"h": h, "ids": tids}
            idse, m, loss_m, t_rate, (s0, s1) = _prepare(s, dr, BL, EOS_IDS[0], MASK_ID, True)
            masked = torch.where(m, torch.full_like(idse, MASK_ID), idse)
            inp = torch.cat([h, embed(masked)], dim=0).unsqueeze(0)
            lg = model(inputs_embeds=inp,
                       attention_mask=stair_attn(inp.shape[1], dev, bl=BL)).logits.float()
            ce = torch.nn.functional.cross_entropy(
                lg[0, h.shape[0]:][loss_m], idse[loss_m], reduction="none")
            l = (ce / t_rate).sum() / float(s1 - s0)
            if backward: l.backward()
            out.append(float(l.detach()))
        return out

    def bat_losses(a, subset, bsz, backward=False, pin=False):
        out = []
        ctx = None
        if pin:
            from torch.nn.attention import SDPBackend, sdpa_kernel
            ctx = sdpa_kernel(SDPBackend.MATH)
        import contextlib
        with (ctx if ctx is not None else contextlib.nullcontext()):
            for i in range(0, len(subset), bsz):
                ch = subset[i:i + bsz]
                samples = [{"h": prefix(a, it["features"]), "ids": tids} for it, tids, _ in ch]
                draws = [d for _, _, d in ch]
                ls = batched_stair_loss(
                    lambda x, am: model(inputs_embeds=x, attention_mask=am).logits,
                    embed, samples, draws, BL, MASK_ID, EOS_IDS[0],
                    eos_pad=True, block_norm=True)
                if backward: ls.sum().backward()
                out.extend(ls.detach().tolist())
        return out

    # ---- (i-b) b=1 equality ----------------------------------------------------------
    a1 = fresh(); s1v = seq_losses(a1, meta[:4])
    a2 = fresh(); b1v = bat_losses(a2, meta[:4], bsz=1)
    rel = max(abs(b - s) / max(abs(s), 1e-6) for s, b in zip(s1v, b1v))
    res["i_b_b1_max_rel"] = round(rel, 6)
    res["i_b_pass"] = rel < 1e-3

    # ---- (i-c) B=4 mixed lengths: finiteness + grad agreement ------------------------
    a3 = fresh(); _ = seq_losses(a3, meta[:8], backward=True)
    g_s = torch.cat([p.grad.flatten() for p in a3.parameters() if p.grad is not None])
    a4 = fresh(); b4v = bat_losses(a4, meta[:8], bsz=4, backward=True)
    g_b = torch.cat([p.grad.flatten() for p in a4.parameters() if p.grad is not None])
    fin = bool(torch.isfinite(g_b).all()) and all(x == x for x in b4v)
    cos = float(torch.nn.functional.cosine_similarity(g_s, g_b, dim=0))
    res["i_c_finite"] = fin
    res["i_c_grad_cosine"] = round(cos, 5)
    res["i_c_norm_ratio"] = round(float(g_b.norm() / g_s.norm().clamp(min=1e-12)), 5)
    res["i_c_pass"] = fin and cos > 0.99

    # ---- (ii) wall-clock: sequential vs batched vs batched+pinned --------------------
    def timeit(fn):
        a = fresh(); fn(a)                     # warm-up
        for p in a.parameters(): p.grad = None
        torch.cuda.synchronize(); t0 = time.time()
        fn(a); torch.cuda.synchronize()
        return round(time.time() - t0, 3)
    res["ii_seq_s"] = timeit(lambda a: seq_losses(a, meta, backward=True))
    res["ii_bat_s"] = timeit(lambda a: bat_losses(a, meta, bsz=8, backward=True))
    res["ii_bat_pinned_s"] = timeit(lambda a: bat_losses(a, meta, bsz=8, backward=True,
                                                         pin=True))
    res["ii_speedup_unpinned"] = round(res["ii_seq_s"] / max(res["ii_bat_s"], 1e-9), 2)
    res["ii_speedup_pinned"] = round(res["ii_seq_s"] / max(res["ii_bat_pinned_s"], 1e-9), 2)

    # ---- (iii) memory at B=8 ---------------------------------------------------------
    torch.cuda.reset_peak_memory_stats()
    a5 = fresh(); _ = bat_losses(a5, meta, bsz=8, backward=True)
    res["iii_peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)

    res["verdict"] = "PASS" if (res["i_a_pass"] and res["i_b_pass"] and res["i_c_pass"]) \
        else "FAIL"
    print(json.dumps(res, indent=2), flush=True)
    with open(f"/data/{tag}_result.json", "w") as f:
        json.dump(res, f, indent=2)
    vol.commit()
    return res


@app.local_entrypoint()
def main(n_clips: int = 12):
    r = smoke.remote(n_clips=n_clips)
    print(f"\nVERDICT: {r['verdict']}")
    print(f"  (i-a) mask delta {r['i_a_mask_sensitivity_max_delta']}  "
          f"(i-b) b1 rel {r['i_b_b1_max_rel']}  "
          f"(i-c) cos {r['i_c_grad_cosine']} finite {r['i_c_finite']}")
    print(f"  (ii) seq {r['ii_seq_s']}s | batched {r['ii_bat_s']}s "
          f"({r['ii_speedup_unpinned']}x) | pinned {r['ii_bat_pinned_s']}s "
          f"({r['ii_speedup_pinned']}x)")
    print(f"  (iii) peak mem {r['iii_peak_mem_gb']} GB @ B=8")
