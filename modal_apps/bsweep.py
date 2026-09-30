"""bsweep.py — batch-size throughput sweep at bl=32 (~$0.5, one container).

QUESTION (pre-registered): does raising batch_clips beyond 8 buy wall-clock at the same
math? Reports, for B in {8, 16, 32}: wall-clock (pinned MATH backend, the Step-3 mode),
peak memory, and gradient direction vs the sequential reference (cosine). Speed/memory are
REPORTED, no pass bar. The gradient cosine has the smoke's bar (> 0.99) because a batch
size whose gradient departs from the reference is not a throughput option at all.

This measures THROUGHPUT ONLY. Adopting any B > 8 additionally requires an LR/warmup
compensation decision, pre-registered before any run that uses it (PHASE-100 at earliest —
the current campaign stays at B=8, the batch the screen validated).

Run: python3 ops/launch.py nisuhani567 - modal_apps/bsweep.py::main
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
app = modal.App("qwen-sdar-bsweep")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)

BL = 32
ADAPTER = "/data/ctc_p2_sft30h_conv_ep21.pt"


@app.function(image=img, gpu="A100", timeout=3600, volumes={"/data": vol}, memory=32768)
def sweep(n_clips: int = 32):
    import json, random, time
    import torch
    sys.path.insert(0, "/root/train")
    from batched import batched_stair_loss, _prepare, draw_masks
    from sft_loss import stair_attn, pad_prefix
    from qwen_sdar.sdar import load_patched_sdar, SDAR_REPO, SDAR_REVISION, MASK_ID, EOS_IDS
    from qwen_sdar.adapter import Adapter, measure_embedding_rms

    dev = "cuda"
    model, tok = load_patched_sdar(device=dev, dtype=torch.bfloat16,
                                   repo=SDAR_REPO, revision=SDAR_REVISION)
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
    rng = random.Random(0)
    gen = torch.Generator(device="cpu").manual_seed(0)
    meta = []
    for it in clips:
        tids = tok(it["text"], add_special_tokens=False).input_ids
        tl = len(tids) + 1; tl += (-tl) % BL
        nblk = (tl + BL - 1) // BL
        meta.append((it, tids, draw_masks(rng, nblk, lambda k: BL, 0.3, torch_gen=gen)))

    def seq_backward(a):
        for it, tids, dr in meta:
            h = prefix(a, it["features"])
            s = {"h": h, "ids": tids}
            idse, m, loss_m, t_rate, (s0, s1) = _prepare(s, dr, BL, EOS_IDS[0], MASK_ID, True)
            masked = torch.where(m, torch.full_like(idse, MASK_ID), idse)
            inp = torch.cat([h, embed(masked)], dim=0).unsqueeze(0)
            lg = model(inputs_embeds=inp,
                       attention_mask=stair_attn(inp.shape[1], dev, bl=BL)).logits.float()
            ce = torch.nn.functional.cross_entropy(
                lg[0, h.shape[0]:][loss_m], idse[loss_m], reduction="none")
            ((ce / t_rate).sum() / float(s1 - s0)).backward()

    def bat_backward(a, bsz):
        from torch.nn.attention import SDPBackend, sdpa_kernel
        with sdpa_kernel(SDPBackend.MATH):                    # Step-3 mode: pinned
            for i in range(0, len(meta), bsz):
                ch = meta[i:i + bsz]
                samples = [{"h": prefix(a, it["features"]), "ids": tids} for it, tids, _ in ch]
                ls = batched_stair_loss(
                    lambda x, am: model(inputs_embeds=x, attention_mask=am).logits,
                    embed, samples, [d for _, _, d in ch], BL, MASK_ID, EOS_IDS[0],
                    eos_pad=True, block_norm=True)
                ls.sum().backward()

    a0 = fresh(); seq_backward(a0)
    g_ref = torch.cat([p.grad.flatten() for p in a0.parameters() if p.grad is not None])

    def timeit(fn):
        a = fresh(); fn(a)                                    # warm-up
        a2 = fresh()
        torch.cuda.synchronize(); t0 = time.time()
        fn(a2); torch.cuda.synchronize()
        return time.time() - t0, a2

    res = {"bl": BL, "n_clips": n_clips, "mode": "pinned MATH (Step-3 mode)"}
    t_seq, _ = timeit(seq_backward)
    res["seq_s"] = round(t_seq, 3)
    for bsz in (8, 16, 32):
        torch.cuda.reset_peak_memory_stats()
        t, a = timeit(lambda x, b=bsz: bat_backward(x, b))
        g = torch.cat([p.grad.flatten() for p in a.parameters() if p.grad is not None])
        res[f"B{bsz}"] = {
            "wall_s": round(t, 3),
            "speedup_vs_seq": round(t_seq / t, 2),
            "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            "grad_cosine_vs_seq": round(float(
                torch.nn.functional.cosine_similarity(g_ref, g, dim=0)), 5),
        }
        res[f"B{bsz}"]["cosine_ok"] = res[f"B{bsz}"]["grad_cosine_vs_seq"] > 0.99
    print(json.dumps(res, indent=2), flush=True)
    with open("/data/bsweep_result.json", "w") as f:
        json.dump(res, f, indent=2)
    vol.commit()
    return res


@app.local_entrypoint()
def main():
    r = sweep.remote()
    print(f"\nseq {r['seq_s']}s")
    for b in (8, 16, 32):
        d = r[f"B{b}"]
        print(f"  B={b}: {d['wall_s']}s ({d['speedup_vs_seq']}x)  "
              f"mem {d['peak_mem_gb']}GB  cos {d['grad_cosine_vs_seq']}")
