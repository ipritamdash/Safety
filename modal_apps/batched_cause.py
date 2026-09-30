"""batched_cause.py — WHY does batched training differ from sequential? Two hypotheses, one run.

THE OBSERVATION. train/batched.py is BIT-EXACT to the sequential path at b=1 (proven, twice) but
at B>1 produces gradients with a systematically larger norm: 1.059 / 1.057 / 1.058 at b=2/4/8 in
isolation, and 1.061 in real training (mean gnorm 1.230 vs 1.159), which drives +5.4% more
clipped steps. Clipping happens BEFORE Adam's per-parameter normalisation, so this is a genuine
change to the effective learning rate -- batched training is not the same training.

WHY THE EARLIER ATTRIBUTION WAS NOT ENOUGH. It compared LOSSES and found clips needing no padding
were affected as much as padded ones, which I read as "not the padding path". That inference is
too weak: every clip in a padded batch shares the same Lmax-sized attention computation, so a
padding-induced backend switch affects all of them equally. And b=1 exercises NO padding at all,
so bit-exactness there says nothing about the padding code.

Consistency is also the wrong signature for rounding. Random accumulation-order differences give
a norm ratio scattered around 1.0; 1.057-1.061 across four independent measurements is
structural. Something systematic is happening and it has not been identified.

THE TWO SURVIVING HYPOTHESES, and they demand different responses:
  H1  SDPA BACKEND SELECTION. PyTorch picks a different kernel for (B,1,Lmax,Lmax) than for
      (1,1,L,L). Different accumulation, same maths. -> pin the backend, pay some speed.
  H2  THE PADDING PATH IS SUBTLY WRONG. -> a real bug; must be fixed, never tuned around.

THE DISCRIMINATOR. Three arms against the same sequential reference:
  A  B=8, clips of IDENTICAL length -> NO padding anywhere, but still batched shapes.
     ratio ~= 1.0  => padding is implicated (H2)
     ratio ~= 1.06 => padding is innocent; shape/backend is the cause (H1)
  B  B=8, mixed lengths, both paths forced onto the SAME SDPA backend (math).
     ratio ~= 1.0  => backend selection confirmed (H1)
  C  B=8, mixed lengths, unforced -> reproduces the 1.058 so the arms are comparable.

If A and B are both ~1.0 the two effects are separable and both real. If neither moves, the
cause is something neither hypothesis covers and no fix should be attempted until it is found.

Run: modal run --detach modal_apps/batched_cause.py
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
app = modal.App("qwen-sdar-batched-cause")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)

BL = 4
ADAPTER = "/data/ctc_p2_sft30h_conv_ep21.pt"


@app.function(image=img, gpu="A100", timeout=3600, volumes={"/data": vol}, memory=32768)
def diagnose(n_clips: int = 16, tag: str = "batched_cause"):
    import json, random
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    sys.path.insert(0, "/root/train")
    from batched import batched_stair_loss, _prepare, draw_masks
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

    def fresh():
        a = Adapter(in_dim=1024, out_dim=H, stride=ad.get("adapter_stride", 1),
                    adapter_kind=ad.get("adapter_kind", "conv"),
                    target_rms=measure_embedding_rms(embed.weight)).to(dev).float()
        a.load_state_dict(ad["adapter"]); a.requires_grad_(True)
        return a

    def prefix_of(a, feats):
        h = a(feats.to(dev).float()).to(torch.bfloat16)
        pad = (-h.shape[0]) % BL
        if pad:
            nl = embed(torch.tensor([nl_id], device=dev)).to(h.dtype)
            h = torch.cat([h, nl.repeat(pad, 1)], dim=0)
        return h

    def stair(L):
        b = torch.arange(L, device=dev) // BL
        return (b[None, :] <= b[:, None])[None, None]

    clips = torch.load("/data/dev_clean_feats.pt", weights_only=False)

    def build(meta_clips):
        rng, gen = random.Random(0), torch.Generator(device="cpu").manual_seed(0)
        out = []
        for it in meta_clips:
            ids = tok(it["text"], add_special_tokens=False).input_ids
            tl = len(ids) + 1
            tl += (-tl) % BL
            nblk = (tl + BL - 1) // BL
            out.append((it, ids, draw_masks(rng, nblk, lambda k: BL, 0.3, torch_gen=gen)))
        return out

    def grads(fn):
        a = fresh()
        fn(a)
        return torch.cat([p.grad.flatten() for p in a.parameters() if p.grad is not None])

    def seq_pass(meta):
        def run(a):
            for it, ids, draw in meta:
                h = prefix_of(a, it["features"])
                idse, m, loss_m, t_rate, (s0, s1) = _prepare({"h": h, "ids": ids}, draw, BL,
                                                             EOS_IDS[0], MASK_ID, True)
                masked = torch.where(m, torch.full_like(idse, MASK_ID), idse)
                inp = torch.cat([h, embed(masked)], dim=0).unsqueeze(0)
                lg = model(inputs_embeds=inp, attention_mask=stair(inp.shape[1])).logits.float()
                ce = torch.nn.functional.cross_entropy(
                    lg[0, h.shape[0]:][loss_m], idse[loss_m], reduction="none")
                ((ce / t_rate).sum() / float(s1 - s0)).backward()
        return run

    def bat_pass(meta, bsz=8):
        def run(a):
            for i in range(0, len(meta), bsz):
                ch = meta[i:i + bsz]
                s = [{"h": prefix_of(a, it["features"]), "ids": ids} for it, ids, _ in ch]
                d = [dr for _, _, dr in ch]
                batched_stair_loss(lambda x, am: model(inputs_embeds=x, attention_mask=am).logits,
                                   embed, s, d, BL, MASK_ID, EOS_IDS[0],
                                   eos_pad=True, block_norm=True).sum().backward()
        return run

    def compare(meta, bsz, forced):
        ctx = (lambda: sdpa_kernel(SDPBackend.MATH)) if forced else None
        if ctx:
            with ctx():
                gs, gb = grads(seq_pass(meta)), grads(bat_pass(meta, bsz))
        else:
            gs, gb = grads(seq_pass(meta)), grads(bat_pass(meta, bsz))
        assert torch.isfinite(gs).all() and torch.isfinite(gb).all(), "NaN/Inf gradient"
        return {"grad_cosine": round(float(torch.nn.functional.cosine_similarity(gs, gb, 0)), 6),
                "grad_norm_ratio": round(float(gb.norm() / gs.norm().clamp(min=1e-12)), 5)}

    # ---- arm A: identical-length clips, so the batch needs NO padding at all ----------
    by_len = {}
    for c in clips[:1200]:
        by_len.setdefault(int(c["features"].shape[0]), []).append(c)
    same = max(by_len.values(), key=len)[:8]
    assert len(same) >= 4, f"only {len(same)} clips share a length -- cannot build arm A"
    lens = {int(c["features"].shape[0]) for c in same}
    metaA = build(same)

    # ---- arms B/C: mixed lengths (the normal case) ------------------------------------
    metaC = build(clips[:n_clips])

    res = {
        "tag": tag,
        "armA_no_padding_same_length": {"n": len(same), "feature_len": sorted(lens),
                                        **compare(metaA, len(same), forced=False)},
        "armB_mixed_forced_math_backend": {"n": n_clips, **compare(metaC, 8, forced=True)},
        "armC_mixed_unforced_reference": {"n": n_clips, **compare(metaC, 8, forced=False)},
        "reading": ("armA ~1.0 => padding implicated; armB ~1.0 => backend selection implicated; "
                    "neither => cause is outside both hypotheses, do not attempt a fix yet"),
    }
    print(json.dumps(res, indent=2), flush=True)
    with open(f"/data/{tag}_result.json", "w") as f:
        json.dump(res, f, indent=2)
    vol.commit()
    return res


@app.local_entrypoint()
def main(n_clips: int = 16):
    r = diagnose.remote(n_clips=n_clips)
    for k in ("armA_no_padding_same_length", "armB_mixed_forced_math_backend",
              "armC_mixed_unforced_reference"):
        v = r[k]
        print(f"  {k:34s} cosine {v['grad_cosine']}  norm ratio {v['grad_norm_ratio']}")
