"""probe_eos_prior.py — is the empty-output failure isolated, or are we near a cliff?

CONTEXT. cand14 (the current best, 5.43 on full test-clean) emits NOTHING for clip 1261. The
traced cause is not a tie-break accident: at denoising step 0 of block 0, EOS has probability
0.966 at position 0 and clears the 0.95 commit threshold immediately, while the correct word
'in' sits at 0.0074 -- 130x less likely. Controls rule out length (clip 1262 has the identical
217 frames and decodes fine) and block size (block-4 fails too).

THE OPEN QUESTION this answers. Is 1261 an isolated freak, or the visible tip of a distribution
that has mass near the threshold? Those need different responses:
  * if almost every clip has pos0 EOS prob ~0 and 1261 is a lone outlier -> a first-block EOS
    guard is a cheap, safe net over a one-off.
  * if a meaningful tail sits at 0.5-0.95 -> more clips are one nudge from emptying, the
    termination prior is systematically mis-set, and the fix belongs in training, not decode.

WHY ONE FORWARD PASS IS ENOUGH. The failure is decided at denoising step 0 of block 0: if EOS
clears 0.95 at position 0 there, the loop commits it and breaks. So we need only the FIRST
forward per clip, not the ~46 of a full decode -- roughly 50x cheaper, which is why this runs on
the FULL 2620-clip test-clean rather than a subset.

WHY BOTH MODELS. Without the champion as a baseline there is no way to say whether cand14's
first-token EOS distribution is unusual. Both are measured on the identical clips with the
identical prefix construction; only the adapter and LoRA differ.

Run:  modal run --detach modal_apps/probe_eos_prior.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import modal

img = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers==4.52.3", "accelerate", "numpy", "safetensors",
                 "sentencepiece", "huggingface_hub", "peft", "whisper_normalizer", "einops")
    .add_local_python_source("qwen_sdar")
)
app = modal.App("qwen-sdar-eosprior")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)

ARMS = [
    ("cand14_blank",  "/data/lora30h_blank_cand14.pt",   "/data/ctc_sft30h_blank_stair_best.pt"),
    ("champ_lossfix", "/data/lora30h_lossfix_v3_best.pt", "/data/ctc_sft30h_stair_best.pt"),
]
BL = 2
THRESH = 0.95          # the decode loop's commit threshold


@app.function(image=img, gpu="A10G", timeout=4*3600, volumes={"/data": vol}, retries=2)
def run():
    import json, torch
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from qwen_sdar.sdar import load_patched_sdar, SDAR_REPO_B4, SDAR_REVISION_B4, MASK_ID, EOS_IDS
    from qwen_sdar.adapter import Adapter, measure_embedding_rms

    dev = "cuda"
    model, tok = load_patched_sdar(device=dev, dtype=torch.bfloat16,
                                  repo=SDAR_REPO_B4, revision=SDAR_REVISION_B4)
    model.config.fuse_cross_entropy = False
    model.requires_grad_(False)
    lcfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lcfg)
    embed = model.get_input_embeddings()
    rms = measure_embedding_rms(embed.weight)
    clips = torch.load("/data/test_clean_feats.pt", weights_only=False, map_location="cpu")
    nl = tok.encode("\n")[-1]
    mask_e = embed(torch.tensor([[MASK_ID]], device=dev))
    print(f"[eos] {len(clips)} clips | block {BL} | threshold {THRESH}", flush=True)

    def sm(L):
        b = torch.arange(L, device=dev) // BL
        return (b[None, :] <= b[:, None])[None, None]

    def _probe_weight():
        """A fixed LoRA tensor, used to PROVE the second arm actually loaded different weights."""
        for n, p in model.named_parameters():
            if "lora_A" in n:
                return n, p.detach().float().flatten()[:8].clone()
        raise RuntimeError("no lora_A parameter found")

    out = {"n_clips": len(clips), "block": BL, "threshold": THRESH, "arms": {}}
    seen_sig = {}
    for tag, lora_p, ad_p in ARMS:
        st_l = torch.load(lora_p, weights_only=False, map_location=dev)
        set_peft_model_state_dict(model, st_l["lora"]); model.eval()
        wn, sig = _probe_weight()
        # GUARD: if the two arms end up with identical LoRA weights we would silently measure the
        # same model twice and report a meaningless "difference".
        for prev_tag, prev_sig in seen_sig.items():
            assert not torch.allclose(sig, prev_sig), \
                f"LoRA weights identical to arm '{prev_tag}' -- swap did not take effect"
        seen_sig[tag] = sig

        ad = torch.load(ad_p, weights_only=False, map_location=dev)
        adapter = Adapter(in_dim=1024, out_dim=model.config.hidden_size,
                          stride=ad.get("adapter_stride", 2),
                          adapter_kind=ad.get("adapter_kind", "conv"),
                          target_rms=rms).to(dev).float()
        adapter.load_state_dict(ad["adapter"]); adapter.eval()
        print(f"[eos] arm {tag}: lora ep{st_l.get('epoch')} adapter ep{ad.get('epoch')} "
              f"(probe {wn} = {sig[:3].tolist()})", flush=True)

        rows = []
        with torch.no_grad():
            for k, c in enumerate(clips):
                h = adapter(c["features"].to(dev).float()).to(torch.bfloat16)
                pad = (-h.shape[0]) % BL
                if pad:
                    h = torch.cat(
                        [h, embed(torch.tensor([nl], device=dev)).to(h.dtype).repeat(pad, 1)], 0)
                comm = h.unsqueeze(0)
                be = mask_e.repeat(1, BL, 1).clone()
                cur = torch.cat([comm, be], 1)
                lg = model(inputs_embeds=cur, attention_mask=sm(cur.shape[1])).logits
                P = comm.shape[1]
                pr = lg[0, P:P+BL].float().softmax(-1)
                eos_p = [max(float(pr[i, e]) for e in EOS_IDS) for i in range(BL)]
                cf, tk = pr.max(-1)
                rows.append({"i": k,
                             "eos_pos0": eos_p[0],
                             "eos_max": max(eos_p),
                             "argmax_pos0_is_eos": int(tk[0]) in EOS_IDS,
                             "conf_pos0": float(cf[0])})
                if (k+1) % 500 == 0:
                    print(f"[eos] {tag} {k+1}/{len(clips)}", flush=True)

        e0 = sorted(r["eos_pos0"] for r in rows)
        n = len(e0)
        q = {f"p{p}": round(e0[min(int(p/100*n), n-1)], 6) for p in (50, 75, 90, 95, 99)}
        buckets = {
            "gt_0.95_would_commit_EOS_immediately": sum(1 for x in e0 if x > THRESH),
            "0.50_to_0.95_near_the_cliff":          sum(1 for x in e0 if 0.50 < x <= THRESH),
            "0.10_to_0.50":                         sum(1 for x in e0 if 0.10 < x <= 0.50),
            "le_0.10_safe":                         sum(1 for x in e0 if x <= 0.10),
        }
        worst = sorted(rows, key=lambda r: -r["eos_pos0"])[:8]
        out["arms"][tag] = {"lora_epoch": st_l.get("epoch"),
                            "quantiles_eos_pos0": q, "buckets": buckets,
                            "mean_eos_pos0": round(sum(e0)/n, 6),
                            "n_argmax_pos0_is_eos": sum(1 for r in rows if r["argmax_pos0_is_eos"]),
                            "worst_clips": [{k: (round(v, 6) if isinstance(v, float) else v)
                                             for k, v in r.items()} for r in worst]}
        print(f"[eos] {tag} quantiles {q}", flush=True)
        print(f"[eos] {tag} buckets {buckets}", flush=True)

    with open("/data/probe_eos_prior_result.json", "w") as fp:
        json.dump(out, fp, indent=2)
    vol.commit()
    print("EOSPRIOR " + json.dumps({t: v["buckets"] for t, v in out["arms"].items()}), flush=True)
    return {"written": "/data/probe_eos_prior_result.json"}


@app.local_entrypoint()
def main():
    fc = run.spawn()
    print(f"spawned probe_eos_prior -> {fc.object_id}")
