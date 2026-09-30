"""probe_1261.py — why does utterance 1261 decode to an EMPTY string?

CONTEXT. On full test-clean, both lora30h_blank cand10 (ep10) and cand14 (ep14) emit NOTHING
for clip 1261, a 44-word reference. The champion (lora30h_lossfix_v3 ep15) transcribes it
normally. It is the one severe pathology left in the current best model and is worth ~0.08 WER
points on its own.

ALREADY RULED OUT (measured locally, no GPU): the input is not anomalous. Features rms 0.01862
(42.9th percentile of the corpus), no NaN/Inf, 217 encoder frames (93.8th percentile), and the
adapter output is unremarkable -- 109 frames, ||h|| 20.05, mean pairwise cosine 0.2883 against a
length-matched control mean of 0.3024 +/- 0.0207, i.e. -0.68 sd. So the prefix handed to the
decoder looks normal; the failure is in the decode itself.

WHAT THIS MEASURES, per denoising step of the FIRST block:
  1. the top-5 candidate tokens with their confidences,
  2. EOS's probability and rank,
  3. whether EOS clears the 0.95 commit threshold immediately.
Plus the same for block=4 (does the convention matter?) and for two neighbouring clips as
controls (is it this utterance, or this region of the set?).

READING IT:
  * EOS wins at step 1 with confidence > 0.95  -> the model is CONFIDENTLY terminating before
    emitting anything. That points at the eos_pad training asymmetry: post-EOS slots are padded
    with EOS during training but not at eval, so EOS is over-represented in the very first
    block's target distribution.
  * EOS wins only on the no-commit fallback (nothing clears 0.95) -> the model is UNCERTAIN and
    the argmax fallback happens to pick EOS. A different tie-break fixes it, not the objective.
  * block=4 succeeds where block=2 fails -> a block-boundary interaction, not a termination prior.

Run:  modal run --detach modal_apps/probe_1261.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import modal

img = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers==4.52.3", "accelerate", "numpy", "safetensors",
                 "sentencepiece", "huggingface_hub", "peft", "whisper_normalizer", "einops",
                 "jiwer")
    .add_local_python_source("qwen_sdar")
)
app = modal.App("qwen-sdar-probe1261")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)

TOKEN_BUDGET = 160
CLIPS = [1261, 1260, 1262]          # target + two neighbours as controls


@app.function(image=img, gpu="A10G", timeout=3600, volumes={"/data": vol}, retries=2)
def run(lora: str = "/data/lora30h_blank_cand14.pt",
        adapter_ckpt: str = "/data/ctc_sft30h_blank_stair_best.pt"):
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
    st_l = torch.load(lora, weights_only=False, map_location=dev)
    set_peft_model_state_dict(model, st_l["lora"]); model.eval()
    embed = model.get_input_embeddings()
    ad = torch.load(adapter_ckpt, weights_only=False, map_location=dev)
    adapter = Adapter(in_dim=1024, out_dim=model.config.hidden_size,
                      stride=ad.get("adapter_stride", 2), adapter_kind=ad.get("adapter_kind", "conv"),
                      target_rms=measure_embedding_rms(embed.weight)).to(dev).float()
    adapter.load_state_dict(ad["adapter"]); adapter.eval()
    print(f"[probe] lora {lora} ep{st_l.get('epoch')} | adapter ep{ad.get('epoch')}", flush=True)

    clips = torch.load("/data/test_clean_feats.pt", weights_only=False, map_location="cpu")
    nl = tok.encode("\n")[-1]
    mask_e = embed(torch.tensor([[MASK_ID]], device=dev))
    out = {"lora": lora, "lora_epoch": st_l.get("epoch"), "clips": {}}

    def sm(L, BL):
        b = torch.arange(L, device=dev) // BL
        return (b[None, :] <= b[:, None])[None, None]

    @torch.no_grad()
    def trace(feats, BL, n_blocks=2):
        """Replicates full_decode.py's dec() but records the first n_blocks in detail."""
        h = adapter(feats.to(dev).float()).to(torch.bfloat16)
        pad = (-h.shape[0]) % BL
        if pad:
            h = torch.cat([h, embed(torch.tensor([nl], device=dev)).to(h.dtype).repeat(pad, 1)], 0)
        comm = h.unsqueeze(0); rec = []; produced = []
        for blk in range(TOKEN_BUDGET // BL):
            be = mask_e.repeat(1, BL, 1).clone(); bt = [None]*BL
            steps = []
            for _s in range(4):
                cur = torch.cat([comm, be], 1)
                lg = model(inputs_embeds=cur, attention_mask=sm(cur.shape[1], BL)).logits
                P = comm.shape[1]
                pr = lg[0, P:P+BL].float().softmax(-1)
                cf, tk = pr.max(-1)
                if blk < n_blocks:
                    st_rec = []
                    for i in range(BL):
                        top = pr[i].topk(5)
                        eos_p = max(float(pr[i, e]) for e in EOS_IDS)
                        eos_rank = min(int((pr[i] > pr[i, e]).sum()) + 1 for e in EOS_IDS)
                        st_rec.append({
                            "pos": i, "committed": bt[i] is not None,
                            "top5": [(tok.decode([int(t)]), round(float(p), 4))
                                     for p, t in zip(top.values, top.indices)],
                            "conf": round(float(cf[i]), 4),
                            "eos_prob": round(eos_p, 6), "eos_rank": eos_rank,
                            "eos_clears_0.95": eos_p > 0.95})
                    steps.append({"denoise_step": _s, "positions": st_rec})
                ac = False
                for i in range(BL):
                    if bt[i] is None and cf[i].item() > 0.95:
                        bt[i] = tk[i].item(); be[0, i] = embed(tk[i:i+1])[0]; ac = True
                if not ac:
                    for i in cf.argsort(descending=True).tolist():
                        if bt[i] is None:
                            bt[i] = tk[i].item(); be[0, i] = embed(tk[i:i+1])[0]
                            if blk < n_blocks:
                                steps[-1]["fallback_used"] = True
                                steps[-1]["fallback_pos"] = i
                            break
                if all(t is not None for t in bt):
                    break
            if blk < n_blocks:
                rec.append({"block": blk,
                            "tokens": [tok.decode([int(t)]) for t in bt],
                            "any_eos": any(t in EOS_IDS for t in bt), "steps": steps})
            comm = torch.cat([comm, be], 1)
            if any(t in EOS_IDS for t in bt):
                c = min(i for i, t in enumerate(bt) if t in EOS_IDS)
                produced.extend(bt[:c+1]); break
            produced.extend(bt)
        text = tok.decode([t for t in produced if t not in EOS_IDS],
                          skip_special_tokens=True).strip()
        return text, rec

    for ci in CLIPS:
        c = clips[ci]
        entry = {"ref": c["text"], "ref_words": len(c["text"].split()),
                 "frames": c["features"].shape[0]}
        for BL in (2, 4):
            txt, rec = trace(c["features"], BL)
            entry[f"block{BL}"] = {"hyp": txt, "hyp_words": len(txt.split()), "trace": rec}
            print(f"[probe] clip {ci} block{BL}: {len(txt.split())} words | {txt[:70]!r}",
                  flush=True)
        out["clips"][str(ci)] = entry

    with open("/data/probe_1261_result.json", "w") as fp:
        json.dump(out, fp, indent=2)
    vol.commit()
    print("PROBE1261 " + json.dumps({k: {"block2_words": v["block2"]["hyp_words"],
                                         "block4_words": v["block4"]["hyp_words"],
                                         "ref_words": v["ref_words"]}
                                     for k, v in out["clips"].items()}), flush=True)
    return {"written": "/data/probe_1261_result.json"}


@app.local_entrypoint()
def main():
    fc = run.spawn()
    print(f"spawned probe_1261 -> {fc.object_id}")
