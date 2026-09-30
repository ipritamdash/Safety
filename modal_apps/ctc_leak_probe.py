"""ctc_leak_probe.py — audit follow-up (2026-08-10): does CTC softmax mass leak to the
MASK row or the 266 untrained lm-head rows beyond the tokenizer vocab? Measures on the
bundle checkpoint's CTC head over 200 dev-clean clips. $<1, read-only.
Run: MODAL_PROFILE=gpthigpt modal run modal_apps/ctc_leak_probe.py"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import modal
app = modal.App("qwen-sdar-ctc-leak")
vol = modal.Volume.from_name("qwen-sdar-data")
img = (modal.Image.debian_slim(python_version="3.11")
       .pip_install("torch", "transformers==4.52.3", "accelerate", "huggingface_hub",
                    "safetensors", "sentencepiece", "numpy", "einops", "pyyaml")
       .add_local_python_source("qwen_sdar"))

@app.function(image=img, gpu="A10G", timeout=1800, volumes={"/data": vol}, memory=32768)
def probe():
    import json, torch
    from qwen_sdar.sdar import load_patched_sdar, MASK_ID
    from qwen_sdar.adapter import Adapter, measure_embedding_rms
    dev = "cuda"
    model, tok = load_patched_sdar(device=dev, dtype=torch.bfloat16)
    E = model.get_input_embeddings().weight            # (Vpad, H)
    st = torch.load("/data/coldscreen/pf_bundle_ep15.pt", weights_only=False,
                    map_location=dev)
    ad = Adapter(in_dim=1024, out_dim=E.shape[1], stride=st["adapter_stride"],
                 adapter_kind=st["adapter_kind"],
                 target_rms=measure_embedding_rms(E)).to(dev).float()
    ad.load_state_dict(st["adapter"]); ad.eval()
    log_s = st["log_s"].to(dev); bw, bb = st["blank_w"].to(dev), st["blank_b"].to(dev)
    Vtok = len(tok)                                    # 151670
    clips = torch.load("/data/dev_clean_feats.pt", weights_only=False)[:200]
    mask_mass = beyond_mass = frames = 0.0
    with torch.no_grad():
        for c in clips:
            h = ad(c["features"].to(dev).float())
            logits = torch.cat([(h @ E.T.float()) * log_s.exp(),
                                (h @ bw.float().unsqueeze(-1) + bb.float())], dim=-1)
            p = logits.softmax(-1)
            mask_mass += float(p[:, MASK_ID].sum())
            beyond_mass += float(p[:, Vtok:E.shape[0]].sum())
            frames += h.shape[0]
    R = {"n_clips": len(clips), "frames": int(frames),
         "mean_mask_row_mass": mask_mass / frames,
         "mean_beyond_vocab_mass": beyond_mass / frames,
         "verdict": "LEAK" if (mask_mass + beyond_mass) / frames > 1e-3 else "NEGLIGIBLE"}
    with open("/data/ctc_leak_probe.json", "w") as f:
        json.dump(R, f, indent=1)
    vol.commit(); print(json.dumps(R, indent=1), flush=True)
    return R

@app.local_entrypoint()
def main():
    print(probe.remote())
