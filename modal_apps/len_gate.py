"""len_gate.py — pre-launch length gate (audit 2026-08-10): true max frames+tokens over ALL
28,539 train clips (batch16 MATH-backend L^2 memory) + dev-clean token lengths vs budget 160.
Run: MODAL_PROFILE=gpthigpt modal run modal_apps/len_gate.py"""
import modal
app = modal.App("qwen-sdar-len-gate")
vol = modal.Volume.from_name("qwen-sdar-data")
img = (modal.Image.debian_slim(python_version="3.11")
       .pip_install("torch", "transformers==4.52.3", "huggingface_hub", "sentencepiece"))

@app.function(image=img, volumes={"/data": vol}, timeout=3600, memory=49152)
def gate():
    import json, torch
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("JetLM/SDAR-1.7B-Chat-b32",
                                        revision="2c83c05d84be90a01c72443b2123ebf0376f6fd4",
                                        trust_remote_code=True)
    R = {}
    mx_fr = mx_tok = mx_seq = 0
    for i in range(4):
        for c in torch.load(f"/data/feats100h_shard{i}.pt", weights_only=False):
            fr = c["features"].shape[0]
            nt = len(tok(c["text"], add_special_tokens=False).input_ids)
            pad_fr = fr + ((-fr) % 32)
            pad_tk = (nt + 1) + ((-(nt + 1)) % 32)
            mx_fr = max(mx_fr, fr); mx_tok = max(mx_tok, nt)
            mx_seq = max(mx_seq, pad_fr + pad_tk)
    R["train_max_frames"] = mx_fr; R["train_max_tokens"] = mx_tok
    R["train_max_padded_seq"] = mx_seq
    dc = torch.load("/data/dev_clean_feats.pt", weights_only=False)
    dl = [len(tok(c["text"], add_special_tokens=False).input_ids) for c in dc]
    R["dev_clean_max_tokens"] = max(dl)
    R["dev_clean_over_159"] = sum(1 for x in dl if x + 1 > 159)
    R["budget_ok"] = R["dev_clean_max_tokens"] + 1 <= 160 and mx_tok + 1 <= 160
    with open("/data/len_gate.json", "w") as f:
        json.dump(R, f, indent=1)
    vol.commit()
    print(json.dumps(R, indent=1), flush=True)
    return R

@app.local_entrypoint()
def main():
    print(gate.remote())
