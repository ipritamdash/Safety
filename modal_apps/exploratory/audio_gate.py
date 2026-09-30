"""audio_gate.py — the honest Stage-A -> Stage-B gate.

Loads the corrected Stage-A adapter (ctc_ctc_stageAce_best.pt, epoch 11) and decodes
held-out dev clips through the FROZEN decoder FREE-RUNNING (block_decode, no teacher
forcing), two ways per clip:
  real : the real audio features
  zero : zeroed features (no audio)

If real-audio WER is clearly better than zero-audio WER, the decoder genuinely uses the
audio -> Stage B (LoRA) is justified. If they're similar, it's leaning on the language
prior -> not yet. Read-only, no training.

Run:  modal run modal_apps/exploratory/audio_gate.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import modal

sdar_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers==4.52.3", "accelerate", "huggingface_hub",
                 "safetensors", "sentencepiece", "peft", "numpy", "einops")
    .add_local_python_source("qwen_sdar")
)
app = modal.App("qwen-sdar-gate")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)


def _wer(ref, hyp):
    r, h = ref.split(), hyp.split()
    d = [[0]*(len(h)+1) for _ in range(len(r)+1)]
    for i in range(len(r)+1): d[i][0] = i
    for j in range(len(h)+1): d[0][j] = j
    for i in range(1, len(r)+1):
        for j in range(1, len(h)+1):
            d[i][j] = min(d[i-1][j]+1, d[i][j-1]+1, d[i-1][j-1]+(r[i-1] != h[j-1]))
    return d[len(r)][len(h)]/max(1, len(r))


@app.function(image=sdar_image, gpu="A10G", timeout=1800, volumes={"/data": vol}, memory=32768)
def gate(n=20):
    # Same clips, three decodes each: BEFORE (adapter only, LoRA disabled), AFTER
    # (adapter + Stage-B LoRA), ZERO (adapter+LoRA on zeroed audio -> uses-audio sanity).
    import json, torch
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from qwen_sdar.sdar import (load_patched_sdar, SDAR_REPO_B4, SDAR_REVISION_B4,
                                block_decode, EOS_IDS)
    from qwen_sdar.adapter import Adapter, measure_embedding_rms

    model, tok = load_patched_sdar(device="cuda", dtype=torch.bfloat16,
                                   repo=SDAR_REPO_B4, revision=SDAR_REVISION_B4)
    model.config.fuse_cross_entropy = False
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    lst = torch.load("/data/stageB_best.pt", weights_only=False)
    set_peft_model_state_dict(model, lst["lora"])
    model.eval()
    print(f"LoRA from stageB_best: epoch {lst.get('epoch')}, dev_ce {lst.get('dev_ce')}", flush=True)
    embed = model.get_input_embeddings()
    H = model.config.hidden_size

    st = torch.load("/data/ctc_ctc_stageAce_best.pt", weights_only=False)
    adapter = Adapter(in_dim=1024, out_dim=H,
                      target_rms=measure_embedding_rms(embed.weight)).cuda().float()
    adapter.load_state_dict(st["adapter"]); adapter.eval()
    print(f"adapter: epoch {st.get('epoch')}, dev_ce {st.get('dev_ce')}", flush=True)

    devidx = set(json.load(open("/data/dev_split_100h.json"))["dev_indices"])
    dev = []
    for sh in range(4):
        for it in torch.load(f"/data/feats100h_shard{sh}.pt", weights_only=False):
            if it["idx"] in devidx:
                dev.append(it)
    dev = dev[:n]

    def decode(feats):
        pre = adapter(feats.cuda().float()).unsqueeze(0).to(torch.bfloat16)
        toks = block_decode(model, pre, block_length=4, denoising_steps=4,
                            threshold=0.95, max_blocks=40)
        return tok.decode([t for t in toks if t not in EOS_IDS], skip_special_tokens=True).strip()

    before_w, after_w, zero_w, rows = [], [], [], []
    with torch.no_grad():
        for it in dev:
            after = decode(it["features"])                              # adapter + LoRA
            with model.disable_adapter():
                before = decode(it["features"])                         # adapter only (no LoRA)
            zero = decode(torch.zeros_like(it["features"]))             # audio-off sanity
            bw, aw, zw = (_wer(it["text"], before), _wer(it["text"], after), _wer(it["text"], zero))
            before_w.append(bw); after_w.append(aw); zero_w.append(zw)
            rows.append({"ref": it["text"], "before": before, "after": after, "zero": zero,
                         "before_wer": round(bw, 3), "after_wer": round(aw, 3), "zero_wer": round(zw, 3)})
            print(f"\nREF   : {it['text'][:75]}\nBEFORE: {before[:75]}  (wer {bw:.2f})"
                  f"\nAFTER : {after[:75]}  (wer {aw:.2f})\nZERO  : {zero[:75]}  (wer {zw:.2f})", flush=True)

    avg = lambda x: round(sum(x)/len(x), 3)
    out = {"n": len(dev), "before_wer": avg(before_w), "after_wer": avg(after_w),
           "zero_wer": avg(zero_w), "rows": rows}
    print("\n==== BEFORE/AFTER GATE ====\n" + json.dumps({k: out[k] for k in
          ["n", "before_wer", "after_wer", "zero_wer"]}, indent=2), flush=True)
    with open("/data/audio_gate.json", "w") as fp:
        json.dump(out, fp, indent=2)
    vol.commit()
    return out


@app.local_entrypoint()
def main():
    print(gate.remote())
