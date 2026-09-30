"""heldout_probe.py — memorization vs reading: decode clips the model has NEVER seen.

Uses the round-3 checkpoint (adapter_r3 + lora_r3). Two held-out sets:
  - near:  clips 64..69 of the same streaming order (same book/speaker — easy transfer)
  - far:   clips 2000..2005 (almost certainly a different speaker — hard transfer)

Reports per-clip WER. Reading -> held-out decodes contain real chunks of the truth.
Pure memorization -> fluent garbage on held-out despite perfect training clips.

Run:  modal run --detach modal_apps/exploratory/heldout_probe.py
"""
import sys
import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import modal

qwen_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg")
    .pip_install("qwen-asr", "datasets", "soundfile", "librosa", "numpy", "huggingface_hub")
    .add_local_python_source("qwen_sdar")
)
sdar_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers==4.52.3", "accelerate", "huggingface_hub",
                 "safetensors", "sentencepiece", "peft", "numpy")
    .add_local_python_source("qwen_sdar")
)
app = modal.App("qwen-sdar-heldout")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)
HELD = "/data/heldout_feats.pt"


@app.function(image=qwen_image, gpu="T4", timeout=3600, volumes={"/data": vol})
def prep_heldout():
    import io, torch, soundfile as sf
    from datasets import load_dataset, Audio
    from qwen_sdar.encoder import load_qwen, extract_features

    qm = load_qwen()
    ds = load_dataset("librispeech_asr", "clean", split="train.100", streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))
    items = []
    for i, s in enumerate(ds):
        if i in range(64, 70):
            group = "near"
        elif i in range(2000, 2006):
            group = "far"
        elif i > 2005:
            break
        else:
            continue
        arr, sr = sf.read(io.BytesIO(s["audio"]["bytes"]))
        feats = extract_features(qm, (arr, sr))
        items.append({"features": feats.to(torch.float32), "text": s["text"].lower(),
                      "group": group, "speaker": s.get("speaker_id", "?")})
    torch.save(items, HELD)
    vol.commit()
    print(f"saved {len(items)} held-out items")
    return len(items)


def _wer(ref: str, hyp: str) -> float:
    r, h = ref.split(), hyp.split()
    d = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
    for i in range(len(r) + 1):
        d[i][0] = i
    for j in range(len(h) + 1):
        d[0][j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1,
                          d[i - 1][j - 1] + (r[i - 1] != h[j - 1]))
    return d[len(r)][len(h)] / max(1, len(r))


@app.function(image=sdar_image, gpu="A10G", timeout=3600, volumes={"/data": vol})
def decode_heldout():
    import json, torch
    from peft import PeftModel
    from qwen_sdar.sdar import load_patched_sdar, block_decode, EOS_IDS
    from qwen_sdar.adapter import Adapter

    items = torch.load(HELD, weights_only=False)
    model, tok = load_patched_sdar(device="cuda", dtype=torch.bfloat16)
    model.config.fuse_cross_entropy = False
    model = PeftModel.from_pretrained(model, "/data/lora_r3").to("cuda").eval()

    sd = torch.load("/data/adapter_r3.pt", weights_only=False)["adapter"]
    in_dim = sd["proj.weight"].shape[1] if "proj.weight" in sd else 1024
    adapter = Adapter(in_dim=in_dim, out_dim=model.config.hidden_size).cuda().float()
    adapter.load_state_dict(sd)
    adapter.eval()

    results = []
    with torch.no_grad():
        for it in items:
            prefix = adapter(it["features"].cuda().float()).unsqueeze(0).to(torch.bfloat16)
            toks = block_decode(model, prefix, block_length=4, max_blocks=40)
            hyp = tok.decode([t for t in toks if t not in EOS_IDS], skip_special_tokens=True).strip()
            results.append({"group": it["group"], "speaker": str(it["speaker"]),
                            "target": it["text"], "decoded": hyp,
                            "wer": round(_wer(it["text"], hyp), 3)})
    with open("/data/heldout_result.json", "w") as fp:
        json.dump(results, fp, indent=2)
    vol.commit()
    return results


@app.local_entrypoint()
def main():
    n = prep_heldout.remote()
    print(f"[data] {n} held-out clips encoded.")
    res = decode_heldout.remote()
    for grp in ("near", "far"):
        sub = [r for r in res if r["group"] == grp]
        if not sub:
            continue
        avg = sum(r["wer"] for r in sub) / len(sub)
        print(f"\n=== {grp} (avg WER {avg:.2f}) ===")
        for r in sub[:3]:
            print("T:", r["target"][:70])
            print("D:", r["decoded"][:70], f"(wer {r['wer']})")
