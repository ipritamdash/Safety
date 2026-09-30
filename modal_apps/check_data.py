"""check_data.py — verify the migrated training data actually loads on the current volume.

The definitive integrity test: torch.load each feats100h shard + the dev split and report
OK/corrupt per file (with clip count + byte size). Size/hash checks can miss a mid-file
corruption; this tests exactly what training does. Read-only, CPU, ~cents.

Run:  modal run modal_apps/check_data.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import modal

# identical pip list to the training image -> Modal reuses the cached image (no rebuild)
img = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers==4.52.3", "accelerate", "huggingface_hub",
                 "safetensors", "sentencepiece", "peft", "numpy", "wandb", "einops")
    .add_local_python_source("qwen_sdar")
)
app = modal.App("qwen-sdar-check")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)


@app.function(image=img, volumes={"/data": vol}, timeout=1800, memory=32768)
def check():
    import os, json, torch
    rep = {}
    for sh in range(4):
        p = f"/data/feats100h_shard{sh}.pt"
        size = os.path.getsize(p) if os.path.exists(p) else 0
        try:
            d = torch.load(p, weights_only=False)
            rep[f"shard{sh}"] = {"ok": True, "clips": len(d), "bytes": size}
        except Exception as e:
            rep[f"shard{sh}"] = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:100]}", "bytes": size}
    try:
        dv = json.load(open("/data/dev_split_100h.json"))
        rep["dev_split"] = {"ok": True, "n": len(dv.get("dev_indices", []))}
    except Exception as e:
        rep["dev_split"] = {"ok": False, "error": str(e)[:100]}
    print(json.dumps(rep, indent=2), flush=True)
    return rep


@app.local_entrypoint()
def main():
    print(check.remote())
