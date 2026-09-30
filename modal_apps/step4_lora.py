"""step4_lora.py — PLAN_B32 STEP 4: the block-32 LoRA stage (~$6, A100).

Trains ONLY the decoder's LoRA on top of the frozen Step-3 adapter (ep30, paired-400 7.855).
Config in train/lora_b32_step4.yaml — champion LoRA hyperparameters locked, b32 width and
decode dial the only changes.

SPAWNS (never .remote()): a blocking call propagates client cancellation to the remote task.
Resumable: train_lora's _MUST resume guard asserts config identity, so a pre-empted or
spend-capped container continues from its last epoch checkpoint.

Run:  python3 ops/launch.py suh110104 - modal_apps/step4_lora.py::main
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import modal

_ROOT = pathlib.Path(__file__).resolve().parents[1]
img = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers==4.52.3", "accelerate", "huggingface_hub",
                 "safetensors", "sentencepiece", "numpy", "einops", "pyyaml", "peft",
                 "jiwer==4.0.0", "whisper_normalizer==0.1.15", "wandb")
    .add_local_python_source("qwen_sdar")
    .add_local_dir(str(_ROOT / "train"), remote_path="/root/train")
)
import os as _os
_wbk = _os.environ.get("WANDB_API_KEY")
_secrets = [modal.Secret.from_dict({"WANDB_API_KEY": _wbk})] if _wbk else []
app = modal.App("qwen-sdar-step4")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)


@app.function(image=img, gpu="A100", timeout=12 * 3600, volumes={"/data": vol},
              memory=32768, secrets=_secrets)
def run():
    import json, os, re, subprocess
    os.makedirs("/data/step4", exist_ok=True)
    cmd = [sys.executable, "/root/train/train_lora.py",
           "--config", "/root/train/lora_b32_step4.yaml"]
    print(" ".join(cmd), flush=True)
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    with open("/data/step4/b32_step4_lora.log", "a") as lf:
        lf.write(p.stdout)
    print(p.stdout[-4000:], flush=True)
    probes = [float(m.group(1)) for m in
              re.finditer(r"\[decode-wer\]\s+([\d.]+)", p.stdout)]
    res = {"returncode": p.returncode, "probe_decode_wers": probes,
           "killed_by_gate": p.returncode == 3}
    with open("/data/step4/b32_step4_result.json", "w") as f:
        json.dump(res, f, indent=2)
    vol.commit()
    return res


@app.local_entrypoint()
def main():
    fc = run.spawn()
    print(f"spawned STEP 4 -> {fc.object_id}; poll /data/step4/")
