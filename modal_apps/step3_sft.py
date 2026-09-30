"""step3_sft.py — PLAN_B32 STEP 3: the full block-32 SFT (~$14, A100, ~5h).

Funded by the Step 2.5 kill gate (retrained adapter 9.35 vs borrowed 69.52 on full dev at
width 32, CI [-61.8, -58.6]). Recipe frozen in train/sft_b32_step3.yaml — every dial either
swept and adopted (ce_weight 1.78) or challenged and defended (clip, lr, wd, force_full).

RESUMABLE: the trainer's own resume path is config-asserted, so a killed client or a
pre-empted container continues from the last epoch checkpoint. This app SPAWNS (never
.remote()) — a blocking call propagates client cancellation to the remote task, which
cost one extraction on 2026-08-09.

Run:  python3 ops/launch.py calmhilo - modal_apps/step3_sft.py::main
Poll: modal volume ls qwen-sdar-data step3/
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import modal

_ROOT = pathlib.Path(__file__).resolve().parents[1]
img = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers==4.52.3", "accelerate", "huggingface_hub",
                 "safetensors", "sentencepiece", "numpy", "einops", "pyyaml",
                 "jiwer==4.0.0", "whisper_normalizer==0.1.15", "wandb")
    .add_local_python_source("qwen_sdar")
    .add_local_dir(str(_ROOT / "train"), remote_path="/root/train")
)
import os as _os
_wbk = _os.environ.get("WANDB_API_KEY")
_secrets = [modal.Secret.from_dict({"WANDB_API_KEY": _wbk})] if _wbk else []
app = modal.App("qwen-sdar-step3")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)


@app.function(image=img, gpu="A100", timeout=12 * 3600, volumes={"/data": vol},
              memory=32768, secrets=_secrets)
def run():
    import json, os, re, subprocess
    os.makedirs("/data/step3", exist_ok=True)
    cmd = [sys.executable, "/root/train/train_sft.py",
           "--config", "/root/train/sft_b32_step3.yaml"]
    print(" ".join(cmd), flush=True)
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    with open("/data/step3/b32_step3_sft.log", "a") as lf:
        lf.write(p.stdout)
    print(p.stdout[-4000:], flush=True)
    eps, dec = [], []
    for line in p.stdout.splitlines():
        m = re.search(r"^epoch\s+(\d+)\s+loss\s+([\d.]+)\s+ctc-dev-WER\s+([\d.]+)", line)
        if m:
            eps.append({"epoch": int(m.group(1)), "loss": float(m.group(2)),
                        "ctc_dev_wer": float(m.group(3))})
        m2 = re.search(r"\[decode-wer\]\s+([\d.]+)", line)
        if m2:
            dec.append(float(m2.group(1)))
    res = {"returncode": p.returncode, "epochs": eps, "probe_decode_wers": dec,
           "killed_by_gate": p.returncode == 3}
    with open("/data/step3/b32_step3_result.json", "w") as f:
        json.dump(res, f, indent=2)
    vol.commit()
    return res


@app.local_entrypoint()
def main():
    fc = run.spawn()
    print(f"spawned STEP 3 -> {fc.object_id}; poll /data/step3/")
