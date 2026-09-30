"""c10_arms.py — the C10 LoRA-stage dial screens, run in parallel (2026-08-11).

WHY. Every dial in the LoRA stage was inherited from the 30h champion and never swept:
warmup (hardcoded until this campaign), LR schedule, batch size, rank/alpha, dropout.
The production LoRA stage does not launch until each has faced a single-variable screen
on the real PHASE-100 SFT checkpoint.

PRE-REGISTERED RULE (written before any arm ran): each arm is compared to `base` (the
incumbent champion dials) on the paired-400 with the frozen decode. A dial changes only on
complete separation of the confidence interval; a tie leaves the incumbent in place. Any
winner is re-confirmed in composition before the production stage.

All arms spawn detached and run concurrently — the roster is sized so the whole program
costs about one arm's wall-clock.

Run:  python3 ops/launch.py <profile> - modal_apps/c10_arms.py::main
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import modal
import os as _os

_ROOT = pathlib.Path(__file__).resolve().parents[1]
img = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers==4.52.3", "accelerate", "huggingface_hub",
                 "safetensors", "sentencepiece", "numpy", "einops", "pyyaml", "peft",
                 "jiwer==4.0.0", "whisper_normalizer==0.1.15", "wandb")
    .add_local_python_source("qwen_sdar")
    .add_local_dir(str(_ROOT / "train"), remote_path="/root/train")
)
_wbk = _os.environ.get("WANDB_API_KEY")
_secrets = [modal.Secret.from_dict({"WANDB_API_KEY": _wbk})] if _wbk else []
app = modal.App("qwen-sdar-c10")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)

# Each entry is ONE change against the incumbent. Nothing here changes two things at once.
ARMS = {
    "base":      [],                                          # pure incumbent — warmup 250 now
                                                              # lives in the yaml, inherited by ALL
    "warmfrac":  ["train.warmup_override=670"],               # 0.267 x 2500 steps
    "wsd":       ["train.lr_schedule=wsd"],
    "b16":       ["train.batch_clips=16", "train.lr_lora=2.0e-4"],
    "r8":        ["train.lora_r=8", "train.lora_alpha=16"],
    "r32":       ["train.lora_r=32", "train.lora_alpha=64"],
    "drop05":    ["train.lora_dropout=0.05"],
    "lrhi":      ["train.lr_lora=3.0e-4"],                    # LR bracket up (3x) — lr_lora
    "lrlo":      ["train.lr_lora=3.0e-5"],                    # LR bracket down (3x) — was
                                                              # inherited 1e-4, never swept
    "wd0":       ["train.weight_decay=0.0"],                  # decay on LoRA A/B matrices is
                                                              # a different question than the
                                                              # adapter-era sweep answered
}


@app.function(image=img, gpu="A100", timeout=6 * 3600, volumes={"/data": vol},
              memory=32768, secrets=_secrets)
def arm(label: str, overrides: list):
    import json, os, re, subprocess
    vol.reload()   # warm-container volume staleness fix (2026-08-11)
    os.makedirs("/data/c10", exist_ok=True)
    tag = f"c10_{label}"
    cmd = [sys.executable, "/root/train/train_lora.py",
           "--config", "/root/train/p100_lora_screen.yaml",
           "--set", f"train.tag={tag}"] + list(overrides)
    print(f"[{tag}] {' '.join(cmd)}", flush=True)
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    with open(f"/data/c10/{tag}.log", "w") as lf:
        lf.write(p.stdout)
    print(p.stdout[-2500:], flush=True)
    eps, dec = [], []
    for line in p.stdout.splitlines():
        m = re.search(r"^epoch\s+(\d+)\s+loss\s+([\d.]+)", line)
        if m:
            eps.append({"epoch": int(m.group(1)), "loss": float(m.group(2))})
        m2 = re.search(r"\[decode-wer\]\s+([\d.]+)", line)
        if m2:
            dec.append(float(m2.group(1)))
    res = {"label": label, "rc": p.returncode, "epochs": eps, "probes": dec}
    with open(f"/data/c10/{tag}_result.json", "w") as f:
        json.dump(res, f, indent=2)
    vol.commit()
    return res


@app.local_entrypoint()
def extra():
    """Addendum arms (user promotion from ledger, 2026-08-11): force_full transfer to
    stage 3 — swept at SFT (0.15 -> 9.17, 0.5 -> 9.49 vs 0.3 baseline) but never with
    LoRA gradients. Same rule: vs base, CI separation or the incumbent stands."""
    fs = [(l, arm.spawn(l, ov)) for l, ov in
          [("ff15", ["objective.force_full=0.15"]),
           ("ff50", ["objective.force_full=0.5"]),
           ("attn", ["train.lora_targets=attn"])]]
    print("spawned:", [(l, f.object_id) for l, f in fs], flush=True)
    for lab, f in fs:
        r = f.get()
        print(f"  {lab} rc={r['rc']} probes {r['probes']}")


@app.local_entrypoint()
def text():
    """C6 text-domain adaptation arms (2026-08-11). Text mode requires the sequential
    path (batched kernel untested at zero-length prefix), so the comparator is textctl —
    sequential audio-only — keeping every text-vs-control comparison single-variable.
    textctl-vs-base doubles as the batched/sequential equality sanity check. Rule as
    ever: CI separation on paired-400 or the incumbent stands."""
    fs = [(l, arm.spawn(l, ov)) for l, ov in
          [("textctl",  ["train.batch_mode=sequential"]),
           ("text50",   ["train.batch_mode=sequential", "text.frac=0.5"]),
           ("text100",  ["train.batch_mode=sequential", "text.frac=1.0"])]]
    print("spawned:", [(l, f.object_id) for l, f in fs], flush=True)
    for lab, f in fs:
        r = f.get()
        print(f"  {lab} rc={r['rc']} probes {r['probes']}")


@app.local_entrypoint()
def main():
    fs = [(lab, arm.spawn(lab, ov)) for lab, ov in ARMS.items()]
    print("spawned:", [(l, f.object_id) for l, f in fs], flush=True)
    for lab, f in fs:
        r = f.get()
        print(f"  {lab:10s} rc={r['rc']}  probes {r['probes']}")
