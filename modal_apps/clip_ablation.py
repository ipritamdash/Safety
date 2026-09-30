"""clip_ablation.py — is clip=1.0 costing accuracy, or earning its place?

THE STANDING QUESTION. `clip: 1.0` is inherited and was never tuned; sft_cold.yaml calls it
"the pre-registered confound". It is not a rare safety valve here -- the pre-run plan (now in RESEARCH_LOG.md) records
that BOTH champions trained at 70-97% clip-hit with gnorm 3-5x the threshold. Measured
consequence, computed rather than asserted:

    gnorm 3x threshold -> gradient scaled by 0.333  (67% of the magnitude discarded)
    gnorm 5x threshold -> gradient scaled by 0.200  (80% discarded)

On most steps the pipeline throws away two thirds to four fifths of the gradient. The effective
algorithm is closer to normalised-gradient AdamW than to AdamW, and the nominal learning rate is
not the effective one.

WHY A NAIVE clip in {1,5} SWEEP IS WORTHLESS. At the same gnorm, raising the threshold raises
the surviving step by exactly the same factor:

    gnorm 3x: clip 1.0 -> scale 0.333 | clip 5.0 -> scale 1.000  = 3.0x larger step
    gnorm 5x: clip 1.0 -> scale 0.200 | clip 5.0 -> scale 1.000  = 5.0x larger step

So a two-arm clip sweep measures LEARNING RATE, not clipping, and whichever way it lands the
result is uninterpretable. This is the same class of confound that made the first convstack probe
measure capacity instead of receptive field.

THE DESIGN. Hold the effective step size roughly constant and vary only whether clipping SHAPES
the update:

    A  clip 1.0, lr 1e-3          the champion recipe, as-is
    B  clip 5.0, lr 2.5e-4        4x higher threshold, 4x lower lr -> comparable effective step
    C  clip 5.0, lr 1e-3          deliberately UNCOMPENSATED, to show what the naive sweep would
                                  have concluded and to bound how much of any B-vs-A difference
                                  is step size rather than clipping

  B >= A  ->  clipping is DISTORTING the update, not just bounding it; the threshold is costing
              accuracy and lr/clip should be jointly retuned before the next champion run.
  B <  A  ->  clip=1.0 earns its place; the shaping is beneficial and the confound is closed.
  C tells us how badly the naive experiment would have misled us.

WHY 4x AND NOT 3x OR 5x: gnorm sits in a 3-5x band, so 4x is the midpoint of the documented
range. The compensation is APPROXIMATE by construction -- the true factor varies per step with
gnorm -- which is why arm C is included rather than assumed away.

Run: modal run --detach modal_apps/clip_ablation.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import modal

_ROOT = pathlib.Path(__file__).resolve().parents[1]
img = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers==4.52.3", "accelerate", "huggingface_hub",
                 "safetensors", "sentencepiece", "numpy", "einops", "pyyaml",
                 "jiwer==4.0.0", "whisper_normalizer==0.1.15")
    .add_local_python_source("qwen_sdar")
    .add_local_dir(str(_ROOT / "train"), remote_path="/root/train")
)
app = modal.App("qwen-sdar-clip-ablation")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)

WARM_FROM = "/data/sft_cold_candidates/sft30h_cold_ep20.pt"   # loss still falling: 0.642
NO_PROGRESS_LOSS = 0.63       # start is 0.642; an arm ending here did not train


@app.function(image=img, gpu="A100", timeout=4 * 3600, volumes={"/data": vol}, memory=32768)
def arm(clip: float, lr: float, label: str):
    import json, os, re, subprocess
    os.makedirs("/data/screen", exist_ok=True)
    cmd = [sys.executable, "/root/train/train_sft.py",
           "--config", "/root/train/sft_screen.yaml",
           "--set", f"train.clip={clip}", f"train.lr_adapter={lr}",
           f"train.init_adapter={WARM_FROM}", "train.restore_ctc_head=true",
           "train.eval_at_start=true", f"train.tag={label}"]
    print(f"[{label}] {' '.join(cmd)}", flush=True)
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    with open(f"/data/screen/{label}.log", "w") as lf:
        lf.write(p.stdout)
    print(p.stdout[-3000:], flush=True)

    ep, dec, clips_hit = [], [], []
    for line in p.stdout.splitlines():
        m = re.search(r"^epoch\s+(\d+)\s+loss\s+([\d.]+)\s+ctc-dev-WER\s+([\d.]+)", line)
        if m:
            ep.append({"epoch": int(m.group(1)), "loss": float(m.group(2)),
                       "ctc_dev_wer": float(m.group(3))})
        mc = re.search(r"clip\s+(\d+)/(\d+).*?gnorm\s+([\d.]+)", line)
        if mc:
            clips_hit.append({"hit": int(mc.group(1)), "steps": int(mc.group(2)),
                              "gnorm": float(mc.group(3))})
        md = re.search(r"\[decode-wer\]\s+([\d.]+)", line)
        if md:
            dec.append(float(md.group(1)))
    base = re.search(r"\[baseline\].*?ctc-dev-WER ([\d.]+)\s+decode-WER ([\d.]+)", p.stdout)
    res = {"label": label, "clip": clip, "lr": lr, "returncode": p.returncode,
           "baseline_ctc_dev_wer": float(base.group(1)) if base else None,
           "baseline_decode_wer": float(base.group(2)) if base else None,
           "epochs": ep, "decode_wer_series": dec, "clip_telemetry": clips_hit,
           "final_loss": ep[-1]["loss"] if ep else None,
           "best_ctc_dev_wer": min((e["ctc_dev_wer"] for e in ep), default=None),
           "clip_hit_pct": round(100.0 * sum(c["hit"] for c in clips_hit)
                                 / max(1, sum(c["steps"] for c in clips_hit)), 1),
           "mean_gnorm": round(sum(c["gnorm"] for c in clips_hit) / max(1, len(clips_hit)), 3)}
    with open(f"/data/screen/{label}_result.json", "w") as f:
        json.dump(res, f, indent=2)
    vol.commit()
    return res


@app.local_entrypoint()
def main():
    jobs = [(1.0, 1e-3, "clipab_A_clip1_lr1e3"),      # champion recipe
            (5.0, 2.5e-4, "clipab_B_clip5_lr2p5e4"),  # compensated: 4x clip, 4x lower lr
            (5.0, 1e-3, "clipab_C_clip5_lr1e3")]      # uncompensated: the naive experiment
    fcs = [(lab, arm.spawn(c, l, lab)) for c, l, lab in jobs]
    for lab, fc in fcs:
        print(f"spawned {lab} -> {fc.object_id}")
    out = {lab: fc.get() for lab, fc in fcs}

    print("\n=== clip ablation ===")
    for lab, r in out.items():
        print(f"  {lab:26s} rc={r['returncode']}  clip={r['clip']} lr={r['lr']}")
        print(f"  {'':26s} baseline ctc {r['baseline_ctc_dev_wer']} -> best {r['best_ctc_dev_wer']}"
              f" | final loss {r['final_loss']}")
        print(f"  {'':26s} clip-hit {r['clip_hit_pct']}%  mean gnorm {r['mean_gnorm']}"
              f"  decode {r['decode_wer_series']}")

    dead = [lab for lab, r in out.items()
            if r["returncode"] != 0 or not r["epochs"]
            or (r["final_loss"] or 9) > NO_PROGRESS_LOSS]
    if dead:
        print(f"\n  VOID -- these arms did not train: {dead}. No verdict.")
        return
    A = out["clipab_A_clip1_lr1e3"]["best_ctc_dev_wer"]
    B = out["clipab_B_clip5_lr2p5e4"]["best_ctc_dev_wer"]
    C = out["clipab_C_clip5_lr1e3"]["best_ctc_dev_wer"]
    print(f"\n  compensated  B - A = {B - A:+.4f}   (negative => clipping was DISTORTING; "
          f"lr/clip should be jointly retuned)")
    print(f"  naive        C - A = {C - A:+.4f}   (what a clip-only sweep would have concluded)")
    print("  Judge against epoch-to-epoch wobble in each arm's own trajectory, not against zero.")
