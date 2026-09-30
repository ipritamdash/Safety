"""convstack_probe.py — is the 880ms receptive field worth anything, or is it just parameters?

THE LEVER. Multi-token words carry ~49% of remaining errors and fail 11.8x more often than
single-token ones (artifacts/probes/README.md). The standing hypothesis is that the adapter sees
too little time: it is PER-FRAME apart from one width-3 convolution, so its receptive field is
240ms. convstack widens that to 880ms.

THE TRAP THIS DESIGN AVOIDS. Naively: graft, train the new parameters, see if WER moves. That
measures CAPACITY, not receptive field -- adding 6.3M trainable parameters to a frozen model
moves something regardless. the pre-run plan (RESEARCH_LOG.md era) already records this exact failure for `proj2`, which
"adds depth with ZERO extra temporal context, which is why it did nothing".

So `proj2` IS the control, and it is already implemented:

  arm A (control)  train proj2 only        +4.2M params   pointwise, NO extra context
  arm B (test)     train tconvs + proj2    +6.3M params   240ms -> 880ms

  B >> A  ->  the receptive field is real, and the multi-token bottleneck has a lever
  B ~= A  ->  it is parameter count, and convstack dies here for ~$3

WHY THIS PROBE IS UNUSUALLY CLEAN. The graft is an EXACT identity -- tests/test_graft.py asserts
max|conv(x) - convstack_grafted(x)| == 0, and train_sft.py also restores the source's CTC head,
so both arms begin at precisely the champion stage-2 checkpoint's MEASURED CTC dev-WER (0.1391).
Everything else is frozen, including the head. Any movement is attributable to the newly trained
parameters and nothing else -- no drift to explain away.

It also sidesteps the documented failure that convstack "cannot train from scratch (3 runs
stalled near WER 1.0)": we never train it from scratch.

WHAT IT CANNOT CONCLUDE, stated before seeing the result: 8 epochs on 2000 clips RANKS, it does
not certify. The new parameters start at exactly zero and may simply need longer, so a null is
"no signal at screen scale", not "convstack is dead". Only a positive justifies the ~$16
full-scale confirmation.

Run: modal run --detach modal_apps/convstack_probe.py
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
app = modal.App("qwen-sdar-convstack-probe")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)

GRAFT_SRC = "/data/ctc_p2_sft30h_conv_ep21.pt"      # champion stage 2: ctc dev_wer 0.1391

# LR FOR THE NEWLY GRAFTED PARAMETERS. Attempt 1 inherited lr_adapter=1e-3 -- the FROM-SCRATCH
# rate -- and applied it to parameters added on top of a converged adapter. Both arms degraded
# from the exact 0.1391 start; the tconvs arm collapsed to 0.985 in one epoch and its decode was
# babble for the whole run. A controlled offline test then isolated the cause: relative output
# drift over 20 AdamW steps was 0.81 at lr 1e-3 versus 0.11 at 1e-4, a ~7x effect, while the
# depthwise init I first blamed made no difference (0.81 random vs 0.89 delta). So: lower LR,
# and the delta-init "fix" was reverted rather than kept on a refuted hypothesis.
LR_GRAFTED = 1e-4


@app.function(image=img, gpu="A100", timeout=4 * 3600, volumes={"/data": vol}, memory=32768)
def arm(freeze_except: str, label: str):
    """One arm. Runs the REAL trainer; the objective is never reimplemented here."""
    import json, os, re, subprocess
    os.makedirs("/data/screen", exist_ok=True)
    cmd = [sys.executable, "/root/train/train_sft.py",
           "--config", "/root/train/sft_screen.yaml",
           "--set", "train.adapter_kind=convstack",
           f"train.graft_from={GRAFT_SRC}",
           f"train.freeze_except={freeze_except}",
           "train.init_adapter=", f"train.lr_grafted={LR_GRAFTED}",
           "train.eval_at_start=true",
           f"train.tag={label}"]
    print(f"[{label}] {' '.join(cmd)}", flush=True)
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    with open(f"/data/screen/{label}.log", "w") as lf:
        lf.write(p.stdout)
    print(p.stdout[-4000:], flush=True)

    ctc, dec = [], []
    for line in p.stdout.splitlines():
        m = re.search(r"^epoch\s+(\d+)\s+loss\s+([\d.]+)\s+ctc-dev-WER\s+([\d.]+)", line)
        if m:
            ctc.append({"epoch": int(m.group(1)), "ctc_dev_wer": float(m.group(3))})
        m2 = re.search(r"\[decode-wer\]\s+([\d.]+)", line)
        if m2:
            dec.append(float(m2.group(1)))
    res = {"label": label, "freeze_except": freeze_except, "returncode": p.returncode,
           "graft_source_ctc_dev_wer": 0.1391, "epochs": ctc, "decode_wer_series": dec,
           "best_ctc_dev_wer": min((e["ctc_dev_wer"] for e in ctc), default=None),
           "final_ctc_dev_wer": ctc[-1]["ctc_dev_wer"] if ctc else None}
    with open(f"/data/screen/{label}_result.json", "w") as f:
        json.dump(res, f, indent=2)
    vol.commit()
    return res


@app.local_entrypoint()
def main():
    a = arm.spawn("['proj2']", "convstack_lr4_A_proj2only")
    b = arm.spawn("['tconvs','proj2']", "convstack_lr4_B_tconvs")
    print(f"spawned A (control, pointwise) -> {a.object_id}")
    print(f"spawned B (test, 880ms)        -> {b.object_id}")
    ra, rb = a.get(), b.get()
    print("\n=== convstack: receptive field vs matched capacity ===")
    print(f"  graft source (frozen baseline) ctc dev-WER: {ra['graft_source_ctc_dev_wer']}")
    for r in (ra, rb):
        print(f"  {r['label']:26s} rc={r['returncode']}  best {r['best_ctc_dev_wer']}"
              f"  final {r['final_ctc_dev_wer']}  decode {r['decode_wer_series']}")
    if ra["best_ctc_dev_wer"] and rb["best_ctc_dev_wer"]:
        print(f"\n  B - A on best CTC dev-WER: {rb['best_ctc_dev_wer'] - ra['best_ctc_dev_wer']:+.4f}")
        print("  Negative = the WIDER RECEPTIVE FIELD beats matched pointwise capacity.")
        print("  Judge against the arms' epoch-to-epoch wobble; a screen RANKS, it does not certify.")
