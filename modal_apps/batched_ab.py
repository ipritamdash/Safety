"""batched_ab.py — does batched training reach the same place as sequential training?

THE QUESTION NUMERICS COULD NOT ANSWER. modal_apps/batched_gpu_gate.py established that the
batched loss is BIT-EXACT to the sequential one at b=1 (so the logic is right) and ~7x faster,
but that at B>1 PyTorch selects a different SDPA backend: grad cosine 0.995, grad norm ratio
1.058. No amount of further numerical comparison can say whether that rounding changes where
TRAINING ENDS UP. Only running both and comparing WER can.

DESIGN. Two arms of train/train_sft.py on train/sft_screen.yaml, spawned in PARALLEL as separate
containers so neither perturbs the other's timing. Same seed, same subset, same objective flags,
same data. The ONLY difference is train.batch_mode. Read the CTC dev-WER trajectory and the
periodic decode-WER, which is the shipped quantity.

WHAT A PASS MEANS. The two arms land in the same place, so ~7x throughput is free and
batch_mode can be flipped in the production configs. WHAT IT DOES NOT MEAN: screen scale (2000
clips, 8 epochs) ranks interventions, it does not certify full-scale equivalence -- so a pass
justifies using batching for EXPERIMENTS, and a champion-defining run would still deserve one
matched confirmation.

WHAT A FAIL MEANS. The kernel-level difference is real enough to move training, batching stays
off, and the 7x is not available. That is a genuinely useful negative: it would explain why the
sequential path must be kept and would close the item.

Run: modal run --detach modal_apps/batched_ab.py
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
app = modal.App("qwen-sdar-batched-ab")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)

# WARM START -- the fix for the first attempt, which was VOID. That run used a COLD adapter and
# 8 epochs x 250 steps = 2,000 optimizer steps, and every arm ended babbling (CTC dev-WER 0.70
# and 0.98, decode-WER ~99). The justification written into sft_screen.yaml compared EPOCH 5 of
# an 8550-clip run to EPOCH 8 of a 2000-clip run -- 5,300 steps versus 2,000. the pre-run plan (now RESEARCH_LOG.md) states
# the rule that was violated in as many words: "convergence tracks STEPS, not epochs."
#
# ep20 is chosen because its train loss is still FALLING (0.642), so the observable can move,
# while its CTC dev-WER (0.1346) has plateaued and therefore cannot discriminate. The head is
# restored too, or both arms would spend the budget relearning it.
WARM_FROM = "/data/sft_cold_candidates/sft30h_cold_ep20.pt"

# PREDICTION, fixed BEFORE the run (measured on the full cold run: loss 0.642 @ep20 -> 0.530
# @ep24, i.e. -0.112 over 4 x 1068 = 4,272 steps). This screen is 8 x 250 = 2,000 steps, so:
PREDICTED_FINAL_LOSS = 0.59
LOSS_AT_START = 0.642
# An arm that ends near LOSS_AT_START did not train, and comparing two untrained arms is exactly
# the mistake that voided attempt 1. Asserted, not eyeballed.
NO_PROGRESS_LOSS = 0.63


@app.function(image=img, gpu="A100", timeout=4 * 3600, volumes={"/data": vol}, memory=32768)
def arm(batch_mode: str = "sequential", seed: int = 0, label: str = ""):
    """One arm of the A/B. Runs the REAL trainer, not a reimplementation of it."""
    import json, os, re, subprocess
    os.makedirs("/data/screen", exist_ok=True)
    tag = label or f"sft_screen_{batch_mode}_s{seed}"
    log_path = f"/data/screen/{tag}.log"
    cmd = [sys.executable, "/root/train/train_sft.py",
           "--config", "/root/train/sft_screen.yaml",
           "--set", f"train.batch_mode={batch_mode}", f"train.seed={seed}",
           f"train.init_adapter={WARM_FROM}", "train.restore_ctc_head=true",
           "train.eval_at_start=true",
           f"train.tag={tag}"]
    print(f"[arm:{batch_mode}] {' '.join(cmd)}", flush=True)
    with open(log_path, "w") as lf:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        lf.write(p.stdout)
    print(p.stdout[-3000:], flush=True)

    # parse the trainer's own epoch lines -- do not recompute anything here
    ctc, dec = [], []
    for line in p.stdout.splitlines():
        m = re.search(r"^epoch\s+(\d+)\s+loss\s+([\d.]+)\s+ctc-dev-WER\s+([\d.]+)", line)
        if m:
            ctc.append({"epoch": int(m.group(1)), "loss": float(m.group(2)),
                        "ctc_dev_wer": float(m.group(3))})
        m2 = re.search(r"\[decode-wer\]\s+([\d.]+)", line)
        if m2:
            dec.append(float(m2.group(1)))
    res = {"batch_mode": batch_mode, "seed": seed, "tag": tag,
           "returncode": p.returncode,
           "epochs": ctc, "decode_wer_series": dec,
           "final_ctc_dev_wer": ctc[-1]["ctc_dev_wer"] if ctc else None,
           "final_decode_wer": dec[-1] if dec else None}
    with open(f"/data/screen/{tag}_result.json", "w") as f:
        json.dump(res, f, indent=2)
    vol.commit()
    return res


@app.local_entrypoint()
def main():
    """THREE arms, not two -- the third is what makes the result interpretable.

    THE CONFOUND. sft_cold.yaml states it outright: batched is "NOT RNG-identical to
    sequential -- same distribution, different stream". So the two modes do not merely differ
    by SDPA kernel rounding, they consume DIFFERENT MASK DRAWS. A two-arm A/B therefore cannot
    separate "batching changed training" from "different random draws changed training", and
    any delta it produced would be uninterpretable.

    THE FIX. Add sequential at a second seed as a NOISE BOUND. Judge the mode difference
    against run-to-run variation instead of against zero:
        |batched@s0 - sequential@s0|  <  |sequential@s1 - sequential@s0|   -> batching is
        within natural variation, and the 7x is safe to use for experiments.

    WHY IT IS A CONSERVATIVE BOUND, stated because it is not a perfect control: changing the
    seed perturbs BOTH the mask draws AND the adapter initialisation, whereas switching mode
    perturbs only the draws. So the seed arm moves MORE than the mode arm does by construction.
    That makes it an upper bound on noise -- passing is meaningful, and it cannot flatter the
    batched arm. A perfect control would need a draw-stream-only perturbation, for which no
    flag exists.
    """
    jobs = [("sequential", 0, "sft_screen_w2_seq_s0"),
            ("batched", 0, "sft_screen_w2_bat_s0"),
            ("sequential", 1, "sft_screen_w2_seq_s1")]   # the noise bound
    fcs = [(lab, arm.spawn(m, s, lab)) for m, s, lab in jobs]
    for lab, fc in fcs:
        print(f"spawned {lab} -> {fc.object_id}")
    out = {lab: fc.get() for lab, fc in fcs}

    print("\n=== batched vs sequential, screen scale ===")
    for lab, r in out.items():
        print(f"  {lab:20s} rc={r['returncode']}  final ctc-dev-WER {r['final_ctc_dev_wer']}"
              f"  final decode-WER {r['final_decode_wer']}")
        print(f"  {'':20s} decode series: {r['decode_wer_series']}")

    def final_loss(r):
        return r["epochs"][-1]["loss"] if r["epochs"] else None

    # VALIDITY GATE FIRST. Attempt 1 produced a confident "WITHIN noise" verdict by comparing
    # three arms that had all failed to learn. Check that training actually happened BEFORE
    # interpreting any difference between arms.
    crashed = [lab for lab, r in out.items() if r["returncode"] != 0 or not r["epochs"]]
    flat = [lab for lab, r in out.items()
            if lab not in crashed and final_loss(r) > NO_PROGRESS_LOSS]
    dead = crashed + flat
    if dead:
        if crashed:
            print(f"\n  CRASHED (rc!=0 or zero epochs): {crashed} -- read the arm log, this is "
                  f"a failure to RUN, not a training result")
        if flat:
            print(f"\n  NO PROGRESS (final loss > {NO_PROGRESS_LOSS}, start {LOSS_AT_START}): "
                  f"{flat}")
        print("  Comparing arms that did not learn is exactly what invalidated attempt 1. "
              "No verdict.")
        return

    la = final_loss(out["sft_screen_w2_seq_s0"])
    lb = final_loss(out["sft_screen_w2_bat_s0"])
    lc = final_loss(out["sft_screen_w2_seq_s1"])
    print(f"\n  predicted final loss ~{PREDICTED_FINAL_LOSS} (from {LOSS_AT_START} over 2,000 steps)")
    print(f"  sequential@s0 {la:.4f} | batched@s0 {lb:.4f} | sequential@s1 {lc:.4f}")
    mode_delta, noise_bound = abs(lb - la), abs(lc - la)
    print(f"\n  mode effect   |batched - sequential| @seed0 = {mode_delta:.4f}")
    print(f"  noise bound   |seed1 - seed0| sequential      = {noise_bound:.4f}")
    print(f"  VERDICT: {'WITHIN noise -- batching safe for experiments' if mode_delta <= noise_bound else 'EXCEEDS the noise bound -- do NOT flip batch_mode'}")
    print("  Metric is TRAIN LOSS: at this warm start CTC dev-WER is plateaued (~0.134) and "
          "cannot discriminate, while loss is still falling and averages over 250 steps/epoch.")
