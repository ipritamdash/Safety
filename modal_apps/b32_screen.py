"""b32_screen.py — STEP 1b: the seven-arm hiding-recipe screen at bl=32 (~$12, ELIMINATION).

Every arm = train/sft_b32_screen.yaml (warm ep21, restore_ctc_head, eval_at_start, batched +
deterministic, ce_weight=0.445 from Step 1a) with ONLY the pre-registered recipe override:

  a_s0/a_s1   recipe as-is, seeds 0/1              — the baseline AND the wobble measurement
  b_clip      clip 5.0, lr/4 (both lrs)            — the compensated-clipping arm
  c_bell      mask_dist=bell                       — bell-shaped hidden-count distribution
  d_late      pos_bias=2.0                         — rear-slot practice (96->86% decay)
  e_ffann     ff_schedule anneal 1.0 -> 0.3        — all-hidden start, MUST end at base 0.3
  f_wsched    width_schedule [[1250,8],[1250,32]]  — ascending width curriculum (user's idea)
  g_wmix      width_mixed [8,32]                   — the schedule-free curriculum control
  c_bell_s1 / g_wmix_s1                            — noise pool: 2 seeds on THREE arms
                                                     (a + two more), pooled per the plan

ELIMINATION ONLY (pre-registered): the 48-clip probe (SE ~1.09pp) may only kill an arm that
reads >= 2.5 pts worse than the arm-(a) mean at the same epoch. It ranks NOTHING — ranking is
Step 1c's paired-400. This app therefore reports trajectories and flags, never a winner.

Run: python3 ops/launch.py nisuhani567 - modal_apps/b32_screen.py::main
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
app = modal.App("qwen-sdar-b32-screen")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)

ARMS = [
    ("a_s0",      []),
    ("a_s1",      ["train.seed=1"]),
    ("b_clip",    ["train.clip=5.0", "train.lr_adapter=2.5e-4", "train.lr_s=2.5e-3"]),
    ("c_bell",    ["train.mask_dist=bell"]),
    ("c_bell_s1", ["train.mask_dist=bell", "train.seed=1"]),
    ("d_late",    ["train.pos_bias=2.0"]),
    ("e_ffann",   ["train.ff_schedule=[[625, 1.0], [625, 0.65], [1250, 0.3]]"]),
    ("f_wsched",  ["train.width_schedule=[[1250, 8], [1250, 32]]"]),
    ("g_wmix",    ["train.width_mixed=[8, 32]"]),
    ("g_wmix_s1", ["train.width_mixed=[8, 32]", "train.seed=1"]),
]


@app.function(image=img, gpu="A100", timeout=3 * 3600, volumes={"/data": vol}, memory=32768)
def arm(label: str, overrides: list):
    """One arm through the REAL trainer. The objective is never reimplemented here."""
    import json, os, re, subprocess
    os.makedirs("/data/screen", exist_ok=True)
    tag = f"b32s_{label}"
    cmd = [sys.executable, "/root/train/train_sft.py",
           "--config", "/root/train/sft_b32_screen.yaml",
           "--set", f"train.tag={tag}"] + list(overrides)
    print(f"[{tag}] {' '.join(cmd)}", flush=True)
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    with open(f"/data/screen/{tag}.log", "w") as lf:
        lf.write(p.stdout)
    print(p.stdout[-3000:], flush=True)
    eps, dec, base = [], [], None
    for line in p.stdout.splitlines():
        m = re.search(r"^epoch\s+(\d+)\s+loss\s+([\d.]+)\s+ctc-dev-WER\s+([\d.]+)", line)
        if m:
            eps.append({"epoch": int(m.group(1)), "loss": float(m.group(2)),
                        "ctc_dev_wer": float(m.group(3))})
        m2 = re.search(r"\[decode-wer\]\s+([\d.]+)", line)
        if m2:
            dec.append(float(m2.group(1)))
        b = re.search(r"\[baseline\] step 0.*decode-WER\s+([\d.]+)", line)
        if b:
            base = float(b.group(1))
    res = {"label": label, "tag": tag, "overrides": overrides, "returncode": p.returncode,
           "baseline_decode_wer": base, "epochs": eps, "probe_decode_wers": dec,
           "final_ctc_dev_wer": eps[-1]["ctc_dev_wer"] if eps else None}
    with open(f"/data/screen/{tag}_result.json", "w") as f:
        json.dump(res, f, indent=2)
    vol.commit()
    return res


@app.local_entrypoint()
def ce_sweep():
    """ce_weight ratio sweep (user-proposed, design refined): half/double/4x around the
    Step-1a measured 0.445. The 0.445 center is NOT rerun — arms a_s0/a_s1 already trained
    and paired-400-decoded at it, and their pair defines the seed band (9.49-9.70) any
    challenger must clear. Adoption rule (pre-registered): a weight beats 0.445 only if its
    paired-400 WER lands below the baseline band by more than the band's own width."""
    arms = [(f"ce{str(w).replace('.','p')}", [f"train.ce_weight={w}"])
            for w in (0.22, 0.89, 1.78)]
    # ROUND 2 (grid edge won at 1.78 — extend until the curve turns, + seed-confirm winner):
    arms = [("ce3p56", ["train.ce_weight=3.56"]),
            ("ce7p12", ["train.ce_weight=7.12"]),
            ("ce1p78_s1", ["train.ce_weight=1.78", "train.seed=1"])]
    # ROUND 3: the 1.78 winner trains at 82-93% clip-hit, gnorm 3-4x (the pathological regime
    # from the clip study). Compensated-clip test on top of the adopted bundle, single change:
    # clip -> measured gnorm (3.5), lr / 3.5. Rule: beats the 1.78 band (8.50-9.00) below
    # 8.50 - bandwidth, else Step 3 keeps the validated bundle unchanged.
    arms = [("ce1p78_clip", ["train.ce_weight=1.78", "train.clip=3.5",
                             "train.lr_adapter=2.857e-4", "train.lr_s=2.857e-3"])]


@app.local_entrypoint()
def hp_sweep():
    """ROUND 4 — the remaining inherited dials, one change per arm on the 1.78 bundle.
    Rule (pre-registered): single-seed challenger counts only below 8.50 - bandwidth(0.50);
    inside the band -> 'no detectable effect', default stands. Final surviving bundle gets a
    fresh 2-seed confirm before Step 3 (winner's-curse guard over the whole sweep series)."""
    arms = [
        ("hp_lrhalf", ["train.ce_weight=1.78", "train.lr_adapter=5e-4", "train.lr_s=5e-3"]),
        ("hp_lrdouble", ["train.ce_weight=1.78", "train.lr_adapter=2e-3", "train.lr_s=2e-2"]),
        ("hp_wd0", ["train.ce_weight=1.78", "train.weight_decay=0.0"]),
        ("hp_ff015", ["train.ce_weight=1.78", "objective.force_full=0.15"]),
        ("hp_ff05", ["train.ce_weight=1.78", "objective.force_full=0.5"]),
    ]
    fs = [(lab, arm.spawn(lab, ov)) for lab, ov in arms]
    print(f"spawned {len(fs)} hp arms")
    for lab, f in fs:
        r = f.get()
        print(f"  {lab:12s} rc={r['returncode']}  probes {r['probe_decode_wers']}  "
              f"final-ctc {r['final_ctc_dev_wer']}")
    fs = [(lab, arm.spawn(lab, ov)) for lab, ov in arms]
    print(f"spawned {len(fs)} ce arms")
    for lab, f in fs:
        r = f.get()
        print(f"  {lab:8s} rc={r['returncode']}  probes {r['probe_decode_wers']}  "
              f"final-ctc {r['final_ctc_dev_wer']}")


@app.local_entrypoint()
def main():
    import json
    fs = [(lab, arm.spawn(lab, ov)) for lab, ov in ARMS]
    print(f"spawned {len(fs)} arms")
    results = {}
    for lab, f in fs:
        results[lab] = f.get()
        r = results[lab]
        print(f"  {lab:10s} rc={r['returncode']}  probes {r['probe_decode_wers']}  "
              f"final-ctc {r['final_ctc_dev_wer']}")
    # ELIMINATION flags only — vs the arm-(a) mean probe at the final epoch.
    a_fin = [results[l]["probe_decode_wers"][-1] for l in ("a_s0", "a_s1")
             if results[l]["probe_decode_wers"]]
    summary = {"arms": results, "elimination_ref_a_mean": None, "flagged": []}
    if a_fin:
        ref = sum(a_fin) / len(a_fin)
        summary["elimination_ref_a_mean"] = ref
        for lab, r in results.items():
            if r["returncode"] != 0:
                summary["flagged"].append({"arm": lab, "reason": f"rc={r['returncode']}"})
            elif r["probe_decode_wers"] and r["probe_decode_wers"][-1] >= ref + 2.5:
                summary["flagged"].append({"arm": lab, "reason":
                    f"probe {r['probe_decode_wers'][-1]} >= a-mean {ref:.1f} + 2.5"})
        print(f"\nELIMINATION (probe kills only, never ranks): a-mean {ref:.1f}, "
              f"flagged: {[f['arm'] for f in summary['flagged']] or 'none'}")
    write_summary.remote(summary)
    print("survivors go to Step 1c (paired-400 ranking).")


@app.function(image=img, volumes={"/data": vol}, timeout=600)
def write_summary(summary: dict):
    import json
    with open("/data/screen/b32_screen_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    vol.commit()
