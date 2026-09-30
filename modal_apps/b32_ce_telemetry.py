"""b32_ce_telemetry.py — STEP 1a: fix ONE ce_weight for all seven screen arms (~$1.2).

WHY THIS EXISTS. block_norm divides the CE term by the block width, so CE shrinks ~8x moving
bl 4 -> 32 while the CTC term is width-blind. Running the screen at ce_weight=1.0 would let
CTC dominate every arm; calibrating PER ARM would confound the recipe comparison through the
1/t_rate weighting. So ONE value is measured here, before the screen, and frozen for all arms.

DESIGN (pre-registered in PLAN_B32 Step 1a):
  * Reference: forward-only mean CE of the champion warm-start checkpoint in its OWN training
    regime (b4 base, bl=4, champion recipe draws) — the CE magnitude ce_weight=1.0 was tuned
    against. Stated approximation: measured on dev-clean clips, not the train subset; CE
    magnitude is driven by block geometry and t_rate, not clip identity.
  * Measurement: the REAL trainer (never reimplemented), recipe-as-is at bl=32, ce_weight=1.0,
    2 epochs x 2 seeds. Per-seed mean ce_term over both epochs.
  * implied_ce_weight(seed) = ref_ce_b4 / ce_b32(seed).
  * ACCEPTANCE: the two seeds' implied values agree within 25% -> fix their mean.
    Else: still fix the mean, but record the spread in the artifact (plan rule).

Run: python3 ops/launch.py nisuhani567 - modal_apps/b32_ce_telemetry.py::main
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
app = modal.App("qwen-sdar-b32-ce-telemetry")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)

WARM = "/data/ctc_p2_sft30h_conv_ep21.pt"
N_REF_CLIPS = 200
DRAWS_PER_CLIP = 4        # 800 draws: SE of mean CE well under the 25% acceptance band


@app.function(image=img, gpu="A100", timeout=3600, volumes={"/data": vol}, memory=32768)
def ref_ce_b4():
    """Forward-only champion-regime CE (b4 base, bl=4, champion recipe). No training."""
    import torch
    sys.path.insert(0, "/root/train")
    from sft_loss import sample_block_mask, ce_term, pad_prefix
    from qwen_sdar.sdar import load_patched_sdar, SDAR_REPO_B4, SDAR_REVISION_B4, MASK_ID, EOS_IDS
    from qwen_sdar.adapter import Adapter, measure_embedding_rms

    dev = "cuda"
    BL4 = 4
    model, tok = load_patched_sdar(device=dev, dtype=torch.bfloat16,
                                   repo=SDAR_REPO_B4, revision=SDAR_REVISION_B4)
    model.config.fuse_cross_entropy = False
    model.requires_grad_(False); model.eval()
    embed = model.get_input_embeddings()
    nl_id = tok.encode("\n")[-1]
    st = torch.load(WARM, weights_only=False, map_location=dev)
    adapter = Adapter(in_dim=1024, out_dim=model.config.hidden_size,
                      stride=st.get("adapter_stride", 1),
                      adapter_kind=st.get("adapter_kind", "conv"),
                      target_rms=measure_embedding_rms(embed.weight)).to(dev).float()
    adapter.load_state_dict(st["adapter"]); adapter.requires_grad_(False); adapter.eval()

    torch.manual_seed(0)
    clips = torch.load("/data/dev_clean_feats.pt", weights_only=False)[:N_REF_CLIPS]
    ces = []
    with torch.no_grad():
        for it in clips:
            h = pad_prefix(adapter(it["features"].to(dev).float()).to(torch.bfloat16),
                           embed, nl_id, dev, bl=BL4)
            ids = tok(it["text"], add_special_tokens=False).input_ids
            tgt = ids + [EOS_IDS[0]]
            tgt += [EOS_IDS[0]] * ((-len(tgt)) % BL4)
            idse = torch.tensor(tgt, device=dev)
            for _ in range(DRAWS_PER_CLIP):
                m, loss_m, t_rate, w = sample_block_mask(
                    idse.shape[0], dev, True, 0.3, bl=BL4)
                ces.append(float(ce_term(model, embed, h, idse, m, loss_m, t_rate, w,
                                         MASK_ID, nl_id, dev, block_norm=True, bl=BL4)))
    mean = sum(ces) / len(ces)
    print(f"[ref] champion-regime CE (b4, bl=4): {mean:.4f} over {len(ces)} draws", flush=True)
    return {"ref_ce_b4": mean, "n_draws": len(ces)}


@app.function(image=img, gpu="A100", timeout=4 * 3600, volumes={"/data": vol}, memory=32768)
def seed_run(seed: int):
    """One 2-epoch recipe-as-is b32 run through the REAL trainer at ce_weight=1.0."""
    import json, os, re, subprocess
    os.makedirs("/data/screen", exist_ok=True)
    tag = f"b32_ce_tel_s{seed}"
    cmd = [sys.executable, "/root/train/train_sft.py",
           "--config", "/root/train/sft_b32_screen.yaml",
           "--set", "train.epochs=2", f"train.seed={seed}", f"train.tag={tag}",
           "train.dev_ce_epochs=[]", "train.decode_wer_epochs=[]"]  # telemetry only: no decodes
    print(f"[{tag}] {' '.join(cmd)}", flush=True)
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    with open(f"/data/screen/{tag}.log", "w") as lf:
        lf.write(p.stdout)
    print(p.stdout[-3000:], flush=True)
    ce, ctc, base = [], [], None
    for line in p.stdout.splitlines():
        m = re.search(r"^epoch\s+\d+\s+.*\bce\s+([\d.]+)\s+ctc\s+([\d.]+)", line)
        if m:
            ce.append(float(m.group(1))); ctc.append(float(m.group(2)))
        b = re.search(r"\[baseline\] step 0.*ctc-dev-WER\s+([\d.]+)", line)
        if b:
            base = float(b.group(1))
    res = {"seed": seed, "returncode": p.returncode, "ce_terms": ce, "ctc_terms": ctc,
           "baseline_ctc_dev_wer": base}
    vol.commit()
    return res


@app.local_entrypoint()
def main():
    import json
    fr = ref_ce_b4.spawn()
    fs = [seed_run.spawn(s) for s in (0, 1)]
    ref = fr.get()
    runs = [f.get() for f in fs]
    for r in runs:
        assert r["returncode"] == 0, f"seed {r['seed']} trainer FAILED (rc {r['returncode']})"
        assert len(r["ce_terms"]) == 2, f"seed {r['seed']}: expected 2 epoch CE readings, got {r}"
    implied = [ref["ref_ce_b4"] / (sum(r["ce_terms"]) / len(r["ce_terms"])) for r in runs]
    spread = abs(implied[0] - implied[1]) / (sum(implied) / 2)
    ce_weight = round(sum(implied) / 2, 3)
    res = {"ref_ce_b4": ref["ref_ce_b4"], "ref_n_draws": ref["n_draws"],
           "seeds": runs, "implied_ce_weight": [round(x, 3) for x in implied],
           "seed_spread_frac": round(spread, 3), "agree_within_25pct": spread <= 0.25,
           "ce_weight_fixed_for_all_arms": ce_weight}
    print(json.dumps(res, indent=2))
    write_result.remote(res)
    print(f"\nSTEP 1a VERDICT: ce_weight = {ce_weight} "
          f"({'seeds agree' if res['agree_within_25pct'] else 'SPREAD > 25% — recorded'})")


@app.function(image=img, volumes={"/data": vol}, timeout=600)
def write_result(res: dict):
    import json
    with open("/data/screen/b32_ce_telemetry.json", "w") as f:
        json.dump(res, f, indent=2)
    vol.commit()
