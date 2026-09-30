"""pilot_stage1.py — the Stage-1 probe (prereg A25) on one Modal H100.

One job, one GPU, one process — the whole probe end to end:
  1. pick 300 train-side clips from feats100h_shard0 (dev-split holdout excluded)
  2. baseline greedy decode at shipped dials (b4, thr .99, eos .90) -> per-clip errors
  3. build decode-matched lists (make_nbest: greedy + K=8 sampled, T=1.0)
  4. calibration probe on the init LoRA -> dshare/lenratio kills (baseline +/- 3 sigma)
  5. ARM A (license): train_mwer 1 epoch, lr 3e-7, tau 1 -> re-decode the 300
     -> paired sign test vs baseline. THIS is the go/kill signal.
  6. ARM B (diagnostic only, prereg'd): same from the same init at lr 3e-6
     -> re-decode -> reported, never a license.
All artifacts land on the rl-backup volume: pilot/{lists.jsonl, result.json,
metrics jsonls, arm checkpoints}. Pull before pausing anything.

Launch (detached; verify liveness ~10 min in):
  MODAL_PROFILE=calmhilo modal run --detach modal_apps/pilot_stage1.py
"""
import os
import pathlib
import sys

import modal

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

img = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.8.0", "transformers==4.52.3", "accelerate",
                 "huggingface_hub", "safetensors", "sentencepiece", "peft",
                 "numpy", "einops", "jiwer", "whisper_normalizer", "pyyaml")
    .add_local_python_source("qwen_sdar")
    .add_local_dir(str(pathlib.Path(__file__).resolve().parents[1] / "train"),
                   remote_path="/root/train")
)
app = modal.App("qwen-sdar-pilot-stage1")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=False)
bkp = modal.Volume.from_name("rl-backup-2026-09", create_if_missing=False)

N_CLIPS = 300
LR_A, LR_B = 3e-7, 3e-6          # A = replication license; B = diagnostic only
SEED = 7


@app.function(image=img, gpu="H100", timeout=8 * 3600,
              volumes={"/data": vol, "/bkp": bkp}, memory=65536)
def pilot():
    import json
    import random
    import subprocess

    import torch
    sys.path.insert(0, "/root/train")
    sys.path.insert(0, "/root")
    import jiwer
    from whisper_normalizer.english import EnglishTextNormalizer

    out_dir = "/bkp/pilot"
    os.makedirs(out_dir, exist_ok=True)
    nrm = EnglishTextNormalizer()

    # ---- 1. clip selection: first N non-holdout clips of shard 0 ----
    dev_ids = set(json.load(open("/data/dev_split_100h.json"))["dev_indices"])
    shard = torch.load("/data/feats100h_shard0.pt", weights_only=False,
                       map_location="cpu")
    picked = [c for c in shard if c["idx"] not in dev_ids][:N_CLIPS]
    assert len(picked) == N_CLIPS, f"only {len(picked)} clips available"
    feats = [{"features": c["features"].float(), "text": c["text"],
              "idx": c["idx"]} for c in picked]
    torch.save(feats, f"{out_dir}/pilot_feats.pt")
    del shard
    print(f"[pilot] {N_CLIPS} clips picked (holdout excluded), global idx "
          f"{feats[0]['idx']}..{feats[-1]['idx']}", flush=True)

    # ---- shared decode helper (shipped dials, greedy) ----
    from qwen_sdar.sdar import load_patched_sdar, SDAR_REPO, SDAR_REVISION, \
        MASK_ID, EOS_IDS
    from qwen_sdar.adapter import Adapter, measure_embedding_rms
    from lora_loss import prefix_of
    from batched_decode import batched_stair_decode
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict

    INIT_LORA = "/bkp/p100_champion_chain/interp50_v2.pt"
    ADAPTER = "/bkp/p100_champion_chain/p100_sft_avg.pt"

    def build_model(lora_path):
        model, tok = load_patched_sdar(device="cuda", dtype=torch.bfloat16,
                                       repo=SDAR_REPO, revision=SDAR_REVISION)
        model.requires_grad_(False)
        lc = torch.load(lora_path, weights_only=False, map_location="cpu")
        r = next(v.shape[0] for k, v in lc["lora"].items() if "lora_A" in k)
        rc = lc.get("run_config") or lc.get("objective") or {}
        model = get_peft_model(model, LoraConfig(
            r=r, lora_alpha=int(rc.get("lora_alpha", 2 * r)), lora_dropout=0.0,
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"]))
        inc = set_peft_model_state_dict(model, lc["lora"])
        assert not getattr(inc, "unexpected_keys", None)
        missing = [k for k in getattr(inc, "missing_keys", []) if "lora_" in k]
        assert not missing, f"LoRA misses {missing[:4]}"
        model.eval()
        return model, tok

    def decode_300(lora_path, label):
        model, tok = build_model(lora_path)
        embed = model.get_input_embeddings()
        nl_id = tok.encode("\n")[-1]
        mask_e = embed(torch.tensor([MASK_ID], device="cuda")).detach()
        st = torch.load(ADAPTER, weights_only=False, map_location="cuda")
        ad = Adapter(in_dim=1024, out_dim=model.config.hidden_size,
                     stride=st.get("adapter_stride", 1),
                     adapter_kind=st.get("adapter_kind", "conv"),
                     target_rms=measure_embedding_rms(embed.weight)
                     ).to("cuda").float()
        ad.load_state_dict(st["adapter"])
        ad.eval()

        def model_fn(x, am):
            return model(inputs_embeds=x, attention_mask=am).logits

        def embed_fn(ids):
            return embed(ids.to("cuda"))

        errs = []
        B = 16
        with torch.no_grad():
            for i0 in range(0, N_CLIPS, B):
                pres = [prefix_of(ad, feats[i]["features"], embed, nl_id,
                                  "cuda", bl=4)
                        for i in range(i0, min(i0 + B, N_CLIPS))]
                outs = batched_stair_decode(
                    model_fn, embed_fn, mask_e, pres, EOS_IDS,
                    token_budget=160, bl=4, steps=4, thr=0.99,
                    eos_thresh=0.90, temperature=0.0)
                for j, toks in enumerate(outs):
                    hyp = nrm(tok.decode(toks, skip_special_tokens=True).strip())
                    ref = nrm(feats[i0 + j]["text"])
                    if not hyp.strip():
                        errs.append(len(ref.split()))
                        continue
                    o = jiwer.process_words(ref, hyp)
                    errs.append(o.substitutions + o.deletions + o.insertions)
        tot_ref = sum(len(nrm(f["text"]).split()) for f in feats)
        wer = 100 * sum(errs) / tot_ref
        print(f"[pilot] {label}: {sum(errs)} errors / {tot_ref} words "
              f"= {wer:.3f} WER", flush=True)
        del model, ad
        torch.cuda.empty_cache()
        return errs, wer

    # ---- 2. baseline decode ----
    base_errs, base_wer = decode_300(INIT_LORA, "baseline")

    # ---- 3. lists via make_nbest (same machinery as training) ----
    lists_path = f"{out_dir}/pilot_lists.jsonl"
    if not os.path.exists(lists_path):
        rc = subprocess.run(
            [sys.executable, "/root/train/make_nbest.py",
             "--feats", f"{out_dir}/pilot_feats.pt",
             "--lora", INIT_LORA, "--adapter", ADAPTER,
             "--out", lists_path, "--K", "8", "--temperature", "1.0",
             "--seed", str(SEED)],
            capture_output=False)
        assert rc.returncode == 0, "make_nbest failed"
        bkp.commit()

    # ---- 4-6. calibrate, then the two arms ----
    import yaml

    def run_arm(tag, lr, calibrate=False, extra=None):
        cfg = {"train": {"tag": tag, "ckpt_dir": out_dir, "seed": SEED,
                         "lr_lora": lr, "epochs": 1, "bl": 32,
                         "init_lora": INIT_LORA, "adapter_ckpt": ADAPTER,
                         "probe_every": 100, "save_steps": 100,
                         "bl_probe": 4, "probe_steps": 4, "tau": 1.0},
               "data": {"feats": f"{out_dir}/pilot_feats.pt",
                        "nbest": lists_path}}
        if calibrate:
            cfg["train"]["calibrate"] = True
        if extra:
            cfg["train"].update(extra)
        cfg_path = f"{out_dir}/{tag}.yaml"
        yaml.safe_dump(cfg, open(cfg_path, "w"))
        p = subprocess.run([sys.executable, "/root/train/train_mwer.py",
                            "--config", cfg_path])
        return p.returncode

    rc0 = run_arm("pilot_cal", LR_A, calibrate=True)
    assert rc0 == 0, "calibration probe failed"
    cal = [json.loads(l) for l in open(f"{out_dir}/pilot_cal_metrics.jsonl")][-1]
    kills = {"dshare_kill": round(cal["dshare"] + 0.12, 3),
             "dcount_base": int(cal["D"]),
             "lenratio_kill": round(cal["len_ratio"] - 0.05, 3),
             "lenratio_hi_kill": round(cal["len_ratio"] + 0.05, 3)}
    print(f"[pilot] calibrated kills {kills} from {cal}", flush=True)
    bkp.commit()

    results = {"baseline": {"errs": base_errs, "wer": base_wer},
               "kills": kills, "n_clips": N_CLIPS,
               "init_lora": INIT_LORA, "adapter": ADAPTER}
    for tag, lr in (("pilot_armA", LR_A), ("pilot_armB", LR_B)):
        rc1 = run_arm(tag, lr, extra=kills)
        assert rc1 == 0, f"{tag} training failed (or hard-killed — check " \
                         f"{tag}_killed.pt and metrics)"
        bkp.commit()
        arm_errs, arm_wer = decode_300(f"{out_dir}/{tag}_cand1.pt", tag)
        better = sum(1 for b, a in zip(base_errs, arm_errs) if a < b)
        worse = sum(1 for b, a in zip(base_errs, arm_errs) if a > b)
        # exact one-sided binomial sign test on discordant clips
        from math import comb
        n_disc = better + worse
        p_sign = (sum(comb(n_disc, k) for k in range(better, n_disc + 1))
                  / 2 ** n_disc if n_disc else 1.0)
        results[tag] = {"lr": lr, "errs": arm_errs, "wer": arm_wer,
                        "better": better, "worse": worse,
                        "sign_p_one_sided": p_sign}
        print(f"[pilot] {tag}: WER {base_wer:.3f} -> {arm_wer:.3f}  "
              f"better {better} / worse {worse}  p={p_sign:.4f}", flush=True)
        json.dump(results, open(f"{out_dir}/pilot_result.json", "w"), indent=1)
        bkp.commit()

    lic = results["pilot_armA"]
    verdict = ("PASS" if lic["sign_p_one_sided"] < 0.05
               and lic["better"] > lic["worse"] else "FAIL")
    results["license_verdict"] = verdict
    json.dump(results, open(f"{out_dir}/pilot_result.json", "w"), indent=1)
    bkp.commit()
    print(f"[pilot] LICENSE (arm A, sign test): {verdict}", flush=True)
    return verdict


@app.local_entrypoint()
def main():
    print(pilot.remote())
