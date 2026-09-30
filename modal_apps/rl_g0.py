"""rl_g0.py — G0 gate stage for the trajectory-RL campaign (rl_plan_v2 §3 S4).

Runs EVERY pre-pilot gate on the real champion, on the SAME box class the pilot will
use (H100), and emits one JSON report. No training. Gates:

  G0.sha   champion-base integrity (init/adapter shas verbatim from the B1 ruling).
  G0.merge fresh-r16 topology: champion r128 stack is MERGED into weights, a fresh
           r16 LoRA (B=0 => identity at init) goes on top. PARITY GATE: greedy decode
           N clips merged-vs-unmerged must be token-identical (bf16 merge drift would
           otherwise silently change the baseline policy).
  G0.roll  rollout-distribution calibration at frozen dials (T=1, G): forcefill==0
           (A2), group diversity (unique hyps/G), zero-variance frac, per-gate
           degenerate rates, branch mix, pass-0 commit share -- the numbers the D8/D10
           detectors are calibrated from. Plus measured rollout s/utt (C7).
  G0.replay traj_logprobs determinism (same shape+MATH twice => bitwise). NOTE: the
           decode-conf vs recomputed-logprob drift readout is DEFERRED (needs a
           _confs out-param on the decoder); harmless because pi_old is a shape-
           matched recompute -- decode-time probs never enter the ratio (F13).
  G0.alive one real train_step on a fresh r16: rl_gnorm > 0 given a reward-variant
           group (freeze-guard check on real hardware). Measured scorer
           s/utt (C7).

Cost of this app: ~10-20 min on one H100 (~$1-2). Report -> /bkp/rl_g0_report.json.

  MODAL_PROFILE=calmhilo modal run modal_apps/rl_g0.py
"""
import os
import pathlib
import sys

import modal

img = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.8.0", "transformers==4.52.3", "accelerate",
                 "huggingface_hub", "safetensors", "sentencepiece", "peft",
                 "numpy", "einops", "jiwer", "whisper_normalizer", "pyyaml")
    .add_local_python_source("qwen_sdar")
    .add_local_dir(str(pathlib.Path(__file__).resolve().parents[1] / "train"),
                   remote_path="/root/train")
    .add_local_dir(str(pathlib.Path(__file__).resolve().parents[1] / "rl"),
                   remote_path="/root/rl")
)
app = modal.App("qwen-sdar-rl-g0")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=False)
bkp = modal.Volume.from_name("rl-backup-2026-09", create_if_missing=False)

INIT_LORA = "/bkp/p100_champion_chain/interp50_v2.pt"
ADAPTER = "/bkp/p100_champion_chain/p100_sft_avg.pt"
INIT_SHA, ADAPTER_SHA = "52493967f7524e5a", "26e032f3dbe62a4a"
N_CLIPS = 12          # calibration clips (dev-clean; mechanics only, not selection)
RL_CFG = dict(bl=4, steps=4, token_budget=160, thr=0.99, eos_thresh=0.90,
              temperature=1.0, G=16, lr=1e-6, lambda_ce=0.01, accum_steps=1,
              seed=7, sub_kill_guard=5, sub_kill_ratio=1.5,
              probe_every=200, pass0_warn_frac=0.95, deterministic_backend=True,
              chunk_rows=16,      # D9: G0 measured the full-graph scorer OOM (60GB
                                  # of vocab logits); chunked immediate-backward,
                                  # equivalence unit-tested vs the full graph
              init_sha=INIT_SHA, adapter_sha=ADAPTER_SHA)


def _sha16(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()[:16]


def _build_champion():
    """Frozen base + champion adapter + champion r128 LoRA (UNMERGED, peft)."""
    import torch
    sys.path.insert(0, "/root/rl"); sys.path.insert(0, "/root/train"); sys.path.insert(0, "/root")
    from qwen_sdar.sdar import load_patched_sdar, SDAR_REPO, SDAR_REVISION, \
        MASK_ID, EOS_IDS
    from qwen_sdar.adapter import Adapter, measure_embedding_rms
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    model, tok = load_patched_sdar(device="cuda", dtype=torch.bfloat16,
                                   repo=SDAR_REPO, revision=SDAR_REVISION)
    model.requires_grad_(False)
    lc = torch.load(INIT_LORA, weights_only=False, map_location="cpu")
    r = next(v.shape[0] for k, v in lc["lora"].items() if "lora_A" in k)
    # structural gate (review F1): the champion is r128/392 tensors; and keep the
    # objective fallback the working references use -- dropping it silently builds a
    # DIFFERENT champion (wrong alpha) that no downstream gate can notice.
    assert r == 128 and len(lc["lora"]) == 392, \
        f"champion LoRA structure wrong: r={r}, tensors={len(lc['lora'])}"
    rc = lc.get("run_config") or lc.get("objective") or {}
    model = get_peft_model(model, LoraConfig(
        r=r, lora_alpha=int(rc.get("lora_alpha", 2 * r)), lora_dropout=0.0,
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"]))
    inc = set_peft_model_state_dict(model, lc["lora"])
    assert not getattr(inc, "unexpected_keys", None)
    assert not [k for k in getattr(inc, "missing_keys", []) if "lora_" in k]
    model.eval()
    st = torch.load(ADAPTER, weights_only=False, map_location="cuda")
    embed = model.get_input_embeddings()
    ad = Adapter(in_dim=1024, out_dim=model.config.hidden_size,
                 stride=st.get("adapter_stride", 1),
                 adapter_kind=st.get("adapter_kind", "conv"),
                 target_rms=measure_embedding_rms(embed.weight)).to("cuda").float()
    ad.load_state_dict(st["adapter"]); ad.eval()
    ad.requires_grad_(False)    # FROZEN per contract; also required for the chunked
                                # backward (a grad-carrying prefix graph would be
                                # freed by chunk 1 and crash chunk 2 -- G0 finding)
    return model, tok, embed, ad, MASK_ID, EOS_IDS


def _closures(model, tok, embed, MASK_ID):
    import torch
    from whisper_normalizer.english import EnglishTextNormalizer
    nrm_o = EnglishTextNormalizer()
    mask_e = embed(torch.tensor([MASK_ID], device="cuda")).detach()
    # bf16 logits, NOT floated (sampler commit decisions must
    # run in model dtype; scorers .float() themselves)
    model_fn = lambda x, am: model(inputs_embeds=x, attention_mask=am).logits
    embed_fn = lambda ids: embed(ids.to("cuda"))
    detok = lambda toks: tok.decode(toks, skip_special_tokens=True).strip()
    return dict(model_fn=model_fn, embed_fn=embed_fn, mask_e_row=mask_e,
                detok=detok, nrm=lambda s: nrm_o(s))


@app.function(image=img, gpu="H100", timeout=7200,
              volumes={"/data": vol, "/bkp": bkp}, memory=65536)
def g0():
    import json, time, torch
    sys.path.insert(0, "/root/rl"); sys.path.insert(0, "/root/train")
    from lora_loss import prefix_of
    from traj_train import (check_config, rollout_group, train_step)
    from traj_logprob import traj_logprobs
    from batched_decode import batched_stair_decode
    report = {}

    def _flush(rep):
        """Review F6: measurements survive any later gate failure."""
        json.dump(rep, open("/bkp/rl_g0_report.json", "w"), indent=1)
        bkp.commit()

    # ---- G0.sha ----
    isha, asha = _sha16(INIT_LORA), _sha16(ADAPTER)
    assert isha == INIT_SHA and asha == ADAPTER_SHA, f"sha gate: {isha}/{asha}"
    report["sha"] = {"init": isha, "adapter": asha, "ok": True}

    model, tok, embed, ad, MASK_ID, EOS_IDS = _build_champion()
    c = _closures(model, tok, embed, MASK_ID)
    c["eos_ids"] = EOS_IDS
    cfg = check_config(RL_CFG)
    nl_id = tok.encode("\n")[-1]
    clips = torch.load("/data/dev_clean_feats.pt", weights_only=False,
                       map_location="cpu")[:N_CLIPS]
    pres = [prefix_of(ad, cl["features"].float(), embed, nl_id, "cuda", bl=4)
            for cl in clips]

    # greedy reference decodes (unmerged champion) for the merge-parity gate
    def greedy(mfn):
        with torch.no_grad():
            return batched_stair_decode(
                mfn, c["embed_fn"], c["mask_e_row"], pres, EOS_IDS,
                token_budget=160, bl=4, steps=4, thr=0.99, eos_thresh=0.90,
                temperature=0.0, deterministic_backend=True)
    ref_decodes = greedy(c["model_fn"])

    # ---- G0.merge: fold r128, add fresh r16 (B=0 => identity), parity-check ----
    from peft import LoraConfig, get_peft_model
    merged = model.merge_and_unload()
    merged.requires_grad_(False)
    rl_model = get_peft_model(merged, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"]))
    rl_model.eval()
    embed2 = rl_model.get_input_embeddings()
    c2 = _closures(rl_model, tok, embed2, MASK_ID)
    c2["eos_ids"] = EOS_IDS
    merged_decodes = greedy(c2["model_fn"])
    n_mismatch = sum(1 for a, b in zip(ref_decodes, merged_decodes) if a != b)
    report["merge_parity"] = {"clips": N_CLIPS, "mismatch": n_mismatch,
                              "ok": n_mismatch == 0}
    _flush(report)
    assert n_mismatch == 0, f"merge parity FAILED on {n_mismatch}/{N_CLIPS} clips"

    # ---- G0.roll: rollout calibration + timing ----
    gen = torch.Generator(device="cuda").manual_seed(cfg["seed"])
    roll_stats, t_roll = [], 0.0
    sel = None                                     # (i, ro) of a NON-zero-var group
    brmix_all, n_empty_all = {}, 0
    for i, cl in enumerate(clips):
        ref_nrm = c2["nrm"](cl["text"])
        t0 = time.time()
        ro, st = rollout_group(c2["model_fn"], c2["embed_fn"], c2["mask_e_row"],
                               pres[i], EOS_IDS, cfg, gen, c2["detok"], c2["nrm"],
                               ref_nrm)
        t_roll += time.time() - t0
        uniq = len(set(tuple(r["toks"]) for r in ro))
        rewards = [r["reward"] for r in ro]
        zv = max(rewards) == min(rewards)
        if not zv and sel is None and any(r["toks"] for r in ro):
            sel = (i, ro)                          # review F2/F5: explicit binding
        for b, n in st["branch_mix"].items():
            brmix_all[b] = brmix_all.get(b, 0) + n
        n_empty_all += st["n_empty"]
        roll_stats.append({
            "uniq_frac": uniq / cfg["G"],
            "degen_frac": st["n_degenerate"] / cfg["G"],
            "zero_var": zv,
            "pass0": (st["commit_pass_hist"].get(0, 0) /
                      max(sum(st["commit_pass_hist"].values()), 1))})
    agg = lambda k: sum(s[k] for s in roll_stats) / len(roll_stats)
    report["rollout"] = {
        "clips": N_CLIPS, "G": cfg["G"],
        "uniq_frac_mean": round(agg("uniq_frac"), 3),
        "degen_frac_mean": round(agg("degen_frac"), 3),
        "zero_var_frac": sum(s["zero_var"] for s in roll_stats) / len(roll_stats),
        "pass0_mean": round(agg("pass0"), 3),
        "branch_mix": brmix_all, "n_empty_total": n_empty_all,   # review F4 (D8 cal)
        "rollout_s_per_utt": round(t_roll / N_CLIPS, 2)}
    _flush(report)
    assert sel is not None, \
        "ALL calibration groups zero-variance/empty -- G/temperature yield no reward " \
        "signal on the real model; pilot would be dead (review F2)"
    i_sel, ro_sel = sel

    # ---- G0.replay: determinism (on the SELECTED clip, explicitly bound) ----
    ro0 = next(r for r in ro_sel if r["toks"])
    kw = dict(bl=4, tail_toks=ro0["tail_toks"], tail_passes=ro0["tail_passes"],
              deterministic_backend=True)
    with torch.no_grad():
        lp_a = traj_logprobs(c2["model_fn"], c2["embed_fn"], c2["mask_e_row"],
                             pres[i_sel], ro0["toks"], ro0["passes"], **kw)
        lp_b = traj_logprobs(c2["model_fn"], c2["embed_fn"], c2["mask_e_row"],
                             pres[i_sel], ro0["toks"], ro0["passes"], **kw)
    report["replay"] = {"bitwise": bool(torch.equal(lp_a, lp_b)),
                        "lp_mean": round(float(lp_a.mean()), 4)}
    _flush(report)
    assert report["replay"]["bitwise"], "traj replay not deterministic under MATH"

    # ---- G0.alive: one real train_step on the fresh r16, NON-zero-var group ----
    params = [p for p in rl_model.parameters() if p.requires_grad]
    ref_ids = tok.encode(clips[i_sel]["text"]) + [EOS_IDS[0]]
    t0 = time.time()
    info = train_step(c2["model_fn"], c2["embed_fn"], c2["mask_e_row"],
                      pres[i_sel], ref_ids, ro_sel, cfg, params, EOS_IDS)
    t_score = time.time() - t0
    report["alive"] = {"rl_gnorm": info["rl_gnorm"],
                       "n_scored": info.get("n_scored", 0),
                       "scorer_s_per_utt": round(t_score, 2)}
    _flush(report)
    # review F2: HARD assert -- the group was selected reward-variant, so a zero
    # gradient here is a dead objective on real hardware, full stop.
    assert info["rl_gnorm"] > 0, \
        f"RL term produced ZERO gradient on a reward-variant group: {info}"
    report["cost_inputs"] = {
        "rollout_s_per_utt": report["rollout"]["rollout_s_per_utt"],
        "scorer_s_per_utt": report["alive"]["scorer_s_per_utt"],
        "note": "feed into rl/rl_cost_model.py --measured-*; MEASURED ON DEV "
                "CLIPS -- pilot cost calibration must re-time on train-length clips"}
    report["all_gates"] = "PASS"
    _flush(report)
    return report


@app.local_entrypoint()
def main():
    import json
    print("[g0] REPORT:")
    print(json.dumps(g0.remote(), indent=1))
