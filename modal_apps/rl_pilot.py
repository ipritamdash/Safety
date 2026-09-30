"""rl_pilot.py — the FIRST RL TRAINING of the diffusion-ASR champion (rl_plan_v2 S5).

KILL-ONLY pilot: it can veto the method, never crown it. Trains the fresh r16 LoRA on
the Stage-2 train-clean feature set (4,000 clips, sha-verified provenance, reused — no
new extraction) with the frozen-contract objective (TraceRL-shaped REINFORCE + LOO on
trajectory log-probs, D9 chunked backward, reward = -edits/Nref clamped, T=1.0, G=16).
Owner rulings recorded: no-subsets exemption granted for TRAINING data only; dev-clean
baseline decode reused from Stage-2 (same box/stack; G0 proved the start policy
token-identical), so NO dev decode here — the single G2 decode is a separate decision
after this run's detectors are inspected.

Live detectors (post-review, all wired): sub-rise kill on the TRAIN probe AND on the
HELD-OUT dev probe (P1.5 — held-out drift is the guarded failure; both kills are
count-guarded and raised inside run_training's try so kill-saves-state-first holds);
alive-guard; zero-var/degenerate/empty fractions; pass-0 drift warnings; KL-to-champion
(k3 on a greedy probe trajectory, every probe — review P0.2). Periodic CHECKPOINT +
volume commit at every probe (review P0.4); kill/crash state committed via
try/finally (review P0.3). Prefixes stored on CPU, moved per step (review P2.8).
Model kept in eval() — the exact mode G0 verified token-identity and gradient-
aliveness in (review P1.7; all dropouts are 0, gradients flow fine in eval).

Cost: ~2.5-3.5 H100-hrs (~$12-16) at G0-measured speed (4k clips x ~2.6 s scored).
Ckpts+report -> /bkp/rl_pilot/.

  MODAL_PROFILE=calmhilo modal run --detach modal_apps/rl_pilot.py
"""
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
app = modal.App("qwen-sdar-rl-pilot")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=False)
bkp = modal.Volume.from_name("rl-backup-2026-09", create_if_missing=False)

INIT_LORA = "/bkp/p100_champion_chain/interp50_v2.pt"
ADAPTER = "/bkp/p100_champion_chain/p100_sft_avg.pt"
INIT_SHA, ADAPTER_SHA = "52493967f7524e5a", "26e032f3dbe62a4a"
FEATS = "/bkp/stage2/stage2_feats.pt"          # sha-verified Stage-2 train features
OUT = "/bkp/rl_pilot"
PROBE_N = 32
# AMENDMENT 3 (final review, validated): lr 1e-6 -> 1e-5. A cold r16/B=0 LoRA at
# 1e-6 x ~1k effective updates leaves B ~1e-3 (sub-noise vs the 0.17-WER probe
# floor); warm-start 1e-6 evidence does not transfer to cold-start.
# grad_clip=1.0 rides along as insurance for the 10x.
RL_CFG = dict(bl=4, steps=4, token_budget=160, thr=0.99, eos_thresh=0.90,
              temperature=1.0, G=16, lr=1e-5, lambda_ce=0.01, accum_steps=1,
              seed=7, sub_kill_guard=5, sub_kill_ratio=1.5,
              probe_every=200, pass0_warn_frac=0.95, deterministic_backend=True,
              chunk_rows=16, max_steps=0, grad_clip=1.0,
              init_sha=INIT_SHA, adapter_sha=ADAPTER_SHA)


def _sha16(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()[:16]


def _build_rl_model():
    """Champion (sha+structure gated) -> merge r128 -> fresh r16 (identity). The
    exact flow G0 verified token-identical + gradient-alive, in eval() mode."""
    import torch
    sys.path.insert(0, "/root/rl"); sys.path.insert(0, "/root/train"); sys.path.insert(0, "/root")
    from qwen_sdar.sdar import load_patched_sdar, SDAR_REPO, SDAR_REVISION, \
        MASK_ID, EOS_IDS
    from qwen_sdar.adapter import Adapter, measure_embedding_rms
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    assert _sha16(INIT_LORA) == INIT_SHA and _sha16(ADAPTER) == ADAPTER_SHA
    model, tok = load_patched_sdar(device="cuda", dtype=torch.bfloat16,
                                   repo=SDAR_REPO, revision=SDAR_REVISION)
    model.requires_grad_(False)
    lc = torch.load(INIT_LORA, weights_only=False, map_location="cpu")
    r = next(v.shape[0] for k, v in lc["lora"].items() if "lora_A" in k)
    assert r == 128 and len(lc["lora"]) == 392
    rc = lc.get("run_config") or lc.get("objective") or {}
    model = get_peft_model(model, LoraConfig(
        r=r, lora_alpha=int(rc.get("lora_alpha", 2 * r)), lora_dropout=0.0,
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"]))
    inc = set_peft_model_state_dict(model, lc["lora"])
    assert not getattr(inc, "unexpected_keys", None)
    assert not [k for k in getattr(inc, "missing_keys", []) if "lora_" in k]
    torch.manual_seed(7)        # seed LoRA-A kaiming init (review §3)
    merged = model.merge_and_unload()
    merged.requires_grad_(False)
    rl_model = get_peft_model(merged, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"]))
    rl_model.eval()                             # G0-verified mode (review P1.7)
    st = torch.load(ADAPTER, weights_only=False, map_location="cuda")
    embed = rl_model.get_input_embeddings()
    ad = Adapter(in_dim=1024, out_dim=rl_model.config.hidden_size,
                 stride=st.get("adapter_stride", 1),
                 adapter_kind=st.get("adapter_kind", "conv"),
                 target_rms=measure_embedding_rms(embed.weight)).to("cuda").float()
    ad.load_state_dict(st["adapter"]); ad.eval()
    ad.requires_grad_(False)                    # frozen per contract (G0 finding)
    return rl_model, tok, embed, ad, MASK_ID, EOS_IDS


@app.function(image=img, gpu="H100", timeout=8 * 3600,
              volumes={"/data": vol, "/bkp": bkp}, memory=65536)
def pilot():
    import json, os, time, torch
    sys.path.insert(0, "/root/rl"); sys.path.insert(0, "/root/train")
    from whisper_normalizer.english import EnglishTextNormalizer
    import jiwer
    from lora_loss import prefix_of
    from batched_decode import batched_stair_decode
    from traj_train import (check_config, run_training, Monitors, kl_to_ref,
                            save_state, load_state, sub_rise_kill, rollout_group)
    os.makedirs(OUT, exist_ok=True)
    cfg = check_config(RL_CFG)
    rl_model, tok, embed, ad, MASK_ID, EOS_IDS = _build_rl_model()
    nrm_o = EnglishTextNormalizer()
    mask_e = embed(torch.tensor([MASK_ID], device="cuda")).detach()
    model_fn = lambda x, am: rl_model(inputs_embeds=x, attention_mask=am).logits
    embed_fn = lambda ids: embed(ids.to("cuda"))
    detok = lambda toks: tok.decode(toks, skip_special_tokens=True).strip()
    closures = dict(model_fn=model_fn, embed_fn=embed_fn, mask_e_row=mask_e,
                    detok=detok, nrm=lambda s: nrm_o(s), eos_ids=EOS_IDS,
                    prep_prefix=lambda p: p.to("cuda", non_blocking=True))
    nl_id = tok.encode("\n")[-1]

    # ---- data: Stage-2 train features (provenance stamped) + dev probe shard ----
    feats_sha = _sha16(FEATS)
    clips = torch.load(FEATS, weights_only=False, map_location="cpu")
    dev = torch.load("/data/dev_clean_feats.pt", weights_only=False,
                     map_location="cpu")[:PROBE_N]
    print(f"[pilot] train clips {len(clips)} (feats {feats_sha}), "
          f"dev probe {len(dev)}", flush=True)

    def mk_prefix(cl, dev_out=None):
        p = prefix_of(ad, cl["features"].float(), embed, nl_id, "cuda", bl=4)
        return p if dev_out == "cuda" else p.cpu()      # CPU-stored (review P2.8)

    data, skipped = [], 0
    for cl in clips:
        ref_nrm = nrm_o(cl["text"])
        if not ref_nrm.split():
            skipped += 1
            continue                            # D4: Nref>=1 filtered at data prep
        data.append(dict(prefix=mk_prefix(cl), ref_nrm=ref_nrm,
                         ref_raw=cl["text"],    # review P0.1: refs travel WITH items
                         ref_ids=tok.encode(cl["text"]) + [EOS_IDS[0]]))
    dev_pre = [mk_prefix(cl, dev_out="cuda") for cl in dev]
    print(f"[pilot] data ready: {len(data)} items ({skipped} Nref=0 skipped)",
          flush=True)

    # ---- probes: greedy decode shards; step-0 = baselines ----
    def _greedy(pres):
        with torch.no_grad():
            return batched_stair_decode(
                model_fn, embed_fn, mask_e, pres, EOS_IDS, token_budget=160, bl=4,
                steps=4, thr=0.99, eos_thresh=0.90, temperature=0.0,
                deterministic_backend=True)

    from traj_grpo import sdi_counts   # SINGLE counting path shared with the
                                       # reward (pinned: cannot diverge)

    def _sdi(refs, hyps):
        S = D = I = N = 0
        for r, h in zip(refs, hyps):
            rn, hn = nrm_o(r), nrm_o(h)
            if not rn.split():
                continue
            s_, d_, i_, n_ = sdi_counts(rn, hn)
            S += s_; D += d_; I += i_; N += n_
        return S, D, I, N

    train_probe = data[:PROBE_N]                # aligned by construction (P0.1)
    tp_refs = [d["ref_raw"] for d in train_probe]
    dev_refs = [cl["text"] for cl in dev]

    def probe_decode():
        tp_pres = [d["prefix"].to("cuda") for d in train_probe]
        tS, tD, tI, tN = _sdi(tp_refs, [detok(t) for t in _greedy(tp_pres)])
        dS, dD, dI, dN = _sdi(dev_refs, [detok(t) for t in _greedy(dev_pre)])
        return {"train": {"S": tS, "D": tD, "I": tI, "N": tN,
                          "wer": round(100 * (tS + tD + tI) / max(tN, 1), 3)},
                "dev": {"S": dS, "D": dD, "I": dI, "N": dN,
                        "wer": round(100 * (dS + dD + dI) / max(dN, 1), 3)}}

    # RESUME support (infra death, e.g. client network blip): baselines must stay
    # the ORIGINAL step-0 ones -- re-measuring on a moved policy would corrupt the
    # kill semantics. Reuse them from the committed log when present.
    prior_log = None
    if os.path.exists(f"{OUT}/pilot_log.json"):
        prior_log = json.load(open(f"{OUT}/pilot_log.json"))
    if prior_log:
        base = prior_log["base"]
        probe_log = prior_log["probes"]
        kl_log = prior_log.get("kl", [])
        print(f"[pilot] RESUME: baselines + {len(probe_log)} probes reloaded",
              flush=True)
    else:
        base = probe_decode()
        print(f"[pilot] step-0 probes: {json.dumps(base)}", flush=True)
        probe_log = [{"step": 0, **base}]
        kl_log = []

    params = [p for p in rl_model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0.0)
    gen = torch.Generator(device="cuda").manual_seed(cfg["seed"])
    mon = Monitors(cfg)
    start_cursor = 0
    if os.path.exists(f"{OUT}/pilot_state.pt"):
        st = load_state(f"{OUT}/pilot_state.pt", gen=gen)
        pv = st["provenance"]
        if not pv["killed"] and 0 < st["cursor"] < len(data):
            for p, (_, t) in zip(params, sorted(st["params"].items())):
                p.data.copy_(t.to(p.device, p.dtype))
            opt.load_state_dict(st["opt"])
            start_cursor = st["cursor"]
            print(f"[pilot] RESUME from cursor {start_cursor} "
                  f"(step {pv['step']}, killed={pv['killed']})", flush=True)
        else:
            print(f"[pilot] state exists but not resumable: {pv.get('reason','')[:100]}",
                  flush=True)

    def ref_model_fn(x, am):                    # step-0 policy == champion (D12)
        with rl_model.disable_adapter():
            return rl_model(inputs_embeds=x, attention_mask=am).logits

    def probe_fn(step):
        pr = probe_decode()
        probe_log.append({"step": step, **pr})
        # D12 KL monitor: k3 on a fresh SAMPLED (T=1) trajectory of the
        # first train-probe clip -- policy drift vs the frozen champion.
        try:
            g2 = torch.Generator(device="cuda").manual_seed(cfg["seed"] + step)
            kro, _ = rollout_group(model_fn, embed_fn, mask_e,
                                   train_probe[0]["prefix"].to("cuda"), EOS_IDS,
                                   cfg, g2, detok, closures["nrm"],
                                   train_probe[0]["ref_nrm"])
            k0 = next(r for r in kro if r["toks"])
            kl = kl_to_ref(model_fn, ref_model_fn, embed_fn, mask_e,
                           train_probe[0]["prefix"].to("cuda"), k0, cfg)
            kl_log.append({"step": step, "k3": round(kl, 6)})
        except StopIteration:
            kl_log.append({"step": step, "k3": None})
        # periodic checkpoint + commit (review P0.4): survive preemption/crash
        save_state(f"{OUT}/pilot_state.pt",
                   {i: p.detach().clone() for i, p in enumerate(params)},
                   opt.state_dict(), cfg, step, mon, gen=gen,
                   cursor=start_cursor + step)   # TRUE data cursor, not step count
                                                 # (step restarts at 0 on resume)
        json.dump({"base": base, "probes": probe_log, "kl": kl_log,
                   "summary": mon.summary(), "feats_sha": feats_sha},
                  open(f"{OUT}/pilot_log.json", "w"), indent=1)
        bkp.commit()
        warns = mon.drift_warnings()
        print(f"[pilot] step {step}: probe {json.dumps(pr)} kl={kl_log[-1]} "
              f"summary {json.dumps(mon.summary())} warns={warns}", flush=True)
        # HELD-OUT sub-rise kill (P1.5 -- held-out substitution drift, gated):
        if step >= 400:
            mon.assert_alive()          # mechanical G1 gate (review §5)
        kd, _ = sub_rise_kill(base["dev"]["S"], pr["dev"]["S"],
                              cfg["sub_kill_guard"], cfg["sub_kill_ratio"])
        assert not kd, \
            f"HELD-OUT SUB-RISE KILL: dev subs {pr['dev']['S']} vs base " \
            f"{base['dev']['S']}"
        return (base["train"]["S"], pr["train"]["S"])   # train-side kill inputs

    t0 = time.time()
    try:
        mon = run_training(closures, data, cfg, params, opt,
                           f"{OUT}/pilot_state.pt", gen, monitors=mon,
                           probe_fn=probe_fn, start_cursor=start_cursor)
    finally:
        bkp.commit()                            # review P0.3: kill state COMMITTED
    wall = time.time() - t0

    final = probe_decode()
    probe_log.append({"step": mon.n, **final, "final": True})
    report = {"base": base, "final": final, "probes": probe_log,
              "summary": mon.summary(), "wall_s": round(wall, 1),
              "s_per_utt": round(wall / max(mon.n, 1), 2),
              "feats_sha": feats_sha, "n_data": len(data),
              "reward_curve": mon.rewards, "kl": kl_log}
    json.dump(report, open(f"{OUT}/pilot_report.json", "w"), indent=1)
    bkp.commit()
    return {k: report[k] for k in ("base", "final", "summary", "wall_s",
                                   "s_per_utt", "n_data")}


@app.local_entrypoint()
def main():
    import json
    print("[pilot] RESULT:")
    print(json.dumps(pilot.remote(), indent=1))
