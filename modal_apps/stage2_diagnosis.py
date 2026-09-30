"""stage2_diagnosis.py — DEEPEST diagnosis of the Stage-2 generalization result.

The pre-registered winner (lr1e-5/tau2) FAILED the held-out floor gate
(+1.057 WER). This is DIAGNOSIS, not re-selection: the pre-registered winner
stands as failed. We map the full lr->generalization curve across ALL live
cells and decompose WHAT KIND of errors reward training adds, to answer:
does reward training overfit only at aggressive lr (gentle cell generalizes),
or degrade at all lr (pre-registered null)? Both are real findings.

For each live cell: decode dev-clean (identical deterministic path), paired
speaker-clustered bootstrap vs the SAME init baseline (floor + improves_a), AND
per-arm S/D/I decomposition (init vs cell) so we see if the damage is
deletions / insertions / substitutions — the winner survived the DELETION
detector yet degraded, so the mechanism is likely elsewhere.

Self-contained. Reuses existing dev_init_pairs.jsonl on the volume (init already
decoded). Champion-base + dev-spk gated before spend.

  MODAL_PROFILE=calmhilo modal run modal_apps/stage2_diagnosis.py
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
    .add_local_dir(str(pathlib.Path(__file__).resolve().parents[1] / "eval"),
                   remote_path="/root/eval")
)
app = modal.App("qwen-sdar-stage2-diag")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=False)
bkp = modal.Volume.from_name("rl-backup-2026-09", create_if_missing=False)

OUT = "/bkp/stage2"
INIT_LORA = "/bkp/p100_champion_chain/interp50_v2.pt"
ADAPTER = "/bkp/p100_champion_chain/p100_sft_avg.pt"
# all live cells (2 killed excluded): (tag, cand_final path, pairs out name)
CELLS = [
    ("winner_1e-5_tau2", f"{OUT}/s2_lr1e-05_tau2_cand_final.pt", "dev_winner_pairs.jsonl"),
    ("3e-6_tau2",        f"{OUT}/s2_lr3e-06_tau2_cand_final.pt", "dev_3e6t2_pairs.jsonl"),
    ("1e-6_tau1",        f"{OUT}/s2_lr1e-06_tau1_cand_final.pt", "dev_1e6t1_pairs.jsonl"),
    ("1e-6_tau2",        f"{OUT}/s2_lr1e-06_tau2_cand_final.pt", "dev_1e6t2_pairs.jsonl"),
]


def _build(lora_path):
    import torch
    sys.path.insert(0, "/root/train"); sys.path.insert(0, "/root")
    from qwen_sdar.sdar import load_patched_sdar, SDAR_REPO, SDAR_REVISION, \
        MASK_ID, EOS_IDS
    from qwen_sdar.adapter import Adapter, measure_embedding_rms
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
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
    assert not [k for k in getattr(inc, "missing_keys", []) if "lora_" in k]
    model.eval()
    st = torch.load(ADAPTER, weights_only=False, map_location="cuda")
    embed = model.get_input_embeddings()
    ad = Adapter(in_dim=1024, out_dim=model.config.hidden_size,
                 stride=st.get("adapter_stride", 1),
                 adapter_kind=st.get("adapter_kind", "conv"),
                 target_rms=measure_embedding_rms(embed.weight)).to("cuda").float()
    ad.load_state_dict(st["adapter"]); ad.eval()
    return model, tok, embed, ad, MASK_ID, EOS_IDS


@app.function(image=img, gpu="H100", timeout=4 * 3600,
              volumes={"/data": vol, "/bkp": bkp}, memory=65536)
def decode(lora_path: str, out_name: str):
    import json, torch
    sys.path.insert(0, "/root/train")
    from lora_loss import prefix_of
    from batched_decode import batched_stair_decode
    if os.path.exists(f"{OUT}/{out_name}"):
        return out_name + " (exists)"
    model, tok, embed, ad, MASK_ID, EOS_IDS = _build(lora_path)
    nl_id = tok.encode("\n")[-1]
    mask_e = embed(torch.tensor([MASK_ID], device="cuda")).detach()
    clips = torch.load("/data/dev_clean_feats.pt", weights_only=False,
                       map_location="cpu")
    n = len(clips); B = 16
    if not os.path.exists(f"{OUT}/dev_speakers.json"):
        json.dump([str(c.get("spk", "unk")) for c in clips],
                  open(f"{OUT}/dev_speakers.json", "w"))
    with open(f"{OUT}/{out_name}", "w") as f, torch.no_grad():
        for i0 in range(0, n, B):
            sl = list(range(i0, min(i0 + B, n)))
            pres = [prefix_of(ad, clips[i]["features"].float(), embed, nl_id,
                              "cuda", bl=4) for i in sl]
            outs = batched_stair_decode(
                lambda x, am: model(inputs_embeds=x, attention_mask=am).logits,
                lambda ids: embed(ids.to("cuda")), mask_e, pres, EOS_IDS,
                token_budget=160, bl=4, steps=4, thr=0.99, eos_thresh=0.90,
                temperature=0.0, deterministic_backend=True)
            for j, toks in enumerate(outs):
                f.write(json.dumps({"ref": clips[sl[j]]["text"],
                    "hyp": tok.decode(toks, skip_special_tokens=True).strip()}) + "\n")
            if i0 % 640 == 0:
                print(f"[dev] {out_name} {i0}/{n}", flush=True)
    bkp.commit()
    return out_name


@app.function(image=img, timeout=1800, volumes={"/bkp": bkp}, memory=32768)
def analyze():
    """Full lr->generalization curve + S/D/I decomposition + clustered bootstrap
    for every cell vs init."""
    import json, subprocess
    import jiwer
    from whisper_normalizer.english import EnglishTextNormalizer
    nrm = EnglishTextNormalizer()

    def sdi(path):
        S = D = I = N = 0
        for l in open(path):
            r = json.loads(l)
            o = jiwer.process_words([nrm(r["ref"])], [nrm(r["hyp"])])
            S += o.substitutions; D += o.deletions; I += o.insertions
            N += o.hits + o.substitutions + o.deletions
        return dict(S=S, D=D, I=I, N=N, wer=round(100*(S+D+I)/max(N, 1), 3))

    init = sdi(f"{OUT}/dev_init_pairs.jsonl")
    report = {"init": init, "cells": {}}
    names = {"winner_1e-5_tau2": "dev_winner_pairs.jsonl",
             "3e-6_tau2": "dev_3e6t2_pairs.jsonl",
             "1e-6_tau1": "dev_1e6t1_pairs.jsonl",
             "1e-6_tau2": "dev_1e6t2_pairs.jsonl"}
    for label, pf in names.items():
        p = f"{OUT}/{pf}"
        if not os.path.exists(p):
            continue
        cell = sdi(p)
        # clustered bootstrap vs init
        bs = subprocess.run(
            [sys.executable, "/root/eval/paired_bootstrap.py",
             f"{OUT}/dev_init_pairs.jsonl", p, "--floor", "0.15", "--improve",
             "--speakers", f"{OUT}/dev_speakers.json"],
            capture_output=True, text=True)
        gate = json.loads(bs.stdout) if bs.returncode == 0 else {"err": bs.stderr[-300:]}
        report["cells"][label] = {
            "sdi": cell,
            "d_wer_vs_init": round(cell["wer"] - init["wer"], 3),
            "d_S": cell["S"] - init["S"], "d_D": cell["D"] - init["D"],
            "d_I": cell["I"] - init["I"],
            "floor_gate": gate.get("floor_gate"),
            "improves_a": gate.get("improves_a"),
            "ci95": gate.get("ci95")}
    json.dump(report, open(f"{OUT}/diagnosis_report.json", "w"), indent=1)
    bkp.commit()
    return report


@app.local_entrypoint()
def main():
    import json
    # decode the 3 gentler cells (winner already decoded); reuse existing pairs
    args = [(c[1], c[2]) for c in CELLS if c[0] != "winner_1e-5_tau2"]
    for name in decode.starmap(args):
        print("[diag] decode done:", name)
    rep = analyze.remote()
    print("[diag] DIAGNOSIS REPORT:")
    print(json.dumps(rep, indent=1))
