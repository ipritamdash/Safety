"""stage2_finish.py — the Stage-2 verdict, run on a LIVE workspace after the
grid cells' home workspace (nisuhani567) was disabled mid-campaign.

SELF-CONTAINED (does NOT import stage2_grid — modal_apps isn't an importable
package inside the container). The winner is ALREADY determined by the frozen
rule (min final.sel_tau1_recent over the 4 live cells; 2 were detector-killed):
s2_lr1e-05_tau2, verified off the six result.json. This does ONLY the held-out
verdict: decode INIT and WINNER on full dev-clean via the identical deterministic
path, emit the speaker list, run the speaker-clustered paired bootstrap with the
0.15 floor AND the improvement readout.

Spend-gated (review 2026-09-05): asserts calmhilo's base IS the champion
(sha 52493967 / 26e032f3), the winner ckpt is the right cell (tau=2, lr=1e-5),
and dev-clean carries speaker labels — all BEFORE any GPU decode.

  MODAL_PROFILE=calmhilo modal run modal_apps/stage2_finish.py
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
app = modal.App("qwen-sdar-stage2-finish")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=False)
bkp = modal.Volume.from_name("rl-backup-2026-09", create_if_missing=False)

OUT = "/bkp/stage2"
INIT_LORA = "/bkp/p100_champion_chain/interp50_v2.pt"
ADAPTER = "/bkp/p100_champion_chain/p100_sft_avg.pt"
WINNER = f"{OUT}/s2_lr1e-05_tau2_cand_final.pt"


def _sha16(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()[:16]


def _build(lora_path):
    """Frozen SDAR base + champion adapter + the given LoRA; decode closures."""
    import torch
    sys.path.insert(0, "/root/train")
    sys.path.insert(0, "/root")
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
    ad.load_state_dict(st["adapter"])
    ad.eval()
    return model, tok, embed, ad, MASK_ID, EOS_IDS


@app.function(image=img, timeout=900, volumes={"/bkp": bkp}, memory=32768)
def verify_winner():
    import torch
    isha, asha = _sha16(INIT_LORA), _sha16(ADAPTER)
    assert isha == "52493967f7524e5a", f"calmhilo INIT_LORA sha {isha} != champion"
    assert asha == "26e032f3dbe62a4a", f"calmhilo ADAPTER sha {asha} != champion"
    d = torch.load(WINNER, weights_only=False, map_location="cpu")
    r = next(v.shape[0] for k, v in d["lora"].items() if "lora_A" in k)
    rc = d.get("run_config", {})
    tau, lr = rc.get("tau"), rc.get("lr_lora")
    ok = (r == 128 and len(d["lora"]) == 392
          and float(tau) == 2.0 and abs(float(lr) - 1e-5) < 1e-12)
    return {"tensors": len(d["lora"]), "rank": r, "tau": tau, "lr": lr,
            "init_sha": isha, "adapter_sha": asha, "ok": ok}


@app.function(image=img, timeout=600, volumes={"/data": vol}, memory=32768)
def verify_dev_spk():
    import torch
    import collections
    d = torch.load("/data/dev_clean_feats.pt", weights_only=False,
                   map_location="cpu")
    spk = [str(c.get("spk", "unk")) for c in d]
    c = collections.Counter(spk)
    n_real = len([k for k in c if k != "unk"])
    return {"clips": len(spk), "distinct_speakers": n_real,
            "unk": c.get("unk", 0), "ok": c.get("unk", 0) == 0 and n_real >= 5}


@app.function(image=img, gpu="H100", timeout=4 * 3600,
              volumes={"/data": vol, "/bkp": bkp}, memory=65536)
def dev_decode(lora_path: str, out_name: str):
    import json
    import torch
    sys.path.insert(0, "/root/train")
    from lora_loss import prefix_of
    from batched_decode import batched_stair_decode
    model, tok, embed, ad, MASK_ID, EOS_IDS = _build(lora_path)
    nl_id = tok.encode("\n")[-1]
    mask_e = embed(torch.tensor([MASK_ID], device="cuda")).detach()
    clips = torch.load("/data/dev_clean_feats.pt", weights_only=False,
                       map_location="cpu")
    n = len(clips)
    B = 16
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


@app.function(image=img, timeout=1200, volumes={"/bkp": bkp}, memory=32768)
def floor_gate():
    import subprocess
    import json as _j
    cmd = [sys.executable, "/root/eval/paired_bootstrap.py",
           f"{OUT}/dev_init_pairs.jsonl", f"{OUT}/dev_winner_pairs.jsonl",
           "--floor", "0.15", "--improve"]
    spk = f"{OUT}/dev_speakers.json"
    if os.path.exists(spk):
        cmd += ["--speakers", spk]
    out = subprocess.run(cmd, capture_output=True, text=True)
    assert out.returncode == 0, f"bootstrap failed: {out.stderr[-800:]}"
    res = _j.loads(out.stdout)
    _j.dump(res, open(f"{OUT}/floor_gate_verdict.json", "w"), indent=1)
    bkp.commit()
    return res


@app.local_entrypoint()
def main():
    import json
    v = verify_winner.remote()
    assert v["ok"], f"winner ckpt / base-sha check FAILED: {v}"
    print("[finish] winner + champion-base verified:", json.dumps(v))
    sp = verify_dev_spk.remote()
    assert sp["ok"], f"dev-clean speaker labels bad: {sp}"
    print("[finish] dev speakers ok:", json.dumps(sp))
    for name in dev_decode.starmap([(INIT_LORA, "dev_init_pairs.jsonl"),
                                    (WINNER, "dev_winner_pairs.jsonl")]):
        print("[finish] dev decode done:", name)
    verdict = floor_gate.remote()
    print("[finish] VERDICT:", json.dumps(verdict, indent=1))
