"""rl_g2.py — the single held-out verdict decode for the RL pilot (rl_plan_v2 S5/A5).

Decodes FULL dev-clean (2,703 clips) twice on ONE box (strict same-box pairing, both
arms this GPU, this image, MATH-pinned): (a) the frozen champion (merged r128 + zero
r16 = G0-proven token-identical baseline), (b) the pilot's final trained r16. Then the
speaker-clustered paired bootstrap (--floor 0.15 --improve), S/D/I decomposition, and
the A5 minimum-detectable-effect statement in the report.

Config-budget note: this is ONE held-out read of the single pre-registered candidate
(the end-of-run checkpoint). No checkpoint shopping.

  MODAL_PROFILE=gpthigpt modal deploy modal_apps/rl_g2.py && spawn g2
"""
import pathlib
import sys

import modal

img = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.8.0", "transformers==4.52.3", "accelerate",
                 "huggingface_hub", "safetensors", "sentencepiece", "peft",
                 "numpy", "einops", "jiwer", "whisper_normalizer", "pyyaml", "scipy")
    .add_local_python_source("qwen_sdar")
    .add_local_dir(str(pathlib.Path(__file__).resolve().parents[1] / "train"),
                   remote_path="/root/train")
    .add_local_dir(str(pathlib.Path(__file__).resolve().parents[1] / "rl"),
                   remote_path="/root/rl")
    .add_local_dir(str(pathlib.Path(__file__).resolve().parents[1] / "eval"),
                   remote_path="/root/eval")
)
app = modal.App("qwen-sdar-rl-g2")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=False)
bkp = modal.Volume.from_name("rl-backup-2026-09", create_if_missing=False)

INIT_LORA = "/bkp/p100_champion_chain/interp50_v2.pt"
ADAPTER = "/bkp/p100_champion_chain/p100_sft_avg.pt"
INIT_SHA, ADAPTER_SHA = "52493967f7524e5a", "26e032f3dbe62a4a"
STATE = "/bkp/rl_pilot/pilot_state.pt"
OUT = "/bkp/rl_g2"


def _sha16(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()[:16]


def _build():
    """Identical build to rl_pilot._build_rl_model (same enumerate order for params)."""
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
    torch.manual_seed(7)
    merged = model.merge_and_unload()
    merged.requires_grad_(False)
    rl_model = get_peft_model(merged, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"]))
    rl_model.eval()
    st = torch.load(ADAPTER, weights_only=False, map_location="cuda")
    embed = rl_model.get_input_embeddings()
    ad = Adapter(in_dim=1024, out_dim=rl_model.config.hidden_size,
                 stride=st.get("adapter_stride", 1),
                 adapter_kind=st.get("adapter_kind", "conv"),
                 target_rms=measure_embedding_rms(embed.weight)).to("cuda").float()
    ad.load_state_dict(st["adapter"]); ad.eval()
    ad.requires_grad_(False)
    return rl_model, tok, embed, ad, MASK_ID, EOS_IDS


@app.function(image=img, gpu="H100", timeout=4 * 3600,
              volumes={"/data": vol, "/bkp": bkp}, memory=65536)
def g2():
    import json, os, subprocess, time, torch
    sys.path.insert(0, "/root/rl"); sys.path.insert(0, "/root/train")
    from lora_loss import prefix_of
    from batched_decode import batched_stair_decode
    os.makedirs(OUT, exist_ok=True)
    rl_model, tok, embed, ad, MASK_ID, EOS_IDS = _build()
    mask_e = embed(torch.tensor([MASK_ID], device="cuda")).detach()
    model_fn = lambda x, am: rl_model(inputs_embeds=x, attention_mask=am).logits
    embed_fn = lambda ids: embed(ids.to("cuda"))
    detok = lambda toks: tok.decode(toks, skip_special_tokens=True).strip()
    nl_id = tok.encode("\n")[-1]
    clips = torch.load("/data/dev_clean_feats.pt", weights_only=False,
                       map_location="cpu")
    n = len(clips)
    print(f"[g2] dev-clean {n} clips", flush=True)
    json.dump([str(c.get("spk", "unk")) for c in clips],
              open(f"{OUT}/dev_speakers.json", "w"))

    params = [p for p in rl_model.parameters() if p.requires_grad]
    trained = torch.load(STATE, weights_only=False, map_location="cpu")
    pv = trained["provenance"]
    print(f"[g2] candidate: step {pv['step']} killed={pv['killed']} "
          f"cursor {trained['cursor']}", flush=True)
    assert not pv["killed"], "killed checkpoint is not a candidate"

    def decode_all(tag):
        t0 = time.time()
        B = 16
        with open(f"{OUT}/dev_{tag}_pairs.jsonl", "w") as f, torch.no_grad():
            for i0 in range(0, n, B):
                sl = list(range(i0, min(i0 + B, n)))
                pres = [prefix_of(ad, clips[i]["features"].float(), embed, nl_id,
                                  "cuda", bl=4) for i in sl]
                outs = batched_stair_decode(
                    model_fn, embed_fn, mask_e, pres, EOS_IDS, token_budget=160,
                    bl=4, steps=4, thr=0.99, eos_thresh=0.90, temperature=0.0,
                    deterministic_backend=True)
                for j, toks in enumerate(outs):
                    f.write(json.dumps({"ref": clips[sl[j]]["text"],
                                        "hyp": detok(toks)}) + "\n")
                if i0 % 640 == 0:
                    print(f"[g2] {tag} {i0}/{n}", flush=True)
        bkp.commit()
        print(f"[g2] {tag} done in {time.time()-t0:.0f}s", flush=True)

    # arm (a): baseline = zero r16 (G0-proven token-identical to the champion)
    for p in params:
        p.data.zero_()
    decode_all("init")
    # arm (b): trained r16 (enumerate order matches rl_pilot's save)
    for p, (_, t) in zip(params, sorted(trained["params"].items())):
        p.data.copy_(t.to(p.device, p.dtype))
    decode_all("rl")

    bs = subprocess.run(
        [sys.executable, "/root/eval/paired_bootstrap.py",
         f"{OUT}/dev_init_pairs.jsonl", f"{OUT}/dev_rl_pairs.jsonl",
         "--floor", "0.15", "--improve", "--speakers", f"{OUT}/dev_speakers.json"],
        capture_output=True, text=True)
    verdict = json.loads(bs.stdout) if bs.returncode == 0 else \
        {"err": bs.stderr[-400:]}

    import jiwer
    from whisper_normalizer.english import EnglishTextNormalizer
    nrm = EnglishTextNormalizer()

    from traj_grpo import sdi_counts   # SINGLE counting path shared with reward

    def sdi(path):
        S = D = I = N = 0
        for l in open(path):
            r = json.loads(l)
            rn, hn = nrm(r["ref"]), nrm(r["hyp"])
            if not rn.split():
                continue
            s_, d_, i_, n_ = sdi_counts(rn, hn)
            S += s_; D += d_; I += i_; N += n_
        return dict(S=S, D=D, I=I, N=N, wer=round(100 * (S + D + I) / max(N, 1), 3))

    report = {"candidate": {"step": pv["step"], "cursor": trained["cursor"],
                            "cfg_lr": pv["cfg"].get("lr")},
              "init": sdi(f"{OUT}/dev_init_pairs.jsonl"),
              "rl": sdi(f"{OUT}/dev_rl_pairs.jsonl"),
              "bootstrap": verdict,
              "mde_note": ("A5: with ~54k ref words and ~40 speakers, this clustered "
                           "bootstrap resolves |delta| >~ 0.15-0.2 WER at 95%; smaller "
                           "true effects read as CI-straddling-zero = UNRESOLVED, "
                           "never as a confirmed null or win.")}
    json.dump(report, open(f"{OUT}/g2_report.json", "w"), indent=1)
    bkp.commit()
    return report


@app.local_entrypoint()
def main():
    import json
    print("[g2] REPORT:")
    print(json.dumps(g2.remote(), indent=1))
