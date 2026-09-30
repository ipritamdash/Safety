"""killgate25.py — STEP 2.5: THE KILL GATE (PLAN_B32). Full dev-clean, width 32.

THE QUESTION. Does retraining the adapter against the b32 decoder genuinely beat the
borrowed (b4-trained) adapter, measured on the FULL dev set at the deployment width?

PRE-REGISTERED RULE (fixed before this run): Step 3 launches iff the retrained adapter
(b32s_a_s0_ep10, the plain-recipe screen winner) beats the unretrained champion adapter
(ctc_p2_sft30h_conv_ep21) at width 32 on full dev-clean with the speaker-blocked paired
bootstrap 95% CI excluding zero. Otherwise the campaign ends here.

Screen context feeding this gate: paired-400 ranked no recipe challenger outside the
two-seed baseline band (9.49-9.70), so per the pre-registered branch the PLAIN recipe
proceeds and this gate tests it. The informational width-4 pair from the plan is DEFERRED
(budget); it reports a decomposition, it does not gate.

Decode: adapter-only (no LoRA), production stair_decode bl=32 steps=16 — identical
config both arms; only the adapter checkpoint differs. Full dev-clean (~2,703 clips).

Run: python3 ops/launch.py newacct - modal_apps/killgate25.py::main
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import modal

_ROOT = pathlib.Path(__file__).resolve().parents[1]
img = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers==4.52.3", "accelerate", "huggingface_hub",
                 "safetensors", "sentencepiece", "numpy", "einops",
                 "jiwer==4.0.0", "whisper_normalizer==0.1.15")
    .add_local_python_source("qwen_sdar")
    .add_local_dir(str(_ROOT / "train"), remote_path="/root/train")
    .add_local_dir(str(_ROOT / "eval"), remote_path="/root/eval")
)
app = modal.App("qwen-sdar-killgate25")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)

BL, STEPS = 32, 16
ARMS = {
    "retrained": "/data/screen/b32s_a_s0_ep10.pt",
    "borrowed":  "/data/ctc_p2_sft30h_conv_ep21.pt",
}


@app.function(image=img, gpu="A100", timeout=8 * 3600, volumes={"/data": vol}, memory=32768)
def decode_full(ckpt_path: str, tag: str):
    import json, os
    import torch
    sys.path.insert(0, "/root/train")
    from lora_loss import prefix_of, stair_decode
    from qwen_sdar.sdar import load_patched_sdar, SDAR_REPO, SDAR_REVISION, MASK_ID, EOS_IDS
    from qwen_sdar.adapter import Adapter, measure_embedding_rms

    os.makedirs("/data/killgate", exist_ok=True)
    dev = "cuda"
    model, tok = load_patched_sdar(device=dev, dtype=torch.bfloat16,
                                   repo=SDAR_REPO, revision=SDAR_REVISION)
    model.config.fuse_cross_entropy = False
    model.requires_grad_(False); model.eval()
    embed = model.get_input_embeddings()
    nl_id = tok.encode("\n")[-1]
    st = torch.load(ckpt_path, weights_only=False, map_location=dev)
    adapter = Adapter(in_dim=1024, out_dim=model.config.hidden_size,
                      stride=st.get("adapter_stride", 1),
                      adapter_kind=st.get("adapter_kind", "conv"),
                      target_rms=measure_embedding_rms(embed.weight)).to(dev).float()
    adapter.load_state_dict(st["adapter"]); adapter.requires_grad_(False); adapter.eval()

    clips = torch.load("/data/dev_clean_feats.pt", weights_only=False)
    assert len(clips) >= 2600, f"dev_clean_feats has only {len(clips)} clips — not the full set"
    print(f"[{tag}] {ckpt_path} (ep {st.get('epoch')}) — {len(clips)} clips, "
          f"bl={BL} steps={STEPS}", flush=True)
    mask_e_row = embed(torch.tensor([[MASK_ID]], device=dev))
    pairs = []
    with torch.no_grad():
        for i, it in enumerate(clips):
            h = prefix_of(adapter, it["features"], embed, nl_id, dev, bl=BL)
            toks = stair_decode(model, embed, mask_e_row, h, dev, EOS_IDS,
                                token_budget=160, bl=BL, steps=STEPS)
            hyp = tok.decode([x for x in toks if x not in EOS_IDS],
                             skip_special_tokens=True).strip()
            pairs.append({"ref": it["text"], "hyp": hyp, "spk": it.get("spk")})
            if (i + 1) % 250 == 0:
                print(f"[{tag}] {i+1}/{len(clips)}", flush=True)
    with open(f"/data/killgate/{tag}_pairs.jsonl", "w") as f:
        for p in pairs:
            f.write(json.dumps(p) + "\n")
    vol.commit()
    return {"tag": tag, "n": len(pairs)}


@app.function(image=img, volumes={"/data": vol}, timeout=1800)
def verdict():
    import json, subprocess
    # speakers file for the blocked bootstrap, same clip order as both decodes
    rows = [json.loads(l) for l in open("/data/killgate/retrained_pairs.jsonl")]
    with open("/data/killgate/spk.json", "w") as f:
        json.dump([r["spk"] for r in rows], f)
    p = subprocess.run([sys.executable, "/root/eval/paired_bootstrap.py",
                        "/data/killgate/borrowed_pairs.jsonl",     # A = borrowed
                        "/data/killgate/retrained_pairs.jsonl",    # B = retrained
                        "--speakers", "/data/killgate/spk.json"],
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(p.stdout, flush=True)
    assert p.returncode == 0, f"bootstrap failed:\n{p.stdout[-2000:]}"
    out = json.loads(p.stdout[p.stdout.find("{"):])   # bootstrap prints one indented JSON blob
    passed = out["ci_excludes_zero"] and out["delta_b_minus_a"] < 0
    res = {"gate": "STEP 2.5 KILL GATE", "bl": BL, "steps": STEPS,
           "rule": "retrained beats borrowed at w32, blocked-paired 95% CI excludes zero",
           "bootstrap": out, "verdict": "PASS — Step 3 is funded" if passed
           else "FAIL — campaign stops per pre-registration"}
    with open("/data/killgate/killgate25_result.json", "w") as f:
        json.dump(res, f, indent=2)
    vol.commit()
    return res


@app.local_entrypoint()
def main():
    import json
    fs = [decode_full.spawn(path, tag) for tag, path in ARMS.items()]
    for f in fs:
        r = f.get(); print(f"decoded {r['tag']}: {r['n']} clips")
    res = verdict.remote()
    print(json.dumps(res, indent=2))
    print(f"\nKILL GATE: {res['verdict']}")
