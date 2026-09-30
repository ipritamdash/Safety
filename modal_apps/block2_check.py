"""block2_check.py — Step 0 of the "0.6B done right" plan (inference-only).

Decodes the EXISTING champion (0.6B feats + ctc_ctc_stageAce_best adapter + stageB_best
LoRA) on ALL 300 dev clips at block_length 2 and 4, same denoising steps / threshold.
Confirms or kills the old 30-clip hint that block-2 beats block-4 (9.5 vs 12.1,
FINDINGS.md) at a sample size where one clip no longer moves the number ~4 points.

Reports BOTH WER conventions per arm:
  raw macro   — mean per-clip Levenshtein on raw lowercased text (audio_gate ruler;
                comparable to dev-20 8.9%)
  norm corpus — Whisper-normalized corpus WER (bench_eval ruler; comparable to 9.1/15.9)

No training, no checkpoint writes. No sibling modal_apps imports (container trap).

Run:  modal run modal_apps/block2_check.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import modal

dec_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers==4.52.3", "accelerate", "huggingface_hub",
                 "safetensors", "sentencepiece", "peft", "numpy", "einops",
                 "jiwer", "whisper_normalizer")
    .add_local_python_source("qwen_sdar")
)
app = modal.App("qwen-sdar-block2")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)


def _wer(ref, hyp):
    # verbatim audio_gate.py ruler
    r, h = ref.split(), hyp.split()
    d = [[0]*(len(h)+1) for _ in range(len(r)+1)]
    for i in range(len(r)+1): d[i][0] = i
    for j in range(len(h)+1): d[0][j] = j
    for i in range(1, len(r)+1):
        for j in range(1, len(h)+1):
            d[i][j] = min(d[i-1][j]+1, d[i][j-1]+1, d[i-1][j-1]+(r[i-1] != h[j-1]))
    return d[len(r)][len(h)]/max(1, len(r))


@app.function(image=dec_image, gpu="A10G", timeout=2 * 3600, volumes={"/data": vol},
              memory=32768)
def block_compare(arms=(4, 2), lora_ckpt="/data/stageB_best.pt", out_prefix="block",
                  adapter_ckpt="/data/ctc_ctc_stageAce_best.pt"):
    import json, torch, jiwer
    from whisper_normalizer.english import EnglishTextNormalizer
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from qwen_sdar.sdar import (load_patched_sdar, SDAR_REPO_B4, SDAR_REVISION_B4,
                                block_decode, EOS_IDS)
    from qwen_sdar.adapter import Adapter, measure_embedding_rms

    norm = EnglishTextNormalizer()
    devidx = set(json.load(open("/data/dev_split_100h.json"))["dev_indices"])
    dev = []
    for sh in range(4):
        for it in torch.load(f"/data/feats100h_shard{sh}.pt", weights_only=False):
            if it["idx"] in devidx:
                dev.append(it)
    assert len(dev) == 300, f"dev {len(dev)} != 300"

    model, tok = load_patched_sdar(device="cuda", dtype=torch.bfloat16,
                                   repo=SDAR_REPO_B4, revision=SDAR_REVISION_B4)
    model.config.fuse_cross_entropy = False
    model.requires_grad_(False)
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    sd = torch.load(lora_ckpt, weights_only=False)["lora"]
    res = set_peft_model_state_dict(model, sd)
    assert not res.unexpected_keys, f"LoRA load: {res.unexpected_keys[:5]}"
    model.eval()

    st = torch.load(adapter_ckpt, weights_only=False)
    adapter = Adapter(in_dim=1024, out_dim=model.config.hidden_size,
                      target_rms=measure_embedding_rms(
                          model.get_input_embeddings().weight)).cuda().float()
    adapter.load_state_dict(st["adapter"])
    adapter.eval()
    print(f"loaded: adapter {adapter_ckpt} ep{st.get('epoch')} | LoRA {lora_ckpt}", flush=True)

    out = {"n": len(dev)}
    with torch.no_grad():
        for bl in arms:
            pairs = []
            for i, it in enumerate(dev):
                pre = adapter(it["features"].cuda().float()).unsqueeze(0).to(torch.bfloat16)
                # max_blocks scaled so the token budget (bl*max_blocks=160) matches block-4's
                toks = block_decode(model, pre, block_length=bl, denoising_steps=4,
                                    threshold=0.95, max_blocks=160 // bl, use_mask=True)
                hyp = tok.decode([t for t in toks if t not in EOS_IDS],
                                 skip_special_tokens=True).strip()
                pairs.append((it["text"], hyp))
                if (i + 1) % 50 == 0:
                    print(f"block-{bl}: {i+1}/300", flush=True)
            raw_macro = round(100 * sum(_wer(r, h) for r, h in pairs) / len(pairs), 2)
            refs = [norm(r) for r, _ in pairs]
            hyps = [norm(h) for _, h in pairs]
            keep = [(r, h) for r, h in zip(refs, hyps) if r.strip()]
            corp = round(jiwer.wer([r for r, _ in keep], [h for _, h in keep]) * 100, 2)
            out[f"block{bl}"] = {"raw_macro_wer": raw_macro, "norm_corpus_wer": corp,
                                 "samples": [{"ref": r[:70], "hyp": h[:70]}
                                             for r, h in pairs[:3]]}
            print(f"block-{bl}: raw macro {raw_macro} | norm corpus {corp}", flush=True)
            # per-arm persistence: a crash/cancel in a later arm cannot lose this one
            with open(f"/data/{out_prefix}{bl}_result.json", "w") as fp:
                json.dump(out[f"block{bl}"], fp, indent=2)
            vol.commit()

    with open(f"/data/{out_prefix}_check.json", "w") as fp:
        json.dump(out, fp, indent=2)
    vol.commit()
    print(json.dumps({k: v if not isinstance(v, dict) else
                      {kk: vv for kk, vv in v.items() if kk != "samples"}
                      for k, v in out.items()}, indent=2), flush=True)
    return out


@app.local_entrypoint()
def main():
    # .spawn() = fully server-side: survives laptop sleep/client death, unlike .remote()
    # under --detach (learned the hard way: the first block-2 arm was cancelled at
    # 250/300 when the client disconnected). Results land in /data/block{bl}_result.json.
    fc = block_compare.spawn(arms=(4, 2))
    print(f"spawned block_compare server-side: {fc.object_id}")


@app.local_entrypoint()
def block2_only():
    # rerun just the block-2 arm (block-4 already measured: raw 9.42 / norm 8.98)
    fc = block_compare.spawn(arms=(2,))
    print(f"spawned block-2-only server-side: {fc.object_id}")


@app.local_entrypoint()
def eval_sft06b():
    # final smoke-test eval: new adapter (ctc_sft06b_best) + new LoRA (stageB_sft06b_best),
    # block-2 on dev-300, same ruler as the 8.40 champion baseline. Launch after BOTH
    # training stages complete.
    fc = block_compare.spawn(arms=(2,), lora_ckpt="/data/stageB_sft06b_best.pt",
                             out_prefix="sft06b_block",
                             adapter_ckpt="/data/ctc_sft06b_best.pt")
    print(f"spawned eval_sft06b server-side: {fc.object_id}")


@app.local_entrypoint()
def eval30h():
    # FINAL from-scratch 30h eval: sft30h adapter + lora30h LoRA, block-2 dev-300 vs 8.40.
    fc = block_compare.spawn(arms=(2,), lora_ckpt="/data/lora30h_best.pt",
                             out_prefix="d30h_block",
                             adapter_ckpt="/data/ctc_sft30h_best.pt")
    print(f"spawned eval30h server-side: {fc.object_id}")


@app.local_entrypoint()
def eval_40h():
    # final 40h eval: smoke adapter (ctc_sft06b_best) + 40h LoRA (stageB_40h_best),
    # block-2 dev-300, same ruler as 8.40/8.20. Launch after stageB_40h completes.
    fc = block_compare.spawn(arms=(2,), lora_ckpt="/data/stageB_40h_best.pt",
                             out_prefix="d40h_block",
                             adapter_ckpt="/data/ctc_sft06b_best.pt")
    print(f"spawned eval_40h server-side: {fc.object_id}")


@app.local_entrypoint()
def rerank_var():
    # checkpoint re-rank: the one alternative LoRA on disk (stageBvar_best, variable-mask
    # Stage B) scored at block-4 on dev-300 vs the champion's 9.42 (same clips, same ruler)
    fc = block_compare.spawn(arms=(4,), lora_ckpt="/data/stageBvar_best.pt",
                             out_prefix="rerank_var_block")
    print(f"spawned rerank_var server-side: {fc.object_id}")
