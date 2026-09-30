"""inspect_10h.py — look at what the failed 10h model ACTUALLY produces.

Loads the step-3000 checkpoint (resume_exp1_10h.pt) and, for a handful of dev clips,
prints side by side:
  REF   : the true transcript
  DIFF  : block-diffusion decode (current settings: block4, thr0.95, max_blocks=40)
  CAP   : block-diffusion decode capped to ~1.2x the CTC-estimated length
  CTC   : greedy CTC decode from the adapter output ALONE (argmax per frame, collapse
          repeats, drop blank) — reveals whether the adapter learned acoustics at all
plus token counts, whether EOS was emitted, and per-decode WER.

This is a read-only diagnostic. No training, no checkpoint writes.

Run:  modal run modal_apps/exploratory/inspect_10h.py
"""
import sys
import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import modal

sdar_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers==4.52.3", "accelerate", "huggingface_hub",
                 "safetensors", "sentencepiece", "peft", "numpy", "einops")
    .add_local_python_source("qwen_sdar")
)
app = modal.App("qwen-sdar-inspect")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)


def _wer(ref, hyp):
    r, h = ref.split(), hyp.split()
    d = [[0]*(len(h)+1) for _ in range(len(r)+1)]
    for i in range(len(r)+1): d[i][0] = i
    for j in range(len(h)+1): d[0][j] = j
    for i in range(1, len(r)+1):
        for j in range(1, len(h)+1):
            d[i][j] = min(d[i-1][j]+1, d[i][j-1]+1, d[i-1][j-1]+(r[i-1] != h[j-1]))
    return d[len(r)][len(h)]/max(1, len(r))


@app.function(image=sdar_image, gpu="A10G", timeout=1800, volumes={"/data": vol})
def inspect(n=8):
    import json, torch
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from qwen_sdar.sdar import (block_decode, EOS_IDS, MASK_ID,
                                load_patched_sdar, SDAR_REPO_B4, SDAR_REVISION_B4)
    from qwen_sdar.adapter import Adapter, measure_embedding_rms

    # same construction as train100h._setup (must match the checkpoint's LoRA layout)
    model, tok = load_patched_sdar(device="cuda", dtype=torch.bfloat16,
                                   repo=SDAR_REPO_B4, revision=SDAR_REVISION_B4)
    model.config.fuse_cross_entropy = False
    model.requires_grad_(False)
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    model.eval()
    embed = model.get_input_embeddings()
    H = model.config.hidden_size

    # dev clips
    devidx = set(json.load(open("/data/dev_split_100h.json"))["dev_indices"])
    dev = []
    for sh in range(4):
        for it in torch.load(f"/data/feats100h_shard{sh}.pt", weights_only=False):
            if it["idx"] in devidx:
                dev.append(it)
    dev = dev[:n]

    # restore step-3000 checkpoint
    st = torch.load("/data/resume_exp1_10h.pt", weights_only=False)
    print(f"checkpoint step: {st['step']}", flush=True)
    adapter = Adapter(in_dim=dev[0]["features"].shape[-1], out_dim=H,
                      target_rms=measure_embedding_rms(embed.weight)).cuda().float()
    adapter.load_state_dict(st["adapter"])
    set_peft_model_state_dict(model, st["lora"])
    adapter.eval()

    E32 = embed.weight.detach().float()

    def ctc_greedy(feats):
        h = adapter(feats.cuda().float())               # (T', H) fp32
        ids = (h @ E32.T).argmax(-1).tolist()           # per-frame argmax
        out, prev = [], None
        for t in ids:                                   # collapse repeats, drop blank
            if t != prev and t != MASK_ID:
                out.append(t)
            prev = t
        return h.shape[0], tok.decode([t for t in out if t not in EOS_IDS],
                                      skip_special_tokens=True).strip()

    def diff_decode(feats, max_blocks):
        pre = adapter(feats.cuda().float()).unsqueeze(0).to(torch.bfloat16)
        toks = block_decode(model, pre, block_length=4, denoising_steps=4,
                            threshold=0.95, max_blocks=max_blocks)
        eos = any(t in EOS_IDS for t in toks)
        txt = tok.decode([t for t in toks if t not in EOS_IDS], skip_special_tokens=True).strip()
        return len(toks), eos, txt

    rows = []
    with torch.no_grad():
        for it in dev:
            ref = it["text"]
            ref_ntok = len(tok(ref, add_special_tokens=False).input_ids)
            Tframes, ctc_txt = ctc_greedy(it["features"])
            cap_blocks = max(1, min(40, int(1.2 * len(ctc_txt.split()) * 1.4 / 4) + 1))
            d_ntok, d_eos, d_txt = diff_decode(it["features"], 40)
            c_ntok, c_eos, c_txt = diff_decode(it["features"], cap_blocks)
            r = {"ref": ref, "ref_ntok": ref_ntok, "frames": Tframes,
                 "ctc": ctc_txt, "ctc_wer": round(_wer(ref, ctc_txt), 2),
                 "diff": d_txt, "diff_ntok": d_ntok, "diff_eos": d_eos,
                 "diff_wer": round(_wer(ref, d_txt), 2),
                 "cap": c_txt, "cap_blocks": cap_blocks, "cap_eos": c_eos,
                 "cap_wer": round(_wer(ref, c_txt), 2)}
            rows.append(r)
            print("\n" + "="*70, flush=True)
            print(f"REF  ({ref_ntok} tok): {ref[:110]}")
            print(f"CTC  (wer {r['ctc_wer']}): {ctc_txt[:110]}")
            print(f"DIFF (wer {r['diff_wer']}, {d_ntok} tok, eos={d_eos}): {d_txt[:110]}")
            print(f"CAP  (wer {r['cap_wer']}, cap={cap_blocks}blk, eos={c_eos}): {c_txt[:110]}")

    avg = lambda k: round(sum(x[k] for x in rows)/len(rows), 3)
    summary = {"n": len(rows), "avg_ctc_wer": avg("ctc_wer"),
               "avg_diff_wer": avg("diff_wer"), "avg_cap_wer": avg("cap_wer"),
               "avg_diff_ntok": avg("diff_ntok"), "avg_ref_ntok": avg("ref_ntok"),
               "diff_eos_rate": round(sum(x["diff_eos"] for x in rows)/len(rows), 2)}
    print("\n\nSUMMARY:", json.dumps(summary, indent=2))
    with open("/data/inspect_10h.json", "w") as fp:
        json.dump({"summary": summary, "rows": rows}, fp, indent=2)
    vol.commit()
    return summary


@app.local_entrypoint()
def main():
    print(inspect.remote())
