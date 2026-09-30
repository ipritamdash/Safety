"""sft_cold_screen.py — pick the SFT-cold candidate epoch to freeze for the LoRA stage.

WHY THIS EXISTS. The SFT-cold run (§4/§6 grounding-redundancy test) finished all 40 epochs
with no early stopping (patience=0, keep_all -- see RESEARCH_LOG.md's standing rule: a metric
you don't trust may rank, it must never delete). The in-training periodic probe only decoded
24 clips every ~4 epochs -- too small to select a checkpoint on. Before spending on the LoRA
stage, decode a spread of candidates on a real dev-clean sample and pick by measured WER, not
by epoch count or by the noisy 24-clip probe.

Decode logic is copied VERBATIM from train/train_sft.py::decode_wer_probe (already validated --
it's what produced every periodic WER number during training) with two changes: dev_clean_feats
subset size is configurable (default 300, matching this project's established screen size —
see RESEARCH_LOG.md's decode sweep, screened on 300 before confirming on the full set), and it
loops over multiple checkpoints in one job.

NO LoRA anywhere in this file -- these are adapter-only decodes through the frozen decoder,
same as RESEARCH_LOG.md's "SFT-only, no LoRA" diagnostic (8.13% standalone).

Run:  modal run --detach modal_apps/sft_cold_screen.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import modal

img = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers==4.52.3", "accelerate", "huggingface_hub",
                 "safetensors", "sentencepiece", "numpy", "einops", "jiwer==4.0.0",
                 "whisper_normalizer==0.1.15")
    .add_local_python_source("qwen_sdar")
)
app = modal.App("qwen-sdar-sftcold-screen")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)

BL_STAIR = 4
TOKEN_BUDGET = 160
CANDIDATES = [20, 25, 30, 35, 40]


@app.function(image=img, gpu="A100", timeout=2 * 3600, volumes={"/data": vol}, memory=32768)
def screen(n_clips: int = 300, tag: str = "sft_cold_screen"):
    import json
    import torch
    import torch.nn.functional as F
    from whisper_normalizer.english import EnglishTextNormalizer
    from qwen_sdar.sdar import load_patched_sdar, SDAR_REPO_B4, SDAR_REVISION_B4, MASK_ID, EOS_IDS
    from qwen_sdar.adapter import Adapter, measure_embedding_rms

    device = "cuda"
    model, tok = load_patched_sdar(device=device, dtype=torch.bfloat16,
                                    repo=SDAR_REPO_B4, revision=SDAR_REVISION_B4)
    model.config.fuse_cross_entropy = False
    model.requires_grad_(False)
    model.eval()
    embed_mod = model.get_input_embeddings()
    H = model.config.hidden_size
    nl_id = tok.encode("\n")[-1]
    nrm = EnglishTextNormalizer()

    def corpus_wer(pairs):
        import jiwer
        edits = words = 0
        for ref, hyp in pairs:
            r, h = nrm(ref), nrm(hyp)
            if not r.strip():
                continue
            o = jiwer.process_words([r], [h])
            edits += o.substitutions + o.deletions + o.insertions
            words += len(r.split())
        return 100.0 * edits / max(words, 1)

    def stair_attn(L):
        blk = torch.arange(L, device=device) // BL_STAIR
        return (blk[None, :] <= blk[:, None])[None, None]

    def pad_prefix(hb):
        pad = (-hb.shape[0]) % BL_STAIR
        if pad:
            nl_e = embed_mod(torch.tensor([nl_id], device=device)).to(hb.dtype)
            hb = torch.cat([hb, nl_e.repeat(pad, 1)], dim=0)
        return hb

    all_clips = torch.load("/data/dev_clean_feats.pt", weights_only=False)
    by_spk = {}
    for c in all_clips:
        by_spk.setdefault(c["spk"], []).append(c)
    order = sorted(by_spk)
    sel, i = [], 0
    while len(sel) < n_clips:
        added = False
        for k in order:
            if i < len(by_spk[k]):
                sel.append(by_spk[k][i]); added = True
                if len(sel) >= n_clips:
                    break
        if not added:
            break
        i += 1
    n_spk = len({c["spk"] for c in sel})
    print(f"[screen] {len(sel)} clips, {n_spk} speakers, round-robin stratified", flush=True)

    @torch.no_grad()
    def decode_wer(clips):
        mask_e = embed_mod(torch.tensor([[MASK_ID]], device=device))
        pairs = []
        for it in clips:
            h = pad_prefix(adapter(it["features"].to(device).float()).to(torch.bfloat16))
            committed, outq = h.unsqueeze(0), []
            for _ in range(TOKEN_BUDGET // BL_STAIR):
                block = mask_e.repeat(1, BL_STAIR, 1).clone()
                cur = torch.cat([committed, block], dim=1)
                lg = model(inputs_embeds=cur, attention_mask=stair_attn(cur.shape[1])).logits
                tk = lg[0, committed.shape[1]:].argmax(-1).tolist()
                for i2, tt in enumerate(tk):
                    block[0, i2] = embed_mod(torch.tensor([tt], device=device))[0]
                committed = torch.cat([committed, block], dim=1)
                if any(x in EOS_IDS for x in tk):
                    outq.extend(tk[:min(i2 for i2, x in enumerate(tk) if x in EOS_IDS)]); break
                outq.extend(tk)
            pairs.append((it["text"], tok.decode([x for x in outq if x not in EOS_IDS],
                                                  skip_special_tokens=True).strip()))
        return corpus_wer(pairs)

    results = {}
    for ep in CANDIDATES:
        ckpt_path = f"/data/sft_cold_candidates/sft30h_cold_ep{ep}.pt"
        st = torch.load(ckpt_path, weights_only=False, map_location=device)
        a_kind = st.get("adapter_kind", "conv"); a_stride = st.get("adapter_stride", 1)
        adapter = Adapter(in_dim=1024, out_dim=H, stride=a_stride, adapter_kind=a_kind,
                          target_rms=measure_embedding_rms(embed_mod.weight)).to(device).float()
        adapter.load_state_dict(st["adapter"])
        adapter.requires_grad_(False); adapter.eval()
        wer = decode_wer(sel)
        results[ep] = {"wer": round(wer, 2), "ckpt_epoch": st.get("epoch"),
                       "training_ctc_dev_wer": st.get("dev_wer")}
        print(f"[screen] epoch {ep}: {wer:.2f}% WER on {len(sel)} clips", flush=True)

    winner = min(results, key=lambda e: results[e]["wer"])
    out = {"tag": tag, "n_clips": len(sel), "n_speakers": n_spk,
          "candidates": results, "winner_epoch": winner, "winner_wer": results[winner]["wer"]}
    print(json.dumps(out, indent=2), flush=True)
    with open(f"/data/{tag}_result.json", "w") as f:
        json.dump(out, f, indent=2)
    vol.commit()
    return out


@app.local_entrypoint()
def main(n_clips: int = 300, tag: str = "sft_cold_screen"):
    r = screen.remote(n_clips=n_clips, tag=tag)
    print(f"\nWinner: epoch {r['winner_epoch']} at {r['winner_wer']}% WER "
          f"(n={r['n_clips']}, {r['n_speakers']} speakers)")
