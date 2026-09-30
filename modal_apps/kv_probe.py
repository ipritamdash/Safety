"""kv_probe.py — Phase-0 semantic probe for engine adoption (ENGINE_INTEGRATION_SPEC).

Question: our block_decode is FULL-BIDIRECTIONAL RECOMPUTE (committed tokens re-forward
every step and attend to the current mask block); every inference engine (SGLang /
LMDeploy / JetEngine) is BLOCK-CAUSAL KV-CACHED (committed blocks frozen; blocks
4-aligned from position 0; the prompt itself staircase-prefilled). The champion LoRA was
trained under OUR convention. If decode under engine semantics loses real WER, no engine
can pass parity and the engine plan needs a KV-semantics fine-tune first.

Probe: 50 dev clips (deterministic prefix of the dev-300, sorted by idx), champion
checkpoints, four arms:
  b2_bidir : block-2, our loop verbatim          (champion ruler, pairing baseline)
  b2_stair : block-2, staircase KV semantics     (what an engine at block-2 would do)
  b4_bidir : block-4, our loop verbatim          (block-length decomposition control)
  b4_stair : block-4, staircase KV semantics     (what engines default to)
Staircase arm = block-causal 4D attention mask (token in block i attends to blocks <= i,
bidirectional within a block; blocks aligned from absolute position 0) + audio prefix
right-padded with newline-token embeddings to a block multiple (the same %-block padding
every engine integration requires). Read: dWER(stair - bidir) at matched block length.
  <= ~0.5 raw pts -> engines viable (Tier-2 gate as specced)
  >  ~1   raw pts -> semantic gap is real; engine adoption needs LoRA fine-tune under
                     KV semantics (or stays shelved). Do NOT widen gates to paper over.

Run:  modal run modal_apps/kv_probe.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import modal

img = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers==4.52.3", "accelerate", "huggingface_hub",
                 "safetensors", "sentencepiece", "peft", "numpy", "einops",
                 "jiwer", "whisper_normalizer")
    .add_local_python_source("qwen_sdar")
)
app = modal.App("qwen-sdar-kvprobe")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)

N_CLIPS = 50
TOKEN_BUDGET = 160          # matches block2_check: block_length * max_blocks


def _wer(ref, hyp):
    # verbatim audio_gate ruler
    r, h = ref.split(), hyp.split()
    d = [[0]*(len(h)+1) for _ in range(len(r)+1)]
    for i in range(len(r)+1): d[i][0] = i
    for j in range(len(h)+1): d[0][j] = j
    for i in range(1, len(r)+1):
        for j in range(1, len(h)+1):
            d[i][j] = min(d[i-1][j]+1, d[i][j-1]+1, d[i-1][j-1]+(r[i-1] != h[j-1]))
    return d[len(r)][len(h)]/max(1, len(r))


@app.function(image=img, gpu="A10G", timeout=3 * 3600, volumes={"/data": vol},
              memory=32768)
def probe():
    import json, torch, jiwer
    from whisper_normalizer.english import EnglishTextNormalizer
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from qwen_sdar.sdar import (load_patched_sdar, SDAR_REPO_B4, SDAR_REVISION_B4,
                                block_decode, EOS_IDS, MASK_ID)
    from qwen_sdar.adapter import Adapter, measure_embedding_rms

    norm = EnglishTextNormalizer()
    devidx = set(json.load(open("/data/dev_split_100h.json"))["dev_indices"])
    dev = []
    for sh in range(4):
        for it in torch.load(f"/data/feats100h_shard{sh}.pt", weights_only=False):
            if it["idx"] in devidx:
                dev.append(it)
    assert len(dev) == 300, f"dev {len(dev)} != 300"
    dev = sorted(dev, key=lambda x: x["idx"])[:N_CLIPS]

    model, tok = load_patched_sdar(device="cuda", dtype=torch.bfloat16,
                                   repo=SDAR_REPO_B4, revision=SDAR_REVISION_B4)
    model.config.fuse_cross_entropy = False
    model.requires_grad_(False)
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    sd = torch.load("/data/stageB_best.pt", weights_only=False)["lora"]
    res = set_peft_model_state_dict(model, sd)
    assert not res.unexpected_keys, f"LoRA load: {res.unexpected_keys[:5]}"
    model.eval()

    st = torch.load("/data/ctc_ctc_stageAce_best.pt", weights_only=False)
    adapter = Adapter(in_dim=1024, out_dim=model.config.hidden_size,
                      target_rms=measure_embedding_rms(
                          model.get_input_embeddings().weight)).cuda().float()
    adapter.load_state_dict(st["adapter"])
    adapter.eval()
    print(f"loaded champion ckpts | {N_CLIPS} clips", flush=True)

    embed = model.get_input_embeddings()
    device = "cuda"
    # prefix pad token: newline (benign, real token) — mirrors the engine-side padding
    nl_id = tok.encode("\n")[-1]
    nl_e = embed(torch.tensor([[nl_id]], device=device))

    # --- self-check (informational): SDPA dispatches DIFFERENT kernels for mask=None vs
    # explicit 4D mask, so 4D-full vs 2D-ones logits diverge at bf16 kernel-noise scale
    # (measured 0.625 max on first run). Therefore the semantics comparison is
    # KERNEL-MATCHED: bidir and stair arms BOTH use 4D masks (all-True vs staircase) so
    # kernel noise cancels; a separate 2D arm anchors to the champion ruler and turns the
    # kernel noise into a measured number (delta_kernel) instead of a lurking confound.
    with torch.no_grad():
        pre0 = adapter(dev[0]["features"].cuda().float()).unsqueeze(0).to(torch.bfloat16)[:, :32]
        L = pre0.shape[1]
        ones2d = torch.ones((1, L), device=device, dtype=torch.long)
        full4d = torch.ones((1, 1, L, L), device=device, dtype=torch.bool)
        blk = torch.arange(L, device=device) // 4
        stair4d = (blk[None, :] <= blk[:, None])[None, None]
        l2 = model(inputs_embeds=pre0, attention_mask=ones2d).logits
        l4 = model(inputs_embeds=pre0, attention_mask=full4d).logits
        ls = model(inputs_embeds=pre0, attention_mask=stair4d).logits
        d_kernel = (l2 - l4).abs().max().item()
        d_sem = (l4 - ls).abs().max().item()
        assert d_sem > d_kernel, f"staircase effect ({d_sem}) not above kernel noise ({d_kernel})"
        print(f"[self-check] kernel-dispatch noise {d_kernel:.3f} | staircase effect {d_sem:.3f}",
              flush=True)

    @torch.no_grad()
    def stair_decode(prefix_embeds, block_length, denoising_steps=4, threshold=0.95,
                     max_blocks=None, mask_mode="stair"):
        """block_decode under a chosen 4D-mask regime (kernel-matched comparison):
        mask_mode="stair" : ENGINE semantics — block-causal staircase attention, blocks
                            aligned from absolute position 0, prefix padded to a block
                            multiple (the %block padding every engine requires).
        mask_mode="full4d": our loop's semantics (full bidirectional) but through the
                            SAME explicit-4D-mask SDPA kernel as "stair", so the
                            stair-vs-full4d delta is pure SEMANTICS, kernel noise
                            cancelled. No prefix padding (matches our loop exactly).
        Same commit rule / fallback / force-fill / EOS truncation as block_decode."""
        max_blocks = max_blocks or (TOKEN_BUDGET // block_length)
        if mask_mode == "stair":
            P0 = prefix_embeds.shape[1]
            pad = (-P0) % block_length
            if pad:
                prefix_embeds = torch.cat([prefix_embeds, nl_e.repeat(1, pad, 1)], dim=1)
        mask_e = embed(torch.tensor([[MASK_ID]], device=device))

        def _logits(cur):
            L = cur.shape[1]
            if mask_mode == "stair":
                blk = torch.arange(L, device=device) // block_length
                am = (blk[None, :] <= blk[:, None])[None, None]   # (1,1,L,L) keep=True
            else:
                am = torch.ones((1, 1, L, L), device=device, dtype=torch.bool)
            return model(inputs_embeds=cur, attention_mask=am).logits

        committed = prefix_embeds
        out = []
        for _ in range(max_blocks):
            block_e = mask_e.repeat(1, block_length, 1).clone()
            btok = [None] * block_length
            for _step in range(denoising_steps):
                cur = torch.cat([committed, block_e], dim=1)
                logits = _logits(cur)
                P = committed.shape[1]
                probs = logits[0, P:P + block_length].softmax(-1)
                conf, tk = probs.max(-1)
                any_commit = False
                for i in range(block_length):
                    if btok[i] is None and conf[i].item() > threshold:
                        btok[i] = tk[i].item(); block_e[0, i] = embed(tk[i:i + 1])[0]; any_commit = True
                if not any_commit:
                    for i in conf.argsort(descending=True).tolist():
                        if btok[i] is None:
                            btok[i] = tk[i].item(); block_e[0, i] = embed(tk[i:i + 1])[0]; break
                if all(t is not None for t in btok):
                    break
            cur = torch.cat([committed, block_e], dim=1)
            logits = _logits(cur)
            P = committed.shape[1]
            for i in range(block_length):
                if btok[i] is None:
                    t = logits[0, P + i].argmax().item()
                    btok[i] = t; block_e[0, i] = embed(torch.tensor([t], device=device))[0]
            committed = torch.cat([committed, block_e], dim=1)
            if any(t in EOS_IDS for t in btok):
                cut = min(i for i, t in enumerate(btok) if t in EOS_IDS)
                out.extend(btok[:cut + 1])
                break
            out.extend(btok)
        return out

    # kernel-matched design: bidir4d vs stair share the explicit-4D-mask kernel (delta =
    # pure semantics); bidir2d is the champion-ruler anchor (delta vs bidir4d = kernel noise)
    arms = [("b2_bidir2d", 2, "ones2d"), ("b2_bidir4d", 2, "full4d"), ("b2_stair", 2, "stair"),
            ("b4_bidir4d", 4, "full4d"), ("b4_stair", 4, "stair")]
    out = {"n": N_CLIPS}
    with torch.no_grad():
        for name, bl, mode in arms:
            pairs = []
            for i, it in enumerate(dev):
                pre = adapter(it["features"].cuda().float()).unsqueeze(0).to(torch.bfloat16)
                if mode == "ones2d":
                    toks = block_decode(model, pre, block_length=bl, denoising_steps=4,
                                        threshold=0.95, max_blocks=TOKEN_BUDGET // bl,
                                        use_mask=True)
                else:
                    toks = stair_decode(pre, block_length=bl, mask_mode=mode)
                hyp = tok.decode([t for t in toks if t not in EOS_IDS],
                                 skip_special_tokens=True).strip()
                pairs.append((it["text"], hyp))
                if (i + 1) % 25 == 0:
                    print(f"{name}: {i+1}/{N_CLIPS}", flush=True)
            raw_macro = round(100 * sum(_wer(r, h) for r, h in pairs) / len(pairs), 2)
            refs = [norm(r) for r, _ in pairs]; hyps = [norm(h) for _, h in pairs]
            keep = [(r, h) for r, h in zip(refs, hyps) if r.strip()]
            corp = round(jiwer.wer([r for r, _ in keep], [h for _, h in keep]) * 100, 2)
            out[name] = {"raw_macro_wer": raw_macro, "norm_corpus_wer": corp,
                         "hyps": [{"ref": r[:80], "hyp": h[:80]} for r, h in pairs]}
            print(f"{name}: raw {raw_macro} | norm {corp}", flush=True)
            with open(f"/data/kvprobe_{name}.json", "w") as fp:   # per-arm persistence
                json.dump(out[name], fp, indent=2)
            vol.commit()

    out["delta_kernel_b2"] = round(out["b2_bidir4d"]["raw_macro_wer"]
                                   - out["b2_bidir2d"]["raw_macro_wer"], 2)
    out["delta_sem_b2"] = round(out["b2_stair"]["raw_macro_wer"]
                                - out["b2_bidir4d"]["raw_macro_wer"], 2)
    out["delta_sem_b4"] = round(out["b4_stair"]["raw_macro_wer"]
                                - out["b4_bidir4d"]["raw_macro_wer"], 2)
    out["delta_total_b2"] = round(out["b2_stair"]["raw_macro_wer"]
                                  - out["b2_bidir2d"]["raw_macro_wer"], 2)
    with open("/data/kvprobe_result.json", "w") as fp:
        json.dump(out, fp, indent=2)
    vol.commit()
    print(json.dumps({k: (v if not isinstance(v, dict)
                          else {kk: vv for kk, vv in v.items() if kk != "hyps"})
                      for k, v in out.items()}, indent=2), flush=True)
    return out


@app.local_entrypoint()
def main():
    fc = probe.spawn()
    print(f"spawned kv_probe server-side: {fc.object_id}")
