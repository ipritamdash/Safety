"""train.py — overfit-gate training (round-3 configuration: block-wise diffusion CE + CTC aux).

Root cause of round 1 (diagnosed): coverage starvation (each (clip,block) case seen <1x)
plus a text-prior shortcut (blocks k>0 saw the clean transcript prefix, so loss could be
minimized without using audio). Inference starts at block 0 with no text -> the model
emitted its unconditional mode, identical across clips.

Fixes in this run (in order of importance):
1. Loss over ALL blocks of a clip per optimizer step (gradient accumulation across blocks)
   -> ~16x more supervised tokens per step; 3000 steps = ~47 full epochs over 64 clips.
2. Condition-dropout: for 50% of k>0 blocks, the clean text prefix is replaced by MASK
   embeddings, so audio is the only information route. Mask ratio U(0.7,1.0) on those and
   on block 0 (the inference-critical regime); U(0.3,1.0) otherwise.
3. Adapter rework: Conv1d stride-2 downsample -> GELU -> Linear -> LayerNorm -> scalar gain
   initialized to the measured token-embedding RMS. Adapter kept in fp32 (bf16 AdamW loses
   small updates); output cast to bf16.
4. Split lrs: adapter 1e-3, LoRA 1e-4; 300-step linear warmup then cosine to 10%.
5. Decode stops on both EOS ids (151643, 151645).
6. Checkpoint decodes (6 clips) at steps 1000/2000/3000 + a zero-audio ablation control
   (if zero-audio output == real-audio output, conditioning is still dead). Progress JSON
   written to the Volume each checkpoint so the run can be monitored/killed mid-flight.

Deliberately NOT changed (kept fixed to avoid confounds): decode hyperparams (block=4,
4 steps, tau=0.9), bidirectional attention, no CTC seeding, 64 clips only.

Run:  modal run --detach modal_apps/exploratory/train.py
"""
import sys
import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import modal

qwen_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg")
    .pip_install("qwen-asr", "datasets", "soundfile", "librosa", "numpy", "huggingface_hub")
    .add_local_python_source("qwen_sdar")
)
sdar_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers==4.52.3", "accelerate", "huggingface_hub",
                 "safetensors", "sentencepiece", "peft", "numpy", "wandb", "einops")
    .add_local_python_source("qwen_sdar")
)

app = modal.App("qwen-sdar-train")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)
DATA = "/data/librispeech_feats.pt"
PROGRESS = "/data/train_progress_r3.json"
RESULT = "/data/train_result_r3.json"


@app.function(image=qwen_image, gpu="T4", timeout=3600, volumes={"/data": vol})
def prep_data(n: int = 64):
    import os, io, itertools, torch, soundfile as sf
    from datasets import load_dataset, Audio
    from qwen_sdar.encoder import load_qwen, extract_features

    if os.path.exists(DATA):
        items = torch.load(DATA, weights_only=False)
        print(f"reusing cached {len(items)} items")
        return len(items)

    qm = load_qwen()
    ds = load_dataset("librispeech_asr", "clean", split="train.100", streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))
    items = []
    for i, s in enumerate(itertools.islice(ds, n)):
        arr, sr = sf.read(io.BytesIO(s["audio"]["bytes"]))
        feats = extract_features(qm, (arr, sr))
        items.append({"features": feats.to(torch.float32), "text": s["text"].lower()})
        if (i + 1) % 20 == 0:
            print(f"encoded {i+1}/{n}", flush=True)
    torch.save(items, DATA)
    vol.commit()
    return len(items)


@app.function(image=sdar_image, gpu="A10G", timeout=10 * 3600, volumes={"/data": vol})
def train(steps: int = 6000, block_length: int = 4, ctc_weight: float = 0.5, seed: int = 0,
          variant: str = "b32", tag: str = "", checkpoint_every: int = 500,
          final_decode: bool = True):
    import json, math, random, torch
    from peft import LoraConfig, get_peft_model
    from qwen_sdar.sdar import load_patched_sdar, block_decode, MASK_ID, EOS_IDS
    from qwen_sdar.adapter import Adapter, measure_embedding_rms

    torch.manual_seed(seed); random.seed(seed)
    data = torch.load(DATA, weights_only=False)
    in_dim = data[0]["features"].shape[-1]
    print(f"loaded {len(data)} items, feature dim {in_dim}")

    from qwen_sdar.sdar import SDAR_REPO_B4, SDAR_REVISION_B4
    if variant == "b4":
        model, tok = load_patched_sdar(device="cuda", dtype=torch.bfloat16,
                                       repo=SDAR_REPO_B4, revision=SDAR_REVISION_B4)
    else:
        model, tok = load_patched_sdar(device="cuda", dtype=torch.bfloat16)
    mask_tok = tok.convert_ids_to_tokens(MASK_ID)
    # b32 spells it <MASK>, b4 spells it <|MASK|>; the id (151669) is what matters
    assert mask_tok and "MASK" in mask_tok, f"id {MASK_ID} maps to {mask_tok!r}: not a mask token"
    model.config.fuse_cross_entropy = False  # need logits in train mode
    H = model.config.hidden_size
    model.requires_grad_(False)
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    model.train()
    embed = model.get_input_embeddings()

    rms = measure_embedding_rms(embed.weight)
    print(f"token-embedding per-element RMS = {rms:.5f} (adapter gain init)")
    adapter = Adapter(in_dim=in_dim, out_dim=H, target_rms=rms).cuda().float()  # fp32

    lora_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([
        {"params": adapter.parameters(), "lr": 1e-3},
        {"params": lora_params, "lr": 1e-4},
    ])
    base_lrs = [g["lr"] for g in opt.param_groups]
    WARMUP = 300

    def set_lr(step):
        for g, base in zip(opt.param_groups, base_lrs):
            if step < WARMUP:
                g["lr"] = base * (step + 1) / WARMUP
            else:
                p = (step - WARMUP) / max(1, steps - WARMUP)
                g["lr"] = base * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))

    n_ad = sum(p.numel() for p in adapter.parameters())
    n_lo = sum(p.numel() for p in lora_params)
    print(f"trainable: adapter {n_ad} (fp32) + LoRA {n_lo} (bf16)")

    mask_row = None  # cached MASK embedding row

    def get_prefix(item):
        feats = item["features"].cuda().float()
        return adapter(feats).unsqueeze(0).to(torch.bfloat16)  # (1, Ta', H)

    # CTC auxiliary loss: grade the adapter's audio tokens directly on decodability into
    # the transcript, through the frozen input-embedding table E (untied model) — bypassing attention entirely.
    # This is the grounding objective; blank = MASK_ID (never appears in transcripts).
    ctc_fn = torch.nn.CTCLoss(blank=MASK_ID, zero_infinity=True)

    ctc_skips = [0]

    def ctc_loss_on(item):
        feats = item["features"].cuda().float()
        h = adapter(feats)                                      # (Ta', H) fp32, fresh graph
        ids = tok(item["text"], add_special_tokens=False).input_ids
        if h.shape[0] < len(ids):
            ctc_skips[0] += 1
            return None  # CTC needs input length >= target length (skip rate is logged)
        logits = h @ embed.weight.detach().float().T            # (Ta', V) via the frozen input-embedding table E (model is untied; lm_head is separate)
        logp = torch.log_softmax(logits, dim=-1).unsqueeze(1)   # (T, 1, V)
        tgt = torch.tensor(ids, device="cuda").unsqueeze(0)
        return ctc_fn(logp, tgt,
                      torch.tensor([h.shape[0]], device="cuda"),
                      torch.tensor([len(ids)], device="cuda"))

    def clip_loss(item):
        """Sum of per-block masked-CE over ALL blocks; backward per block (grad accum).

        NB: the adapter forward must be recomputed per block — each .backward() frees
        the graph, so a shared prefix tensor would error on the second block."""
        nonlocal mask_row
        ids = tok(item["text"], add_special_tokens=False).input_ids + [EOS_IDS[0]]
        ids = torch.tensor(ids, device="cuda")
        Tt = ids.shape[0]
        n_blocks = (Tt + block_length - 1) // block_length
        if mask_row is None:
            mask_row = torch.tensor([MASK_ID], device="cuda")
        tot, k0 = 0.0, []
        for b in range(n_blocks):
            prefix = get_prefix(item)  # fresh graph per block (see NB above)
            k = b * block_length
            block = ids[k:k + block_length]
            bl = block.shape[0]
            drop = (b > 0) and (random.random() < 0.5)
            hard = drop or (b == 0)
            ratio = random.uniform(0.7, 1.0) if hard else random.uniform(0.3, 1.0)
            mask = torch.rand(bl, device="cuda") < ratio
            if mask.sum() == 0:
                mask[random.randrange(bl)] = True
            masked_block = torch.where(mask, torch.full_like(block, MASK_ID), block)
            if drop:  # replace the clean text crutch with MASKs: audio is the only route
                ctx_ids = mask_row.repeat(k)
            else:
                ctx_ids = ids[:k]
            text_ids = torch.cat([ctx_ids, masked_block])
            inp = torch.cat([prefix, embed(text_ids).unsqueeze(0)], dim=1)
            logits = model(inputs_embeds=inp).logits
            Ta = prefix.shape[1]
            block_logits = logits[0, Ta + k:Ta + k + bl].float()
            ce = torch.nn.functional.cross_entropy(block_logits[mask], block[mask])
            (ce / n_blocks).backward()
            tot += ce.item() / n_blocks
            if hard:
                k0.append(ce.item())
        return tot, (sum(k0) / len(k0) if k0 else float("nan"))

    def decode_demos(k=6, zero_audio=False):
        model.eval(); adapter.eval()
        out = []
        with torch.no_grad():
            for item in data[:k]:
                feats = item["features"]
                if zero_audio:
                    feats = torch.zeros_like(feats)
                prefix = adapter(feats.cuda().float()).unsqueeze(0).to(torch.bfloat16)
                toks = block_decode(model, prefix, block_length=block_length, max_blocks=32)
                txt = tok.decode([t for t in toks if t not in EOS_IDS], skip_special_tokens=True).strip()
                out.append({"target": item["text"][:100], "decoded": txt[:100]})
        model.train(); adapter.train()
        return out

    use_wandb = False
    try:  # optional: set the WANDB_API_KEY secret on the Modal app to enable
        import os, wandb
        if os.environ.get("WANDB_API_KEY"):
            wandb.init(project="qwen-sdar", config={"steps": steps, "block_length": block_length,
                                                    "ctc_weight": ctc_weight, "seed": seed})
            use_wandb = True
    except Exception:
        pass

    if not tag:
        tag = "r3" if variant == "b32" else f"gate_{variant}"
    progress_path = PROGRESS if tag == "r3" else f"/data/train_progress_{tag}.json"
    result_path = RESULT if tag == "r3" else f"/data/train_result_{tag}.json"
    hist, hard_hist, ctc_hist, progress = [], [], [], []

    # ---- resume support: full training state, atomic writes ----
    import os
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    resume_path = f"/data/resume_{tag}.pt"
    start_step = 0

    def save_checkpoint(step):
        state = {
            "step": step + 1,
            "adapter": adapter.state_dict(),
            "lora": get_peft_model_state_dict(model),
            "optimizer": opt.state_dict(),
            "rng_python": random.getstate(),
            "rng_torch": torch.get_rng_state(),
            "rng_cuda": torch.cuda.get_rng_state_all(),
            "hist": hist, "hard_hist": hard_hist, "ctc_hist": ctc_hist,
            "progress": progress,
        }
        tmp = resume_path + ".tmp"
        torch.save(state, tmp)
        os.replace(tmp, resume_path)
        vol.commit()

    if os.path.exists(resume_path):
        state = torch.load(resume_path, weights_only=False)
        adapter.load_state_dict(state["adapter"])
        set_peft_model_state_dict(model, state["lora"])
        opt.load_state_dict(state["optimizer"])
        random.setstate(state["rng_python"])
        torch.set_rng_state(state["rng_torch"])
        torch.cuda.set_rng_state_all(state["rng_cuda"])
        hist, hard_hist, ctc_hist = state["hist"], state["hard_hist"], state["ctc_hist"]
        progress = state["progress"]
        start_step = state["step"]
        print(f"[resume] restored full training state at step {start_step}", flush=True)
    for step in range(start_step, steps):
        set_lr(step)
        opt.zero_grad()
        item = data[random.randrange(len(data))]
        loss, hard_loss = clip_loss(item)
        ctc = ctc_loss_on(item)
        if ctc is not None:
            (ctc_weight * ctc).backward()
            ctc_hist.append(ctc.item())
        torch.nn.utils.clip_grad_norm_(list(adapter.parameters()) + lora_params, 1.0)
        opt.step()
        hist.append(loss)
        if not math.isnan(hard_loss):
            hard_hist.append(hard_loss)
        if use_wandb and (step + 1) % 10 == 0:
            import wandb
            wandb.log({"loss": loss, "audio_only_loss": hard_loss,
                       "ctc": ctc_hist[-1] if ctc_hist else None, "step": step + 1})
        if (step + 1) % checkpoint_every == 0:
            save_checkpoint(step)
        if (step + 1) % 50 == 0:
            print(f"step {step+1:5d}  loss {sum(hist[-50:])/50:.3f}  "
                  f"audio-only-loss {sum(hard_hist[-50:])/max(1,len(hard_hist[-50:])):.3f}  "
                  f"ctc {sum(ctc_hist[-50:])/max(1,len(ctc_hist[-50:])):.3f}  "
                  f"ctc-skips {ctc_skips[0]}", flush=True)
        if (step + 1) in (1500, 3000, 4500, steps):
            ck = {"step": step + 1,
                  "loss50": sum(hist[-50:]) / 50,
                  "hard50": sum(hard_hist[-50:]) / max(1, len(hard_hist[-50:])),
                  "ctc50": sum(ctc_hist[-50:]) / max(1, len(ctc_hist[-50:])),
                  "demos": decode_demos(6),
                  "zero_audio_control": decode_demos(2, zero_audio=True)}
            progress.append(ck)
            with open(progress_path, "w") as fp:
                json.dump(progress, fp, indent=2)
            with open(f"/data/loss_history_{tag}.json", "w") as fp:  # full curves
                json.dump({"loss": hist, "audio_only": hard_hist, "ctc": ctc_hist}, fp)
            torch.save({"adapter": adapter.state_dict()}, f"/data/adapter_{tag}.pt")
            model.save_pretrained(f"/data/lora_{tag}")
            vol.commit()
            print(f"[checkpoint {step+1}] demos written to {progress_path}", flush=True)

    # final: decode ALL clips for the gate metric
    if not final_decode:
        with open(result_path, "w") as fp:
            json.dump({"steps": steps, "final_loss50": sum(hist[-50:]) / 50, "decode": "skipped"}, fp)
        vol.commit()
        return {"steps": steps, "final_loss50": sum(hist[-50:]) / 50, "exact": "n/a",
                "distinct_outputs": "n/a", "final_hard50": sum(hard_hist[-50:]) / max(1, len(hard_hist[-50:])),
                "final_ctc50": sum(ctc_hist[-50:]) / max(1, len(ctc_hist[-50:])), "demos": []}
    model.eval(); adapter.eval()
    exact = 0; finals = []
    with torch.no_grad():
        for item in data:
            prefix = adapter(item["features"].cuda().float()).unsqueeze(0).to(torch.bfloat16)
            toks = block_decode(model, prefix, block_length=block_length, max_blocks=32)
            txt = tok.decode([t for t in toks if t not in EOS_IDS], skip_special_tokens=True).strip()
            finals.append({"target": item["text"], "decoded": txt})
            if txt == item["text"].strip():
                exact += 1
    distinct = len({f["decoded"] for f in finals})
    result = {"steps": steps, "final_loss50": sum(hist[-50:]) / 50,
              "final_hard50": sum(hard_hist[-50:]) / max(1, len(hard_hist[-50:])),
              "final_ctc50": sum(ctc_hist[-50:]) / max(1, len(ctc_hist[-50:])),
              "exact": f"{exact}/{len(finals)}", "distinct_outputs": distinct,
              "demos": finals[:8]}
    with open(result_path, "w") as fp:
        json.dump(result, fp, indent=2)
    with open(f"/data/loss_history_{tag}.json", "w") as fp:
        json.dump({"loss": hist, "audio_only": hard_hist, "ctc": ctc_hist}, fp)
    vol.commit()
    return result


@app.local_entrypoint()
def main(variant: str = "b32"):
    n = prep_data.remote(64)
    print(f"[data] {n} clips.")
    r = train.remote(steps=6000, variant=variant)
    print("\n===== OVERFIT GATE (round 3: +CTC grounding) =====")
    print(f"final loss {r['final_loss50']:.3f} | audio-only {r['final_hard50']:.3f} | ctc {r['final_ctc50']:.3f}")
    print(f"exact {r['exact']} | distinct outputs {r['distinct_outputs']}/64")
    for d in r["demos"][:4]:
        print("\n  target :", d["target"][:90])
        print("  decoded:", repr(d["decoded"][:90]))
