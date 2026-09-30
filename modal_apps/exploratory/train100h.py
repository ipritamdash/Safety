"""train100h.py — batched trainer for the LibriSpeech-100h main run (Experiment 1).

Design (per the reviewed build spec):
- Batch = 4 clips x 4 sampled blocks = 16 rows, right-padded, padding-aware attention.
- Block sampling: uniform over full blocks, block 0 always included; loss normalized by
  sampled count. Tail blocks are padded to full length with EOS targets.
- Memory: logits computed only at block positions (b4's logits_to_keep); CTC projection
  chunked per clip in fp32.
- Single-stage (adapter + LoRA jointly, validated recipe), adapter lr 4e-4 / LoRA 1e-4.
- Resume: full state (optimizer, RNG, step, histories) every 500 steps, atomic.
- Dev WER on held-out clips every eval_every steps, pinned decode config; numeric early
  stop. W&B if a key is configured.

Gates before 100h (run via ::sanity_gate): batched-vs-single forward parity on one
batch, then reproduction of the 64-clip overfit result.

Run:   modal run --detach modal_apps/exploratory/train100h.py::main_run
Gate:  modal run modal_apps/exploratory/train100h.py::sanity_gate
"""
import sys
import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import modal

sdar_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers==4.52.3", "accelerate", "huggingface_hub",
                 "safetensors", "sentencepiece", "peft", "numpy", "wandb", "einops")
    .add_local_python_source("qwen_sdar")
)
app = modal.App("qwen-sdar-100h")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)

BL = 4                  # block length
CLIPS_PER_STEP = 4
BLOCKS_PER_CLIP = 4     # sampled; block 0 forced
CKPT_EVERY = 500
DECODE_CFG = {"block_length": BL, "denoising_steps": 4, "threshold": 0.95}


def _setup(variant="b4"):
    import torch
    from peft import LoraConfig, get_peft_model
    from qwen_sdar.sdar import load_patched_sdar, SDAR_REPO_B4, SDAR_REVISION_B4, MASK_ID
    if variant == "b4":
        model, tok = load_patched_sdar(device="cuda", dtype=torch.bfloat16,
                                       repo=SDAR_REPO_B4, revision=SDAR_REVISION_B4)
    else:
        model, tok = load_patched_sdar(device="cuda", dtype=torch.bfloat16)
    model.config.fuse_cross_entropy = False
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
    mask_tok = tok.convert_ids_to_tokens(MASK_ID)
    assert mask_tok and "MASK" in mask_tok, f"mask id maps to {mask_tok!r}"
    return model, tok


def _build_rows(items, tok, embed, adapter, rng, torch):
    """Assemble one padded batch. Returns (inputs_embeds, attn_mask, keep_mask,
    targets, loss_mask, ctc_items)."""
    from qwen_sdar.sdar import MASK_ID, EOS_IDS
    rows = []
    for it in items:
        feats = it["features"].cuda().float()
        prefix = adapter(feats).to(embed.weight.dtype)      # (Ta, H)
        ids = tok(it["text"], add_special_tokens=False).input_ids + [EOS_IDS[0]]
        ids = torch.tensor(ids, device="cuda")
        Tt = ids.shape[0]
        n_blocks = max(1, (Tt + BL - 1) // BL)
        picks = {0}
        while len(picks) < min(BLOCKS_PER_CLIP, n_blocks):
            picks.add(rng.randrange(n_blocks))
        for b in sorted(picks):
            k = b * BL
            block = ids[k:k + BL]
            if block.shape[0] < BL:                          # pad tail with EOS targets
                pad = torch.full((BL - block.shape[0],), EOS_IDS[0], device="cuda")
                block = torch.cat([block, pad])
            hard = (b == 0) or (rng.random() < 0.5)
            ratio = rng.uniform(0.7, 1.0) if hard else rng.uniform(0.3, 1.0)
            m = torch.rand(BL, device="cuda") < ratio
            if m.sum() == 0:
                m[rng.randrange(BL)] = True
            masked_block = torch.where(m, torch.full_like(block, MASK_ID), block)
            if hard and k > 0:                               # condition-dropout
                ctx = torch.full((k,), MASK_ID, device="cuda")
            else:
                ctx = ids[:k]
            text_ids = torch.cat([ctx, masked_block])
            rows.append({"prefix": prefix, "text_ids": text_ids,
                         "block_targets": block, "block_mask": m})
    H = rows[0]["prefix"].shape[-1]
    lens = [r["prefix"].shape[0] + r["text_ids"].shape[0] for r in rows]
    Lmax = max(lens)
    B = len(rows)
    inp = torch.zeros(B, Lmax, H, device="cuda", dtype=embed.weight.dtype)
    attn = torch.zeros(B, Lmax, device="cuda", dtype=torch.long)
    keep = torch.zeros(B, Lmax, device="cuda", dtype=torch.bool)   # block positions
    tgts = torch.stack([r["block_targets"] for r in rows])          # (B, BL)
    lmask = torch.stack([r["block_mask"] for r in rows])            # (B, BL)
    for j, r in enumerate(rows):
        Ta = r["prefix"].shape[0]
        te = embed(r["text_ids"])
        L = Ta + te.shape[0]
        inp[j, :Ta] = r["prefix"]
        inp[j, Ta:L] = te
        attn[j, :L] = 1
        keep[j, L - BL:L] = True                                    # block is last BL real
    return inp, attn, keep, tgts, lmask


def _losses(model, E32, inp, attn, keep, tgts, lmask, ctc_items, ctc_fn, torch):
    """Diffusion CE at block positions: per-row mean then mean over rows (matches the
    validated round-3 normalization). CTC on precomputed adapter outputs, chunked.
    NB: b4 never computes loss internally (labels path commented out) - CE must come
    from out.logits; logits_to_keep must be a uniform-count bool mask, never an int."""
    out = model(inputs_embeds=inp, attention_mask=attn, logits_to_keep=keep)
    logits = out.logits.float()                                     # (B, BL, V)
    tok_ce = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), tgts.reshape(-1), reduction="none"
    ).view(tgts.shape)                                              # (B, BL)
    lm = lmask.float()
    row_ce = (tok_ce * lm).sum(1) / lm.sum(1).clamp(min=1)
    ce = row_ce.mean()
    ctc_total, n, skipped = 0.0, 0, 0
    for h, ids in ctc_items:                                        # h: adapter output (T*,H) fp32
        if h.shape[0] < ids.shape[0]:
            skipped += 1
            continue
        lg = h @ E32.T
        lp = torch.log_softmax(lg, dim=-1).unsqueeze(1)
        ctc_total = ctc_total + ctc_fn(
            lp, ids.unsqueeze(0),
            torch.tensor([h.shape[0]], device="cuda"),
            torch.tensor([ids.shape[0]], device="cuda"))
        n += 1
    ctc = ctc_total / max(1, n)
    return ce, ctc, skipped


@app.function(image=sdar_image, gpu="A10G", timeout=1800, volumes={"/data": vol})
def sanity_gate():
    """Gate A: batched-padded forward == per-row single forward.
    Runs on the 64-clip cache; returns max diff at block positions."""
    import random, torch
    from qwen_sdar.adapter import Adapter, measure_embedding_rms
    from qwen_sdar.sdar import load_patched_sdar, SDAR_REPO_B4, SDAR_REVISION_B4
    # ---- parity in fp32: bf16 ULP at logit scale ~32-64 is 0.25-0.5, which masks any
    # padding bug; fp32 separates logic errors from rounding. LoRA is zero at init, so
    # the plain model is equivalent for this check. ----
    model, tok = load_patched_sdar(device="cuda", dtype=torch.float32,
                                   repo=SDAR_REPO_B4, revision=SDAR_REVISION_B4)
    model.config.fuse_cross_entropy = False
    model.eval()
    embed = model.get_input_embeddings()
    rms = measure_embedding_rms(embed.weight)
    data = torch.load("/data/librispeech_feats.pt", weights_only=False)
    adapter = Adapter(in_dim=data[0]["features"].shape[-1],
                      out_dim=model.config.hidden_size, target_rms=rms).cuda().float()
    adapter.eval()
    rng = random.Random(0)
    with torch.no_grad():
        inp, attn, keep, tgts, lmask = _build_rows(data[:3], tok, embed, adapter, rng, torch)
        batched = model(inputs_embeds=inp, attention_mask=attn, logits_to_keep=keep).logits.float()
        diffs, agree = [], []
        for j in range(inp.shape[0]):
            L = int(attn[j].sum().item())
            ones = torch.ones(1, L, device="cuda", dtype=torch.long)
            single = model(inputs_embeds=inp[j:j+1, :L],
                           attention_mask=ones).logits.float()   # SDPA path, no pad: same kernel
            kb = keep[j, :L]
            sl = single[0][kb]
            diffs.append((batched[j] - sl).abs().max().item())
            agree.append(bool((batched[j].argmax(-1) == sl.argmax(-1)).all().item()))
        kernel_drift = -1.0  # not measured: fp32 flex kernel unsupported; irrelevant to padding logic

    # VRAM probe: bf16 + PEFT, one real training step at full batch.
    import json as _json
    del model
    torch.cuda.empty_cache()
    model, tok = _setup("b4")
    embed = model.get_input_embeddings()
    model.train(); adapter.train()
    torch.cuda.reset_peak_memory_stats()
    E32 = embed.weight.detach().float()
    ctc_fn = torch.nn.CTCLoss(blank=151669, zero_infinity=True)
    probe = [data[rng.randrange(len(data))] for _ in range(CLIPS_PER_STEP)]
    inp, attn, keep, tgts, lmask = _build_rows(probe, tok, embed, adapter, rng, torch)
    ctc_items = [(adapter(it["features"].cuda().float()),
                  torch.tensor(tok(it["text"], add_special_tokens=False).input_ids,
                               device="cuda")) for it in probe]
    ce, ctc, _ = _losses(model, E32, inp, attn, keep, tgts, lmask, ctc_items, ctc_fn, torch)
    (ce + 0.5 * ctc).backward()
    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    # fp32, same kernel: padding is the only variable; logic errors would be >>1e-3
    parity_ok = all(agree) and max(diffs) < 1e-3
    verdict = {"rows": len(diffs), "max_abs_diff": round(max(diffs), 5),
               "argmax_agree_all_rows": all(agree),
               "kernel_drift_baseline": round(kernel_drift, 5),
               "parity_pass": bool(parity_ok),
               "train_step_peak_gb": round(peak_gb, 2), "vram_pass": peak_gb < 20.0,
               "pass": bool(parity_ok and peak_gb < 20.0)}
    with open("/data/gate_sanity.json", "w") as fp:
        _json.dump(verdict, fp, indent=2)
    vol.commit()
    return verdict


@app.function(image=sdar_image, gpu="A10G", timeout=24 * 3600, volumes={"/data": vol},
              memory=49152, secrets=[modal.Secret.from_name("wandb")])
def train_batched(steps: int = 3000, data_path: str = "64", tag: str = "b100",
                  lr_adapter: float = 4e-4, lr_lora: float = 1e-4,
                  eval_every: int = 2500, dev_n: int = 24, seed: int = 0,
                  early_stop_wer: float = 0.90, subset_n: int = 0,
                  stage1_steps: int = 0):
    """stage1_steps > 0 enables staged training: for the first stage1_steps the LoRA
    group's lr is held at 0 (adapter-only learning; params stay formally trainable so
    no PEFT/checkpointing toggling), then LoRA warms up over 100 steps and follows the
    cosine. Deterministic across resumes: lr is a pure function of the step."""
    import json, math, os, random, torch
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from qwen_sdar.sdar import block_decode, EOS_IDS
    from qwen_sdar.adapter import Adapter, measure_embedding_rms

    torch.manual_seed(seed)
    rng = random.Random(seed)

    # ---- data ----
    if data_path == "64":
        train = torch.load("/data/librispeech_feats.pt", weights_only=False)
        dev = train[:8]                       # overfit gate: dev==train sample
    else:
        train, dev = [], []
        devidx = set(json.load(open("/data/dev_split_100h.json"))["dev_indices"])
        total = 0
        for sh in range(4):
            shard = torch.load(f"/data/feats100h_shard{sh}.pt", weights_only=False)
            assert len(shard) > 6500, "shard %d truncated: %d clips" % (sh, len(shard))
            total += len(shard)
            for it in shard:
                (dev if it["idx"] in devidx else train).append(it)
        assert total > 28000, "corpus incomplete: %d" % total
        if subset_n:
            assert len(train) >= subset_n
            sub_rng = random.Random(seed + 1)   # NOT rng: keeps data-order RNG parity
            train = sub_rng.sample(sorted(train, key=lambda it: it["idx"]), subset_n)
            print(f"[subset] training on {len(train)} clips (~{len(train)*12.6/3600:.1f}h)", flush=True)
        rng.shuffle(train)
        dev = dev[:dev_n]
    print(f"train {len(train)} clips | dev {len(dev)}", flush=True)

    model, tok = _setup("b4")
    embed = model.get_input_embeddings()
    H = model.config.hidden_size
    rms = measure_embedding_rms(embed.weight)
    adapter = Adapter(in_dim=train[0]["features"].shape[-1], out_dim=H,
                      target_rms=rms).cuda().float()
    lora_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": adapter.parameters(), "lr": lr_adapter},
                             {"params": lora_params, "lr": lr_lora}])
    base_lrs = [g["lr"] for g in opt.param_groups]
    WARMUP = 200
    ctc_fn = torch.nn.CTCLoss(blank=151669, zero_infinity=True)
    E32 = embed.weight.detach().float()          # one fp32 copy; frozen weight

    use_wandb = False
    if os.environ.get("WANDB_API_KEY"):
        try:
            import wandb
            r = wandb.init(entity="diffusion-asr", project="diffusion", name=tag,
                           id=tag, resume="allow",
                           config={"steps": steps, "tag": tag, "data": data_path})
            use_wandb = True
            print(f"[wandb] logging to {r.url}", flush=True)
        except Exception as e:
            print(f"[wandb] FAILED to init (entity 'diffusion-asr' must exist and you "
                  f"must be a member): {type(e).__name__}: {e}", flush=True)

    hist, ctc_hist, wers = [], [], []
    resume_path = f"/data/resume_{tag}.pt"
    start = 0
    if os.path.exists(resume_path):
        st = torch.load(resume_path, weights_only=False)
        adapter.load_state_dict(st["adapter"]); set_peft_model_state_dict(model, st["lora"])
        opt.load_state_dict(st["optimizer"]); rng.setstate(st["rng_py"])
        torch.set_rng_state(st["rng_torch"]); torch.cuda.set_rng_state_all(st["rng_cuda"])
        hist, ctc_hist, wers = st["hist"], st["ctc_hist"], st["wers"]
        start = st["step"]
        print(f"[resume] step {start}", flush=True)

    def save_ckpt(step):
        st = {"step": step + 1, "adapter": adapter.state_dict(),
              "lora": get_peft_model_state_dict(model), "optimizer": opt.state_dict(),
              "rng_py": rng.getstate(), "rng_torch": torch.get_rng_state(),
              "rng_cuda": torch.cuda.get_rng_state_all(),
              "hist": hist, "ctc_hist": ctc_hist, "wers": wers}
        torch.save(st, resume_path + ".tmp"); os.replace(resume_path + ".tmp", resume_path)
        vol.commit()

    def wer(ref, hyp):
        r, h = ref.split(), hyp.split()
        d = [[0]*(len(h)+1) for _ in range(len(r)+1)]
        for i in range(len(r)+1): d[i][0] = i
        for j in range(len(h)+1): d[0][j] = j
        for i in range(1, len(r)+1):
            for j in range(1, len(h)+1):
                d[i][j] = min(d[i-1][j]+1, d[i][j-1]+1, d[i-1][j-1]+(r[i-1]!=h[j-1]))
        return d[len(r)][len(h)]/max(1, len(r))

    def dev_wer():
        model.eval(); adapter.eval()
        tot = 0.0
        with torch.no_grad():
            for it in dev:
                pre = adapter(it["features"].cuda().float()).unsqueeze(0).to(torch.bfloat16)
                tk = block_decode(model, pre, block_length=BL,
                                  denoising_steps=DECODE_CFG["denoising_steps"],
                                  threshold=DECODE_CFG["threshold"], max_blocks=40)
                hyp = tok.decode([t for t in tk if t not in EOS_IDS],
                                 skip_special_tokens=True).strip()
                tot += wer(it["text"], hyp)
        model.train(); adapter.train()
        return tot / len(dev)

    def cosine_lr(base, step):
        return base * (step+1)/WARMUP if step < WARMUP else \
            base * (0.1 + 0.9*0.5*(1+math.cos(math.pi*(step-WARMUP)/max(1, steps-WARMUP))))

    for step in range(start, steps):
        # group 0 = adapter, group 1 = LoRA
        opt.param_groups[0]["lr"] = cosine_lr(base_lrs[0], step)
        if stage1_steps and step < stage1_steps:
            opt.param_groups[1]["lr"] = 0.0                      # stage 1: adapter-only
        elif stage1_steps and step < stage1_steps + 100:
            ramp = (step - stage1_steps + 1) / 100               # stage 2: LoRA warmup
            opt.param_groups[1]["lr"] = ramp * cosine_lr(base_lrs[1], step)
        else:
            opt.param_groups[1]["lr"] = cosine_lr(base_lrs[1], step)
        if stage1_steps and step == stage1_steps:
            print(f"[stage-2] enabling LoRA at step {step}", flush=True)
        batch = [train[rng.randrange(len(train))] for _ in range(CLIPS_PER_STEP)]
        inp, attn, keep, tgts, lmask = _build_rows(batch, tok, embed, adapter, rng, torch)
        # CTC needs adapter fp32 outputs; recompute per clip (cheap) for a clean graph
        ctc_items = [(adapter(it["features"].cuda().float()),
                      torch.tensor(tok(it["text"], add_special_tokens=False).input_ids,
                                   device="cuda")) for it in batch]
        ce, ctc, _ = _losses(model, E32, inp, attn, keep, tgts, lmask, ctc_items, ctc_fn, torch)
        loss = ce + 0.5 * ctc
        opt.zero_grad(); loss.backward()
        if step == start:
            ga = sum(p.grad.abs().sum().item() for p in adapter.parameters() if p.grad is not None)
            assert ga > 0, "adapter received no gradient"
            print(f"[smoke] adapter grad-sum at first step: {ga:.4f}", flush=True)
        if stage1_steps and step == stage1_steps:
            gl = sum(p.grad.abs().sum().item() for p in lora_params if p.grad is not None)
            print(f"[smoke] LoRA grad-sum at stage-2 start: {gl:.4f}", flush=True)
        torch.nn.utils.clip_grad_norm_(list(adapter.parameters()) + lora_params, 1.0)
        opt.step()
        hist.append(ce.item()); ctc_hist.append(float(ctc))
        if (step+1) % CKPT_EVERY == 0:
            save_ckpt(step)
        if (step+1) % 50 == 0:
            print(f"step {step+1:6d}  ce {sum(hist[-50:])/50:.3f}  "
                  f"ctc {sum(ctc_hist[-50:])/50:.3f}", flush=True)
            if use_wandb:
                import wandb
                wandb.log({"ce": hist[-1], "ctc": ctc_hist[-1], "step": step+1})
        if (step+1) % eval_every == 0:
            w = dev_wer()
            wers.append({"step": step+1, "dev_wer": round(w, 4)})
            print(f"[eval] step {step+1}  dev WER {w:.3f}", flush=True)
            if use_wandb:
                import wandb; wandb.log({"dev_wer": w, "step": step+1})
            save_ckpt(step)
            if len(wers) >= 2 and w > early_stop_wer:
                print("[early-stop] dev WER above threshold at 2nd+ eval", flush=True)
                save_ckpt(step)
                break

    w = dev_wer()
    wers.append({"step": "final", "dev_wer": round(w, 4)})
    out = {"tag": tag, "steps": steps, "final_ce": sum(hist[-50:])/max(1,len(hist[-50:])),
           "dev_wers": wers}
    if data_path == "64":
        out["gate_pass"] = bool(w < 0.15)  # train-clip WER near zero = memorization reproduced
    with open(f"/data/result_{tag}.json", "w") as fp:
        json.dump(out, fp, indent=2)
    vol.commit()
    return out


@app.local_entrypoint()
def main_run():
    r = train_batched.remote(steps=14000, data_path="100h", tag="exp1_100h",
                             eval_every=2500, dev_n=24)
    print(r)


@app.local_entrypoint()
def gate64():
    # staged, same code path as production; supervision budget ~= the b4 reference gate
    r = train_batched.remote(steps=6000, data_path="64", tag="gate64_staged",
                             eval_every=3000, dev_n=8, early_stop_wer=2.0,
                             stage1_steps=1200)
    print(r)


@app.local_entrypoint()
def finish10h():
    # resume exp1_10h from its checkpoint to the full 3000 steps; early-stop disabled
    # (curve was still descending: 217%->97%->94%) so we observe plateau-or-not
    r = train_batched.remote(steps=3000, data_path="100h", tag="exp1_10h",
                             eval_every=500, dev_n=24, subset_n=2850,
                             stage1_steps=600, early_stop_wer=2.0)
    print(r)


@app.local_entrypoint()
def run10h():
    r = train_batched.remote(steps=3000, data_path="100h", tag="exp1_10h",
                             eval_every=500, dev_n=24, subset_n=2850,
                             stage1_steps=600)
    print(r)
