"""stage_b.py — Stage B: train LoRA on the frozen decoder, adapter FROZEN.

Loads the plateau-trained Stage-A adapter (ctc_ctc_stageAce_best.pt, epoch 24, dev-CE
0.232) and FREEZES it. Adds LoRA to the frozen decoder and trains ONLY the LoRA on
masked-block CE (through the decoder). No CTC — CTC only trains the adapter, which is
frozen here, so it would be a no-op. Never trains adapter+LoRA together -> no-joint OK.

The per-clip CE loss and the dev-CE eval / early-stop are copied verbatim from the
validated Stage-A code (stage_ctc.py) so the risky core is already-proven.

Early-stop on held-out dev-CE (standard). Best-dev-CE LoRA checkpoint kept.

Run:  modal run --detach modal_apps/stage_b.py::stageB
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import modal

sdar_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers==4.52.3", "accelerate", "huggingface_hub",
                 "safetensors", "sentencepiece", "peft", "numpy", "wandb", "einops")
    .add_local_python_source("qwen_sdar")
)
app = modal.App("qwen-sdar-stageb")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)
ADAPTER_CKPT = "/data/ctc_ctc_stageAce_best.pt"


def _wer(ref, hyp):
    r, h = ref.split(), hyp.split()
    d = [[0]*(len(h)+1) for _ in range(len(r)+1)]
    for i in range(len(r)+1): d[i][0] = i
    for j in range(len(h)+1): d[0][j] = j
    for i in range(1, len(r)+1):
        for j in range(1, len(h)+1):
            d[i][j] = min(d[i-1][j]+1, d[i][j-1]+1, d[i-1][j-1]+(r[i-1] != h[j-1]))
    return d[len(r)][len(h)]/max(1, len(r))


@app.function(image=sdar_image, gpu="A10G", timeout=8*3600, volumes={"/data": vol},
              memory=32768, secrets=[modal.Secret.from_name("wandb")], retries=3)
def train(tag="stageB", epochs=25, subset_n=2850, lr_lora=1e-4, batch_clips=8,
          eval_every=1, patience=4, seed=0, adapter_ckpt=ADAPTER_CKPT,
          init_lora="", mask_lo=0.0, mask_hi=1.0, curric_frac=0.0,
          adapter_kind="conv", feats_prefix="/data/feats100h_shard",
          train_mask="variable", eval_mask="multirate", adapter_stride=2,
          lora_r=16, lora_alpha=32, lora_dropout=0.0,
          lora_targets=("q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"), dev_n=48):
    import os, json, math, random, torch
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    from qwen_sdar.sdar import (load_patched_sdar, SDAR_REPO_B4, SDAR_REVISION_B4,
                                MASK_ID, EOS_IDS)
    from qwen_sdar.adapter import Adapter, measure_embedding_rms

    torch.manual_seed(seed); rng = random.Random(seed)

    # --- frozen decoder + trainable LoRA ---
    model, tok = load_patched_sdar(device="cuda", dtype=torch.bfloat16,
                                   repo=SDAR_REPO_B4, revision=SDAR_REVISION_B4)
    model.config.fuse_cross_entropy = False
    model.requires_grad_(False)
    lora = LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                      task_type="CAUSAL_LM", target_modules=list(lora_targets))
    model = get_peft_model(model, lora)
    # frozen base must have no dropout for a deterministic frozen path under .train()
    assert getattr(model.config, "attention_dropout", 0.0) in (0.0, None), "base has attention dropout"
    model.train()
    embed_mod = model.get_input_embeddings()
    H = model.config.hidden_size
    lora_params = [p for p in model.parameters() if p.requires_grad]
    assert len(lora_params) > 0, "no trainable LoRA params"
    print(f"trainable LoRA params: {sum(p.numel() for p in lora_params):,}", flush=True)

    # --- FROZEN adapter (from the plateau-trained Stage A) ---
    st = torch.load(adapter_ckpt, weights_only=False)
    print(f"adapter frozen from {adapter_ckpt}: epoch {st.get('epoch')}, dev_ce {st.get('dev_ce')}", flush=True)
    adapter = Adapter(in_dim=1024, out_dim=H, stride=adapter_stride,
                      target_rms=measure_embedding_rms(embed_mod.weight)).cuda().float()
    adapter.load_state_dict(st["adapter"])   # strict: wrong class/ckpt pairing raises
    adapter.requires_grad_(False); adapter.eval()

    # --- data (10h subset; held-out dev) ---
    devidx = set(json.load(open("/data/dev_split_100h.json"))["dev_indices"])
    train_clips, dev = [], []
    for sh in range(4):
        for it in torch.load(f"{feats_prefix}{sh}.pt", weights_only=False):
            (dev if it["idx"] in devidx else train_clips).append(it)
    assert len(train_clips) >= subset_n, \
        f"only {len(train_clips)} train clips for subset_n={subset_n} (truncated shards?)"
    train_clips = random.Random(seed+1).sample(sorted(train_clips, key=lambda x: x["idx"]), subset_n)
    dev = dev[:dev_n]                               # wider dev -> less noisy early-stop selection
    print(f"train {len(train_clips)} clips | dev {len(dev)}", flush=True)

    opt = torch.optim.AdamW(lora_params, lr=lr_lora)
    steps_per_epoch = max(1, len(train_clips) // batch_clips)
    total_steps = epochs * steps_per_epoch
    WARMUP = min(300, total_steps // 10)

    resume = f"/data/{tag}.pt"
    start_ep, hist, best_metric, no_improve, base_rate = 0, [], 1e9, 0, None
    if os.path.exists(resume):
        r = torch.load(resume, weights_only=False)
        set_peft_model_state_dict(model, r["lora"]); opt.load_state_dict(r["opt"])
        start_ep, hist = r["epoch"], r["hist"]; rng.setstate(r["rng"])
        best_metric, no_improve = r.get("best_metric", 1e9), r.get("no_improve", 0)  # keep best across resume
        base_rate = r.get("base_rate")                   # frozen at run start; must survive retries
        print(f"[resume] epoch {start_ep} (best {best_metric:.4f})", flush=True)
    elif init_lora and os.path.exists(init_lora):        # warm-start once; resume above wins on retry
        set_peft_model_state_dict(model, torch.load(init_lora, weights_only=False)["lora"])
        print(f"[warm-start] LoRA from {init_lora} (fresh optimizer)", flush=True)

    use_wandb = False
    if os.environ.get("WANDB_API_KEY"):
        try:
            import wandb
            rr = wandb.init(entity="diffusion-asr", project="diffusion", name=tag,
                            id=tag, resume="allow", config={"stage": "B", "epochs": epochs})
            use_wandb = True; print(f"[wandb] {rr.url}", flush=True)
        except Exception as e:
            print(f"[wandb] failed: {e}", flush=True)

    def prefix_of(feats):
        return adapter(feats.cuda().float()).to(torch.bfloat16)      # (T', H), adapter frozen

    def ce_through_decoder(h, ids, train_mode, eval_rate=None, eval_block=None):
        # masked CE through the (LoRA) decoder.
        idse = torch.tensor(ids + [EOS_IDS[0]], device="cuda")
        L = idse.shape[0]
        t_rate, loss_m = None, None
        if train_mode:
            if train_mask == "suffix":
                # SDAR-matched conditional (verified vs JetAstra/SDAR training source):
                # clean prefix, block k masked iid at t~U(0,1], future blocks fully masked
                # in the INPUT only; loss on block k's masked tokens, 1/t-weighted, /L.
                BL = 4
                nblk = (L + BL - 1) // BL
                k = int(torch.randint(nblk, (1,)).item())
                t_rate = (1 - 1e-3) * torch.rand(1, device="cuda") + 1e-3
                s0, s1 = k * BL, min((k + 1) * BL, L)
                m = torch.zeros(L, dtype=torch.bool, device="cuda")
                m[s0:s1] = torch.rand(s1 - s0, device="cuda") < t_rate
                if not m[s0:s1].any():
                    m[s0 + int(torch.randint(s1 - s0, (1,)).item())] = True
                loss_m = m.clone()
                m[s1:] = True
            elif curric_frac > 0 and torch.rand(1).item() < curric_frac:
                p_mask = mask_lo + (mask_hi - mask_lo) * torch.rand(1, device="cuda")
                m = torch.rand(L, device="cuda") < p_mask
                if m.sum() == 0: m[torch.randint(L, (1,))] = True
            else:
                # variable t~U(0,1], iid per token (LLaDA forward_process; arXiv:2502.09992)
                p_mask = (1 - 1e-3) * torch.rand(1, device="cuda") + 1e-3
                m = torch.rand(L, device="cuda") < p_mask
                if m.sum() == 0: m[torch.randint(L, (1,))] = True
        elif eval_block is not None:
            # blockwise eval: block at eval_block fully masked, clean prefix, future masked
            s1b = min(eval_block + 4, L)
            m = torch.zeros(L, dtype=torch.bool, device="cuda")
            m[eval_block:] = True
            loss_m = torch.zeros(L, dtype=torch.bool, device="cuda")
            loss_m[eval_block:s1b] = True
        else:
            # eval: fixed (seeded) mask at a given rate -> comparable across epochs
            g = torch.Generator(device="cuda").manual_seed(int(1000*eval_rate) + L)
            m = torch.rand(L, device="cuda", generator=g) < eval_rate
            if m.sum() == 0: m[0] = True
        if loss_m is None:
            loss_m = m
        masked = torch.where(m, torch.full_like(idse, MASK_ID), idse)
        inp = torch.cat([h, embed_mod(masked)], dim=0).unsqueeze(0)
        attn = torch.ones(1, inp.shape[1], device="cuda", dtype=torch.long)
        logits = model(inputs_embeds=inp, attention_mask=attn).logits.float()
        pred = logits[0, h.shape[0]:][loss_m]
        if train_mode and train_mask == "suffix":
            ce_tok = torch.nn.functional.cross_entropy(pred, idse[loss_m], reduction="none")
            return (ce_tok / t_rate).sum() / L
        return torch.nn.functional.cross_entropy(pred, idse[loss_m])

    EVAL_RATES = [0.3, 0.5, 0.7, 0.9, 1.0]
    def evaluate():
        # Early-stop on MULTI-RATE dev-CE: the masked-fill loss averaged over blank rates 0.3..1.0
        # (each seeded per rate, so it's stable across epochs). Unlike the old fixed-50% CE it sees
        # the high-mask regime this retrain targets; unlike running a decode every epoch it's the
        # cheap, standard diffusion-LM validation signal (LLaDA/MDLM early-stop on val loss, not WER).
        # Actual decode WER is measured ONCE at the end via the decode-mode sweep, not per epoch.
        model.eval()
        per_rate = {r: [] for r in EVAL_RATES}
        block_ces = []
        with torch.no_grad():
            for it in dev:
                h = prefix_of(it["features"])
                ids = tok(it["text"], add_special_tokens=False).input_ids
                if eval_mask == "blockwise":
                    L = len(ids) + 1
                    ces_clip = [ce_through_decoder(h, ids, train_mode=False,
                                                   eval_block=k0).item()
                                for k0 in range(0, L, 4)]
                    block_ces.append(sum(ces_clip) / len(ces_clip))
                else:
                    for r in EVAL_RATES:
                        per_rate[r].append(ce_through_decoder(h, ids, train_mode=False, eval_rate=r).item())
        model.train()
        if eval_mask == "blockwise":
            return sum(block_ces)/len(block_ces), {}
        rate_ce = {r: sum(v)/len(v) for r, v in per_rate.items()}
        return sum(rate_ce.values())/len(rate_ce), rate_ce

    # curriculum regression gate: per-rate CE on the warm LoRA BEFORE training, so a checkpoint is
    # accepted only if high-mask CE improves AND low-mask CE has not regressed past baseline. Computed
    # once at the true run start (base_rate is None) and persisted, so a retry does not re-baseline
    # off a partially-trained checkpoint.
    if curric_frac > 0 and base_rate is None:
        base_rate = evaluate()[1]
        print("[baseline] " + " ".join(f"r{int(100*r)}={base_rate[r]:.2f}" for r in base_rate), flush=True)

    for ep in range(start_ep, epochs):
        rng.shuffle(train_clips)
        for si in range(steps_per_epoch):
            gstep = ep*steps_per_epoch + si
            opt.param_groups[0]["lr"] = lr_lora * (min(1.0, (gstep+1)/WARMUP) if gstep < WARMUP
                else (0.1 + 0.9*0.5*(1+math.cos(math.pi*(gstep-WARMUP)/max(1, total_steps-WARMUP)))))
            batch = train_clips[si*batch_clips:(si+1)*batch_clips]
            opt.zero_grad(); loss_sum = 0.0
            for it in batch:
                h = prefix_of(it["features"])
                ids = tok(it["text"], add_special_tokens=False).input_ids
                l = ce_through_decoder(h, ids, train_mode=True)
                (l / len(batch)).backward()
                loss_sum += l.item()
            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            opt.step()
            hist.append(loss_sum/len(batch))
        if (ep+1) % eval_every == 0 or ep+1 == epochs:
            dce, rate_ce = evaluate()
            avg = sum(hist[-steps_per_epoch:])/max(1, len(hist[-steps_per_epoch:]))
            rate_str = " ".join(f"r{int(100*r)}={rate_ce[r]:.2f}" for r in rate_ce)
            print(f"epoch {ep+1:3d}  train {avg:.3f}  dev-CE {dce:.3f} [{rate_str}]", flush=True)
            if use_wandb:
                import wandb; wandb.log({"train_loss": avg, "dev_ce": dce, "epoch": ep+1,
                                        **{f"dev_ce_r{int(100*r)}": rate_ce[r] for r in rate_ce}})
            torch.save({"lora": get_peft_model_state_dict(model), "opt": opt.state_dict(),
                        "epoch": ep+1, "hist": hist, "rng": rng.getstate(),
                        "best_metric": best_metric, "no_improve": no_improve,
                        "base_rate": base_rate}, resume + ".tmp")
            os.replace(resume + ".tmp", resume)
            # default: early-stop on mean multi-rate dev-CE. curriculum: primary = high-mask CE
            # (mean r90,r100), gated so a checkpoint is accepted only if low-mask CE (r30,r50) has
            # not regressed past baseline + 0.05 — this protects the block-decode regime.
            stop_metric = (rate_ce[0.9] + rate_ce[1.0]) / 2 if curric_frac > 0 else dce
            regressed = base_rate is not None and (rate_ce[0.3] > base_rate[0.3] + 0.05
                                                   or rate_ce[0.5] > base_rate[0.5] + 0.05)
            if stop_metric < best_metric - 1e-3 and not regressed:
                best_metric = stop_metric; no_improve = 0
                torch.save({"lora": get_peft_model_state_dict(model), "epoch": ep+1,
                            "dev_ce": dce, "stop_metric": stop_metric}, f"/data/{tag}_best.pt.tmp")
                os.replace(f"/data/{tag}_best.pt.tmp", f"/data/{tag}_best.pt")
            else:
                no_improve += 1
                if patience and no_improve >= patience:
                    print(f"[early-stop] no accepted improvement for {patience} (best {best_metric:.3f})", flush=True)
                    vol.commit(); break
            vol.commit()

    fce, frate = evaluate()
    if not os.path.exists(f"/data/{tag}_best.pt"):       # gate never accepted -> keep the final epoch
        print("[warn] no checkpoint accepted by the gate; saving the final epoch as best", flush=True)
        torch.save({"lora": get_peft_model_state_dict(model), "epoch": epochs, "dev_ce": fce},
                   f"/data/{tag}_best.pt")
    out = {"tag": tag, "best_dev_ce": best_metric, "final_dev_ce": fce,
           "final_rate_ce": {f"r{int(100*r)}": frate[r] for r in frate}}
    with open(f"/data/{tag}_result.json", "w") as fp:
        json.dump(out, fp, indent=2)
    vol.commit()
    print(json.dumps(out, indent=2), flush=True)
    return out


@app.local_entrypoint()
def stageB_sft():
    # LoRA stage of the corrected-recipe retrain ("0.6B done right" step 4b): suffix
    # train mask + blockwise eval (same recipe as the adapter stage), champion LoRA
    # config (r16/a32/dropout 0.0), adapter FROZEN from the sft06b best checkpoint.
    # BEFORE LAUNCH: set adapter_ckpt + adapter_stride per the sft06b/probe outcome.
    # MUST launch with `modal run --detach`.
    fc = train.spawn(tag="stageB_sft06b", epochs=25, subset_n=2850, lr_lora=1e-4,
                     batch_clips=8, eval_every=1, patience=4,
                     adapter_ckpt="/data/ctc_sft06b_best.pt", adapter_stride=2,
                     train_mask="suffix", eval_mask="blockwise", lora_dropout=0.0)
    print(f"spawned stageB_sft06b server-side: {fc.object_id}")


@app.local_entrypoint()
def lora30h():
    # FINAL from-scratch 30h — STAGE 3: LoRA on the frozen decoder, corrected suffix recipe,
    # adapter FROZEN from sft30h (r16/a32/dropout0). Launch ONLY after sft30h fully completes.
    # modal run --detach modal_apps/stage_b.py::lora30h
    fc = train.spawn(tag="lora30h", epochs=25, subset_n=8550, lr_lora=1e-4,
                     batch_clips=8, eval_every=1, patience=4,
                     adapter_ckpt="/data/ctc_sft30h_best.pt", adapter_stride=2,
                     train_mask="suffix", eval_mask="blockwise", lora_dropout=0.0, dev_n=128)
    print(f"spawned lora30h server-side: {fc.object_id}")


@app.local_entrypoint()
def stageB_40h():
    # 40h data-scaling DE-RISK: LoRA (the diagnosed reader bottleneck)
    # trained on 40h = 11400 clips vs the 10h-corrected smoke test (8.20) and champion (8.40).
    # Champion/smoke adapter FROZEN (ctc_sft06b_best), corrected recipe (suffix/blockwise),
    # r16 — single variable = LoRA training data (10h->40h). Lower bound on the 100h benefit
    # (does NOT scale the adapter). Verdict: WER meaningfully < 8.20 => data helps the reader
    # => 100h justified; flat => reconsider before the big spend. MUST launch --detach.
    fc = train.spawn(tag="stageB_40h", epochs=25, subset_n=11400, lr_lora=1e-4,
                     batch_clips=8, eval_every=1, patience=4,
                     adapter_ckpt="/data/ctc_sft06b_best.pt", adapter_stride=2,
                     train_mask="suffix", eval_mask="blockwise", lora_dropout=0.0)
    print(f"spawned stageB_40h server-side: {fc.object_id}")


@app.local_entrypoint()
def stageB():
    print(train.remote(tag="stageB", epochs=25, subset_n=2850, lr_lora=1e-4,
                       batch_clips=8, eval_every=1, patience=4))


@app.local_entrypoint()
def stageB_var():
    # Stage B LoRA retrained with a VARIABLE mask rate, on the FROZEN already-grounded adapter
    # (ctc_ctc_stageAce_best.pt). From-scratch variable Stage A can't ground at 10h, so we reuse
    # the grounding we already have and change ONLY the LoRA's mask schedule (the proven Stage B
    # recipe, one knob). Early-stop on multi-rate dev-CE; decode modes swept once at the end.
    # .spawn() = fire-and-forget: the function runs fully server-side on Modal, so this machine
    # can sleep / lose network / shut down and the run continues (monitor via W&B). retries=3 on
    # the function auto-recovers from any preemption via the per-epoch resume checkpoint.
    fc = train.spawn(tag="stageBvar", epochs=25, subset_n=2850, lr_lora=1e-4,
                     batch_clips=8, eval_every=1, patience=5,
                     adapter_ckpt="/data/ctc_ctc_stageAce_best.pt")
    print(f"spawned stageBvar server-side (network-independent): {fc.object_id}")


@app.local_entrypoint()
def stageB_curriculum():
    # Stage B continued from the variable-mask checkpoint with a high-mask curriculum: 70% of
    # clips draw t~U(0.7,1.0), 30% stay U(0,1] so the block-decode (low-mask) regime is preserved.
    # Lower LR (fine-tune a converged LoRA), warm-started from stageBvar_best.pt, adapter frozen.
    # Early-stop on high-mask dev-CE, gated on no low-mask regression. .spawn() = server-side,
    # network-independent; retries=3 resumes from the per-epoch checkpoint on any preemption.
    fc = train.spawn(tag="stageBcur", epochs=15, subset_n=2850, lr_lora=3e-5,
                     batch_clips=8, eval_every=1, patience=4,
                     adapter_ckpt="/data/ctc_ctc_stageAce_best.pt",
                     init_lora="/data/stageBvar_best.pt",
                     mask_lo=0.7, mask_hi=1.0, curric_frac=0.7)
    print(f"spawned stageBcur server-side (network-independent): {fc.object_id}")
