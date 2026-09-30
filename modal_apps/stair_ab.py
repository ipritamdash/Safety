"""stair_ab.py — the attention-convention A/B: staircase-trained LoRA vs the champion.

Question: does training under SDAR's NATIVE block-causal (staircase) attention — the
convention every inference engine implements — cost or gain quality vs our full-
bidirectional convention? (FINDINGS §23: current checkpoints collapse under staircase
because they were trained bidirectional; this tests the fix at the training side.)

Design (single variable vs lora30h): identical data (8550 clips), epochs (25), LR,
batch, patience, suffix recipe, blockwise eval, dev_n=128, frozen sft30h adapter —
ONLY the attention mask changes: block-causal staircase, blocks of 4 aligned from
absolute position 0, audio prefix right-padded to a block boundary with newline
embeddings (mirrors mandatory engine-side padding). Under staircase the suffix
conditional IS the engine denoise conditional (future blocks invisible by mask — the
old future-mask-leak is structurally gone).

Then, in the SAME job (laptop-proof), decode dev-300 under staircase block-4 (the
engine default) and report raw/norm WER.

Read: stair WER ~= champion band -> convention switch is cheap; engines unlock; 100h
can train native. Much worse -> native costs quality OR the bidirectionally-trained
adapter mismatches a staircase reader (mixed-convention confound — the adapter stays
frozen from sft30h; a full staircase chain would be the clean follow-up).

Reference points (verified 2026-07-30): CURRENT champion lora30h_lossfix_v3 ep15 =
5.74 raw / 5.39 norm on dev-300 block-2, and 6.05 norm on FULL test-clean block-2.
(50-clip probe, kernel-matched).

Artifacts: /data/lorastair_best.pt, lorastair_result.json, stair30h_b4_result.json.
Run:  modal run --detach modal_apps/stair_ab.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import os
import modal

img = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers==4.52.3", "accelerate", "huggingface_hub",
                 "safetensors", "sentencepiece", "peft", "numpy", "wandb", "einops",
                 "jiwer", "whisper_normalizer")
    .add_local_python_source("qwen_sdar")
)
app = modal.App("qwen-sdar-stairab")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)

# ---------------------------------------------------------------------------------------------
# GPU SELECTION — set SDAR_GPU to switch hardware WITHOUT editing code:
#     SDAR_GPU=A100 modal run --detach ...     (default here)
#     SDAR_GPU=A10G modal run --detach ...     (the cheaper original)
# Modal evaluates this decorator at IMPORT time on the LOCAL side, so the value is baked into
# the function spec sent to Modal. It changes ONLY the hardware -- same ops, same precision,
# same code path -- so results remain comparable across it.
# TIMEOUT scales with the GPU: a faster device needs less wall clock, but the timeout must never
# be tighter than the slowest device we might switch back to, or a switch to A10G silently
# starts hitting it. So the timeout is set for the SLOW case and left alone.
_GPU = os.environ.get("SDAR_GPU", "A100")
# ---------------------------------------------------------------------------------------------


BL = 4                       # staircase granularity = loss block = engine default
TOKEN_BUDGET = 160


def _wer(ref, hyp):
    r, h = ref.split(), hyp.split()
    d = [[0]*(len(h)+1) for _ in range(len(r)+1)]
    for i in range(len(r)+1): d[i][0] = i
    for j in range(len(h)+1): d[0][j] = j
    for i in range(1, len(r)+1):
        for j in range(1, len(h)+1):
            d[i][j] = min(d[i-1][j]+1, d[i][j-1]+1, d[i-1][j-1]+(r[i-1] != h[j-1]))
    return d[len(r)][len(h)]/max(1, len(r))


# TIMEOUT = 24h, which is MODAL'S HARD MAXIMUM (86400s). I briefly raised this to 36h to give
# headroom against a ~24.2h estimate; Modal rejected the launch outright ("Timeout must be
# between 10s and 86400s"). That estimate was for A10G anyway -- on A100 this stage is ~8.4h,
# so 24h is ample and the headroom was solving a problem that no longer existed.
# If a run ever genuinely needs more than 24h, the answer is retries + per-epoch resume (both
# already in place), not a larger timeout, because a larger timeout is not available.
@app.function(image=img, gpu=_GPU, timeout=24*3600, volumes={"/data": vol},
              memory=32768, secrets=[modal.Secret.from_name("wandb")], retries=6)
def stair_train_eval(tag="lorastair", epochs=15, subset_n=8550, lr_lora=1e-4,
                     batch_clips=8, patience=3, seed=0,
                     adapter_ckpt="/data/ctc_sft30h_best.pt", dev_n=128,
                     discrete_mask=False, block_norm=False, eos_pad=False, dev_sample=False,
                     force_full=0.0, dev_clean_n=0, keep_all=False,
                     weight_decay=1e-2, subset_seed=None,
                     sdar_variant="b4", bl=0):
    # sdar_variant: "b4" (default, the champion base) or "b32" (JetLM's block-32 conversion --
    # the speed-ladder L3 base). bl: 0 = keep the module default BL; otherwise override the
    # staircase width. The two travel together for L3 (b32 + bl=32): the width cliff showed
    # decode width is bounded by TRAINING width, so a wide-decode run must supervise wide.
    # subset_seed decoupled from seed, matching stage_ctc. Previously this file hardcoded
    # random.Random(seed+1), so a multi-seed study that varied subset_seed upstream would have
    # silently desynchronised the LoRA subset from the SFT one. Defaults to seed => byte-identical.
    # keep_all: retain EVERY epoch instead of the top-K by dev-CE.
    # WHY. dev-CE is teacher-forced and measured to rank checkpoints in inverted order, yet it
    # made two IRREVERSIBLE decisions: which epochs exist (patience) and which survive (top-K
    # pruning, which calls os.remove). Verified on the run that produced the current best model:
    # cand14 ranked 5 of 14 by dev-CE -- it occupied the LAST retained slot. Had the configured
    # 25 epochs actually run, more epochs would have competed for those five slots and the 5.43%
    # checkpoint would very likely have been deleted.
    # A LoRA checkpoint is ~67MB; 25 epochs is ~1.7GB on a volume. There is no storage argument
    # for gating retention behind a metric we have documented as blind.
    # PRINCIPLE: a metric you do not trust may RANK. It must never DELETE.
    # dev_clean_n>0 -> evaluate on LibriSpeech dev-clean instead of the split from
    # dev_split_100h.json, whose 178 speakers are ALL present in training (dev_overlap.json).
    # SFT already selects on dev-clean; leaving this stage on the overlapping split would make
    # the chain inconsistent and would let a speaker-memorising epoch rank highest.
    # dev-clean is stored SPEAKER-ORDERED, so it is stratified, never sliced.
    # discrete_mask / block_norm / eos_pad: all default OFF -> the loss is byte-identical to the
    # recipe that produced the THEN-champion at 7.29% (historical; the current champion is
    # lora30h_lossfix_v3 at 6.05% on FULL test-clean, and a challenger sits at 5.79% pending
    # significance -- see eval/results.md). Each flag targets a MEASURED defect in the objective:
    #   discrete_mask -> n~U{1..w}, weight w/n   (replaces t~U(0,1]+forced-nonempty+1/t, which puts
    #                    66% of loss weight on the n=1 conditional and 11% on the fully-masked one
    #                    that decode actually starts from; per-sample weight peaks near 1000)
    #   block_norm    -> divide by the sampled block width, not L (removes a 4-8x length bias)
    #   eos_pad       -> pad targets to a multiple of BL with EOS so post-EOS slots are trained
    #                    (decode always materialises a full block; training never did)
    # The eval path (train_mode=False) is untouched by all three, so dev-CE stays comparable.
    import os, json, math, random, torch, jiwer
    if subset_seed is None:
        subset_seed = seed         # decoupled from `seed`, matching stage_ctc
    nonfinite = 0                  # cumulative; a per-epoch reset would hide a burst that
                                   # straddles an epoch boundary
    from whisper_normalizer.english import EnglishTextNormalizer
    from peft import (LoraConfig, get_peft_model, get_peft_model_state_dict,
                      set_peft_model_state_dict)
    from qwen_sdar.sdar import (load_patched_sdar, SDAR_REPO_B4, SDAR_REVISION_B4,
                                SDAR_REPO, SDAR_REVISION, MASK_ID, EOS_IDS)
    from qwen_sdar.adapter import Adapter, measure_embedding_rms

    global BL
    if bl:
        BL = int(bl)               # every loss/eval/decode site below reads the module global
    assert sdar_variant in ("b4", "b32"), f"unknown sdar_variant {sdar_variant!r}"
    _repo, _rev = ((SDAR_REPO, SDAR_REVISION) if sdar_variant == "b32"
                   else (SDAR_REPO_B4, SDAR_REVISION_B4))
    print(f"[base] {_repo} @ {_rev[:8]}  staircase BL={BL}", flush=True)

    torch.manual_seed(seed); rng = random.Random(seed)

    model, tok = load_patched_sdar(device="cuda", dtype=torch.bfloat16,
                                   repo=_repo, revision=_rev)
    model.config.fuse_cross_entropy = False
    model.requires_grad_(False)
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    model.train()
    embed_mod = model.get_input_embeddings()
    H = model.config.hidden_size
    lora_params = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable LoRA params: {sum(p.numel() for p in lora_params):,}", flush=True)

    st = torch.load(adapter_ckpt, weights_only=False)
    a_kind = st.get("adapter_kind", "conv"); a_stride = st.get("adapter_stride", 2)  # back-compat: old ckpts = conv/2
    adapter = Adapter(in_dim=1024, out_dim=H, stride=a_stride, adapter_kind=a_kind,
                      target_rms=measure_embedding_rms(embed_mod.weight)).cuda().float()
    adapter.load_state_dict(st["adapter"])
    adapter.requires_grad_(False); adapter.eval()
    print(f"adapter frozen from {adapter_ckpt} (ep {st.get('epoch')}, kind={a_kind}, stride={a_stride})", flush=True)

    devidx = set(json.load(open("/data/dev_split_100h.json"))["dev_indices"])
    train_clips, dev = [], []
    for sh in range(4):
        for it in torch.load(f"/data/feats100h_shard{sh}.pt", weights_only=False):
            (dev if it["idx"] in devidx else train_clips).append(it)
    if subset_n:                                          # subset_n=0 -> use ALL train clips (100h)
        train_clips = random.Random(subset_seed+1).sample(
            sorted(train_clips, key=lambda x: x["idx"]), subset_n)
    # DEFAULT = the champion's exact selection (first-N-by-index). `dev_sample=True` switches to a
    # random subset, which is a BETTER dev but a SECOND variable: the two subsets share only 43 of
    # 128 clips, so dev-CE would not be comparable to the champion's. Gated so the A/B stays clean.
    dev_eval = (random.Random(seed + 2).sample(dev, min(dev_n, len(dev)))
                if dev_sample else dev[:dev_n])
    dev_witness = []
    if dev_clean_n:
        _all = torch.load("/data/dev_clean_feats.pt", weights_only=False)
        _by = {}
        for c in _all:
            _by.setdefault(c["spk"], []).append(c)
        _order = sorted(_by); _sel, _i = [], 0
        while len(_sel) < dev_clean_n:                 # round-robin across speakers
            _added = False
            for k in _order:
                if _i < len(_by[k]):
                    _sel.append(_by[k][_i]); _added = True
                    if len(_sel) >= dev_clean_n: break
            if not _added: break
            _i += 1
        _sp = len({c["spk"] for c in _sel})
        assert _sp >= 10, f"dev-clean slice has only {_sp} speakers -- too few to select on"
        # WITNESS, ported from stage_ctc.py where it already existed. Keep evaluating the OLD
        # speaker-OVERLAPPING dev alongside the disjoint one -- logged, never allowed to select.
        # It is a tripwire: if the two disagree, speaker memorisation is visible in the logs
        # rather than discovered after a failed run. In SFT the two picked DIFFERENT epochs
        # (10 vs 17) and the overlapping set read 0.0107 better on average.
        # LoRA -- the stage that chooses the shipped model -- had no second opinion at all.
        dev_witness = dev_eval
        dev_eval = _sel
        print(f"[devclean] LoRA eval set -> {len(dev_eval)} clips, {_sp} distinct speakers "
              f"(disjoint from train and test). Overlapping dev kept as witness only.",
              flush=True)
    dev300 = sorted(dev, key=lambda x: x["idx"])
    print(f"train {len(train_clips)} | dev-eval {len(dev_eval)} | dev-decode {len(dev300)}",
          flush=True)

    nl_id = tok.encode("\n")[-1]
    device = "cuda"

    def stair_mask(L):
        blk = torch.arange(L, device=device) // BL
        return (blk[None, :] <= blk[:, None])[None, None]     # (1,1,L,L) keep=True

    def prefix_of(feats):
        h = adapter(feats.cuda().float()).to(torch.bfloat16)  # (T',H)
        pad = (-h.shape[0]) % BL
        if pad:                                               # engine-mandated %BL padding
            nl_e = embed_mod(torch.tensor([nl_id], device=device)).to(h.dtype)
            h = torch.cat([h, nl_e.repeat(pad, 1)], dim=0)
        return h

    def ce_stair(h, ids, train_mode, eval_block=None):
        # suffix conditional under STAIRCASE attention: clean prefix, block k masked at
        # t~U(0,1], loss on block k's masked tokens, 1/t-weighted, /L. Future blocks are
        # invisible by the mask itself (engine conditional exactly).
        # FIX-2 (eos_pad): pad the target to a multiple of BL with EOS so post-EOS slots are
        # TRAINED. Without this the last block is partial (s1=min(.,L)), so for ~75% of clips the
        # model never sees a position after EOS -- yet decode always materialises a full block.
        tgt = ids + [EOS_IDS[0]]
        # IMPORTANT: pad ONLY in train mode. Applying it at eval would (a) score extra EOS-padding
        # blocks the champion's eval never scored and (b) desynchronise from evaluate(), which
        # computes its own L = len(ids)+1 (unpadded) to drive the eval_block loop. dev-CE must stay
        # bit-comparable to the champion's, so the eval target is left exactly as before.
        if eos_pad and train_mode:
            tgt = tgt + [EOS_IDS[0]] * ((-len(tgt)) % BL)
        idse = torch.tensor(tgt, device=device)
        L = idse.shape[0]
        t_rate, loss_m = None, None
        if train_mode:
            nblk = (L + BL - 1) // BL
            k = int(torch.randint(nblk, (1,)).item())
            s0, s1 = k * BL, min((k + 1) * BL, L)
            m = torch.zeros(L, dtype=torch.bool, device=device)
            if discrete_mask:
                # FIX-1 (discrete_mask): sample n ~ Uniform{1..w} masked tokens and weight w/n.
                # The continuous t~U(0,1] + forced-nonempty + 1/t scheme puts 66% of all loss
                # weight on the EASIEST conditional (n=1) and only 11% on the fully-masked one
                # that every decode block starts from; 20% of draws hit the forced-nonempty valve
                # yet carry 55% of the weight, and per-sample weight reaches ~1000 (measured).
                w = s1 - s0
                # force_full: on a fraction of samples, mask the WHOLE block (n=w). This is the
                # arXiv:2607.13013 recipe -- they hit 6.6% test-clean and report the same problem
                # (with visible clean context the frozen text prior explains it, so "the gradient
                # asking the model to use audio is diluted"); their fix is to "force gamma=1 on a
                # fraction of batches, where the audio is the ONLY source of information".
                # Uniform-n (force_full=0) is the principled ELBO estimator; this is the
                # empirically-validated one. n=w is also exactly what every decode block starts from.
                if force_full > 0 and float(torch.rand(1).item()) < force_full:
                    n = w
                else:
                    n = int(torch.randint(w, (1,)).item()) + 1      # n in 1..w, uniform
                sel = torch.randperm(w, device=device)[:n]
                m[s0 + sel] = True
                t_rate = torch.tensor([n / w], device=device)       # weight w/n == 1/t_rate
            else:
                t_rate = (1 - 1e-3) * torch.rand(1, device=device) + 1e-3
                m[s0:s1] = torch.rand(s1 - s0, device=device) < t_rate
                if not m[s0:s1].any():
                    m[s0 + int(torch.randint(s1 - s0, (1,)).item())] = True
            loss_m = m.clone()
            m[s1:] = True          # future masked in INPUT (invisible under staircase anyway)
        else:
            s1b = min(eval_block + BL, L)
            m = torch.zeros(L, dtype=torch.bool, device=device)
            m[eval_block:] = True
            loss_m = torch.zeros(L, dtype=torch.bool, device=device)
            loss_m[eval_block:s1b] = True
        masked = torch.where(m, torch.full_like(idse, MASK_ID), idse)
        inp = torch.cat([h, embed_mod(masked)], dim=0).unsqueeze(0)
        am = stair_mask(inp.shape[1])
        logits = model(inputs_embeds=inp, attention_mask=am).logits.float()
        pred = logits[0, h.shape[0]:][loss_m]
        if train_mode:
            ce_tok = torch.nn.functional.cross_entropy(pred, idse[loss_m], reduction="none")
            # FIX-1b (block_norm): normalise by the SAMPLED BLOCK's width, not the full transcript
            # length L. Only 1 of nblk blocks is supervised per step, so dividing by L makes the
            # expected per-clip weight ~1/L: a median clip (L=42) gets 0.24x the gradient of a
            # short one (L=10), and L=80 gets 0.12x (measured). CORRECTION (checked against the SDAR paper,
            # arXiv 2510.06303, on 2026-08-01): the text that stood here claimed "SDAR's own
            # recipe divides by the supervised token count because it supervises ALL blocks in
            # one forward". THAT IS FALSE. Eq. 5 samples ONE block per sequence -- `b ~ U[1,B]`
            # -- and Sec 3.1 denoises it "conditioned on the preceding CLEAN blocks b_<k" under
            # block-wise causal attention. So our one-sampled-block / clean-history / 1-over-t
            # setup MATCHES the reference recipe on all four axes.
            # SECOND CORRECTION (2026-08-01, same day): the fix above then OVER-corrected, adding
            # that "supervise every block for ~11x more signal per forward would be a DEVIATION
            # that destroys the clean-history conditioning decode relies on". THAT IS ALSO FALSE.
            # Block Diffusion (arXiv:2503.09573, ICLR 2025) supervises ALL blocks in one pass by
            # concatenating a noisy and a clean copy under a custom mask, so each noisy block
            # attends to the CLEAN copies of preceding blocks -- the identical conditional to the
            # one trained here. No mismatch. And the cost is small: the audio prefix dominates and
            # is not duplicated (204 -> 248 positions, +22%, for ~11x supervised tokens).
            # It is unimplemented for ENGINEERING reasons (explicit position_ids so both copies
            # share RoPE; a hand-built 4D mask where an off-by-one silently leaks a block's own
            # clean copy; re-deriving 1/t and block_norm as an average over blocks) -- NOT because
            # it is impossible. Treat it as an untested efficiency lever, not a rejected design.
            # The paper's loss carries NO denominator beyond 1/t; `block_norm` is OUR addition,
            # kept because it removes the measured length bias described just above.
            denom = float(s1 - s0) if block_norm else float(L)
            return (ce_tok / t_rate).sum() / denom
        return torch.nn.functional.cross_entropy(pred, idse[loss_m])

    def _mean_block_ce(clips_):
        block_ces = []
        with torch.no_grad():
            for it in clips_:
                h = prefix_of(it["features"])
                ids = tok(it["text"], add_special_tokens=False).input_ids
                L = len(ids) + 1
                ces = [ce_stair(h, ids, train_mode=False, eval_block=k0).item()
                       for k0 in range(0, L, BL)]
                block_ces.append(sum(ces) / len(ces))
        return sum(block_ces) / len(block_ces)

    def evaluate():
        model.eval()
        dce_ = _mean_block_ce(dev_eval)
        wit_ = _mean_block_ce(dev_witness) if dev_witness else None
        model.train()
        return dce_, wit_

    # WEIGHT DECAY, made explicit. This was `AdamW(lora_params, lr=lr_lora)` with no
    # weight_decay, so torch's default 1e-2 has been decaying every LoRA matrix in every run.
    # peft's default LoRA has no biases and lora_A/lora_B are both 2-D, so the 1-D exclusion
    # used in stage_ctc is a no-op here -- the fix is that the value is now CHOSEN and RECORDED
    # rather than inherited. Default keeps 1e-2, so behaviour is unchanged.
    _dec = [q for q in lora_params if q.ndim >= 2]
    _nod = [q for q in lora_params if q.ndim < 2]
    opt = torch.optim.AdamW(
        [g for g in ({"params": _dec, "lr": lr_lora, "weight_decay": weight_decay},
                     {"params": _nod, "lr": lr_lora, "weight_decay": 0.0}) if g["params"]])
    print(f"[optim] weight_decay={weight_decay} on {sum(q.numel() for q in _dec):,} matrix "
          f"params; 0.0 on {sum(q.numel() for q in _nod):,} others", flush=True)
    steps_per_epoch = max(1, len(train_clips) // batch_clips)
    total_steps = epochs * steps_per_epoch
    WARMUP = min(300, total_steps // 10)

    resume = f"/data/{tag}.pt"
    start_ep, hist, best_metric, no_improve = 0, [], 1e9, 0
    KEEP_TOPK = 5          # retain the top-5 CE epochs so selection can be done by DECODING.
                           # 5 not 3: the trigger metric is teacher-forced CE, which is blind
                           # to termination (it called a -1.24 WER gain a "tie"), so widen the
                           # shortlist rather than trust it to rank precisely.
    # B8 FIX: cand was initialised here and never restored, while best_metric/no_improve were.
    # With retries=6 a resumed run started a SECOND independent top-K pool, never pruned the
    # pre-resume files, and the retained set became a union of two top-5s rather than the global
    # top-5. Verified that lora30h_blank ran epochs 1-14 with no restart, so the cand8/9/10/14
    # shortlist is genuine -- but the bug was live.
    cand = []              # [(dev_ce, epoch)] -- see CANDIDATE RETENTION in the epoch loop
    if os.path.exists(resume):
        r = torch.load(resume, weights_only=False)
        # OBJECTIVE-COLLISION GUARD (mirrors stage_ctc.py's attn_mode assert): a retry must never
        # resume a checkpoint trained under a DIFFERENT loss, or the run silently mixes objectives
        # and its comparison to the champion is void. Old ckpts predate the key -> treat as all-off.
        want = {"discrete_mask": discrete_mask, "block_norm": block_norm, "eos_pad": eos_pad,
                "dev_sample": dev_sample, "force_full": force_full,
                "sdar_variant": sdar_variant, "bl": BL}
        got = r.get("objective", {"discrete_mask": False, "block_norm": False, "eos_pad": False,
                                  "dev_sample": False})
        got.setdefault("dev_sample", False)   # ckpts written before dev_sample existed
        got.setdefault("force_full", 0.0)     # ckpts written before force_full existed
        got.setdefault("sdar_variant", "b4")  # ckpts written before the b32 option existed
        got.setdefault("bl", 4)
        assert got == want, (
            f"objective mismatch on resume for tag '{tag}': checkpoint={got} requested={want}. "
            "Use a fresh tag or delete the checkpoint -- refusing to mix objectives.")
        # B9 FIX. The guard above validated the OBJECTIVE and nothing else -- not adapter_ckpt,
        # which is this run's only independent variable (see the lora30h_blank docstring: "the ONLY
        # change is which adapter it reads"). A same-tag relaunch could swap the adapter, or the
        # eval set (dev_n / dev_clean_n), while best_metric is restored across the change -- so a
        # restored best-CE computed on one eval set would then be compared against evals on
        # another. That is the exact hazard stage_ctc.py documents in prose for dev sampling.
        # `epochs` sets total_steps, which is the COSINE DENOMINATOR (:317-319, :400-401).
        # Resuming the same tag with a different epochs count moves the LR schedule under
        # already-completed steps -- e.g. 15 -> 25 jumps the multiplier back up mid-run, with no
        # log line. `subset_seed` selects WHICH 8550 clips train (:160-161), so changing it swaps
        # the training set while best_metric is carried across. `weight_decay` is doubly unsafe:
        # unguarded here AND silently overwritten by opt.load_state_dict below. HANDOVER warns a
        # human not to change epochs on a failover relaunch; this makes the code enforce it.
        _MUST = {"adapter_ckpt": adapter_ckpt, "dev_n": dev_n, "dev_clean_n": dev_clean_n,
                 "subset_n": subset_n, "lr_lora": lr_lora, "batch_clips": batch_clips,
                 "seed": seed, "epochs": epochs, "subset_seed": subset_seed,
                 "weight_decay": weight_decay}
        _old = r.get("run_config")
        if _old is not None:
            _d = {k: (_old.get(k), v) for k, v in _MUST.items() if k in _old and _old[k] != v}
            assert not _d, (f"resume config collision for tag '{tag}': {_d} (old, new). "
                            f"best_metric is restored across resumes, so this would compare a "
                            f"best score from one setup against evals from another. Fresh tag.")
            # Keys the checkpoint PREDATES cannot be validated. Say so out loud rather than
            # reporting a clean resume -- a checkpoint written before `epochs` was guarded is
            # exactly the case where an operator most needs to re-check it by hand.
            _un = [k for k in _MUST if k not in _old]
            if _un:
                print(f"[resume] WARNING: checkpoint predates these guards, NOT validated: "
                      f"{_un}. Requested now: {({k: _MUST[k] for k in _un})}. Verify by hand "
                      f"that they match the ORIGINAL launch, especially `epochs`.", flush=True)
        set_peft_model_state_dict(model, r["lora"]); opt.load_state_dict(r["opt"])
        start_ep, hist = r["epoch"], r["hist"]; rng.setstate(r["rng"])
        nonfinite = int(r.get("nonfinite", 0))
        if r.get("torch_rng") is not None:
            torch.set_rng_state(r["torch_rng"].cpu().to(torch.uint8))
        if r.get("cuda_rng") is not None and torch.cuda.is_available():
            _cr = [x.cpu().to(torch.uint8) for x in r["cuda_rng"]]
            if len(_cr) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all(_cr)
        best_metric, no_improve = r.get("best_metric", 1e9), r.get("no_improve", 0)
        cand = [tuple(x) for x in r.get("cand", [])]        # B8: restore the top-K pool
        print(f"[resume] epoch {start_ep} (best {best_metric:.4f}) objective={got}", flush=True)

    use_wandb = False
    if os.environ.get("WANDB_API_KEY"):
        try:
            import wandb
            rr = wandb.init(entity="diffusion-asr", project="diffusion", name=tag,
                            id=tag, resume="allow",
                            config={"stage": "stair-AB", "epochs": epochs,
                                    # objective provenance: without these a future reader cannot
                                    # tell which loss produced the run (the whole point of the A/B)
                                    "discrete_mask": discrete_mask, "block_norm": block_norm,
                                    "eos_pad": eos_pad, "dev_sample": dev_sample, "force_full": force_full,
                                    "subset_n": subset_n, "lr_lora": lr_lora,
                                    "adapter_ckpt": adapter_ckpt, "seed": seed, "dev_n": dev_n})
            use_wandb = True; print(f"[wandb] {rr.url}", flush=True)
        except Exception as e:
            print(f"[wandb] failed: {e}", flush=True)

    stopped = False
    for ep in range(start_ep, epochs):
        if stopped:
            break
        rng.shuffle(train_clips)
        clip_hits = clip_steps = 0; gnorm_sum = 0.0   # grad-scale telemetry (see clip_grad_norm_ below)
        for si in range(steps_per_epoch):
            gstep = ep*steps_per_epoch + si
            opt.param_groups[0]["lr"] = lr_lora * (min(1.0, (gstep+1)/WARMUP) if gstep < WARMUP
                else (0.1 + 0.9*0.5*(1+math.cos(math.pi*(gstep-WARMUP)/max(1, total_steps-WARMUP)))))
            batch = train_clips[si*batch_clips:(si+1)*batch_clips]
            opt.zero_grad(); loss_sum = 0.0
            for it in batch:
                h = prefix_of(it["features"])
                ids = tok(it["text"], add_special_tokens=False).input_ids
                l = ce_stair(h, ids, train_mode=True)
                (l / len(batch)).backward()
                loss_sum += l.item()
            # clip_grad_norm_ RETURNS the pre-clip total norm -> log the clip-hit rate. The new
            # objective raises the loss scale ~4.7x at median length (measured), and both
            # lr_lora=1e-4 and this 1.0 threshold were tuned at the OLD scale, so the clip
            # duty-cycle is a confound. Measuring it makes that explicit rather than silent.
            gnorm = float(torch.nn.utils.clip_grad_norm_(lora_params, 1.0))
            clip_hits += int(gnorm > 1.0); clip_steps += 1; gnorm_sum += gnorm
            # NON-FINITE GUARD. clip_grad_norm_ defaults to error_if_nonfinite=False, so one
            # NaN/Inf gradient scales the whole set to NaN and opt.step() poisons the LoRA
            # permanently and silently. The backward runs through a bf16 decoder.
            if not math.isfinite(gnorm):
                nonfinite += 1
                opt.zero_grad(set_to_none=True)
                if nonfinite <= 5 or nonfinite % 50 == 0:
                    print(f"[nonfinite] grad norm {gnorm} -- step SKIPPED "
                          f"({nonfinite} so far)", flush=True)
                hist.append(loss_sum/len(batch))
                continue
            opt.step()
            hist.append(loss_sum/len(batch))
        dce, wit = evaluate()
        avg = sum(hist[-steps_per_epoch:])/max(1, len(hist[-steps_per_epoch:]))
        print(f"epoch {ep+1:3d}  train {avg:.3f}  dev-CE {dce:.3f}  "
              + (f"witnessCE {wit:.3f} (overlap, never selects)  " if wit is not None else "")
              + f"clip {clip_hits}/{clip_steps} ({100.0*clip_hits/max(1,clip_steps):.0f}%)  "
              f"gnorm {gnorm_sum/max(1,clip_steps):.2f}", flush=True)
        if use_wandb:
            import wandb; wandb.log({"train_loss": avg, "dev_ce": dce, "epoch": ep+1,
                                     # nonfinite was counted and reported NOWHERE -- not the
                                     # per-epoch print, not W&B, not either result file. The one
                                     # record was container stdout, which a retries=6 restart
                                     # discards. stage_ctc logs it in both places; this stage,
                                     # which produces the shipped model, was the asymmetric one.
                                     "nonfinite_steps": nonfinite,
                                     "clip_hit_rate": clip_hits/max(1,clip_steps),
                                     "grad_norm_mean": gnorm_sum/max(1,clip_steps),
                                     **({"witness_overlap_ce": wit} if wit is not None else {})})
        # objective provenance: a checkpoint must record WHICH loss produced it, or a future
        # comparison against the champion is silently confounded.
        obj = {"discrete_mask": discrete_mask, "block_norm": block_norm, "eos_pad": eos_pad,
               "dev_sample": dev_sample, "force_full": force_full,
               # base-model + width provenance: a b32/BL-32 checkpoint under a b4 tag would
               # silently confound every comparison (and the resume guard now catches a
               # variant flip for free, since `objective` is asserted on resume).
               "sdar_variant": sdar_variant, "bl": BL}
        torch.save({"lora": get_peft_model_state_dict(model), "opt": opt.state_dict(),
                    "epoch": ep+1, "hist": hist, "rng": rng.getstate(),
                    "nonfinite": nonfinite,
                    # torch streams too: every mask draw here is torch-driven, and only the
                    # Python shuffle RNG was checkpointed.
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": (torch.cuda.get_rng_state_all()
                                 if torch.cuda.is_available() else None),
                    "best_metric": best_metric, "no_improve": no_improve,
                    "objective": obj,
                    # B8/B9: persist the top-K pool and the run's own variables so a resume can
                    # restore the pool and VALIDATE the config, instead of silently diverging.
                    # B8: include the epoch being saved. Persisting `cand` before the append
                    # below left a resumed pool missing epoch N while {tag}_cand{N}.pt existed on
                    # disk, invisible to the pruner -- so the retained set could still be a union.
                    "cand": cand + [(dce, ep+1)],
                    "run_config": {"adapter_ckpt": adapter_ckpt, "dev_n": dev_n,
                                   "dev_clean_n": dev_clean_n, "subset_n": subset_n,
                                   "lr_lora": lr_lora, "batch_clips": batch_clips,
                                   "seed": seed, "epochs": epochs,
                                   "subset_seed": subset_seed,
                                   "weight_decay": weight_decay}}, resume + ".tmp")
        os.replace(resume + ".tmp", resume)
        # CANDIDATE RETENTION. dev-CE here is TEACHER-FORCED: every other position is filled
        # from ground truth, so the model never conditions on its own output. It therefore
        # CANNOT observe termination behaviour -- and it duly called a -1.24 WER improvement a
        # tie (0.51251 vs 0.51465). Selecting the single best-CE epoch is selecting with an
        # instrument blind to the thing we were improving.
        # Fix: keep the top-K CE epochs as CANDIDATES instead of overwriting one file, so the
        # final checkpoint can be chosen by actually DECODING them (~$0.35 for K=3) rather than
        # by CE. CE stays as the cheap early-stop trigger, which is all it is fit for.
        cand.append((dce, ep+1))
        cand.sort(key=lambda x: x[0])
        if keep_all or (dce, ep+1) in cand[:KEEP_TOPK]:
            torch.save({"lora": get_peft_model_state_dict(model), "epoch": ep+1,
                        "dev_ce": dce, "objective": obj}, f"/data/{tag}_cand{ep+1}.pt.tmp")
            os.replace(f"/data/{tag}_cand{ep+1}.pt.tmp", f"/data/{tag}_cand{ep+1}.pt")
            if not keep_all:
                for _, e_old in cand[KEEP_TOPK:]:
                    stale = f"/data/{tag}_cand{e_old}.pt"
                    if os.path.exists(stale):
                        os.remove(stale)
        if dce < best_metric - 1e-3:
            best_metric = dce; no_improve = 0
            torch.save({"lora": get_peft_model_state_dict(model), "epoch": ep+1,
                        "dev_ce": dce, "objective": obj}, f"/data/{tag}_best.pt.tmp")
            os.replace(f"/data/{tag}_best.pt.tmp", f"/data/{tag}_best.pt")
        else:
            no_improve += 1
            if patience and no_improve >= patience:
                print(f"[early-stop] best {best_metric:.3f}", flush=True)
                stopped = True
        vol.commit()

    with open(f"/data/{tag}_result.json", "w") as fp:
        json.dump({"tag": tag, "best_dev_ce": best_metric,
                   "nonfinite_steps": nonfinite,
                   "sdar_variant": sdar_variant, "bl": BL}, fp)
    vol.commit()

    # ---- decode dev-300 under STAIRCASE block-4 ----
    # WHICH checkpoint. `_best.pt` is the dev-CE ARGMIN, and dev-CE is measured at Spearman
    # -1.00 against real WER on exactly these LoRA candidates. Under keep_all (patience=0, the
    # p3 configuration) nothing prunes and nothing early-stops, but `_best.pt` is still written
    # at :490-494 -- so loading it here decodes whichever epoch happened to score best on the
    # INVERTED metric. On p3 that was epoch 1 when this was written from epochs 1-3; over 10 epochs
    # dev_ce in fact FALLS (0.627 -> 0.556), so that specific claim is falsified -- but the
    # argument stands: _best.pt is still the dev-CE argmin, chosen by the untrusted metric. Decode
    # would report the least-trained model in the run. Under keep_all the FINAL epoch is the
    # defensible choice; the real selection happens later by DECODING candidates (p4).
    _ck = f"/data/{tag}_cand{epochs}.pt" if (keep_all and os.path.exists(
        f"/data/{tag}_cand{epochs}.pt")) else f"/data/{tag}_best.pt"
    best = torch.load(_ck, weights_only=False)
    set_peft_model_state_dict(model, best["lora"])
    model.eval()
    print(f"[decode] staircase block-{BL}, ckpt {os.path.basename(_ck)} ep {best.get('epoch')}",
          flush=True)
    norm = EnglishTextNormalizer()
    mask_e_row = embed_mod(torch.tensor([[MASK_ID]], device=device))

    @torch.no_grad()
    def stair_decode(pre):
        committed = pre.unsqueeze(0)
        out = []
        for _b in range(TOKEN_BUDGET // BL):
            block_e = mask_e_row.repeat(1, BL, 1).clone()
            btok = [None] * BL
            for _step in range(4):
                cur = torch.cat([committed, block_e], dim=1)
                logits = model(inputs_embeds=cur, attention_mask=stair_mask(cur.shape[1])).logits
                P = committed.shape[1]
                probs = logits[0, P:P + BL].softmax(-1)
                conf, tk = probs.max(-1)
                any_c = False
                for i in range(BL):
                    if btok[i] is None and conf[i].item() > 0.95:
                        btok[i] = tk[i].item(); block_e[0, i] = embed_mod(tk[i:i+1])[0]; any_c = True
                if not any_c:
                    for i in conf.argsort(descending=True).tolist():
                        if btok[i] is None:
                            btok[i] = tk[i].item(); block_e[0, i] = embed_mod(tk[i:i+1])[0]; break
                if all(t is not None for t in btok):
                    break
            cur = torch.cat([committed, block_e], dim=1)
            logits = model(inputs_embeds=cur, attention_mask=stair_mask(cur.shape[1])).logits
            P = committed.shape[1]
            for i in range(BL):
                if btok[i] is None:
                    t = int(logits[0, P + i].argmax())
                    btok[i] = t; block_e[0, i] = embed_mod(torch.tensor([t], device=device))[0]
            committed = torch.cat([committed, block_e], dim=1)
            if any(t in EOS_IDS for t in btok):
                cut = min(i for i, t in enumerate(btok) if t in EOS_IDS)
                out.extend(btok[:cut + 1]); break
            out.extend(btok)
        return out

    pairs = []
    with torch.no_grad():
        for i, it in enumerate(dev300):
            pre = prefix_of(it["features"])
            toks = stair_decode(pre)
            hyp = tok.decode([t for t in toks if t not in EOS_IDS],
                             skip_special_tokens=True).strip()
            pairs.append((it["text"], hyp))
            if (i + 1) % 50 == 0:
                print(f"decode {i+1}/300", flush=True)
    raw_macro = round(100 * sum(_wer(r, h) for r, h in pairs) / len(pairs), 2)
    refs = [norm(r) for r, _ in pairs]; hyps = [norm(h) for _, h in pairs]
    keep = [(r, h) for r, h in zip(refs, hyps) if r.strip()]
    corp = round(jiwer.wer([r for r, _ in keep], [h for _, h in keep]) * 100, 2)
    out = {"raw_macro_wer": raw_macro, "norm_corpus_wer": corp,
           "best_dev_ce": best_metric, "best_epoch": best.get("epoch"),
           "convention": f"staircase block-{BL} train+decode",
           # CURRENT champion, verified 2026-07-30 from lossfix_v3_*_result.json.
           # The previous values here (7.12 / 9.98) were an EARLIER BIDIR model and caused a
           # real misreading of this run's result. Compare on norm, not raw.
           "reference": {"champion_dev300_b2_raw": 5.74, "champion_dev300_b2_norm": 5.39,
                         "champion_testclean_b2_norm": 6.05},
           "samples": [{"ref": r[:80], "hyp": h[:80]} for r, h in pairs[:5]]}
    with open(f"/data/{tag}_b4_result.json", "w") as fp:   # tag-scoped: never overwrites §28
        json.dump(out, fp, indent=2)
    vol.commit()
    print(json.dumps(out, indent=2), flush=True)
    return out


@app.local_entrypoint()
def lora30h_blank():
    """FULL CHAIN, STAGE 3 -- LoRA on the blank-fixed adapter.

    SINGLE VARIABLE vs the 6.05% champion (`lora30h_lossfix_v3`): the ONLY change is which
    adapter it reads. Every LoRA hyperparameter and every objective flag is held identical --
    r16/alpha32, lr 1e-4, batch 8, 25 epochs, patience 4, seed 0, dev_n 128, and
    discrete_mask/block_norm/eos_pad/force_full=0.3 (verified from the champion checkpoint's
    own recorded `objective` dict). So any difference is attributable to the upstream repairs.

      champion adapter: ctc_sft30h_stair_best        (chain built on a CTC blank that could
                                                      never fire: rank 72,770/151,936, 0.00%
                                                      of frames)
      ours:             ctc_sft30h_blank_stair_best  (grounding 0.5156 -> 0.1331; SFT selected
                                                      on 40 speaker-disjoint voices)

    SELECTION -- two deliberate deviations from the champion, both fixing measured defects:
      * dev_clean_n=200: evaluate on LibriSpeech dev-clean, speaker-STRATIFIED to 40 speakers
        x 5 clips. The champion used dev_split_100h.json, whose 178 speakers are ALL in
        training, so it could not see speaker memorisation. SFT already selects this way;
        leaving LoRA on the overlapping split would make the chain internally inconsistent.
      * KEEP_TOPK=5: this stage early-stops on TEACHER-FORCED dev-CE, which is structurally
        blind to termination -- it called the champion's own -1.24 WER improvement a "tie".
        CE is therefore only the cheap TRIGGER; the top-5 CE epochs are retained as candidates
        (`{tag}_cand{N}.pt`) and chosen between by ACTUAL DECODING afterwards, never by CE.
    These change WHICH EPOCH IS KEPT, not how the model trains -- the objective, r, alpha, lr,
    batch, epochs, patience and seed all remain identical to the champion.

    MUST launch with --detach.
    """
    fc = stair_train_eval.spawn(tag="lora30h_blank", epochs=25, patience=4, subset_n=8550,
                                adapter_ckpt="/data/ctc_sft30h_blank_stair_best.pt",
                                dev_n=128, seed=0, lr_lora=1e-4, batch_clips=8,
                                discrete_mask=True, block_norm=True, eos_pad=True,
                                force_full=0.3, dev_clean_n=200)
    print(f"spawned lora30h_blank -> {fc.object_id}")
    print("champion to beat: 6.05% norm corpus WER on FULL test-clean (lora30h_lossfix_v3)")


@app.local_entrypoint()
def l3_b32_lora():
    """SPEED LADDER L3 — LoRA-only retrain on the b32 base for wide-block decoding.

    Gates that earned this spend: L1 PASS (b4/b32 embedding tables median cos 0.999799 —
    the adapter's target space is the same), L2 PASS (champion SFT adapter on the b32 base
    with NO LoRA already tracks transcripts; zeroed audio collapses — 0/50 identical).

    DESIGN. Exactly the champion's stage-3 recipe (p3_lora: epochs 25, patience 0, keep_all,
    dev_clean_n 1000, four objective flags, force_full 0.3, seed/subset_seed 0) with TWO
    coupled changes, which travel together by necessity:
      sdar_variant="b32"  -> JetLM's block-32 conversion of the same 1.7B (pinned revision)
      bl=32               -> staircase/loss width 32. The width cliff (08-04 sweep: b8+ on a
                             b4-trained model mass-produces EMPTY output; 112/114 broken)
                             proved decode width is bounded by TRAINING width. Decoding wide
                             is the entire point of L3, so supervision must be wide.
    Adapter: /data/ctc_p2_sft30h_conv_ep21.pt FROZEN — the champion's own stage-2 pick, the
    same artifact L2 validated on this base.

    SHIP GATE (pre-registered in the master plan): dominate 5.45@16x, or >=2x single-stream
    speed at <=+0.5 WER vs the shipped 4.78@7.0x. Candidates are decoded on full dev-clean
    like every other selection; nothing here selects.

    Cost ~$15 (estimate: champion stage-3 measured ~$20 on faster hardware; A10G is slower
    but cheaper, and BL=32 means ~8x fewer loss blocks per clip at similar tokens).
    MUST launch with --detach, SDAR_GPU=A10G, profile ipritamdash (data lives there).
    """
    fc = stair_train_eval.spawn(tag="l3b32_lora30h", epochs=25, patience=0,
                                subset_n=8550,
                                adapter_ckpt="/data/ctc_p2_sft30h_conv_ep21.pt",
                                dev_n=128, dev_clean_n=1000, seed=0, subset_seed=0,
                                lr_lora=1e-4, batch_clips=8,
                                discrete_mask=True, block_norm=True, eos_pad=True,
                                force_full=0.3, keep_all=True,
                                sdar_variant="b32", bl=32)
    print(f"spawned l3b32_lora30h -> {fc.object_id}")
    print("Every epoch retained as l3b32_lora30h_cand{N}.pt; select by DECODING, never CE.")


@app.local_entrypoint()
def sft_cold_lora():
    """GROUNDING-REDUNDANCY TEST — STAGE 3: LoRA on top of the SFT-cold adapter.

    RESEARCH_LOG.md §6: is Stage 1 (grounding) redundant, since
    Stage 2 (SFT) already runs the same CTC objective internally? SFT-cold trained 40 epochs
    from a randomly initialized adapter (no Stage-1 checkpoint at all) and finished with no
    gate firing. sft_cold_screen.py then decoded 5 candidate epochs (20/25/30/35/40) on 300
    dev-clean clips, 40 speakers, no LoRA -- epoch 40 won at 12.17% (20:14.74, 25:14.03,
    30:12.66, 35:13.03), a clean trend toward the last epoch with no overfitting signal.

    DESIGN. Exactly the champion's stage-3 recipe (p3_lora / l3_b32_lora's own template:
    epochs 25, patience 0, keep_all, dev_clean_n 1000, four objective flags, force_full 0.3,
    seed/subset_seed 0, sdar_variant b4, default BL=4) with ONE variable changed: adapter_ckpt
    points at the SFT-cold winner instead of the champion's warm-started SFT checkpoint.
    Nothing else is tuned -- this is a controlled A/B on grounding, not a LoRA hyperparameter
    search; changing two variables at once would make a win or loss uninterpretable.

    Adapter: /data/sft_cold_candidates/sft30h_cold_ep40.pt FROZEN (screen winner, 12.17%
    no-LoRA WER on 300 dev-clean clips).

    Candidates decoded on full dev-clean like every other selection in this project; nothing
    here selects by dev-CE. Next: decode the winner on full test-clean, paired-bootstrap
    against the champion's cand14 pairs (4.60%).
    """
    fc = stair_train_eval.spawn(tag="sft_cold_lora30h", epochs=25, patience=0,
                                subset_n=8550,
                                adapter_ckpt="/data/sft_cold_candidates/sft30h_cold_ep40.pt",
                                dev_n=128, dev_clean_n=1000, seed=0, subset_seed=0,
                                lr_lora=1e-4, batch_clips=8,
                                discrete_mask=True, block_norm=True, eos_pad=True,
                                force_full=0.3, keep_all=True,
                                sdar_variant="b4")
    print(f"spawned sft_cold_lora30h -> {fc.object_id}")
    print("Every epoch retained as sft_cold_lora30h_cand{N}.pt; select by DECODING, never CE.")


@app.local_entrypoint()
def main():
    # §28 A/B scout (mixed-convention: bidir-SFT adapter). Kept for reproducibility.
    fc = stair_train_eval.spawn()
    print(f"spawned stair_ab (scout) server-side: {fc.object_id}")


@app.local_entrypoint()
def lora30h_stair():
    # FINAL 30h NATIVE — STAGE 2: LoRA under staircase attention, adapter FROZEN from the
    # NATIVE stair-SFT (ctc_sft30h_stair_best), NOT the bidirectional scout adapter. Full
    # 25 epochs / patience 4 (LoRA is epoch-hungry — best-on-final in both prior runs).
    # Fresh tag 'lora30h_stair' — the default main() would re-run the scout and overwrite
    # its artifacts + splice its W&B run. Writes lora30h_stair_best.pt + lora30h_stair_b4_result.json.
    # modal run --detach modal_apps/stair_ab.py::lora30h_stair
    fc = stair_train_eval.spawn(tag="lora30h_stair", epochs=19, patience=4,
                                adapter_ckpt="/data/ctc_sft30h_stair_best.pt")
    print(f"spawned lora30h_stair server-side: {fc.object_id}")


@app.local_entrypoint()
def p3_lora(kind: str = "conv", adapter: str = ""):
    """STAGE 3 — LoRA on the masked-diffusion objective. Produces the candidates we choose from.

    THE TWO CHANGES THAT MATTER, and why they are not preferences.

    patience=0. The champion's LoRA ran with patience=4 on dev-CE. dev-CE stopped it at epoch
    14 -- which turned out to be the BEST model in the run and the last epoch that exists. The
    metric that made that call ranks these checkpoints in INVERTED order against real WER
    (Spearman -1.00 across cand14/cand8/cand9: CE 0.5667/0.5581/0.5573 vs WER 5.60/5.81/5.87),
    and an independent 4th point agrees (100h ep16 had better dev-CE and worse test-clean).
    So the full epoch budget runs.

    keep_all=True. The same metric drove KEEP_TOPK=5 deletion via os.remove. cand14 -- the 5.43%
    model, our current best -- ranked 5 of 14 by dev-CE. It occupied the LAST retained slot, one
    position from deletion. Had the configured 25 epochs actually run, more epochs would have
    competed for those slots and it would very likely have been deleted. Nothing is deleted now.

    THE PRINCIPLE, stated once: a metric you do not trust may RANK. It must never DELETE.
    dev-CE made both irreversible decisions -- which epochs exist, and which survive.

    dev_clean_n=1000, up from the champion's 200. Speaker-disjoint and round-robin stratified
    (dev-clean is stored in speaker order, so a naive slice spans ~2 speakers; a 6-speaker dev
    is what anti-tracked test-clean and confounded the 100h chain). Measured sampling sd (tier1_audit_result.json,
    sd ACROSS DISJOINT SUBSETS) 0.01087 at n=128 -> 0.00337 at n=1024, a ~3.2x reduction. An
    earlier "0.0026 at 1000" here was a PLATEAU sd (epoch-to-epoch scatter within one run),
    which is a different quantity and must not be compared against a sampling sd. The overlapping dev is retained as a non-selecting witness.

    THE FOUR OBJECTIVE FLAGS stay exactly as the champion had them -- discrete_mask, block_norm,
    eos_pad, force_full=0.3. They are the reason stage 3 went 7.29 -> 6.05. Note force_full is a
    silent no-op unless discrete_mask is also set (both files nest it inside that branch), which
    is why both are passed together and never separately.

    SELECTION IS NOT DONE HERE. This stage RANKS by dev-CE for logging only. The winner is
    chosen in stage 4 by DECODING candidates on full dev-clean, which is the only selection rule
    this project has evidence for: it produced cand14 (0 severe pathologies, 5.60 dev-clean),
    which beat the champion on full test-clean by -0.620 points, 95% CI [-0.850, -0.363],
    p < 0.0001. The cheap alternatives were tested and failed -- dev-CE (Spearman -1.00) and the
    one-step canvas proxy (Spearman -0.500, a pre-registered fail, and it was 15x cheaper).

    Cost ~$20 at 12.5 Hz (measured $10.10 at 6.25 Hz, x2 for double the sequence length).
    Requires stage 2. MUST launch with --detach.
    """
    # ADAPTER CHOICE IS EXPLICIT. `_best.pt` is stage 2's dev-CE ARGMIN -- the same metric this
    # docstring spends four paragraphs refusing to let make irreversible decisions. p2_sft runs
    # keep_all=True and retains every epoch as ctc_p2_sft30h_{kind}_ep{N}.pt precisely so that
    # choice stays open; hardcoding _best.pt here would pay for those checkpoints and then
    # ignore them, and would select the adapter feeding a ~$27 LoRA run by the metric measured
    # at Spearman -1.00. Default is _best.pt because SOME default is needed to run at all --
    # override with --adapter once stage 2's per-epoch numbers are visible.
    # REFUSES TO GUESS, like p4_screen. The old default was
    # f"/data/ctc_p2_sft30h_{kind}_best.pt" -- and with ce_weight>0 and stop_metric="auto",
    # stage 2's `_best.pt` is the dev-CE ARGMIN (stage_ctc.py: `stop = dce if ce_weight > 0`).
    # That is the metric measured at Spearman -1.00 against real WER. p2 runs keep_all=True and
    # retains every epoch precisely so this choice stays open; defaulting to the untrusted pick
    # would pay for those checkpoints and then ignore them, and would select the adapter for a
    # ~$21 run using the metric the whole plan is built to avoid. A docstring saying "override
    # this" is not a safeguard when the default is wrong.
    if not adapter:
        print("REFUSING to guess the adapter. Stage 2 keeps every epoch as")
        print(f"  /data/ctc_p2_sft30h_{kind}_ep<N>.pt , each storing dev_wer, dev_ce and")
        print("  witness_overlap_wer. Pick by dev_wer (weak POSITIVE evidence: the blank fix moved")
        print("  it 0.5156->0.1331 and end-to-end 6.05->5.43, same direction), NOT by dev_ce")
        print("  (measured INVERTED, Spearman -1.00). Then pass it:")
        print(f"    modal run --detach modal_apps/stair_ab.py::p3_lora --adapter /data/ctc_p2_sft30h_{kind}_ep<N>.pt")
        print("  This is the plan's weakest link -- no selector here is validated -- so it is a")
        print("  deliberate choice, not a default.")
        return
    fc = stair_train_eval.spawn(tag=f"p3_lora30h_{kind}", epochs=25, patience=0,
                                subset_n=8550, adapter_ckpt=adapter,
                                dev_n=128, dev_clean_n=1000, seed=0, subset_seed=0,
                                lr_lora=1e-4, batch_clips=8,
                                discrete_mask=True, block_norm=True, eos_pad=True,
                                force_full=0.3, keep_all=True)
    print(f"spawned p3_lora30h_{kind} -> {fc.object_id}  (adapter {adapter})")
    print("Every epoch is retained as p3_lora30h_%s_cand{N}.pt -- nothing is pruned." % kind)
    print("NEXT: stage 4 decodes candidates on FULL dev-clean. Do NOT ship the dev-CE best.")
