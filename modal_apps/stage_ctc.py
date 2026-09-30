"""stage_ctc.py — Stage 0 / Stage A: CTC-only adapter grounding (decoder-free).

Grounds the adapter in audio WITHOUT any forward through the frozen 1.7B decoder:
    h      = adapter(features)                 # (T', H)
    logits = (h @ E.T) * s                      # E = frozen token-embedding table, s learnable
    loss   = CTC(log_softmax(logits), transcript_tokens, blank=MASK)
So a step is just a tiny adapter forward + one matmul against the (frozen) embeddings —
~100x cheaper than a decoder step. The learnable scale `s` (as exp(log_s)) fixes the
gradient-starvation: raw adapter output (RMS ~0.03) against RMS-0.03 embeddings gives a
near-uniform softmax and near-zero CTC gradient; `s` sharpens the logits so CTC can learn.

CTC is computed PER CLIP (no padding, no length mask) to eliminate the batched-CTC
length/mask bug class entirely — the clips are short, this is cheap and bulletproof.

Eval metric = CTC-greedy WER (argmax per frame -> collapse repeats -> drop blank), the
number whose flatness hid the earlier failure. Prints a few decoded strings so we can see
whether the greedy output TRACKS the audio (not just differs across clips).

Stage A:  modal run --detach modal_apps/stage_ctc.py::stageA_ce   (2850 clips, CE through the frozen decoder)
"""
import sys
import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import os
import modal

sdar_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers==4.52.3", "accelerate", "huggingface_hub",
                 "safetensors", "sentencepiece", "peft", "numpy", "wandb", "einops")
    .add_local_python_source("qwen_sdar")
)
app = modal.App("qwen-sdar-ctc")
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



def _wer(ref, hyp):
    r, h = ref.split(), hyp.split()
    d = [[0]*(len(h)+1) for _ in range(len(r)+1)]
    for i in range(len(r)+1): d[i][0] = i
    for j in range(len(h)+1): d[0][j] = j
    for i in range(1, len(r)+1):
        for j in range(1, len(h)+1):
            d[i][j] = min(d[i-1][j]+1, d[i][j-1]+1, d[i-1][j-1]+(r[i-1] != h[j-1]))
    return d[len(r)][len(h)]/max(1, len(r))


@app.function(image=sdar_image, gpu=_GPU, timeout=24*3600, volumes={"/data": vol},
              memory=32768, secrets=[modal.Secret.from_name("wandb")], retries=6)
def ground(data_path, tag, epochs, subset_n=0, lr_adapter=3e-4, lr_s=1e-2,
           batch_clips=16, eval_every=5, seed=0, schedule="cosine", patience=0,
           ce_weight=0.0, init_from="", adapter_kind="conv", warm_lr_mult=1.0,
           kill_epoch=0, kill_ce=0.0, eval_mask="multirate", train_mask="variable",
           stop_metric="auto", reset_patience=False, adapter_stride=2, dev_n=24,
           attn_mode="bidir", dev_clean_n=0, aux_phone_w=0.0, freeze_gain=False,
           clip_all=False,
           discrete_mask=False, block_norm=False, eos_pad=False, force_full=0.0,
           subset_seed=None, weight_decay=1e-2, keep_all=False):
    # subset_seed decouples WHICH CLIPS are trained on from the init/data-order seed.
    # `seed` previously drove both (torch.manual_seed, the shuffle, AND the subset sample), so a
    # multi-seed study would vary the training data and the initialisation together -- inflating
    # the nuisance variance in precisely the comparison the study is meant to resolve.
    # Defaults to `seed`, so every existing run reproduces byte-for-byte.
    if subset_seed is None:
        subset_seed = seed
    # ---- STAGE-2 OBJECTIVE FIXES, ported from stair_ab.py (all default OFF) -----------------
    # These four flags took the LoRA stage from 7.29 to 6.05 and were never applied to the stage
    # that trains the audio bridge. Verified 2026-07-30: grep count in this file was 0 for all
    # four, against 10-11 each in stair_ab.py.
    #   block_norm    -> divide the CE by the SAMPLED BLOCK's width, not the full transcript
    #                    length. This is the big one: only ONE block of BL=4 is supervised per
    #                    forward, but the sum was divided by Lt (median 42), so the CE term ran
    #                    ~Lt/BL ~ 10x too small against CTC. The measured "CTC is 70% of the
    #                    gradient" was an artefact of this denominator, not a property of the
    #                    objective -- true per-token CE is ~0.63 nats, not the 0.06 reported.
    #   discrete_mask -> n ~ U{1..w} masked tokens weighted w/n, replacing t~U(0,1] plus the
    #                    forced-nonempty valve, which put 66% of loss weight on the n=1
    #                    conditional -- the case a frozen text prior can solve with almost no
    #                    audio, in the one stage whose entire job is to make audio carry.
    #   force_full    -> mask the WHOLE block on a fraction of samples: the conditional every
    #                    decode block actually starts from.
    #   eos_pad       -> pad targets to a multiple of BL with EOS so post-EOS slots are trained.
    # Default OFF so every existing checkpoint and result stays reproducible.
    # aux_phone_w>0 -> add an AUXILIARY PHONEME CTC head alongside the frozen-E readout.
    # WHY: the E-readout has 151,670 classes and only 10.14% of them are ever seen at 30h, so
    # rare words are built from tokens the classifier has almost no examples of -- the measured
    # cause behind multi-token words failing 12x more often (~45% of remaining error).
    # A ~40-class phone set is densely observed, so it supervises the SAME acoustics with a
    # target the model can actually learn.
    # ONLY LEGAL AT 12.5 Hz: CTC needs frames >= units. Measured frames/unit --
    #   6.25Hz: phonemes p5 0.52, 98.0% of clips INFEASIBLE   -> impossible
    #   12.5Hz: phonemes p5 1.03,  2.8% of clips infeasible    -> workable
    # The aux head is TRAINING-ONLY and discarded at inference, so the adapter output still
    # lives in the decoder's embedding space -- the constraint that makes the whole design work.
    # dev_clean_n>0 -> ALSO evaluate on LibriSpeech dev-clean (2703 clips, 40 speakers,
    # VERIFIED zero speaker overlap with test-clean) and SELECT the best checkpoint on it.
    # Why: the existing dev shares ALL 178 of its speakers with train (dev_overlap.json), so it
    # cannot see speaker overfitting -- the exact failure that broke the 100h chain, whose
    # epoch 16 scored BETTER on that dev and WORSE on test than epoch 11.
    # DUAL-TRACK SAFEGUARD: both dev WERs are always logged, so if they ever disagree about
    # which epoch is best, the divergence is visible immediately instead of after the run. A
    # previous hand-made 6-speaker dev anti-tracked test-clean; this makes a repeat detectable.
    # attn_mode: "bidir" = full bidirectional (all-ones mask) — the historical convention |
    #            "stair" = SDAR-native block-causal staircase (engine convention). Changes
    #                      ONLY the CE-through-decoder forward (train + blockwise eval): 4D
    #                      staircase mask (block 4, from absolute pos 0) + CE-prefix padded
    #                      to a multiple of 4 with newline embeds. CTC/ctc_greedy/manifold
    #                      are decoder-free and untouched. Requires ce_weight>0 + suffix +
    #                      blockwise (asserted). See FINDINGS §28 (staircase A/B).
    # eval_mask:  "multirate" = mean CE over rates 0.3-1.0 (current default) |
    #             "fixed50"   = historical every-other-token mask (e6c1e14) — the
    #                           metric the round-1 gate numbers were calibrated on |
    #             "blockwise" = SDAR-matched: for each 4-token block, CE on that block
    #                           fully masked given CLEAN prefix + fully-masked future —
    #                           deterministic, and exactly the block_decode conditional.
    # train_mask: "variable" = t~U(0,1] per clip (LLaDA) | "fixed50" = historical rand<0.5 |
    #             "suffix"   = SDAR-matched (mask-recipe verdict): pick block k; prefix
    #                          clean, block k masked iid at t~U(0,1], future blocks fully
    #                          masked; loss ONLY on block k's masked tokens, weighted 1/t
    #                          and length-normalized (LLaDA/SDAR NELBO weighting).
    # stop_metric: "auto" = dev-CE if ce_weight>0 else dev-WER (current behavior) |
    #              "manifold" = historical CTC-phase criterion (261ca6c): best ckpt on
    #                           dev-WER, patience counts manifold-cos plateau.
    import os, json, math, random, torch, torch.nn as nn
    from qwen_sdar.sdar import (load_patched_sdar, SDAR_REPO_B4, SDAR_REVISION_B4, MASK_ID)
    from qwen_sdar.adapter import Adapter, measure_embedding_rms

    torch.manual_seed(seed); rng = random.Random(seed)

    # --- decoder + tokenizer. When ce_weight>0 we KEEP the frozen decoder and train the
    #     adapter THROUGH it (masked-block CE) so the adapter learns decoder-readable output
    #     (SLAM-ASR recipe; fixes the CTC-only cosine-0.15 plateau). LoRA stays OFF entirely
    #     -> compliant with the no-joint constraint. When ce_weight==0 it's pure CTC (cheap). ---
    from qwen_sdar.sdar import EOS_IDS
    model, tok = load_patched_sdar(device="cuda", dtype=torch.bfloat16,
                                   repo=SDAR_REPO_B4, revision=SDAR_REVISION_B4)
    embed_mod = model.get_input_embeddings()
    E = embed_mod.weight.detach().float().cuda()   # (V, H)
    rms = measure_embedding_rms(embed_mod.weight)
    H = model.config.hidden_size
    # --- staircase attention helpers (used ONLY on the CE-through-decoder path when
    #     attn_mode=="stair"; always defined, never called in bidir mode) ---
    if attn_mode == "stair":
        assert ce_weight > 0, "attn_mode='stair' requires ce_weight>0 (CE/SFT path)"
        assert train_mask == "suffix" and eval_mask == "blockwise", \
            "attn_mode='stair' requires suffix train mask + blockwise eval (convention coherence)"
    BL_STAIR = 4
    NL_ID = tok.encode("\n")[-1]
    def stair_attn(L):
        blk = torch.arange(L, device="cuda") // BL_STAIR
        return (blk[None, :] <= blk[:, None])[None, None]     # (1,1,L,L) keep=True, block-causal
    def pad_prefix(hb):
        # pad the (bf16) CE prefix to a multiple of BL so text blocks align from abs pos 0
        # (engine-mandated %BL padding). CTC/manifold keep the UNPADDED h.
        pad = (-hb.shape[0]) % BL_STAIR
        if pad:
            nl_e = embed_mod(torch.tensor([NL_ID], device="cuda")).to(hb.dtype)
            hb = torch.cat([hb, nl_e.repeat(pad, 1)], dim=0)
        return hb
    if ce_weight > 0:
        model.config.fuse_cross_entropy = False
        model.requires_grad_(False)                # frozen: grads pass THROUGH to the adapter
        model.eval()
    else:
        del model
        torch.cuda.empty_cache()

    # --- data ---
    if data_path == "64":
        data = torch.load("/data/librispeech_feats.pt", weights_only=False)
        train = data
        dev = data[:8]                        # memorization: eval on training clips
        eval_label = "train"
    else:
        devidx = set(json.load(open("/data/dev_split_100h.json"))["dev_indices"])
        train, dev = [], []
        for sh in range(4):
            for it in torch.load(f"/data/feats100h_shard{sh}.pt", weights_only=False):
                (dev if it["idx"] in devidx else train).append(it)
        if subset_n:
            train = random.Random(subset_seed+1).sample(sorted(train, key=lambda x: x["idx"]),
                                                        subset_n)
        # REVERTED to the champion's exact selection. Changing this mid-chain silently corrupts
        # early-stopping and best-checkpoint choice: best_ce/best_cos are restored on resume from
        # a value computed on the OLD subset and compared against evals on a NEW one, and the
        # attn_mode assert does not cover it. Any better dev sampling must ship on a fresh tag.
        dev = dev[:dev_n]
        eval_label = "dev"
    aux_head = None; ph_lex = None; ph_blank = None
    if aux_phone_w > 0:
        assert adapter_stride == 1, (
            f"aux_phone_w>0 requires adapter_stride=1 (12.5Hz). At stride {adapter_stride} "
            f"98% of clips have fewer frames than phones and CTC is infeasible.")
        _pl = json.load(open("/data/phoneme_lexicon.json"))
        ph_lex = {w: v for w, v in _pl["lex"].items()}
        n_ph = len(_pl["phones"]); ph_blank = n_ph          # appended blank, as for the E head
        aux_head = nn.Linear(H, n_ph + 1).cuda()
        print(f"[auxphone] {n_ph} phones + blank | lexicon {len(ph_lex):,} words | "
              f"weight {aux_phone_w}", flush=True)

    _resume_wer_hist = []
    _resume_skipped = 0
    _resume_nonfinite = 0
    dev_witness = []
    if dev_clean_n:
        _all = torch.load("/data/dev_clean_feats.pt", weights_only=False)
        # STRATIFY BY SPEAKER. dev-clean is stored in SPEAKER ORDER -- taking [:128] yields
        # TWO speakers, i.e. worse than the 6-speaker dev that anti-tracked test-clean and
        # confounded the 100h chain. Round-robin across speakers so the selection set spans
        # all 40 voices, which is the entire reason for using this set.
        _by = {}
        for c in _all:
            _by.setdefault(c["spk"], []).append(c)
        _order = sorted(_by)                       # deterministic
        _dc, _i = [], 0
        while len(_dc) < dev_clean_n:
            _added = False
            for k in _order:
                if _i < len(_by[k]):
                    _dc.append(_by[k][_i]); _added = True
                    if len(_dc) >= dev_clean_n: break
            if not _added: break                   # exhausted every speaker
            _i += 1
        _sp = len({c.get("spk") for c in _dc})
        assert _sp >= 10, f"dev-clean slice has only {_sp} speakers -- too few to select on"
        # Swap the EVAL SET, not just one comparison. SFT selects on dev-CE (stop_metric
        # "auto" + ce_weight>0), so patching only the WER branch would have left SFT --
        # the stage this protects -- silently selecting on overlapping speakers.
        dev_witness = dev            # old overlapping dev: logged as a witness, never selects
        dev = _dc                    # ALL metrics now come from disjoint speakers
        eval_label = "devCLEAN"
        print(f"[devclean] EVAL SET SWAPPED -> {len(dev)} clips, {_sp} distinct speakers "
              f"(disjoint from train and test). Old overlapping dev kept as witness only.",
              flush=True)
    print(f"train {len(train)} clips | eval {len(dev)} ({eval_label})", flush=True)

    in_dim = train[0]["features"].shape[-1]
    adapter = Adapter(in_dim=in_dim, out_dim=H, target_rms=rms,
                      stride=adapter_stride, adapter_kind=adapter_kind).cuda().float()
    # gain_init / freeze_gain are handled AFTER the init_from warm start below, so the recorded
    # and frozen value is the one actually in the parameter.
    log_s = nn.Parameter(torch.log(torch.tensor(40.0, device="cuda")))

    # ---- TRAINABLE CTC BLANK -- fix for a MEASURED root-cause defect -------------------
    # The blank was bound to MASK_ID, i.e. its classifier weight was a FROZEN row of E.
    # Measured on the deployed adapter: ||E[MASK_ID]|| = 0.387 vs median row 1.589 (4.1x
    # short); blank logit rank median 72,770 of 151,936; median logit gap (top - blank)
    # 43.8 => p(blank) ~ 1e-19; cosine(adapter output, E[MASK_ID]) = -0.058. Blank was
    # argmax on 0.00% of frames. CTC was therefore running WITH NO USABLE BLANK: every
    # frame had to commit to a real token, so acoustic uncertainty could not be absorbed
    # and surfaced as wrong tokens and insertions (~41.7% insertion rate at the readout).
    # Fix: give blank its own trainable direction. 2049 params. The embedding-space
    # constraint is untouched -- real tokens still read through the frozen E, and this head
    # is training-only (inference feeds the adapter output straight to the decoder).
    # Zero-init: blank starts as a constant, learnable score (like LoRA's zero side), so
    # the run begins from a defined, neutral state rather than an arbitrary one.
    BLANK = E.shape[0]                      # appended class index == V
    blank_w = nn.Parameter(torch.zeros(H, device="cuda"))
    blank_b = nn.Parameter(torch.zeros((), device="cuda"))

    def ctc_logits(h):
        """THE single definition of the CTC readout -- training and greedy eval both call
        this, so they cannot silently diverge. This matters: the old greedy eval dropped
        `* s` because argmax is scale-invariant, which was true only while EVERY class was
        scaled identically. With an unscaled blank column appended that is no longer true,
        and an eval that omitted `* s` would mis-rank blank against every token."""
        return torch.cat([(h @ E.T) * torch.exp(log_s),
                          (h @ blank_w + blank_b).unsqueeze(-1)], dim=-1)
    if init_from and os.path.exists(init_from):     # warm-start from the CTC-grounded adapter
        ini = torch.load(init_from, weights_only=False)
        # FRAME-RATE GUARD. Conv1d(in,in,k=3,stride=s) has IDENTICAL parameter shapes at stride
        # 1 and stride 2, so the load below succeeds either way and the run silently continues
        # at a DIFFERENT FRAME RATE. The B12 comment further down says exactly this -- but that
        # guard was only ever added to the RESUME path. init_from is how every stage of the 30h
        # plan receives its weights, and p2_sft explicitly invites `--init <path>`, so a stride-2
        # checkpoint passed there would train the whole 12.5 Hz premise at 6.25 Hz, print a
        # normal warm-start line, and leave no trace anywhere.
        _src_stride = ini.get("adapter_stride")
        assert _src_stride is None or _src_stride == adapter_stride, (
            f"init_from '{init_from}' was trained at adapter_stride={_src_stride} but this run "
            f"is adapter_stride={adapter_stride}. Parameter shapes are identical across strides, "
            f"so nothing else would catch this. Use a matching checkpoint.")
        # adapter_kind MAY differ, but only in the graft direction (conv -> a superset kind).
        # The reverse would silently drop trained modules.
        _src_kind = ini.get("adapter_kind")
        _SUPERSET = {"conv": {"conv", "proj2", "convstack"},
                     "proj2": {"proj2", "convstack"}, "convstack": {"convstack"}}
        assert _src_kind is None or adapter_kind in _SUPERSET.get(_src_kind, {_src_kind}), (
            f"init_from kind '{_src_kind}' cannot be grafted into '{adapter_kind}' -- that "
            f"direction would drop trained modules rather than add zero-init ones.")
        if _src_kind != adapter_kind:
            print(f"[init] GRAFT DIRECTION {_src_kind} -> {adapter_kind} (superset, allowed)",
                  flush=True)
        # GRAFT-AWARE LOAD. A larger adapter_kind (e.g. convstack) has modules the source
        # checkpoint does not: `tconvs.*` and `proj2.*`. Those are ZERO-INITIALISED, so leaving
        # them at init makes the module an EXACT passthrough of the source -- verified offline:
        # max|conv(x) - grafted_convstack(x)| == 0.0. The graft therefore STARTS at the source's
        # measured quality and can only move from there.
        # strict=False alone would silently tolerate a genuine mismatch, so we assert the shape
        # of the incompatibility instead of trusting it.
        _inc = adapter.load_state_dict(ini["adapter"], strict=False)
        _NEW = ("tconvs.", "proj2.")
        _stray = [k for k in _inc.missing_keys if not k.startswith(_NEW)]
        assert not _inc.unexpected_keys, \
            f"init_from has params this adapter lacks: {_inc.unexpected_keys}"
        assert not _stray, \
            f"init_from is missing NON-new adapter params (real mismatch, not a graft): {_stray}"
        if _inc.missing_keys:
            _mods = sorted({k.split('.')[0] for k in _inc.missing_keys})
            print(f"[init] GRAFT: {len(_inc.missing_keys)} zero-init params left at init "
                  f"({_mods}) -> starts numerically identical to the source adapter", flush=True)
        if "log_s" in ini:
            log_s.data = ini["log_s"].to("cuda")
        if "blank_w" in ini:
            blank_w.data = ini["blank_w"].to("cuda"); blank_b.data = ini["blank_b"].to("cuda")
            print("[init] trainable CTC blank carried over from the source", flush=True)
        else:
            print("[init] source predates the trainable blank -> blank head starts at its "
                  "zero init (neutral, learnable)", flush=True)
        print(f"[init] adapter warm-started from {init_from} (epoch {ini.get('epoch')})", flush=True)
    elif init_from:
        # a requested warm-start that doesn't exist must FAIL, not silently cold-start
        # (review defect: a run training from scratch while looking warm-started)
        raise FileNotFoundError(f"init_from checkpoint missing: {init_from}")

    # gain_init is read HERE, after any warm start. Reading it at construction time reported the
    # fresh-init value for warm-started runs, so gain_drift_x attributed the SOURCE stage's drift
    # to this one. freeze_gain is likewise applied here, so the parameter is frozen at the value
    # actually in it -- load_state_dict above would otherwise overwrite a value frozen earlier.
    gain_init = float(adapter.gain.detach())
    if freeze_gain:
        # MEASURED DEFECT (2026-07-30). The CTC readout is (h @ E.T) * exp(log_s) and `gain` sits
        # INSIDE h, so logit scale can be raised through EITHER parameter: two knobs, one degree of
        # freedom. They duly drifted in opposite directions -- s 40.0 -> 8.44 (down 4.7x), gain
        # 0.0351 -> 0.5352 (up 15.2x), net logit change only 2.7x -- inflating ||h|| from 1.59
        # (== the median token-embedding norm the gain is initialised to match) to a measured 20.06.
        # Freezing gain removes the redundancy; `s` retains full freedom, so nothing is lost.
        # nn.LayerNorm is affine by DEFAULT (verified: elementwise_affine=True, 2048 weight +
        # 2048 bias). So the CTC logit scale is reachable through THREE parameters: log_s, gain,
        # and norm.weight. Pinning gain alone left norm.weight free to absorb the identical
        # degree of freedom, so the previous version logged that the redundancy was removed
        # while it was not. Pin the LayerNorm scale too; log_s keeps full freedom.
        adapter.gain.requires_grad_(False)
        adapter.norm.weight.requires_grad_(False)
        print(f"[gain] FROZEN at {gain_init:.6f}; LayerNorm weight also pinned "
              f"(log_s remains the single free scale)", flush=True)
    # WEIGHT DECAY. `AdamW(groups)` was called with no weight_decay anywhere in this file, so
    # torch's default 1e-2 has been decaying EVERY parameter -- including log_s (init
    # log(40)=3.69), gain, the LayerNorm affine, and the blank head. Decaying a SCALE parameter
    # is not regularisation, it is a constant pull toward s=1: per step ~ lr_s*wd*log_s
    # = 1e-2*1e-2*3.7 = 3.7e-4, which over tens of thousands of steps is a plausible
    # contributor to the measured s: 40 -> 8.44 drift that the freeze_gain note (above)
    # attributes purely to parameter redundancy.
    # Standard practice (GPT-3, LLaMA, timm): decay weight MATRICES, never 1-D or scalar
    # params. The default below keeps 1e-2 on matrices, so the ONLY behavioural change is that
    # scales/biases/norms stop being decayed -- a defect fix, not a recipe change.
    def _decay_split(params, lr):
        """-> list of (group, lr_base), matrices first. lr_bases must stay index-aligned with
        opt.param_groups because the LR schedule zips them (see the scheduler below)."""
        params = [p for p in params if p.requires_grad]
        dec = [p for p in params if p.ndim >= 2]
        nod = [p for p in params if p.ndim < 2]
        out = []
        if dec:
            out.append(({"params": dec, "lr": lr, "weight_decay": weight_decay}, lr))
        if nod:
            out.append(({"params": nod, "lr": lr, "weight_decay": 0.0}, lr))
        return out

    _built = (_decay_split(list(adapter.parameters()), lr_adapter)
              + _decay_split([log_s], lr_s)
              + _decay_split([blank_w, blank_b], lr_adapter)
              + (_decay_split(list(aux_head.parameters()), lr_adapter)
                 if aux_head is not None else []))
    groups = [g for g, _ in _built]
    lr_bases = [b for _, b in _built]
    opt = torch.optim.AdamW(groups)
    _nd = sum(p.numel() for g in groups if g["weight_decay"] == 0.0 for p in g["params"])
    _wd = sum(p.numel() for g in groups if g["weight_decay"] != 0.0 for p in g["params"])
    print(f"[optim] weight_decay={weight_decay} on {_wd:,} matrix params; "
          f"0.0 on {_nd:,} scale/bias/norm params ({len(groups)} groups)", flush=True)
    ctc_fn = nn.CTCLoss(blank=BLANK, zero_infinity=True)
    # SEPARATE loss object for the aux head: zero_infinity is DELIBERATELY False so an
    # infeasible clip raises rather than silently contributing zero. Infeasible clips are
    # detected and skipped EXPLICITLY below, and counted, so the number is visible.
    aux_ctc_fn = nn.CTCLoss(blank=ph_blank, zero_infinity=False) if aux_head is not None else None

    steps_per_epoch = max(1, len(train) // batch_clips)
    total_steps = epochs * steps_per_epoch
    WARMUP = min(300, total_steps // 10)

    # --- resume ---
    resume = f"/data/ctc_{tag}.pt"
    start_ep = 0; hist = []
    resumed_best, resumed_noimp, resumed_cos = None, 0, 0.0
    if os.path.exists(resume):
        st = torch.load(resume, weights_only=False)
        assert st.get("attn_mode", "bidir") == attn_mode, \
            f"resume tag '{tag}' was trained attn_mode={st.get('attn_mode','bidir')}, " \
            f"now attn_mode={attn_mode} — convention collision; use a fresh tag"
        adapter.load_state_dict(st["adapter"]); log_s.data = st["log_s"].to("cuda")
        # B12 FIX. Resume validated attn_mode and the presence of blank_w, and nothing else.
        # adapter_stride is the dangerous one: Conv1d(in,in,k=3,stride=s) has IDENTICAL parameter
        # shapes for stride 1 and stride 2 (verified), so the strict load below succeeds and the
        # run silently continues at a different FRAME RATE. A 12.5 Hz experiment is exactly a
        # stride change, so reusing a tag would produce a hybrid run with no error anywhere.
        _MUST_MATCH = {"adapter_stride": adapter_stride, "adapter_kind": adapter_kind,
                       "ce_weight": ce_weight, "subset_n": subset_n, "dev_n": dev_n,
                       "dev_clean_n": dev_clean_n, "aux_phone_w": aux_phone_w,
                       "freeze_gain": bool(freeze_gain), "train_mask": train_mask,
                       "stop_metric": stop_metric, "clip_all": bool(clip_all),
                       "warm_lr_mult": float(warm_lr_mult),
                       "discrete_mask": bool(discrete_mask), "block_norm": bool(block_norm),
                       "eos_pad": bool(eos_pad), "force_full": float(force_full),
                       "weight_decay": float(weight_decay)}
        _old = st.get("run_config")
        if _old is not None:
            _d = {k: (_old.get(k), v) for k, v in _MUST_MATCH.items()
                  if k in _old and _old[k] != v}
            assert not _d, (f"resume tag '{tag}' config collision {_d} (old, new) — the strict "
                            f"state-dict load cannot catch these. Use a fresh tag.")
        assert "blank_w" in st, \
            f"resume tag '{tag}' predates the trainable CTC blank; use a fresh tag"
        blank_w.data = st["blank_w"].to("cuda"); blank_b.data = st["blank_b"].to("cuda")
        opt.load_state_dict(st["opt"]); start_ep = st["epoch"]; hist = st["hist"]
        # B13 FIX: wer_hist was NOT restored while hist was, so with retries=6 the plateau
        # mean/sd/stationarity described only post-resume epochs.
        _resume_wer_hist = [tuple(x) for x in st.get("wer_hist", [])]
        _resume_skipped = int(st.get("skipped", 0))
        _resume_nonfinite = int(st.get("nonfinite", 0))
        rng.setstate(st["rng"])
        # Restore the torch streams too. Guarded on presence so checkpoints written before this
        # existed still resume (they simply keep the old, non-reproducible behaviour).
        if st.get("torch_rng") is not None:
            torch.set_rng_state(st["torch_rng"].cpu().to(torch.uint8))
        if st.get("cuda_rng") is not None and torch.cuda.is_available():
            _cr = [x.cpu().to(torch.uint8) for x in st["cuda_rng"]]
            if len(_cr) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all(_cr)
            else:
                print(f"[resume] cuda_rng has {len(_cr)} states but {torch.cuda.device_count()} "
                      f"device(s) -- NOT restoring CUDA RNG", flush=True)
        # best/no_improve must survive a retry, or a post-resume eval could overwrite
        # the best checkpoint with a worse one and reset patience
        resumed_best = st.get("best_ce"); resumed_noimp = st.get("no_improve", 0)
        resumed_cos = st.get("best_cos", 0.0)
        if reset_patience:
            # historical stageA_extend behavior (261ca6c): the extension's plateau
            # patience starts fresh, not against the prior run's best/no_improve.
            # (best_ce stays restored so a worse eval can't clobber the best ckpt.)
            resumed_cos, resumed_noimp = 0.0, 0
            print("[resume] patience/plateau counters reset for extension", flush=True)
        print(f"[resume] epoch {start_ep} (best {resumed_best})", flush=True)

    use_wandb = False
    if os.environ.get("WANDB_API_KEY"):
        try:
            import wandb
            r = wandb.init(entity="diffusion-asr", project="diffusion", name=tag,
                           id=tag, resume="allow",
                           config={"stage": "ctc", "data": data_path, "epochs": epochs,
                                   # the variables a multi-arm study needs to GROUP and FILTER
                                   # by. Without these the arms are distinguishable only by
                                   # reading the run name, which the W&B UI cannot aggregate on.
                                   "adapter_stride": adapter_stride, "seed": seed,
                                   "subset_seed": subset_seed, "subset_n": subset_n,
                                   "dev_clean_n": dev_clean_n, "ce_weight": ce_weight})
            use_wandb = True; print(f"[wandb] {r.url}", flush=True)
        except Exception as e:
            print(f"[wandb] failed: {e}", flush=True)

    _blank_frames = [0, 0]        # [frames where blank wins, total frames] -- reset per eval

    def ctc_greedy(feats):
        h = adapter(feats.cuda().float())
        am = ctc_logits(h).argmax(-1)
        _blank_frames[0] += int((am == BLANK).sum()); _blank_frames[1] += am.numel()
        ids = am.tolist()
        out, prev = [], None
        for t in ids:
            if t != prev and t != BLANK:
                out.append(t)
            prev = t
        return tok.decode(out, skip_special_tokens=True).strip()

    # historical CTC-phase diagnostics (verbatim semantics from 261ca6c)
    STOP = {"the","a","an","and","of","to","in","it","is","was","that","he","she",
            "her","his","i","you","for","on","with","as","at","by","this","but"}
    def _content_wer(ref, hyp):
        r = [w for w in ref.split() if w not in STOP]
        h = [w for w in hyp.split() if w not in STOP]
        return _wer(" ".join(r) or "_", " ".join(h) or "_")

    def manifold_cos(feats):
        # how close each adapter frame sits to its nearest token embedding —
        # the geometry the CE stage actually consumes
        h = adapter(feats.cuda().float())
        nn_id = (h @ E.T).argmax(-1)
        return torch.nn.functional.cosine_similarity(h, E[nn_id], dim=-1).mean().item()

    EVAL_RATES = [0.3, 0.5, 0.7, 0.9, 1.0]
    def evaluate():
        # Held-out validation. Primary metric = MULTI-RATE dev CE: the training objective
        # (masked CE through the frozen decoder) averaged over mask rates 0.3..1.0, each with a
        # FIXED (per clip+rate seeded) mask so it's comparable across epochs. Unlike the old
        # fixed-50% metric, this reflects the high-mask regime that fast whole-canvas decode
        # uses, so it can actually SEE the variable-mask improvement. CTC-greedy WER = diagnostic.
        adapter.eval()
        per_rate = {r: [] for r in EVAL_RATES}
        _blank_frames[0] = _blank_frames[1] = 0        # blank-rate is per-eval, not cumulative
        wers, cwers, cos_all, ces_fixed, shown = [], [], [], [], []
        with torch.no_grad():
            for ci, it in enumerate(dev):
                hyp = ctc_greedy(it["features"])
                wers.append(_wer(it["text"], hyp))
                cwers.append(_content_wer(it["text"], hyp))
                cos_all.append(manifold_cos(it["features"]))
                if ce_weight > 0:
                    h = adapter(it["features"].cuda().float())
                    ids = tok(it["text"], add_special_tokens=False).input_ids
                    idse = torch.tensor(ids + [EOS_IDS[0]], device="cuda")
                    def ce_at(m, loss_sel=None):
                        # m masks the INPUT; loss_sel (default m) selects loss positions
                        sel = m if loss_sel is None else loss_sel
                        masked = torch.where(m, torch.full_like(idse, MASK_ID), idse)
                        hb = h.to(torch.bfloat16)
                        if attn_mode == "stair":
                            hb = pad_prefix(hb)
                        inp = torch.cat([hb, embed_mod(masked)], dim=0).unsqueeze(0)
                        am = stair_attn(inp.shape[1]) if attn_mode == "stair" \
                            else torch.ones(1, inp.shape[1], device="cuda", dtype=torch.long)
                        logits = model(inputs_embeds=inp, attention_mask=am).logits.float()
                        pred = logits[0, hb.shape[0]:][sel]      # slice at PADDED prefix length
                        return torch.nn.functional.cross_entropy(pred, idse[sel]).item()
                    if eval_mask == "blockwise":
                        # SDAR/block_decode-matched metric, deterministic: for each block,
                        # CE on that block fully masked given clean prefix + masked future
                        Lt, BL = idse.shape[0], 4
                        ces_clip = []
                        for k0 in range(0, Lt, BL):
                            s1 = min(k0 + BL, Lt)
                            m = torch.zeros(Lt, dtype=torch.bool, device="cuda")
                            m[k0:] = True
                            sel = torch.zeros(Lt, dtype=torch.bool, device="cuda")
                            sel[k0:s1] = True
                            ces_clip.append(ce_at(m, sel))
                        ces_fixed.append(sum(ces_clip) / len(ces_clip))
                    elif eval_mask == "fixed50":
                        # historical every-other-token mask (e6c1e14) — stable, and the
                        # metric all round-1 gate numbers were computed with
                        m = torch.zeros(idse.shape[0], dtype=torch.bool, device="cuda")
                        m[::2] = True
                        ces_fixed.append(ce_at(m))
                    else:
                        for r in EVAL_RATES:
                            g = torch.Generator(device="cuda").manual_seed(1000*ci + int(100*r))
                            m = torch.rand(idse.shape[0], device="cuda", generator=g) < r
                            if m.sum() == 0: m[0] = True
                            per_rate[r].append(ce_at(m))
                if len(shown) < 3:
                    shown.append((it["text"][:70], hyp[:70]))
        adapter.train()
        if ce_weight > 0 and eval_mask in ("fixed50", "blockwise"):
            dev_ce, rate_ce = sum(ces_fixed)/len(ces_fixed), {}
        else:
            rate_ce = {r: (sum(v)/len(v) if v else float("nan")) for r, v in per_rate.items()}
            dev_ce = sum(rate_ce.values())/len(rate_ce) if ce_weight > 0 else float("nan")
        blank_rate = _blank_frames[0]/max(1, _blank_frames[1])
        dcw = float("nan")            # WITNESS: the old overlapping dev, logged, never selects
        if dev_witness:
            with torch.no_grad():
                dcw = sum(_wer(c["text"], ctc_greedy(c["features"])) for c in dev_witness)/len(dev_witness)
        return (dev_ce, rate_ce, sum(wers)/len(wers), shown,
                sum(cwers)/len(cwers), sum(cos_all)/len(cos_all), blank_rate, dcw)

    run_start = start_ep * steps_per_epoch    # for the const-schedule re-warm reference
    gstep = run_start
    skipped = _resume_skipped
    _nonfinite = _resume_nonfinite          # cumulative, like `skipped` -- a per-epoch reset would hide a
                            # burst that straddles an epoch boundary
    best_ce = resumed_best if resumed_best is not None else 1e9
    best_cos = resumed_cos
    no_improve = resumed_noimp
    # --- staircase self-check (once, fresh start): the 4D mask MUST reach SDPA (differ from
    #     bidirectional) and the CE prefix MUST be block-aligned. Catches a silent no-op mask
    #     or an off-by-pad slice in epoch 0 for ~free, before any real spend. ---
    if attn_mode == "stair" and start_ep == 0:
        with torch.no_grad():
            _h = pad_prefix(adapter(train[0]["features"].cuda().float()).to(torch.bfloat16))
            _ids = tok(train[0]["text"], add_special_tokens=False).input_ids
            _idse = torch.tensor(_ids + [EOS_IDS[0]], device="cuda")
            _inp = torch.cat([_h, embed_mod(_idse)], dim=0).unsqueeze(0)
            _L = _inp.shape[1]
            _lb = model(inputs_embeds=_inp,
                        attention_mask=torch.ones(1, _L, device="cuda", dtype=torch.long)).logits
            _ls = model(inputs_embeds=_inp, attention_mask=stair_attn(_L)).logits
            _delta = (_lb.float() - _ls.float()).abs().max().item()
        assert _h.shape[0] % BL_STAIR == 0, f"CE prefix len {_h.shape[0]} not %{BL_STAIR}"
        assert torch.isfinite(_ls).all(), "staircase forward produced non-finite logits"
        assert _delta > 1.0, f"stair mask has NO effect (delta {_delta:.3f}) — not reaching SDPA"
        print(f"[stair self-check] CE prefix {_h.shape[0]} (%{BL_STAIR}=0) | "
              f"stair-vs-bidir logit delta {_delta:.2f} — mask active, path verified", flush=True)
    wer_hist = list(_resume_wer_hist)   # (epoch, dev-WER); restored on resume, see B13
    best_dce = None                     # best dev-CE seen, for the kill gate (B14)
    for ep in range(start_ep, epochs):
        _clip_steps = _clip_hits = 0; _gn_sum = 0.0
        _ce_sum = _ctc_sum = 0.0; _nterm = 0
        _aux_sum = 0.0; _aux_n = 0; _aux_infeas = 0; _aux_oov = 0        # per-epoch CE vs CTC balance (see above)
        rng.shuffle(train)
        for si in range(steps_per_epoch):
            if schedule == "const":            # brief re-warm then hold (CTC-standard, per review)
                r = min(1.0, (gstep - run_start + 1) / 150)
                # warm_lr_mult was declared in the signature and NEVER APPLIED, so a warm-started
                # adapter ran at the full lr_adapter for its whole run. That is the most plausible
                # driver of the measured gain/scale divergence (||h|| 1.59 -> 20.06). Applied here;
                # default 0.1 only takes effect when init_from is actually used, so cold-start
                # runs are unchanged.
                # DEFAULT 1.0 = the historical behaviour, so every existing warm-started run
                # reproduces exactly. New runs can pass a smaller value to protect warm-started
                # weights; the old default of 0.1 was never applied and so was a lie.
                lr_mult = r * (warm_lr_mult if init_from else 1.0)
            else:                              # cosine to 10%
                lr_mult = (gstep+1)/WARMUP if gstep < WARMUP else \
                    (0.1 + 0.9*0.5*(1+math.cos(math.pi*(gstep-WARMUP)/max(1, total_steps-WARMUP))))
            for g, base in zip(opt.param_groups, lr_bases):
                g["lr"] = base * lr_mult
            batch = train[si*batch_clips:(si+1)*batch_clips]
            opt.zero_grad()
            loss_sum, n = 0.0, 0
            for it in batch:
                s = torch.exp(log_s)                                  # fresh graph node per clip
                h = adapter(it["features"].cuda().float())            # (T', H)
                ids = tok(it["text"], add_special_tokens=False).input_ids
                # CTC FEASIBILITY. The real bound is L + (adjacent equal labels), because CTC
                # must emit a blank between repeated labels. Testing only T' >= L let those
                # clips through to zero_infinity=True, which returns a 0 loss INDISTINGUISHABLE
                # from a perfect fit -- exactly what the aux head below refuses to rely on --
                # and they were never counted in `skipped`. Now the same bound as the aux head.
                _reps = sum(1 for _a, _b in zip(ids, ids[1:]) if _a == _b)
                _ctc_ok = h.shape[0] >= len(ids) + _reps
                if not _ctc_ok:
                    skipped += 1
                    if ce_weight == 0:
                        continue          # grounding is CTC-only: nothing else to learn here
                if _ctc_ok:
                    lp = torch.log_softmax(ctc_logits(h), dim=-1).unsqueeze(1)  # (T',1,V+1)
                    tgt = torch.tensor(ids, device="cuda")
                    l = ctc_fn(lp, tgt.unsqueeze(0),
                               torch.tensor([h.shape[0]], device="cuda"),
                               torch.tensor([len(ids)], device="cuda"))
                else:
                    # CE-ONLY clip. The old `continue` dropped a CTC-infeasible clip from the CE
                    # loss as well, so a CTC LENGTH constraint silently removed clips from the
                    # DECODER objective in every SFT run. CTC contributes 0 here; CE still runs.
                    l = torch.zeros((), device="cuda")
                _ctc_pre_aux = None
                _aux_contrib = 0.0
                if aux_head is not None:
                    # AUXILIARY PHONEME CTC on the SAME adapter output h. No new acoustic path:
                    # it is a second readout of the same representation, so the gradient it adds
                    # is a denser, better-conditioned version of the signal the E-head already
                    # wants. Discarded after training.
                    ph = []
                    _oov = False
                    for _w in it["text"].split():
                        _p = ph_lex.get(_w)
                        if _p is None: _oov = True; break
                        ph.extend(_p)
                    if _oov:
                        # a word g2p could not map at all. COUNTED, not silently zeroed.
                        _aux_oov += 1
                    # CTC's real feasibility bound is L + (adjacent equal labels), because a
                    # blank must separate them. Phoneme strings hit repeats constantly at word
                    # boundaries ("...S"+"S..."), so testing T>=L alone lets genuinely
                    # infeasible clips through -- verified offline: they raise -inf.
                    elif h.shape[0] < len(ph) + sum(1 for _a, _b in zip(ph, ph[1:]) if _a == _b):
                        # CTC is INFEASIBLE for this clip: fewer frames than phones. Measured at
                        # 2.8% of clips at 12.5 Hz. Skipped EXPLICITLY and counted, rather than
                        # left to zero_infinity -- which would return a 0 loss indistinguishable
                        # from a perfectly-fit clip and hide a systematic bias against fast
                        # speech. If this rate drifts far above ~3%, the design is wrong.
                        _aux_infeas += 1
                    else:
                        _al = aux_ctc_fn(
                            torch.log_softmax(aux_head(h), dim=-1).unsqueeze(1),
                            torch.tensor(ph, device="cuda").unsqueeze(0),
                            torch.tensor([h.shape[0]], device="cuda"),
                            torch.tensor([len(ph)], device="cuda"))
                        # B17 FIX: _ctc_only was read AFTER this line, so the W&B series
                        # "loss_ctc" silently included the aux phoneme term. Capture it first.
                        _ctc_pre_aux = float(l)
                        _aux_contrib = aux_phone_w * float(_al)
                        l = l + aux_phone_w * _al
                        _aux_sum += float(_al); _aux_n += 1

                if ce_weight > 0:                                     # CE THROUGH the frozen decoder
                    _tgt = ids + [EOS_IDS[0]]
                    if eos_pad:
                        # pad to a multiple of BL_STAIR so post-EOS slots are trained; decode
                        # always materialises a full block, so without this the model never sees
                        # them. Uses BL_STAIR, not a bare 4: this padding, the loss-block width
                        # below, and the attention staircase MUST be the same number, and they
                        # were three independent literals with nothing tying them together.
                        _tgt = _tgt + [EOS_IDS[0]] * ((-len(_tgt)) % BL_STAIR)
                    idse = torch.tensor(_tgt, device="cuda")
                    Lt = idse.shape[0]
                    t_rate = None
                    if train_mask == "suffix":
                        # SDAR-matched conditional (verified vs JetAstra/SDAR training source):
                        # clean prefix blocks, block k masked, future blocks fully masked.
                        BL = BL_STAIR          # loss blocks must align with attention blocks
                        nblk = (Lt + BL - 1) // BL
                        k = int(torch.randint(nblk, (1,)).item())
                        s0, s1 = k * BL, min((k + 1) * BL, Lt)
                        m = torch.zeros(Lt, dtype=torch.bool, device="cuda")
                        if discrete_mask:
                            w_ = s1 - s0
                            if force_full > 0 and float(torch.rand(1).item()) < force_full:
                                n_ = w_
                            else:
                                n_ = int(torch.randint(w_, (1,)).item()) + 1
                            sel_ = torch.randperm(w_, device="cuda")[:n_]
                            m[s0 + sel_] = True
                            t_rate = torch.tensor([n_ / w_], device="cuda")   # weight w/n == 1/t
                        else:
                            t_rate = (1 - 1e-3) * torch.rand(1, device="cuda") + 1e-3
                            m[s0:s1] = torch.rand(s1 - s0, device="cuda") < t_rate
                            if not m[s0:s1].any():
                                m[s0 + int(torch.randint(s1 - s0, (1,)).item())] = True
                        loss_m = m.clone()          # loss ONLY on block k's masked tokens
                        m[s1:] = True               # future fully masked (input only)
                    elif train_mask == "fixed50":
                        m = torch.rand(Lt, device="cuda") < 0.5   # historical (e6c1e14)
                        if m.sum() == 0:
                            m[torch.randint(Lt, (1,))] = True
                        loss_m = m
                    else:
                        # variable mask rate: one t~U(0,1] per clip, iid per-token (LLaDA
                        # forward_process; Nie 2025 arXiv:2502.09992)
                        p_mask = (1 - 1e-3) * torch.rand(1, device="cuda") + 1e-3
                        m = torch.rand(Lt, device="cuda") < p_mask
                        if m.sum() == 0:
                            m[torch.randint(Lt, (1,))] = True
                        loss_m = m
                    masked = torch.where(m, torch.full_like(idse, MASK_ID), idse)
                    hb = h.to(torch.bfloat16)
                    if attn_mode == "stair":
                        hb = pad_prefix(hb)                           # CE prefix padded; CTC h above unpadded
                    inp = torch.cat([hb, embed_mod(masked)], dim=0).unsqueeze(0)
                    attn = stair_attn(inp.shape[1]) if attn_mode == "stair" \
                        else torch.ones(1, inp.shape[1], device="cuda", dtype=torch.long)
                    logits = model(inputs_embeds=inp, attention_mask=attn).logits.float()
                    pred = logits[0, hb.shape[0]:][loss_m]           # slice at PADDED prefix length
                    if train_mask == "suffix":
                        # 1/t per-token weighting + length normalization — verbatim SDAR loss
                        # semantics (fused kernel: "b_loss = (b_lse - b_l) / b_p_mask")
                        ce_tok = torch.nn.functional.cross_entropy(pred, idse[loss_m],
                                                                   reduction="none")
                        _ctc_only = _ctc_pre_aux if _ctc_pre_aux is not None else float(l)
                        # block_norm: divide by the SAMPLED BLOCK width, not the transcript
                        # length. Dividing by Lt made this term ~Lt/BL (~10x) too small.
                        _denom = float(s1 - s0) if block_norm else float(Lt)
                        l = ce_weight * (ce_tok / t_rate).sum() / _denom + l
                        _ce_sum += float(l) - _ctc_only - _aux_contrib; _ctc_sum += _ctc_only; _nterm += 1
                    else:
                        _ctc_only = _ctc_pre_aux if _ctc_pre_aux is not None else float(l)
                        l = ce_weight * torch.nn.functional.cross_entropy(pred, idse[loss_m]) + l
                        _ce_sum += float(l) - _ctc_only - _aux_contrib; _ctc_sum += _ctc_only; _nterm += 1
                # A CE-only clip whose train_mask branch added nothing leaves `l` a detached
                # zero; backward() would raise on it. Guard rather than force a fake graph node.
                if l.requires_grad:
                    (l / len(batch)).backward()
                loss_sum += l.item(); n += 1
            # B16. blank_w/blank_b and the aux head are in the optimizer but were NOT in this
            # clip list, so they trained at an unbounded step size while the adapter was clipped
            # to 1.0 -- an unintended asymmetry, in the very parameters the blank fix introduced.
            # Left as the DEFAULT because the verified 5.425 chain was trained under it and
            # changing it silently would break comparability. Pass clip_all=True for a clean run.
            _clip = list(adapter.parameters()) + [log_s]
            # The aux phoneme head is clipped UNCONDITIONALLY: no published result has ever used
            # it, so there is no comparability to preserve, and leaving a brand-new head at an
            # unbounded step size just because the blank head is would be inheriting a default
            # rather than choosing one.
            if aux_head is not None:
                _clip += list(aux_head.parameters())
            if clip_all:
                _clip += [blank_w, blank_b]
            _gn = torch.nn.utils.clip_grad_norm_(_clip, 1.0)
            # TELEMETRY, ported from stair_ab. block_norm shifts the CE:CTC ratio ~10x while
            # lr_adapter and this 1.0 threshold were tuned at the OLD scale. Without this the
            # stage is blind to whether it is now permanently clipped.
            _clip_steps += 1; _gn_sum += float(_gn); _clip_hits += int(float(_gn) > 1.0)
            # NON-FINITE GUARD. clip_grad_norm_ defaults to error_if_nonfinite=False, so a single
            # NaN/Inf gradient scales the whole set to NaN and opt.step() then poisons every
            # parameter permanently -- silently, since the loss print comes from `l`, not the
            # grads. The CE backward runs through a bf16 decoder, which is where this would come
            # from. Skip the step instead of corrupting the run; count it so it cannot hide.
            if not torch.isfinite(_gn):
                _nonfinite += 1
                opt.zero_grad(set_to_none=True)
                if _nonfinite <= 5 or _nonfinite % 50 == 0:
                    print(f"[nonfinite] step {gstep}: grad norm {_gn} -- step SKIPPED "
                          f"({_nonfinite} so far)", flush=True)
                hist.append(loss_sum/max(1, n)); gstep += 1
                continue
            opt.step()
            hist.append(loss_sum/max(1, n)); gstep += 1
        if (ep+1) % eval_every == 0 or ep+1 == epochs:
            dce, rate_ce, w, shown, cw, mcos, blank_rate, dcw = evaluate()
            wer_hist.append((ep+1, float(w)))
            avg_ctc = sum(hist[-steps_per_epoch:])/max(1, len(hist[-steps_per_epoch:]))
            rate_str = " ".join(f"r{int(100*r)}={rate_ce[r]:.2f}" for r in rate_ce) if ce_weight > 0 else ""
            print(f"epoch {ep+1:3d}  train {avg_ctc:.3f}  s {torch.exp(log_s).item():.1f}  "
                  f"dev-CE {dce:.3f} [{rate_str}]  {eval_label}-WER {w:.3f}  "
                  f"content-WER {cw:.3f}  manifold-cos {mcos:.4f}  "
                  f"blank {100*blank_rate:.1f}%"
                  + f"  clip {_clip_hits}/{_clip_steps} "
                    f"({100.0*_clip_hits/max(1,_clip_steps):.0f}%) gnorm "
                    f"{_gn_sum/max(1,_clip_steps):.2f}"
                  + (f"  [aux {_aux_sum/max(1,_aux_n):.3f} n={_aux_n} "
                     f"infeas={_aux_infeas} oov={_aux_oov}]" if aux_head is not None else "")
                  + (f"  [CE {_ce_sum/max(1,_nterm):.3f} | CTC {_ctc_sum/max(1,_nterm):.3f}]"
                     if _nterm else "")
                  + (f"  overlapDEV-WER {dcw:.3f} (witness)" if dev_witness else "")
                  + f"  skipped {skipped}", flush=True)
            for ref, hyp in shown:
                print(f"    REF: {ref}\n    HYP: {hyp}", flush=True)
            if use_wandb:
                import wandb; wandb.log({"train_loss": avg_ctc, "scale": torch.exp(log_s).item(),
                                        # GAIN, per epoch. It was computed only at init and at
                                        # the END of the run (gain_drift_x in the result JSON),
                                        # so the p1 docstring's own instruction to "watch epochs
                                        # 1-4 for scale and gain_drift_x" could not be followed.
                                        # It matters live: log_s, gain and norm.weight all reach
                                        # the SAME output scale, so a falling `scale` is only
                                        # interpretable next to gain. The champion fell s 40 ->
                                        # 8.44 while gain rose 15.44x -- benign redundancy. s
                                        # falling WITHOUT gain rising would be a different thing.
                                        "gain": float(adapter.gain.detach()),
                                        "gain_drift_x": float(adapter.gain.detach())/max(gain_init, 1e-9),
                                        "dev_ce": dce, f"{eval_label}_wer": w, "epoch": ep+1,
                                        "content_wer": cw, "manifold_cos": mcos,
                                        # blank_rate is the guard on the KNOWN failure mode of a
                                        # working blank: the proven peaky attractor (blank
                                        # swallowing every frame). It must be on the dashboard,
                                        # not only in stdout.
                                        "blank_rate": blank_rate,
                                        # both devs on the dashboard: divergence between them
                                        # is the early-warning signal for a lying dev set
                                        **({"witness_overlap_wer": dcw} if dev_witness else {}),
                                        **({"loss_ce": _ce_sum/_nterm,
                                            "loss_ctc": _ctc_sum/_nterm} if _nterm else {}),
                            "nonfinite_steps": _nonfinite,
                            "clip_hit_rate": _clip_hits/max(1, _clip_steps),
                            "grad_norm_mean": _gn_sum/max(1, _clip_steps),
                            **({"loss_aux_phone": _aux_sum/max(1,_aux_n),
                                "aux_infeasible": _aux_infeas,
                                "aux_oov_clips": _aux_oov} if aux_head is not None else {}),
                                        **{f"dev_ce_r{int(100*r)}": rate_ce[r] for r in rate_ce}})
            # kill-gate: if dev-CE has NEVER gone below kill_ce by kill_epoch, the warm-start
            # is not working — abort instead of running the full job (plan gate). Uses
            # best_dce (a real CE tracker) so a late spike can't kill a run that already succeeded.
            # B14 FIX: in stop_metric="manifold" best_ce holds a dev-WER, not a CE, so
            # min(best_ce, dce) >= kill_ce compared a WER against a CE threshold. Gate on dce only,
            # which is a CE in every mode.
            best_dce = dce if best_dce is None else min(best_dce, dce)
            # B14, corrected. The original compared min(best_ce, dce) against a CE threshold while
            # best_ce holds a dev-WER in manifold mode. Deleting the min removed the documented
            # protection ("a late overfitting spike can't kill a run that already succeeded"), so
            # track the best dev-CE separately and gate on that.
            if kill_epoch and ep+1 >= kill_epoch and ce_weight > 0 and min(best_dce, dce) >= kill_ce:
                print(f"[kill-gate] dev-CE {dce:.3f} >= {kill_ce} at epoch {ep+1} — aborting",
                      flush=True)
                result = {"tag": tag, "killed": True, "epoch": ep+1, "dev_ce": dce}
                with open(f"/data/ctc_result_{tag}.json", "w") as fp:
                    json.dump(result, fp, indent=2)
                vol.commit()
                return result
            # EARLY-STOP + BEST-CHECKPOINT. Default ("auto"): dev-CE when ce_weight>0, else
            # dev-WER — both minimize via `stop`. "manifold" (historical 261ca6c CTC phase):
            # best checkpoint tracks dev-WER, patience counts manifold-cos plateau.
            # SELECT on the speaker-disjoint set when we have one. The overlapping dev is
            # still computed and logged, so a disagreement between the two is visible.
            if stop_metric == "manifold":
                improved = w < best_ce                    # strict, per 261ca6c; best_ce = best-WER
                if improved:
                    best_ce = w
                cos_improved = mcos > best_cos + 1e-4         # 1e-4 plateau epsilon, per 261ca6c
                if cos_improved:
                    best_cos = mcos; no_improve = 0
                else:
                    no_improve += 1
                # LATENT TRAP, audited 2026-07-30: manifold_cos PEAKS AT EPOCH 2 and declines
                # for the rest of training in every run measured (blank_s1, aux_phone_s1,
                # proj2, convstack, g30h_blank, blank_conv_s2). So `cos_improved` is False from
                # ~epoch 4 onward, and ANY patience>0 here would early-stop near the start --
                # at a checkpoint with ~0.96 dev-WER instead of the ~0.15 reached later.
                # Every existing caller passes patience=0, which makes `patience and ...` falsy
                # and this whole branch inert. That is the ONLY reason it has never bitten.
                # Selection itself is on dev-WER above (improved = w < best_ce), which is correct.
                assert not (patience and stop_metric == "manifold"), (
                    "patience>0 with stop_metric='manifold' would early-stop at ~epoch 4: "
                    "manifold_cos peaks at epoch 2 and declines. Use stop_metric='auto' if you "
                    "want real early stopping, or keep patience=0.")
                stop_break = patience and no_improve >= patience and not cos_improved
            else:
                stop = dce if ce_weight > 0 else w
                improved = stop < best_ce - 1e-3
                if improved:
                    best_ce = stop; no_improve = 0
                else:
                    no_improve += 1
                stop_break = patience and no_improve >= patience and not improved
            if improved:
                torch.save({"adapter": adapter.state_dict(), "log_s": log_s.detach().cpu(),
                            "blank_w": blank_w.detach().cpu(), "blank_b": blank_b.detach().cpu(),
                            "epoch": ep+1, "dev_ce": dce, "dev_wer": w,
                            "content_wer": cw, "manifold_cos": mcos,
                            "adapter_kind": adapter_kind, "adapter_stride": adapter_stride,
                            "wer_hist": wer_hist,
                            "run_config": {"adapter_stride": adapter_stride,
                                           "adapter_kind": adapter_kind, "ce_weight": ce_weight,
                                           "subset_n": subset_n, "dev_n": dev_n,
                                           "dev_clean_n": dev_clean_n,
                                           "aux_phone_w": aux_phone_w,
                                           "freeze_gain": bool(freeze_gain),
                                           "train_mask": train_mask,
                                           "stop_metric": stop_metric,
                                           "clip_all": bool(clip_all),
                                           "discrete_mask": bool(discrete_mask),
                                           "block_norm": bool(block_norm),
                                           "eos_pad": bool(eos_pad),
                                           "force_full": float(force_full),
                                       "warm_lr_mult": float(warm_lr_mult)}},
                           f"/data/ctc_{tag}_best.pt.tmp")
                os.replace(f"/data/ctc_{tag}_best.pt.tmp", f"/data/ctc_{tag}_best.pt")
            if keep_all:
                # KEEP EVERY EVALUATED EPOCH. `_best.pt` is chosen by dev-CE, and dev-CE was
                # measured to rank checkpoints in INVERTED order against real WER (Spearman
                # -1.00 over the three candidates whose full dev-clean WER is known). The
                # principle the audit produced: a metric you do not trust may RANK, it must
                # never DELETE. Without this the SFT stage keeps exactly one adapter and that
                # choice is irreversible. An adapter checkpoint is ~21 MB, so 40 epochs is
                # under a gigabyte -- far cheaper than re-running the stage.
                _ep_path = f"/data/ctc_{tag}_ep{ep+1}.pt"
                torch.save({"adapter": adapter.state_dict(), "log_s": log_s.detach().cpu(),
                            "blank_w": blank_w.detach().cpu(),
                            "blank_b": blank_b.detach().cpu(),
                            "epoch": ep+1, "adapter_kind": adapter_kind,
                            "adapter_stride": adapter_stride, "attn_mode": attn_mode,
                            "dev_wer": w, "dev_ce": dce,
                            "witness_overlap_wer": dcw}, _ep_path + ".tmp")
                os.replace(_ep_path + ".tmp", _ep_path)
            # latest checkpoint (resume) — saved AFTER the best/patience update so a retry
            # resumes with post-epoch state and cannot overwrite a better best-checkpoint
            torch.save({"adapter": adapter.state_dict(), "log_s": log_s.detach().cpu(),
                        "blank_w": blank_w.detach().cpu(), "blank_b": blank_b.detach().cpu(),
                        "opt": opt.state_dict(), "epoch": ep+1, "hist": hist,
                        "rng": rng.getstate(),
                        # CUMULATIVE counters must survive a resume. Both are GATES: skipped==0
                        # is what makes a cross-arm comparison valid, and nonfinite_steps==0 is
                        # the only persistent evidence the NaN guard never fired. Initialised
                        # after the resume block, so with retries=6 they silently reset to 0 on
                        # every restart and the final result under-reported both.
                        "skipped": skipped, "nonfinite": _nonfinite,
                        # TORCH RNG too. Only the Python shuffle RNG was checkpointed, but every
                        # mask draw is torch-driven (block index randint, the t~U rand, randperm,
                        # the force_full draw). With retries=6 a resume is routine, so the mask
                        # stream silently diverged on every restart and runs were not
                        # reproducible across them.
                        "torch_rng": torch.get_rng_state(),
                        "cuda_rng": (torch.cuda.get_rng_state_all()
                                     if torch.cuda.is_available() else None),
                        "best_ce": best_ce, "best_cos": best_cos,
                        "no_improve": no_improve, "attn_mode": attn_mode,
                        "adapter_kind": adapter_kind, "adapter_stride": adapter_stride,
                        # These two MUST be in the RESUME file, not only in *_best.pt: the resume
                        # guard reads `resume`, so writing them elsewhere made B12/B13 inert.
                        "wer_hist": wer_hist,
                        "run_config": {"adapter_stride": adapter_stride,
                                       "adapter_kind": adapter_kind, "ce_weight": ce_weight,
                                       "subset_n": subset_n, "dev_n": dev_n,
                                       "dev_clean_n": dev_clean_n, "aux_phone_w": aux_phone_w,
                                       "freeze_gain": bool(freeze_gain),
                                       "train_mask": train_mask, "stop_metric": stop_metric,
                                       "clip_all": bool(clip_all),
                                       "discrete_mask": bool(discrete_mask),
                                       "block_norm": bool(block_norm),
                                       "eos_pad": bool(eos_pad),
                                       "force_full": float(force_full),
                                       "warm_lr_mult": float(warm_lr_mult)}}, resume + ".tmp")
            os.replace(resume + ".tmp", resume)
            if stop_break:
                print(f"[early-stop] {stop_metric if stop_metric=='manifold' else 'dev metric'} "
                      f"not improving for {patience} evals (best {best_ce:.3f})", flush=True)
                vol.commit(); break
            vol.commit()

    dce, rate_ce, w, shown, cw, mcos, blank_rate, dcw = evaluate()

    # ---- 0.3 PLATEAU STATISTICS -------------------------------------------------------------
    # WHY. "best epoch dev-WER" is a MIN-OF-N ORDER STATISTIC, and this stage's dev-WER plateaus
    # while train_loss keeps falling to ~0.010 (memorising the subset). Measured on blank_s1:
    # plateau mean 0.1601, sd 0.0066, and the celebrated "best" 0.1485 sits within 0.0008 of
    # mean - a_20*sd -- i.e. the best epoch was almost exactly what pure noise predicts, and
    # carried no information. Single-seed min-based comparison could only resolve effects
    # > ~0.026, while the Phase-1 arms differed by 0.0001-0.0078: unreadable by construction.
    # So every run now reports the PLATEAU MEAN +/- SD and the expected minimum, and any arm
    # comparison must be made on the mean, with the min treated as decoration.
    # a_N via Blom's approximation, E[max of N] ~ Phi^-1((N-0.375)/(N+0.25)); verified against
    # 200k-draw Monte Carlo: N=10 1.547 vs 1.538, N=20 1.868 vs 1.869, N=25 1.964 vs 1.967.
    plateau = None
    if len(wer_hist) >= 4:
        half = wer_hist[len(wer_hist)//2:]          # second half = post-saturation window
        vals = [v for _, v in half]
        mu = sum(vals)/len(vals)
        sd = (sum((v-mu)**2 for v in vals)/(len(vals)-1))**0.5 if len(vals) > 1 else 0.0
        N = len(vals)
        try:
            from statistics import NormalDist
            a_N = NormalDist().inv_cdf((N-0.375)/(N+0.25))
        except Exception:
            a_N = 1.87
        # STATIONARITY GUARD. The order-statistic model assumes the window is a PLATEAU. When a
        # run is still descending (e.g. blank_s1_convstack, still escaping the peaky attractor at
        # ep50: sd 0.365, expected_min -0.074 -- a NEGATIVE WER, which is nonsense) the model does
        # not apply. Compare the window's own two halves: if they differ by more than 2 sd of the
        # mean difference, the run has not converged and these statistics must not be trusted.
        _a, _b = vals[:N//2], vals[N//2:]
        if len(_a) >= 2 and len(_b) >= 2:
            _ma, _mb = sum(_a)/len(_a), sum(_b)/len(_b)
            _se = sd*(1.0/len(_a) + 1.0/len(_b))**0.5
            stationary = abs(_mb - _ma) <= 2*max(_se, 1e-9)
        else:
            stationary = None
        plateau = {"stationary": stationary,
                   "window_from_epoch": half[0][0], "n_evals": N,
                   "mean": round(mu, 5), "sd": round(sd, 5),
                   "min": round(min(vals), 5), "max": round(max(vals), 5),
                   "a_N": round(a_N, 3),
                   "expected_min_if_pure_noise": round(mu - a_N*sd, 5),
                   "min_minus_expected": round(min(vals) - (mu - a_N*sd), 5),
                   "detectable_effect_2arm_80pct_power": round(2.8*sd*(2**0.5), 5)}
        print(f"[plateau] from ep{half[0][0]}: mean {mu:.4f} sd {sd:.4f} | min {min(vals):.4f} "
              f"vs expected-if-noise {mu-a_N*sd:.4f} | 2-arm detectable effect "
              f">{2.8*sd*(2**0.5):.4f} | stationary={stationary}", flush=True)
        if stationary is False:
            print("[plateau] *** NOT CONVERGED -- plateau statistics are NOT valid for this run; "
                  "extend training or widen eval before comparing it to anything ***", flush=True)

    gain_final = float(adapter.gain.detach())
    result = {"tag": tag, "epochs": epochs, "attn_mode": attn_mode,
              "plateau": plateau,
              "objective": {"discrete_mask": bool(discrete_mask), "block_norm": bool(block_norm),
                            "eos_pad": bool(eos_pad), "force_full": float(force_full)},
              "gain_init": round(gain_init, 6), "gain_final": round(gain_final, 6),
              "gain_drift_x": round(gain_final/max(gain_init, 1e-9), 3),
              "gain_frozen": bool(freeze_gain),
              "final_train_loss": sum(hist[-steps_per_epoch:])/max(1, steps_per_epoch),
              "scale": torch.exp(log_s).item(), f"final_{eval_label}_wer": w,
              "final_content_wer": cw, "final_manifold_cos": mcos,
              # The witness was printed and logged to W&B but never persisted here, so the one
              # artifact that outlives the run could not answer "did the disjoint and overlapping
              # sets agree?" -- nor serve as a sanity gate against an earlier run measured on the
              # overlapping set. Persist it. NaN when there is no witness.
              **({"final_witness_overlap_wer": dcw} if dev_witness else {}),
              # B15 FIX: with stop_metric="auto" and ce_weight=0 the stored quantity is a
              # dev-WER, but it was written under the key "best_dev_ce".
              ("best_dev_wer" if (stop_metric == "manifold" or ce_weight == 0)
               else "best_dev_ce"): best_ce,
              "skipped": skipped, "nonfinite_steps": _nonfinite,
              **({"final_dev_ce": dce} if ce_weight > 0 else {}),
              # CE/CTC MAGNITUDES IN THE ARTIFACT, not only in W&B. block_norm multiplies the
              # CE term by Lt/BL (measured median 11.00x on 7,135 real transcripts), which flips
              # the regime from CTC-dominated (champion measured 0.4-0.5x) to CE-dominated
              # (~4.4-5.5x). That ratio is the whole output of the p2 probe, and it lived only
              # in the W&B stream -- so anything reading the result file, including the
              # conductor's ce_weight decision, got None and would have halted every time.
              # A number that decides a $16 spend belongs in the artifact.
              **({"final_loss_ce": _ce_sum/_nterm, "final_loss_ctc": _ctc_sum/_nterm,
                  "final_ce_ctc_ratio": (_ce_sum/max(_ctc_sum, 1e-12))}
                 if (ce_weight > 0 and _nterm) else {}),
              "clip_hit_rate": _clip_hits/max(1, _clip_steps),
              "grad_norm_mean": _gn_sum/max(1, _clip_steps),
              "samples": [{"ref": r, "hyp": h} for r, h in shown]}
    with open(f"/data/ctc_result_{tag}.json", "w") as fp:
        json.dump(result, fp, indent=2)
    vol.commit()
    return result


@app.local_entrypoint()
def ctrl_stride2():
    # VALIDITY CONTROL (audit hole-closer): the champion's exact from-scratch grounding
    # config on TODAY's code — same seed, same data order, stride 2. Sharp prediction:
    # s ~31 -> trough ~11.4 @ep26 -> click dev-WER ~0.81 @ep28 (stageA.log). Clicks =>
    # this week's from-scratch conclusions are bankable; flat => HEAD code is broken.
    # epochs=50 so the cosine schedule is IDENTICAL to the champion's (a shorter cap
    # would reshape the LR curve and break the replication); we stop it manually at
    # ~ep30 once the click is/isn't seen. MUST launch --detach.
    fc = ground.spawn(data_path="100h", tag="ctc06b_ctrl2", epochs=50, subset_n=2850,
                      lr_adapter=1e-3, batch_clips=16, eval_every=2, ce_weight=0.0,
                      schedule="cosine", patience=0, adapter_kind="conv",
                      adapter_stride=2, stop_metric="manifold")
    print(f"spawned ctc06b_ctrl server-side: {fc.object_id}")


@app.local_entrypoint()
def sft30h_blank():
    """FULL CHAIN, STAGE 2 -- SFT with the trainable blank and speaker-disjoint selection.

    Byte-identical to `sft30h_stair` (the stage that produced the 6.05% champion's adapter)
    EXCEPT for two deliberate corrections, each of which fixes a MEASURED defect:

      1. init_from = ctc_g30h_blank_best (grounding dev-WER 0.1331 vs the champion's
         ctc_g30h_best at 0.5156 -- same config, only the blank differs). The blank head is
         carried over by the warm-start loader, which prints which path it took.
         NOTE this stage runs ce_weight=1.0, i.e. loss = CE + CTC, so the broken blank was
         corrupting SFT too, not just grounding.

      2. dev_clean_n=200 -> the eval set BECOMES LibriSpeech dev-clean, speaker-STRATIFIED to
         200 clips = all 40 speakers x 5 clips (verified). Selection therefore runs on voices
         absent from training. The old dev shares ALL 178 of its speakers with train, and is
         retained only as a logged witness. This matters because SFT selects on dev-CE, and
         that is precisely how the 100h chain was lost: its epoch 16 scored BETTER on the
         overlapping dev and WORSE on test than epoch 11.
         dev-clean is stored in SPEAKER ORDER -- slicing [:200] would give 4 speakers, worse
         than the 6-speaker split that caused the original failure. Hence the stratifier.

    Everything else is held: 8550 clips, 40 epochs, lr 1e-3, batch 8, ce_weight 1.0, const
    schedule, patience 4, conv/stride-2, suffix train mask, blockwise eval mask, stair
    attention. Per-epoch W&B now carries blank_rate, the CE/CTC balance, and both dev WERs.

    MUST launch with --detach.
    """
    fc = ground.spawn(data_path="100h", tag="sft30h_blank_stair", epochs=40, subset_n=8550,
                      lr_adapter=1e-3, batch_clips=8, eval_every=1, ce_weight=1.0,
                      schedule="const", patience=4, adapter_kind="conv",
                      adapter_stride=2, train_mask="suffix", eval_mask="blockwise",
                      init_from="/data/ctc_g30h_blank_best.pt", dev_n=128,
                      attn_mode="stair", dev_clean_n=200)
    print(f"spawned sft30h_blank_stair -> {fc.object_id}")
    print("champion's stage-2 for reference: sft30h_stair, warm from ctc_g30h_best (0.5156)")


@app.local_entrypoint()
def g30h_blank():
    """FULL CHAIN, STAGE 1 -- the champion's grounding config with the trainable CTC blank.

    Byte-identical to `ground30h` (which produced ctc_g30h_best, the grounding the 6.05%
    champion was built on): 30h = 8550 clips, 60 epochs, lr 1e-3, batch 16, cosine, CTC-only,
    conv/stride-2, manifold early-stop, dev_n 128. THE ONLY DIFFERENCE IS THE BLANK.

    Justification: at 10h the same single-variable change took grounding dev-WER 0.6067 ->
    0.175 (-71% relative) with blank settling at a healthy ~47% (not the peaky attractor) and
    manifold-cos unchanged, i.e. the adapter output still lives in the embedding space.

    Note the champion's ENTIRE chain inherited the broken blank -- grounding, and SFT too
    (sft30h_stair runs ce_weight=1.0, which is CE **+ CTC**). So this is not a marginal
    improvement to a healthy pipeline; it repairs a defect that was present throughout.

    NEXT after this: sft30h_blank_stair (warm from ctc_g30h_blank_best), then LoRA, then ONE
    test-clean decode against the 6.05% champion.

    MUST launch with --detach.
    """
    fc = ground.spawn(data_path="100h", tag="g30h_blank", epochs=60, subset_n=8550,
                      lr_adapter=1e-3, batch_clips=16, eval_every=2, ce_weight=0.0,
                      schedule="cosine", patience=0, adapter_kind="conv",
                      adapter_stride=2, stop_metric="manifold", dev_n=128)
    print(f"spawned g30h_blank -> {fc.object_id}")
    print("BASELINE: ctc_g30h_best (same config, unreachable blank) is what the 6.05% champion used")


@app.local_entrypoint()
def adapter_s1_arms():
    """ADAPTER TOPOLOGY at 12.5 Hz -- the three-arm design that was never actually run.

    WHY REDO IT. Every previous adapter comparison used the BROKEN BLANK (conv 0.607,
    proj2 0.867, convstack 0.925). Those numbers measured a defect, not an architecture --
    exactly like the stride-1 failures did. With the blank repaired, conv grounds to 0.175
    at 6.25 Hz and 0.151 at 12.5 Hz, so the deep variants deserve a fair test.

    WHY THREE ARMS AND NOT TWO. `convstack` adds BOTH a pointwise residual MLP (the same one
    `proj2` adds) AND two k=5 depthwise-separable temporal convs. Verified from the state
    dicts: convstack carries tconvs.* AND proj2.*. So "convstack vs conv" confounds temporal
    context with pointwise depth. The clean contrasts are:
        conv      -> proj2       isolates POINTWISE DEPTH   (no temporal context added)
        proj2     -> convstack   isolates TEMPORAL CONTEXT  (240ms -> ~880ms receptive field)
    Only the second answers the question we care about.

    WHY AT STRIDE 1. blank_s1 (conv @ 12.5 Hz) is already beating the 6.25 Hz baseline
    (0.151 vs 0.175), so 12.5 Hz is the configuration worth optimising. Testing topology at
    a frame rate we are about to abandon would answer the wrong question. The conv arm
    (blank_s1) is already running and forms the third arm of this comparison.

    SINGLE VARIABLE per arm: byte-identical to blank_s1 except adapter_kind.

    MUST launch with --detach.
    """
    for kind in ["proj2", "convstack"]:
        fc = ground.spawn(data_path="100h", tag=f"blank_s1_{kind}", epochs=50, subset_n=2850,
                          lr_adapter=1e-3, batch_clips=16, eval_every=2, ce_weight=0.0,
                          schedule="cosine", patience=0, adapter_kind=kind,
                          adapter_stride=1, stop_metric="manifold", dev_n=128)
        print(f"spawned blank_s1_{kind} -> {fc.object_id}")
    print("third arm already running: blank_s1 (conv @ stride 1)")
    print("PRIOR, all with the BROKEN blank: conv 0.607 / proj2 0.867 / convstack 0.925")


@app.local_entrypoint()
def stride_seeds():
    """SETTLE 12.5 Hz vs 6.25 Hz: 3 seeds x 2 strides, on a large speaker-disjoint dev.

    WHY THIS EXISTS. The frame-rate decision currently rests on ONE seed per arm, compared on
    the MINIMUM of a noisy plateau, measured on 128 speaker-overlapping clips:
        stride 1 (12.5 Hz)  best 0.14850   final 0.16307
        stride 2 (6.25 Hz)  best 0.17532   final 0.18209
    The direction agrees on both statistics, but against a measured 128-clip sampling sd of
    0.0109 that is 2.4 sd (best) and 1.7 sd (final). This file's own plateau analysis says a
    single-seed min-based comparison can only resolve effects above ~0.026, and the effect is
    0.0265 -- exactly at the limit, computed from the order statistic that analysis says to
    treat as decoration.

    WHY IT MATTERS ENOUGH TO PAY FOR. Stride 1 roughly DOUBLES the sequence length and hence the
    cost of SFT and LoRA. Settling it at the decoder-free grounding stage costs ~$6; guessing
    wrong costs a ~$16 premium on the expensive stages. Cheaper to measure than to bet.

    THREE THINGS THIS FIXES vs the original comparison:
      1. THREE SEEDS per arm, so the comparison is between distributions rather than points.
      2. subset_seed PINNED at 0 while seed varies -- the training data is IDENTICAL across
         seeds, so only initialisation and batch order move. Previously one seed drove both and
         a seed study would have varied data and init together.
      3. dev_clean_n=1000: a large SPEAKER-DISJOINT eval instead of 128 overlapping clips.
         CONSEQUENCE, and the easiest mistake to make here: the numbers this produces are on a
         DIFFERENT eval set from the 0.14850/0.17532 above, so they are NOT comparable to them.
         Only the six new arms may be compared to each other. The result key also changes to
         'final_devCLEAN_wer' (eval_label becomes "devCLEAN" once the swap happens).
         Grounding eval is decoder-free, so this is nearly free, and it cuts the sampling sd
         from ~0.0109 toward ~0.0034 (measured ladder in tier1_audit).

    HOW TO READ IT -- pre-registered, before any number exists. Compare PLATEAU MEANS (now
    emitted automatically with sd, stationarity and the noise-predicted minimum), NOT best
    epochs. With n=3 per arm:
      * all three stride-1 means below all three stride-2 means -> adopt 12.5 Hz for the final
        run and accept the doubled cost.
      * distributions overlap -> the frame-rate effect is not resolvable at this scale; keep
        6.25 Hz, because the cheaper option wins ties and grounding gains have translated at
        roughly 1/7 to end-to-end in the one case measured (blank fix: -74.9% grounding,
        -10.3% test-clean).
      * any arm reporting stationary=False -> that arm did not converge; extend it before
        drawing any conclusion.

    Cost ~$6 (stride 2 has half the frames, so it is cheaper than stride 1). MUST use --detach.
    """
    for stride in (1, 2):
        for sd in (0, 1, 2):
            fc = ground.spawn(data_path="100h", tag=f"fr_s{stride}_seed{sd}", epochs=50,
                              subset_n=2850, lr_adapter=1e-3, batch_clips=16, eval_every=2,
                              ce_weight=0.0, schedule="cosine", patience=0, adapter_kind="conv",
                              adapter_stride=stride, stop_metric="manifold",
                              seed=sd, subset_seed=0, dev_n=128, dev_clean_n=1000)
            print(f"spawned fr_s{stride}_seed{sd} -> {fc.object_id}")
    print("compare PLATEAU MEANS across seeds, not best epochs")
    print("read the key 'final_devCLEAN_wer' / plateau.mean -- NOT 'final_dev_wer'")
    print("DO NOT compare these to the prior 0.14850/0.17532: those were 128 SPEAKER-OVERLAPPING")
    print("clips, these are 1000 DISJOINT ones. Different eval set => different absolute scale.")
    print("Only the six new arms are comparable to each other. Also report 'skipped' per arm:")
    print("stride 2 halves the frames, so in PRINCIPLE more clips could be CTC-infeasible and be")
    print("dropped. MEASURED in the prior pair, that effect is ZERO: skipped=0 in both arms, and")
    print("token_starvation_result puts pct_violating_TRUE_constraint at 0.0 with 2.09 median")
    print("frames per token. So report skipped to CONFIRM it stays 0, not because it is expected")
    print("to differ -- if it ever becomes nonzero the arms train on different data and the")
    print("comparison is void.")


@app.local_entrypoint()
def blank_stride1():
    """12.5 Hz WITH the trainable blank -- the frame-rate question, tested fairly for the
    first time.

    WHY IT IS BEING REVISITED. The frame-rate hypothesis was refuted TWICE, and both
    refutations still stand: short words fail LEAST (1-2 phoneme words 2.57% vs 3+ 7.14%),
    and multi-token words have MORE frame headroom than single-token ones, not less. So
    6.25 Hz does not damage the audio.

    But there is a THIRD, INDIRECT mechanism that survives both refutations, and it is
    arithmetic, not speculation. MEASURED: 2.09 frames/token x 1.11 tokens/word = 2.32
    adapter frames per word. CTC hard-requires frames >= units, so the target vocabulary
    must have <= 2.32 units/word:
        SDAR 151,670    1.11 units/word   FEASIBLE   (2.09x margin)
        phonemes ~40    3.67 units/word   INFEASIBLE (0.63x)
        characters ~30  5.34 units/word   INFEASIBLE (0.43x)
    i.e. **the frame rate FORCES a word-level vocabulary**, a word-level vocabulary is
    necessarily huge, and at 30h only 10.14% of its 151,670 classes are ever observed. That
    starvation is what the multi-token failure tracks. The frame rate does not hurt the
    acoustics -- it constrains which vocabulary is legal.

    WHY THE PREVIOUS 12.5 Hz FAILURES DO NOT SETTLE IT. Both stride-1 arms were trained
    BEFORE the blank fix and reached 94.92% / 98.63% readout WER. With an unreachable blank
    every frame must emit a real token, so spurious output scales with FRAME COUNT -- and
    stride 1 has twice as many frames. Compare stride-2 at 60.06% under the same defect.
    The stride-1 catastrophe is exactly what the blank defect predicts, amplified 2x. The
    frame rate has therefore never been tested on a model that could abstain.

    SINGLE VARIABLE: byte-identical to `blank_fix` (blank_conv_s2, dev-WER 0.175) except
    adapter_stride=1. Same data, seed, LR, schedule, batch, epochs, stop metric, dev set --
    deliberately the SAME (overlapping) dev as the baseline, because changing the eval set
    too would make the comparison two-variable.

    READ IT:
      * grounds to ~0.175 or better -> 12.5 Hz is viable now, which unlocks phoneme-level
        CTC (3.67 units/word vs 4.64 frames/word available) and with it a vocabulary that
        is not data-starved. That is the first real route to the multi-token bottleneck.
      * still catastrophic (>0.9) -> the frame rate genuinely cannot ground here, the blank
        was not the explanation, and the question is closed for good.

    Cost ~$1.5. Decoder never loaded. MUST launch with --detach.
    """
    fc = ground.spawn(data_path="100h", tag="blank_s1", epochs=50, subset_n=2850,
                      lr_adapter=1e-3, batch_clips=16, eval_every=2, ce_weight=0.0,
                      schedule="cosine", patience=0, adapter_kind="conv",
                      adapter_stride=1, stop_metric="manifold", dev_n=128)
    print(f"spawned blank_s1 -> {fc.object_id}")
    print("BASELINE: blank_conv_s2 dev-WER 0.175 (identical config, stride 2)")
    print("PRIOR (broken blank): stride-1 arms reached 94.92% / 98.63% readout WER")


@app.local_entrypoint()
def aux_phone():
    """PHONEME AUXILIARY CTC -- the only lever that attacks the multi-token bottleneck.

    THE BOTTLENECK, as measured, not assumed. Multi-token words fail 7.46x more often than
    single-token ones (81.72% vs the corrected 77.84% after the blank fix -- the ratio WIDENED,
    so the blank fix did not touch this). The chain behind it:
        6.25 Hz -> 2.32 frames/word -> only a WORD-level vocabulary is CTC-legal
        -> 151,670 classes -> only 10.14% are EVER seen at 30h
        -> rare words are assembled from token classes with almost no examples.
    Every rejected fix (more data, receptive field, decode-side length control, block
    boundaries, embedding geometry) left this chain intact. This one breaks it: it supervises
    the SAME adapter output with a 39-class target that is DENSELY observed -- every phone
    appears thousands of times per epoch, so no class is starved.

    WHY IT IS ONLY POSSIBLE NOW. CTC hard-requires frames >= units. Measured units/word:
        6.25 Hz: 2.32 frames/word available.  phonemes p5 0.52 -> 98.0% INFEASIBLE
        12.5 Hz: 4.64 frames/word available.  phonemes p5 1.03 ->  2.8% infeasible
    So this experiment was arithmetically impossible until `blank_s1` showed 12.5 Hz actually
    grounds (0.1485, BETTER than 6.25 Hz's 0.175). The blank fix is what made 12.5 Hz viable,
    and 12.5 Hz is what makes phonemes legal. That ordering is the whole reason this is next.

    THE 2.8% ARE HANDLED, NOT HIDDEN. The aux CTCLoss is constructed with
    zero_infinity=FALSE on purpose. Infeasible clips are detected explicitly, skipped, and
    COUNTED (aux_infeasible in W&B). zero_infinity would have returned 0.0 for them -- a value
    indistinguishable from a perfectly-fit clip -- silently biasing the head against fast
    speech with no trace in any log.

    THE AUX HEAD IS TRAINING-ONLY. It is a second readout of h, never used at inference, so
    the adapter output still has to live in the decoder's embedding space. Nothing downstream
    changes; the E-head readout and its blank are untouched.

    SINGLE VARIABLE: byte-identical to `blank_s1` (dev-WER 0.1485) except aux_phone_w=0.3.
    Same data, seed, LR, schedule, batch, epochs, stop metric, dev set, adapter, stride.

    WEIGHT CHOICE: 0.3. The aux term is an auxiliary REGULARISER, not a co-objective -- the
    reported metric is still the E-head readout. Large enough to shape h (aux CTC starts ~3.7
    nats vs the E-head's ~1-2, so 0.3 makes the gradients comparable), small enough that if it
    is actively harmful the primary objective still dominates and we see a mild, readable
    regression rather than a collapse.

    PRE-REGISTERED READINGS (declared BEFORE the run, so the result cannot be reinterpreted):
      * dev-WER materially below 0.1485 -> the dense-target hypothesis holds; carry the aux
        head into the 30h chain and re-measure the multi-token ratio, which is the number
        that actually has to move.
      * dev-WER ~0.1485 (within noise) -> h already encodes phonetics; the phoneme signal is
        redundant, and vocabulary starvation is NOT fixable from the encoder side. The next
        lever is the decoder-side readout, not the target.
      * dev-WER worse -> the two CTC alignments fight (they impose different segmentations of
        the same frames). Retry once at 0.1 before discarding; if it still hurts, discard.
      * aux_infeasible far above ~3% -> the frame arithmetic is wrong and the whole premise
        needs re-measuring before any conclusion is drawn from the WER.

    Cost ~$1.5. Decoder never loaded (ce_weight=0). MUST launch with --detach.
    """
    fc = ground.spawn(data_path="100h", tag="aux_phone_s1", epochs=50, subset_n=2850,
                      lr_adapter=1e-3, batch_clips=16, eval_every=2, ce_weight=0.0,
                      schedule="cosine", patience=0, adapter_kind="conv",
                      adapter_stride=1, stop_metric="manifold", dev_n=128,
                      aux_phone_w=0.3)
    print(f"spawned aux_phone_s1 -> {fc.object_id}")
    print("BASELINE: blank_s1 dev-WER 0.1485 (identical config, aux_phone_w=0.0)")


@app.local_entrypoint()
def blank_fix():
    """TRAINABLE CTC BLANK -- single-variable test against the measured baseline.

    ROOT CAUSE (all measured, see modal_apps/blank_reachability.py):
      ||E[MASK_ID]|| = 0.387 vs median token row 1.589 (4.1x short); blank logit rank median
      72,770 / 151,936; median logit gap (top - blank) 43.8 -> p(blank) ~ 1e-19;
      cosine(adapter output, E[MASK_ID]) = -0.058; blank argmax on 0.00% of frames.
      CTC was training with a blank it could not emit, so no frame could abstain: acoustic
      uncertainty had to surface as a wrong real token (the measured rank-2 failures) or as
      an insertion (~41.7% insertion rate at the readout).

    THE CHANGE: blank gets its own trainable direction (2,049 params) appended as class V.
    Real tokens still read through the frozen E, so the embedding-space constraint is
    untouched, and the blank head is training-only.

    SINGLE VARIABLE: byte-identical config to `tab_conv_s2` (dev-WER 0.6067, epoch 46) --
    same data, seed, LR, schedule, batch, epochs, stop metric, adapter_kind. Only the blank.

    PRE-REGISTERED READINGS:
      * dev-WER materially below 0.6067 AND blank% > 0  -> the fix works.
      * blank% stays ~0                                  -> blank is still unusable; the
        defect is deeper than the parameterisation.
      * blank% -> >90% and dev-WER worsens               -> the PROVEN peaky attractor
        (Zeyer et al. arXiv:2105.14849). Mitigation is published: label priors
        (arXiv:2406.02560). This is a known risk, instrumented from epoch 1, not a surprise.
      * blank% healthy but dev-WER flat                  -> blank was not the bottleneck.

    MUST launch with --detach.
    """
    fc = ground.spawn(data_path="100h", tag="blank_conv_s2", epochs=50, subset_n=2850,
                      lr_adapter=1e-3, batch_clips=16, eval_every=2, ce_weight=0.0,
                      schedule="cosine", patience=0, adapter_kind="conv",
                      adapter_stride=2, stop_metric="manifold", dev_n=128)
    print(f"spawned blank_conv_s2 -> {fc.object_id}")
    print("BASELINE TO BEAT: ctc_tab_conv_s2_best dev-WER 0.6067 (identical config, frozen blank)")


@app.local_entrypoint()
def graft_control():
    """THE CONTROL the graft needs to mean anything.

    graft_convstack warm-started convstack from ctc_tab_conv_s2_best (0.6067) and reached
    0.547 in 30 epochs. But it also got 30 MORE EPOCHS than the baseline. So the gain is
    confounded: temporal context, or just more training?

    This is the identical run with adapter_kind="conv" -- same source checkpoint, same lr
    1e-4, same 30 epochs, same data/seed/schedule/batch. The ONLY difference is the absence
    of the temporal convs (and of proj2, which convstack also carries; note that means this
    control isolates "the convstack additions as a bundle", not the temporal convs alone).

    READ: conv-continued also reaches ~0.547 -> the extra capacity did nothing, the gain was
    training time, and the architectural story stays dead. conv-continued plateaus near 0.607
    -> the added context is doing real work.
    """
    fc = ground.spawn(data_path="100h", tag="graft_ctrl_conv_s2", epochs=30, subset_n=2850,
                      lr_adapter=1e-4, batch_clips=16, eval_every=2, ce_weight=0.0,
                      schedule="cosine", patience=0, adapter_kind="conv",
                      adapter_stride=2, stop_metric="manifold", dev_n=128,
                      init_from="/data/ctc_tab_conv_s2_best.pt")
    print(f"spawned graft_ctrl_conv_s2 -> {fc.object_id}")
    print("graft (convstack) reached 0.547; source checkpoint was 0.6067")


@app.local_entrypoint()
def graft_convstack():
    """THE GRAFT — can a WIDER-CONTEXT adapter be trained at all?

    Established: the adapter is the bottleneck for the dominant error class. 70-81% of
    multi-token words are already wrong at its own output (6.74/6.42/6.21x, three
    checkpoints, with a pure-grounding control). Mechanism: Conv1d(k=3,s=2) gives each
    output vector a 240 ms window and ZERO coupling to its neighbours, so the pieces of a
    multi-token word cannot be made to agree. And 64.85% of the words in that error cell were
    NEVER SEEN in training (median count 0) -- they must be SPELLED from sound, not recalled,
    which is exactly what needs neighbouring outputs to cooperate. More LibriSpeech does not
    fix it (100h rescues only 16.68% of them, to a median of ONE occurrence).

    Blocker: convstack will not ground FROM SCRATCH -- 0.925 dev-WER vs conv's 0.607 under an
    identical recipe, despite starting as a zero-init passthrough. So we do not train it from
    scratch. We GRAFT it onto the already-grounded conv adapter: load every shared parameter,
    leave `tconvs.*`/`proj2.*` at their zero init. Verified offline that this start is
    numerically identical (max abs diff 0.0), so the run BEGINS at 0.607 and can only move.

    lr_adapter=1e-4 -- 10x below the from-scratch 1e-3, to protect the grafted weights. Note
    `warm_lr_mult` is now APPLIED (it was previously dead code); it defaults to 1.0, which is
    the historical behaviour, so the warm-start
    LR must be set explicitly; that is why it is passed here rather than relied upon. Adam is
    scale-invariant, so the zero-init modules still move at ~LR despite tiny early gradients --
    no separate high-LR group is needed.

    subset_n=2850 matches the conv baseline exactly, so 0.6067 is a like-for-like reference.

    GATE: convstack must reach ~0.607 (parity). Only then does probing its multi-token ratio
    against conv's ~6.4x mean anything. Below parity -> the wider adapter cannot be trained by
    this objective, and that is the finding.

    MUST launch with --detach.
    """
    fc = ground.spawn(data_path="100h", tag="graft_convstk_s2", epochs=30, subset_n=2850,
                      lr_adapter=1e-4, batch_clips=16, eval_every=2, ce_weight=0.0,
                      schedule="cosine", patience=0, adapter_kind="convstack",
                      adapter_stride=2, stop_metric="manifold", dev_n=128,
                      init_from="/data/ctc_tab_conv_s2_best.pt")
    print(f"spawned graft_convstk_s2 -> {fc.object_id}")
    print("baseline to beat: conv ctc_tab_conv_s2_best dev-WER 0.6067 (epoch 46)")


@app.local_entrypoint()
def temporal_ab():
    """DOES TEMPORAL CONTEXT IN THE ADAPTER FIX MULTI-TOKEN WORDS?

    The measured bottleneck: words needing >1 SDAR token fail 12.1x more often than
    single-token words in the full system, and 6.4-6.7x ALREADY AT THE ADAPTER OUTPUT
    (replicated on 3 conv-topology checkpoints via modal_apps/adapter_probe.py). The
    architectural explanation: `Conv1d(k=3, stride=2)` gives each output vector a 3-frame
    (240 ms) receptive field and ZERO coupling to neighbouring outputs, so a multi-token
    word -- which needs adjacent outputs to AGREE -- cannot be coordinated.

    `adapter_kind="convstack"` adds two k=5 stride-1 depthwise-separable convs BEFORE the
    strided conv, widening the receptive field to ~11 input frames (~880 ms) while leaving
    the frame rate at 6.25 Hz. That is the direct test of the hypothesis.

    WHY BOTH ARMS ARE RETRAINED. Four grounding-ablation checkpoints already exist, but
    (a) their `_best` files sit at epochs 46/50/24/16 -- topology confounded with training
    progress; (b) the two stride-1 arms never grounded at all (readout WER 94.9-98.6%, so
    their multi-token RATIO degenerates to ~1.0 by ceiling effect and measures nothing);
    and (c) the surviving files do not record their data scale, so we cannot prove the old
    conv arm used this config. Retraining both removes every one of those doubts.

    SINGLE VARIABLE: identical data, seed, schedule, LR, batch, epochs, stop metric --
    only `adapter_kind` differs. Grounding only: the 1.7B decoder is never loaded, which is
    what makes this affordable.

    READ IT: probe both at epoch 50 with adapter_probe.py and compare the multi-token /
    single-token ratio. Baseline conv sits at ~6.4x. A materially lower ratio for convstack
    confirms the repair direction at stage 1, without paying for SFT + LoRA. No change, or
    a worse ratio, refutes it -- and that is equally publishable.

    MUST launch with --detach.
    """
    COMMON = dict(data_path="100h", epochs=50, subset_n=2850, lr_adapter=1e-3,
                  batch_clips=16, eval_every=2, ce_weight=0.0, schedule="cosine",
                  patience=0, adapter_stride=2, stop_metric="manifold", dev_n=128)
    for tag, kind in [("tab_conv_s2", "conv"), ("tab_convstk_s2", "convstack")]:
        fc = ground.spawn(tag=tag, adapter_kind=kind, **COMMON)
        print(f"spawned {tag} (kind={kind}, stride=2) -> {fc.object_id}", flush=True)
    print("compare: /data/ctc_tab_conv_s2.pt vs /data/ctc_tab_convstk_s2.pt at epoch 50")


@app.local_entrypoint()
def stride1_probe():
    # "0.6B done right" Step 1: frame-rate decision. Stride-1 conv adapter (12.5Hz prefix,
    # vs the champion's accidental 6.25Hz), CTC-only, otherwise the historical stageA
    # recipe [GIT 7341443]. Verdict: compare dev-WER trajectory vs the champion's cold
    # CTC floor (0.814@ep28, 0.646@ep40, 0.598@ep62 [LOG stageA*.log]). If materially
    # better, the rebuild uses stride 1 and THIS run is its grounding; else stride 2 is
    # kept as a deliberate decision. MUST launch with `modal run --detach`.
    fc = ground.spawn(data_path="100h", tag="ctc06b_s1", epochs=50, subset_n=2850,
                      lr_adapter=1e-3, batch_clips=16, eval_every=2, ce_weight=0.0,
                      schedule="cosine", patience=0, adapter_kind="conv",
                      adapter_stride=1, stop_metric="manifold")
    print(f"spawned ctc06b_s1 server-side: {fc.object_id}")


@app.local_entrypoint()
def sft06b():
    # "0.6B done right" Step 2: SDAR-matched SFT — suffix mask + 1/t weighting (recipe
    # verified against JetAstra/SDAR training source), blockwise eval metric, CE+CTC,
    # warm from the champion's 62-epoch CTC grounding (its true provenance, FINDINGS §13).
    # CONFIG FINALIZED (2026-07-17): stride 2 per the frame-rate decision (FINDINGS
    # section 17 - stride-1 fails to ground); warm-start from the CHAMPION adapter
    # (ctc_ctc_stageAce_best.pt - the original 62-ep grounding file is gone, and
    # "champion + recipe delta" is the cleanest comparison anyway). Final judgment =
    # dev-300 WER at block-2 vs 8.40.
    # Gates: advisory vs the champion's warm trajectory; hard judgment deferred to final
    # WER (recipe change reshapes CE scales — mask-recipe verdict). MUST launch --detach.
    fc = ground.spawn(data_path="100h", tag="sft06b", epochs=40, subset_n=2850,
                      lr_adapter=1e-3, batch_clips=8, eval_every=1, ce_weight=1.0,
                      schedule="const", patience=4, adapter_kind="conv",
                      adapter_stride=2, train_mask="suffix", eval_mask="blockwise",
                      init_from="/data/ctc_ctc_stageAce_best.pt")
    print(f"spawned sft06b server-side: {fc.object_id}")


@app.local_entrypoint()
def ground30h():
    # FINAL from-scratch 30h — STAGE 1: CTC-only grounding (decoder-free, ~cheap), 8550 clips,
    # from scratch (no warm-start), stride-2 -> 6.25Hz, manifold-cos early-stop. Gated MANUALLY
    # on the "click" (dev-WER breaking down like the champion's ep~28; at 3x data expect earlier).
    # MUST launch: modal run --detach modal_apps/stage_ctc.py::ground30h
    fc = ground.spawn(data_path="100h", tag="g30h", epochs=60, subset_n=8550,
                      lr_adapter=1e-3, batch_clips=16, eval_every=2, ce_weight=0.0,
                      schedule="cosine", patience=0, adapter_kind="conv",
                      adapter_stride=2, stop_metric="manifold", dev_n=128)
    print(f"spawned g30h server-side: {fc.object_id}")


@app.local_entrypoint()
def sft30h():
    # FINAL from-scratch 30h — STAGE 2: CE+CTC SFT through the frozen decoder, corrected suffix
    # recipe + blockwise eval, warm from g30h grounding (init_from is FATAL if missing -> no
    # silent cold start). Launch ONLY after ground30h fully completes.
    # modal run --detach modal_apps/stage_ctc.py::sft30h
    fc = ground.spawn(data_path="100h", tag="sft30h", epochs=40, subset_n=8550,
                      lr_adapter=1e-3, batch_clips=8, eval_every=1, ce_weight=1.0,
                      schedule="const", patience=4, adapter_kind="conv",
                      adapter_stride=2, train_mask="suffix", eval_mask="blockwise",
                      init_from="/data/ctc_g30h_best.pt", dev_n=128)
    print(f"spawned sft30h server-side: {fc.object_id}")


@app.local_entrypoint()
def sft30h_stair():
    # FINAL 30h NATIVE — STAGE 1: identical to sft30h EXCEPT attn_mode="stair" (SDAR-native
    # block-causal attention, engine convention). Warm from the SAME reused grounding
    # (ctc_g30h_best — convention-free). Fresh tag 'sft30h_stair' (never reuse sft30h — the
    # attn_mode resume-assert + id collision guard both fire on a stale tag). Epoch-1 self-check
    # verifies the stair mask reaches SDPA before real spend. See the 30h-era run plan (off-repo).
    # modal run --detach modal_apps/stage_ctc.py::sft30h_stair
    fc = ground.spawn(data_path="100h", tag="sft30h_stair", epochs=40, subset_n=8550,
                      lr_adapter=1e-3, batch_clips=8, eval_every=1, ce_weight=1.0,
                      schedule="const", patience=4, adapter_kind="conv",
                      adapter_stride=2, train_mask="suffix", eval_mask="blockwise",
                      init_from="/data/ctc_g30h_best.pt", dev_n=128, attn_mode="stair")
    print(f"spawned sft30h_stair server-side: {fc.object_id}")


@app.local_entrypoint()
def stageA_ce():
    # CORRECTED Stage A, FROM SCRATCH: adapter trained THROUGH the frozen decoder
    # (masked-block CE) + scale-fixed CTC, LoRA OFF. Early-stop on HELD-OUT dev CE (standard
    # validation loss), best-dev-CE checkpoint kept. Watch dev-CE fall and samples track audio.
    print(ground.remote(data_path="100h", tag="ctc_stageAce", epochs=12, subset_n=2850,
                        lr_adapter=1e-3, batch_clips=8, eval_every=1, ce_weight=1.0,
                        init_from="", schedule="cosine", patience=3))


# ============================================================================================
#  THE 30h PLAN — stages 1 and 2. Launch in order; each depends on the previous one's output.
#  Every value below is either MEASURED (cited) or inherited-and-flagged. Nothing is a guess.
# ============================================================================================


@app.local_entrypoint()
def p1_ground():
    """STAGE 1 — grounding at 12.5 Hz on 30h. The base of the whole chain.

    FRAME RATE = 12.5 Hz (adapter_stride=1). Settled by the six-arm seed study, not by argument:
        stride 1 plateau means  0.15856 / 0.16354 / 0.16400   mean 0.16203
        stride 2 plateau means  0.18534 / 0.18669 / 0.18541   mean 0.18581
    Complete separation, which at n=3 vs 3 is p = 1/C(6,3) = 0.05 exactly -- the strongest
    result attainable at that sample size -- and a 12.80% relative gap against the pre-registered rule.
    CORRECTION: the committed pre-registration (stride_seeds docstring) is COMPLETE SEPARATION
    of plateau means, with ties going to the cheaper arm. The 10% relative bar was added later
    in review and is NOT part of it -- calling it pre-registered would retro-fit a threshold the
    data happens to clear. Separation alone is what was registered, and separation was met. Worst-case margin 0.02134 vs a within-run PLATEAU sd of ~0.002 (epoch-to-epoch scatter within
    one arm -- NOT sampling noise; conflating those two is an error I made and corrected).
    Six arm artifacts: artifacts/probes/ctc_result_fr_s*_seed*.json

    WHY 12.5 Hz PLAUSIBLY MATTERS BEYOND THE WER DELTA. Multi-token words fail 11.8x more often
    than single-token ones and carry ~49% of remaining errors, and the failure is at the ADAPTER
    (the frozen decoder knows these words; it is being handed smeared evidence -- 'homesickness'
    -> 'homelickness'). A multi-piece word needs distinct evidence at each token position; at
    6.25 Hz there are ~2.09 frames per token, at 12.5 Hz ~4.2. This is a PREDICTION, testable
    after stage 3 by recomputing per-piece-count failure rates.

    patience=0 -- no early stopping. The grounding selection metric is flat from epoch 12 to 52,
    and manifold-cos (which patience would count) peaks at epoch 2; an assert in this file
    forbids patience>0 with stop_metric="manifold" for exactly that reason.

    dev_clean_n=1000 -- speaker-disjoint, round-robin stratified. Measured sampling sd (tier1_audit_result.json,
    variance_decomposition: sd ACROSS DISJOINT SUBSETS) 0.01087 at n=128 -> 0.00337 at n=1024,
    a ~3.2x reduction. NOTE the n=1024 figure rests on only 2 disjoint subsets, so it is itself
    weakly estimated (and the dev split it is drawn from shares ALL 178 of its
    speakers with train -- dev_overlap.json: 300 clips, 178 speakers; the 128-clip slice is a
    subset of those, it cannot itself contain 178). The old dev survives as a non-selecting witness.

    subset_n=8550, lr_adapter=1e-3, batch_clips=16 -- matched to the champion's g30h so this is
    a like-for-like base. EPOCHS=40, NOT the champion's 60, and that deviation is deliberate:
    convergence tracks STEPS, not epochs. The 10h study converged by ~epoch 8 = 22,800 steps;
    30h reaches 22,800 steps at epoch 2.7, so this run should converge by epoch ~3-5 and epochs
    5-60 would have been pure plateau -- 6.8 h and ~$7.47 to confirm a flat line. 40 epochs is
    4.5 h / ~$4.98 and still leaves a 10-eval plateau window (eval_every=2 -> 20 evals, second
    half = 10, halves of 5 for the stationarity test). The champion's 60 was itself an
    unquestioned inherited default, at a different frame rate.
    DO NOT try to extend this by resuming with a larger `epochs`: total_steps is recomputed from
    the CURRENT argument while gstep resumes, so the cosine schedule stretches and the LR jumps
    back up mid-run, and _MUST_MATCH does not include `epochs` to catch it. At 10h/12.5Hz the conv adapter broke through at epoch 8 and
    plateaued by ~12 (W&B blank_s1); 3x the data means more steps per epoch, so 60 is ample.
    (Those epoch figures come from the W&B history of blank_s1; the stored result JSON keeps no
    per-epoch curve, so they are not reproducible from this repo alone.)

    Cost ~$7 (measured: $2.00 per 12.5 Hz arm at 10h/50ep, scaled 3x data x 1.2x epochs).
    MUST launch with --detach.
    """
    fc = ground.spawn(data_path="100h", tag="p1_g30h_s1", epochs=40, subset_n=8550,
                      lr_adapter=1e-3, batch_clips=16, eval_every=2, ce_weight=0.0,
                      schedule="cosine", patience=0, adapter_kind="conv",
                      adapter_stride=1, stop_metric="manifold",
                      seed=0, subset_seed=0, dev_n=128, dev_clean_n=1000, keep_all=True)
    print(f"spawned p1_g30h_s1 -> {fc.object_id}")
    print("READ: plateau.mean on final_devCLEAN_wer, and stationary MUST be True.")
    print("GATE: if stationary is False the run has not converged -- extend before using it.")
    print("NOTE: _best.pt is the MINIMUM dev-WER over ~30 evals, and on this plateau the")
    print("minimum is a NOISE DRAW: across the six stride arms, min-minus-expected-if-noise")
    print("was within +/-0.0017 (mean |gap| 0.0009) against a plateau sd of ~0.002. keep_all=True")
    print("so every epoch survives and stage 2 is not locked into that draw. The spread is small")
    print("(~0.002 on the CTC readout, ~1/7 of which translates), so this is optionality, not a")
    print("known error -- ~0.63 GB (30 evals x 21 MB), unrecoverable after the fact.")
    print("WATCH epochs 1-4 in W&B: `scale`, `gain`, `gain_drift_x`. This is the FIRST run where")
    print("and norm.weight are NOT weight-decayed (they were, at torch's inherited 1e-2). The")
    print("previously measured s: 40 -> 8.44 drift happened WITH that decay pulling it down;")
    print("without it the scale may behave differently. Instrumented, not predicted.")


@app.local_entrypoint()
def p1b_graft():
    """STAGE 1b — does a WIDER-CONTEXT adapter beat conv, at 12.5 Hz, with a matched control?

    WHY THIS IS THE HIGHEST-VALUE OPEN LEVER. The dominant error class is multi-token words,
    and it is an ADAPTER problem. conv gives each output a 240 ms window (measured: 3 encoder
    frames of gradient support). convstack widens that to 880 ms (11 frames) -- roughly the span
    of a long word. Both figures measured by gradient support, not read off a docstring.

    WHY GRAFT AND NOT FROM SCRATCH. convstack cannot be trained from scratch -- three separate
    attempts stalled near WER 1.0 (W&B: tab_convstk_s2 0.931 at ep50; ga_convstk_s1 0.949;
    blank_s1_convstack sat at ~0.98 for 34 of 50 epochs before reaching only 0.205 vs conv's
    0.159). It is a zero-init passthrough at initialisation -- verified here offline that
    max|conv(x) - grafted_convstack(x)| == 0.0 -- so the failure is optimisation, not capacity.
    Grafting onto an already-grounded conv adapter skips the stall entirely.

    THE PRIOR RESULT THIS REPEATS PROPERLY. graft_convstk_s2 went 0.764 -> 0.547 over 30 epochs
    and was STILL DESCENDING, while its matched control graft_ctrl_conv_s2 stayed flat at
    0.631 -> 0.623. That is a 12% relative win with the control proving it is the receptive
    field and not the warm-start or the lower LR. But it was at 6.25 Hz, BEFORE the blank fix,
    and no artifact was ever written -- it survives only in W&B. So it is promising, not
    established, and it is redone here in the current regime.

    THE CONTROL IS NOT OPTIONAL. Without graft_ctrl the convstack number is unattributable:
    both arms are warm-started identically at the same reduced LR, and differ ONLY in
    adapter_kind. That is what makes the comparison mean anything.

    lr_adapter=1e-4 -- 10x below the from-scratch rate, to protect the grafted weights.
    NOTE warm_lr_mult is NOT used: it is applied only in the `schedule="const"` branch, and this
    runs on cosine, so it would be silently inert. The protection comes from lr_adapter itself.

    GATE, pre-registered: convstack must beat the conv control on plateau mean at matched
    epochs. If it does not, the wider adapter is not trainable by this objective and that is
    the finding -- proceed to stage 2 with conv.

    Cost ~$14 for both arms. Requires p1_ground to have finished.
    MUST launch with --detach.
    """
    for kind in ("convstack", "conv"):
        # 40 epochs, matched to p1 -- and ample. The prior graft ran 30 epochs at 10h = 30 x
        # 178 = 5,340 optimizer steps and was still descending. At 30h there are 534 steps per
        # epoch, so that entire prior run is reproduced by epoch 10 here; 40 epochs is ~4x it.
        # This was left at 60 when p1 was cut to 40 -- and this stage is TWO arms, so it is the
        # worst place to leave slack: 60 -> 40 saves ~4.6 h and ~$5 across the pair.
        fc = ground.spawn(data_path="100h", tag=f"p1b_graft_{kind}", epochs=40, subset_n=8550,
                          lr_adapter=1e-4, batch_clips=16, eval_every=2, ce_weight=0.0,
                          schedule="cosine", patience=0, adapter_kind=kind,
                          adapter_stride=1, stop_metric="manifold",
                          init_from="/data/ctc_p1_g30h_s1_ep40.pt",
                          seed=0, subset_seed=0, dev_n=128, dev_clean_n=1000, keep_all=True)
        print(f"spawned p1b_graft_{kind} -> {fc.object_id}")
    print("COMPARE: p1b_graft_convstack vs p1b_graft_conv on plateau.mean -- the CONTROL is the")
    print("baseline, NOT p1_g30h_s1, because both graft arms share the reduced LR and warm start.")


@app.local_entrypoint()
def p2_probe(kind: str = "conv", init: str = ""):
    """P2 PROBE — 2 epochs, ~$0.60, to SET ce_weight from measurement instead of argument.

    WHAT IS UNRESOLVED. block_norm multiplies the CE term by Lt/BL. Measured on 7,135 real
    train-clean-100 transcripts: median Lt = 44, so the factor is 11.00x (mean 10.18x, p10-p90
    5x-14x). The champion's SFT ran with the flag OFF and logged CE:CTC = 0.4-0.5x at steady
    state -- CTC-dominated. With it ON that becomes ~4.4-5.5x -- CE-dominated.

    So `ce_weight=1.0` is UNIT-correct (verified by execution: nn.CTCLoss reduction='mean' is
    mean nats per TARGET token; with discrete_mask, sum(ce_i/t) == w*mean_ce exactly; block_norm
    divides by w, leaving mean_ce -- the same unit). But same unit is NOT same magnitude, and
    whether 1:1 in units is OPTIMAL for WER is untested. Nobody has run this regime.

    WHY A PROBE AND NOT JUST LAUNCHING. You would discover a bad balance only after committing
    ~$16. Two epochs cost ~$0.60 and every number needed is ALREADY logged per epoch:
        loss_ce, loss_ctc     -> the real magnitude ratio, not the derived one
        clip_hit_rate, grad_norm_mean -> whether the 11x rescale saturates the 1.0 clip
        gain, gain_drift_x, scale     -> the redundancy triple, live

    HOW TO READ IT. For calibration, BOTH champions trained at 70-97% clip-hit with gradient
    norms 3-5x the threshold, so heavy clipping is this project's normal operating regime, not a
    failure. What would be a real warning is a diverging loss, or a CE:CTC ratio far outside the
    ~4-6x the derivation predicts.

    SEPARATE TAG on purpose: writing to p2_sft30h_* would leave stale checkpoints that make the
    real p2 resume from a 2-epoch run under a 40-epoch config -- exactly the hazard preflight
    check 4 exists to catch.

    MUST launch with --detach.
    """
    _EP_FINAL = 40
    src = init or {"conv": f"/data/ctc_p1_g30h_s1_ep{_EP_FINAL}.pt",
                   "convstack": f"/data/ctc_p1b_graft_convstack_ep{_EP_FINAL}.pt"}[kind]
    fc = ground.spawn(data_path="100h", tag=f"p2probe_{kind}", epochs=2, subset_n=8550,
                      lr_adapter=1e-3, batch_clips=8, eval_every=1, ce_weight=1.0,
                      schedule="const", patience=0, adapter_kind=kind, adapter_stride=1,
                      train_mask="suffix", eval_mask="blockwise", attn_mode="stair",
                      init_from=src, seed=0, subset_seed=0, dev_n=128, dev_clean_n=1000,
                      discrete_mask=True, block_norm=True, eos_pad=True, force_full=0.3,
                      keep_all=False)
    print(f"spawned p2probe_{kind} -> {fc.object_id}  (init_from {src})")
    print("READ: loss_ce / loss_ctc ratio, clip_hit_rate, grad_norm_mean, gain_drift_x.")
    print("Then set ce_weight for the real p2 from THOSE numbers, not from the derivation.")


@app.local_entrypoint()
def p2_sft(kind: str = "conv", init: str = "", cold: bool = False, tag_suffix: str = ""):
    """STAGE 2 — SFT through the frozen decoder, with the objective fixes ACTUALLY ENABLED.

    THE HEADLINE FIX. The four objective flags took stage 3 from 7.29 to 6.05 -- the single
    largest win in the project. They were ported into this function earlier, but the launcher
    (`sft30h_blank`) passes NONE of them, and all four default False. So every SFT run to date,
    including the champion's, trained a DIFFERENT objective from the stage that follows it.
    This entrypoint sets all four.

    ce_weight=1.0 IS NOW A GENUINE 1:1, and this is derived rather than asserted. With
    discrete_mask, the CE term is
        sum(ce_i / t) = (w/n) * n * mean_ce = w * mean_ce,     t = n/w
    and block_norm divides by w = (s1-s0), giving exactly `ce_weight * mean_ce` -- mean nats per
    masked token. nn.CTCLoss uses reduction="mean", i.e. mean nats per target token. Same unit.
    WITHOUT block_norm the CE term is divided by Lt instead, making it a factor Lt/4 smaller
    (median Lt is ~44, so ~11x). The old "CTC dominates the gradient" reading was a denominator
    artefact, not a property of the task.

    THE RISK THIS CREATES, and how it is caught. That ~11x rescale lands against a
    clip_grad_norm_ threshold of 1.0 and an lr_adapter that were both tuned at the OLD scale. If
    the run saturates the clip, AdamW degenerates toward sign-SGD. The clip-hit rate and mean
    grad norm are logged EVERY epoch (W&B: clip_hit_rate, grad_norm_mean). CHECK EPOCH 1 BEFORE
    LETTING THIS RUN TO COMPLETION -- a high clip-hit rate means re-scale the clip or the LR
    first. This is instrumented, not yet solved.

    patience=0 + keep_all=True. SFT selects on dev-CE, which was measured to rank checkpoints in
    INVERTED order against real WER (Spearman -1.00, n=3) and whose patience rule stopped the
    LoRA run at epoch 14 -- the best model there is, and the last one that exists. dev-CE may
    still RANK here; it must not DELETE. Every evaluated epoch is retained (~21 MB each).

    dev_clean_n=1000 speaker-disjoint; the 128-clip overlapping dev is kept as a witness only.
    In an earlier SFT run the two sets picked DIFFERENT epochs, which is precisely the signal a
    witness exists to surface.

    Cost ~$12 at 12.5 Hz (measured $5.99 at 6.25 Hz, x2 for double the sequence length).
    Pass kind="convstack" only if stage 1b's gate passed. MUST launch with --detach.
    """
    # `init` is explicit on purpose. For kind="conv" there are TWO grounded conv adapters --
    # p1_g30h_s1 (from scratch, 60 ep at lr 1e-3) and p1b_graft_conv (that one warm-started for
    # 60 MORE epochs at lr 1e-4 as the graft control). The control may well be the better
    # adapter, but its purpose was to be convstack's baseline, so which one to carry forward is
    # a decision that must be made on the MEASURED plateau means, not assumed by this file.
    # The default is the stage-1 adapter; override with --init when stage 1b says otherwise.
    # WHICH GROUNDING CHECKPOINT -- and why the default is the FINAL epoch, not `_best.pt`.
    # On the grounding plateau the epochs are statistically indistinguishable: across all six
    # stride arms the minimum landed within +/-0.0017 of what PURE NOISE predicts (mean |gap|
    # 0.0009 against a plateau sd of ~0.002). So `_best.pt`, the dev-WER argmin over ~20 evals,
    # is the epoch that got the most favourable noise draw ON THIS DEV SET -- selection bias,
    # the same error as tuning on the test set, in miniature. The FINAL epoch is chosen by a
    # rule that never looks at the eval noise, and it costs nothing: measured final-vs-plateau-
    # mean across the six arms was -0.0002 / -0.0005 / -0.0022 / -0.0018 / +0.0016 / -0.0010,
    # i.e. at or slightly better than average.
    #
    # HONEST LIMIT: "indistinguishable on dev-WER" is NOT "equivalent". dev-WER scores the CTC
    # readout (~15% WER), a different distribution from the shipped decode, and nothing here has
    # ever tested whether it predicts post-SFT quality. Two adapters could tie on it and differ
    # downstream. We have no way to tell, so the goal is an UNBIASED pick, not a good one.
    _EP_FINAL = 40      # p1_ground's epochs; keep_all writes ctc_p1_g30h_s1_ep{N}.pt
    # COLD-START ARM (--cold). `src = init or <default>` meant an empty --init SILENTLY fell back
    # to the grounded checkpoint, so the one experiment that tests whether a separate grounding
    # stage is needed could not be launched -- it would quietly re-run the control.
    # This is genuinely single-variable: warm_lr_mult is inert at its 1.0 default, so an empty
    # init_from carries no LR side-effect. The warm arm's per-epoch dev-WER/dev-CE are already
    # retained by keep_all and serve as the comparator at no extra cost.
    # WHY IT IS WORTH RUNNING: the closest prior work (arXiv:2607.13013 -- frozen encoder ->
    # projector -> frozen diffusion LM + LoRA, the same architecture) reports the same
    # ignore-the-audio deadlock and fixes it with CTC through the frozen output head applied
    # JOINTLY: L = L_diff + L_ar + L_ctc, all three at once, no separate CTC stage.
    if cold and init:
        print("REFUSING: --cold and --init are mutually exclusive. Pass one or the other.")
        return
    src = "" if cold else (init or {"conv": f"/data/ctc_p1_g30h_s1_ep{_EP_FINAL}.pt",
                                    "convstack": f"/data/ctc_p1b_graft_convstack_ep{_EP_FINAL}.pt"}[kind])
    _tag = f"p2_sft30h_{kind}{tag_suffix or ('_cold' if cold else '')}"
    if cold:
        print(f"COLD START: adapter from RANDOM INIT, no grounding. tag={_tag}")
        print("  compare against the warm arm's retained per-epoch dev-WER/dev-CE.")
    fc = ground.spawn(data_path="100h", tag=_tag, epochs=40, subset_n=8550,
                      lr_adapter=1e-3, batch_clips=8, eval_every=1, ce_weight=1.0,
                      schedule="const", patience=0, adapter_kind=kind, adapter_stride=1,
                      train_mask="suffix", eval_mask="blockwise", attn_mode="stair",
                      init_from=src, seed=0, subset_seed=0, dev_n=128, dev_clean_n=1000,
                      discrete_mask=True, block_norm=True, eos_pad=True, force_full=0.3,
                      keep_all=True)
    print(f"spawned {_tag} -> {fc.object_id}  "
          f"(init_from {src or 'NONE — cold start from random init'})")
    print("CHECK EPOCH 1: clip_hit_rate. If it is near 1.0 the ~11x CE rescale has saturated")
    print("the 1.0 clip and the LR is effectively sign-SGD -- stop and re-scale before continuing.")


# ---------------------------------------------------------------------------------------------
# RUNG A of the block-32 ladder. Before spending ~$31 building a block-32 chain, check the one
# thing no amount of adapter work could fix: is the block-32 base as good a TEXT model as the
# block-4 base? JetLM produced it by CONVERTING the block-4 model, and nobody has verified the
# conversion preserved language quality. If it did not, that is a ceiling, and the whole plan
# dies here for $1 instead of $31.
@app.function(image=sdar_image, gpu=_GPU, timeout=3600, volumes={"/data": vol}, memory=32768)
def base_denoise_probe(n_texts: int = 200, seed: int = 0):
    """Text-only masked-denoising quality of the two bases, on IDENTICAL texts.

    This is the models' actual training objective with the audio removed: hide a block of tokens
    and score how well each restores them. No adapter, no LoRA, no audio -- so it isolates the
    LANGUAGE model from everything this project trains.

    Two comparisons, and both are needed:
      * MATCHED width (both at BL=4): same task, so any difference is model quality alone.
      * NATIVE width (b4 at 4, b32 at 32): the task each would actually be asked to do in
        serving, so it prices the width difficulty on top of the model difference.
    """
    import torch, json, math, random
    from qwen_sdar.sdar import (load_patched_sdar, SDAR_REPO_B4, SDAR_REVISION_B4,
                                SDAR_REPO, SDAR_REVISION, MASK_ID)

    texts = [c["text"] for c in torch.load("/data/dev_clean_feats.pt",
                                           weights_only=False)[:n_texts]]

    def denoise_ppl(repo, rev, BL, label):
        model, tok = load_patched_sdar(device="cuda", dtype=torch.bfloat16,
                                       repo=repo, revision=rev)
        model.config.fuse_cross_entropy = False
        model.eval()
        embed = model.get_input_embeddings()
        rng = random.Random(seed)          # same masks for every arm: seeded per text index
        nll, count, clips = 0.0, 0, 0
        with torch.no_grad():
            for ti, t in enumerate(texts):
                ids = tok(t, add_special_tokens=False).input_ids
                if len(ids) < BL * 2:
                    continue
                x = torch.tensor(ids, device="cuda")
                L = x.shape[0]
                nblk = (L + BL - 1) // BL
                g = random.Random(seed * 100003 + ti)
                k = g.randrange(nblk)
                s0, s1 = k * BL, min((k + 1) * BL, L)
                m = torch.zeros(L, dtype=torch.bool, device="cuda")
                m[s0:s1] = True            # FULLY mask the block -- the conditional decoding
                m[s1:] = True              # starts from; future masked as input, not scored
                masked = torch.where(m, torch.full_like(x, MASK_ID), x)
                blk = torch.arange(L, device="cuda") // BL
                am = (blk[None, :] <= blk[:, None])[None, None]
                logits = model(inputs_embeds=embed(masked).unsqueeze(0),
                               attention_mask=am).logits.float()
                sel = torch.zeros(L, dtype=torch.bool, device="cuda")
                sel[s0:s1] = True
                ce = torch.nn.functional.cross_entropy(logits[0][sel], x[sel], reduction="sum")
                nll += ce.item(); count += int(sel.sum()); clips += 1
        del model
        torch.cuda.empty_cache()
        ppl = math.exp(nll / max(count, 1))
        print(f"[probe] {label:<22} BL={BL:<3} ppl={ppl:8.2f}  tokens={count}  clips={clips}",
              flush=True)
        return {"ppl": round(ppl, 2), "tokens": count, "clips": clips}

    res = {
        "matched_b4_at_4":  denoise_ppl(SDAR_REPO_B4, SDAR_REVISION_B4, 4, "b4 base"),
        "matched_b32_at_4": denoise_ppl(SDAR_REPO, SDAR_REVISION, 4, "b32 base"),
        "native_b32_at_32": denoise_ppl(SDAR_REPO, SDAR_REVISION, 32, "b32 base"),
        "n_texts": len(texts), "seed": seed,
    }
    m4, m32 = res["matched_b4_at_4"]["ppl"], res["matched_b32_at_4"]["ppl"]
    res["model_quality_ratio_b32_over_b4_at_matched_width"] = round(m32 / max(m4, 1e-9), 3)
    res["width_cost_b32_32_over_b32_4"] = round(
        res["native_b32_at_32"]["ppl"] / max(m32, 1e-9), 3)
    res["verdict"] = (
        "b32 base is COMPARABLE as a text model — the block-32 plan is not capped here"
        if m32 <= 1.5 * m4 else
        "b32 base is MATERIALLY WEAKER as a text model — a ceiling no adapter work can lift")
    print(json.dumps(res, indent=2), flush=True)
    with open("/data/base_denoise_probe.json", "w") as f:
        json.dump(res, f, indent=2)
    vol.commit()
    return res


@app.local_entrypoint()
def rung_a(n_texts: int = 200):
    """Rung A of the block-32 ladder: $1 check that gates a ~$31 build."""
    fc = base_denoise_probe.spawn(n_texts=n_texts)
    print(f"spawned base_denoise_probe -> {fc.object_id}")
    print("Result lands at /data/base_denoise_probe.json")
