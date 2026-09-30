#!/usr/bin/env python3
"""bench_contig2.py — contiguous vs composed RTF, measured so the answer survives review.

THE QUESTION. docs/BENCHMARKS.md times every external baseline inside ONE
transcribe(wav) call, but times OUR rows as an encoder pass plus a decode pass,
summed per clip. The asymmetry runs in our favour and its size is undisclosed.

WHY THE 2026-08-25 ATTEMPT WAS WITHDRAWN, and what changed here:

  1. It compared a NEW contiguous run against the PUBLISHED composed number from a
     different environment, so span composition and `transformers` version moved
     together; ~54% of the reported gap tracked the version. -> Here BOTH arms are
     measured in one session, on one box, under one interpreter. The version
     cancels from the RATIO (it multiplies both arms), which is why the ratio is
     the headline and the absolute delta is descriptive only. A - C does NOT
     cancel and is not transferable to the published table.

  2. Its equality gate joined published hypotheses to clips by REFERENCE TEXT
     against a different split, so zero keys matched, `mismatch` stayed 0, and it
     printed PASS having compared nothing -- then printed the RTF first and never
     exited non-zero. -> Here the gate joins by clip INDEX, requires full coverage,
     gates on FORWARD COUNT (the real "same work" invariant; transcript equality
     neither implies it nor is implied by it), and hard-exits BEFORE any RTF is
     printed.

  3. It recorded no GPU, host or library versions, making its environment
     unfalsifiable. -> ops/provenance.py header is written BEFORE the timed loop,
     so even an aborted run leaves a falsifiable record.

  4. Its statistics would have been wrong even without the confound. The repo
     contains a free measurement of this instrument's null: 48 clips in
     artifacts/bench_tc_2026-08-24/tcC_b4s4_times.jsonl were decoded TWICE by
     identical code in one session (an append-mode bug). Measured: aggregate ratio
     0.9672, 40/48 faster on the second pass, and a paired CLIP bootstrap gives
     95% CI [0.939, 0.988] -- EXCLUDING 1.0 on a true null. Clips inside one run
     share clock, thermal and allocator state, so the cluster is the RUN, not the
     clip. -> Here: replicates, and the null is measured directly by comparing
     A-replicates against each other. If the null interval does not contain zero,
     no A-vs-C claim is made.

ARMS
  contig       one process, both models resident. OUTER timer = the contiguous
               span. INNER timers = the encoder part and the decode part, so the
               composed-with-both-resident decomposition is EXACT on the same
               execution rather than a second noisy measurement of the same work.
  composed-enc encoder only, in its own process; writes features + per-clip times.
  composed-dec decoder only, in its own process; reads those features.
               composed-enc + composed-dec reproduces the PUBLISHED methodology.

Features are ALWAYS extracted fresh in-session. The stored /home/test_clean_feats.pt
is deliberately never touched: it came from an environment that no longer exists
and re-extraction flips 134/2620 transcripts, which would make a byte-identical
gate fail for a reason that has nothing to do with span composition.

USAGE (one arm per invocation; the runner script sequences replicates)
  python3 ops/bench_contig2.py --arm composed-enc --out DIR --rep 1 ...
  python3 ops/bench_contig2.py --arm composed-dec --out DIR --rep 1 --feats DIR/feats_session.pt
  python3 ops/bench_contig2.py --arm contig       --out DIR --rep 1
"""
import argparse
import glob
import json
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Block 4 = the shipped configuration, read from the published artifact's own
# header (artifacts/bench_tc_fixed/fixB_b4s4_pairs.partial.jsonl line 1), not from
# prose: {"bl": 4, "steps": 4, "dopts": {"thr": 0.99, "eos_thresh": 0.9}}.
BL, STEPS, THR, EOS_THRESH, TOKEN_BUDGET = 4, 4, 0.99, 0.90, 160
N_CLIPS_EXPECT = 2620


def iter_clips(root):
    """Uid-sorted enumeration, identical to ops/bench_rtf.py and the encoder timer.

    Sorted so EVERY arm traverses the same order; the published rows could not do
    this (encoder pass in uid order, decode pass in feats-file order), which is why
    they needed a union warmup and why their timed clip SETS differed.
    """
    out = []
    for trans in sorted(glob.glob(os.path.join(root, "*", "*", "*.trans.txt"))):
        d = os.path.dirname(trans)
        for line in open(trans):
            uid, ref = line.strip().split(" ", 1)
            out.append((uid, os.path.join(d, uid + ".flac"), ref))
    out.sort(key=lambda x: x[0])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True,
                    choices=("contig", "composed-enc", "composed-dec"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--rep", type=int, required=True)
    ap.add_argument("--audio", default="/home/rtf/audio/LibriSpeech/test-clean")
    ap.add_argument("--ckpt", default="/home/ckpts/p100_sft_avg.pt")
    ap.add_argument("--lora", default="/home/rtf/ckpts/interp50_v2.pt")
    ap.add_argument("--feats", default=None, help="composed-dec: session feature file")
    ap.add_argument("--burnin", type=int, default=20,
                    help="clips run UNTIMED before the timed loop, to leave the "
                         "cold-start regime (measured 91.7x on the first clip). The "
                         "same prefix in every arm, so no arm is advantaged.")
    ap.add_argument("--no-inner-sync", action="store_true",
                    help="contig only: drop the encoder/decoder boundary sync and the "
                         "inner timers. The boundary sync drains the pipeline and "
                         "forbids any encoder-tail/decoder-head overlap, so it inflates "
                         "outer_s relative to a TRUE contiguous run. Running this arm "
                         "alongside the nested one measures that instrumentation cost "
                         "instead of assuming it away.")
    ap.add_argument("--limit", type=int, default=0, help="SPIKE ONLY — never for a "
                                                         "reported number")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    # Refuse EARLY. Previously the provenance file was opened "w" ~35 lines and one
    # full model load before the "already exists" check, so a re-invocation destroyed
    # the first run's environment record and only then aborted -- deleting exactly the
    # artifact ops/provenance.py exists to preserve.
    assert not (a.no_inner_sync and a.arm != "contig"), "--no-inner-sync is contig-only"
    arm_tag = a.arm + ("-nosync" if a.no_inner_sync else "")
    _tpath = os.path.join(a.out, f"{arm_tag}_rep{a.rep}_times.jsonl")
    assert not os.path.exists(_tpath), (
        f"{_tpath} exists — refusing to overwrite or append. The 48 duplicated clips "
        f"in artifacts/bench_tc_2026-08-24/tcC_b4s4_times.jsonl came from exactly this.")

    sys.path.insert(0, REPO)
    sys.path.insert(0, os.path.join(REPO, "train"))
    import soundfile as sf
    import torch
    from ops.provenance import provenance

    clips = iter_clips(a.audio)
    if a.limit:
        clips = clips[:a.limit]
        print(f"[warn] --limit {a.limit}: SPIKE ONLY, not a reportable number", flush=True)
    else:
        assert len(clips) == N_CLIPS_EXPECT, \
            f"expected {N_CLIPS_EXPECT} clips, enumerated {len(clips)} — check for " \
            f"AppleDouble '._*' files or a wrong --audio root"
    assert len({u for u, _, _ in clips}) == len(clips), "duplicate uids"

    # BURN-IN. The previous version of this file excluded a STRIDED set of clips,
    # which meant exactly one clip preceded the first timed clip -- the cold-start
    # cost landed squarely in the measurement. That penalty is enormous and measured:
    # in artifacts/enc_06b_2026-08-25/tc_enc_times_06b.jsonl the first clip takes
    # 1.0320s against a post-warmup median of 0.0113s -- a 91.7x first-call penalty
    # (cuBLAS/cuDNN handle init, allocator growth, autotuner). It is also NOT equal
    # across arms: `contig` initialises two model graphs, the composed arms one each,
    # so leaving it in biases the headline ratio directly.
    #
    # So: a genuine untimed PREFIX (matching the published `warmup = i < 10` rule at
    # time_qwen_encoder_06b.py:57, just deeper), run before the timed loop through the
    # SAME code path. Every clip is then timed, and the burn-in clips are timed too --
    # on their second pass, warm, like every other clip.
    burn = clips[:a.burnin]
    warm_uids = set()                      # nothing is excluded from the timed set

    # Preload every waveform BEFORE timing. The read is outside the span either way,
    # but doing it inside the loop perturbs CPU and page cache, and cold-vs-warm
    # cache would differ between the first arm and later ones.
    wavs = {}
    for uid, path, _ in clips:
        w, sr = sf.read(path, dtype="float32")
        assert sr == 16000, f"{uid}: sr={sr}"
        wavs[uid] = w
    audio_s = {uid: len(w) / 16000.0 for uid, w in wavs.items()}
    print(f"[{arm_tag}] {len(clips)} clips preloaded, "
          f"{sum(audio_s.values()):.1f}s audio", flush=True)

    dev = "cuda"
    enc = dec = None
    tok = embed = adapter = mask_e_row = nl_id = None

    if a.arm in ("contig", "composed-enc"):
        from qwen_sdar.encoder import QWEN_REPO, QWEN_REVISION
        from qwen_asr import Qwen3ASRModel
        m = Qwen3ASRModel.from_pretrained(QWEN_REPO, revision=QWEN_REVISION,
                                          dtype=torch.bfloat16, device_map="cuda:0",
                                          max_inference_batch_size=1, max_new_tokens=1)
        enc = (m.processor, m.model.thinker)
        print(f"[{arm_tag}] encoder {QWEN_REPO}@{QWEN_REVISION[:8]}", flush=True)

    if a.arm in ("contig", "composed-dec"):
        import torch as _t
        from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
        from lora_loss import prefix_of, stair_decode
        from qwen_sdar.adapter import Adapter, measure_embedding_rms
        # LossKwargs SHIM — REQUIRED, and verified empirically rather than assumed.
        # transformers >=4.54 removed `transformers.utils.LossKwargs`; SDAR's remote
        # modeling_sdar.py:46 still imports it. A contiguous single-process run is
        # structurally forced onto ONE transformers version, and the encoder package
        # pins 4.57.6 (requirements-encoder.txt), so the decoder must run there too.
        # Spike on this box under 4.57.6, before this shim existed:
        #   ImportError: cannot import name 'LossKwargs' from 'transformers.utils'
        # In 4.53.3 it is a TypedDict used only for **kwargs type hints; this
        # reinstates an equivalent one.
        #
        # DO NOT repeat the withdrawn script's claim that this "carries no runtime
        # behaviour". That is a claim about a SYMBOL, not about the module: it lets
        # code written for <4.54 import under 4.57.6, and what that code then does is
        # UNTESTED here. It does not threaten this measurement -- every arm runs under
        # the same shimmed interpreter, so it cancels from the ratio -- but it does mean
        # the system measured is not byte-for-byte the system published. Recorded in
        # provenance as `losskwargs_shim` so the claim is falsifiable.
        import transformers.utils as _tu
        _shim = not hasattr(_tu, "LossKwargs")
        if _shim:
            from typing import Optional, TypedDict

            class LossKwargs(TypedDict, total=False):
                num_items_in_batch: Optional[int]

            _tu.LossKwargs = LossKwargs
            print("[env] applied transformers.utils.LossKwargs shim", flush=True)
        globals()["_LOSSKWARGS_SHIM"] = _shim
        from qwen_sdar.sdar import (EOS_IDS, MASK_ID, SDAR_REPO, SDAR_REVISION,
                                    SDAR_REPO_B4, SDAR_REVISION_B4, load_patched_sdar)
        lc = _t.load(a.lora, weights_only=False, map_location="cpu")
        rc = lc.get("run_config") or lc.get("objective") or {}
        _ad_peek = _t.load(a.ckpt, weights_only=False, map_location="cpu")
        _adapter_variant = _ad_peek.get("sdar_variant")
        # variant from the CHECKPOINT, never from bl (paired400 audit 5.2). The
        # withdrawn script took the b32 default silently and was right by luck.
        # NEVER default this. Other consumers in the repo default to "b4", and
        # ops/interp_lora.py writes the key with value None when its parents lacked
        # it -- so a .get(k, "b32") would silently return None and fall through to
        # the b4 branch. Loading the wrong base model is undetectable downstream.
        # Verified for THIS checkpoint: interp50_v2.pt run_config carries
        # sdar_variant="b32" (the champion is b32-based even at block 4).
        variant = rc.get("sdar_variant") or _adapter_variant
        assert variant in ("b4", "b32"), \
            f"sdar_variant is {variant!r}: refusing to guess the base model"
        repo, rev = ((SDAR_REPO, SDAR_REVISION) if variant == "b32"
                     else (SDAR_REPO_B4, SDAR_REVISION_B4))
        model, tok = load_patched_sdar(device=dev, dtype=_t.bfloat16,
                                       repo=repo, revision=rev)
        model.config.fuse_cross_entropy = False
        model = get_peft_model(model, LoraConfig(
            r=int(rc.get("lora_r", 16)), lora_alpha=int(rc.get("lora_alpha", 32)),
            lora_dropout=0.0, task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"]))
        # prove the LoRA actually loaded: without this a rank/name mismatch loads a
        # BASE model and reports its timing as the champion's
        sd = _t.load(a.lora, weights_only=False, map_location=dev)["lora"]
        snap = {}
        for k, v in model.state_dict().items():
            if "lora_A" in k and len(snap) < 32:
                snap[k] = v.detach().clone()
        inc = set_peft_model_state_dict(model, sd)
        # `getattr(inc, "unexpected_keys", [])` would make this assert VACUOUS if a
        # peft version returned None or a bare object. Require the attribute.
        assert hasattr(inc, "unexpected_keys"), \
            f"set_peft_model_state_dict returned {type(inc)} with no unexpected_keys"
        assert not inc.unexpected_keys, f"unexpected LoRA keys: {inc.unexpected_keys[:5]}"
        moved = sum(1 for k, v in model.state_dict().items()
                    if k in snap and not _t.equal(snap[k], v))
        # ALL sampled lora_A tensors must move. peft inits them with Kaiming noise and
        # the checkpoint overwrites every one, so "some moved" would hide a partial load.
        assert moved == len(snap), f"only {moved}/{len(snap)} sampled lora_A tensors changed"
        model.requires_grad_(False)
        model.eval()
        embed = model.get_input_embeddings()
        st = _t.load(a.ckpt, weights_only=False, map_location=dev)
        adapter = Adapter(in_dim=int(st.get("in_dim") or st["adapter"]["conv.weight"].shape[1]),
                          out_dim=model.config.hidden_size,
                          stride=st.get("adapter_stride", 1),
                          adapter_kind=st.get("adapter_kind", "conv"),
                          target_rms=measure_embedding_rms(embed.weight)).to(dev).float()
        adapter.load_state_dict(st["adapter"])
        adapter.requires_grad_(False)
        adapter.eval()
        # composed-dec consumes the features composed-enc wrote THIS SESSION.
        # The stored /home/test_clean_feats.pt is deliberately never an option:
        # it came from an environment that no longer exists and re-extraction
        # flips 134/2620 transcripts, which would make the equality gate fail for
        # a reason unrelated to span composition.
        if a.arm == "composed-dec":
            assert a.feats, "--feats is required for composed-dec"
            FEATS = _t.load(a.feats, weights_only=False, map_location="cpu")
            missing = [u for u, _, _ in clips if u not in FEATS]
            assert not missing, (f"{len(missing)} clips absent from {a.feats} "
                                 f"(first: {missing[:3]}) — wrong or partial file")
            assert len(FEATS) == len(clips), \
                f"feature file has {len(FEATS)} entries for {len(clips)} clips"
        nl_id = tok.encode("\n")[-1]
        mask_e_row = embed(_t.tensor([[MASK_ID]], device=dev))
        dec = (model, embed, adapter, tok, nl_id, mask_e_row, EOS_IDS,
               prefix_of, stair_decode)
        print(f"[{arm_tag}] decoder {repo}@{rev[:8]} variant={variant} "
              f"lora_r={rc.get('lora_r')} moved={moved}", flush=True)

    # ---- provenance BEFORE the timed loop, so an aborted run is still falsifiable
    prov_path = os.path.join(a.out, f"{arm_tag}_rep{a.rep}_provenance.json")
    with open(prov_path, "w") as pf:
        json.dump(provenance(
            extra={"script": "ops/bench_contig2.py", "arm": arm_tag, "rep": a.rep,
                   "no_inner_sync": a.no_inner_sync,
                   "bl": BL, "steps": STEPS, "thr": THR, "eos_thresh": EOS_THRESH,
                   "token_budget": TOKEN_BUDGET, "n_clips": len(clips),
                   "burnin": a.burnin, "burnin_uids": [u for u,_,_ in clips[:a.burnin]],
                   "limit": a.limit,
                   "audio_root": a.audio, "feats_in": a.feats,
                   "losskwargs_shim": globals().get("_LOSSKWARGS_SHIM")},
            ckpts={"adapter": a.ckpt, "lora": a.lora}), pf, indent=1, sort_keys=True)
    print(f"[{arm_tag}] provenance -> {prov_path}", flush=True)

    def encode_one(wav):
        proc, thinker = enc
        inp = proc(text=["<|audio_bos|>"], audio=[wav], return_tensors="pt", padding=True)
        f = inp["input_features"].to(dev).to(torch.bfloat16)
        fam = inp["feature_attention_mask"].to(dev) if "feature_attention_mask" in inp else None
        o = thinker.get_audio_features(f, feature_attention_mask=fam)
        h = o[0] if isinstance(o, (tuple, list)) else o
        return h[0] if h.dim() == 3 else h            # stays on GPU: a .cpu() round
                                                      # trip inflated the withdrawn
                                                      # measurement 0.0857 -> 0.0948

    def decode_one(hidden):
        model, embed_, adapter_, tok_, nl, mrow, eos, prefix_of_, stair_ = dec
        stats = {"group_commits": 0, "group_slots": 0, "fallback_commits": 0}
        h = prefix_of_(adapter_, hidden.float(), embed_, nl, dev, bl=BL)
        toks = stair_(model, embed_, mrow, h, dev, eos, token_budget=TOKEN_BUDGET,
                      bl=BL, steps=STEPS, thr=THR, eos_thresh=EOS_THRESH, _stats=stats)
        txt = tok_.decode([x for x in toks if x not in eos],
                          skip_special_tokens=True).strip()
        return toks, txt, stats, int(h.shape[0])

    # ---- burn-in: same code path, untimed, results discarded -------------------
    def _burn():
        with torch.no_grad():
            for uid, _bp, _br in burn:
                if a.arm == "contig":
                    decode_one(encode_one(wavs[uid]))
                elif a.arm == "composed-enc":
                    encode_one(wavs[uid])
                else:
                    decode_one(FEATS[uid])
        torch.cuda.synchronize()

    rows, feats_out = [], {}
    tpath = _tpath
    tf = open(tpath, "w")

    _t0b = time.perf_counter()
    _burn()
    print(f"[{arm_tag}] burn-in {len(burn)} clips in {time.perf_counter()-_t0b:.1f}s "
          f"(untimed; every clip below is measured warm)", flush=True)

    with torch.no_grad():
        for i, (uid, _p, ref) in enumerate(clips):
            wav = wavs[uid]
            is_warm = uid in warm_uids
            if a.arm == "contig":
                torch.cuda.synchronize(); t0 = time.perf_counter()
                hidden = encode_one(wav)
                if a.no_inner_sync:
                    t_enc = None                      # no boundary drain at all
                else:
                    torch.cuda.synchronize(); t_enc = time.perf_counter()
                toks, txt, stats, n_feat = decode_one(hidden)
                torch.cuda.synchronize(); t1 = time.perf_counter()
                row = {"i": i, "uid": uid, "ref": ref, "warmup": is_warm,
                       "outer_s": t1 - t0,
                       "inner_enc_s": None if t_enc is None else t_enc - t0,
                       "inner_dec_s": None if t_enc is None else t1 - t_enc,
                       "audio_s": audio_s[uid],
                       "n_feat": n_feat, "n_tokens": len(toks),
                       "forwards": stats.get("forwards", 0), "hyp": txt}
            elif a.arm == "composed-enc":
                torch.cuda.synchronize(); t0 = time.perf_counter()
                hidden = encode_one(wav)
                torch.cuda.synchronize(); t1 = time.perf_counter()
                feats_out[uid] = hidden.float().cpu()
                row = {"i": i, "uid": uid, "ref": ref, "warmup": is_warm, "enc_s": t1 - t0,
                       "audio_s": audio_s[uid], "n_feat": int(hidden.shape[0])}
            else:                                                    # composed-dec
                # NOTE the CPU tensor is passed straight through: prefix_of does
                # `feats.to(device)` INSIDE the span (train/lora_loss.py:35), so the
                # published decode span PAYS for the host->device copy. Hoisting it
                # out would deflate dec_s, inflating the contiguous/composed ratio in
                # the same direction as the effect being looked for.
                hidden = FEATS[uid]
                torch.cuda.synchronize(); t0 = time.perf_counter()
                toks, txt, stats, n_feat = decode_one(hidden)
                torch.cuda.synchronize(); t1 = time.perf_counter()
                row = {"i": i, "uid": uid, "ref": ref, "warmup": is_warm, "dec_s": t1 - t0,
                       "audio_s": audio_s[uid], "n_feat": n_feat,
                       "n_tokens": len(toks), "forwards": stats.get("forwards", 0),
                       "hyp": txt}
            rows.append(row)
            tf.write(json.dumps(row) + "\n")
            tf.flush()                       # per-clip: a crash must not lose a buffer
            if (i + 1) % 250 == 0:
                print(f"[{arm_tag}] {i+1}/{len(clips)}", flush=True)
    tf.close()

    assert len(rows) == len(clips), f"wrote {len(rows)} rows for {len(clips)} clips"
    assert len({r['uid'] for r in rows}) == len(rows), "duplicate uid in output"

    if a.arm == "composed-enc":
        fp = os.path.join(a.out, f"feats_session_rep{a.rep}.pt")
        torch.save(feats_out, fp)
        print(f"[{arm_tag}] wrote {len(feats_out)} features -> {fp}", flush=True)

    # DELIBERATELY NO RTF HERE. The withdrawn measurement printed its RTF on the
    # line BEFORE its gate verdict, so the number escaped into a README while the
    # gate was failing 134/2620. Printing a per-arm RTF here would reproduce that
    # shape exactly: a copyable number that nothing has validated. RTF and the
    # contiguous/composed ratio are produced ONLY by ops/compare_arms.py, which
    # refuses to emit them unless the cross-arm gate passes.
    timed = [r for r in rows if not r["warmup"]]
    print(f"\nARM={arm_tag} rep={a.rep} rows={len(rows)} timed={len(timed)} "
          f"warmup={len(rows)-len(timed)} audio_s={sum(r['audio_s'] for r in timed):.1f}",
          flush=True)
    print(f"[{arm_tag}] wrote {tpath} — run ops/compare_arms.py to gate and score.",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
