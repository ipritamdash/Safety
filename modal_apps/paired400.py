"""paired400.py — the campaign's ranking instrument (PLAN_B32 Steps 1c/2/Track M).

WHY THIS EXISTS. The statistics review computed that the 48-clip in-training probe (binomial
SE ~1.09pp) cannot rank arms, and the design review showed it also decodes the WRONG regime
(single-pass argmax). This instrument is the pre-registered replacement:

  * FIXED 400-clip dev-clean subset, speaker-stratified round-robin — identical clips for
    every arm, so comparisons are PAIRED through eval/paired_bootstrap.py (paired between-arm
    SE ~0.2-0.3pp at ~8k words, vs ~1.4pp unpaired on the 48-clip probe).
  * PRODUCTION decode config: lora_loss.stair_decode with bl/steps (b4 ships 4/4; the b32
    production dial is 32/16 — commit behaviour reverses sign at width 32, so ranking on any
    other decode selects the wrong recipe).
  * MULTI-TOKEN READOUT per arm (PLAN_B32 rev 3): fail rate by token count + the near/far
    mechanism split (leading-space SDAR tokenisation, jiwer alignment, difflib 0.6 — the
    exact classifier from artifacts/phase3/multitoken_cand20_diagnosis.json). DIAGNOSIS
    metric only: adoption decisions stay on overall paired WER.
  * The chosen clip idx list is embedded in every result json, so a pairing mismatch is
    detectable rather than assumed away.

ADAPTER-ONLY decodes (no LoRA): this ranks SFT-stage screen checkpoints. For Track M1 the
shared warm-start source (ctc_p2_sft30h_conv_ep21) is decoded once as the PAIRED BASELINE —
the graft is an exact identity at init (tests/test_graft.py), so that single decode IS both
arms' step-0 on this instrument, and simultaneously validates the fresh instrument on a known
checkpoint (Step 0.5(v) requires agreement sanity before any ranking uses it).

Run:
  modal run --detach modal_apps/paired400.py --ckpts /data/ctc_p2_sft30h_conv_ep21.pt
  modal run --detach modal_apps/paired400.py \
      --ckpts /data/screen/convstack_m1_A_proj2only_ep20.pt,/data/screen/convstack_m1_B_tconvs_ep20.pt
"""
import sys, pathlib
import os as _os
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import modal

_ROOT = pathlib.Path(__file__).resolve().parents[1]
img = (
    modal.Image.debian_slim(python_version="3.11")
    # torch/peft PINNED to the Jarvis box versions (box-driver review finding 11a): an
    # unpinned image rebuilding with a newer torch between calibration and campaign would
    # silently void the cross-instrument calibration. transformers was already pinned.
    .pip_install("torch==2.11.0", "transformers==4.52.3", "accelerate", "huggingface_hub",
                 "safetensors", "sentencepiece", "numpy", "einops",
                 "jiwer==4.0.0", "whisper_normalizer==0.1.15", "peft==0.20.0")
    .add_local_python_source("qwen_sdar")
    .add_local_dir(str(_ROOT / "train"), remote_path="/root/train")
    .add_local_dir(str(_ROOT / "eval"), remote_path="/root/eval")
)
app = modal.App("qwen-sdar-paired400")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)

N_CLIPS = 400


def _subset_b(all_clips):
    """paired-400B (C13/G1): DISJOINT stratified subset — round-robin like _subset but
    starting from each speaker's LAST clips (reverse order), so no clip overlaps A while
    stratification is preserved. Decoded once per campaign to measure reuse bias on A."""
    a_ids = {id(c) for c in _subset(all_clips)}
    by = {}
    for c in all_clips:
        by.setdefault(c["spk"], []).append(c)
    order = sorted(by)
    sel, i = [], 0
    while len(sel) < N_CLIPS:
        added = False
        for k in order:
            lst = by[k][::-1]
            if i < len(lst) and len(sel) < N_CLIPS and id(lst[i]) not in a_ids:
                sel.append(lst[i]); added = True
        if not added:
            break
        i += 1
    assert not ({id(c) for c in sel} & a_ids), "subset B overlaps A"
    return sel


def _subset(all_clips):
    """Deterministic speaker-stratified round-robin — the project's established pattern.
    No RNG anywhere: same input file -> same 400 clips, forever."""
    by = {}
    for c in all_clips:
        by.setdefault(c["spk"], []).append(c)
    order = sorted(by)
    sel, i = [], 0
    while len(sel) < N_CLIPS:
        added = False
        for k in order:
            if i < len(by[k]) and len(sel) < N_CLIPS:
                sel.append(by[k][i]); added = True
        if not added:
            break
        i += 1
    return sel


@app.function(image=img, gpu=_os.environ.get("SDAR_GPU") or "A100",
              timeout=2 * 3600, volumes={"/data": vol}, memory=32768)
def decode(ckpt_path: str, tag: str, bl: int = 4, steps: int = 4,
           feats: str = "/data/dev_clean_feats.pt", lora_ckpt: str = "none",
           dopts: dict = None, full_set: bool = False, subset_b: bool = False):
    import difflib, json, os
    import torch
    import jiwer
    from whisper_normalizer.english import EnglishTextNormalizer
    sys.path.insert(0, "/root/train")
    from lora_loss import prefix_of, stair_decode
    from wer import corpus_wer
    from qwen_sdar.sdar import (load_patched_sdar, SDAR_REPO_B4, SDAR_REVISION_B4,
                                SDAR_REPO, SDAR_REVISION, MASK_ID, EOS_IDS)
    from qwen_sdar.adapter import Adapter, measure_embedding_rms

    os.makedirs("/data/p400", exist_ok=True)   # BEFORE the paid decode, not discovered after
    dev = "cuda"
    # VARIANT FROM THE CHECKPOINT, never from bl (audit 5.2, blocker): a b32-trained stack
    # decoded at width 8 must still load the b32 base — inferring from bl loaded the WRONG
    # base model for any narrow-width decode of a b32 stack (plausible garbage, full-dev cost).
    _st_peek = torch.load(ckpt_path, weights_only=False, map_location="cpu")
    variant = _st_peek.get("sdar_variant") or ("b32" if bl == 32 else "b4")
    print(f"[p400] base variant {variant} (from checkpoint: {_st_peek.get('sdar_variant')})",
          flush=True)
    _repo, _rev = ((SDAR_REPO, SDAR_REVISION) if variant == "b32"
                   else (SDAR_REPO_B4, SDAR_REVISION_B4))
    model, tok = load_patched_sdar(device=dev, dtype=torch.bfloat16, repo=_repo, revision=_rev)
    model.config.fuse_cross_entropy = False
    model.requires_grad_(False); model.eval()
    embed = model.get_input_embeddings()
    H = model.config.hidden_size
    nl_id = tok.encode("\n")[-1]

    # OPTIONAL LORA (Step 5 selection). "none" keeps the adapter-only behaviour every
    # earlier ranking used. The load is verified the same way full_decode verifies it:
    # unexpected_keys must be empty AND sampled lora_A weights must actually change.
    if lora_ckpt != "none":
        from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
        # rank/alpha from the CHECKPOINT's own run_config (review finding 2026-08-11):
        # hardcoded 16/32 crashes r8/r32 arms, and a wrong alpha would silently mis-scale
        # (alpha is not in the state dict). Legacy checkpoints without run_config keep 16/32.
        _lc = torch.load(lora_ckpt, weights_only=False, map_location="cpu")
        # run_config exists only in RESUME checkpoints; per-epoch CANDIDATES carry rank in
        # their objective dict (found 2026-08-11: r8/r32 cand5 decodes crashed on shape
        # mismatch because this read run_config only). Check both, then legacy 16/32.
        _rc = _lc.get("run_config") or _lc.get("objective") or {}
        # INLINED on purpose (modal-container-imports): sibling qwen_sdar imports crash
        # in-container, so this cannot call assert_no_unhandled_dconv. Same contract:
        # this path never grafts qwen_sdar/dconv.py, so a dconv checkpoint here would
        # silently decode an UNGRAFTED model. Refuse instead.
        assert _lc.get("dconv") is None and not _rc.get("dconv"), (
            "paired400 does not graft dconv; decoding this checkpoint here would "
            "silently evaluate an UNGRAFTED model. Use train/decode_p400_box.py.")
        _r, _a = int(_rc.get("lora_r", 16)), int(_rc.get("lora_alpha", 32))
        print(f"[p400] LoRA config from checkpoint: r={_r} alpha={_a}", flush=True)
        model = get_peft_model(model, LoraConfig(
            r=_r, lora_alpha=_a, lora_dropout=0.0, task_type="CAUSAL_LM",
            target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]))
        _pre = {}
        for _k, _v in model.named_parameters():
            if "lora_A" in _k:
                _pre[_k] = _v.detach().clone()
                if len(_pre) >= 32: break
        _inc = set_peft_model_state_dict(model, torch.load(
            lora_ckpt, weights_only=False, map_location=dev)["lora"])
        _un = getattr(_inc, "unexpected_keys", None)
        assert not _un, f"LoRA load unexpected_keys {list(_un)[:6]} — target_modules mismatch"
        _moved = sum(1 for k, v in model.named_parameters()
                     if k in _pre and not torch.equal(v.detach(), _pre[k]))
        assert _moved > 0, "LoRA loaded but no lora_A weight changed — wrong checkpoint"
        model.requires_grad_(False); model.eval()
        embed = model.get_input_embeddings()
        print(f"[p400] LoRA {lora_ckpt}: {_moved}/{len(_pre)} sampled tensors changed", flush=True)
    st = torch.load(ckpt_path, weights_only=False, map_location=dev)
    a_kind = st.get("adapter_kind", "conv"); a_stride = st.get("adapter_stride", 1)
    # in_dim from the checkpoint, falling back to the conv weight's own shape — tap arms
    # are 896-d and a hardcoded 1024 fails their state_dict load (found 2026-08-10).
    a_in = st.get("in_dim") or st["adapter"]["conv.weight"].shape[1]
    adapter = Adapter(in_dim=int(a_in), out_dim=H, stride=a_stride, adapter_kind=a_kind,
                      target_rms=measure_embedding_rms(embed.weight)).to(dev).float()
    adapter.load_state_dict(st["adapter"])
    adapter.requires_grad_(False); adapter.eval()
    print(f"[p400] {ckpt_path} (ep {st.get('epoch')}, kind={a_kind}) bl={bl} steps={steps}",
          flush=True)

    # feats override (M2 taps): _subset is deterministic over clip ORDER, and every tap file
    # asserts identical order/texts to dev_clean_feats at extraction — so the 400-clip
    # selection stays THE SAME CLIPS across taps, preserving pairing.
    _all_clips = torch.load(feats, weights_only=False)
    sel = (_all_clips if full_set else
           _subset_b(_all_clips) if subset_b else _subset(_all_clips))
    idxs = [int(c["idx"]) for c in sel]
    # test-clean features carry no "spk" key (keys: features/idx/text) — verified on the
    # box, 2620 clips. Speaker labels are REQUIRED for the paired-400 stratified subset but
    # are only informational on a full-set decode, so don't crash the full-set path.
    n_spk = len({c["spk"] for c in sel if "spk" in c})
    if not full_set:
        assert all("spk" in c for c in sel), (
            "paired-400 subsetting requires speaker labels; this feats file has none")
        assert len(sel) == N_CLIPS and n_spk >= 25, f"subset {len(sel)} / {n_spk} speakers"
    else:
        assert len(sel) >= 2600, f"full_set but only {len(sel)} clips"

    nrm = EnglishTextNormalizer()
    mask_e_row = embed(torch.tensor([[MASK_ID]], device=dev))
    budget = 160 if bl == 4 else 160          # 160 % 4 == 160 % 32 == 0
    # INCREMENTAL FLUSH + RESUME (2026-08-10): a spend-capped worker at clip 2700/2703 lost
    # an entire decode because pairs were written only at the end. Now the partial file is
    # appended every 250 clips and a relaunch resumes past it (refs asserted on resume).
    part = f"/data/p400/{tag}_pairs.partial.jsonl"
    # ckpt/lora identity by BASENAME (box-driver review finding 4, 2026-08-11): without it a
    # finishing invocation could pair a partial with a DIFFERENT checkpoint's result json,
    # and a same-tag resume under a different --ckpt would silently merge two decodes.
    _opts_hdr = {"__opts__": {"bl": bl, "steps": steps, "dopts": dopts or {},
                              "feats": feats, "full_set": full_set, "lora": lora_ckpt,
                              "ckpt": os.path.basename(ckpt_path),
                              "lora_base": os.path.basename(lora_ckpt)}}
    pairs = []
    if os.path.exists(part):
        with open(part) as pf:
            _lines = [json.loads(l) for l in pf]
        # header line asserts the partial was decoded under IDENTICAL options (audit 5.1:
        # tag alone collides across arms — a resume under different dopts would silently
        # contaminate the decode)
        assert _lines and _lines[0] == _opts_hdr, (
            f"partial file for '{tag}' was written under different options — delete it")
        pairs = _lines[1:]
        for j, p_ in enumerate(pairs):
            assert p_["ref"] == sel[j]["text"], f"resume mismatch at clip {j}"
        print(f"[p400] resuming past {len(pairs)} clips from partial", flush=True)
    def _flush():
        with open(part + ".tmp", "w") as pf:            # atomic (audit 5.4)
            pf.write(json.dumps(_opts_hdr) + "\n")
            for p_ in pairs:
                pf.write(json.dumps(p_) + "\n")
        os.replace(part + ".tmp", part)
        vol.commit()
    _n = len(sel)
    dopts = dict(dopts or {})
    if dopts.pop("word_group", False):
        # C3 gate: build the vocab word-start mask once — pieces beginning a word carry the
        # "Ġ" marker in this tokenizer; EOS ids count as starts (they never join a word).
        _vocab = tok.convert_ids_to_tokens(list(range(len(tok))))
        _ws = torch.zeros(len(_vocab), dtype=torch.bool)
        for _i, _p in enumerate(_vocab):
            if _p is not None and (_p.startswith("Ġ") or _i in EOS_IDS):
                _ws[_i] = True
        dopts["word_start"] = _ws
        print(f"[p400] word_group ON: {int(_ws.sum())}/{len(_vocab)} word-start pieces",
              flush=True)
    with torch.no_grad():
        for i, it in enumerate(sel):
            if i < len(pairs):
                continue
            h = prefix_of(adapter, it["features"], embed, nl_id, dev, bl=bl)
            toks = stair_decode(model, embed, mask_e_row, h, dev, EOS_IDS,
                                token_budget=budget, bl=bl, steps=steps, **(dopts or {}))
            hyp = tok.decode([x for x in toks if x not in EOS_IDS],
                             skip_special_tokens=True).strip()
            pairs.append({"ref": it["text"], "hyp": hyp})
            if (i + 1) % 100 == 0:
                print(f"[p400] {i+1}/{_n}", flush=True)
            if (i + 1) % 250 == 0:
                _flush()

    wer = corpus_wer([(p["ref"], p["hyp"]) for p in pairs], nrm)
    # C13(2): raw WER + S/D/I alongside normalized — a challenger that wins normalized but
    # ships more raw errors must be visible (audit finding 7/8).
    _S = _D = _I = _W = 0
    for p in pairs:
        _r, _h = nrm(p["ref"]), nrm(p["hyp"])
        if not _r.strip():
            continue
        _o = jiwer.process_words([_r], [_h])
        _S += _o.substitutions; _D += _o.deletions; _I += _o.insertions
        _W += len(_r.split())
    _raw = corpus_wer([(p["ref"], p["hyp"]) for p in pairs], lambda x: x)

    # ---- multi-token readout: the diagnosis classifier, verbatim -----------------------
    cache = {}
    def ntok(w):
        if w not in cache:
            cache[w] = len(tok(" " + w, add_special_tokens=False).input_ids)
        return cache[w]
    tot_multi = err_multi = tot_single = err_single = near = far = 0
    for p in pairs:
        r, h = nrm(p["ref"]), nrm(p["hyp"])
        if not r.strip():
            continue
        rw, hw = r.split(), h.split()
        for w in rw:
            if ntok(w) >= 2: tot_multi += 1
            else: tot_single += 1
        out = jiwer.process_words([r], [h])
        for c in out.alignments[0]:
            if c.type in ("substitute", "delete"):
                for i in range(c.ref_start_idx, c.ref_end_idx):
                    if ntok(rw[i]) >= 2:
                        err_multi += 1
                        if c.type == "substitute":
                            seg = " ".join(hw[c.hyp_start_idx:c.hyp_end_idx])
                            if difflib.SequenceMatcher(None, rw[i], seg).ratio() >= 0.6:
                                near += 1
                            else:
                                far += 1
                    else:
                        err_single += 1

    res = {"tag": tag, "ckpt": ckpt_path, "ckpt_epoch": st.get("epoch"),
           "adapter_kind": a_kind, "bl": bl, "steps": steps,
           "n_clips": len(sel), "n_speakers": n_spk,
           "norm_corpus_wer": round(wer, 3),
           "raw_corpus_wer": round(_raw, 3),
           "S": _S, "D": _D, "I": _I, "n_ref_words": _W,
           "multitoken": {"fail_rate_pct": round(100.0 * err_multi / max(1, tot_multi), 2),
                          "single_fail_rate_pct": round(100.0 * err_single / max(1, tot_single), 2),
                          "share_of_errors_pct": round(100.0 * err_multi /
                                                       max(1, err_multi + err_single), 1),
                          "near_coordination": near, "far_vocab_acoustic": far},
           "subset_idxs_sha_head": idxs[:8], "subset_n_check": len(idxs)}
    with open(f"/data/p400/{tag}_result.json", "w") as f:
        json.dump(res, f, indent=2)
    with open(f"/data/p400/{tag}_pairs.jsonl", "w") as f:
        for p in pairs:
            f.write(json.dumps(p) + "\n")
    if os.path.exists(part):
        os.remove(part)
    vol.commit()
    print(json.dumps({k: v for k, v in res.items() if k != "subset_idxs_sha_head"}, indent=2),
          flush=True)
    return res


@app.function(image=img, volumes={"/data": vol}, timeout=1800)
def ci(tag_new: str, tag_ref: str, feats: str = "/data/dev_clean_feats.pt"):
    """C13/G1: the speaker-blocked paired CI computed BY THE INSTRUMENT, against a named
    reference arm. No selection may be declared from point WERs (selection-metric audit,
    critical finding: ep30-over-ep25 was a 0.021pp coin flip)."""
    import json, subprocess, torch
    ref_p = f"/data/p400/{tag_ref}_pairs.jsonl"
    new_p = f"/data/p400/{tag_new}_pairs.jsonl"
    rows = [json.loads(l) for l in open(new_p)]
    clips = torch.load(feats, weights_only=False)
    spk_by_text = {}
    for c in clips:
        spk_by_text.setdefault(c["text"].strip(), c["spk"])
    spk = [spk_by_text.get(r["ref"].strip()) for r in rows]
    assert all(s_ is not None for s_ in spk), "speaker join failed — feats/pairs mismatch"
    with open("/tmp/spk.json", "w") as f:
        json.dump(spk, f)
    pr = subprocess.run([sys.executable, "/root/eval/paired_bootstrap.py",
                         ref_p, new_p, "--speakers", "/tmp/spk.json"],
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert pr.returncode == 0, pr.stdout[-1500:]
    out = json.loads(pr.stdout[pr.stdout.find("{"):])
    res = {"tag_new": tag_new, "tag_ref": tag_ref, "bootstrap": out,
           "separated": bool(out["ci_excludes_zero"])}
    with open(f"/data/p400/{tag_new}_vs_{tag_ref}_ci.json", "w") as f:
        json.dump(res, f, indent=2)
    vol.commit()
    print(json.dumps(res, indent=2), flush=True)
    return res


@app.local_entrypoint()
def b_check():
    """G1: decode the two reference stacks on the DISJOINT paired-400B subset. The A-vs-B
    gap difference is the direct measurement of accumulated reuse bias on subset A
    (selection-metric audit finding 5). Runs ONCE per campaign."""
    a = decode.spawn("/data/step3/b32_step3_sft_ep30.pt", "b400B_b32stack", 32, 24,
                     "/data/dev_clean_feats.pt", "/data/step4/b32_step4_lora_cand9.pt",
                     {"thr": 0.99, "eos_thresh": 0.90}, False, True)
    b = decode.spawn("/data/ctc_p2_sft30h_conv_ep21.pt", "b400B_b4stack", 4, 4,
                     "/data/dev_clean_feats.pt", "/data/p3_lora30h_conv_cand20.pt",
                     None, False, True)
    print(f"spawned b400B decodes -> {a.object_id}, {b.object_id}")


@app.local_entrypoint()
def screen_rank(ckpts: str, feats: str = "/data/dev_clean_feats.pt"):
    """PHASE-100 pre-flight ranking (2026-08-10): decode screen-arm SFT checkpoints on the
    paired-400 at the FROZEN decode config (bl32 s24 thr.99 eos.90 — the 6.5a sweep winner).
    No LoRA: screens are SFT-only, ranked on the same instrument as everything else.
    Tap arms pass their own feats file (896-d checkpoints refuse 1024-d features upstream)."""
    import os
    fcs = []
    for c in [x.strip() for x in ckpts.split(",") if x.strip()]:
        tag = os.path.basename(c).replace(".pt", "") + "_p400frozen"
        fcs.append((tag, decode.spawn(c, tag, 32, 24, feats, "none",
                                      {"thr": 0.99, "eos_thresh": 0.90})))
        print(f"spawned {tag}", flush=True)
    for tag, f in fcs:
        print(tag, f.get(), flush=True)


@app.local_entrypoint()
def width_dev(adapter: str, lora: str, bl: int, steps: int, thr: float = 0.99,
              eos: float = 0.90, full_set: bool = True, tag: str = "",
              feats: str = "/data/dev_clean_feats.pt"):
    """Final width-sweep confirms (2026-08-12). `fulldev` hardcodes bl32/s24/no-LoRA, so
    this is the parameterised sibling: one decode of ONE config, LoRA-aware, either the
    paired-400 (full_set=False, used for the cross-machine calibration decode) or the full
    dev-clean. Tag defaults encode the config so two runs can never collide.

    INSTRUMENT NOTE: numbers from here are comparable to box-decoded numbers ONLY if the
    calibration decode (same config, same clips, both machines) agrees. Run it first.
    """
    t = tag or (f"w{bl}s{steps}_t{str(thr).replace('.','')}"
                f"_{'fulldev' if full_set else 'p400'}_modal")
    # eos < 0 means "no EOS commit guard" (stair_decode treats eos_thresh=None as off).
    # Needed to measure what the serving engine — which has no such knob — would lose.
    _dopts = {"thr": thr, "eos_thresh": (None if eos < 0 else eos)}
    # feats is a PARAMETER (2026-08-12): it was hardcoded to dev-clean, so a run tagged
    # "testclean_*" would silently have decoded dev clips — a mislabeled artifact, caught
    # before it produced a number. The tag must never be the only thing that says which set.
    assert ("test" in feats) == ("testclean" in t or "test_" in t), (
        f"tag {t!r} and feats {feats!r} disagree about which evaluation set this is")
    f = decode.spawn(adapter, t, bl, steps, feats, lora, _dopts, full_set)
    print(f"spawned {t} -> {f.object_id}", flush=True)
    r = f.get()
    print(f"{t}: WER {r['norm_corpus_wer']} | n_clips {r['n_clips']} "
          f"| multi {r['multitoken']['fail_rate_pct']}%", flush=True)


@app.local_entrypoint()
def lora_rank(adapter: str, loras: str, feats: str = "/data/dev_clean_feats.pt"):
    """C10 LoRA-arm ranking (2026-08-11): decode each LoRA checkpoint on the shared frozen
    adapter at the FROZEN production decode (bl32 s24 thr.99 eos.90). Built because `main`
    passes NO dopts (thr 0.95, no eos guard) — ranking there would judge arms on a decode
    nobody ships. Tags mirror screen_rank's *_p400frozen convention."""
    import os
    fcs = []
    for L in [x.strip() for x in loras.split(",") if x.strip()]:
        tag = os.path.basename(L).replace(".pt", "") + "_p400frozen"
        fcs.append((tag, decode.spawn(adapter, tag, 32, 24, feats, L,
                                      {"thr": 0.99, "eos_thresh": 0.90})))
        print(f"spawned {tag}", flush=True)
    for tag, f in fcs:
        r = f.get()
        mt = r["multitoken"]
        print(f"  {tag}: WER {r['norm_corpus_wer']} | multi {mt['fail_rate_pct']}%",
              flush=True)


@app.local_entrypoint()
def wg_gate(ckpt: str = "/data/coldscreen/pf_bundle_ep15.pt"):
    """C3 gate (2026-08-10): the recipe checkpoint decoded with word-group commits ON —
    frozen decode config otherwise. Verdict vs its own word-blind pairs (bundle 14.81)."""
    tag = "wg_" + __import__("os").path.basename(ckpt).replace(".pt", "") + "_p400"
    f = decode.spawn(ckpt, tag, 32, 24, "/data/dev_clean_feats.pt", "none",
                     {"thr": 0.99, "eos_thresh": 0.90, "word_group": True})
    print(f"spawned {tag}", flush=True)
    print(f.get())


@app.local_entrypoint()
def fulldev(ckpts: str):
    """Tie-break confirm: FULL dev-clean (2,703 clips) at the frozen decode — ~7x tighter
    than the paired-400. Used when candidates tie on the 400 (selection discipline)."""
    import os
    for c in [x.strip() for x in ckpts.split(",") if x.strip()]:
        tag = os.path.basename(c).replace(".pt", "") + "_fulldev"
        f = decode.spawn(c, tag, 32, 24, "/data/dev_clean_feats.pt", "none",
                         {"thr": 0.99, "eos_thresh": 0.90}, True)
        print(f"spawned {tag} -> {f.object_id}", flush=True)


@app.local_entrypoint()
def compare(tag_new: str, tag_ref: str, feats: str = "/data/dev_clean_feats.pt"):
    print(ci.remote(tag_new, tag_ref, feats))


@app.local_entrypoint()
def ship_fulldev():
    """STEP 6 input: FULL dev-clean, the frozen b32 stack (adapter ep30 + LoRA ep9, decode
    s24/t99/eos90) AND the champion stack at its production config — same clips, for the
    speaker-blocked paired bootstrap the ship gate requires."""
    # WIDTH 8 (pre-registered fallback door): same frozen stack, same tuned decode dials.
    # steps scale with width (24 at w32 -> 8 at w8 keeps steps>=width refinement headroom;
    # w8 production precedent used width==steps).
    a = decode.spawn("/data/step3/b32_step3_sft_ep30.pt", "ship_b32w8_fulldev", 8, 8,
                     "/data/dev_clean_feats.pt", "/data/step4/b32_step4_lora_cand9.pt",
                     {"thr": 0.99, "eos_thresh": 0.90}, True)
    print(f"spawned ship_b32w8_fulldev -> {a.object_id}")


@app.local_entrypoint()
def decode_sweep(adapter: str = "/data/step3/b32_step3_sft_ep30.pt",
                 lora: str = "/data/step4/b32_step4_lora_cand9.pt", bl: int = 32):
    """PLAN_B32 6.5a decode sweep (pre-registered fractional grid; base arm 16/0.95/conf =
    the already-measured 6.241 — not re-run). One factor at a time + targeted combos, all
    judged on the paired-400; top arms confirm on full dev before anything ships."""
    ARMS = {
        "dsw_s8":       dict(steps=8),
        "dsw_s24":      dict(steps=24),
        "dsw_t90":      dict(dopts={"thr": 0.90}),
        "dsw_t99":      dict(dopts={"thr": 0.99}),
        "dsw_l2r":      dict(dopts={"commit_order": "l2r"}),
        "dsw_eos90":    dict(dopts={"eos_thresh": 0.90}),
        "dsw_rep11":    dict(dopts={"rep_penalty": 1.1}),
        "dsw_rep13":    dict(dopts={"rep_penalty": 1.3}),
        "dsw_ifill":    dict(dopts={"iterative_fill": True}),
        "dsw_l2r_eos":  dict(dopts={"commit_order": "l2r", "eos_thresh": 0.90}),
        "dsw_rep_ifill": dict(dopts={"rep_penalty": 1.1, "iterative_fill": True}),
        "dsw_combo":    dict(dopts={"commit_order": "l2r", "eos_thresh": 0.90,
                                    "rep_penalty": 1.1}),
        "dsw_s24_t99":  dict(steps=24, dopts={"thr": 0.99}),
    }
    # ROUND 2 (2026-08-10): winners compound (s24+t99=5.515 vs t99 5.718, base 6.241).
    # Stack the remaining small winners on the leader; l2r/rep excluded (killed).
    ARMS = {
        "dsw_r2_eos":    dict(steps=24, dopts={"thr": 0.99, "eos_thresh": 0.90}),
        "dsw_r2_ifill":  dict(steps=24, dopts={"thr": 0.99, "iterative_fill": True}),
        "dsw_r2_both":   dict(steps=24, dopts={"thr": 0.99, "eos_thresh": 0.90,
                                               "iterative_fill": True}),
        "dsw_r2_s32":    dict(steps=32, dopts={"thr": 0.99}),
    }
    fcs = []
    for lab, kw in ARMS.items():
        steps = kw.get("steps", 16)
        tag = f"{lab}_p400"
        fcs.append((tag, decode.spawn(adapter, tag, bl, steps,
                                      "/data/dev_clean_feats.pt", lora,
                                      kw.get("dopts"))))
        print(f"spawned {tag}")
    for tag, fc in fcs:
        r = fc.get()
        mt = r["multitoken"]
        print(f"  {tag}: WER {r['norm_corpus_wer']}  multi {mt['fail_rate_pct']}%")


@app.local_entrypoint()
def main(ckpts: str, bl: int = 4, steps: int = 4, feats: str = "/data/dev_clean_feats.pt",
         loras: str = ""):
    import os
    fcs = []
    for c in [x.strip() for x in ckpts.split(",") if x.strip()]:
        tag = os.path.basename(c).replace(".pt", "") + f"_p400_bl{bl}s{steps}"
        fcs.append((tag, decode.spawn(c, tag, bl, steps, feats, "none")))
        print(f"spawned {tag}")
    for L in [x.strip() for x in loras.split(",") if x.strip()]:
        base = ckpts.split(",")[0].strip()
        tag = os.path.basename(L).replace(".pt", "") + f"_p400_bl{bl}s{steps}"
        fcs.append((tag, decode.spawn(base, tag, bl, steps, feats, L)))
        print(f"spawned {tag} (adapter {os.path.basename(base)} + LoRA)")
    for tag, fc in fcs:
        r = fc.get()
        mt = r["multitoken"]
        print(f"  {tag}: WER {r['norm_corpus_wer']}  | multi-token fail {mt['fail_rate_pct']}% "
              f"(share {mt['share_of_errors_pct']}%, near {mt['near_coordination']}, "
              f"far {mt['far_vocab_acoustic']})")
