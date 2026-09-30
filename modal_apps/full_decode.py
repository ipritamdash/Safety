"""full_decode.py — full-set decode on Modal, native block-2 loop.

Ports the Lightning-studio script that established this project's test-clean ruler
(**norm-corpus WER on FULL LibriSpeech test-clean, 2620 clips, block-2**) so any new
checkpoint can be scored identically. That ruler first read 7.29; the CURRENT champion
on it is lora30h_lossfix_v3 ep15 at **6.05** (verified 2026-07-30 from
lossfix_v3_testclean_b2_result.json, n_decoded 2620). The decode body below is a line-for-line
port of that script: same block loop, same 0.95 confidence commit, same 4 denoise steps,
same TOKEN_BUDGET, same newline right-padding of the audio prefix, same two metrics
(case-folded macro WER, and Whisper-normalizer CORPUS WER = the headline).

Native PyTorch on purpose, NOT the LMDeploy engine: engine parity was measured at
6.71 vs 6.48 (within noise, but 0.23 pts of slop). The champion's 7.29 came from this
loop, so a challenger goes through this loop or the comparison is not apples-to-apples.

Sources:
  dev300    — the held-out 300 clips, features already on the volume (feats100h shards
              + dev_split_100h.json). No extraction needed. Cheap smoke test (~15 min).
  testclean — FULL LibriSpeech test-clean, 2620 clips; needs extract_testclean() first.

Resumable: every (ref, hyp) is appended to /data/<tag>_pairs.jsonl and committed, so a
preemption resumes instead of re-decoding. Delete that file to force a clean re-run.

Run:
  modal run --detach modal_apps/full_decode.py::smoke     # dev300 block-2, ~$0.3
  modal run --detach modal_apps/full_decode.py::extract   # test-clean features, once
  modal run --detach modal_apps/full_decode.py::testclean # FULL 2620, block-2
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import modal

qwen_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg")
    .pip_install("qwen-asr", "datasets", "soundfile", "librosa", "numpy", "huggingface_hub")
    .add_local_python_source("qwen_sdar")
)
dec_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers==4.52.3", "accelerate", "huggingface_hub",
                 "safetensors", "sentencepiece", "peft", "numpy", "einops",
                 "jiwer==4.0.0", "whisper_normalizer==0.1.15")
    .add_local_python_source("qwen_sdar")
)
app = modal.App("qwen-sdar-fulldecode")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)

TOKEN_BUDGET = 160
N_TESTCLEAN = 2620          # LibriSpeech test-clean, asserted rather than assumed (see B1)
N_TESTOTHER = 2939          # LibriSpeech test-other, likewise asserted at extraction
N_FLEURS_EN = 647           # FLEURS en_us test, from the HF datasets-server size API
# Every evaluation corpus this pipeline can extract. Adding one means adding a row here, not a
# branch: the completeness assert, the output path and the text field all come from this table,
# so a new corpus cannot silently skip the guard that stops a partial file being decoded.
EVAL_SETS = {
    "clean":  {"repo": "librispeech_asr", "cfg": "clean",  "n": N_TESTCLEAN, "text": "text"},
    "other":  {"repo": "librispeech_asr", "cfg": "other",  "n": N_TESTOTHER, "text": "text"},
    "fleurs": {"repo": "google/fleurs",   "cfg": "en_us",  "n": N_FLEURS_EN, "text": "transcription"},
}
# The champion chain's adapter. Named so that every champion entrypoint states its pairing
# EXPLICITLY: this used to be decode()'s silent default, which meant a blank-chain entrypoint that
# forgot the kwarg decoded a mismatched adapter and produced a plausible, unflagged number.
CHAMPION_ADAPTER = "/data/ctc_sft30h_stair_best.pt"   # the LOSSFIX_V3 chain's adapter.
# Scoped deliberately: the three entrypoints that use it (smoke, ep19, testclean) all decode
# lora30h_lossfix_v3, so this pairing is correct for them. It is NOT the current best model's
# adapter -- cand14 (5.43) pairs with ctc_sft30h_blank_stair_best.pt. Do not reuse this constant
# for a blank-chain or p-plan decode; those entrypoints pass adapter_ckpt explicitly.
BEST_ADAPTER = "/data/ctc_sft30h_blank_stair_best.pt"  # cand14 (5.43) chain's adapter
# CURRENT CHAMPION = lora30h_lossfix_v3 epoch 15. Verified 2026-07-30 by reading the result
# files themselves, not from memory:
#   lossfix_v3_testclean_b2_result.json : norm_corpus_wer 6.05  (n_decoded 2620 = FULL)
#   lossfix_v3_dev300_b2_result.json    : 5.74 raw / 5.39 norm  (300 clips)
# THESE CONSTANTS WERE STALE BY TWO GENERATIONS (7.29 / 6.96 / 6.48 belong to lora30h_stair,
# and the 7.12 quoted elsewhere to an even earlier BIDIR model). Every result file written
# while they were wrong recorded itself against a dead baseline -- which is exactly how a
# 0.08-point difference got read as a 32% improvement. Re-verify these before trusting them.
# RE-VERIFIED 2026-07-31. The instruction two lines above ("Re-verify these before trusting
# them") had not been carried out, and the bar had gone stale by ANOTHER generation: 6.05 is
# lossfix_v3, but the current best is cand14 at 5.43
# (artifacts/probes/blank_cand14_testclean_b2_result.json : norm_corpus_wer 5.43,
#  n_decoded 2620 == n_available, block 2). This constant is written into EVERY result file as
# `champion_reference_norm`, so leaving it at 6.05 would have labelled a 5.90 result -- a
# 0.47-point LOSS against the real bar -- as a 0.15-point win, in the one number this plan
# reports. That is the exact misreading this comment block was written about.
CHAMPION_TESTCLEAN_NORM = 5.43
# dev-300 constants belong to LOSSFIX_V3 ONLY -- no cand14 dev-300 decode exists
# (artifacts/ has lossfix_v3_dev300_b2_result.json and no cand14 equivalent). They are left
# unchanged and explicitly scoped so nothing compares a cand14-chain dev-300 number to them.
CHAMPION_DEV300_B2_RAW = 5.74           # lossfix_v3 ep15, NOT the current best
CHAMPION_DEV300_B2_NORM = 5.39          # lossfix_v3 ep15, NOT the current best
# Compare on norm_corpus_wer only: it is computed identically everywhere (normaliser -> drop
# empty refs -> jiwer.wer x100), whereas raw macro differs (this script case-folds,
# stair_ab.py and engine/serve_lmdeploy.py do not).


def _wer(ref, hyp):
    """Case-folded macro WER — matches the champion script's `raw_macro_wer_casefolded`."""
    r, h = ref.upper().split(), hyp.upper().split()
    d = [[0]*(len(h)+1) for _ in range(len(r)+1)]
    for i in range(len(r)+1): d[i][0] = i
    for j in range(len(h)+1): d[0][j] = j
    for i in range(1, len(r)+1):
        for j in range(1, len(h)+1):
            d[i][j] = min(d[i-1][j]+1, d[i][j-1]+1, d[i-1][j-1]+(r[i-1] != h[j-1]))
    return d[len(r)][len(h)]/max(1, len(r))


@app.function(image=qwen_image, gpu="T4", timeout=4*3600, volumes={"/data": vol}, retries=3)
def extract_testclean(config: str = "clean"):
    """Encoder features for FULL test-clean, via the SAME fast hook path as prep_features.py
    (max_new_tokens=1, encoder hook, fp16) — features must match the training distribution
    exactly or the decode measures the extractor, not the model."""
    import io, os, torch, soundfile as sf
    from datasets import load_dataset, Audio
    from qwen_asr import Qwen3ASRModel
    from qwen_sdar.encoder import QWEN_REPO, QWEN_REVISION, _find_torch_module, ENCODER_MODULE

    # config selects the LibriSpeech test split. Both go through the SAME hook path, so a
    # test-other decode measures the model, not a second extraction recipe.
    assert config in EVAL_SETS, f"{config} not in {list(EVAL_SETS)}"
    _spec = EVAL_SETS[config]
    N_EXPECT = _spec["n"]
    out_path = f"/data/test_{config}_feats.pt"
    part_path = out_path + ".partial"
    # B1 FIX. Previously the periodic checkpoint wrote the PARTIAL list to out_path and the
    # early-return above just reported whatever length it found. With retries=3, a preemption at
    # clip 1750 left a committed 1750-clip file that every later call skipped as "already exists",
    # and decode() then labelled it "LibriSpeech test-clean (FULL)" and reported a 1750-clip WER.
    # Partial state now goes to a .partial path and is only promoted on completion.
    if os.path.exists(out_path):
        n = len(torch.load(out_path, weights_only=False))
        assert n == N_EXPECT, (
            f"{out_path} has {n} clips, expected {N_EXPECT}. This file is INCOMPLETE or from a "
            f"different corpus; delete it and re-extract rather than decoding against it.")
        print(f"[extract] {out_path} complete with {n} clips — skipping", flush=True)
        return n

    qm = Qwen3ASRModel.from_pretrained(QWEN_REPO, revision=QWEN_REVISION,
                                       dtype=torch.bfloat16, device_map="cuda:0",
                                       max_new_tokens=1)
    core = _find_torch_module(qm)
    enc = dict(core.named_modules())[ENCODER_MODULE]

    ds = load_dataset(_spec["repo"], _spec["cfg"], split="test", streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))

    items = []
    for i, s in enumerate(ds):
        arr, sr = sf.read(io.BytesIO(s["audio"]["bytes"]))
        cap = {}
        h = enc.register_forward_hook(lambda m, i_, o: cap.setdefault("o", o))
        qm.transcribe(audio=(arr, sr))
        h.remove()
        o = cap["o"]
        f = o.last_hidden_state if hasattr(o, "last_hidden_state") else o
        _txt = s[_spec["text"]]
        assert isinstance(_txt, str) and _txt.strip(), f"clip {i}: empty reference"
        items.append({"idx": i, "features": f.squeeze(0).to(torch.float16).cpu(),
                      "text": _txt.lower()})
        if (i + 1) % 250 == 0:
            print(f"[extract] {i+1} clips", flush=True)
            torch.save(items, part_path); vol.commit()
    assert len(items) == N_EXPECT, (
        f"extracted {len(items)} clips, expected {N_EXPECT} — refusing to promote a partial "
        f"file to {out_path}")
    torch.save(items, out_path); vol.commit()
    if os.path.exists(part_path):
        os.remove(part_path); vol.commit()
    print(f"[extract] DONE: {len(items)} clips -> {out_path}", flush=True)
    return len(items)


# A100 by choice: probed 2026-07-30, A10G and A100 both schedule on this account, L40S does
# not. Billing is per-second, so the faster card is not necessarily dearer per clip -- and this
# decode is resumable (see the pairs .jsonl below), so a preemption costs at most one clip.
@app.function(image=dec_image, gpu="A100", timeout=10*3600, volumes={"/data": vol}, retries=3)
def decode(lora_ckpt: str, tag: str, source: str = "testclean", block: int = 2,
           adapter_ckpt: str = None, devclean_n: int = 400,
           suppress_eos_block0: bool = False):
    # suppress_eos_block0: forbid EOS while decoding the FIRST block, so the model cannot
    # terminate before emitting anything. Standard technique, not a bespoke patch --
    # HuggingFace GenerationConfig exposes `begin_suppress_tokens` with a `SuppressBeginTokens`
    # logit processor for exactly this, and Whisper ships with it configured.
    #
    # EVIDENCE (measured 2026-07-30, modal_apps/probe_eos_prior.py over ALL 2620 test-clean clips):
    #   cand14   : 1 clip with first-token EOS prob > 0.95 (clip 1261 at 0.966);
    #              0 clips in 0.10-0.95; 2619 clips <= 0.10; mean 0.000369
    #   champion : 0 clips > 0.95; max over the whole set 3.1e-05
    # So this can only alter a decode where EOS would otherwise win block 0 -- one clip in 2620.
    # Measured effect on that clip (probe_eos_guard.py): 43 edits -> 11, i.e. an empty hypothesis
    # becomes a mostly-correct one. Corpus effect for cand14: 5.425 -> 5.365.
    # Three control clips decoded BYTE-IDENTICALLY with and without it.
    #
    # CAVEAT, stated because it is real: setting EOS to -inf renormalises the softmax and raises
    # every other token's probability by 1/(1-m). With m <= 0.10 (p99 = 0.0) the window in which
    # that could flip a 0.95 commit is confidence in [0.94991, 0.95) -- vanishingly narrow, but
    # not mathematically zero. DEFAULT OFF so every earlier result stays reproducible.
    import os, json, statistics, torch, jiwer
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from whisper_normalizer.english import EnglishTextNormalizer
    from qwen_sdar.sdar import load_patched_sdar, SDAR_REPO_B4, SDAR_REVISION_B4, MASK_ID, EOS_IDS
    from qwen_sdar.adapter import Adapter, measure_embedding_rms

    # (d) FIX: adapter_ckpt was defaulted to the CHAMPION's adapter, so one forgotten kwarg on a
    # blank-chain entrypoint silently decoded a mismatched adapter and produced a plausible,
    # wrong, unflagged number. It is now required.
    assert adapter_ckpt, "adapter_ckpt is required — pass it explicitly, there is no safe default"
    # NO-LORA MODE (stage-2 vs stage-3 comparison): lora_ckpt="none" decodes the adapter
    # alone through the untouched frozen decoder. Explicit sentinel, never a default — an
    # empty/forgotten argument must still fail, exactly like the adapter_ckpt fix above.
    no_lora = (lora_ckpt == "none")
    assert lora_ckpt, "lora_ckpt is required (pass 'none' to decode the adapter with no LoRA)"
    BL, dev = block, "cuda"
    model, tok = load_patched_sdar(device=dev, dtype=torch.bfloat16,
                                   repo=SDAR_REPO_B4, revision=SDAR_REVISION_B4)
    model.config.fuse_cross_entropy = False
    model.requires_grad_(False)
    lcfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"])
    if no_lora:
        print("[decode] NO-LORA: frozen decoder as-is, adapter only", flush=True)
    else:
        model = get_peft_model(model, lcfg)
    st_l = {"lora": None} if no_lora else torch.load(lora_ckpt, weights_only=False,
                                                     map_location=dev)
    # Scan ALL parameters, not a positional slice. peft interleaves lora_A/lora_B with the
    # wrapped linears so a [:400] slice usually catches some -- but "usually" is how an assert
    # ends up firing on a valid model. Cap the number retained, not the search range.
    _pre = {}
    for _k, _v in ([] if no_lora else model.named_parameters()):
        if "lora_A" in _k:
            _pre[_k] = _v.detach().clone()
            if len(_pre) >= 32:
                break
    _inc = None if no_lora else set_peft_model_state_dict(model, st_l["lora"])
    # B2 FIX. set_peft_model_state_dict loads NON-STRICTLY. If the checkpoint's rank or
    # target_modules differ from the LoraConfig hardcoded above, keys are dropped silently and the
    # decode runs a partially-adapted (or base) model at a plausible WER. The adapter load below
    # is strict; this one was not. Verify both the reported keys and that weights actually moved.
    # NOT missing_keys. set_peft_model_state_dict ends in load_state_dict(strict=False), which
    # populates missing_keys with EVERY key absent from the supplied dict -- i.e. the entire frozen
    # 1.7B base model. Asserting on it would abort every decode. Verified locally:
    #   nn.Sequential(...).load_state_dict({'0.weight': ...}, strict=False)
    #     -> missing_keys ['0.bias','1.weight','1.bias'], unexpected_keys []
    # unexpected_keys is the meaningful signal for a LoRA load (it catches a target_modules
    # mismatch); a rank mismatch raises RuntimeError from load_state_dict regardless of strict.
    _unexp = getattr(_inc, "unexpected_keys", None) if _inc is not None else None
    assert not _unexp, f"LoRA load reported unexpected_keys {list(_unexp)[:6]} — target_modules mismatch"
    assert no_lora or _pre, "no lora_A parameters found — LoraConfig did not wrap the model"
    _moved = sum(1 for k, v in model.named_parameters()
                 if k in _pre and not torch.equal(v.detach(), _pre[k]))
    assert no_lora or _moved > 0, ("LoRA state dict loaded but NO lora_A weight changed — the checkpoint did "
                        "not apply. Refusing to decode an unadapted model.")
    if not no_lora:
        print(f"[decode] LoRA verified: {_moved}/{len(_pre)} sampled lora_A tensors changed", flush=True)
    model.eval()
    print(f"[decode] LoRA {lora_ckpt} (ep {st_l.get('epoch')}, dev_ce {st_l.get('dev_ce')}, "
          f"objective {st_l.get('objective')})", flush=True)

    embed = model.get_input_embeddings(); H = model.config.hidden_size
    ad = torch.load(adapter_ckpt, weights_only=False, map_location=dev)
    a_kind = ad.get("adapter_kind", "conv"); a_stride = ad.get("adapter_stride", 2)
    adapter = Adapter(in_dim=1024, out_dim=H, stride=a_stride, adapter_kind=a_kind,
                      target_rms=measure_embedding_rms(embed.weight)).to(dev).float()
    adapter.load_state_dict(ad["adapter"]); adapter.eval()
    print(f"[decode] adapter {adapter_ckpt} (ep {ad.get('epoch')}, kind={a_kind}, "
          f"stride={a_stride}) | block={BL} | source={source}", flush=True)

    if source == "testclean":
        clips = torch.load("/data/test_clean_feats.pt", weights_only=False, map_location="cpu")
        set_name = "LibriSpeech test-clean (FULL)"
    elif source == "dev300":
        devidx = set(json.load(open("/data/dev_split_100h.json"))["dev_indices"])
        clips = []
        for sh in range(4):
            for it in torch.load(f"/data/feats100h_shard{sh}.pt", weights_only=False):
                if it["idx"] in devidx:
                    clips.append(it)
        clips = sorted(clips, key=lambda x: x["idx"])   # same order as stair_ab's dev300
        set_name = "held-out dev-300"
    elif source == "devclean":
        # SELECTION set: LibriSpeech dev-clean, speaker-disjoint from BOTH train and test.
        # Used to CHOOSE among retained candidates -- never as a reported number.
        # ROUND-ROBIN, not a slice: the stored file is SPEAKER-ORDERED, so dev_clean[:400]
        # spans ~4 speakers. A previous 6-speaker dev in this project ANTI-TRACKED test-clean,
        # which is exactly the failure this stratification exists to prevent.
        _all = torch.load("/data/dev_clean_feats.pt", weights_only=False, map_location="cpu")
        _by = {}
        for c in _all:
            _by.setdefault(c["spk"], []).append(c)
        # devclean_n=0 -> ALL of dev-clean. 400 clips (~13k words) has SE ~0.4pp on a 5% WER,
        # while adjacent LoRA epochs differ by 0.21pp and 0.06pp in the only cases measured
        # (5.60->5.81->5.87): a subset plausibly cannot rank them. Full dev-clean is 54,402
        # words (COUNTED from dev_clean_feats.pt; an earlier "~89k" was wrong by 1.64x).
        if devclean_n <= 0: devclean_n = len(_all)
        _order = sorted(_by); clips = []; _i = 0
        while len(clips) < min(devclean_n, len(_all)):
            _added = False
            for _sp in _order:
                if _i < len(_by[_sp]) and len(clips) < devclean_n:
                    clips.append(_by[_sp][_i]); _added = True
            if not _added: break
            _i += 1
        _nspk = len({c["spk"] for c in clips})
        assert _nspk >= 25, f"only {_nspk} speakers selected -- refusing to select on this"
        set_name = f"dev-clean SELECTION ({_nspk} speakers, stratified)"
    else:
        raise ValueError(f"unknown source {source!r}")
    print(f"[decode] {len(clips)} clips from {set_name}", flush=True)

    nl = tok.encode("\n")[-1]
    mask_e = embed(torch.tensor([[MASK_ID]], device=dev))
    EOS_T = torch.tensor(list(EOS_IDS), device=dev)
    if suppress_eos_block0:
        print("[decode] suppress_eos_block0 ON -- EOS forbidden in block 0", flush=True)

    def sm(L):
        b = torch.arange(L, device=dev) // BL
        return (b[None, :] <= b[:, None])[None, None]

    _budget_hits = 0

    @torch.no_grad()
    def dec(feats):
        h = adapter(feats.to(dev).float()).to(torch.bfloat16)
        pad = (-h.shape[0]) % BL
        if pad:
            h = torch.cat([h, embed(torch.tensor([nl], device=dev)).to(h.dtype).repeat(pad, 1)], 0)
        comm = h.unsqueeze(0); out = []
        for _blk in range(TOKEN_BUDGET // BL):
            be = mask_e.repeat(1, BL, 1).clone(); bt = [None]*BL
            _sup = suppress_eos_block0 and _blk == 0
            for _s in range(4):
                cur = torch.cat([comm, be], 1)
                lg = model(inputs_embeds=cur, attention_mask=sm(cur.shape[1])).logits
                P = comm.shape[1]
                _sl = lg[0, P:P+BL]
                if _sup:
                    _sl = _sl.clone(); _sl[:, EOS_T] = float("-inf")
                cf, tk = _sl.softmax(-1).max(-1)
                ac = False
                for i in range(BL):
                    if bt[i] is None and cf[i].item() > 0.95:
                        bt[i] = tk[i].item(); be[0, i] = embed(tk[i:i+1])[0]; ac = True
                if not ac:
                    for i in cf.argsort(descending=True).tolist():
                        if bt[i] is None:
                            bt[i] = tk[i].item(); be[0, i] = embed(tk[i:i+1])[0]; break
                if all(t is not None for t in bt):
                    break
            if any(t is None for t in bt):
                cur = torch.cat([comm, be], 1)
                lg = model(inputs_embeds=cur, attention_mask=sm(cur.shape[1])).logits
                P = comm.shape[1]
                for i in range(BL):
                    if bt[i] is None:
                        _row = lg[0, P+i]
                        if _sup:
                            _row = _row.clone(); _row[EOS_T] = float("-inf")
                        t = int(_row.argmax()); bt[i] = t
                        be[0, i] = embed(torch.tensor([t], device=dev))[0]
            comm = torch.cat([comm, be], 1)
            if any(t in EOS_IDS for t in bt):
                c = min(i for i, t in enumerate(bt) if t in EOS_IDS)
                out.extend(bt[:c+1]); break
            out.extend(bt)
        else:
            # B3 FIX: the loop can exhaust TOKEN_BUDGET without EOS ever firing, which is a
            # truncation the pathology detector cannot see from text alone. Count it.
            nonlocal _budget_hits
            _budget_hits += 1
        return tok.decode([t for t in out if t not in EOS_IDS], skip_special_tokens=True).strip()

    JL = f"/data/{tag}_pairs.jsonl"
    CFG = f"/data/{tag}_config.json"
    # (c)/B6/B9 FIX. Resume was keyed on `tag` alone and trusted a LINE COUNT. Nothing checked
    # that the existing lines came from the same lora/adapter/block/flags, and nothing checked
    # they lined up with the clips being decoded. Two containers on one tag (which has already
    # happened in this project) interleave appends, `done` then exceeds len(clips), the skip
    # `if i < done` swallows the whole loop, and the corpus WER is computed over a duplicated,
    # misaligned set. Validate the CONFIG and the CONTENTS, not the count.
    # THE DECODER'S OWN SETTINGS BELONG IN HERE. This recorded the checkpoint, block size and
    # token budget, but NOT the commit threshold or the denoise-step count. Editing either and
    # resuming a partial run would then mix two different decoders inside one WER, and the
    # config guard below would not notice. They are literals in dec(), so they are stated here
    # explicitly and must be kept in step with it.
    COMMIT_THRESHOLD = 0.95         # dec(): commit a position once softmax max exceeds this
    DENOISE_STEPS = 4               # dec(): threshold passes per block before the forced fill
    cfg_now = {"lora_ckpt": lora_ckpt, "adapter_ckpt": adapter_ckpt, "source": source,
               "block": BL, "devclean_n": devclean_n,
               "suppress_eos_block0": bool(suppress_eos_block0),
               "n_clips": len(clips), "token_budget": TOKEN_BUDGET,
               "commit_threshold": COMMIT_THRESHOLD, "denoise_steps": DENOISE_STEPS}
    pairs, done = [], 0
    if os.path.exists(JL):
        if os.path.exists(CFG):
            cfg_old = json.load(open(CFG))
            diff = {k: (cfg_old.get(k), v) for k, v in cfg_now.items() if cfg_old.get(k) != v}
            assert not diff, (
                f"tag '{tag}' already has partial output produced with a DIFFERENT configuration: "
                f"{diff}. Resuming would mix configurations in one result. Use a fresh tag.")
        else:
            raise AssertionError(
                f"{JL} exists but {CFG} does not — provenance of the existing lines is unknown. "
                f"Delete {JL} or use a fresh tag; refusing to resume blind.")
        for line in open(JL):
            line = line.strip()
            if line:
                o = json.loads(line); pairs.append((o["ref"], o["hyp"])); done += 1
        assert done <= len(clips), (
            f"{JL} holds {done} hypotheses but the set has only {len(clips)} clips — the file is "
            f"corrupt (most likely two containers appended to one tag). Delete it and rerun.")
        # CONTENT check: the resumed prefix must be the same clips, in the same order.
        for _i in range(0, done, max(1, done // 50)):
            assert pairs[_i][0] == clips[_i]["text"], (
                f"resume misalignment at index {_i}: existing ref {pairs[_i][0][:40]!r} != "
                f"clip ref {clips[_i]['text'][:40]!r}. Delete {JL} and rerun.")
        print(f"[decode] resuming: {done} already decoded, config + alignment verified", flush=True)
    else:
        with open(CFG, "w") as _cf:
            json.dump(cfg_now, _cf, indent=2)
        vol.commit()
    jf = open(JL, "a")
    for i, it in enumerate(clips):
        if i < done:
            continue
        hyp = dec(it["features"]); pairs.append((it["text"], hyp))
        jf.write(json.dumps({"ref": it["text"], "hyp": hyp}) + "\n"); jf.flush()
        if (i+1) % 50 == 0:
            print(f"[decode] {i+1}/{len(clips)}", flush=True); vol.commit()
    jf.close(); vol.commit()

    # ---- 0.2 PATHOLOGY DETECTOR -------------------------------------------------------
    # WHY THIS EXISTS. On 2026-07-30 the challenger scored 5.786 vs the champion's 6.046 on
    # FULL test-clean, yet a paired bootstrap could not call it significant (95% CI
    # [-0.581, +0.148]). The reason was FOUR clips: one token loop ("gip gip gip ..."), one
    # EMPTY output, one sentence-level loop. They carried 135 of its 3068 edits -- 4.4% of all
    # its errors -- and the champion had ZERO such clips. Without them the challenger scores
    # 5.539. That single difference decided the comparison, and NOTHING in this tooling
    # reported it: the result JSON showed only a corpus WER, which averages the pathology away.
    # These three cheap detectors surface it. They are DIAGNOSTICS, never selection criteria on
    # their own -- but a candidate with pathological clips must not be shipped on WER alone.
    def _pathology(pairs_, nrm):
        out = {"n_empty": 0, "n_len_ratio_gt_1p5": 0, "n_maxrep_ge4": 0,
               "n_truncated": 0, "n_phrase_loop": 0, "n_severe": 0, "clips": []}
        for i, (r_, h_) in enumerate(pairs_):
            rw, hw = nrm(r_).split(), nrm(h_).split()
            bad = []
            if not hw:
                out["n_empty"] += 1; bad.append("empty")
            elif len(hw) > 1.5*max(1, len(rw)):
                out["n_len_ratio_gt_1p5"] += 1; bad.append("len_ratio")
            def _maxrun(ws):
                b = c = 1
                for j in range(1, len(ws)):
                    c = c+1 if ws[j] == ws[j-1] else 1
                    b = max(b, c)
                return b if ws else 0
            def _maxphrase(ws, nmax=6):
                """Longest run of an immediately-repeated n-gram, for n=1..nmax.
                _maxrun only sees ADJACENT identical WORDS, so a length-matched phrase loop
                ("and the man and the man and the man ...") was completely invisible -- and a
                sentence-level loop was one of the four clips that motivated this detector."""
                best = 1
                # n starts at 2: single-word repetition is already covered by _maxrun (which
                # requires 4+ and compares against the reference). Including n=1 here fired on
                # ordinary one-word errors -- "look look" -> "look look look", and "by and by" ->
                # "by by by" -- and wrongly marked them severe.
                for nn_ in range(2, min(nmax, max(2, len(ws)//2)) + 1):
                    i2 = 0
                    while i2 + nn_ <= len(ws):
                        run = 1
                        while (i2 + (run+1)*nn_ <= len(ws)
                               and ws[i2+run*nn_: i2+(run+1)*nn_] == ws[i2: i2+nn_]):
                            run += 1
                        best = max(best, run); i2 += 1
                return best
            mx = _maxrun(hw)
            mp_h, mp_r = _maxphrase(hw), _maxphrase(rw)
            if mp_h >= 3 and mp_h > mp_r:
                out["n_phrase_loop"] += 1; bad.append(f"phraseloop{mp_h}")
            # FALSE-POSITIVE FIX (found by test_fixes.py): this compared the hypothesis's repeat
            # run against an absolute threshold, so a reference that legitimately contains 4+
            # consecutive identical words ("no no no no") was flagged as pathological even when
            # transcribed PERFECTLY. Degenerate repetition means repeating MORE than the reference
            # does, so compare against the reference's own longest run.
            if mx >= 4 and mx > _maxrun(rw):
                out["n_maxrep_ge4"] += 1; bad.append(f"rep{mx}")
            # (a) FIX: the detector had NO deficit test, only excess. A 44-word reference
            # truncated to 2 words was not even FLAGGED (not empty; excess -42; no repeats;
            # 2 < 1.5*44), yet the selection rule keys on n_severe. Truncation is the other half
            # of the failure space and it was invisible.
            if hw and len(hw) < 0.6*max(1, len(rw)) and len(rw) - len(hw) >= 5:
                out["n_truncated"] += 1; bad.append("truncated")
            if bad:
                # SEVERITY, not just a flag. The ratio test is scale-free and over-fires on very
                # short references: a 2-word ref with a 4-word hypothesis trips 1.5x while costing
                # at most 2 edits. WER damage scales with ABSOLUTE excess words, so record it and
                # mark "severe" only when the excess can actually move a corpus number.
                # Nothing is discarded -- both counts are reported, and selection uses n_severe.
                excess = len(hw) - len(rw)
                # SEVERITY must use the SAME relative repeat test as the counter above. A bare
                # mx >= 4 marked "no no no no" -> "no no no no a b c" as severe (3 excess words,
                # repeat run not exceeding the reference) -- and n_severe is what the checkpoint
                # selection rule keys on.
                sev = ((not hw and len(rw) >= 5) or excess >= 5
                       or (mx >= 4 and mx > _maxrun(rw))
                       or (mp_h >= 3 and mp_h > mp_r)
                       or "truncated" in bad)
                if sev:
                    out["n_severe"] += 1
                out["clips"].append({"i": i, "why": bad, "ref_words": len(rw),
                                     "hyp_words": len(hw), "excess_words": excess,
                                     "max_repeat": mx, "max_phrase_run": mp_h,
                                     "ref_phrase_run": mp_r, "severe": sev})
        out["n_pathological"] = len(out["clips"])
        return out

    norm = EnglishTextNormalizer()
    raw_full = 100*statistics.mean(_wer(r, h) for r, h in pairs)
    raw = round(raw_full, 2)
    refs = [norm(r) for r, _ in pairs]; hyps = [norm(h) for _, h in pairs]
    keep = [(r, h) for r, h in zip(refs, hyps) if r.strip()]
    corp_full = jiwer.wer([r for r, _ in keep], [h for _, h in keep])*100
    corp = round(corp_full, 2)      # B5: display value; full precision recorded below
    assert len(pairs) == len(clips), (
        f"{len(pairs)} hypotheses for {len(clips)} clips — refusing to report a corpus WER over a "
        f"mismatched set (B1 fixed exactly this for feature extraction; this is the decode side)")
    patho = _pathology(pairs, norm)
    print(f"[decode] PATHOLOGY: {patho['n_pathological']} clips "
          f"(empty {patho['n_empty']}, len>1.5x {patho['n_len_ratio_gt_1p5']}, "
          f"repeat>=4 {patho['n_maxrep_ge4']}, truncated {patho['n_truncated']}, "
          f"phraseloop {patho['n_phrase_loop']}) "
          f"| SEVERE {patho['n_severe']}", flush=True)
    if patho["n_pathological"]:
        print(f"[decode]   -> {patho['clips'][:8]}", flush=True)
    res = {"set": set_name, "n_decoded": len(pairs), "n_available": len(clips), "block": BL,
           "pathology": patho,
           "lora_ckpt": lora_ckpt, "lora_epoch": st_l.get("epoch"),
           "objective": st_l.get("objective"),
           "suppress_eos_block0": bool(suppress_eos_block0),
           "raw_macro_wer_casefolded": raw, "norm_corpus_wer": corp,
           "norm_corpus_wer_full": corp_full, "raw_macro_wer_full": raw_full,
           # (b)/B4 FIX. This previously recorded CHAMPION_DEV300_B2_RAW (5.74, a dev-300 RAW
           # MACRO figure) next to a norm-corpus WER on a DIFFERENT set, for both the dev300 and
           # devclean branches -- the exact mismatched-comparator error the header warns about, and
           # CHAMPION_DEV300_B2_NORM was defined but never used. A comparator is now emitted ONLY
           # where a like-for-like champion number exists, and it is always the norm metric.
           # dev-clean has NO champion measurement yet, so it correctly reports None.
           "champion_reference_norm": {"testclean": CHAMPION_TESTCLEAN_NORM,
                                       "dev300": CHAMPION_DEV300_B2_NORM}.get(source),
           "champion_reference_note": {
               "testclean": "lora30h_lossfix_v3 ep15, FULL 2620, block-2, norm corpus WER",
               "dev300": "lora30h_lossfix_v3 ep15, dev-300, block-2, norm corpus WER",
           }.get(source, "no champion measurement exists for this set -- do not compare"),
           "hit_token_budget": int(_budget_hits)}
    with open(f"/data/{tag}_result.json", "w") as fp:
        json.dump(res, fp, indent=2)
    vol.commit()
    print("FULL_RESULT " + json.dumps(res), flush=True)
    return res


@app.local_entrypoint()
def smoke():
    """dev-300 block-2 with the fixed-objective LoRA. Cheap (~15 min).
    Champion on this set/convention: 5.74 raw / 5.39 norm (verified from the result file).
    NOTE dev-300 is only 300 clips -- SE is ~0.4 points, so it cannot resolve differences
    below ~1 point. Use it as a smoke test, never as a verdict."""
    r = decode.remote(lora_ckpt="/data/lora30h_lossfix_v3_best.pt",
                      tag="lossfix_v3_dev300_b2", source="dev300", block=2,
                      adapter_ckpt=CHAMPION_ADAPTER)
    print(r)


@app.local_entrypoint()
def extract(config: str = "clean"):
    """config=clean (default) or other. Both write /data/test_<config>_feats.pt."""
    print(f"test-{config} clips extracted:", extract_testclean.remote(config))


@app.local_entrypoint()
def ep19():
    """STEP 2 (retroactive selection). The lossfix_v3 run kept only two checkpoints: `_best.pt`
    (epoch 15) and the rolling resume file (epoch 19). Epoch 15 was chosen by teacher-forced CE
    -- the metric that called a -1.24 WER improvement a tie because it structurally cannot see
    termination. So the selection may be wrong. Decode epoch 19 on the SAME dev-300, block-2,
    and compare against epoch 15's 5.74 raw / 5.39 norm."""
    r = decode.remote(lora_ckpt="/data/lora30h_lossfix_v3.pt",
                      tag="lossfix_v3_ep19_dev300_b2", source="dev300", block=2,
                      adapter_ckpt=CHAMPION_ADAPTER)
    print(r)


@app.local_entrypoint()
def blank_testclean_b2():
    """THE VERDICT RUN: the blank-fix chain on FULL test-clean, block-2, against 6.05.

    WHY THIS IS THE ONLY COMPARISON THAT COUNTS. The chain's headline so far (5.57/5.31) was
    measured on dev-300 at block-4 and I read it against 8.24/7.69 -- which belongs to an OLDER
    model, not the champion. Verified from the result files on 2026-07-30, the champion
    (lora30h_lossfix_v3 ep15) scores 5.74 raw / 5.39 norm on dev-300 block-2 and 6.05 norm on
    FULL test-clean block-2. So the real dev-300 gap was 5.31 vs 5.39 -- 0.08 points on 300
    clips, where the standard error is ~0.4. It was never a 32% win; it was unresolvable noise.

    WHY BLOCK-2. The champion's 6.05 is a block-2 decode, so block-2 here matches how the
    reported number was produced.

    CORRECTION (2026-07-30). An earlier version of this docstring claimed block-2 was "the
    identical convention" to training. That is FALSE, and the code shows it: stair_ab.py:45
    trains with staircase granularity BL=4 and pads the prefix to %4, while this file builds the
    mask as `arange(L) // BL` with BL = block = 2 and pads to %2. So every number this project
    reports -- 6.05 and 5.425 alike -- comes from a FINER, differently-aligned staircase than
    either model was trained under. It does not invalidate the comparison (both models were
    decoded identically), but the absolute numbers may be understated, and the mask granularity
    is a free variable nobody has ever probed.

    WHY NOT THE ENGINE for this number. LMDeploy measured 6.71 vs this loop's 6.48 on dev-300
    block-2: a +0.23 offset. 6.05 came from this loop, so the challenger comes through this
    loop. The engine run is a SPEED/COST benchmark, reported separately, never against 6.05.

    WHY cand10. Selected on best dev-CE (0.5463) among the four retained candidates. That is a
    WEAK criterion -- dev-CE called the objective fix a tie while test-clean moved 7.29 -> 6.05
    -- so this is explicitly a single-candidate probe, not a selection. If the number lands
    close to 6.05, the remaining candidates are worth decoding; if it lands clearly on one side,
    epoch selection cannot flip the verdict and we save the spend.

    PRE-REGISTERED READINGS (written before the run):
      * clearly below 6.05  -> the blank fix produces a real end-to-end gain. New champion.
      * within ~0.3 of 6.05 -> the large grounding win (0.5156 -> 0.1331 CTC readout WER) does
        NOT translate end-to-end. That is the important negative: it would mean the readout is
        no longer the binding constraint at the chain level, and the next lever is elsewhere.
      * clearly above 6.05  -> the blank fix helps grounding and HURTS the full chain; the SFT
        or LoRA stage is failing to exploit it, and that is where to look.

    Resumable: hypotheses are flushed per clip to {tag}_pairs.jsonl and a rerun skips them.
    MUST launch with --detach.
    """
    # .spawn(), NOT .remote(): a detached run must survive the local process. With .remote()
    # the call is bound to this terminal, so anything that kills it -- including a pipe closing
    # (`| head`) -- CANCELS the GPU work, and the app exits having built images and run nothing.
    # That failure looks identical to success in the launch output.
    fc = decode.spawn(lora_ckpt="/data/lora30h_blank_cand10.pt",
                      tag="blank_cand10_testclean_b2", source="testclean", block=2,
                      adapter_ckpt="/data/ctc_sft30h_blank_stair_best.pt")
    print(f"spawned blank_cand10_testclean_b2 -> {fc.object_id}")
    print("FULL test-clean 2620, block-2, A100. Champion to beat: 6.05 norm corpus WER.")


@app.local_entrypoint()
def testclean_guard(cand: str = "cand14"):
    """Re-decode FULL test-clean with suppress_eos_block0 ON.

    WHY A REAL DECODE RATHER THAN ARITHMETIC. The guard's effect can be computed by substituting
    one clip's edit count (43 -> 11, giving 5.425 -> 5.365) because probe_eos_prior.py showed only
    ONE clip in 2620 has first-token EOS probability above the 0.95 commit threshold. But
    suppressing EOS renormalises the softmax, raising every other token's probability by 1/(1-m).
    For a token at confidence c that flips a commit decision when c >= 0.95(1-m); with m averaging
    0.000369 the window is c in [0.94991, 0.95) -- vanishingly narrow, and three control clips
    decoded byte-identically, but not mathematically zero. A reported number should come from a
    decode of the configuration being reported, so this measures it instead of arguing it.

    Also re-runs the pathology detector over the whole set, which answers a second question:
    does removing 1261's empty output expose any other severe clip?

    Expected: 5.365 if the substitution is exact. A different value means the renormalisation
    changed some other clip, which is itself worth knowing.
    """
    fc = decode.spawn(lora_ckpt=f"/data/lora30h_blank_{cand}.pt",
                      tag=f"blank_{cand}_testclean_b2_eosguard", source="testclean", block=2,
                      adapter_ckpt="/data/ctc_sft30h_blank_stair_best.pt",
                      suppress_eos_block0=True)
    print(f"spawned {cand} testclean+eosguard -> {fc.object_id}")
    print("baseline (guard off): 5.425 norm | analytic prediction with guard: 5.365")


@app.local_entrypoint()
def testclean_cand(cand: str = "cand14"):
    """ONE full test-clean decode of the dev-clean-selected winner, block-2.

    This is the ONLY decode of the reported benchmark for this chain. The candidate is chosen
    beforehand on dev-clean (WER + zero severe pathology); running more than one candidate here
    would be selecting on test-clean, which biases the reported number by roughly one
    order-statistic of the noise (~0.15 pt) against an effect size of ~0.26 pt.

    Comparators, both measured on the identical 2620 clips through this same loop:
        champion lora30h_lossfix_v3 ep15 : 6.046 norm, 0 pathological clips
        cand10 (ep10)                    : 5.786 norm, 4 flagged / 3 severe
    """
    fc = decode.spawn(lora_ckpt=f"/data/lora30h_blank_{cand}.pt",
                      tag=f"blank_{cand}_testclean_b2", source="testclean", block=2,
                      adapter_ckpt="/data/ctc_sft30h_blank_stair_best.pt")
    print(f"spawned {cand} testclean -> {fc.object_id}")


@app.local_entrypoint()
def resume_picks(cands: str = "cand8,cand9"):
    """RESUME specific dev-clean selection arms. decode() reads {tag}_pairs.jsonl and skips what
    is already there, so this continues from the last committed clip rather than restarting.

    Used on 2026-07-30 to undo an operator error: cand8/cand9 were cancelled mid-run while
    cand10 -- which is REDUNDANT here, its test-clean number (5.786) already being measured --
    was left running. The correct arm set is cand8/cand9/cand14 on dev-clean, with the winner
    compared to cand10 on test-clean.
    """
    for c in [x.strip() for x in cands.split(",") if x.strip()]:
        fc = decode.spawn(lora_ckpt=f"/data/lora30h_blank_{c}.pt",
                          tag=f"pick2_{c}", source="devclean", block=2,
                          adapter_ckpt="/data/ctc_sft30h_blank_stair_best.pt",
                          devclean_n=0)
        print(f"resumed {c} -> {fc.object_id}")


@app.local_entrypoint()
def pick_blank_b2():
    """TIER 2 SELECTION: all four retained LoRA candidates on FULL dev-clean, block-2.

    WHY BLOCK-2 AND NOT BLOCK-4. The champion's headline 6.05 is a block-2 decode, and cand10's
    5.79 was measured at block-2. Selection must use the SAME convention as the number we will
    report, or the winner is chosen under one decode and shipped under another.

    WHY FULL dev-clean (2703) AND NOT 300. The thing that decided the last comparison was FOUR
    pathological clips -- a 0.15% event rate. On 300 clips the expected count is 0.5, so a
    300-clip screen would MISS the very failure mode we are selecting against. At 2703 the
    expected count is ~4. Cost of that rigour: ~$2.2/candidate instead of ~$0.25.

    WHY dev-clean AND NOT test-clean. Selecting on the reported benchmark is fitting it. An
    earlier version of this plan proposed exactly that and it was wrong. dev-clean is
    speaker-disjoint from train AND test (verified: zero speaker overlap with test-clean).

    WHY NOT dev-CE, which we already have for all four. dev-CE is computed teacher-forced on
    GROUND-TRUTH prefixes (train_mode=False), so it structurally cannot see looping or
    termination failure -- the exact pathology that cost cand10 its significance. dev-CE picked
    cand10 (0.5463); this run asks whether WER + pathology agree.

    SELECTION RULE, fixed before the numbers exist:
      1. reject any candidate with n_severe > 0 (pathology is not tradeable against WER);
      2. among survivors, lowest norm_corpus_wer wins;
      3. if ALL have n_severe > 0, the pathology is a property of the CHAIN, not of the epoch --
         which promotes the exposure-bias work from speculative to the main line.
    The winner then gets ONE full test-clean decode. cand10's test-clean is already measured
    (5.786), so if cand10 wins, no further decode is needed.

    Same GPU type (A100) for all four -- this decoder has a documented +/-1.3 pt kernel noise,
    so mixing hardware across candidates would confound the comparison.
    """
    cands = ["cand8", "cand9", "cand10", "cand14"]
    fcs = [(c, decode.spawn(lora_ckpt=f"/data/lora30h_blank_{c}.pt",
                            tag=f"pick2_{c}", source="devclean", block=2,
                            adapter_ckpt="/data/ctc_sft30h_blank_stair_best.pt",
                            devclean_n=0)) for c in cands]
    for c, fc in fcs:
        print(f"spawned {c} -> {fc.object_id}")
    print("FULL dev-clean 2703, block-2, A100. Selection: reject n_severe>0, then lowest norm WER.")


@app.local_entrypoint()
def pick_blank():
    """SELECT among the 4 retained LoRA candidates on the speaker-disjoint dev-clean set.

    WHY NOT dev-CE. dev-CE is what nearly buried the objective fix -- it called that change a
    TIE while the actual test-clean WER moved 7.29 -> 6.05. A diffusion CE at one masking rate
    is not the decode we run, so it cannot be trusted to rank checkpoints. WER under the real
    block-4 decode is the only ranking that reflects what we ship.

    WHY dev-clean AND NOT dev-300. dev-300's speakers are ALL present in training (measured
    178/178), so it cannot see speaker overfitting -- the exact failure that broke the 100h
    chain, where a later epoch scored better on that dev and worse on test. dev-clean is
    speaker-disjoint from train AND test by corpus design (verified: 0 overlap with test).

    WHY NOT SELECT ON TEST-CLEAN. That is fitting the set we report. The winner gets exactly
    ONE test-clean decode, decided before the number is seen.

    FULL dev-clean (2703 clips, all 40 speakers). NOT a subset: 400 clips carries SE ~0.4pp on
    a 5% WER while adjacent LoRA epochs differ by 0.21pp / 0.06pp (measured), so a subset would produce a
    confident-looking ranking that is really noise -- the same instrument-resolution error that
    made the Phase-1 grounding ablations unreadable. The reported number is still always the
    FULL 2620-clip test-clean, decoded once, on the winner only.
    """
    cands = ["cand8", "cand9", "cand10", "cand14"]
    fcs = [(c, decode.spawn(lora_ckpt=f"/data/lora30h_blank_{c}.pt",
                            tag=f"pick_{c}", source="devclean", block=4,
                            adapter_ckpt="/data/ctc_sft30h_blank_stair_best.pt",
                            devclean_n=0)) for c in cands]
    for c, fc in fcs:
        print(f"spawned {c} -> {fc.object_id}")
    print("block=4 (matches the chain's train+decode convention), adapter = sft30h_blank")


@app.local_entrypoint()
def testclean():
    r = decode.remote(lora_ckpt="/data/lora30h_lossfix_v3_best.pt",
                      tag="lossfix_v3_testclean_b2", source="testclean", block=2,
                      adapter_ckpt=CHAMPION_ADAPTER)
    print(r)


@app.local_entrypoint()
def stage2_nolora():
    """STAGE-2 vs STAGE-3 comparison (user request 2026-08-09): decode the champion's SFT
    adapter with NO LoRA, full test-clean, block-2 — the SAME decode config as the stored
    stage-3 pairs (p4_testclean_conv_cand20, 4.60). The adapter is byte-identical between the
    two decodes, so every per-clip difference is attributable to LoRA and nothing else."""
    r = decode.remote(lora_ckpt="none", tag="stage2_nolora_testclean_b2",
                      source="testclean", block=2,
                      adapter_ckpt="/data/ctc_p2_sft30h_conv_ep21.pt")
    print(r)


@app.local_entrypoint()
def p4_screen(cands: str = "", kind: str = "conv", adapter: str = ""):
    """STAGE 4 — choose the winner by DECODING, on full dev-clean. The only rule with evidence.

    WHY NOT SOMETHING CHEAPER. Every cheap selector in this repo has been tested and failed:
      * dev-CE            Spearman -1.00 vs real WER (cand14/cand8/cand9), plus an independent
                          counter-example (100h ep16: better dev-CE, worse test-clean).
      * one-step canvas   Spearman -0.500 -- a PRE-REGISTERED fail, and it was 15x cheaper.
                          It even produced text and counted repeats, and still ranked backwards.
      * manifold-cos      peaks at epoch 2; using it for patience would stop at ~ep4.
      * small screens     UNVALIDATED -- and the case against them was overstated here.
                          400 clips is ~8.1k words (dev-clean is 54,402 words over 2703 clips,
                          COUNTED); a crude binomial SE at a 5% rate is ~0.24pp, not 0.4pp, and
                          the true SE is somewhat higher since errors correlate within a clip.
                          The adjacent dev-clean candidates we actually measured differ by
                          0.21pp (5.60->5.81) and 0.06pp (5.81->5.87), not the "0.3-0.8pp"
                          previously claimed. So a small screen plausibly cannot separate
                          adjacent epochs -- but that is a JUDGEMENT, not the measurement it
                          was dressed up as. the era's "500-clip screen" plan is unvalidated
                          either way, and is not used here.

    So: full dev-clean -- 2703 clips and 54,402 words (COUNTED from dev_clean_feats.pt; an
    earlier "~89k" here was wrong by 1.64x, and note the error ran in the direction that made
    the cheap screen look worse than it is). Speaker-disjoint from train AND test, round-robin
    stratified across 40 speakers. ~$2.12 and ~64 min per candidate.

    THE DECISION RULE, in order:
      1. TREAT n_severe > 0 as disqualifying unless inspected. Softened deliberately: our own
         best model, cand14, has n_severe=1 on TEST-clean (the empty output on clip 1261),
         though 0 on dev-clean where this rule applies. A hard reject is one clip away from
         discarding a winner. Note also that the filter has never actually DECIDED anything --
         in the only case we have, cand14 won on both criteria at once, so it is a sensible
         prior, not a validated step. The motivating case (4 clips carrying 135 of 3068 edits)
         is recorded in eval/results.md, not in a result JSON.
      2. Among survivors, take the lowest norm_corpus_wer.
      3. Exactly ONE test-clean decode of that winner (p4_testclean). test-clean is the reported
         number, never a selection input.

    Evidence this rule works: it picked cand14 (0 severe, 5.60 dev-clean), which beat the
    champion on full test-clean by -0.620 points, 95% CI [-0.850, -0.363], p < 0.0001,
    sign test z = +6.61. The dev-CE minimum (cand10) reached only p = 0.093.

    ITS HONEST WEAKNESS, stated because nothing in the repo closes it: dev-clean -> test-clean
    RANK agreement has never been measured on a pair. cand14 is the only candidate decoded on
    both sets. The rule rests on the disjointness argument, the pathology filter's mechanism,
    and one winner that also won -- not on a measured correlation.

    COST IS LINEAR AND REAL: ~$2.12 x len(cands). Passing all 25 epochs costs ~$53, which is
    more than the LoRA run that produced them. That is a genuine decision for the operator, so
    this prints the bill and REFUSES to guess -- pass `cands` explicitly. Decoding fewer is a
    real reduction in selection quality, not a free saving; if you cut, cut the early epochs,
    and say so when reporting.

    Usage:  modal run --detach modal_apps/full_decode.py::p4_screen --cands 14,15,16,17
    """
    if not cands.strip():
        print("REFUSING to guess. Pass --cands explicitly, e.g. --cands 12,14,16,18,20.")
        print("Each candidate is one FULL dev-clean decode: ~$2.12, ~64 min.")
        print("All 25 epochs = ~$53. Fewer candidates = weaker selection, not a free saving.")
        return
    eps = [c.strip() for c in cands.split(",") if c.strip()]
    if not adapter.strip():
        print("REFUSING to guess the adapter. Pass --adapter explicitly.")
        print("  The old default was /data/ctc_p2_sft30h_<kind>_best.pt -- stage 2's dev-CE")
        print("  ARGMIN (ep16), which is NOT the adapter p3 trained against (ep21). Decoding")
        print("  p3's LoRA against a different adapter yields a plausible, unflagged, WRONG")
        print("  number -- the exact failure this file's decode() guard was written to stop.")
        print("  p3's actual adapter: /data/ctc_p2_sft30h_conv_ep21.pt")
        return
    ad = adapter
    print(f"screening {len(eps)} candidates on FULL dev-clean (devclean_n=0)")
    print(f"adapter: {ad}")
    print(f"estimated cost: ~${2.12*len(eps):.2f}  (~{64*len(eps)} GPU-minutes)")
    for e in eps:
        lora = f"/data/p3_lora30h_{kind}_cand{e}.pt"
        fc = decode.spawn(lora_ckpt=lora, tag=f"p4_dc_{kind}_cand{e}", source="devclean",
                          block=2, adapter_ckpt=ad, devclean_n=0)
        print(f"  spawned cand{e} -> {fc.object_id}")
    print("RANK BY: reject n_severe > 0 first, THEN lowest norm_corpus_wer. Not the reverse.")


@app.local_entrypoint()
def sft_cold_screen(cands: str = "9,15,21,25", block: int = 4):
    """GROUNDING-REDUNDANCY TEST, STAGE 4 — screen the sft_cold_lora30h candidates.

    Same protocol as p4_screen (FULL dev-clean, devclean_n=0, ~$2.12 and ~64 min each,
    spawned in parallel) — only the checkpoint path pattern differs, since these candidates
    come from train/train_lora.py on Jarvis rather than the Modal p3 stage.

    WHY BLOCK-4, not p4_screen's block-2. p4_screen's block-2 belongs to the older ruler
    where the champion reads 5.43. The CURRENT shipped config is block-4 (RESEARCH_LOG.md §4:
    "block 4 · 4 steps · threshold 0.95" -> 4.78% test-clean), and RESEARCH_LOG.md §3
    reports the block-4 pipeline at 4.78% decoded at width 4. Screening and reporting at
    block-4 keeps this experiment's final number directly comparable to that 4.78, instead of
    producing a number on a ruler nothing else in the current docs uses.

    ADAPTER: /data/sft_cold_candidates/sft30h_cold_ep40.pt — the SFT-cold screen winner
    (12.17% standalone, no LoRA), which is exactly what these LoRA candidates were trained
    against. Passed explicitly; decode() refuses to guess an adapter.

    RANK BY: reject n_severe > 0 first, THEN lowest norm_corpus_wer. Not the reverse.
    Then exactly ONE test-clean decode of the winner — test-clean is never a selection input.

    Usage: modal run --detach modal_apps/full_decode.py::sft_cold_screen
    """
    ad = "/data/sft_cold_candidates/sft30h_cold_ep40.pt"
    eps = [c.strip() for c in cands.split(",") if c.strip()]
    print(f"screening {len(eps)} sft_cold_lora30h candidates on FULL dev-clean, block-{block}")
    print(f"adapter: {ad}")
    print(f"estimated cost: ~${2.12*len(eps):.2f}  (~{64*len(eps)} GPU-minutes, parallel)")
    for e in eps:
        lora = f"/data/sft_cold_lora/sft_cold_lora30h_cand{e}.pt"
        fc = decode.spawn(lora_ckpt=lora, tag=f"sftcold_dc_cand{e}", source="devclean",
                          block=block, adapter_ckpt=ad, devclean_n=0)
        print(f"  spawned cand{e} -> {fc.object_id}")
    print("RANK BY: reject n_severe > 0 first, THEN lowest norm_corpus_wer. Not the reverse.")


@app.local_entrypoint()
def sft_cold_testclean(cand: str = "21", block: int = 2):
    """GROUNDING-REDUNDANCY TEST, STAGE 4b — the ONE test-clean decode of the screen winner.

    WINNER: cand21, selected on FULL dev-clean (2703 clips, 40 speakers, block-4) at 5.30%
    norm corpus WER, 0 severe, 0 empty. Runners-up: cand25 5.43, cand15 5.56, cand9 5.58.
    test-clean is the REPORTED number and was never a selection input.

    WHY BLOCK-2 HERE, when the screen ran at block-4. The champion's headline 4.60% is a
    BLOCK-2 full-test-clean decode through this exact decode() path
    (artifacts/native_ckpts/p4_testclean_conv_cand20_result.json: block 2, n_decoded 2620,
    norm_corpus_wer 4.6, lora p3_lora30h_conv_cand20.pt). Its PER-CLIP PAIRS are stored in the
    repo, so decoding this winner the same way permits a PAIRED bootstrap on identical clips
    -- far stronger than comparing two unpaired point estimates measured on different rulers.
    Selection convention need only rank candidates consistently (it did); the REPORTED number
    must match the bar it is compared against, and that bar is block-2.

    ADAPTER: the SFT-cold winner sft30h_cold_ep40.pt -- what this LoRA was trained against.

    Usage: modal run --detach modal_apps/full_decode.py::sft_cold_testclean
    """
    ad = "/data/sft_cold_candidates/sft30h_cold_ep40.pt"
    lora = f"/data/sft_cold_lora/sft_cold_lora30h_cand{cand}.pt"
    print(f"ONE test-clean decode, block-{block}: {lora}")
    print(f"adapter: {ad}")
    print("bar: champion p3_lora30h_conv_cand20 = 4.60 norm corpus WER, FULL 2620, block-2")
    fc = decode.spawn(lora_ckpt=lora, tag=f"sftcold_tc_cand{cand}", source="testclean",
                      block=block, adapter_ckpt=ad)
    print(f"  spawned -> {fc.object_id}")
    print("THEN: paired bootstrap vs artifacts/native_ckpts/p4_testclean_conv_cand20_pairs.jsonl")


@app.local_entrypoint()
def p4_testclean(cand: str = "", kind: str = "conv", adapter: str = "", block: int = 2):
    """STAGE 4b — the ONE test-clean decode, of the already-chosen winner.

    test-clean is the REPORTED number and must never be a selection input. Decoding several
    candidates here and taking the best would be selecting on the test set: with adjacent
    candidates ~0.2-0.6 points apart and a paired SE of ~0.12, best-of-N on test-clean
    manufactures a win that will not replicate. The winner must already be fixed by p4_screen.

    The comparison bar is the current best: 5.43% on full test-clean (the stored artifact says
    5.43; the extra digit in "5.425" appears only in comments and cannot be sourced) (cand14, block-2,
    2620 clips asserted not assumed). Report with the paired bootstrap and the sign test, as
    that result was, not as a bare point estimate.

    AFTER THIS, run the per-piece-count check: 12.5 Hz was adopted partly on the PREDICTION that
    doubling frames-per-token (2.09 -> ~4.2) helps multi-token words specifically, which carry
    ~49% of remaining errors. That prediction is testable on the decode this produces, and it
    should be tested whether it succeeded or failed.

    Usage:  modal run --detach modal_apps/full_decode.py::p4_testclean --cand 14
    """
    if not cand.strip():
        print("REFUSING to guess. Pass --cand: the winner chosen by p4_screen on dev-clean.")
        return
    if not adapter.strip():
        print("REFUSING to guess the adapter. Pass --adapter explicitly.")
        print("  It MUST be the adapter p3 trained against -- /data/ctc_p2_sft30h_conv_ep21.pt --")
        print("  not stage 2's `_best.pt` dev-CE argmin (ep16). A mismatch here silently")
        print("  corrupts the ONE reported number.")
        return
    ad = adapter
    lora = f"/data/p3_lora30h_{kind}_cand{cand}.pt"
    # BLOCK SIZE IS IN THE TAG. It was hardcoded to 2 and absent from the tag, so decoding the
    # same candidate at another width silently overwrote the first result and the surviving
    # number belonged to whichever ran last. Block 2 keeps its original tag so existing artifacts
    # stay addressable; other widths are suffixed.
    _tag = f"p4_testclean_{kind}_cand{cand}" + ("" if block == 2 else f"_b{block}")
    fc = decode.spawn(lora_ckpt=lora, tag=_tag, source="testclean",
                      block=block, adapter_ckpt=ad)
    print(f"spawned {_tag} (block {block}) -> {fc.object_id}")
    print(f"  lora={lora}\n  adapter={ad}")
    print("BAR: 5.43% (cand14, full test-clean, per the stored artifact). Report paired")
    print("bootstrap + sign test, not a bare point estimate.")
